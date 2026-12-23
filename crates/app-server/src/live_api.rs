//! Live audio capture, phone/browser PCM analysis, musical audition stems,
//! live music-program tuning, and 1-click PipeWire apply/bypass handlers.

use axum::{
    extract::{Path, Query, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use openschroeder_core::drc::{anchor_target_curve, biquad_mag_db, rbj_biquad_coeffs, PerceptualDrcSolver};
use openschroeder_core::measurement::{
    build_farina_inverse, deconvolve_ess, estimate_and_correct_drift, frame_with_timing_chirps,
    generate_novak_ess, lucky_mmm_stream, music_ltw_transfer_function,
};
use openschroeder_core::preference::{measure_lufs_ebur128, TasteParams};
use openschroeder_core::traits::DrcSolver;
use openschroeder_core::types::{BiquadBand, BiquadKind, CanonicalChannelCorrection, CanonicalCorrection};
use openschroeder_core::ux::{
    compute_sound_score, encode_stereo_wav_pcm16, find_banned_jargon, render_lufs_matched_pair,
    render_taste_stem, solve_analog_knobs, synthesize_stem, AuditionStem, SoundScoreCard,
};
use openschroeder_io::{
    apply_pipewire_correction, bypass_pipewire_correction, capture_pipewire_monitor_pair,
    pipewire_correction_status, run_cpal_duplex_capture, PipeWireApplyStatus,
};
use openschroeder_virtual_rig::{AcousticPlant, PlantConfig};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::dsp_api::{run_virtual_scan, VirtualScanRequest};
use crate::{AudioBackendMode, AppState};

fn log_freqs(n: usize, f_lo: f64, f_hi: f64) -> Vec<f64> {
    (0..n)
        .map(|i| f_lo * (f_hi / f_lo).powf(i as f64 / (n.saturating_sub(1).max(1)) as f64))
        .collect()
}

fn default_demo_correction() -> CanonicalCorrection {
    CanonicalCorrection {
        sample_rate: 48_000,
        preamp_db: -3.5,
        label: "OpenSchroeder Demo Room".to_string(),
        estimated_headroom_loss_db: 3.5,
        max_pre_ring_db: -42.0,
        transient_crest_delta_db: -0.05,
        channels: vec![CanonicalChannelCorrection {
            channel: "L".to_string(),
            biquads: vec![
                BiquadBand {
                    kind: BiquadKind::Peaking,
                    freq_hz: 66.0,
                    gain_db: -6.5,
                    q: 3.8,
                    enabled: true,
                },
                BiquadBand {
                    kind: BiquadKind::Peaking,
                    freq_hz: 128.0,
                    gain_db: -4.2,
                    q: 2.6,
                    enabled: true,
                },
                BiquadBand {
                    kind: BiquadKind::HighShelf,
                    freq_hz: 3200.0,
                    gain_db: -1.5,
                    q: 0.71,
                    enabled: true,
                },
            ],
            fir_taps: None,
            fir_sample_rate: 48_000,
            delay_ms: 0.0,
            invert_polarity: false,
        }],
    }
}

// ---------------------------------------------------------------------------
// 1. Musical Audition Stems (`GET /api/audio/stem/:name`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct StemQuery {
    #[serde(default = "default_stem_variant")]
    pub variant: String,
    pub bass_db: Option<f64>,
    pub tilt_db_oct: Option<f64>,
    pub voice_db: Option<f64>,
}

fn default_stem_variant() -> String {
    "before".to_string()
}

pub async fn api_audio_stem(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
    Query(query): Query<StemQuery>,
) -> Result<Response, (StatusCode, String)> {
    let stem_kind = AuditionStem::from_slug(&name).ok_or_else(|| {
        (
            StatusCode::NOT_FOUND,
            format!("unknown stem '{name}'. valid: walking_bass, center_vocal, crisp_claps, stage_arc"),
        )
    })?;

    let cached_corr = state.last_correction.read().await.clone();
    let wav_bytes = tokio::task::spawn_blocking(move || {
        let fs = 48_000_u32;
        let dry = synthesize_stem(stem_kind, fs);
        let variant = query.variant.to_lowercase();

        let (left, right) = match variant.as_str() {
            "before" | "original" => dry,
            "after" | "tuned" => {
                let corr = cached_corr.unwrap_or_else(default_demo_correction);
                let biquads = corr
                    .channels
                    .first()
                    .map(|c| c.biquads.as_slice())
                    .unwrap_or(&[]);
                let (_before, after, _gain_db) =
                    render_lufs_matched_pair(&dry, fs, biquads, corr.preamp_db);
                after
            }
            "taste_a" | "taste_b" => {
                let mut interleaved = Vec::with_capacity(dry.0.len() * 2);
                for (l, r) in dry.0.iter().zip(dry.1.iter()) {
                    interleaved.push(*l);
                    interleaved.push(*r);
                }
                let ref_lufs = measure_lufs_ebur128(&interleaved, 2, fs).ok();
                let taste = TasteParams {
                    bass_db: query.bass_db.unwrap_or(if variant == "taste_a" { 4.5 } else { 1.5 }),
                    tilt_db_oct: query
                        .tilt_db_oct
                        .unwrap_or(if variant == "taste_a" { -0.95 } else { -0.45 }),
                    voice_db: query.voice_db.unwrap_or(0.0),
                };
                render_taste_stem(&dry, fs, &taste, ref_lufs)
            }
            other => return Err(format!("unknown variant '{other}'")),
        };

        Ok::<Vec<u8>, String>(encode_stereo_wav_pcm16(&left, &right, fs))
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (StatusCode::BAD_REQUEST, e))?;

    Ok((
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "audio/wav"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        wav_bytes,
    )
        .into_response())
}

// ---------------------------------------------------------------------------
// 2. Live / Virtual Capture Sweep (`POST /api/live/capture-sweep`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct CaptureSweepRequest {
    pub mode: Option<String>,
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    #[serde(default)]
    pub inject_bark: bool,
    #[serde(default = "default_true")]
    pub inject_rattle: bool,
    #[serde(default = "default_drift")]
    pub drift_ppm: f64,
}

fn default_true() -> bool {
    true
}

fn default_drift() -> f64 {
    47.0
}

#[derive(Debug, Serialize)]
pub struct CaptureSweepResponse {
    pub mode_used: String,
    pub sample_rate: u32,
    pub peak: f32,
    pub clipped: bool,
    pub howling_tripped: bool,
    pub message: String,
    pub score_before: f64,
    pub score_after: f64,
    pub drift_ppm: f64,
    pub bark_quarantined_frames: usize,
    pub biquads: Vec<BiquadBand>,
    pub preamp_db: f64,
}

pub async fn api_live_capture_sweep(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CaptureSweepRequest>,
) -> Result<Json<CaptureSweepResponse>, (StatusCode, String)> {
    let mode = req
        .mode
        .as_deref()
        .unwrap_or(match state.backend {
            AudioBackendMode::Virtual => "virtual",
            AudioBackendMode::Live => "live",
        })
        .to_lowercase();

    if mode == "virtual" {
        let vreq = VirtualScanRequest {
            inject_bark: req.inject_bark,
            drift_ppm: req.drift_ppm,
            inject_rattle: req.inject_rattle,
        };
        let (scan, corr) = tokio::task::spawn_blocking(move || run_virtual_scan(&vreq))
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .map_err(|e| (StatusCode::BAD_REQUEST, e))?;

        let resp = CaptureSweepResponse {
            mode_used: "virtual".to_string(),
            sample_rate: corr.sample_rate,
            peak: 0.55,
            clipped: false,
            howling_tripped: false,
            message: "Virtual room sweep completed cleanly.".to_string(),
            score_before: scan.magic.sound_score.score,
            score_after: scan.magic.sound_score_after.score,
            drift_ppm: scan.drift_ppm,
            bark_quarantined_frames: scan.bark_quarantined_frames,
            biquads: scan.biquads.clone(),
            preamp_db: scan.preamp_db,
        };
        *state.last_scan.write().await = Some(scan);
        *state.last_correction.write().await = Some(corr);
        return Ok(Json(resp));
    }

    // Live hardware cpal duplex capture
    let in_dev = req.input_device.clone();
    let out_dev = req.output_device.clone();
    let (resp, corr) = tokio::task::spawn_blocking(move || {
        let fs = 48_000_u32;
        let (ess, ess_meta) = generate_novak_ess(fs, 30.0, 18_000.0, 2.0, 0.25);
        let (tx_f64, tx_meta) = frame_with_timing_chirps(&ess, fs, 0.2, 0.5);
        let tx_f32: Vec<f32> = tx_f64.iter().map(|&v| v as f32).collect();

        let cap = run_cpal_duplex_capture(&tx_f32, fs, in_dev.as_deref(), out_dev.as_deref())
            .map_err(|e| e.to_string())?;

        if cap.howling_tripped {
            return Err("Safety stop: feedback howling detected and muted automatically (< 30 ms).".to_string());
        }

        let (aligned, drift_info) = estimate_and_correct_drift(&cap.samples, &tx_meta, cap.sample_rate);
        let start = tx_meta.ess_start.min(aligned.len());
        let end = (start + tx_meta.ess_len + (0.3 * cap.sample_rate as f64) as usize).min(aligned.len());
        let inv = build_farina_inverse(None, &ess_meta);
        let (ir, peak_idx) = deconvolve_ess(&aligned[start..end], &inv);

        let freqs = log_freqs(96, 30.0, 16_000.0);
        let h_fdw = openschroeder_core::drc::fdw_response(
            &ir,
            peak_idx,
            cap.sample_rate as f64,
            &freqs,
            8.0,
            0.25,
        )
        .map_err(|e| e.to_string())?;
        let raw_db: Vec<f64> = h_fdw.iter().map(|c| 20.0 * c.norm().max(1e-12).log10()).collect();
        let median = {
            let mut m: Vec<f64> = freqs
                .iter()
                .zip(raw_db.iter())
                .filter(|(&f, _)| (400.0..=2000.0).contains(&f))
                .map(|(_, &v)| v)
                .collect();
            m.sort_by(|a, b| a.total_cmp(b));
            m.get(m.len() / 2).copied().unwrap_or(0.0)
        };
        let mag_db: Vec<f64> = raw_db.iter().map(|v| (v - median).clamp(-24.0, 18.0)).collect();
        let target = TasteParams::HARMAN_PRIOR.evaluate_curve_db(&freqs);
        let (_off, anchored, _pa) = anchor_target_curve(&freqs, &mag_db, &target, None, 4.0, 1.0)
            .map_err(|e| e.to_string())?;

        let corr = PerceptualDrcSolver::default()
            .solve(&freqs, &mag_db, &target, cap.sample_rate, 10)
            .map_err(|e| e.to_string())?;
        let eq_db = sum_biquads_db(&corr.channels[0].biquads, &freqs, cap.sample_rate as f64);
        let corrected_db: Vec<f64> = mag_db.iter().zip(eq_db.iter()).map(|(m, d)| m + d).collect();

        let before = compute_sound_score(&freqs, &mag_db, &anchored).map_err(|e| e.to_string())?;
        let after = compute_sound_score(&freqs, &corrected_db, &anchored).map_err(|e| e.to_string())?;

        let message = if cap.clipped {
            "Captured, but volume was a bit loud — turn down slightly and try again for best results.".to_string()
        } else {
            format!("Live capture complete on '{}' -> '{}'.", cap.output_device, cap.input_device)
        };

        Ok::<(CaptureSweepResponse, CanonicalCorrection), String>((
            CaptureSweepResponse {
                mode_used: "live".to_string(),
                sample_rate: cap.sample_rate,
                peak: cap.peak,
                clipped: cap.clipped,
                howling_tripped: cap.howling_tripped,
                message,
                score_before: before.score,
                score_after: after.score,
                drift_ppm: drift_info.drift_ppm,
                bark_quarantined_frames: 0,
                biquads: corr.channels[0].biquads.clone(),
                preamp_db: corr.preamp_db,
            },
            corr,
        ))
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e))?;

    *state.last_correction.write().await = Some(corr);
    Ok(Json(resp))
}

// ---------------------------------------------------------------------------
// 3. Browser / Phone Wireless Mic PCM Analysis (`POST /api/live/analyze-pcm`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct AnalyzePcmRequest {
    pub sample_rate: u32,
    #[serde(default = "default_mmm_mode")]
    pub mode: String,
    pub pcm_mic: Vec<f32>,
    pub pcm_ref: Option<Vec<f32>>,
    #[serde(default = "default_true")]
    pub voice_dsp_disabled: bool,
}

fn default_mmm_mode() -> String {
    "mmm".to_string()
}

#[derive(Debug, Serialize)]
pub struct AnalyzePcmResponse {
    pub mode_used: String,
    pub sample_rate: u32,
    pub frames_kept: usize,
    pub frames_quarantined: usize,
    pub sound_score: SoundScoreCard,
    pub sound_score_after: SoundScoreCard,
    pub analog_knobs_summary: String,
    pub warnings: Vec<String>,
    pub freqs_hz: Vec<f64>,
    pub mag_db: Vec<f64>,
    pub target_db: Vec<f64>,
    pub corrected_db: Vec<f64>,
    pub biquads: Vec<BiquadBand>,
    pub preamp_db: f64,
    pub jargon_clean: bool,
}

pub async fn api_live_analyze_pcm(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AnalyzePcmRequest>,
) -> Result<Json<AnalyzePcmResponse>, (StatusCode, String)> {
    if req.pcm_mic.len() < 1024 {
        return Err((
            StatusCode::BAD_REQUEST,
            "Recording too short — hold steady for a couple seconds and try again.".to_string(),
        ));
    }

    let (resp, corr) = tokio::task::spawn_blocking(move || analyze_pcm_inner(&req))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;

    *state.last_correction.write().await = Some(corr);
    Ok(Json(resp))
}

fn analyze_pcm_inner(req: &AnalyzePcmRequest) -> Result<(AnalyzePcmResponse, CanonicalCorrection), String> {
    let fs = req.sample_rate.clamp(8_000, 192_000);
    let mic: Vec<f64> = req.pcm_mic.iter().map(|&v| v as f64).collect();
    let ref_opt: Option<Vec<f64>> = req
        .pcm_ref
        .as_ref()
        .filter(|r| r.len() >= 1024)
        .map(|r| r.iter().map(|&v| v as f64).collect());

    let mut warnings = Vec::new();
    if !req.voice_dsp_disabled {
        warnings.push(
            "Your browser kept voice processing on — turn off echo/noise filtering for sharper bass accuracy."
                .to_string(),
        );
    }

    let nfft = if mic.len() >= 4096 { 2048 } else { 1024 };
    let (freqs_hz, mag_db, frames_kept, frames_quarantined) =
        if req.mode == "music" && ref_opt.is_some() {
            let r = ref_opt.as_ref().unwrap();
            let ltf = music_ltw_transfer_function(r, &mic, fs, 12, 0.55);
            let mut pairs: Vec<(f64, f64)> = ltf
                .freqs
                .iter()
                .zip(ltf.mag_db.iter())
                .zip(ltf.valid.iter())
                .filter(|((&f, &m), &ok)| ok && f >= 35.0 && f <= 16_000.0 && m.is_finite())
                .map(|((&f, &m), _)| (f, m))
                .collect();
            if pairs.len() < 8 {
                pairs = ltf
                    .freqs
                    .iter()
                    .zip(ltf.mag_db.iter())
                    .filter(|(&f, &m)| f >= 35.0 && f <= 16_000.0 && m.is_finite())
                    .map(|(&f, &m)| (f, m))
                    .collect();
            }
            let fs_out: Vec<f64> = pairs.iter().map(|p| p.0).collect();
            let ms_out: Vec<f64> = pairs.iter().map(|p| p.1).collect();
            (fs_out, ms_out, ltf.valid.iter().filter(|&&v| v).count(), 0)
        } else {
            let mmm = lucky_mmm_stream(&mic, ref_opt.as_deref(), fs, nfft, 2.8);
            let mut fs_out = Vec::new();
            let mut ms_out = Vec::new();
            for (&f, &p) in mmm.freqs.iter().zip(mmm.psd.iter()) {
                if (35.0..=16_000.0).contains(&f) && p.is_finite() {
                    fs_out.push(f);
                    ms_out.push(10.0 * p.max(1e-18).log10());
                }
            }
            // Downsample cleanly to ~96 log-spaced bins if large
            let grid = log_freqs(96, 35.0, 16_000.0);
            let interp = interp_mag(&fs_out, &ms_out, &grid);
            (grid, interp, mmm.n_frames_kept, mmm.quarantined_indices.len())
        };

    if freqs_hz.is_empty() {
        return Err("No usable sound was heard — try turning up the volume slightly.".to_string());
    }

    let mid_vals: Vec<f64> = freqs_hz
        .iter()
        .zip(mag_db.iter())
        .filter(|(&f, _)| (400.0..=2000.0).contains(&f))
        .map(|(_, &m)| m)
        .collect();
    let offset = if mid_vals.is_empty() {
        mag_db.iter().sum::<f64>() / mag_db.len() as f64
    } else {
        let mut s = mid_vals;
        s.sort_by(|a, b| a.total_cmp(b));
        s[s.len() / 2]
    };
    let mag_norm: Vec<f64> = mag_db.iter().map(|&v| (v - offset).clamp(-24.0, 18.0)).collect();

    let raw_target = TasteParams::HARMAN_PRIOR.evaluate_curve_db(&freqs_hz);
    let (_off, anchored, _pa) = anchor_target_curve(&freqs_hz, &mag_norm, &raw_target, None, 4.0, 1.0)
        .map_err(|e| e.to_string())?;
    let corr = PerceptualDrcSolver::default()
        .solve(&freqs_hz, &mag_norm, &raw_target, fs, 10)
        .map_err(|e| e.to_string())?;
    let eq_db = sum_biquads_db(&corr.channels[0].biquads, &freqs_hz, fs as f64);
    let corrected_db: Vec<f64> = mag_norm.iter().zip(eq_db.iter()).map(|(m, d)| m + d).collect();

    let score_before = compute_sound_score(&freqs_hz, &mag_norm, &anchored).map_err(|e| e.to_string())?;
    let score_after = compute_sound_score(&freqs_hz, &corrected_db, &anchored).map_err(|e| e.to_string())?;
    let knobs = solve_analog_knobs(&freqs_hz, &mag_norm, &anchored).map_err(|e| e.to_string())?;

    let jargon_clean = find_banned_jargon(&score_before.quick_win.title).is_empty()
        && find_banned_jargon(&score_before.quick_win.action).is_empty()
        && find_banned_jargon(&knobs.summary).is_empty();

    Ok((
        AnalyzePcmResponse {
            mode_used: req.mode.clone(),
            sample_rate: fs,
            frames_kept,
            frames_quarantined,
            sound_score: score_before,
            sound_score_after: score_after,
            analog_knobs_summary: knobs.summary,
            warnings,
            freqs_hz: freqs_hz.iter().map(|v| (v * 10.0).round() / 10.0).collect(),
            mag_db: mag_norm.iter().map(|v| (v * 100.0).round() / 100.0).collect(),
            target_db: anchored.iter().map(|v| (v * 100.0).round() / 100.0).collect(),
            corrected_db: corrected_db.iter().map(|v| (v * 100.0).round() / 100.0).collect(),
            biquads: corr.channels[0].biquads.clone(),
            preamp_db: corr.preamp_db,
            jargon_clean,
        },
        corr,
    ))
}

fn interp_mag(xs: &[f64], ys: &[f64], grid: &[f64]) -> Vec<f64> {
    if xs.is_empty() || ys.is_empty() {
        return vec![0.0; grid.len()];
    }
    grid.iter()
        .map(|&g| {
            let idx = xs.partition_point(|&x| x < g);
            if idx == 0 {
                ys[0]
            } else if idx >= xs.len() {
                ys[xs.len() - 1]
            } else {
                let t = (g - xs[idx - 1]) / (xs[idx] - xs[idx - 1]).max(1e-9);
                ys[idx - 1] * (1.0 - t) + ys[idx] * t
            }
        })
        .collect()
}

fn sum_biquads_db(biquads: &[BiquadBand], freqs: &[f64], fs: f64) -> Vec<f64> {
    let mut eq = vec![0.0; freqs.len()];
    for b in biquads {
        if !b.enabled {
            continue;
        }
        if let Ok(c) = rbj_biquad_coeffs(b.kind, b.freq_hz, b.gain_db, b.q, fs) {
            let m = biquad_mag_db(&c, freqs, fs);
            for (dst, v) in eq.iter_mut().zip(m.iter()) {
                *dst += *v;
            }
        }
    }
    eq
}

// ---------------------------------------------------------------------------
// 4. Live Any-Song Music Tuning (`POST /api/live/music-tune`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct MusicTuneRequest {
    pub mode: Option<String>,
    #[serde(default = "default_music_dur")]
    pub duration_s: f32,
}

fn default_music_dur() -> f32 {
    3.0
}

#[derive(Debug, Serialize)]
pub struct MusicTuneResponse {
    pub mode_used: String,
    pub delay_samples: i64,
    pub bass_locked: bool,
    pub vocals_locked: bool,
    pub treble_locked: bool,
    pub valid_pct: f64,
    pub mean_coherence: f64,
    pub freqs_hz: Vec<f64>,
    pub mag_db: Vec<f64>,
    pub coherence: Vec<f64>,
    pub status_text: String,
}

pub async fn api_live_music_tune(
    State(state): State<Arc<AppState>>,
    Json(req): Json<MusicTuneRequest>,
) -> Result<Json<MusicTuneResponse>, (StatusCode, String)> {
    let mode = req
        .mode
        .as_deref()
        .unwrap_or(match state.backend {
            AudioBackendMode::Virtual => "virtual",
            AudioBackendMode::Live => "live",
        })
        .to_lowercase();
    let dur = req.duration_s.clamp(1.5, 8.0);

    let resp = tokio::task::spawn_blocking(move || {
        let fs = 48_000_u32;
        let (ref_sig, mic_sig) = if mode == "live" {
            capture_pipewire_monitor_pair(dur, fs).map_err(|e| e.to_string())?
        } else {
            let (bl, br) = synthesize_stem(AuditionStem::WalkingBass, fs);
            let (vl, _vr) = synthesize_stem(AuditionStem::CenterVocal, fs);
            let n = bl.len().min(vl.len()).min((dur * fs as f32) as usize);
            let tx: Vec<f64> = (0..n).map(|i| 0.55 * (bl[i] + br[i]) * 0.5 + 0.45 * vl[i]).collect();
            let mut cfg = PlantConfig::default();
            cfg.drift_ppm = 0.0;
            cfg.ambient_noise_rms = 0.002;
            let mut plant = AcousticPlant::new(cfg);
            let mut rx = vec![0.0; n];
            plant.process_block(&tx, &mut rx);
            (tx, rx)
        };

        let ltf = music_ltw_transfer_function(&ref_sig, &mic_sig, fs, 12, 0.55);
        let mut bass_ok = 0usize;
        let mut bass_tot = 0usize;
        let mut voc_ok = 0usize;
        let mut voc_tot = 0usize;
        let mut treb_ok = 0usize;
        let mut treb_tot = 0usize;
        let mut valid_cnt = 0usize;
        let mut coh_sum = 0.0_f64;

        for ((&f, &c), &ok) in ltf
            .freqs
            .iter()
            .zip(ltf.coherence.iter())
            .zip(ltf.valid.iter())
        {
            coh_sum += c;
            if ok {
                valid_cnt += 1;
            }
            if f < 250.0 {
                bass_tot += 1;
                if ok {
                    bass_ok += 1;
                }
            } else if f <= 3000.0 {
                voc_tot += 1;
                if ok {
                    voc_ok += 1;
                }
            } else {
                treb_tot += 1;
                if ok {
                    treb_ok += 1;
                }
            }
        }

        let bass_locked = bass_tot > 0 && bass_ok * 3 >= bass_tot;
        let vocals_locked = voc_tot > 0 && voc_ok * 3 >= voc_tot;
        let treble_locked = treb_tot > 0 && treb_ok * 4 >= treb_tot;
        let valid_pct = if ltf.freqs.is_empty() {
            0.0
        } else {
            100.0 * valid_cnt as f64 / ltf.freqs.len() as f64
        };
        let mean_coh = if ltf.coherence.is_empty() {
            0.0
        } else {
            coh_sum / ltf.coherence.len() as f64
        };

        let status_text = format!(
            "Listened to music · Bass {} · Vocals {} · Sparkle {}",
            if bass_locked { "locked" } else { "listening" },
            if vocals_locked { "locked" } else { "listening" },
            if treble_locked { "locked" } else { "listening" }
        );

        Ok::<MusicTuneResponse, String>(MusicTuneResponse {
            mode_used: mode,
            delay_samples: ltf.delay_samples as i64,
            bass_locked,
            vocals_locked,
            treble_locked,
            valid_pct: (valid_pct * 10.0).round() / 10.0,
            mean_coherence: (mean_coh * 1000.0).round() / 1000.0,
            freqs_hz: ltf.freqs.iter().map(|v| (v * 10.0).round() / 10.0).collect(),
            mag_db: ltf.mag_db.iter().map(|v| if v.is_finite() { (v * 100.0).round() / 100.0 } else { 0.0 }).collect(),
            coherence: ltf.coherence.iter().map(|v| if v.is_finite() { (v * 1000.0).round() / 1000.0 } else { 0.0 }).collect(),
            status_text,
        })
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e))?;

    Ok(Json(resp))
}

// ---------------------------------------------------------------------------
// 5. 1-Click PipeWire Apply / Status / Bypass
// ---------------------------------------------------------------------------

pub async fn api_pipewire_status() -> Json<PipeWireApplyStatus> {
    Json(pipewire_correction_status())
}

pub async fn api_pipewire_apply(
    State(state): State<Arc<AppState>>,
) -> Result<Json<PipeWireApplyStatus>, (StatusCode, String)> {
    let corr = state
        .last_correction
        .read()
        .await
        .clone()
        .unwrap_or_else(default_demo_correction);
    let status = tokio::task::spawn_blocking(move || apply_pipewire_correction(&corr))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(status))
}

pub async fn api_pipewire_bypass() -> Result<Json<PipeWireApplyStatus>, (StatusCode, String)> {
    let status = tokio::task::spawn_blocking(bypass_pipewire_correction)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(status))
}
