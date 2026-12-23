//! Live audio capture, phone/browser PCM analysis, musical audition stems,
//! live music-program tuning, soft pink-noise probe playback, room profile,
//! and 1-click live PipeWire apply/bypass handlers.

use axum::{
    extract::{Path, Query, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use openschroeder_core::drc::{
    anchor_target_curve, biquad_mag_db, cepstrum_min_phase_split, rbj_biquad_coeffs,
    PerceptualDrcSolver,
};
use openschroeder_core::measurement::{
    build_farina_inverse, deconvolve_ess, detect_bsr_rattle, estimate_and_correct_drift,
    frame_with_timing_chirps, generate_novak_ess, lucky_mmm_stream, music_ltw_transfer_function,
    ChirpFrameMeta, EssMeta, RattleSource,
};
use openschroeder_core::placement::{analyze_grade, GradeReport};
use openschroeder_core::preference::{measure_lufs_ebur128, TasteParams};
use openschroeder_core::traits::DrcSolver;
use openschroeder_core::types::{
    BiquadBand, BiquadKind, CanonicalChannelCorrection, CanonicalCorrection, RoomGeometry, Vec3,
};
use openschroeder_core::ux::{
    compute_sound_score, encode_stereo_wav_pcm16, find_banned_jargon, render_lufs_matched_pair,
    render_taste_stem, solve_analog_knobs, synthesize_stem, AuditionStem, SoundScoreCard,
};
use openschroeder_io::{
    apply_pipewire_correction, bypass_pipewire_correction, capture_pipewire_monitor_pair,
    generate_soft_pink_noise, pipewire_correction_status, run_cpal_duplex_capture,
    PipeWireApplyStatus, ProbeStatus,
};
use openschroeder_virtual_rig::{AcousticPlant, PlantConfig};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::dsp_api::{
    build_action_plan, compute_measurement_metrics, format_knob_advice, normalize_speaker_type,
    run_virtual_scan, ActionPlan, BsrRattleSummary, EarlyReflectionSummary, MagicModeSummary,
    RoomProfile, RoomSummary, VirtualScanRequest, VirtualScanResponse,
};
use crate::setup_api::{apply_mic_cal, record_saved_run, save_studio_session, MicCalibration};
use crate::{AppState, AudioBackendMode};

/// Deterministic Novak ESS probe shared by both laptop sweep and phone-mic sweep.
pub fn build_ess_probe_signal(fs: u32) -> (Vec<f64>, EssMeta, ChirpFrameMeta, usize) {
    let (ess, ess_meta) = generate_novak_ess(fs, 30.0, 18_000.0, 2.5, 0.25);
    let (framed, tx_meta) = frame_with_timing_chirps(&ess, fs, 0.2, 0.4);
    let lead_pad = (0.15 * fs as f64) as usize;
    let tail_pad = (0.15 * fs as f64) as usize;
    let mut tx_f64 = Vec::with_capacity(lead_pad + framed.len() + tail_pad);
    tx_f64.resize(lead_pad, 0.0);
    tx_f64.extend_from_slice(&framed);
    tx_f64.resize(tx_f64.len() + tail_pad, 0.0);
    (tx_f64, ess_meta, tx_meta, framed.len())
}

fn round2(v: f64) -> f64 {
    if v.is_finite() {
        (v * 100.0).round() / 100.0
    } else {
        0.0
    }
}

fn log_freqs(n: usize, f_lo: f64, f_hi: f64) -> Vec<f64> {
    (0..n)
        .map(|i| f_lo * (f_hi / f_lo).powf(i as f64 / (n.saturating_sub(1).max(1)) as f64))
        .collect()
}

fn compute_level_dbfs(samples: &[f64]) -> (f64, f64) {
    if samples.is_empty() {
        return (-96.0, -96.0);
    }
    let mean = samples.iter().copied().sum::<f64>() / samples.len() as f64;
    let mut sum_sq = 0.0_f64;
    let mut peak = 0.0_f64;
    for &s in samples {
        let ac = s - mean;
        let a = ac.abs();
        if a > peak {
            peak = a;
        }
        sum_sq += ac * ac;
    }
    let rms = (sum_sq / samples.len() as f64).sqrt();
    let rms_db = 20.0 * rms.max(1e-5).log10();
    let peak_db = 20.0 * peak.max(1e-5).log10();
    (round2(rms_db), round2(peak_db))
}

/// True deconvolved impulse-response peak-to-late-noise-floor ratio (dB).
pub fn compute_ir_snr_db(ir: &[f64], peak_idx: usize, fs: u32) -> f64 {
    if ir.is_empty() || fs == 0 {
        return 0.0;
    }
    let pk_i = peak_idx.min(ir.len() - 1);
    let peak_abs = ir[pk_i].abs().max(1e-9);
    let fs_f = fs as f64;
    let w_start = (pk_i + (0.35 * fs_f) as usize).min(ir.len());
    let w_end = (pk_i + (0.85 * fs_f) as usize).min(ir.len());

    let noise_slice: Vec<f64> = if w_end.saturating_sub(w_start) >= 256 {
        ir[w_start..w_end].to_vec()
    } else {
        let excl_start = pk_i.saturating_sub((0.05 * fs_f) as usize);
        let excl_end = (pk_i + (0.25 * fs_f) as usize).min(ir.len());
        let tail_start = (ir.len() * 4) / 5;
        ir[tail_start..]
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                let idx = tail_start + i;
                if idx < excl_start || idx >= excl_end {
                    Some(v)
                } else {
                    None
                }
            })
            .collect()
    };

    if noise_slice.len() < 16 {
        return 0.0;
    }
    let mean = noise_slice.iter().copied().sum::<f64>() / noise_slice.len() as f64;
    let tail_rms = (noise_slice.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>()
        / noise_slice.len() as f64)
        .sqrt();
    round2((20.0 * (peak_abs / tail_rms.max(1e-9)).log10()).clamp(0.0, 90.0))
}

fn build_scan_from_curve(
    data_source: &str,
    room_profile: &RoomProfile,
    freqs_hz: &[f64],
    mag_db: &[f64],
    target_db: &[f64],
    corrected_db: &[f64],
    corr: &CanonicalCorrection,
    score_before: &SoundScoreCard,
    score_after: &SoundScoreCard,
    knobs_summary: String,
    drift_ppm: Option<f64>,
    nmp_mask: Option<Vec<f64>>,
    bsr_rattle: Option<BsrRattleSummary>,
    grade: Option<GradeReport>,
    room_knowledge_pct: Option<f64>,
    frames_kept: usize,
    frames_quarantined: usize,
    action_plan: ActionPlan,
) -> VirtualScanResponse {
    let room = RoomGeometry {
        lx: room_profile.lx,
        ly: room_profile.ly,
        lz: room_profile.lz,
        ..RoomGeometry::default()
    };
    let spk = Vec3::new(room_profile.speaker[0], room_profile.speaker[1], room_profile.speaker[2]);
    let mic = Vec3::new(room_profile.mic[0], room_profile.mic[1], room_profile.mic[2]);
    let rt60_est = room.sabine_rt60();
    let schroeder_hz = room.schroeder_freq(rt60_est).unwrap_or(200.0);

    // Only compute geometry-derived wall reflections & SBIR when the user measured real room dims.
    let (sbir_notches, early_reflections) = if room_profile.geometry_measured {
        let notches = room.sbir_notches(spk, mic);
        let refls = room
            .ism_early_reflections(spk, mic, 2, 48_000, 0.08)
            .map(|ism| {
                ism.reflections
                    .iter()
                    .filter(|r| r.order >= 1)
                    .take(10)
                    .map(|r| EarlyReflectionSummary {
                        order: r.order,
                        delay_ms: round2(r.delay_ms),
                        level_db_rel: round2(r.level_db_rel),
                        wall: r.wall.clone(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        (notches, refls)
    } else {
        (vec![], vec![])
    };

    let mut knobs = solve_analog_knobs(freqs_hz, mag_db, target_db).unwrap_or_else(|_| {
        openschroeder_core::ux::AnalogKnobPlan {
            bass_notch_db: 0.0,
            treble_notch_db: 0.0,
            sub_gain_db: 0.0,
            sub_crossover_hz: 80.0,
            sub_phase_deg: 0,
            summary: knobs_summary.clone(),
        }
    });
    knobs.summary = format_knob_advice(&knobs, &room_profile.speaker_type);

    let mut jargon_hits: Vec<String> = Vec::new();
    for text in [
        score_before.quick_win.title.as_str(),
        score_before.quick_win.action.as_str(),
        knobs.summary.as_str(),
    ] {
        jargon_hits.extend(find_banned_jargon(text).into_iter().map(|s| s.to_string()));
    }
    jargon_hits.sort();
    jargon_hits.dedup();
    let jargon_clean = jargon_hits.is_empty();

    VirtualScanResponse {
        data_source: data_source.to_string(),
        is_simulated: data_source == "simulated_demo",
        magic: MagicModeSummary {
            sound_score: score_before.clone(),
            sound_score_after: score_after.clone(),
            analog_knobs: knobs,
            jargon_clean,
            jargon_hits,
        },
        freqs_hz: freqs_hz.iter().map(|&v| round2(v)).collect(),
        mag_db: mag_db.iter().map(|&v| round2(v)).collect(),
        target_db: target_db.iter().map(|&v| round2(v)).collect(),
        corrected_db: corrected_db.iter().map(|&v| round2(v)).collect(),
        nmp_mask: nmp_mask.map(|m| m.into_iter().map(round2).collect()),
        drift_ppm: drift_ppm.map(round2),
        drift_target_ppm: 0.0,
        bsr_rattle,
        grade,
        sbir_notches,
        early_reflections,
        room_knowledge_pct: room_knowledge_pct.map(round2),
        bark_quarantined_frames: frames_quarantined,
        total_frames: frames_kept + frames_quarantined,
        kept_frames: frames_kept,
        biquads: corr.channels.first().map(|c| c.biquads.clone()).unwrap_or_default(),
        preamp_db: round2(corr.preamp_db),
        headroom_loss_db: round2(corr.estimated_headroom_loss_db),
        room: RoomSummary {
            lx: room_profile.lx,
            ly: room_profile.ly,
            lz: room_profile.lz,
            schroeder_hz: round2(schroeder_hz),
            rt60_s: round2(rt60_est),
            speaker: room_profile.speaker,
            mic: room_profile.mic,
        },
        action_plan: Some(action_plan),
        verified_mag_db: None,
        verified_score_after: None,
        verified_source: None,
        metrics: None,
    }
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
// 0. Room Profile (`GET /api/room`, `POST /api/room`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct SetRoomRequest {
    pub preset_name: Option<String>,
    pub lx: Option<f64>,
    pub ly: Option<f64>,
    pub lz: Option<f64>,
    pub speaker: Option<[f64; 3]>,
    pub mic: Option<[f64; 3]>,
    pub geometry_measured: Option<bool>,
    pub speaker_type: Option<String>,
}

pub async fn api_get_room(State(state): State<Arc<AppState>>) -> Json<RoomProfile> {
    Json(state.active_room.read().await.clone())
}

pub async fn api_set_room(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SetRoomRequest>,
) -> Json<RoomProfile> {
    let existing = state.active_room.read().await.clone();
    let mut profile = if let Some(preset) = req.preset_name.as_deref() {
        if preset != "custom" {
            let mut p = RoomProfile::from_preset(preset);
            p.speaker_type = existing.speaker_type.clone();
            p
        } else {
            existing.clone()
        }
    } else {
        existing.clone()
    };

    if req.lx.is_some() || req.ly.is_some() || req.lz.is_some() {
        let lx = req.lx.unwrap_or(profile.lx);
        let ly = req.ly.unwrap_or(profile.ly);
        let lz = req.lz.unwrap_or(profile.lz);
        let name = req.preset_name.as_deref().unwrap_or("custom");
        let prev_type = profile.speaker_type.clone();
        let prev_measured = profile.geometry_measured;
        profile = RoomProfile::from_dims(lx, ly, lz, name);
        profile.speaker_type = prev_type;
        profile.geometry_measured = req.geometry_measured.unwrap_or(prev_measured);
    }

    if let Some(gm) = req.geometry_measured {
        profile.geometry_measured = gm;
    }
    if let Some(st) = req.speaker_type.as_deref() {
        profile.speaker_type = normalize_speaker_type(st);
    }

    if let Some(spk) = req.speaker {
        profile.speaker = [
            round2(spk[0].clamp(0.2, profile.lx - 0.2)),
            round2(spk[1].clamp(0.2, profile.ly - 0.2)),
            round2(spk[2].clamp(0.2, profile.lz - 0.2)),
        ];
    }
    if let Some(mic) = req.mic {
        profile.mic = [
            round2(mic[0].clamp(0.2, profile.lx - 0.2)),
            round2(mic[1].clamp(0.2, profile.ly - 0.2)),
            round2(mic[2].clamp(0.2, profile.lz - 0.2)),
        ];
    }

    *state.active_room.write().await = profile.clone();
    Json(profile)
}

// ---------------------------------------------------------------------------
// 0b. Synchronized Laptop Speaker Probe (`POST /api/live/probe/start|stop`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
pub struct ProbeStartRequest {
    #[serde(default = "default_probe_dur")]
    pub duration_s: f32,
    #[serde(default = "default_probe_rms")]
    pub rms: f32,
    pub output_device: Option<String>,
    #[serde(default)]
    pub keep_filter_active: bool,
    pub kind: Option<String>,
}

fn default_probe_dur() -> f32 {
    6.5
}

fn default_probe_rms() -> f32 {
    0.08
}

pub async fn api_live_probe_start(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ProbeStartRequest>,
) -> Result<Json<ProbeStatus>, (StatusCode, String)> {
    let dur = req.duration_s.clamp(2.0, 12.0);
    let rms = req.rms.clamp(0.02, 0.16);

    if matches!(state.backend, AudioBackendMode::Virtual) {
        return Ok(Json(ProbeStatus {
            playing: false,
            output_device: None,
            sample_rate: 48_000,
            duration_s: dur,
            message: "Virtual mode — simulated probe active.".to_string(),
        }));
    }

    // Pause live EQ before measuring the raw room (unless running a post-EQ verification pass).
    let mut paused_filter = false;
    if !req.keep_filter_active && pipewire_correction_status().live_active {
        let _ = tokio::task::spawn_blocking(bypass_pipewire_correction).await;
        paused_filter = true;
    }

    let player = state.probe_player.clone();
    let out_dev = req.output_device.clone();
    let kind = req.kind.clone().unwrap_or_else(|| "ess".to_string()).to_lowercase();
    let mut status = tokio::task::spawn_blocking(move || {
        let fs = 48_000_u32;
        let samples: Vec<f32> = if kind == "pink" {
            generate_soft_pink_noise(fs, dur, rms)
        } else {
            let (ess_f64, _, _, _) = build_ess_probe_signal(fs);
            ess_f64.into_iter().map(|v| v as f32).collect()
        };
        player.start(samples, fs, out_dev.as_deref())
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e.to_string()))?;

    if paused_filter {
        status.message = format!(
            "Paused live filter so we measure your raw room. {}",
            status.message
        );
    }

    Ok(Json(status))
}

pub async fn api_live_probe_stop(State(state): State<Arc<AppState>>) -> Json<ProbeStatus> {
    let player = state.probe_player.clone();
    let _ = tokio::task::spawn_blocking(move || {
        player.stop();
    })
    .await;
    Json(ProbeStatus {
        playing: false,
        output_device: None,
        sample_rate: 48_000,
        duration_s: 0.0,
        message: "Probe sound stopped.".to_string(),
    })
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
    #[serde(default)]
    pub keep_filter_active: bool,
    #[serde(default)]
    pub is_verification: bool,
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
    pub drift_ppm: Option<f64>,
    pub bark_quarantined_frames: usize,
    pub biquads: Vec<BiquadBand>,
    pub preamp_db: f64,
    pub sound_score: SoundScoreCard,
    pub sound_score_after: SoundScoreCard,
    pub analog_knobs_summary: String,
    pub freqs_hz: Vec<f64>,
    pub mag_db: Vec<f64>,
    pub target_db: Vec<f64>,
    pub corrected_db: Vec<f64>,
    pub action_plan: ActionPlan,
    pub scan: VirtualScanResponse,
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

    let taste = *state.active_taste.read().await;
    let room = state.active_room.read().await.clone();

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

        let action_plan = scan.action_plan.clone().unwrap_or_else(|| {
            build_action_plan(
                &room,
                &scan.magic.sound_score,
                &scan.magic.sound_score_after,
                &scan.magic.analog_knobs,
                &corr,
                -22.0,
                -6.0,
                true,
            )
        });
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
            sound_score: scan.magic.sound_score.clone(),
            sound_score_after: scan.magic.sound_score_after.clone(),
            analog_knobs_summary: scan.magic.analog_knobs.summary.clone(),
            freqs_hz: scan.freqs_hz.clone(),
            mag_db: scan.mag_db.clone(),
            target_db: scan.target_db.clone(),
            corrected_db: scan.corrected_db.clone(),
            action_plan,
            scan: scan.clone(),
        };
        *state.last_scan.write().await = Some(scan);
        *state.last_correction.write().await = Some(corr);
        return Ok(Json(resp));
    }

    // Pause live EQ before measuring the raw room (unless running a post-EQ verification pass).
    let keep_filter = req.keep_filter_active;
    let is_verify = keep_filter || req.is_verification;
    if !keep_filter && pipewire_correction_status().live_active {
        let _ = tokio::task::spawn_blocking(bypass_pipewire_correction).await;
    }

    let existing_baseline = if is_verify {
        state.last_scan.read().await.clone()
    } else {
        None
    };
    let mic_cal = state.session.read().await.mic_cal.clone();

    // Live hardware cpal duplex capture
    let in_dev = req.input_device.clone();
    let out_dev = req.output_device.clone();
    let (resp, mut scan, corr, noise_floor_dbfs, snr_db) = tokio::task::spawn_blocking(move || {
        let fs = 48_000_u32;
        let f_min = room.speaker_f_min_hz();
        let (ess_probe, ess_meta, tx_meta, framed_len) = build_ess_probe_signal(fs);
        // Prepend 0.8 s silence to measure real room noise floor & SNR on every sweep.
        let silence_len = (0.8 * fs as f64) as usize;
        let mut tx_f64 = Vec::with_capacity(silence_len + ess_probe.len());
        tx_f64.resize(silence_len, 0.0);
        tx_f64.extend_from_slice(&ess_probe);
        let tx_f32: Vec<f32> = tx_f64.iter().map(|&v| v as f32).collect();

        let cap = run_cpal_duplex_capture(&tx_f32, fs, in_dev.as_deref(), out_dev.as_deref())
            .map_err(|e| e.to_string())?;

        if cap.howling_tripped {
            return Err("Safety stop: feedback howling detected and muted automatically (< 30 ms).".to_string());
        }
        let min_len = silence_len + framed_len.saturating_sub((0.08 * fs as f64) as usize);
        if cap.samples.len() < min_len {
            return Err("Audio capture ended slightly early — wait a moment and try the sweep again.".to_string());
        }

        let quiet_start = ((0.15 * cap.sample_rate as f64) as usize).min(cap.samples.len() / 4);
        let quiet_end = ((0.70 * cap.sample_rate as f64) as usize)
            .min(cap.samples.len() / 2)
            .max(quiet_start);
        let (noise_floor_dbfs, _) = compute_level_dbfs(&cap.samples[quiet_start..quiet_end]);
        let sweep_audio = &cap.samples[silence_len.min(cap.samples.len())..];
        let (rms_dbfs, peak_dbfs) = compute_level_dbfs(sweep_audio);

        let (aligned, drift_info) = estimate_and_correct_drift(sweep_audio, &tx_meta, cap.sample_rate);
        // Reject implausible sync locks (e.g., reflection locking > 500 ppm on single-device loopback).
        let drift_ok = drift_info.aligned
            && drift_info.drift_ppm.abs() <= 500.0
            && drift_info.pre_peak > 1e-4
            && drift_info.post_peak > 1e-4;
        let inv = build_farina_inverse(None, &ess_meta);
        let (ess_slice, drift_opt, ir, peak_idx) = if drift_ok {
            let start = tx_meta.ess_start.min(aligned.len());
            let end = (start + tx_meta.ess_len + (0.3 * cap.sample_rate as f64) as usize).min(aligned.len());
            let sl = &aligned[start..end];
            let (ir_out, pk) = deconvolve_ess(sl, &inv);
            (sl.to_vec(), Some(round2(drift_info.drift_ppm)), ir_out, pk)
        } else {
            let (ir_out, pk) = deconvolve_ess(sweep_audio, &inv);
            (sweep_audio.to_vec(), None, ir_out, pk)
        };
        let snr_db = compute_ir_snr_db(&ir, peak_idx, cap.sample_rate);

        let freqs = log_freqs(96, f_min, 16_000.0);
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
        let mut mag_db: Vec<f64> = raw_db.iter().map(|v| (v - median).clamp(-24.0, 18.0)).collect();
        if let Some(ref cal) = mic_cal {
            apply_mic_cal(&freqs, &mut mag_db, cal);
            for v in &mut mag_db {
                *v = v.clamp(-24.0, 18.0);
            }
        }
        let target = taste.evaluate_curve_db(&freqs);
        let (_off, anchored, _pa) = anchor_target_curve(&freqs, &mag_db, &target, None, 4.0, 1.0)
            .map_err(|e| e.to_string())?;

        let corr = PerceptualDrcSolver::default()
            .solve(&freqs, &mag_db, &target, cap.sample_rate, 10)
            .map_err(|e| e.to_string())?;
        let eq_db = sum_biquads_db(&corr.channels[0].biquads, &freqs, cap.sample_rate as f64);
        let corrected_db: Vec<f64> = mag_db.iter().zip(eq_db.iter()).map(|(m, d)| m + d).collect();

        let before = compute_sound_score(&freqs, &mag_db, &anchored).map_err(|e| e.to_string())?;
        let after = compute_sound_score(&freqs, &corrected_db, &anchored).map_err(|e| e.to_string())?;
        let mut knobs = solve_analog_knobs(&freqs, &mag_db, &anchored).map_err(|e| e.to_string())?;
        knobs.summary = format_knob_advice(&knobs, &room.speaker_type);
        let action_plan = build_action_plan(&room, &before, &after, &knobs, &corr, rms_dbfs, peak_dbfs, false);

        let crop_start = peak_idx.saturating_sub((0.015 * cap.sample_rate as f64) as usize);
        let crop_end = (peak_idx + (0.35 * cap.sample_rate as f64) as usize).min(ir.len());
        let ir_crop = &ir[crop_start..crop_end];

        // Real BSR rattle detection on captured sweep + IR.
        let rattle_report = detect_bsr_rattle(
            &ess_slice[..ess_meta.n_samples.min(ess_slice.len())],
            &ir,
            &ess_meta,
            cap.sample_rate,
        );
        let bsr_rattle = {
            let first = rattle_report.events.first();
            let source_str = rattle_report.source_type.map(|s| match s {
                RattleSource::SpeakerDefect => "SpeakerDefect".to_string(),
                RattleSource::RoomRattle => "RoomRattle".to_string(),
            });
            let explanation = if rattle_report.detected {
                let extra = rattle_report.extra_path_m.unwrap_or(0.0);
                match rattle_report.source_type {
                    Some(RattleSource::SpeakerDefect) => format!(
                        "Cabinet or driver buzz near {:.0} Hz (lag {:.1} ms).",
                        rattle_report.f_exc_hz.unwrap_or(68.0),
                        first.map(|e| e.lag_ms).unwrap_or(0.0)
                    ),
                    Some(RattleSource::RoomRattle) => format!(
                        "Window/cabinet rattle detected +{extra:.2} m from speaker (near {:.0} Hz).",
                        rattle_report.f_exc_hz.unwrap_or(68.0)
                    ),
                    None => "Resonant rattle burst detected.".to_string(),
                }
            } else {
                "Measured clean — no rattle bursts detected in your room.".to_string()
            };
            Some(BsrRattleSummary {
                detected: rattle_report.detected,
                crest_db_max: round2(rattle_report.crest_db_max),
                kurtosis_max: round2(rattle_report.kurtosis_max),
                f_exc_hz: rattle_report.f_exc_hz.map(round2),
                lag_ms: first.map(|e| round2(e.lag_ms)),
                extra_path_m: rattle_report.extra_path_m.map(round2),
                source_type: source_str,
                explanation,
            })
        };

        // Real cepstrum NMP null mask on the cropped IR.
        let n_fft = (4 * ir_crop.len()).max(4096).next_power_of_two();
        let nmp_mask = cepstrum_min_phase_split(ir_crop, Some(n_fft)).ok().and_then(|(h_min_full, _)| {
            let half = n_fft / 2;
            let h_min_sub: Vec<_> = freqs
                .iter()
                .map(|&f| {
                    let pos = (f * n_fft as f64 / cap.sample_rate as f64).clamp(0.0, half as f64);
                    let i0 = pos.floor() as usize;
                    let i1 = (i0 + 1).min(half);
                    let t = pos - i0 as f64;
                    h_min_full[i0] * (1.0 - t) + h_min_full[i1] * t
                })
                .collect();
            openschroeder_core::drc::nmp_null_mask(&freqs, &h_fdw, &h_min_sub, None).ok()
        });

        // Real ITU-R BS.1116 / GRADE room acoustics metrics from the measured IR.
        let room_geom = RoomGeometry {
            lx: room.lx,
            ly: room.ly,
            lz: room.lz,
            ..RoomGeometry::default()
        };
        let spk = Vec3::new(room.speaker[0], room.speaker[1], room.speaker[2]);
        let mic = Vec3::new(room.mic[0], room.mic[1], room.mic[2]);
        let grade = analyze_grade(
            ir_crop,
            cap.sample_rate,
            room_geom.volume_m3(),
            room_geom.speed_of_sound,
            spk.dist(&mic),
            Some(room_geom.sabine_rt60()),
            None,
        )
        .ok();

        let message = if cap.clipped {
            "Captured, but volume was a bit loud — turn down slightly and try again for best results.".to_string()
        } else if keep_filter {
            format!("Verified live through active filter on '{}' -> '{}'.", cap.output_device, cap.input_device)
        } else if is_verify {
            format!("Verified room change (SNR {snr_db:.1} dB) on '{}' -> '{}'.", cap.output_device, cap.input_device)
        } else {
            format!("Live sweep complete (SNR {snr_db:.1} dB) on '{}' -> '{}'.", cap.output_device, cap.input_device)
        };

        let mut scan = build_scan_from_curve(
            "measured_laptop_sweep",
            &room,
            &freqs,
            &mag_db,
            &anchored,
            &corrected_db,
            &corr,
            &before,
            &after,
            knobs.summary.clone(),
            drift_opt,
            nmp_mask,
            bsr_rattle,
            grade,
            Some(100.0),
            96,
            0,
            action_plan.clone(),
        );
        scan.metrics = Some(compute_measurement_metrics(
            &scan.freqs_hz,
            &scan.mag_db,
            &scan.target_db,
            &scan.corrected_db,
            None,
            Some(noise_floor_dbfs),
            Some(snr_db),
            None,
            false,
        ));

        let mut maybe_updated_corr = Some(corr.clone());
        if let Some(mut baseline) = existing_baseline {
            let ver_mag = interp_mag(&freqs, &mag_db, &baseline.freqs_hz);
            if let Ok(ver_score) = compute_sound_score(&baseline.freqs_hz, &ver_mag, &baseline.target_db) {
                let ver_rounded: Vec<f64> = ver_mag.into_iter().map(round2).collect();
                let prev_rep = baseline.metrics.as_ref().and_then(|m| m.repeatability_rms_db);
                let prev_nf = baseline.metrics.as_ref().and_then(|m| m.noise_floor_dbfs).or(Some(noise_floor_dbfs));
                let prev_snr = baseline.metrics.as_ref().and_then(|m| m.snr_db).or(Some(snr_db));
                let prev_uncal = baseline.metrics.as_ref().map(|m| m.uncalibrated_low_bass).unwrap_or(false);
                baseline.verified_mag_db = Some(ver_rounded.clone());
                baseline.verified_score_after = Some(ver_score);
                baseline.verified_source = Some("measured_laptop_sweep".to_string());
                baseline.metrics = Some(compute_measurement_metrics(
                    &baseline.freqs_hz,
                    &baseline.mag_db,
                    &baseline.target_db,
                    &baseline.corrected_db,
                    Some(&ver_rounded),
                    prev_nf,
                    prev_snr,
                    prev_rep,
                    prev_uncal,
                ));
                scan = baseline;
                maybe_updated_corr = None;
            }
        }

        let resp = CaptureSweepResponse {
            mode_used: "live".to_string(),
            sample_rate: cap.sample_rate,
            peak: cap.peak,
            clipped: cap.clipped,
            howling_tripped: cap.howling_tripped,
            message,
            score_before: scan.magic.sound_score.score,
            score_after: scan
                .verified_score_after
                .as_ref()
                .map(|s| s.score)
                .unwrap_or(after.score),
            drift_ppm: drift_opt,
            bark_quarantined_frames: 0,
            biquads: corr.channels[0].biquads.clone(),
            preamp_db: corr.preamp_db,
            sound_score: before,
            sound_score_after: after,
            analog_knobs_summary: knobs.summary,
            freqs_hz: freqs.iter().map(|&v| round2(v)).collect(),
            mag_db: mag_db.iter().map(|&v| round2(v)).collect(),
            target_db: anchored.iter().map(|&v| round2(v)).collect(),
            corrected_db: corrected_db.iter().map(|&v| round2(v)).collect(),
            action_plan,
            scan: scan.clone(),
        };

        Ok::<(CaptureSweepResponse, VirtualScanResponse, Option<CanonicalCorrection>, f64, f64), String>((
            resp,
            scan,
            maybe_updated_corr,
            noise_floor_dbfs,
            snr_db,
        ))
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e))?;

    let mut resp = resp;
    if !is_verify {
        let mut sess = state.session.write().await;
        let saved = record_saved_run(
            &mut sess,
            "Laptop Sweep",
            "measured_laptop_sweep",
            scan.clone(),
            Some(noise_floor_dbfs),
            Some(snr_db),
        );
        scan = saved.scan;
        resp.scan = scan.clone();
    } else {
        let mut sess = state.session.write().await;
        if let Some(active_id) = sess.active_run_id.clone() {
            if let Some(r) = sess.runs.iter_mut().find(|r| r.id == active_id) {
                if let Some(m) = scan.metrics.clone() {
                    r.metrics = m;
                }
                r.scan = scan.clone();
            }
            save_studio_session(&sess);
        }
    }

    *state.last_scan.write().await = Some(scan);
    if let Some(c) = corr {
        *state.last_correction.write().await = Some(c);
    }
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
    #[serde(default)]
    pub is_verification: bool,
    pub silence_s: Option<f64>,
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
    pub action_plan: ActionPlan,
    pub scan: VirtualScanResponse,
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

    let taste = *state.active_taste.read().await;
    let room = state.active_room.read().await.clone();
    let mic_cal = state.session.read().await.mic_cal.clone();
    let existing_baseline = if req.is_verification {
        state.last_scan.read().await.clone()
    } else {
        None
    };

    let (mut resp, mut scan, corr) = tokio::task::spawn_blocking(move || analyze_pcm_inner(&req, &taste, &room, mic_cal.as_ref()))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;

    if let Some(mut baseline) = existing_baseline {
        let ver_mag = interp_mag(&resp.freqs_hz, &resp.mag_db, &baseline.freqs_hz);
        if let Ok(ver_score) = compute_sound_score(&baseline.freqs_hz, &ver_mag, &baseline.target_db) {
            let ver_rounded: Vec<f64> = ver_mag.into_iter().map(round2).collect();
            let prev_nf = baseline.metrics.as_ref().and_then(|m| m.noise_floor_dbfs);
            let prev_snr = baseline.metrics.as_ref().and_then(|m| m.snr_db);
            let prev_rep = baseline.metrics.as_ref().and_then(|m| m.repeatability_rms_db);
            let prev_uncal = baseline.metrics.as_ref().map(|m| m.uncalibrated_low_bass).unwrap_or(false);
            baseline.verified_mag_db = Some(ver_rounded.clone());
            baseline.verified_score_after = Some(ver_score);
            baseline.verified_source = Some(resp.scan.data_source.clone());
            baseline.metrics = Some(compute_measurement_metrics(
                &baseline.freqs_hz,
                &baseline.mag_db,
                &baseline.target_db,
                &baseline.corrected_db,
                Some(&ver_rounded),
                prev_nf,
                prev_snr,
                prev_rep,
                prev_uncal,
            ));
            scan = baseline.clone();
            resp.scan = baseline;
            {
                let mut sess = state.session.write().await;
                if let Some(active_id) = sess.active_run_id.clone() {
                    if let Some(r) = sess.runs.iter_mut().find(|r| r.id == active_id) {
                        if let Some(m) = scan.metrics.clone() {
                            r.metrics = m;
                        }
                        r.scan = scan.clone();
                    }
                    save_studio_session(&sess);
                }
            }
            *state.last_scan.write().await = Some(scan);
            return Ok(Json(resp));
        }
    }

    let nf = scan.metrics.as_ref().and_then(|m| m.noise_floor_dbfs);
    let snr = scan.metrics.as_ref().and_then(|m| m.snr_db);
    let label_prefix = if scan.data_source == "measured_phone_sweep" {
        "Phone Sweep"
    } else {
        "Phone Mic"
    };
    {
        let mut sess = state.session.write().await;
        let saved = record_saved_run(&mut sess, label_prefix, &scan.data_source, scan.clone(), nf, snr);
        scan = saved.scan;
        resp.scan = scan.clone();
    }

    *state.last_scan.write().await = Some(scan);
    *state.last_correction.write().await = Some(corr);
    Ok(Json(resp))
}

fn analyze_pcm_inner(
    req: &AnalyzePcmRequest,
    taste: &TasteParams,
    room: &RoomProfile,
    mic_cal: Option<&MicCalibration>,
) -> Result<(AnalyzePcmResponse, VirtualScanResponse, CanonicalCorrection), String> {
    let fs = req.sample_rate.clamp(8_000, 192_000);
    let mic: Vec<f64> = req.pcm_mic.iter().map(|&v| v as f64).collect();
    let silence_s = req.silence_s.unwrap_or(1.0).clamp(0.0, 2.5);
    let silence_len = ((silence_s * fs as f64) as usize).min(mic.len() / 2);
    let (noise_floor_opt, signal_slice) = if silence_len >= 1024 {
        let (nf, _) = compute_level_dbfs(&mic[..silence_len]);
        (Some(nf), &mic[silence_len..])
    } else {
        (None, &mic[..])
    };
    let (rms_dbfs, peak_dbfs) = compute_level_dbfs(signal_slice);
    let mut snr_opt = noise_floor_opt.map(|nf| round2((rms_dbfs - nf).max(0.0)));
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

    let base_f_min = room.speaker_f_min_hz();
    let uncalibrated_low_bass = mic_cal.is_none() && base_f_min < 100.0;
    let f_min = if uncalibrated_low_bass {
        warnings.push(
            "Uncalibrated phone mic: bass below 100 Hz is skipped. Upload a mic .cal file in Step 1 for full bass correction."
                .to_string(),
        );
        base_f_min.max(100.0)
    } else {
        base_f_min
    };
    let nfft = if signal_slice.len() >= 4096 { 2048 } else { 1024 };

    let mut data_source = "measured_phone_mic".to_string();
    let mut drift_opt: Option<f64> = None;
    let mut nmp_mask_opt: Option<Vec<f64>> = None;
    let mut bsr_rattle_opt: Option<BsrRattleSummary> = None;
    let mut grade_opt: Option<GradeReport> = None;
    let mut room_knowledge_opt: Option<f64> = None;

    let (freqs_hz, mag_db, frames_kept, frames_quarantined) =
        if req.mode == "ess" && signal_slice.len() >= fs as usize {
            data_source = "measured_phone_sweep".to_string();
            let (_probe, ess_meta, tx_meta, _) = build_ess_probe_signal(fs);
            let inv = build_farina_inverse(None, &ess_meta);
            let min_drift_len = tx_meta.delta_n_tx + tx_meta.chirp_len / 2;
            let (ess_slice, ir, peak_idx) = if signal_slice.len() >= min_drift_len {
                let (aligned, drift_info) = estimate_and_correct_drift(signal_slice, &tx_meta, fs);
                let drift_ok = drift_info.aligned
                    && drift_info.drift_ppm.abs() <= 500.0
                    && drift_info.pre_peak > 1e-4
                    && drift_info.post_peak > 1e-4;
                if drift_ok {
                    drift_opt = Some(round2(drift_info.drift_ppm));
                    let s0 = tx_meta.ess_start.min(aligned.len());
                    let s1 = (s0 + tx_meta.ess_len + (0.3 * fs as f64) as usize).min(aligned.len());
                    let sl = &aligned[s0..s1];
                    let (ir_out, pk) = deconvolve_ess(sl, &inv);
                    (sl.to_vec(), ir_out, pk)
                } else {
                    let (ir_out, pk) = deconvolve_ess(signal_slice, &inv);
                    (signal_slice.to_vec(), ir_out, pk)
                }
            } else {
                let (ir_out, pk) = deconvolve_ess(signal_slice, &inv);
                (signal_slice.to_vec(), ir_out, pk)
            };

            let grid = log_freqs(96, f_min, 16_000.0);
            snr_opt = Some(compute_ir_snr_db(&ir, peak_idx, fs));
            let h_fdw = openschroeder_core::drc::fdw_response(&ir, peak_idx, fs as f64, &grid, 8.0, 0.25)
                .map_err(|e| e.to_string())?;
            let raw_db: Vec<f64> = h_fdw.iter().map(|c| 20.0 * c.norm().max(1e-12).log10()).collect();

            let crop_start = peak_idx.saturating_sub((0.015 * fs as f64) as usize);
            let crop_end = (peak_idx + (0.35 * fs as f64) as usize).min(ir.len());
            let ir_crop = &ir[crop_start..crop_end];

            let rattle = detect_bsr_rattle(&ess_slice[..ess_meta.n_samples.min(ess_slice.len())], &ir, &ess_meta, fs);
            bsr_rattle_opt = Some(BsrRattleSummary {
                detected: rattle.detected,
                crest_db_max: round2(rattle.crest_db_max),
                kurtosis_max: round2(rattle.kurtosis_max),
                f_exc_hz: rattle.f_exc_hz.map(round2),
                lag_ms: rattle.events.first().map(|e| round2(e.lag_ms)),
                extra_path_m: rattle.extra_path_m.map(round2),
                source_type: rattle.source_type.map(|s| match s {
                    RattleSource::SpeakerDefect => "SpeakerDefect".to_string(),
                    RattleSource::RoomRattle => "RoomRattle".to_string(),
                }),
                explanation: if rattle.detected {
                    format!("Rattle burst detected near {:.0} Hz.", rattle.f_exc_hz.unwrap_or(68.0))
                } else {
                    "Measured clean — no rattle bursts detected in your room.".to_string()
                },
            });

            let n_fft = (4 * ir_crop.len()).max(4096).next_power_of_two();
            nmp_mask_opt = cepstrum_min_phase_split(ir_crop, Some(n_fft)).ok().and_then(|(h_min_full, _)| {
                let half = n_fft / 2;
                let h_min_sub: Vec<_> = grid
                    .iter()
                    .map(|&f| {
                        let pos = (f * n_fft as f64 / fs as f64).clamp(0.0, half as f64);
                        let i0 = pos.floor() as usize;
                        let i1 = (i0 + 1).min(half);
                        let t = pos - i0 as f64;
                        h_min_full[i0] * (1.0 - t) + h_min_full[i1] * t
                    })
                    .collect();
                openschroeder_core::drc::nmp_null_mask(&grid, &h_fdw, &h_min_sub, None).ok()
            });

            let rg = RoomGeometry { lx: room.lx, ly: room.ly, lz: room.lz, ..RoomGeometry::default() };
            let spk = Vec3::new(room.speaker[0], room.speaker[1], room.speaker[2]);
            let mic_v = Vec3::new(room.mic[0], room.mic[1], room.mic[2]);
            grade_opt = analyze_grade(ir_crop, fs, rg.volume_m3(), rg.speed_of_sound, spk.dist(&mic_v), Some(rg.sabine_rt60()), None).ok();
            room_knowledge_opt = Some(100.0);

            (grid, raw_db, 96, 0)
        } else if req.mode == "music" && ref_opt.is_some() {
            let r = ref_opt.as_ref().unwrap();
            let ltf = music_ltw_transfer_function(r, signal_slice, fs, 12, 0.55);
            let mut pairs: Vec<(f64, f64)> = ltf
                .freqs
                .iter()
                .zip(ltf.mag_db.iter())
                .zip(ltf.valid.iter())
                .filter(|((&f, &m), &ok)| ok && f >= f_min && f <= 16_000.0 && m.is_finite())
                .map(|((&f, &m), _)| (f, m))
                .collect();
            if pairs.len() < 8 {
                pairs = ltf
                    .freqs
                    .iter()
                    .zip(ltf.mag_db.iter())
                    .filter(|(&f, &m)| f >= f_min && f <= 16_000.0 && m.is_finite())
                    .map(|(&f, &m)| (f, m))
                    .collect();
            }
            let fs_out: Vec<f64> = pairs.iter().map(|p| p.0).collect();
            let ms_out: Vec<f64> = pairs.iter().map(|p| p.1).collect();
            (fs_out, ms_out, ltf.valid.iter().filter(|&&v| v).count(), 0)
        } else {
            let mmm = lucky_mmm_stream(signal_slice, ref_opt.as_deref(), fs, nfft, 2.8);
            let mut fs_out = Vec::new();
            let mut ms_out = Vec::new();
            for (&f, &p) in mmm.freqs.iter().zip(mmm.psd.iter()) {
                if (f_min..=16_000.0).contains(&f) && p.is_finite() {
                    // Compensate -3.01 dB/oct pink-noise slope when no reference track is supplied.
                    let tilt_comp = if ref_opt.is_none() {
                        10.0 * (f / 1000.0).log10()
                    } else {
                        0.0
                    };
                    fs_out.push(f);
                    ms_out.push(10.0 * p.max(1e-18).log10() + tilt_comp);
                }
            }
            let grid = log_freqs(96, f_min, 16_000.0);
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
    let mut mag_norm: Vec<f64> = mag_db.iter().map(|&v| (v - offset).clamp(-24.0, 18.0)).collect();
    if let Some(cal) = mic_cal {
        apply_mic_cal(&freqs_hz, &mut mag_norm, cal);
        for v in &mut mag_norm {
            *v = v.clamp(-24.0, 18.0);
        }
    }

    let raw_target = taste.evaluate_curve_db(&freqs_hz);
    let (_off, anchored, _pa) = anchor_target_curve(&freqs_hz, &mag_norm, &raw_target, None, 4.0, 1.0)
        .map_err(|e| e.to_string())?;
    let corr = PerceptualDrcSolver::default()
        .solve(&freqs_hz, &mag_norm, &raw_target, fs, 10)
        .map_err(|e| e.to_string())?;
    let eq_db = sum_biquads_db(&corr.channels[0].biquads, &freqs_hz, fs as f64);
    let corrected_db: Vec<f64> = mag_norm.iter().zip(eq_db.iter()).map(|(m, d)| m + d).collect();

    let score_before = compute_sound_score(&freqs_hz, &mag_norm, &anchored).map_err(|e| e.to_string())?;
    let score_after = compute_sound_score(&freqs_hz, &corrected_db, &anchored).map_err(|e| e.to_string())?;
    let mut knobs = solve_analog_knobs(&freqs_hz, &mag_norm, &anchored).map_err(|e| e.to_string())?;
    knobs.summary = format_knob_advice(&knobs, &room.speaker_type);
    let action_plan = build_action_plan(room, &score_before, &score_after, &knobs, &corr, rms_dbfs, peak_dbfs, false);

    if action_plan.signal_quality != "good" {
        warnings.insert(0, action_plan.quality_hint.clone());
    }

    let jargon_clean = find_banned_jargon(&score_before.quick_win.title).is_empty()
        && find_banned_jargon(&score_before.quick_win.action).is_empty()
        && find_banned_jargon(&knobs.summary).is_empty()
        && action_plan
            .actions
            .iter()
            .all(|a| find_banned_jargon(&a.title).is_empty() && find_banned_jargon(&a.detail).is_empty());

    let mut scan = build_scan_from_curve(
        &data_source,
        room,
        &freqs_hz,
        &mag_norm,
        &anchored,
        &corrected_db,
        &corr,
        &score_before,
        &score_after,
        knobs.summary.clone(),
        drift_opt,
        nmp_mask_opt,
        bsr_rattle_opt,
        grade_opt,
        room_knowledge_opt,
        frames_kept,
        frames_quarantined,
        action_plan.clone(),
    );
    scan.metrics = Some(compute_measurement_metrics(
        &scan.freqs_hz,
        &scan.mag_db,
        &scan.target_db,
        &scan.corrected_db,
        None,
        noise_floor_opt,
        snr_opt,
        None,
        uncalibrated_low_bass,
    ));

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
            action_plan,
            scan: scan.clone(),
        },
        scan,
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
    pub profile_updated: bool,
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
    let taste = *state.active_taste.read().await;

    let (resp, maybe_corr) = tokio::task::spawn_blocking(move || {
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
        let mut valid_pairs: Vec<(f64, f64)> = Vec::new();

        for (((&f, &m), &c), &ok) in ltf
            .freqs
            .iter()
            .zip(ltf.mag_db.iter())
            .zip(ltf.coherence.iter())
            .zip(ltf.valid.iter())
        {
            coh_sum += c;
            if ok {
                valid_cnt += 1;
                if (35.0..=16_000.0).contains(&f) && m.is_finite() {
                    valid_pairs.push((f, m));
                }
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

        // If enough clean transfer-function bins locked, refresh the session DRC profile.
        let maybe_corr = if valid_pct >= 15.0 && valid_pairs.len() >= 8 {
            let f_valid: Vec<f64> = valid_pairs.iter().map(|p| p.0).collect();
            let m_valid: Vec<f64> = valid_pairs.iter().map(|p| p.1).collect();
            let grid = log_freqs(64, 40.0, 14_000.0);
            let mag = interp_mag(&f_valid, &m_valid, &grid);
            let mut mid: Vec<f64> = grid
                .iter()
                .zip(mag.iter())
                .filter(|(&f, _)| (400.0..=2000.0).contains(&f))
                .map(|(_, &v)| v)
                .collect();
            mid.sort_by(|a, b| a.total_cmp(b));
            let off = mid.get(mid.len() / 2).copied().unwrap_or(0.0);
            let mag_norm: Vec<f64> = mag.iter().map(|&v| (v - off).clamp(-18.0, 18.0)).collect();
            let target = taste.evaluate_curve_db(&grid);
            PerceptualDrcSolver::default()
                .solve(&grid, &mag_norm, &target, fs, 10)
                .ok()
        } else {
            None
        };
        let profile_updated = maybe_corr.is_some();

        let status_text = format!(
            "Listened to music · Bass {} · Vocals {} · Sparkle {}{}",
            if bass_locked { "locked" } else { "listening" },
            if vocals_locked { "locked" } else { "listening" },
            if treble_locked { "locked" } else { "listening" },
            if profile_updated { " · Profile updated!" } else { "" }
        );

        Ok::<(MusicTuneResponse, Option<CanonicalCorrection>), String>((
            MusicTuneResponse {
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
                profile_updated,
            },
            maybe_corr,
        ))
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e))?;

    if let Some(corr) = maybe_corr {
        *state.last_correction.write().await = Some(corr);
    }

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

// ---------------------------------------------------------------------------
// 6. Blind A/B Listening Test (5 Trials, Exact Binomial p-Value)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BlindAbSession {
    pub session_id: String,
    pub mode: String,
    pub total_trials: usize,
    pub current_trial: usize,
    pub a_is_filtered: Vec<bool>,
    pub filtered_wins: usize,
    pub raw_wins: usize,
    pub ties: usize,
    pub listened_a: bool,
    pub listened_b: bool,
}

#[derive(Debug, Deserialize, Default)]
pub struct AbStartRequest {
    pub mode: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct AbStartResponse {
    pub session_id: String,
    pub mode: String,
    pub total_trials: usize,
    pub current_trial: usize,
}

pub async fn api_ab_start(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AbStartRequest>,
) -> Json<AbStartResponse> {
    let mode = match req.mode.as_deref() {
        Some("pipewire") => "pipewire".to_string(),
        Some("stem") => "stem".to_string(),
        _ => {
            if matches!(state.backend, AudioBackendMode::Live) {
                "pipewire".to_string()
            } else {
                "stem".to_string()
            }
        }
    };
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    let mut seed = nanos ^ ((std::process::id() as u64) << 16) ^ 0x9E37_79B9_7F4A_7C15;
    let total_trials = 5;
    let mut a_is_filtered = Vec::with_capacity(total_trials);
    for _ in 0..total_trials {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        a_is_filtered.push(((seed >> 33) & 1) == 1);
    }
    let session_id = format!("ab_{nanos}");
    let sess = BlindAbSession {
        session_id: session_id.clone(),
        mode: mode.clone(),
        total_trials,
        current_trial: 0,
        a_is_filtered,
        filtered_wins: 0,
        raw_wins: 0,
        ties: 0,
        listened_a: false,
        listened_b: false,
    };
    *state.ab_session.write().await = Some(sess);
    Json(AbStartResponse {
        session_id,
        mode,
        total_trials,
        current_trial: 1,
    })
}

#[derive(Debug, Deserialize)]
pub struct AbListenRequest {
    pub choice: String,
}

#[derive(Debug, Serialize)]
pub struct AbListenResponse {
    pub active_label: String,
    pub trial: usize,
    pub mode: String,
    pub stem_url: Option<String>,
}

pub async fn api_ab_listen(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AbListenRequest>,
) -> Result<Json<AbListenResponse>, (StatusCode, String)> {
    let label = req.choice.trim().to_ascii_uppercase();
    if label != "A" && label != "B" {
        return Err((StatusCode::BAD_REQUEST, "Choice must be 'A' or 'B'.".to_string()));
    }
    let (mode, trial_num, is_filtered) = {
        let mut guard = state.ab_session.write().await;
        let sess = guard
            .as_mut()
            .ok_or_else(|| (StatusCode::BAD_REQUEST, "No blind test in progress.".to_string()))?;
        if sess.current_trial >= sess.total_trials {
            return Err((StatusCode::BAD_REQUEST, "Blind test already finished.".to_string()));
        }
        let a_filt = sess.a_is_filtered[sess.current_trial];
        let filt = if label == "A" { a_filt } else { !a_filt };
        if label == "A" {
            sess.listened_a = true;
        } else {
            sess.listened_b = true;
        }
        (sess.mode.clone(), sess.current_trial + 1, filt)
    };

    let stem_url = if mode == "pipewire" {
        let corr = state
            .last_correction
            .read()
            .await
            .clone()
            .unwrap_or_else(default_demo_correction);
        tokio::task::spawn_blocking(move || {
            if is_filtered {
                apply_pipewire_correction(&corr)
            } else {
                bypass_pipewire_correction()
            }
        })
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        None
    } else {
        let variant = if is_filtered { "after" } else { "before" };
        Some(format!("/api/audio/stem/walking_bass?variant={variant}"))
    };

    Ok(Json(AbListenResponse {
        active_label: label,
        trial: trial_num,
        mode,
        stem_url,
    }))
}

#[derive(Debug, Deserialize)]
pub struct AbVoteRequest {
    pub preferred: String,
}

#[derive(Debug, Serialize)]
pub struct AbVoteResponse {
    pub finished: bool,
    pub current_trial: usize,
    pub total_trials: usize,
    pub filtered_wins: usize,
    pub raw_wins: usize,
    pub ties: usize,
    pub p_value: Option<f64>,
    pub verdict: Option<String>,
}

pub async fn api_ab_vote(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AbVoteRequest>,
) -> Result<Json<AbVoteResponse>, (StatusCode, String)> {
    let pref = req.preferred.trim().to_ascii_lowercase();
    if pref != "a" && pref != "b" && pref != "same" {
        return Err((
            StatusCode::BAD_REQUEST,
            "preferred must be 'A', 'B', or 'same'.".to_string(),
        ));
    }

    let mut guard = state.ab_session.write().await;
    let sess = guard
        .as_mut()
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "No blind test in progress.".to_string()))?;
    if sess.current_trial >= sess.total_trials {
        return Err((StatusCode::BAD_REQUEST, "Blind test already finished.".to_string()));
    }

    let a_filt = sess.a_is_filtered[sess.current_trial];
    match pref.as_str() {
        "a" => {
            if a_filt {
                sess.filtered_wins += 1;
            } else {
                sess.raw_wins += 1;
            }
        }
        "b" => {
            if !a_filt {
                sess.filtered_wins += 1;
            } else {
                sess.raw_wins += 1;
            }
        }
        _ => sess.ties += 1,
    }
    sess.current_trial += 1;
    sess.listened_a = false;
    sess.listened_b = false;

    let finished = sess.current_trial >= sess.total_trials;
    if finished {
        let decided = sess.filtered_wins + sess.raw_wins;
        let p_value = if decided > 0 {
            openschroeder_core::preference::abx_binomial_p(sess.filtered_wins, decided)
                .ok()
                .map(|p| (p * 10000.0).round() / 10000.0)
        } else {
            None
        };
        let verdict = if let Some(p) = p_value {
            if sess.filtered_wins > sess.raw_wins && p < 0.05 {
                format!(
                    "Clear preference for the filtered sound ({}–{}, p = {p:.3}).",
                    sess.filtered_wins, sess.raw_wins
                )
            } else if sess.raw_wins > sess.filtered_wins {
                format!(
                    "You preferred the unmodified sound ({} raw vs {} filtered).",
                    sess.raw_wins, sess.filtered_wins
                )
            } else {
                format!(
                    "No clear preference yet ({} filtered, {} raw, {} tied).",
                    sess.filtered_wins, sess.raw_wins, sess.ties
                )
            }
        } else {
            "No clear preference yet — all trials were marked the same.".to_string()
        };
        Ok(Json(AbVoteResponse {
            finished: true,
            current_trial: sess.total_trials,
            total_trials: sess.total_trials,
            filtered_wins: sess.filtered_wins,
            raw_wins: sess.raw_wins,
            ties: sess.ties,
            p_value,
            verdict: Some(verdict),
        }))
    } else {
        Ok(Json(AbVoteResponse {
            finished: false,
            current_trial: sess.current_trial + 1,
            total_trials: sess.total_trials,
            filtered_wins: sess.filtered_wins,
            raw_wins: sess.raw_wins,
            ties: sess.ties,
            p_value: None,
            verdict: None,
        }))
    }
}
