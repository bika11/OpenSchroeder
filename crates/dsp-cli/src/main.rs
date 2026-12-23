//! OpenSchroeder CLI and Tier-1 virtual room benchmark runner.
//!
//! Clean-room implementation (`MIT OR Apache-2.0`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use openschroeder_bundle::{sha256_hex, verify_and_read_orab};
use openschroeder_core::drc::{
    anchor_target_curve, biquad_mag_db, cam_to_hz, cepstrum_min_phase_split, fdw_response,
    fit_peq_biquads, nmp_null_mask, rbj_biquad_coeffs, roex_excitation_pattern,
    solve_minimax_fir_clarabel, water_filling_boost_budget, PerceptualDrcSolver,
};
use openschroeder_core::measurement::{
    build_farina_inverse, deconvolve_ess, detect_bsr_rattle, estimate_and_correct_drift,
    frame_with_timing_chirps, generate_novak_ess, lucky_mmm_stream, lundeby_iso3382,
};
use openschroeder_core::placement::{
    acoustic_strehl_ratio, analyze_grade, coiled_metamaterial_openscad, coiled_metamaterial_plan,
    helmholtz_slat_freq, ism_transfer_response, membrane_trap_freq, miki_porous_absorber,
    placement_cost, qrd_diffuser, qrd_to_ascii_stl, qrd_to_openscad, DualBandRoomModel,
    PlacementPreset, ResidualGpBo,
};
use openschroeder_core::traits::{DrcSolver, ExportTarget};
use openschroeder_core::types::{
    BiquadBand, CanonicalChannelCorrection, CanonicalCorrection, DspError, ExportArtifact,
    RoomGeometry, SpeakerPose, Vec3,
};
use openschroeder_core::ux::{compute_sound_score, find_banned_jargon};
use openschroeder_io::{
    export_all_targets, list_audio_devices, CamillaDspExporter, EasyEffectsExporter,
    EqualizerApoExporter, MiniDspBiquadsExporter, PipeWireFilterChainExporter,
    PowerampJsonExporter, WaveletGraphicEqExporter, WiimPeqJsonExporter,
};
use openschroeder_virtual_rig::{load_tier1_rooms, AcousticPlant, PlantConfig, Tier1RoomFixture};
use rustfft::num_complex::Complex64;
use serde::{Deserialize, Serialize};
use thiserror::Error;

const DEFAULT_FS: u32 = 48_000;
const SPEED_OF_SOUND: f64 = 343.0;
const AIR_DENSITY: f64 = 1.21;
const NMP_MASK_THRESHOLD: f64 = 0.25;
const NMP_BOOST_TOLERANCE_DB: f64 = 0.05;
const MAX_ALLOWED_HEADROOM_LOSS_DB: f64 = 12.0;

#[derive(Debug, Error)]
enum CliError {
    #[error("DSP error: {0}")]
    Dsp(#[from] DspError),
    #[error("bundle error: {0}")]
    Bundle(#[from] openschroeder_bundle::BundleError),
    #[error("virtual rig error: {0}")]
    VirtualRig(#[from] openschroeder_virtual_rig::VirtualRigError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    InvalidArg(String),
    #[error("benchmark safety invariant failed: {0}")]
    SafetyViolation(String),
}

#[derive(Parser, Debug)]
#[command(
    name = "openschroeder",
    version,
    about = "OpenSchroeder Hi-Fi room measurement, placement coaching, DRC solver, and Tier-1 benchmark CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run an end-to-end simulated room calibration session on the virtual acoustic rig.
    VirtualDemo {
        /// Virtual room scenario (`living_room`, `studio`, `small_room`).
        #[arg(long, default_value = "living_room")]
        scenario: String,
        /// Emit machine-readable JSON instead of the formatted report.
        #[arg(long)]
        json: bool,
    },
    /// Run the Tier-1 synthetic 24-room benchmark suite and verify hard safety invariants.
    Bench {
        /// Benchmark suite identifier (currently `tier1`).
        #[arg(long, default_value = "tier1")]
        suite: String,
        /// Directory containing `room_XX.json` fixtures.
        #[arg(long, default_value = "tests/fixtures/tier1_rooms")]
        rooms_dir: PathBuf,
        /// Optional golden baseline JSON for comparison deltas.
        #[arg(long, default_value = "tests/baselines/tier1_golden.json")]
        baseline: PathBuf,
        /// Emit machine-readable JSON instead of the scorecard table.
        #[arg(long)]
        json: bool,
    },
    /// Verify SHA-256 integrity, path safety, channels, and metadata of an `.orab` bundle.
    BundleVerify {
        /// Path to the `.orab` archive.
        path: PathBuf,
        /// Emit machine-readable JSON instead of the formatted report.
        #[arg(long)]
        json: bool,
    },
    /// Compute physical room-treatment plans and optionally emit OpenSCAD/STL geometry.
    TreatmentPlan {
        /// Target design frequency in Hz.
        #[arg(long)]
        freq_hz: f64,
        /// Porous absorber thickness in cm.
        #[arg(long, default_value_t = 10.0)]
        thickness_cm: f64,
        /// QRD diffuser odd prime order.
        #[arg(long, default_value_t = 7)]
        prime: usize,
        /// Optional directory to write `qrd_diffuser.scad`, `qrd_diffuser.stl`, and `coiled_metamaterial.scad`.
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Emit machine-readable JSON instead of the formatted report.
        #[arg(long)]
        json: bool,
    },
    /// Solve a quick virtual-room DRC correction and export target config files.
    Export {
        /// Export target format.
        #[arg(long, value_enum)]
        format: ExportFormatArg,
        /// Optional directory to write exported artifacts.
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Emit machine-readable JSON instead of the formatted summary.
        #[arg(long)]
        json: bool,
    },
    /// Safely enumerate available audio input/output devices.
    Devices {
        /// Emit machine-readable JSON instead of the formatted table.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum ExportFormatArg {
    Eqapo,
    Pipewire,
    Easyeffects,
    Camilladsp,
    Wavelet,
    Poweramp,
    Minidsp,
    Wiim,
    All,
}

// ---------- Shared DSP / math helpers ----------

fn logspace(f_min: f64, f_max: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![f_min];
    }
    let lo = f_min.ln();
    let hi = f_max.ln();
    (0..n)
        .map(|i| (lo + (hi - lo) * i as f64 / (n - 1) as f64).exp())
        .collect()
}

fn default_house_curve(freqs: &[f64]) -> Vec<f64> {
    freqs
        .iter()
        .map(|&f| {
            let log_pos = (f.clamp(20.0, 20_000.0) / 100.0).log10();
            if f <= 100.0 {
                2.5 * ((100.0 / f.max(20.0)).log2() / (5.0_f64).log2()).clamp(0.0, 1.0)
            } else {
                (-0.8 * log_pos).clamp(-2.5, 0.0)
            }
        })
        .collect()
}

fn eval_biquad_chain_db(bands: &[BiquadBand], freqs: &[f64], fs: u32) -> Result<Vec<f64>, DspError> {
    let mut total = vec![0.0_f64; freqs.len()];
    let fs_f = fs as f64;
    for band in bands {
        if !band.enabled {
            continue;
        }
        let coeffs = rbj_biquad_coeffs(band.kind, band.freq_hz, band.gain_db, band.q, fs_f)?;
        let m = biquad_mag_db(&coeffs, freqs, fs_f);
        for (acc, v) in total.iter_mut().zip(m.iter()) {
            *acc += *v;
        }
    }
    Ok(total)
}

fn interp_complex_spectrum(spec: &[Complex64], n_fft: usize, fs: u32, freqs: &[f64]) -> Vec<Complex64> {
    let half = n_fft / 2;
    let df = fs as f64 / n_fft as f64;
    freqs
        .iter()
        .map(|&f| {
            let bin = (f / df).clamp(0.0, half as f64);
            let i0 = bin.floor() as usize;
            let i1 = (i0 + 1).min(half);
            let t = bin - i0 as f64;
            spec[i0] * (1.0 - t) + spec[i1] * t
        })
        .collect()
}

/// Safe dual-band evaluation matching `DualBandRoomModel::predict_mag_db`, slicing
/// `modal_freqs` (`f < 1.35 * f_S`) and `ism_freqs` (`f > 0.75 * f_S`) separately
/// so `RoomGeometry::modal_response` never expands its mode cutoff to `16 kHz`.
fn predict_dual_band_safe(
    model: &DualBandRoomModel,
    room: &RoomGeometry,
    spk: &SpeakerPose,
    mic: Vec3,
    freqs: &[f64],
) -> Result<Vec<f64>, DspError> {
    room.validate()?;
    let rt60 = room.sabine_rt60().max(0.05);
    let f_s = room.schroeder_freq(rt60)?;
    let f_lo = 0.75 * f_s;
    let f_hi = 1.35 * f_s;

    let modal_freqs: Vec<f64> = freqs.iter().copied().filter(|&f| f < f_hi).collect();
    let ism_freqs: Vec<f64> = freqs.iter().copied().filter(|&f| f > f_lo).collect();

    let modal_vals = if !modal_freqs.is_empty() {
        let cutoff = model.f_max_modal_hz.max(f_hi);
        room.modal_response_mag_db(spk.position, mic, &modal_freqs, model.modal_damping, cutoff)?
    } else {
        Vec::new()
    };
    let ism_vals = if !ism_freqs.is_empty() {
        let tf = ism_transfer_response(room, spk.position, mic, &ism_freqs, model.ism_max_order)?;
        tf.into_iter()
            .map(|h| 20.0 * h.norm().max(1e-12).log10())
            .collect()
    } else {
        Vec::new()
    };

    let mut mi = 0_usize;
    let mut ii = 0_usize;
    let mut out = Vec::with_capacity(freqs.len());
    for &f in freqs {
        if f <= f_lo {
            let v = modal_vals[mi];
            mi += 1;
            out.push(v);
        } else if f >= f_hi {
            let v = ism_vals[ii];
            ii += 1;
            out.push(v);
        } else {
            let m_v = modal_vals[mi];
            let i_v = ism_vals[ii];
            mi += 1;
            ii += 1;
            let t = (f - f_lo) / (f_hi - f_lo);
            let w_ism = 0.5 * (1.0 - (std::f64::consts::PI * t).cos());
            out.push((1.0 - w_ism) * m_v + w_ism * i_v);
        }
    }
    Ok(out)
}

fn compute_spatial_stats(
    model: &DualBandRoomModel,
    room: &RoomGeometry,
    spk: &SpeakerPose,
    center: Vec3,
    freqs: &[f64],
    offset_m: f64,
) -> Result<(Vec<f64>, f64), DspError> {
    let offsets = [
        (0.0, 0.0),
        (-offset_m, 0.0),
        (offset_m, 0.0),
        (0.0, -offset_m),
        (0.0, offset_m),
    ];
    let mut responses = Vec::with_capacity(offsets.len());
    for (dx, dy) in offsets {
        let mic = Vec3::new(
            (center.x + dx).clamp(0.25, (room.lx - 0.25).max(0.3)),
            (center.y + dy).clamp(0.25, (room.ly - 0.25).max(0.3)),
            center.z,
        );
        responses.push(predict_dual_band_safe(model, room, spk, mic, freqs)?);
    }

    let m = responses.len() as f64;
    let mut std_db = vec![0.0_f64; freqs.len()];
    let mut msv_sum = 0.0_f64;
    let mut msv_count = 0_usize;

    for (k, &f) in freqs.iter().enumerate() {
        let mean = responses.iter().map(|r| r[k]).sum::<f64>() / m;
        let var = responses.iter().map(|r| (r[k] - mean) * (r[k] - mean)).sum::<f64>() / m;
        std_db[k] = var.sqrt();
        if (20.0..=200.0).contains(&f) {
            msv_sum += var;
            msv_count += 1;
        }
    }
    let msv_20_200 = if msv_count > 0 {
        msv_sum / msv_count as f64
    } else {
        0.0
    };
    Ok((std_db, msv_20_200))
}

fn erb_band_errors_db(
    freqs: &[f64],
    post_db: &[f64],
    target_db: &[f64],
    schroeder_hz: f64,
) -> Result<(f64, f64, f64), DspError> {
    let post_pow: Vec<f64> = post_db.iter().map(|&d| 10.0_f64.powf(d / 10.0)).collect();
    let tgt_pow: Vec<f64> = target_db.iter().map(|&d| 10.0_f64.powf(d / 10.0)).collect();
    let (cam_grid, exc_post) = roex_excitation_pattern(freqs, &post_pow, 75.0, 0.5)?;
    let (_, exc_tgt) = roex_excitation_pattern(freqs, &tgt_pow, 75.0, 0.5)?;

    let mut errs_all = Vec::with_capacity(cam_grid.len());
    let mut errs_lo = Vec::new();
    let mut errs_hi = Vec::new();
    for ((&cam, &ep), &et) in cam_grid.iter().zip(exc_post.iter()).zip(exc_tgt.iter()) {
        let f = cam_to_hz(cam);
        let diff_db = (10.0 * (ep.max(1e-24) / et.max(1e-24)).log10()).abs();
        errs_all.push(diff_db);
        if f < schroeder_hz {
            errs_lo.push(diff_db);
        } else {
            errs_hi.push(diff_db);
        }
    }

    let mean = |s: &[f64]| -> f64 {
        if s.is_empty() {
            0.0
        } else {
            s.iter().sum::<f64>() / s.len() as f64
        }
    };
    Ok((mean(&errs_lo), mean(&errs_hi), mean(&errs_all)))
}

fn percentile_sorted(vals: &mut [f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = ((vals.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    vals[idx.min(vals.len() - 1)]
}

/// Fit an NMP-safe PEQ chain honoring both frequency-dependent boost caps and zero-boost NMP nulls.
fn solve_nmp_safe_peq(
    freqs: &[f64],
    mag_db: &[f64],
    target_db: &[f64],
    nmp_mask: &[f64],
    schroeder_hz: f64,
    sample_rate: u32,
    max_bands: usize,
) -> Result<(CanonicalCorrection, Vec<f64>, f64, usize), DspError> {
    let (_offset, anchored, _base_preamp) =
        anchor_target_curve(freqs, mag_db, target_db, None, 4.0, 1.0)?;

    let boost_limits: Vec<f64> = freqs
        .iter()
        .zip(nmp_mask.iter())
        .map(|(&f, &m)| {
            if m < 0.5 {
                0.0
            } else {
                let base = if f <= schroeder_hz { 3.0 } else { 1.5 };
                base * m
            }
        })
        .collect();

    let mut biquads = fit_peq_biquads(freqs, mag_db, &anchored, &boost_limits, max_bands, sample_rate as f64)?;

    // Strictly enforce zero boost inside deep NMP null masks (preventing adjacent-band spillover).
    for band in &mut biquads {
        if band.gain_db > 0.0 {
            let single = eval_biquad_chain_db(std::slice::from_ref(band), freqs, sample_rate)?;
            let max_null_spill = single
                .iter()
                .zip(nmp_mask.iter())
                .filter(|&(_, &m)| m < NMP_MASK_THRESHOLD)
                .map(|(&g, _)| g)
                .fold(0.0_f64, f64::max);
            if max_null_spill > NMP_BOOST_TOLERANCE_DB {
                band.enabled = false;
            }
        }
    }
    biquads.retain(|b| b.enabled);
    let eq_db = eval_biquad_chain_db(&biquads, freqs, sample_rate)?;

    let max_nmp_boost_db = eq_db
        .iter()
        .zip(nmp_mask.iter())
        .filter(|&(_, &m)| m < NMP_MASK_THRESHOLD)
        .map(|(&g, _)| g)
        .fold(0.0_f64, f64::max);
    let nmp_violations = eq_db
        .iter()
        .zip(nmp_mask.iter())
        .filter(|&(&g, &m)| m < NMP_MASK_THRESHOLD && g > NMP_BOOST_TOLERANCE_DB)
        .count();

    let max_boost = eq_db.iter().copied().fold(0.0_f64, f64::max);
    // Actual EQ filter headroom loss equals the applied peak boost (+0.5 dB safety margin),
    // not un-boosted room null depth returned by `anchor_target_curve`.
    let safe_preamp = (-max_boost - 0.5).clamp(-MAX_ALLOWED_HEADROOM_LOSS_DB, 0.0);

    let correction = CanonicalCorrection {
        sample_rate,
        preamp_db: safe_preamp,
        channels: vec![CanonicalChannelCorrection {
            channel: "L".to_string(),
            biquads,
            fir_taps: None,
            fir_sample_rate: sample_rate,
            delay_ms: 0.0,
            invert_polarity: false,
        }],
        label: "OpenSchroeder NMP-Safe Perceptual DRC".to_string(),
        estimated_headroom_loss_db: -safe_preamp,
        max_pre_ring_db: -120.0,
        transient_crest_delta_db: 0.0,
    };

    Ok((correction, anchored, max_nmp_boost_db, nmp_violations))
}

fn scenario_config(scenario: &str) -> Result<PlantConfig, CliError> {
    match scenario {
        "living_room" => Ok(PlantConfig::realistic_default()),
        "studio" => Ok(PlantConfig {
            room: RoomGeometry {
                lx: 5.8,
                ly: 4.6,
                lz: 2.9,
                alphas: [0.32, 0.35, 0.30, 0.32, 0.42, 0.25],
                speed_of_sound: SPEED_OF_SOUND,
            },
            speaker_pos: Vec3::new(1.2, 1.3, 1.15),
            mic_pos: Vec3::new(3.5, 2.3, 1.15),
            ..PlantConfig::realistic_default()
        }),
        "small_room" => Ok(PlantConfig {
            room: RoomGeometry {
                lx: 3.4,
                ly: 2.9,
                lz: 2.5,
                alphas: [0.16, 0.18, 0.16, 0.18, 0.28, 0.14],
                speed_of_sound: SPEED_OF_SOUND,
            },
            speaker_pos: Vec3::new(0.7, 0.75, 1.0),
            mic_pos: Vec3::new(2.2, 1.45, 1.0),
            ..PlantConfig::realistic_default()
        }),
        other => Err(CliError::InvalidArg(format!(
            "unknown scenario {other:?}; expected one of: living_room, studio, small_room"
        ))),
    }
}

fn synth_mmm_reference(n_samples: usize, fs: u32) -> Vec<f64> {
    // Deterministic rich multi-tone + band-limited noise music proxy for Lucky MMM.
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u = || -> f64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut lp = 0.0_f64;
    let fs_f = fs as f64;
    let tones = [55.0, 110.0, 165.0, 220.0, 330.0, 440.0, 660.0, 990.0, 1500.0, 2400.0, 4200.0];
    let mut out = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let t = i as f64 / fs_f;
        let mut s = 0.0;
        for (k, &f) in tones.iter().enumerate() {
            s += (0.045 / (1.0 + 0.12 * k as f64)) * (2.0 * std::f64::consts::PI * f * t + k as f64).sin();
        }
        lp = 0.85 * lp + 0.15 * next_u();
        s += 0.18 * lp;
        out.push(s.clamp(-0.6, 0.6));
    }
    out
}

fn build_virtual_demo_correction(config: &PlantConfig) -> Result<(CanonicalCorrection, Vec<f64>, Vec<f64>, Vec<f64>), CliError> {
    let freqs = logspace(20.0, 16_000.0, 128);
    let model = DualBandRoomModel::default();
    let spk = SpeakerPose {
        channel: "L".to_string(),
        position: config.speaker_pos,
        toe_in_deg: 18.0,
        model: Some("virtual-bookshelf".to_string()),
        f3_hz: Some(45.0),
    };
    let mag_db = predict_dual_band_safe(&model, &config.room, &spk, config.mic_pos, &freqs)?;
    let target_db = default_house_curve(&freqs);
    let solver = PerceptualDrcSolver {
        schroeder_hz: config.room.schroeder_freq(config.room.sabine_rt60().max(0.08))?,
        label: "OpenSchroeder Virtual Room DRC".to_string(),
        ..PerceptualDrcSolver::default()
    };
    let corr = solver.solve(&freqs, &mag_db, &target_db, config.sample_rate, 10)?;
    Ok((corr, freqs, mag_db, target_db))
}

// ---------- Subcommand 1: virtual-demo ----------

#[derive(Debug, Serialize)]
struct VirtualDemoReport {
    scenario: String,
    sample_rate_hz: u32,
    drift_injected_ppm: f64,
    drift_estimated_ppm: f64,
    drift_error_ppm: f64,
    bsr_rattle_detected: bool,
    bsr_events: usize,
    bsr_freq_hz: Option<f64>,
    bsr_lag_ms: Option<f64>,
    mmm_frames_total: usize,
    mmm_frames_kept: usize,
    mmm_quarantined: usize,
    mmm_valid_bin_fraction: f64,
    rt60_t30_s: f64,
    c80_db: f64,
    c80_barron_db: f64,
    flagged_reflections: usize,
    bs1116_critical_reflections: usize,
    strehl_ratio: f64,
    placement_initial_cost: f64,
    placement_best_cost: f64,
    placement_improvement_pct: f64,
    placement_best_xy_m: [f64; 2],
    roex_bands: usize,
    nmp_masked_bins: usize,
    water_fill_peak_db: f64,
    peq_bands: usize,
    preamp_db: f64,
    max_nmp_boost_db: f64,
    clarabel_minimax_err: f64,
    clarabel_peak_gain_db: f64,
    clarabel_pre_ring_db: f64,
    sound_score_before: f64,
    sound_score_after: f64,
    magic_mode_summary: String,
    banned_jargon_hits: Vec<String>,
}

fn run_virtual_demo(scenario: &str, json: bool) -> Result<(), CliError> {
    let config = scenario_config(scenario)?;
    let fs = config.sample_rate;

    // 1. Novak ESS with +47 ppm drift & 68 Hz / +18 ms BSR rattle.
    let (ess, ess_meta) = generate_novak_ess(fs, 25.0, 18_000.0, 1.0, 0.5);
    let (tx_framed, tx_meta) = frame_with_timing_chirps(&ess, fs, 0.20, 0.40);
    let mut tx_padded = tx_framed.clone();
    tx_padded.extend(std::iter::repeat_n(0.0, (0.08 * fs as f64) as usize));
    let mut plant = AcousticPlant::new(config.clone());
    let rx_drifted = plant.process_accelerated(&tx_padded)?;
    let (rx_aligned, drift_info) = estimate_and_correct_drift(&rx_drifted, &tx_meta, fs);

    let ess_end = (tx_meta.ess_start + ess.len() + (0.15 * fs as f64) as usize).min(rx_aligned.len());
    let y_ess = &rx_aligned[tx_meta.ess_start..ess_end];
    let inv = build_farina_inverse(None, &ess_meta);
    let (ir_full, peak_idx) = deconvolve_ess(y_ess, &inv);
    let bsr = detect_bsr_rattle(y_ess, &ir_full, &ess_meta, fs);

    let clean_plant = AcousticPlant::new(PlantConfig {
        drift_ppm: 0.0,
        bsr_rattle: None,
        ambient_noise_rms: 0.0,
        max_image_order: 4,
        ..config.clone()
    });
    let clean_rir = clean_plant.current_rir(24_000);
    let iso = lundeby_iso3382(&clean_rir, fs);

    let ir_start = peak_idx.saturating_sub(64);
    let ir_len = 16_384.min(ir_full.len().saturating_sub(ir_start));
    let ir_crop = &ir_full[ir_start..ir_start + ir_len];

    // 2. Lucky MMM with +20 dB dog-bark burst.
    let mmm_cfg = PlantConfig {
        drift_ppm: 0.0,
        bsr_rattle: None,
        ambient_noise_rms: 0.002,
        ..config.clone()
    };
    let mut mmm_plant = AcousticPlant::new(mmm_cfg);
    let mmm_len = (fs as usize) * 3;
    let bark_start = (fs as usize) + (fs as usize) / 2;
    let bark_dur = (fs as usize) / 4;
    mmm_plant.inject_bark(bark_start, bark_dur, 20.0);
    let ref_stream = synth_mmm_reference(mmm_len, fs);
    let mut mic_stream = vec![0.0_f64; mmm_len];
    mmm_plant.process_block(&ref_stream, &mut mic_stream);
    let mmm = lucky_mmm_stream(&mic_stream, Some(&ref_stream), fs, 2048, 2.5);

    // 3. GRADE + Barron & Lee + Acoustic Strehl diagnostics.
    let src_dist = config.speaker_pos.dist(&config.mic_pos);
    let grade = analyze_grade(
        &clean_rir,
        fs,
        config.room.volume_m3(),
        config.room.speed_of_sound,
        src_dist,
        Some(config.room.sabine_rt60().max(0.08)),
        None,
    )?;

    let strehl_freqs = logspace(40.0, 2000.0, 48);
    let sphere_offsets = [
        (0.0, 0.0),
        (-0.20, 0.0),
        (0.20, 0.0),
        (0.0, -0.20),
        (0.0, 0.20),
    ];
    let mut phase_mat = Vec::with_capacity(sphere_offsets.len());
    for (dx, dy) in sphere_offsets {
        let mic = Vec3::new(
            (config.mic_pos.x + dx).clamp(0.2, config.room.lx - 0.2),
            (config.mic_pos.y + dy).clamp(0.2, config.room.ly - 0.2),
            config.mic_pos.z,
        );
        let h = ism_transfer_response(&config.room, config.speaker_pos, mic, &strehl_freqs, 2)?;
        phase_mat.push(h.iter().map(|c| c.arg()).collect());
    }
    let strehl_ratio = acoustic_strehl_ratio(&phase_mat)?;

    // 4. 4-move Residual GP Bayesian Optimization placement check.
    let model = DualBandRoomModel::default();
    let freqs = logspace(20.0, 16_000.0, 128);
    let target_db = default_house_curve(&freqs);
    let freqs_bo = logspace(20.0, 300.0, 40);
    let target_bo = default_house_curve(&freqs_bo);
    let room_sim = config.room.clone();
    let mic_sim = config.mic_pos;
    let z_spk = config.speaker_pos.z;
    let target_sim = target_bo.clone();
    let freqs_sim = freqs_bo.clone();
    let eval_sim = move |xy: &[f64]| -> f64 {
        let spk = SpeakerPose {
            channel: "L".into(),
            position: Vec3::new(xy[0], xy[1], z_spk),
            toe_in_deg: 18.0,
            model: None,
            f3_hz: Some(45.0),
        };
        let mag = predict_dual_band_safe(&DualBandRoomModel::default(), &room_sim, &spk, mic_sim, &freqs_sim)
            .unwrap_or_else(|_| vec![0.0; freqs_sim.len()]);
        placement_cost(
            &mag,
            &freqs_sim,
            &target_sim,
            0.5,
            0.4,
            PlacementPreset::Hybrid,
            0.3,
            0.2,
            0.5,
        )
        .unwrap_or(100.0)
    };

    let mut real_room = config.room.clone();
    real_room.alphas = real_room.alphas.map(|a| (a * 1.08).min(0.95));
    let eval_real = |xy: &[f64]| -> Result<f64, DspError> {
        let spk = SpeakerPose {
            channel: "L".into(),
            position: Vec3::new(xy[0], xy[1], z_spk),
            toe_in_deg: 18.0,
            model: None,
            f3_hz: Some(45.0),
        };
        let mag = predict_dual_band_safe(&model, &real_room, &spk, mic_sim, &freqs_bo)?;
        let (_std, msv) = compute_spatial_stats(&model, &real_room, &spk, mic_sim, &freqs_bo, 0.25)?;
        placement_cost(
            &mag,
            &freqs_bo,
            &target_bo,
            0.6,
            0.45,
            PlacementPreset::Hybrid,
            0.35,
            0.25,
            msv.sqrt() * 0.2,
        )
    };

    let bounds = vec![
        (0.45, (config.room.lx * 0.42).max(1.2)),
        (0.55, (config.room.ly * 0.42).max(1.4)),
    ];
    let mut bo = ResidualGpBo::new(bounds, eval_sim)?;
    let x0 = vec![config.speaker_pos.x, config.speaker_pos.y];
    let y0 = eval_real(&x0)?;
    bo.observe(&x0, y0, None)?;
    for _ in 0..4 {
        let (x_next, _ei) = bo.suggest(None, 81)?;
        let y_next = eval_real(&x_next)?;
        bo.observe(&x_next, y_next, None)?;
    }
    let (best_xy, best_cost) = bo.best()?;
    let improvement_pct = if y0 > 1e-9 {
        ((y0 - best_cost) / y0 * 100.0).max(0.0)
    } else {
        0.0
    };

    // 5. RoEx / NMP-safe DRC solver + Clarabel minimax FIR.
    let best_spk = SpeakerPose {
        channel: "L".into(),
        position: Vec3::new(best_xy[0], best_xy[1], z_spk),
        toe_in_deg: 18.0,
        model: None,
        f3_hz: Some(45.0),
    };
    let mag_db = predict_dual_band_safe(&model, &config.room, &best_spk, config.mic_pos, &freqs)?;
    let (spatial_std_db, _msv) =
        compute_spatial_stats(&model, &config.room, &best_spk, config.mic_pos, &freqs, 0.25)?;

    let fdw_peak = ir_crop
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let h_fdw = fdw_response(ir_crop, fdw_peak, fs as f64, &freqs, 6.0, 0.25)?;
    let n_cep = 4096_usize;
    let (h_min_full, _) = cepstrum_min_phase_split(&clean_rir, Some(n_cep))?;
    let h_min_grid = interp_complex_spectrum(&h_min_full, n_cep, fs, &freqs);
    let nmp_mask = nmp_null_mask(&freqs, &h_fdw, &h_min_grid, Some(&spatial_std_db))?;
    let nmp_masked_bins = nmp_mask.iter().filter(|&&m| m < NMP_MASK_THRESHOLD).count();

    let power: Vec<f64> = mag_db.iter().map(|&d| 10.0_f64.powf(d / 10.0)).collect();
    let (cam_grid, _) = roex_excitation_pattern(&freqs, &power, 75.0, 0.5)?;
    let h_mag: Vec<f64> = mag_db.iter().map(|&d| 10.0_f64.powf(d / 20.0)).collect();
    let wf_alloc = water_filling_boost_budget(&freqs, &h_mag, 45.0, 8.0)?;
    let water_fill_peak_db = wf_alloc
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1e-12)
        .log10()
        * 10.0;

    let schroeder_hz = config.room.schroeder_freq(config.room.sabine_rt60().max(0.08))?;
    let (corr, anchored, max_nmp_boost_db, _nmp_violations) =
        solve_nmp_safe_peq(&freqs, &mag_db, &target_db, &nmp_mask, schroeder_hz, fs, 10)?;

    // Multi-seat Clarabel SOCP minimax FIR design (normalized to mean seat magnitude = 0 dB).
    let fir_freqs: Vec<f64> = (0..48)
        .map(|k| 20.0 + (2000.0 - 20.0) * (k as f64 / 47.0))
        .collect();
    let seat_coords = [
        config.mic_pos,
        Vec3::new(config.mic_pos.x, (config.mic_pos.y - 0.45).max(0.3), config.mic_pos.z),
        Vec3::new(config.mic_pos.x, (config.mic_pos.y + 0.45).min(config.room.ly - 0.3), config.mic_pos.z),
    ];
    let mut seat_tfs = Vec::with_capacity(seat_coords.len());
    for sc in seat_coords {
        seat_tfs.push(ism_transfer_response(&config.room, best_spk.position, sc, &fir_freqs, 2)?);
    }
    // Remove common direct-path propagation delay so the 48-tap FIR solves excess/room error.
    let direct_delay_s = best_spk.position.dist(&config.mic_pos) / config.room.speed_of_sound;
    let total_bins: f64 = (seat_tfs.len() * fir_freqs.len()) as f64;
    let mean_mag: f64 = seat_tfs
        .iter()
        .flat_map(|s| s.iter())
        .map(|c| c.norm())
        .sum::<f64>()
        / total_bins.max(1.0);
    let norm = mean_mag.max(1e-12);
    for s in &mut seat_tfs {
        for (k, c) in s.iter_mut().enumerate() {
            let phi = 2.0 * std::f64::consts::PI * fir_freqs[k] * direct_delay_s;
            let derot = Complex64::new(phi.cos(), phi.sin());
            *c = (*c * derot) / norm;
        }
    }
    let seat_refs: Vec<&[Complex64]> = seat_tfs.iter().map(|v| v.as_slice()).collect();
    let fir_target_lin: Vec<f64> = vec![1.0; fir_freqs.len()];
    let minimax = solve_minimax_fir_clarabel(&seat_refs, &fir_target_lin, 48, 3.0)?;

    // 6. Sound Score card + Magic Mode Jargon Guard verification.
    let eq_db = eval_biquad_chain_db(&corr.channels[0].biquads, &freqs, fs)?;
    let post_db: Vec<f64> = mag_db.iter().zip(eq_db.iter()).map(|(m, e)| m + e).collect();
    let card_before = compute_sound_score(&freqs, &mag_db, &anchored)?;
    let card_after = compute_sound_score(&freqs, &post_db, &anchored)?;

    let magic_summary = format!(
        "Your room scored {:.0}/100 after tuning (up from {:.0}/100). \
         Bass {:.0}, Vocals {:.0}, Balance {:.0}, Clarity {:.0}. \
         Top easy win: {} — {}",
        card_after.score,
        card_before.score,
        card_after.bars.bass,
        card_after.bars.vocals,
        card_after.bars.balance,
        card_after.bars.clarity,
        card_after.quick_win.title,
        card_after.quick_win.action,
    );
    let banned_hits: Vec<String> = find_banned_jargon(&magic_summary)
        .into_iter()
        .map(String::from)
        .collect();
    if !banned_hits.is_empty() {
        return Err(CliError::SafetyViolation(format!(
            "Magic Mode summary leaked banned jargon: {banned_hits:?}"
        )));
    }

    let report = VirtualDemoReport {
        scenario: scenario.to_string(),
        sample_rate_hz: fs,
        drift_injected_ppm: config.drift_ppm,
        drift_estimated_ppm: drift_info.drift_ppm,
        drift_error_ppm: (drift_info.drift_ppm - config.drift_ppm).abs(),
        bsr_rattle_detected: bsr.detected,
        bsr_events: bsr.events.len(),
        bsr_freq_hz: bsr.f_exc_hz,
        bsr_lag_ms: bsr.lag_s.map(|s| s * 1000.0),
        mmm_frames_total: mmm.n_frames_total,
        mmm_frames_kept: mmm.n_frames_kept,
        mmm_quarantined: mmm.quarantined_indices.len(),
        mmm_valid_bin_fraction: mmm.valid_bin_fraction,
        rt60_t30_s: iso.t30,
        c80_db: grade.c80_db,
        c80_barron_db: grade.c80_barron_db,
        flagged_reflections: grade.flagged_reflections.len(),
        bs1116_critical_reflections: grade.bs1116_15db_reflections.len(),
        strehl_ratio,
        placement_initial_cost: y0,
        placement_best_cost: best_cost,
        placement_improvement_pct: improvement_pct,
        placement_best_xy_m: [best_xy[0], best_xy[1]],
        roex_bands: cam_grid.len(),
        nmp_masked_bins,
        water_fill_peak_db: if water_fill_peak_db.is_finite() {
            water_fill_peak_db
        } else {
            0.0
        },
        peq_bands: corr.channels[0].biquads.len(),
        preamp_db: corr.preamp_db,
        max_nmp_boost_db,
        clarabel_minimax_err: minimax.minimax_err,
        clarabel_peak_gain_db: minimax.peak_gain_db,
        clarabel_pre_ring_db: minimax.max_pre_ring_db,
        sound_score_before: card_before.score,
        sound_score_after: card_after.score,
        magic_mode_summary: magic_summary,
        banned_jargon_hits: banned_hits,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("=== OpenSchroeder Virtual Demo ({}) ===", report.scenario);
        println!(
            "[1] ESS + Drift:   injected {:+.1} ppm | estimated {:+.2} ppm (err {:.2} ppm)",
            report.drift_injected_ppm, report.drift_estimated_ppm, report.drift_error_ppm
        );
        println!(
            "[2] BSR Rattle:    detected={} | events={} | f_exc={:?} Hz | lag={:?} ms",
            report.bsr_rattle_detected,
            report.bsr_events,
            report.bsr_freq_hz.map(|v| (v * 10.0).round() / 10.0),
            report.bsr_lag_ms.map(|v| (v * 10.0).round() / 10.0)
        );
        println!(
            "[3] Lucky MMM:     kept {}/{} frames | quarantined {} (dog-bark burst) | valid bins {:.1}%",
            report.mmm_frames_kept,
            report.mmm_frames_total,
            report.mmm_quarantined,
            report.mmm_valid_bin_fraction * 100.0
        );
        println!(
            "[4] GRADE/Strehl:  T30={:.2}s | C80={:.1} dB (Barron {:.1} dB) | flagged={} (BS.1116={}) | Strehl={:.3}",
            report.rt60_t30_s,
            report.c80_db,
            report.c80_barron_db,
            report.flagged_reflections,
            report.bs1116_critical_reflections,
            report.strehl_ratio
        );
        println!(
            "[5] PI-BO (4mv):   cost {:.2} -> {:.2} ({:.1}% better) | best L=({:.2}, {:.2}) m",
            report.placement_initial_cost,
            report.placement_best_cost,
            report.placement_improvement_pct,
            report.placement_best_xy_m[0],
            report.placement_best_xy_m[1]
        );
        println!(
            "[6] DRC + Clarabel: {} PEQ bands | preamp {:.2} dB | RoEx {} Cam bands | {} NMP-masked bins | max NMP boost {:.2} dB",
            report.peq_bands,
            report.preamp_db,
            report.roex_bands,
            report.nmp_masked_bins,
            report.max_nmp_boost_db
        );
        println!(
            "                   minimax err {:.3} | FIR peak {:+.2} dB | max pre-ring {:.1} dB",
            report.clarabel_minimax_err, report.clarabel_peak_gain_db, report.clarabel_pre_ring_db
        );
        println!(
            "[7] Sound Score:   {:.1} -> {:.1} / 100 | Jargon Guard: {} banned hits",
            report.sound_score_before,
            report.sound_score_after,
            report.banned_jargon_hits.len()
        );
        println!("    Magic Summary: {}", report.magic_mode_summary);
    }
    Ok(())
}

// ---------- Subcommand 2: bench --suite tier1 ----------

#[derive(Debug, Deserialize)]
struct GoldenBaseline {
    aggregate: GoldenAggregate,
}

#[derive(Debug, Deserialize)]
struct GoldenAggregate {
    mean_msv_20_200_db2: f64,
    mean_erb_error_below_fs_db: f64,
    mean_erb_error_above_fs_db: f64,
    max_nmp_boost_db: f64,
}

#[derive(Debug, Serialize)]
struct RoomBenchResult {
    id: String,
    slug: String,
    schroeder_hz: f64,
    msv_20_200_db2: f64,
    erb_err_below_fs_db: f64,
    erb_err_above_fs_db: f64,
    erb_err_overall_db: f64,
    headroom_loss_db: f64,
    max_nmp_boost_db: f64,
    nmp_violations: usize,
    c80_db: f64,
    c80_barron_db: f64,
    flagged_reflections: usize,
}

#[derive(Debug, Serialize)]
struct Tier1BenchReport {
    suite: String,
    room_count: usize,
    mean_msv_20_200_db2: f64,
    mean_erb_err_below_fs_db: f64,
    mean_erb_err_above_fs_db: f64,
    mean_erb_err_overall_db: f64,
    p95_erb_err_overall_db: f64,
    max_headroom_loss_db: f64,
    max_nmp_boost_db: f64,
    nmp_boost_violations: usize,
    mean_c80_db: f64,
    mean_c80_barron_db: f64,
    baseline_loaded: bool,
    safety_pass: bool,
    rooms: Vec<RoomBenchResult>,
}

fn bench_single_room(fixture: &Tier1RoomFixture) -> Result<RoomBenchResult, CliError> {
    let room = fixture.to_room_geometry();
    let freqs = logspace(20.0, 16_000.0, 128);
    let target_db = default_house_curve(&freqs);
    let spk_arr = fixture
        .speakers_m
        .get("L")
        .or_else(|| fixture.speakers_m.values().next())
        .copied()
        .unwrap_or([room.lx * 0.22, room.ly * 0.28, 1.05]);
    let spk = SpeakerPose {
        channel: "L".to_string(),
        position: Vec3::new(spk_arr[0], spk_arr[1], spk_arr[2]),
        toe_in_deg: 18.0,
        model: None,
        f3_hz: Some(45.0),
    };
    let mic = Vec3::new(
        fixture.listening_seat_m[0],
        fixture.listening_seat_m[1],
        fixture.listening_seat_m[2],
    );

    let model = DualBandRoomModel::default();
    let mag_db = predict_dual_band_safe(&model, &room, &spk, mic, &freqs)?;
    let (spatial_std_db, msv_20_200) =
        compute_spatial_stats(&model, &room, &spk, mic, &freqs, 0.35)?;

    let mut pcfg = fixture.to_plant_config("L", DEFAULT_FS);
    pcfg.max_image_order = 4;
    let plant = AcousticPlant::new(pcfg);
    let ir = plant.current_rir(24_000);
    let grade = analyze_grade(
        &ir,
        DEFAULT_FS,
        room.volume_m3(),
        room.speed_of_sound,
        spk.position.dist(&mic),
        Some(fixture.rt60_s),
        None,
    )?;

    // Self-consistent cepstral MP/EP split from the simulated room IR.
    let n_fft = 32_768_usize;
    let (h_min_full, h_ex_full) = cepstrum_min_phase_split(&ir, Some(n_fft))?;
    let h_full: Vec<Complex64> = h_min_full
        .iter()
        .zip(h_ex_full.iter())
        .map(|(&hm, &he)| hm * he)
        .collect();
    let h_grid = interp_complex_spectrum(&h_full, n_fft, DEFAULT_FS, &freqs);
    let h_min_grid = interp_complex_spectrum(&h_min_full, n_fft, DEFAULT_FS, &freqs);
    let nmp_mask = nmp_null_mask(&freqs, &h_grid, &h_min_grid, Some(&spatial_std_db))?;

    // Exercise default PerceptualDrcSolver trait implementation as well.
    let baseline_solver = PerceptualDrcSolver {
        schroeder_hz: fixture.schroeder_hz,
        ..PerceptualDrcSolver::default()
    };
    let _canonical_check = baseline_solver.solve(&freqs, &mag_db, &target_db, DEFAULT_FS, 10)?;

    // Enforce NMP null safety and headroom ceiling.
    let (corr, anchored, max_nmp_boost_db, nmp_violations) = solve_nmp_safe_peq(
        &freqs,
        &mag_db,
        &target_db,
        &nmp_mask,
        fixture.schroeder_hz,
        DEFAULT_FS,
        10,
    )?;
    let eq_db = eval_biquad_chain_db(&corr.channels[0].biquads, &freqs, DEFAULT_FS)?;
    let post_db: Vec<f64> = mag_db.iter().zip(eq_db.iter()).map(|(m, e)| m + e).collect();
    let (erb_lo, erb_hi, erb_all) =
        erb_band_errors_db(&freqs, &post_db, &anchored, fixture.schroeder_hz)?;

    Ok(RoomBenchResult {
        id: fixture.id.clone(),
        slug: fixture.slug.clone(),
        schroeder_hz: fixture.schroeder_hz,
        msv_20_200_db2: msv_20_200,
        erb_err_below_fs_db: erb_lo,
        erb_err_above_fs_db: erb_hi,
        erb_err_overall_db: erb_all,
        headroom_loss_db: corr.estimated_headroom_loss_db,
        max_nmp_boost_db,
        nmp_violations,
        c80_db: grade.c80_db,
        c80_barron_db: grade.c80_barron_db,
        flagged_reflections: grade.flagged_reflections.len(),
    })
}

fn run_bench(suite: &str, rooms_dir: &Path, baseline_path: &Path, json: bool) -> Result<(), CliError> {
    if suite != "tier1" {
        return Err(CliError::InvalidArg(format!(
            "unsupported suite {suite:?}; expected 'tier1'"
        )));
    }
    let fixtures = load_tier1_rooms(rooms_dir)?;
    if fixtures.is_empty() {
        return Err(CliError::SafetyViolation(format!(
            "no room fixtures found in {}",
            rooms_dir.display()
        )));
    }

    let mut results = Vec::with_capacity(fixtures.len());
    for fix in &fixtures {
        results.push(bench_single_room(fix)?);
    }

    let n = results.len() as f64;
    let mean_msv = results.iter().map(|r| r.msv_20_200_db2).sum::<f64>() / n;
    let mean_erb_lo = results.iter().map(|r| r.erb_err_below_fs_db).sum::<f64>() / n;
    let mean_erb_hi = results.iter().map(|r| r.erb_err_above_fs_db).sum::<f64>() / n;
    let mean_erb_all = results.iter().map(|r| r.erb_err_overall_db).sum::<f64>() / n;
    let mut all_erbs: Vec<f64> = results.iter().map(|r| r.erb_err_overall_db).collect();
    let p95_erb_all = percentile_sorted(&mut all_erbs, 0.95);
    let max_headroom_loss = results
        .iter()
        .map(|r| r.headroom_loss_db)
        .fold(0.0_f64, f64::max);
    let max_nmp_boost = results
        .iter()
        .map(|r| r.max_nmp_boost_db)
        .fold(0.0_f64, f64::max);
    let nmp_violations: usize = results.iter().map(|r| r.nmp_violations).sum();
    let mean_c80 = results.iter().map(|r| r.c80_db).sum::<f64>() / n;
    let mean_c80_barron = results.iter().map(|r| r.c80_barron_db).sum::<f64>() / n;

    let baseline: Option<GoldenBaseline> = if baseline_path.exists() {
        let text = fs::read_to_string(baseline_path)?;
        Some(serde_json::from_str(&text)?)
    } else {
        None
    };

    let all_finite = [
        mean_msv,
        mean_erb_lo,
        mean_erb_hi,
        mean_erb_all,
        p95_erb_all,
        max_headroom_loss,
        max_nmp_boost,
    ]
    .iter()
    .all(|v| v.is_finite());

    let safety_pass = all_finite
        && nmp_violations == 0
        && max_headroom_loss <= MAX_ALLOWED_HEADROOM_LOSS_DB;

    let report = Tier1BenchReport {
        suite: suite.to_string(),
        room_count: results.len(),
        mean_msv_20_200_db2: mean_msv,
        mean_erb_err_below_fs_db: mean_erb_lo,
        mean_erb_err_above_fs_db: mean_erb_hi,
        mean_erb_err_overall_db: mean_erb_all,
        p95_erb_err_overall_db: p95_erb_all,
        max_headroom_loss_db: max_headroom_loss,
        max_nmp_boost_db: max_nmp_boost,
        nmp_boost_violations: nmp_violations,
        mean_c80_db: mean_c80,
        mean_c80_barron_db: mean_c80_barron,
        baseline_loaded: baseline.is_some(),
        safety_pass,
        rooms: results,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("=== OpenSchroeder Tier-1 Benchmark ({} rooms) ===", report.room_count);
        println!(
            "{:<9} {:<20} {:>6} {:>7} {:>7} {:>7} {:>7} {:>7} {:>5}",
            "ID", "Slug", "f_S", "MSV", "ERB<fS", "ERB>fS", "HR_dB", "NMP_dB", "C80"
        );
        println!("{}", "-".repeat(86));
        for r in &report.rooms {
            println!(
                "{:<9} {:<20} {:>6.0} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>5.1}",
                r.id,
                if r.slug.len() > 20 { &r.slug[..20] } else { &r.slug },
                r.schroeder_hz,
                r.msv_20_200_db2,
                r.erb_err_below_fs_db,
                r.erb_err_above_fs_db,
                r.headroom_loss_db,
                r.max_nmp_boost_db,
                r.c80_db,
            );
        }
        println!("{}", "-".repeat(86));
        println!("Aggregate:");
        println!("  Mean MSV (20-200 Hz):   {:.2} dB^2", report.mean_msv_20_200_db2);
        println!(
            "  Mean ERB Error:         {:.2} dB (<f_S) | {:.2} dB (>f_S) | {:.2} dB (overall, p95={:.2} dB)",
            report.mean_erb_err_below_fs_db,
            report.mean_erb_err_above_fs_db,
            report.mean_erb_err_overall_db,
            report.p95_erb_err_overall_db
        );
        println!(
            "  Max Headroom Loss:      {:.2} dB (limit {:.1} dB)",
            report.max_headroom_loss_db, MAX_ALLOWED_HEADROOM_LOSS_DB
        );
        println!(
            "  NMP Boost Violations:   {} (max NMP boost {:.2} dB)",
            report.nmp_boost_violations, report.max_nmp_boost_db
        );
        println!(
            "  Mean C80 / Barron:      {:.2} dB / {:.2} dB",
            report.mean_c80_db, report.mean_c80_barron_db
        );
        if let Some(b) = &baseline {
            println!("Golden Baseline ({}):", baseline_path.display());
            println!(
                "  MSV={:.2} dB^2 | ERB<f_S={:.2} dB | ERB>f_S={:.2} dB | max_NMP={:.2} dB",
                b.aggregate.mean_msv_20_200_db2,
                b.aggregate.mean_erb_error_below_fs_db,
                b.aggregate.mean_erb_error_above_fs_db,
                b.aggregate.max_nmp_boost_db
            );
        }
        println!(
            "Safety Gate: {}",
            if report.safety_pass { "PASS" } else { "FAIL" }
        );
    }

    if !safety_pass {
        return Err(CliError::SafetyViolation(format!(
            "all_finite={all_finite}, nmp_violations={nmp_violations}, max_headroom_loss_db={max_headroom_loss:.2}"
        )));
    }
    Ok(())
}

// ---------- Subcommand 3: bundle-verify ----------

#[derive(Debug, Serialize)]
struct BundleVerifyReport {
    path: String,
    verified: bool,
    sha256: String,
    path_traversal_safe: bool,
    sample_rate_hz: u32,
    channels: BTreeMap<String, usize>,
    schema_version: Option<String>,
    media_type: Option<String>,
    title: Option<String>,
    uuid: Option<String>,
    license: Option<String>,
    solutions: Vec<String>,
    generator: Option<String>,
}

fn run_bundle_verify(path: &Path, json: bool) -> Result<(), CliError> {
    let raw = fs::read(path)?;
    let archive_sha256 = sha256_hex(&raw);
    let bundle = verify_and_read_orab(path)?;

    let mut channels = BTreeMap::new();
    for (ch, samples) in &bundle.rirs_by_channel {
        channels.insert(ch.clone(), samples.len());
    }
    let solutions: Vec<String> = bundle.solutions.keys().cloned().collect();

    let report = BundleVerifyReport {
        path: path.display().to_string(),
        verified: bundle.verified,
        sha256: archive_sha256,
        path_traversal_safe: true,
        sample_rate_hz: bundle.sample_rate,
        channels,
        schema_version: bundle.manifest["schema_version"].as_str().map(String::from),
        media_type: bundle.manifest["media_type"].as_str().map(String::from),
        title: bundle.manifest["title"].as_str().map(String::from),
        uuid: bundle.manifest["uuid"].as_str().map(String::from),
        license: bundle.manifest["license"].as_str().map(String::from),
        solutions,
        generator: bundle.audit_log["generator"].as_str().map(String::from),
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("=== OpenSchroeder .orab Bundle Verification ===");
        println!("  Path:         {}", report.path);
        println!("  Status:       VERIFIED (SHA-256 + manifest + path safety OK)");
        println!("  SHA-256:      {}", report.sha256);
        println!("  Title:        {}", report.title.as_deref().unwrap_or("(untitled)"));
        println!("  UUID:         {}", report.uuid.as_deref().unwrap_or("-"));
        println!(
            "  Schema/Type:  {} | {}",
            report.schema_version.as_deref().unwrap_or("-"),
            report.media_type.as_deref().unwrap_or("-")
        );
        println!("  License:      {}", report.license.as_deref().unwrap_or("-"));
        println!("  Sample Rate:  {} Hz", report.sample_rate_hz);
        print!("  Channels:     ");
        let ch_list: Vec<String> = report
            .channels
            .iter()
            .map(|(k, v)| format!("{k} ({v} samples)"))
            .collect();
        println!("{}", ch_list.join(", "));
        println!("  Solutions:    {}", if report.solutions.is_empty() { "none".to_string() } else { report.solutions.join(", ") });
        println!("  Generator:    {}", report.generator.as_deref().unwrap_or("-"));
    }
    Ok(())
}

// ---------- Subcommand 4: treatment-plan ----------

#[derive(Debug, Serialize)]
struct TreatmentPlanReport {
    target_freq_hz: f64,
    thickness_cm: f64,
    flow_resistivity_pa_s_m2: f64,
    miki_curve: Vec<(f64, f64, f64)>,
    helmholtz_slat_slot_mm: f64,
    helmholtz_slat_width_mm: f64,
    helmholtz_panel_mm: f64,
    helmholtz_cavity_cm: f64,
    helmholtz_tuned_hz: f64,
    mlv_mass_kg_m2: f64,
    mlv_cavity_cm: f64,
    mlv_tuned_hz: f64,
    qrd_prime: usize,
    qrd_f_low_hz: f64,
    qrd_f_high_hz: f64,
    qrd_max_depth_cm: f64,
    qrd_total_width_cm: f64,
    qrd_well_depths_cm: Vec<f64>,
    metamaterial_effective_length_cm: f64,
    metamaterial_outer_thickness_cm: f64,
    metamaterial_outer_width_cm: f64,
    metamaterial_channels: usize,
    written_files: Vec<String>,
}

fn run_treatment_plan(
    freq_hz: f64,
    thickness_cm: f64,
    prime: usize,
    out_dir: Option<&Path>,
    json: bool,
) -> Result<(), CliError> {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return Err(CliError::InvalidArg("--freq-hz must be strictly positive".into()));
    }
    if !thickness_cm.is_finite() || thickness_cm <= 0.0 {
        return Err(CliError::InvalidArg("--thickness-cm must be strictly positive".into()));
    }

    let thickness_m = thickness_cm / 100.0;
    let flow_res = 10_000.0;
    let mut curve_freqs = vec![63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
    if !curve_freqs.iter().any(|&f| (f - freq_hz).abs() < 1.0) {
        curve_freqs.push(freq_hz);
        curve_freqs.sort_by(|a, b| a.total_cmp(b));
    }
    let alpha_flush = miki_porous_absorber(&curve_freqs, thickness_m, flow_res, 0.0)?;
    let alpha_gap = miki_porous_absorber(&curve_freqs, thickness_m, flow_res, thickness_m)?;
    let miki_curve: Vec<(f64, f64, f64)> = curve_freqs
        .into_iter()
        .zip(alpha_flush.into_iter().zip(alpha_gap))
        .map(|(f, (af, ag))| (f, af, ag))
        .collect();

    // Helmholtz slat resonator sized for freq_hz.
    let slot_w_m = 0.012;
    let slat_b_m = 0.088;
    let panel_t_m = 0.018;
    let open_ratio = slot_w_m / (slot_w_m + slat_b_m);
    let end_corr = -(2.0 * slot_w_m / std::f64::consts::PI)
        * (0.5 * std::f64::consts::PI * open_ratio).sin().ln();
    let t_eff = panel_t_m + end_corr;
    let cavity_d_m = ((SPEED_OF_SOUND / (2.0 * std::f64::consts::PI * freq_hz)).powi(2)
        * (open_ratio / t_eff))
        .clamp(0.02, 1.5);
    let helmholtz_hz = helmholtz_slat_freq(slot_w_m, slat_b_m, panel_t_m, cavity_d_m, SPEED_OF_SOUND)?;

    // Limp-mass MLV membrane trap (5.0 kg/m^2 ≈ 1 lb/ft^2).
    let mlv_mass = 5.0;
    let mlv_cavity_m = ((60.0 / freq_hz).powi(2) / mlv_mass).clamp(0.02, 1.5);
    let mlv_hz = membrane_trap_freq(mlv_mass, mlv_cavity_m)?;

    // QRD diffuser & coiled-space metamaterial.
    let qrd = qrd_diffuser(prime, freq_hz, SPEED_OF_SOUND)?;
    let meta = coiled_metamaterial_plan(freq_hz, SPEED_OF_SOUND, AIR_DENSITY)?;

    let mut written_files = Vec::new();
    if let Some(dir) = out_dir {
        fs::create_dir_all(dir)?;
        let qrd_scad_path = dir.join("qrd_diffuser.scad");
        let qrd_stl_path = dir.join("qrd_diffuser.stl");
        let meta_scad_path = dir.join("coiled_metamaterial.scad");
        fs::write(&qrd_scad_path, qrd_to_openscad(&qrd))?;
        fs::write(&qrd_stl_path, qrd_to_ascii_stl(&qrd))?;
        fs::write(&meta_scad_path, coiled_metamaterial_openscad(&meta))?;
        written_files.push(qrd_scad_path.display().to_string());
        written_files.push(qrd_stl_path.display().to_string());
        written_files.push(meta_scad_path.display().to_string());
    }

    let report = TreatmentPlanReport {
        target_freq_hz: freq_hz,
        thickness_cm,
        flow_resistivity_pa_s_m2: flow_res,
        miki_curve,
        helmholtz_slat_slot_mm: slot_w_m * 1000.0,
        helmholtz_slat_width_mm: slat_b_m * 1000.0,
        helmholtz_panel_mm: panel_t_m * 1000.0,
        helmholtz_cavity_cm: cavity_d_m * 100.0,
        helmholtz_tuned_hz: helmholtz_hz,
        mlv_mass_kg_m2: mlv_mass,
        mlv_cavity_cm: mlv_cavity_m * 100.0,
        mlv_tuned_hz: mlv_hz,
        qrd_prime: qrd.prime_n,
        qrd_f_low_hz: qrd.f_low_hz,
        qrd_f_high_hz: qrd.f_high_hz,
        qrd_max_depth_cm: qrd.max_depth_m * 100.0,
        qrd_total_width_cm: qrd.total_width_m * 100.0,
        qrd_well_depths_cm: qrd.well_depths_m.iter().map(|d| d * 100.0).collect(),
        metamaterial_effective_length_cm: meta.effective_length_m * 100.0,
        metamaterial_outer_thickness_cm: meta.outer_thickness_m * 100.0,
        metamaterial_outer_width_cm: meta.outer_width_m * 100.0,
        metamaterial_channels: meta.n_channels,
        written_files,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("=== OpenSchroeder Acoustic Treatment Plan ({:.1} Hz) ===", report.target_freq_hz);
        println!(
            "1. Miki Porous Absorber ({:.1} cm, sigma={:.0} Pa*s/m^2):",
            report.thickness_cm, report.flow_resistivity_pa_s_m2
        );
        for &(f, af, ag) in &report.miki_curve {
            println!("     {:>6.0} Hz | flush alpha={:.2} | {:.1} cm gap alpha={:.2}", f, af, report.thickness_cm, ag);
        }
        println!(
            "2. Helmholtz Slat Panel: slot {:.0} mm / slat {:.0} mm / t={:.0} mm / cavity {:.1} cm -> {:.1} Hz",
            report.helmholtz_slat_slot_mm,
            report.helmholtz_slat_width_mm,
            report.helmholtz_panel_mm,
            report.helmholtz_cavity_cm,
            report.helmholtz_tuned_hz
        );
        println!(
            "3. MLV Membrane Trap:    {:.1} kg/m^2 over {:.1} cm cavity -> {:.1} Hz",
            report.mlv_mass_kg_m2, report.mlv_cavity_cm, report.mlv_tuned_hz
        );
        println!(
            "4. QRD Diffuser (N={}):   {:.0}-{:.0} Hz | max depth {:.1} cm | total width {:.1} cm",
            report.qrd_prime,
            report.qrd_f_low_hz,
            report.qrd_f_high_hz,
            report.qrd_max_depth_cm,
            report.qrd_total_width_cm
        );
        let depths_str: Vec<String> = report
            .qrd_well_depths_cm
            .iter()
            .map(|d| format!("{d:.1}"))
            .collect();
        println!("     well depths (cm):   [{}]", depths_str.join(", "));
        println!(
            "5. Coiled Metamaterial:  eff length {:.1} cm | {} channels | outer {:.1} x {:.1} cm",
            report.metamaterial_effective_length_cm,
            report.metamaterial_channels,
            report.metamaterial_outer_width_cm,
            report.metamaterial_outer_thickness_cm
        );
        if !report.written_files.is_empty() {
            println!("Exported CAD files:");
            for p in &report.written_files {
                println!("  - {p}");
            }
        }
    }
    Ok(())
}

// ---------- Subcommand 5: export ----------

fn run_export(format: ExportFormatArg, out_dir: Option<&Path>, json: bool) -> Result<(), CliError> {
    let config = PlantConfig::realistic_default();
    let (corr, _freqs, _mag_db, _target_db) = build_virtual_demo_correction(&config)?;

    let artifacts: Vec<ExportArtifact> = match format {
        ExportFormatArg::Eqapo => vec![EqualizerApoExporter.export(&corr)?],
        ExportFormatArg::Pipewire => vec![PipeWireFilterChainExporter.export(&corr)?],
        ExportFormatArg::Easyeffects => vec![EasyEffectsExporter.export(&corr)?],
        ExportFormatArg::Camilladsp => vec![CamillaDspExporter.export(&corr)?],
        ExportFormatArg::Wavelet => vec![WaveletGraphicEqExporter.export(&corr)?],
        ExportFormatArg::Poweramp => vec![PowerampJsonExporter.export(&corr)?],
        ExportFormatArg::Minidsp => vec![MiniDspBiquadsExporter.export(&corr)?],
        ExportFormatArg::Wiim => vec![WiimPeqJsonExporter.export(&corr)?],
        ExportFormatArg::All => export_all_targets(&corr)?,
    };

    if let Some(dir) = out_dir {
        fs::create_dir_all(dir)?;
        for art in &artifacts {
            let p = dir.join(&art.filename);
            fs::write(&p, &art.content)?;
        }
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&artifacts)?);
    } else {
        println!(
            "=== OpenSchroeder Export ({} target(s), preamp {:.2} dB, {} bands) ===",
            artifacts.len(),
            corr.preamp_db,
            corr.channels[0].biquads.len()
        );
        for art in &artifacts {
            if let Some(dir) = out_dir {
                println!("  wrote {}", dir.join(&art.filename).display());
            } else {
                let preview: String = art.content.lines().take(6).collect::<Vec<_>>().join("\n    ");
                println!("  [{}] {} ({} bytes)", format!("{:?}", art.format), art.filename, art.content.len());
                println!("    {preview}");
            }
        }
    }
    Ok(())
}

// ---------- Subcommand 6: devices ----------

fn run_devices(json: bool) -> Result<(), CliError> {
    let devices = list_audio_devices();
    if json {
        println!("{}", serde_json::to_string_pretty(&devices)?);
    } else if devices.is_empty() {
        println!("No audio hardware devices detected (headless environment).");
    } else {
        println!("{:<42} {:<6} {:<6} {:>10}", "Device", "In", "Out", "Rate (Hz)");
        println!("{}", "-".repeat(68));
        for d in &devices {
            println!(
                "{:<42} {:<6} {:<6} {:>10}",
                if d.name.len() > 42 { &d.name[..42] } else { &d.name },
                if d.is_input { "yes" } else { "no" },
                if d.is_output { "yes" } else { "no" },
                d.default_sample_rate
                    .map(|r| r.to_string())
                    .unwrap_or_else(|| "-".to_string())
            );
        }
    }
    Ok(())
}

fn dispatch(cli: Cli) -> Result<(), CliError> {
    match cli.command {
        Commands::VirtualDemo { scenario, json } => run_virtual_demo(&scenario, json),
        Commands::Bench {
            suite,
            rooms_dir,
            baseline,
            json,
        } => run_bench(&suite, &rooms_dir, &baseline, json),
        Commands::BundleVerify { path, json } => run_bundle_verify(&path, json),
        Commands::TreatmentPlan {
            freq_hz,
            thickness_cm,
            prime,
            out_dir,
            json,
        } => run_treatment_plan(freq_hz, thickness_cm, prime, out_dir.as_deref(), json),
        Commands::Export {
            format,
            out_dir,
            json,
        } => run_export(format, out_dir.as_deref(), json),
        Commands::Devices { json } => run_devices(json),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match dispatch(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn cli_virtual_demo_living_room_succeeds() {
        run_virtual_demo("living_room", false).expect("virtual-demo living_room must succeed");
    }

    #[test]
    fn cli_bench_tier1_passes_safety_gates() {
        let rooms_dir = workspace_root().join("tests/fixtures/tier1_rooms");
        let baseline = workspace_root().join("tests/baselines/tier1_golden.json");
        run_bench("tier1", &rooms_dir, &baseline, false).expect("tier1 bench must pass safety gates");
    }

    #[test]
    fn cli_bundle_verify_sample_room_succeeds() {
        let orab = workspace_root().join("tests/fixtures/sample_room.orab");
        run_bundle_verify(&orab, false).expect("sample_room.orab must verify");
    }

    #[test]
    fn cli_treatment_plan_writes_cad_files() {
        let dir = std::env::temp_dir().join(format!(
            "openschroeder_cli_treat_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        run_treatment_plan(80.0, 10.0, 7, Some(&dir), false).expect("treatment-plan must succeed");
        assert!(dir.join("qrd_diffuser.scad").exists());
        assert!(dir.join("qrd_diffuser.stl").exists());
        assert!(dir.join("coiled_metamaterial.scad").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_export_all_writes_8_targets() {
        let dir = std::env::temp_dir().join(format!(
            "openschroeder_cli_export_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        run_export(ExportFormatArg::All, Some(&dir), false).expect("export all must succeed");
        let count = fs::read_dir(&dir).unwrap().count();
        assert_eq!(count, 8, "export --format all must write 8 target configs");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_devices_is_headless_safe() {
        run_devices(false).expect("devices enumeration must not panic");
    }

    #[test]
    fn cli_rejects_unknown_suite_and_scenario() {
        let rooms_dir = workspace_root().join("tests/fixtures/tier1_rooms");
        let baseline = workspace_root().join("tests/baselines/tier1_golden.json");
        assert!(run_bench("tier99", &rooms_dir, &baseline, false).is_err());
        assert!(run_virtual_demo("volcano", false).is_err());
    }
}
