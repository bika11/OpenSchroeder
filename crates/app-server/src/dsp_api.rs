use std::f64::consts::PI;
use std::sync::Arc;

use openschroeder_core::drc::{
    anchor_target_curve, biquad_mag_db, cepstrum_min_phase_split, compute_pareto_frontier,
    fdw_response, nmp_null_mask, rbj_biquad_coeffs, room_knowledge_pct,
    transient_punch_delta_db, PerceptualDrcSolver,
};
use openschroeder_core::measurement::{
    build_farina_inverse, deconvolve_ess, detect_bsr_rattle, estimate_and_correct_drift,
    frame_with_timing_chirps, generate_novak_ess, lucky_mmm_stream, RattleSource,
};
use openschroeder_core::placement::{
    analyze_grade, coiled_metamaterial_openscad, coiled_metamaterial_plan, helmholtz_slat_freq,
    membrane_trap_freq, miki_porous_absorber, placement_cost, qrd_diffuser, qrd_to_ascii_stl,
    qrd_to_openscad, Eigenmode, GradeReport, PlacementPreset, ResidualGpBo, SbirNotch,
};
use openschroeder_core::preference::{
    PreferenceBo, PreferenceOutcome, TasteParams,
};
use openschroeder_core::traits::DrcSolver;
use openschroeder_core::types::{BiquadBand, CanonicalCorrection, RoomGeometry, Vec3};
use openschroeder_core::ux::{
    compute_sound_score, find_banned_jargon, solve_analog_knobs, AnalogKnobPlan, SoundScoreCard,
};
use openschroeder_io::export_all_targets;
use openschroeder_io::{
    CamillaDspExporter, EasyEffectsExporter, EqualizerApoExporter, MiniDspBiquadsExporter,
    PipeWireFilterChainExporter, PowerampJsonExporter, WaveletGraphicEqExporter,
    WiimPeqJsonExporter,
};
use openschroeder_virtual_rig::{AcousticPlant, BsrRattleConfig, PlantConfig};
use openschroeder_core::traits::ExportTarget;
use rustfft::num_complex::Complex64;
use serde::{Deserialize, Serialize};

fn log_spaced_freqs(n: usize, f_lo: f64, f_hi: f64) -> Vec<f64> {
    (0..n)
        .map(|i| f_lo * (f_hi / f_lo).powf(i as f64 / (n.saturating_sub(1).max(1)) as f64))
        .collect()
}

fn round2(v: f64) -> f64 {
    if v.is_finite() {
        (v * 100.0).round() / 100.0
    } else {
        0.0
    }
}

fn default_room_and_poses() -> (RoomGeometry, Vec3, Vec3) {
    let room = RoomGeometry::default(); // 4.8 x 6.0 x 2.7 m
    let spk = Vec3::new(1.14, 1.15, 1.05);
    let mic = Vec3::new(3.22, 2.05, 1.05);
    (room, spk, mic)
}

fn normalize_curve_to_midband(freqs: &[f64], mag_db: &[f64]) -> Vec<f64> {
    let mut mid: Vec<f64> = freqs
        .iter()
        .zip(mag_db.iter())
        .filter(|(&f, _)| (400.0..=2000.0).contains(&f))
        .map(|(_, &m)| m)
        .collect();
    let offset = if mid.is_empty() {
        mag_db.iter().sum::<f64>() / mag_db.len().max(1) as f64
    } else {
        mid.sort_by(|a, b| a.total_cmp(b));
        mid[mid.len() / 2]
    };
    mag_db.iter().map(|&m| m - offset).collect()
}

fn interp_complex_spectrum(
    target_freqs: &[f64],
    spec: &[Complex64],
    fs: f64,
    n_fft: usize,
) -> Vec<Complex64> {
    let half = n_fft / 2;
    target_freqs
        .iter()
        .map(|&f| {
            let pos = (f * n_fft as f64 / fs).clamp(0.0, half as f64);
            let i0 = pos.floor() as usize;
            let i1 = (i0 + 1).min(half);
            let t = pos - i0 as f64;
            spec[i0] * (1.0 - t) + spec[i1] * t
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Virtual Scan Pipeline (`POST /api/virtual/scan`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct VirtualScanRequest {
    #[serde(default)]
    pub inject_bark: bool,
    #[serde(default = "default_drift_ppm")]
    pub drift_ppm: f64,
    #[serde(default = "default_true")]
    pub inject_rattle: bool,
}

fn default_drift_ppm() -> f64 {
    47.0
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MagicModeSummary {
    pub sound_score: SoundScoreCard,
    pub sound_score_after: SoundScoreCard,
    pub analog_knobs: AnalogKnobPlan,
    pub jargon_clean: bool,
    pub jargon_hits: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BsrRattleSummary {
    pub detected: bool,
    pub crest_db_max: f64,
    pub kurtosis_max: f64,
    pub f_exc_hz: Option<f64>,
    pub lag_ms: Option<f64>,
    pub extra_path_m: Option<f64>,
    pub source_type: Option<String>,
    pub explanation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EarlyReflectionSummary {
    pub order: usize,
    pub delay_ms: f64,
    pub level_db_rel: f64,
    pub wall: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoomSummary {
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    pub schroeder_hz: f64,
    pub rt60_s: f64,
    pub speaker: [f64; 3],
    pub mic: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeasurementMetrics {
    pub f_min_hz: f64,
    pub f_max_hz: f64,
    pub rms_error_before_db: f64,
    pub rms_error_predicted_db: f64,
    pub rms_error_verified_db: Option<f64>,
    pub worst_peak_db: f64,
    pub worst_peak_hz: f64,
    pub worst_dip_db: f64,
    pub worst_dip_hz: f64,
    pub noise_floor_dbfs: Option<f64>,
    pub snr_db: Option<f64>,
    pub repeatability_rms_db: Option<f64>,
    #[serde(default = "default_trust_status")]
    pub trust_status: String,
    #[serde(default)]
    pub trust_note: String,
    #[serde(default)]
    pub verification_delta_db: Option<f64>,
    #[serde(default)]
    pub verification_significant: Option<bool>,
    #[serde(default)]
    pub uncalibrated_low_bass: bool,
}

fn default_trust_status() -> String {
    "unconfirmed".to_string()
}

fn median_val(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[s.len() / 2]
}

fn median_aligned_rms_err(mag: &[f64], target: &[f64]) -> (f64, Vec<f64>) {
    let n = mag.len().min(target.len());
    if n == 0 {
        return (0.0, vec![]);
    }
    let raw: Vec<f64> = (0..n).map(|i| mag[i] - target[i]).collect();
    let med = median_val(&raw);
    let centered: Vec<f64> = raw.into_iter().map(|e| e - med).collect();
    let rms = (centered.iter().map(|e| e * e).sum::<f64>() / n as f64).sqrt();
    (rms, centered)
}

pub fn compute_curve_repeatability_db(
    freqs_a: &[f64],
    mag_a: &[f64],
    freqs_b: &[f64],
    mag_b: &[f64],
) -> Option<f64> {
    if freqs_a.len() < 4 || freqs_b.len() < 4 {
        return None;
    }
    let f_lo = freqs_a[0].max(freqs_b[0]);
    let f_hi = freqs_a[freqs_a.len() - 1].min(freqs_b[freqs_b.len() - 1]);
    if f_hi <= f_lo {
        return None;
    }
    let mut diffs = Vec::new();
    for (&f, &ma) in freqs_a.iter().zip(mag_db_slice(mag_a)) {
        if f >= f_lo && f <= f_hi && ma.is_finite() {
            let mb = interp_db(f, freqs_b, mag_b);
            if mb.is_finite() {
                diffs.push(ma - mb);
            }
        }
    }
    if diffs.len() < 4 {
        return None;
    }
    let med = median_val(&diffs);
    let rms = (diffs.iter().map(|d| (d - med) * (d - med)).sum::<f64>() / diffs.len() as f64).sqrt();
    Some(round2(rms))
}

fn mag_db_slice(m: &[f64]) -> impl Iterator<Item = &f64> {
    m.iter()
}

pub fn compute_measurement_metrics(
    freqs_hz: &[f64],
    mag_db: &[f64],
    target_db: &[f64],
    corrected_db: &[f64],
    verified_mag_db: Option<&[f64]>,
    noise_floor_dbfs: Option<f64>,
    snr_db: Option<f64>,
    repeatability_rms_db: Option<f64>,
    uncalibrated_low_bass: bool,
) -> MeasurementMetrics {
    let f_min_hz = freqs_hz.first().copied().unwrap_or(0.0);
    let f_max_hz = freqs_hz.last().copied().unwrap_or(0.0);
    let (rms_before, centered) = median_aligned_rms_err(mag_db, target_db);
    let (rms_pred, _) = median_aligned_rms_err(corrected_db, target_db);
    let rms_ver = verified_mag_db.map(|v| round2(median_aligned_rms_err(v, target_db).0));

    let mut worst_peak_db = 0.0_f64;
    let mut worst_peak_hz = f_min_hz;
    let mut worst_dip_db = 0.0_f64;
    let mut worst_dip_hz = f_min_hz;
    for (&f, &e) in freqs_hz.iter().zip(centered.iter()) {
        if e > worst_peak_db {
            worst_peak_db = e;
            worst_peak_hz = f;
        }
        if e < worst_dip_db {
            worst_dip_db = e;
            worst_dip_hz = f;
        }
    }

    let (trust_status, trust_note) = if snr_db.is_some_and(|s| s < 20.0) {
        (
            "low_snr".to_string(),
            "Signal was too close to room noise — wait for a quiet moment or raise volume slightly."
                .to_string(),
        )
    } else if repeatability_rms_db.is_some_and(|r| r > 1.5) {
        (
            "unrepeatable".to_string(),
            "Back-to-back sweeps differed by more than 1.5 dB — keep the mic still and quiet the room."
                .to_string(),
        )
    } else if repeatability_rms_db.is_none() && snr_db.is_some() {
        (
            "unconfirmed".to_string(),
            "Run one more sweep right away to confirm repeatability (target <= 1.5 dB)."
                .to_string(),
        )
    } else {
        (
            "trusted".to_string(),
            "Clean signal and tight repeatability — safe to trust these numbers.".to_string(),
        )
    };

    let rms_before_r = round2(rms_before);
    let verification_delta_db = rms_ver.map(|v| round2(rms_before_r - v));
    let verification_significant = verification_delta_db.map(|delta| {
        let margin = repeatability_rms_db.unwrap_or(1.0).max(1.0);
        delta > margin && trust_status != "low_snr" && trust_status != "unrepeatable"
    });

    MeasurementMetrics {
        f_min_hz: round2(f_min_hz),
        f_max_hz: round2(f_max_hz),
        rms_error_before_db: rms_before_r,
        rms_error_predicted_db: round2(rms_pred),
        rms_error_verified_db: rms_ver,
        worst_peak_db: round2(worst_peak_db),
        worst_peak_hz: round2(worst_peak_hz),
        worst_dip_db: round2(worst_dip_db),
        worst_dip_hz: round2(worst_dip_hz),
        noise_floor_dbfs: noise_floor_dbfs.map(round2),
        snr_db: snr_db.map(round2),
        repeatability_rms_db: repeatability_rms_db.map(round2),
        trust_status,
        trust_note,
        verification_delta_db,
        verification_significant,
        uncalibrated_low_bass,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoomProfile {
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    pub speaker: [f64; 3],
    pub mic: [f64; 3],
    pub preset_name: String,
    #[serde(default)]
    pub geometry_measured: bool,
    #[serde(default = "default_speaker_type")]
    pub speaker_type: String,
}

fn default_speaker_type() -> String {
    "bookshelf".to_string()
}

pub fn normalize_speaker_type(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "laptop" | "builtin" => "laptop".to_string(),
        "floorstanding" | "tower" => "floorstanding".to_string(),
        "subwoofer" | "sub" | "2.1" => "subwoofer".to_string(),
        _ => "bookshelf".to_string(),
    }
}

impl Default for RoomProfile {
    fn default() -> Self {
        Self::from_preset("living")
    }
}

impl RoomProfile {
    pub fn from_preset(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "desk" | "nearfield" => Self::from_dims(3.2, 3.8, 2.5, "desk"),
            "bedroom" | "small" => Self::from_dims(3.8, 4.6, 2.6, "bedroom"),
            "large" | "open" => Self::from_dims(6.2, 7.5, 3.0, "large"),
            _ => Self::from_dims(4.8, 6.0, 2.7, "living"),
        }
    }

    pub fn from_dims(lx: f64, ly: f64, lz: f64, preset_name: &str) -> Self {
        let lx = lx.clamp(2.2, 15.0);
        let ly = ly.clamp(2.2, 18.0);
        let lz = lz.clamp(2.0, 6.0);
        let ear_z = 1.05_f64.min(lz - 0.3);
        let spk = [
            round2((lx * 0.24).clamp(0.45, lx - 0.45)),
            round2((ly * 0.19).clamp(0.45, ly - 0.45)),
            round2(ear_z),
        ];
        let mic = [
            round2((lx * 0.67).clamp(0.5, lx - 0.5)),
            round2((ly * 0.34).clamp(0.5, ly - 0.5)),
            round2(ear_z),
        ];
        Self {
            lx: round2(lx),
            ly: round2(ly),
            lz: round2(lz),
            speaker: spk,
            mic,
            preset_name: preset_name.to_string(),
            geometry_measured: false,
            speaker_type: default_speaker_type(),
        }
    }

    pub fn speaker_f_min_hz(&self) -> f64 {
        match self.speaker_type.as_str() {
            "laptop" => 260.0,
            "floorstanding" => 32.0,
            "subwoofer" => 25.0,
            _ => 55.0,
        }
    }

    pub fn has_subwoofer(&self) -> bool {
        self.speaker_type == "subwoofer"
    }
}

pub fn format_knob_advice(knobs: &AnalogKnobPlan, speaker_type: &str) -> String {
    match speaker_type {
        "laptop" => "Laptop speakers naturally roll off below ~260 Hz — our Room Filter focuses on vocal clarity and upper balance (260 Hz–16 kHz) without overdriving small speakers.".to_string(),
        "subwoofer" => knobs.summary.clone(),
        _ => {
            if let Some(idx) = knobs.summary.find("On your sub:") {
                knobs.summary[..idx].trim().to_string()
            } else {
                knobs.summary.clone()
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionItem {
    pub id: String,
    pub kind: String,
    pub title: String,
    pub detail: String,
    pub impact_label: String,
    pub cta_label: String,
    pub cta_action: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionPlan {
    pub signal_quality: String,
    pub rms_dbfs: f64,
    pub peak_dbfs: f64,
    pub quality_hint: String,
    pub ghost_move: Option<[f64; 2]>,
    pub actions: Vec<ActionItem>,
}

pub fn build_action_plan(
    room: &RoomProfile,
    score_before: &SoundScoreCard,
    score_after: &SoundScoreCard,
    knobs: &AnalogKnobPlan,
    corr: &CanonicalCorrection,
    rms_dbfs: f64,
    peak_dbfs: f64,
    is_simulated: bool,
) -> ActionPlan {
    let (signal_quality, quality_hint) = if peak_dbfs > -0.5 {
        (
            "clipped".to_string(),
            "Too loud — lower your speaker volume a notch and measure again for best accuracy."
                .to_string(),
        )
    } else if rms_dbfs < -48.0 {
        (
            "quiet".to_string(),
            "Too quiet — turn your speakers up slightly or move closer to your seat and try again."
                .to_string(),
        )
    } else {
        (
            "good".to_string(),
            "Good signal level captured from your microphone.".to_string(),
        )
    };

    // 1. Physical speaker move: ONLY run geometry optimizer when real room dims are measured (or explicit demo).
    let (move_title, move_detail, move_impact, move_cta_label, move_cta_action, ghost_move) =
        if !room.geometry_measured && !is_simulated {
            (
                "Measure your room & speaker distances".to_string(),
                "Not measured yet. Measure your room width, length, height, and speaker wall distances with a tape measure to unlock real placement advice.".to_string(),
                "Not measured yet".to_string(),
                "Enter Real Measurements".to_string(),
                "enter_room_dims".to_string(),
                None,
            )
        } else {
            let step_req = PlacementStepRequest {
                history: vec![],
                bounds: None,
                lx: room.lx,
                ly: room.ly,
                lz: room.lz,
                mic_x: room.mic[0],
                mic_y: room.mic[1],
                preset: "hybrid".to_string(),
            };
            match compute_placement_step(&step_req) {
                Ok(step) => (
                    format!("{} (~{:.0} cm)", step.direction_label, step.distance_cm),
                    format!(
                        "Model suggestion from your room size: slide your speaker to ({:.2} m, {:.2} m) to smooth deep room bass.",
                        step.next_x, step.next_y
                    ),
                    if is_simulated {
                        "Simulated demo".to_string()
                    } else {
                        "From your measured room".to_string()
                    },
                    "View in 3D Room".to_string(),
                    "show_3d".to_string(),
                    Some([step.next_x, step.next_y]),
                ),
                Err(_) => (
                    "Check speaker distance from the wall".to_string(),
                    "Try nudging your speakers 10–15 cm further from the front wall for tighter bass."
                        .to_string(),
                    "General tip".to_string(),
                    "View in 3D Room".to_string(),
                    "show_3d".to_string(),
                    None,
                ),
            }
        };

    // 2. Speaker-appropriate dial advice (+ wall reflection distance only when measured or simulated).
    let base_advice = format_knob_advice(knobs, &room.speaker_type);
    let panel_detail = if room.geometry_measured || is_simulated {
        let wall_dist = room.speaker[0]
            .min(room.lx - room.speaker[0])
            .min(room.speaker[1]);
        format!(
            "{base_advice} Also consider a soft panel or curtain on the nearest wall (~{:.1} m away) to calm echoes.",
            wall_dist
        )
    } else {
        format!("{base_advice} Enter real wall distances in Guided Tune to check reflection timing.")
    };

    // 3. Live room filter summary (explicitly labeled as predicted until re-measured).
    let band_count = corr
        .channels
        .first()
        .map(|c| c.biquads.iter().filter(|b| b.enabled).count())
        .unwrap_or(0);
    let gain_pts = (score_after.score - score_before.score).max(0.0);
    let filter_title = if gain_pts >= 0.5 {
        format!("Apply Live Room Filter (+{:.0} pts predicted)", gain_pts.round())
    } else {
        "Apply Live Room Filter".to_string()
    };
    let filter_detail = format!(
        "Ready with {band_count} smooth tone adjustments (headroom {:.1} dB). Apply live, then run Verify Live Filter to measure the real change.",
        corr.preamp_db
    );

    let actions = vec![
        ActionItem {
            id: "move".to_string(),
            kind: "physical".to_string(),
            title: move_title,
            detail: move_detail,
            impact_label: move_impact,
            cta_label: move_cta_label,
            cta_action: move_cta_action,
        },
        ActionItem {
            id: "dials".to_string(),
            kind: "room".to_string(),
            title: if room.speaker_type == "laptop" {
                "Speaker Limits Tip".to_string()
            } else {
                "Dial & Echo Tip".to_string()
            },
            detail: panel_detail,
            impact_label: if room.geometry_measured || is_simulated {
                "No software needed".to_string()
            } else {
                "Measured tone only".to_string()
            },
            cta_label: "See Room Panels".to_string(),
            cta_action: "open_treatment".to_string(),
        },
        ActionItem {
            id: "filter".to_string(),
            kind: "live_eq".to_string(),
            title: filter_title,
            detail: filter_detail,
            impact_label: format!(
                "{:.0} → {:.0} (predicted)",
                score_before.score.round(),
                score_after.score.round()
            ),
            cta_label: "🔊 Apply Live to Speakers".to_string(),
            cta_action: "apply_pipewire".to_string(),
        },
    ];

    ActionPlan {
        signal_quality,
        rms_dbfs: round2(rms_dbfs),
        peak_dbfs: round2(peak_dbfs),
        quality_hint,
        ghost_move,
        actions,
    }
}

pub fn re_solve_scan_for_taste(
    existing: &VirtualScanResponse,
    taste: &TasteParams,
    room: &RoomProfile,
    sample_rate: u32,
) -> Result<(VirtualScanResponse, CanonicalCorrection), String> {
    let freqs = &existing.freqs_hz;
    let mag_db = &existing.mag_db;
    let raw_target = taste.evaluate_curve_db(freqs);
    let (_offset, anchored_target, _pa) =
        anchor_target_curve(freqs, mag_db, &raw_target, None, 4.0, 1.0)
            .map_err(|e| format!("target anchor failed: {e}"))?;

    let corr = PerceptualDrcSolver::default()
        .solve(freqs, mag_db, &raw_target, sample_rate, 10)
        .map_err(|e| format!("DRC solver failed: {e}"))?;

    let ch0 = &corr.channels[0];
    let mut eq_delta = vec![0.0; freqs.len()];
    for band in &ch0.biquads {
        if !band.enabled {
            continue;
        }
        if let Ok(coeffs) =
            rbj_biquad_coeffs(band.kind, band.freq_hz, band.gain_db, band.q, sample_rate as f64)
        {
            let m = biquad_mag_db(&coeffs, freqs, sample_rate as f64);
            for (d, v) in eq_delta.iter_mut().zip(m.iter()) {
                *d += *v;
            }
        }
    }
    let corrected_db: Vec<f64> = mag_db
        .iter()
        .zip(eq_delta.iter())
        .map(|(&m, &d)| round2(m + d))
        .collect();

    let sound_score = compute_sound_score(freqs, mag_db, &anchored_target)
        .map_err(|e| format!("sound score failed: {e}"))?;
    let sound_score_after = compute_sound_score(freqs, &corrected_db, &anchored_target)
        .map_err(|e| format!("sound score after failed: {e}"))?;
    let mut analog_knobs = solve_analog_knobs(freqs, mag_db, &anchored_target)
        .map_err(|e| format!("analog knobs failed: {e}"))?;
    analog_knobs.summary = format_knob_advice(&analog_knobs, &room.speaker_type);

    let mut jargon_hits: Vec<String> = Vec::new();
    for text in [
        sound_score.quick_win.title.as_str(),
        sound_score.quick_win.action.as_str(),
        sound_score_after.quick_win.title.as_str(),
        sound_score_after.quick_win.action.as_str(),
        analog_knobs.summary.as_str(),
    ] {
        jargon_hits.extend(find_banned_jargon(text).into_iter().map(|s| s.to_string()));
    }
    jargon_hits.sort();
    jargon_hits.dedup();
    let jargon_clean = jargon_hits.is_empty();

    let (rms_dbfs, peak_dbfs) = existing
        .action_plan
        .as_ref()
        .map(|p| (p.rms_dbfs, p.peak_dbfs))
        .unwrap_or((-22.0, -6.0));
    let action_plan = build_action_plan(
        room,
        &sound_score,
        &sound_score_after,
        &analog_knobs,
        &corr,
        rms_dbfs,
        peak_dbfs,
        existing.is_simulated,
    );

    let mut updated = existing.clone();
    updated.target_db = anchored_target.iter().map(|&v| round2(v)).collect();
    updated.corrected_db = corrected_db.clone();
    updated.magic = MagicModeSummary {
        sound_score,
        sound_score_after,
        analog_knobs,
        jargon_clean,
        jargon_hits,
    };
    updated.biquads = ch0.biquads.clone();
    updated.preamp_db = round2(corr.preamp_db);
    updated.headroom_loss_db = round2(corr.estimated_headroom_loss_db);
    updated.action_plan = Some(action_plan);
    // Target changed, so any prior post-EQ verification pass is stale.
    updated.verified_mag_db = None;
    updated.verified_score_after = None;
    updated.verified_source = None;
    let prev_nf = existing.metrics.as_ref().and_then(|m| m.noise_floor_dbfs);
    let prev_snr = existing.metrics.as_ref().and_then(|m| m.snr_db);
    let prev_rep = existing.metrics.as_ref().and_then(|m| m.repeatability_rms_db);
    let prev_uncal = existing.metrics.as_ref().map(|m| m.uncalibrated_low_bass).unwrap_or(false);
    updated.metrics = Some(compute_measurement_metrics(
        freqs,
        mag_db,
        &updated.target_db,
        &corrected_db,
        None,
        prev_nf,
        prev_snr,
        prev_rep,
        prev_uncal,
    ));

    Ok((updated, corr))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VirtualScanResponse {
    pub data_source: String,
    pub is_simulated: bool,
    pub magic: MagicModeSummary,
    pub freqs_hz: Vec<f64>,
    pub mag_db: Vec<f64>,
    pub target_db: Vec<f64>,
    pub corrected_db: Vec<f64>,
    pub nmp_mask: Option<Vec<f64>>,
    pub drift_ppm: Option<f64>,
    pub drift_target_ppm: f64,
    pub bsr_rattle: Option<BsrRattleSummary>,
    pub grade: Option<GradeReport>,
    pub sbir_notches: Vec<SbirNotch>,
    pub early_reflections: Vec<EarlyReflectionSummary>,
    pub room_knowledge_pct: Option<f64>,
    pub bark_quarantined_frames: usize,
    pub total_frames: usize,
    pub kept_frames: usize,
    pub biquads: Vec<BiquadBand>,
    pub preamp_db: f64,
    pub headroom_loss_db: f64,
    pub room: RoomSummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action_plan: Option<ActionPlan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verified_mag_db: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verified_score_after: Option<SoundScoreCard>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verified_source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<MeasurementMetrics>,
}

pub fn run_virtual_scan(
    req: &VirtualScanRequest,
) -> Result<(VirtualScanResponse, CanonicalCorrection), String> {
    let fs = 48_000_u32;
    let drift_target = req.drift_ppm.clamp(-250.0, 250.0);
    let (room, spk, mic) = default_room_and_poses();

    let cfg = PlantConfig {
        sample_rate: fs,
        room: room.clone(),
        speaker_pos: spk,
        mic_pos: mic,
        a2: 0.05,
        a3: 0.02,
        bsr_rattle: if req.inject_rattle {
            Some(BsrRattleConfig::new(68.0, 18.0))
        } else {
            None
        },
        drift_ppm: drift_target,
        ambient_noise_rms: 0.001,
        max_image_order: 1,
        ..PlantConfig::default()
    };

    // 1. Novak ESS + dual timing chirp framing + trailing silence so post-chirp never clips
    let (ess, ess_meta) = generate_novak_ess(fs, 30.0, 18_000.0, 0.45, 0.55);
    let (mut tx, tx_meta) = frame_with_timing_chirps(&ess, fs, 0.04, 0.12);
    tx.resize(tx.len() + (0.08 * fs as f64) as usize, 0.0);
    let mut plant = AcousticPlant::new(cfg.clone());
    let rx_drifted = plant
        .process_accelerated(&tx)
        .map_err(|e| format!("virtual plant error: {e}"))?;

    // 2. Async clock-drift recovery
    let (rx_aligned, drift_info) = estimate_and_correct_drift(&rx_drifted, &tx_meta, fs);
    let ess_start = tx_meta.ess_start.min(rx_aligned.len());
    let ess_end = (ess_start + tx_meta.ess_len + (0.12 * fs as f64) as usize).min(rx_aligned.len());
    let ess_rx = &rx_aligned[ess_start..ess_end];

    // 3. Farina deconvolution
    let inv = build_farina_inverse(None, &ess_meta);
    let (ir_full, peak_idx) = deconvolve_ess(ess_rx, &inv);
    let crop_pre = (0.015 * fs as f64) as usize;
    let crop_post = (0.35 * fs as f64) as usize;
    let crop_start = peak_idx.saturating_sub(crop_pre);
    let crop_end = (peak_idx + crop_post).min(ir_full.len());
    let ir_crop = &ir_full[crop_start..crop_end];
    let ir_peak = peak_idx - crop_start;

    // 4. Klippel/Seidel BSR rattle detector
    let rattle_report = detect_bsr_rattle(&ess_rx[..ess_meta.n_samples.min(ess_rx.len())], &ir_full, &ess_meta, fs);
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
            "Clean driver & room surfaces — no rattle bursts detected.".to_string()
        };
        BsrRattleSummary {
            detected: rattle_report.detected,
            crest_db_max: round2(rattle_report.crest_db_max),
            kurtosis_max: round2(rattle_report.kurtosis_max),
            f_exc_hz: rattle_report.f_exc_hz.map(round2),
            lag_ms: first.map(|e| round2(e.lag_ms)),
            extra_path_m: rattle_report.extra_path_m.map(round2),
            source_type: source_str,
            explanation,
        }
    };

    // 5. Lucky MMM continuous pink-ish probe with optional barking-dog bursts
    let mmm_nfft = 1024usize;
    let mmm_len = mmm_nfft * 8;
    let mut mmm_tx = Vec::with_capacity(mmm_len);
    for i in 0..mmm_len {
        let t = i as f64 / fs as f64;
        // Deterministic broadband multitone excitation
        let mut s = 0.0;
        for &f in &[55.0, 92.0, 145.0, 260.0, 480.0, 890.0, 1650.0, 3100.0, 6200.0, 11000.0] {
            s += 0.03 * (2.0 * PI * f * t + 0.17 * f).sin();
        }
        mmm_tx.push(s);
    }
    let mmm_cfg = PlantConfig {
        drift_ppm: 0.0,
        bsr_rattle: None,
        ambient_noise_rms: 0.001,
        rng_seed: 77,
        ..cfg.clone()
    };
    let mut mmm_plant = AcousticPlant::new(mmm_cfg);
    if req.inject_bark {
        mmm_plant.inject_bark(mmm_nfft * 2, mmm_nfft, 24.0);
        mmm_plant.inject_bark(mmm_nfft * 5, mmm_nfft / 2, 26.0);
    }
    let mut mmm_rx = vec![0.0; mmm_len];
    mmm_plant.process_block(&mmm_tx, &mut mmm_rx);
    let mmm = lucky_mmm_stream(&mmm_rx, Some(&mmm_tx), fs, mmm_nfft, 3.0);

    // Room Knowledge % comparing half-stream vs full-stream PSD
    let mmm_half = lucky_mmm_stream(&mmm_rx[..mmm_len / 2], Some(&mmm_tx[..mmm_len / 2]), fs, mmm_nfft, 3.0);
    let knowledge_pct = room_knowledge_pct(&[&mmm_half.psd, &mmm.psd], Some(&mmm.freqs), 0.3)
        .unwrap_or(92.0);

    // 6. Frequency-response grid (128 log points 20 Hz - 18 kHz) via modal + FDW fusion
    let freqs_hz = log_spaced_freqs(128, 20.0, 18_000.0);
    let h_fdw = fdw_response(ir_crop, ir_peak, fs as f64, &freqs_hz, 6.0, 0.25)
        .map_err(|e| format!("fdw_response failed: {e}"))?;
    let fdw_mag_db: Vec<f64> = h_fdw.iter().map(|c| 20.0 * c.norm().max(1e-12).log10()).collect();
    let fdw_norm = normalize_curve_to_midband(&freqs_hz, &fdw_mag_db);

    // Blend damped modal physics below 200 Hz so low bass shows authentic room modes
    let modal_db = room
        .modal_response_mag_db(spk, mic, &freqs_hz, None, 260.0)
        .map_err(|e| format!("modal_response failed: {e}"))?;
    let modal_norm = normalize_curve_to_midband(&freqs_hz, &modal_db);

    let mut mag_db = Vec::with_capacity(freqs_hz.len());
    for (i, &f) in freqs_hz.iter().enumerate() {
        let blend = if f <= 120.0 {
            0.75
        } else if f >= 320.0 {
            0.0
        } else {
            0.75 * (1.0 - (f - 120.0) / 200.0)
        };
        let combined = blend * modal_norm[i] + (1.0 - blend) * fdw_norm[i];
        mag_db.push(combined.clamp(-24.0, 18.0));
    }
    let mag_db = normalize_curve_to_midband(&freqs_hz, &mag_db);

    // 7. Cepstrum split & NMP null mask
    let n_fft = (4 * ir_crop.len()).max(4096).next_power_of_two();
    let (h_min_full, _) = cepstrum_min_phase_split(ir_crop, Some(n_fft))
        .map_err(|e| format!("cepstrum split failed: {e}"))?;
    let h_min_sub = interp_complex_spectrum(&freqs_hz, &h_min_full, fs as f64, n_fft);
    let nmp_mask = nmp_null_mask(&freqs_hz, &h_fdw, &h_min_sub, None)
        .unwrap_or_else(|_| vec![1.0; freqs_hz.len()]);

    // 8. Target curve + real PerceptualDrcSolver biquad solution
    let raw_target = TasteParams::HARMAN_PRIOR.evaluate_curve_db(&freqs_hz);
    let (_offset, anchored_target, _preamp_raw) =
        anchor_target_curve(&freqs_hz, &mag_db, &raw_target, None, 4.0, 1.0)
            .map_err(|e| format!("target anchor failed: {e}"))?;

    let solver = PerceptualDrcSolver::default();
    let correction = solver
        .solve(&freqs_hz, &mag_db, &raw_target, fs, 10)
        .map_err(|e| format!("DRC solver failed: {e}"))?;

    let ch0 = &correction.channels[0];
    let mut eq_delta = vec![0.0; freqs_hz.len()];
    for band in &ch0.biquads {
        if !band.enabled {
            continue;
        }
        if let Ok(coeffs) = rbj_biquad_coeffs(band.kind, band.freq_hz, band.gain_db, band.q, fs as f64) {
            let m = biquad_mag_db(&coeffs, &freqs_hz, fs as f64);
            for (d, v) in eq_delta.iter_mut().zip(m.iter()) {
                *d += *v;
            }
        }
    }
    let corrected_db: Vec<f64> = mag_db
        .iter()
        .zip(eq_delta.iter())
        .map(|(&m, &d)| round2(m + d))
        .collect();

    // 9. GRADE, SBIR notches, ISM early reflections
    let rt60_est = room.sabine_rt60();
    let schroeder_hz = room.schroeder_freq(rt60_est).unwrap_or(200.0);
    let grade = analyze_grade(
        ir_crop,
        fs,
        room.volume_m3(),
        room.speed_of_sound,
        spk.dist(&mic),
        Some(rt60_est),
        None,
    )
    .map_err(|e| format!("GRADE analysis failed: {e}"))?;
    let sbir_notches = room.sbir_notches(spk, mic);
    let ism = room
        .ism_early_reflections(spk, mic, 2, fs, 0.08)
        .map_err(|e| format!("ISM failed: {e}"))?;
    let early_reflections: Vec<EarlyReflectionSummary> = ism
        .reflections
        .iter()
        .filter(|r| r.order >= 1)
        .take(10)
        .map(|r| EarlyReflectionSummary {
            order: r.order,
            delay_ms: round2(r.delay_ms),
            level_db_rel: round2(r.level_db_rel),
            wall: r.wall.clone(),
        })
        .collect();

    // 10. Magic Mode Sound Score Card & Jargon Guard Verification
    let sound_score = compute_sound_score(&freqs_hz, &mag_db, &anchored_target)
        .map_err(|e| format!("sound score failed: {e}"))?;
    let sound_score_after = compute_sound_score(&freqs_hz, &corrected_db, &anchored_target)
        .map_err(|e| format!("sound score after failed: {e}"))?;
    let analog_knobs = solve_analog_knobs(&freqs_hz, &mag_db, &anchored_target)
        .map_err(|e| format!("analog knobs failed: {e}"))?;

    let mut jargon_hits: Vec<String> = Vec::new();
    for text in [
        sound_score.quick_win.title.as_str(),
        sound_score.quick_win.action.as_str(),
        sound_score_after.quick_win.title.as_str(),
        sound_score_after.quick_win.action.as_str(),
        analog_knobs.summary.as_str(),
    ] {
        jargon_hits.extend(find_banned_jargon(text).into_iter().map(|s| s.to_string()));
    }
    jargon_hits.sort();
    jargon_hits.dedup();
    let jargon_clean = jargon_hits.is_empty();

    let action_plan = build_action_plan(
        &RoomProfile::from_dims(room.lx, room.ly, room.lz, "living"),
        &sound_score,
        &sound_score_after,
        &analog_knobs,
        &correction,
        -22.0,
        -6.0,
        true,
    );

        let metrics = compute_measurement_metrics(
            &freqs_hz,
            &mag_db,
            &anchored_target,
            &corrected_db,
            None,
            None,
            None,
            None,
            false,
        );
        let resp = VirtualScanResponse {
            data_source: "simulated_demo".to_string(),
            is_simulated: true,
            magic: MagicModeSummary {
                sound_score,
                sound_score_after,
                analog_knobs,
                jargon_clean,
                jargon_hits,
            },
            freqs_hz: freqs_hz.into_iter().map(round2).collect(),
            mag_db: mag_db.into_iter().map(round2).collect(),
            target_db: anchored_target.into_iter().map(round2).collect(),
            corrected_db,
            nmp_mask: Some(nmp_mask.into_iter().map(round2).collect()),
            drift_ppm: Some(round2(drift_info.drift_ppm)),
            drift_target_ppm: round2(drift_target),
            bsr_rattle: Some(bsr_rattle),
            grade: Some(grade),
            sbir_notches,
            early_reflections,
            room_knowledge_pct: Some(round2(knowledge_pct)),
            bark_quarantined_frames: mmm.quarantined_indices.len(),
            total_frames: mmm.n_frames_total,
            kept_frames: mmm.n_frames_kept,
            biquads: ch0.biquads.clone(),
            preamp_db: round2(correction.preamp_db),
            headroom_loss_db: round2(correction.estimated_headroom_loss_db),
            room: RoomSummary {
                lx: room.lx,
                ly: room.ly,
                lz: room.lz,
                schroeder_hz: round2(schroeder_hz),
                rt60_s: round2(rt60_est),
                speaker: [spk.x, spk.y, spk.z],
                mic: [mic.x, mic.y, mic.z],
            },
            action_plan: Some(action_plan),
            verified_mag_db: None,
            verified_score_after: None,
            verified_source: None,
            metrics: Some(metrics),
        };

    Ok((resp, correction))
}

// ---------------------------------------------------------------------------
// 2. Bass Modal Heatmap (`POST /api/modal-heatmap`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct ModalHeatmapRequest {
    #[serde(default = "default_modal_freq")]
    pub freq_hz: f64,
    #[serde(default = "default_lx")]
    pub lx: f64,
    #[serde(default = "default_ly")]
    pub ly: f64,
    #[serde(default = "default_lz")]
    pub lz: f64,
    #[serde(default = "default_spk_x")]
    pub spk_x: f64,
    #[serde(default = "default_spk_y")]
    pub spk_y: f64,
}

fn default_modal_freq() -> f64 {
    68.0
}
fn default_lx() -> f64 {
    4.8
}
fn default_ly() -> f64 {
    6.0
}
fn default_lz() -> f64 {
    2.7
}
fn default_spk_x() -> f64 {
    1.14
}
fn default_spk_y() -> f64 {
    1.15
}

#[derive(Debug, Clone, Serialize)]
pub struct ModalHeatmapResponse {
    pub freq_hz: f64,
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    pub spk_x: f64,
    pub spk_y: f64,
    pub nx: usize,
    pub ny: usize,
    pub grid: Vec<Vec<f64>>,
    pub min_db: f64,
    pub max_db: f64,
    pub schroeder_hz: f64,
    pub nearest_modes: Vec<Eigenmode>,
}

pub fn compute_modal_heatmap(req: &ModalHeatmapRequest) -> Result<ModalHeatmapResponse, String> {
    let lx = req.lx.clamp(2.0, 15.0);
    let ly = req.ly.clamp(2.0, 18.0);
    let lz = req.lz.clamp(2.0, 6.0);
    let freq_hz = req.freq_hz.clamp(20.0, 250.0);
    let spk_x = req.spk_x.clamp(0.1, lx - 0.1);
    let spk_y = req.spk_y.clamp(0.1, ly - 0.1);

    let room = RoomGeometry {
        lx,
        ly,
        lz,
        ..RoomGeometry::default()
    };
    let src = Vec3::new(spk_x, spk_y, 1.05);
    let ear_z = 1.05_f64.min(lz - 0.2);

    let n = 24usize;
    let f_max = (freq_hz + 35.0).max(220.0).min(290.0);
    let mut grid = Vec::with_capacity(n);
    let mut min_db = f64::INFINITY;
    let mut max_db = f64::NEG_INFINITY;

    for iy in 0..n {
        let y = 0.08 + (ly - 0.16) * (iy as f64 / (n - 1) as f64);
        let mut row = Vec::with_capacity(n);
        for ix in 0..n {
            let x = 0.08 + (lx - 0.16) * (ix as f64 / (n - 1) as f64);
            let mic = Vec3::new(x, y, ear_z);
            let vals = room
                .modal_response_mag_db(src, mic, &[freq_hz], None, f_max)
                .map_err(|e| format!("modal response failed: {e}"))?;
            let db = vals[0];
            if db < min_db {
                min_db = db;
            }
            if db > max_db {
                max_db = db;
            }
            row.push(round2(db));
        }
        grid.push(row);
    }

    let rt60 = room.sabine_rt60();
    let schroeder_hz = room.schroeder_freq(rt60).unwrap_or(200.0);
    let mut modes = room.eigenmodes(250.0, false);
    modes.sort_by(|a, b| {
        (a.freq_hz - freq_hz)
            .abs()
            .total_cmp(&(b.freq_hz - freq_hz).abs())
    });
    modes.truncate(4);

    Ok(ModalHeatmapResponse {
        freq_hz: round2(freq_hz),
        lx,
        ly,
        lz,
        spk_x: round2(spk_x),
        spk_y: round2(spk_y),
        nx: n,
        ny: n,
        grid,
        min_db: round2(min_db),
        max_db: round2(max_db),
        schroeder_hz: round2(schroeder_hz),
        nearest_modes: modes,
    })
}

// ---------------------------------------------------------------------------
// 3. 4-Move Placement Coach (`POST /api/placement/step`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct PlacementHistoryPoint {
    pub x: f64,
    pub y: f64,
    #[serde(default)]
    pub cost: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PlacementStepRequest {
    #[serde(default)]
    pub history: Vec<PlacementHistoryPoint>,
    #[serde(default)]
    pub bounds: Option<Vec<[f64; 2]>>,
    #[serde(default = "default_lx")]
    pub lx: f64,
    #[serde(default = "default_ly")]
    pub ly: f64,
    #[serde(default = "default_lz")]
    pub lz: f64,
    #[serde(default = "default_mic_x")]
    pub mic_x: f64,
    #[serde(default = "default_mic_y")]
    pub mic_y: f64,
    #[serde(default = "default_preset")]
    pub preset: String,
}

fn default_mic_x() -> f64 {
    3.22
}
fn default_mic_y() -> f64 {
    2.05
}
fn default_preset() -> String {
    "hybrid".to_string()
}

#[derive(Debug, Clone, Serialize)]
pub struct PlacementStepResponse {
    pub next_x: f64,
    pub next_y: f64,
    pub delta_x_cm: f64,
    pub delta_y_cm: f64,
    pub distance_cm: f64,
    pub expected_improvement: f64,
    pub predicted_cost: f64,
    pub step_number: usize,
    pub direction_label: String,
    pub move_instruction: String,
    pub history_used: usize,
    pub bounds: Vec<[f64; 2]>,
}

fn parse_preset(s: &str) -> PlacementPreset {
    match s.to_ascii_lowercase().as_str() {
        "pure_analog" | "analog" => PlacementPreset::PureAnalog,
        "soundstage" => PlacementPreset::Soundstage,
        "home_theater" | "theater" => PlacementPreset::HomeTheater,
        _ => PlacementPreset::Hybrid,
    }
}

pub fn compute_placement_step(req: &PlacementStepRequest) -> Result<PlacementStepResponse, String> {
    let lx = req.lx.clamp(2.0, 15.0);
    let ly = req.ly.clamp(2.0, 18.0);
    let lz = req.lz.clamp(2.0, 6.0);
    let room = RoomGeometry {
        lx,
        ly,
        lz,
        ..RoomGeometry::default()
    };
    let mic = Vec3::new(req.mic_x.clamp(0.5, lx - 0.5), req.mic_y.clamp(0.5, ly - 0.5), 1.05);
    let preset = parse_preset(&req.preset);

    let bounds_pairs: Vec<(f64, f64)> = match &req.bounds {
        Some(b) if b.len() == 2 && b[0][1] > b[0][0] && b[1][1] > b[1][0] => {
            vec![(b[0][0], b[0][1]), (b[1][0], b[1][1])]
        }
        _ => vec![(0.4, (lx * 0.5).min(2.4)), (0.4, (ly * 0.48).min(2.8))],
    };

    let freqs = log_spaced_freqs(28, 30.0, 240.0);
    let target = vec![0.0; freqs.len()];
    let room_arc = Arc::new(room);

    let sim_fn = {
        let room_c = Arc::clone(&room_arc);
        let freqs_c = freqs.clone();
        let target_c = target.clone();
        move |pt: &[f64]| -> f64 {
            let src = Vec3::new(pt[0], pt[1], 1.05);
            let Ok(raw) = room_c.modal_response_mag_db(src, mic, &freqs_c, None, 250.0) else {
                return 25.0;
            };
            let mean = raw.iter().sum::<f64>() / raw.len().max(1) as f64;
            let norm: Vec<f64> = raw.iter().map(|&v| v - mean).collect();
            placement_cost(&norm, &freqs_c, &target_c, 0.5, 0.5, preset, 0.0, 0.0, 0.0)
                .unwrap_or(25.0)
        }
    };

    let mut bo = ResidualGpBo::new(bounds_pairs.clone(), sim_fn.clone())
        .map_err(|e| format!("ResidualGpBo init failed: {e}"))?;

    for h in &req.history {
        let x = [
            h.x.clamp(bounds_pairs[0].0, bounds_pairs[0].1),
            h.y.clamp(bounds_pairs[1].0, bounds_pairs[1].1),
        ];
        let sim_cost = sim_fn(&x);
        let real_cost = h.cost.unwrap_or(sim_cost);
        bo.observe(&x, real_cost, Some(sim_cost))
            .map_err(|e| format!("ResidualGpBo observe failed: {e}"))?;
    }

    let (next, ei) = bo
        .suggest(None, 225)
        .map_err(|e| format!("ResidualGpBo suggest failed: {e}"))?;
    let next_x = next[0];
    let next_y = next[1];
    let (preds, _) = bo.predict(&[next.clone()]);
    let predicted_cost = preds.first().copied().unwrap_or(0.0);

    let (curr_x, curr_y) = req
        .history
        .last()
        .map(|p| (p.x, p.y))
        .unwrap_or((1.14, 1.15));
    let dx_cm = (next_x - curr_x) * 100.0;
    let dy_cm = (next_y - curr_y) * 100.0;
    let distance_cm = (dx_cm * dx_cm + dy_cm * dy_cm).sqrt();

    let h_dir = if dx_cm.abs() < 4.0 {
        ""
    } else if dx_cm > 0.0 {
        "right"
    } else {
        "left"
    };
    let v_dir = if dy_cm.abs() < 4.0 {
        ""
    } else if dy_cm > 0.0 {
        "forward into the room"
    } else {
        "back toward the wall"
    };
    let direction_label = match (h_dir, v_dir) {
        ("", "") => "Hold position".to_string(),
        (h, "") => format!("Nudge {h}"),
        ("", v) => format!("Slide {v}"),
        (h, v) => format!("Move {h} & {v}"),
    };
    let move_instruction = format!(
        "Move speaker {:+.0} cm sideways and {:+.0} cm forward/back ({:.0} cm total).",
        dx_cm, dy_cm, distance_cm
    );

    Ok(PlacementStepResponse {
        next_x: round2(next_x),
        next_y: round2(next_y),
        delta_x_cm: round2(dx_cm),
        delta_y_cm: round2(dy_cm),
        distance_cm: round2(distance_cm),
        expected_improvement: if ei.is_finite() { round2(ei) } else { 0.0 },
        predicted_cost: round2(predicted_cost),
        step_number: req.history.len() + 1,
        direction_label,
        move_instruction,
        history_used: req.history.len(),
        bounds: bounds_pairs.into_iter().map(|(a, b)| [a, b]).collect(),
    })
}

// ---------------------------------------------------------------------------
// 4. Pareto Preference Scrubber (`POST /api/drc/pareto`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize)]
pub struct DrcParetoRequest {
    #[serde(default)]
    pub freqs_hz: Vec<f64>,
    #[serde(default)]
    pub mag_db: Vec<f64>,
    #[serde(default)]
    pub target_db: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParetoPointSummary {
    pub index: usize,
    pub max_boost_db: f64,
    pub minimax_err: f64,
    pub headroom_loss_db: f64,
    pub max_pre_ring_db: f64,
    pub transient_crest_delta_db: f64,
    pub label: String,
    pub is_knee: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct DrcParetoResponse {
    pub points: Vec<ParetoPointSummary>,
    pub knee_index: usize,
    pub solver: &'static str,
    pub seats_modeled: usize,
}

fn interp_db(f: f64, freqs: &[f64], vals: &[f64]) -> f64 {
    if freqs.is_empty() || vals.is_empty() {
        return 0.0;
    }
    if f <= freqs[0] {
        return vals[0];
    }
    let last = freqs.len() - 1;
    if f >= freqs[last] {
        return vals[last];
    }
    let idx = freqs.partition_point(|&v| v < f);
    let i0 = idx - 1;
    let i1 = idx;
    let lf = f.max(1.0).ln();
    let l0 = freqs[i0].max(1.0).ln();
    let l1 = freqs[i1].max(1.0).ln();
    let t = (lf - l0) / (l1 - l0).max(1e-9);
    vals[i0] * (1.0 - t) + vals[i1] * t
}

pub fn compute_drc_pareto(
    req: &DrcParetoRequest,
    fallback_scan: Option<&VirtualScanResponse>,
) -> Result<DrcParetoResponse, String> {
    let (freqs_in, mag_in, target_in): (Vec<f64>, Vec<f64>, Vec<f64>) =
        if !req.freqs_hz.is_empty()
            && req.freqs_hz.len() == req.mag_db.len()
            && req.freqs_hz.len() == req.target_db.len()
        {
            (req.freqs_hz.clone(), req.mag_db.clone(), req.target_db.clone())
        } else if let Some(scan) = fallback_scan {
            (scan.freqs_hz.clone(), scan.mag_db.clone(), scan.target_db.clone())
        } else {
            let (room, spk, mic) = default_room_and_poses();
            let f = log_spaced_freqs(64, 25.0, 2000.0);
            let m = room
                .modal_response_mag_db(spk, mic, &f, None, 260.0)
                .map_err(|e| e.to_string())?;
            let m_norm = normalize_curve_to_midband(&f, &m);
            let t = TasteParams::HARMAN_PRIOR.evaluate_curve_db(&f);
            (f, m_norm, t)
        };

    // Build 2-seat uniform frequency grid on [0, π] for real Clarabel SOCP
    let n_freqs = 17usize;
    let n_taps = 12usize;
    let mut seat1 = Vec::with_capacity(n_freqs);
    let mut seat2 = Vec::with_capacity(n_freqs);
    let mut target_lin = Vec::with_capacity(n_freqs);

    for k in 0..n_freqs {
        let f_hz = 40.0 + (k as f64 / (n_freqs - 1) as f64) * 320.0;
        let m_db = interp_db(f_hz, &freqs_in, &mag_in).clamp(-12.0, 12.0);
        let t_db = interp_db(f_hz, &freqs_in, &target_in).clamp(-6.0, 6.0);
        let m_lin = 10.0_f64.powf(m_db / 20.0);
        let t_lin = 10.0_f64.powf(t_db / 20.0);
        let phase = -0.008 * f_hz * (k as f64 / n_freqs as f64);
        seat1.push(Complex64::new(m_lin * phase.cos(), m_lin * phase.sin()));
        // Off-axis sofa seat with mild shift
        let m2_lin = 10.0_f64.powf((m_db + 1.8 * (k as f64 * 0.7).sin()) / 20.0);
        let p2 = phase - 0.12;
        seat2.push(Complex64::new(m2_lin * p2.cos(), m2_lin * p2.sin()));
        target_lin.push(t_lin);
    }

    let sweep_db = [0.0, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0];
    let frontier = compute_pareto_frontier(&[&seat1, &seat2], &target_lin, n_taps, &sweep_db)
        .map_err(|e| format!("Clarabel Pareto frontier failed: {e}"))?;

    let knee = frontier.knee_index;
    let total = frontier.points.len();
    let points = frontier
        .points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let label = if i == knee {
                "Recommended Balance".to_string()
            } else if i == 0 {
                "Max Dynamics / Headroom".to_string()
            } else if i + 1 == total {
                "Max Flatness".to_string()
            } else if i < knee {
                "Dynamic Tilt".to_string()
            } else {
                "Tight Sofa Lock".to_string()
            };
            ParetoPointSummary {
                index: i,
                max_boost_db: round2(p.max_boost_db),
                minimax_err: round2(p.minimax_err),
                headroom_loss_db: round2(p.headroom_loss_db),
                max_pre_ring_db: round2(p.solution.max_pre_ring_db),
                transient_crest_delta_db: round2(transient_punch_delta_db(&p.solution.taps, 48_000.0)),
                label,
                is_knee: i == knee,
            }
        })
        .collect();

    Ok(DrcParetoResponse {
        points,
        knee_index: knee,
        solver: "clarabel-socp",
        seats_modeled: 2,
    })
}

// ---------------------------------------------------------------------------
// 5. Preference BO A/B Taste Wizard (`POST /api/preference/next`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct PreferenceChoice {
    pub a: TasteParams,
    pub b: TasteParams,
    pub outcome: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct PreferenceNextRequest {
    #[serde(default)]
    pub choices: Vec<PreferenceChoice>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PreferencePairOut {
    pub a: TasteParams,
    pub b: TasteParams,
    pub b_loudness_offset_db: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PreferenceNextResponse {
    pub pair: PreferencePairOut,
    pub estimate: TasteParams,
    pub flavor_label: String,
    pub flavor_description: String,
    pub curve_freqs_hz: Vec<f64>,
    pub a_curve_db: Vec<f64>,
    pub b_curve_db: Vec<f64>,
    pub n_choices: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub updated_scan: Option<VirtualScanResponse>,
}

fn describe_flavor(est: &TasteParams) -> (String, String) {
    if est.bass_db >= 4.8 {
        (
            "Warm & Punchy".to_string(),
            "Rich low end with lively energy and smooth highs.".to_string(),
        )
    } else if est.bass_db <= 1.2 {
        (
            "Crisp & Lean".to_string(),
            "Clean, fast bass that puts voices and instruments up front.".to_string(),
        )
    } else if est.voice_db >= 1.0 {
        (
            "Clear & Forward".to_string(),
            "Singers stand right in front with natural warmth underneath.".to_string(),
        )
    } else if est.tilt_db_oct <= -1.1 {
        (
            "Relaxed & Velvety".to_string(),
            "Gentle top end made for long, fatigue-free evening sessions.".to_string(),
        )
    } else {
        (
            "Balanced Studio Warmth".to_string(),
            "Natural everyday balance loved across acoustic, pop, and film.".to_string(),
        )
    }
}

pub fn compute_preference_next(req: &PreferenceNextRequest) -> Result<PreferenceNextResponse, String> {
    let mut bo = PreferenceBo::default();
    for c in &req.choices {
        let outcome = match c.outcome.to_ascii_lowercase().as_str() {
            "a" | "prefera" | "prefer_a" => PreferenceOutcome::PreferA,
            "b" | "preferb" | "prefer_b" => PreferenceOutcome::PreferB,
            _ => PreferenceOutcome::Tie,
        };
        bo.record(c.a, c.b, outcome);
    }

    let pair = bo.suggest_next_pair();
    let estimate = bo.best_estimate();
    let (flavor_label, flavor_description) = describe_flavor(&estimate);
    let curve_freqs_hz = log_spaced_freqs(32, 25.0, 16_000.0);
    let a_curve_db = pair.a.evaluate_curve_db(&curve_freqs_hz).into_iter().map(round2).collect();
    let b_curve_db = pair.b.evaluate_curve_db(&curve_freqs_hz).into_iter().map(round2).collect();

    Ok(PreferenceNextResponse {
        pair: PreferencePairOut {
            a: pair.a,
            b: pair.b,
            b_loudness_offset_db: round2(pair.b_loudness_offset_db),
        },
        estimate,
        flavor_label,
        flavor_description,
        curve_freqs_hz: curve_freqs_hz.into_iter().map(round2).collect(),
        a_curve_db,
        b_curve_db,
        n_choices: req.choices.len(),
        updated_scan: None,
    })
}

// ---------------------------------------------------------------------------
// 6. DIY Room Treatment Generator (`POST /api/treatment/plan`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct TreatmentPlanRequest {
    #[serde(default = "default_modal_freq")]
    pub freq_hz: f64,
    #[serde(default = "default_thickness_cm")]
    pub thickness_cm: f64,
    #[serde(default = "default_prime")]
    pub prime: u32,
}

fn default_thickness_cm() -> f64 {
    10.0
}
fn default_prime() -> u32 {
    7
}

#[derive(Debug, Clone, Serialize)]
pub struct TreatmentPlanResponse {
    pub freq_hz: f64,
    pub thickness_cm: f64,
    pub miki_freqs_hz: Vec<f64>,
    pub miki_alpha: Vec<f64>,
    pub miki_alpha_at_target: f64,
    pub helmholtz_slat: serde_json::Value,
    pub mlv_membrane: serde_json::Value,
    pub qrd: serde_json::Value,
    pub coiled_metamaterial: serde_json::Value,
    pub qrd_openscad: String,
    pub qrd_stl: String,
    pub coiled_openscad: String,
}

fn sanitize_odd_prime(p: u32) -> usize {
    match p {
        3 | 5 | 7 | 11 | 13 | 17 | 19 | 23 => p as usize,
        x if x < 5 => 5,
        x if x < 9 => 7,
        x if x < 12 => 11,
        x if x < 15 => 13,
        _ => 17,
    }
}

pub fn compute_treatment_plan(req: &TreatmentPlanRequest) -> Result<TreatmentPlanResponse, String> {
    let freq_hz = req.freq_hz.clamp(30.0, 1200.0);
    let thickness_cm = req.thickness_cm.clamp(2.5, 40.0);
    let thickness_m = thickness_cm / 100.0;
    let prime_n = sanitize_odd_prime(req.prime);
    let c = 343.0;
    let rho0 = 1.21;

    // 1. Miki porous absorber curve (rockwool 10,000 Rayl/m + 5 cm air gap)
    let miki_freqs = log_spaced_freqs(36, 30.0, 4000.0);
    let miki_alpha = miki_porous_absorber(&miki_freqs, thickness_m, 10_000.0, 0.05)
        .map_err(|e| format!("Miki failed: {e}"))?;
    let miki_at_target = miki_porous_absorber(&[freq_hz], thickness_m, 10_000.0, 0.05)
        .map(|v| v[0])
        .unwrap_or(0.0);

    // 2. Helmholtz slat resonator dimensions targeting freq_hz
    let slot_w_m = 0.012;
    let slat_b_m = 0.088;
    let panel_t_m = 0.018;
    let open_ratio = slot_w_m / (slot_w_m + slat_b_m);
    let end_corr = -(2.0 * slot_w_m / PI) * (0.5 * PI * open_ratio).sin().ln();
    let t_eff = panel_t_m + end_corr;
    let cavity_d_m = ((c / (2.0 * PI * freq_hz)).powi(2) * open_ratio / t_eff).clamp(0.04, 0.50);
    let tuned_hz = helmholtz_slat_freq(slot_w_m, slat_b_m, panel_t_m, cavity_d_m, c)
        .unwrap_or(freq_hz);

    // 3. MLV limp-mass membrane trap sizing targeting freq_hz
    let mlv_mass_kg_m2 = 4.9_f64; // ~1 lb/sq ft mass-loaded vinyl
    let mlv_cavity_m = ((60.0 / freq_hz).powi(2) / mlv_mass_kg_m2).clamp(0.03, 0.45);
    let mlv_tuned_hz = membrane_trap_freq(mlv_mass_kg_m2, mlv_cavity_m).unwrap_or(freq_hz);

    // 4. QRD Schroeder diffuser (design frequency tuned to upper scattering band >= 350 Hz if bass freq entered)
    let qrd_f_design = freq_hz.max(350.0);
    let qrd = qrd_diffuser(prime_n, qrd_f_design, c).map_err(|e| format!("QRD failed: {e}"))?;
    let qrd_openscad = qrd_to_openscad(&qrd);
    let qrd_stl = qrd_to_ascii_stl(&qrd);

    // 5. Coiled-space metamaterial bass tile (Li & Assouar 2016)
    let coiled = coiled_metamaterial_plan(freq_hz, c, rho0)
        .map_err(|e| format!("Coiled metamaterial failed: {e}"))?;
    let coiled_openscad = coiled_metamaterial_openscad(&coiled);

    Ok(TreatmentPlanResponse {
        freq_hz: round2(freq_hz),
        thickness_cm: round2(thickness_cm),
        miki_freqs_hz: miki_freqs.into_iter().map(round2).collect(),
        miki_alpha: miki_alpha.into_iter().map(round2).collect(),
        miki_alpha_at_target: round2(miki_at_target),
        helmholtz_slat: serde_json::json!({
            "slot_width_mm": round2(slot_w_m * 1000.0),
            "slat_width_mm": round2(slat_b_m * 1000.0),
            "panel_thickness_mm": round2(panel_t_m * 1000.0),
            "cavity_depth_cm": round2(cavity_d_m * 100.0),
            "tuned_hz": round2(tuned_hz),
        }),
        mlv_membrane: serde_json::json!({
            "mass_kg_m2": mlv_mass_kg_m2,
            "cavity_depth_cm": round2(mlv_cavity_m * 100.0),
            "tuned_hz": round2(mlv_tuned_hz),
        }),
        qrd: serde_json::to_value(&qrd).unwrap_or_default(),
        coiled_metamaterial: serde_json::to_value(&coiled).unwrap_or_default(),
        qrd_openscad,
        qrd_stl,
        coiled_openscad,
    })
}

// ---------------------------------------------------------------------------
// 7. Universal Export (`POST /api/export`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct ExportRequest {
    #[serde(default = "default_export_format")]
    pub format: String,
    #[serde(default)]
    pub label: Option<String>,
}

fn default_export_format() -> String {
    "pipewire".to_string()
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportArtifactOut {
    pub id: String,
    pub filename: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportResponse {
    pub format: String,
    pub filename: String,
    pub content: String,
    pub biquad_count: usize,
    pub preamp_db: f64,
    pub artifacts: Vec<ExportArtifactOut>,
}

fn default_correction(label: Option<String>) -> Result<CanonicalCorrection, String> {
    let (_, corr) = run_virtual_scan(&VirtualScanRequest {
        inject_bark: false,
        drift_ppm: 0.0,
        inject_rattle: false,
    })?;
    let mut c = corr;
    if let Some(l) = label {
        if !l.trim().is_empty() {
            c.label = l;
        }
    }
    Ok(c)
}

pub fn export_config(
    req: &ExportRequest,
    cached: Option<CanonicalCorrection>,
) -> Result<ExportResponse, String> {
    let mut corr = match cached {
        Some(c) => c,
        None => default_correction(req.label.clone())?,
    };
    if let Some(label) = &req.label {
        if !label.trim().is_empty() {
            corr.label = label.clone();
        }
    }
    let biquad_count = corr.channels.first().map(|c| c.biquads.len()).unwrap_or(0);
    let preamp_db = round2(corr.preamp_db);

    let key = req.format.trim().to_ascii_lowercase();
    if key == "all" {
        let all = export_all_targets(&corr).map_err(|e| e.to_string())?;
        let ids = [
            "equalizer_apo",
            "pipewire",
            "easyeffects",
            "camilladsp",
            "wavelet",
            "poweramp",
            "minidsp",
            "wiim",
        ];
        let artifacts: Vec<ExportArtifactOut> = all
            .into_iter()
            .zip(ids.iter())
            .map(|(a, id)| ExportArtifactOut {
                id: (*id).to_string(),
                filename: a.filename,
                content: a.content,
            })
            .collect();
        let first = artifacts.first().cloned().unwrap();
        return Ok(ExportResponse {
            format: "all".to_string(),
            filename: first.filename,
            content: first.content,
            biquad_count,
            preamp_db,
            artifacts,
        });
    }

    let exporter: &dyn ExportTarget = match key.as_str() {
        "equalizer_apo" | "eqapo" | "apo" => &EqualizerApoExporter,
        "pipewire" | "pw" => &PipeWireFilterChainExporter,
        "easyeffects" | "ee" => &EasyEffectsExporter,
        "camilladsp" | "camilla" => &CamillaDspExporter,
        "wavelet" => &WaveletGraphicEqExporter,
        "poweramp" => &PowerampJsonExporter,
        "minidsp" => &MiniDspBiquadsExporter,
        "wiim" => &WiimPeqJsonExporter,
        other => {
            return Err(format!(
                "unknown export format '{other}'; expected one of: equalizer_apo, pipewire, easyeffects, camilladsp, wavelet, poweramp, minidsp, wiim, all"
            ));
        }
    };

    let artifact = exporter
        .export(&corr)
        .map_err(|e| format!("export failed: {e}"))?;

    Ok(ExportResponse {
        format: key.clone(),
        filename: artifact.filename.clone(),
        content: artifact.content.clone(),
        biquad_count,
        preamp_db,
        artifacts: vec![ExportArtifactOut {
            id: key,
            filename: artifact.filename,
            content: artifact.content,
        }],
    })
}
