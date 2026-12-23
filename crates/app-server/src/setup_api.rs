//! Persistent Studio Session, photo upload with offline `tesseract` OCR,
//! current EQ/REW settings import, saved measurement runs, and target tuning.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    extract::{Path as AxumPath, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use openschroeder_core::drc::{anchor_target_curve, biquad_mag_db, rbj_biquad_coeffs, PerceptualDrcSolver};
use openschroeder_core::traits::DrcSolver;
use openschroeder_core::types::{BiquadBand, BiquadKind, CanonicalCorrection, RoomGeometry};
use openschroeder_core::ux::{compute_sound_score, find_banned_jargon, solve_analog_knobs};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::dsp_api::{
    build_action_plan, compute_curve_repeatability_db, compute_measurement_metrics,
    format_knob_advice, normalize_speaker_type, re_solve_scan_for_taste, MagicModeSummary,
    MeasurementMetrics, RoomProfile, RoomSummary, VirtualScanResponse,
};
use crate::AppState;

const MAX_PHOTO_BYTES: usize = 12 * 1024 * 1024;

pub fn resolve_data_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("OPENSCHROEDER_DATA_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir);
    }
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join("openschroeder");
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    home.join(".local").join("share").join("openschroeder")
}

fn session_file_path() -> PathBuf {
    resolve_data_dir().join("studio_session.json")
}

fn uploads_dir() -> PathBuf {
    resolve_data_dir().join("uploads")
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn round2(v: f64) -> f64 {
    if v.is_finite() {
        (v * 100.0).round() / 100.0
    } else {
        0.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurrentDials {
    #[serde(default)]
    pub has_tone_controls: bool,
    #[serde(default)]
    pub bass_db: f64,
    #[serde(default)]
    pub treble_db: f64,
    pub sub_gain_db: Option<f64>,
    pub sub_crossover_hz: Option<f64>,
}

impl Default for CurrentDials {
    fn default() -> Self {
        Self {
            has_tone_controls: false,
            bass_db: 0.0,
            treble_db: 0.0,
            sub_gain_db: None,
            sub_crossover_hz: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UploadedPhoto {
    pub id: String,
    pub filename: String,
    pub tag: String,
    pub mime: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub size_bytes: usize,
    pub ocr_text: String,
    pub detected_brands: Vec<String>,
    pub detected_controls: Vec<String>,
    pub ocr_status: String,
    pub uploaded_at_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportedEqSummary {
    pub filename: String,
    pub format: String,
    pub preamp_db: f64,
    pub bands: Vec<BiquadBand>,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedRun {
    pub id: String,
    pub label: String,
    pub timestamp_ms: u64,
    pub data_source: String,
    pub metrics: MeasurementMetrics,
    pub scan: VirtualScanResponse,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MicCalibration {
    pub filename: String,
    pub points: Vec<[f64; 2]>,
    pub f_min_hz: f64,
    pub f_max_hz: f64,
    pub summary: String,
}

fn default_playback_source() -> String {
    "laptop".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioSession {
    #[serde(default)]
    pub room: RoomProfile,
    #[serde(default)]
    pub gear_notes: String,
    #[serde(default)]
    pub current_dials: CurrentDials,
    #[serde(default)]
    pub photos: Vec<UploadedPhoto>,
    #[serde(default)]
    pub imported_eq: Option<ImportedEqSummary>,
    #[serde(default)]
    pub mic_cal: Option<MicCalibration>,
    #[serde(default = "default_playback_source")]
    pub playback_source: String,
    #[serde(default)]
    pub runs: Vec<SavedRun>,
    #[serde(default)]
    pub active_run_id: Option<String>,
}

impl Default for StudioSession {
    fn default() -> Self {
        Self {
            room: RoomProfile::default(),
            gear_notes: String::new(),
            current_dials: CurrentDials::default(),
            photos: Vec::new(),
            imported_eq: None,
            mic_cal: None,
            playback_source: default_playback_source(),
            runs: Vec::new(),
            active_run_id: None,
        }
    }
}

pub fn load_studio_session() -> StudioSession {
    let path = session_file_path();
    fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_studio_session(session: &StudioSession) {
    let dir = resolve_data_dir();
    if fs::create_dir_all(&dir).is_err() {
        return;
    }
    if let Ok(json) = serde_json::to_string_pretty(session) {
        let _ = fs::write(session_file_path(), json);
    }
}

pub fn record_saved_run(
    session: &mut StudioSession,
    label_prefix: &str,
    data_source: &str,
    mut scan: VirtualScanResponse,
    noise_floor_dbfs: Option<f64>,
    snr_db: Option<f64>,
) -> SavedRun {
    let prev_same = session
        .runs
        .iter()
        .rev()
        .find(|r| r.data_source == data_source);
    let rep_db = prev_same.and_then(|p| {
        compute_curve_repeatability_db(&scan.freqs_hz, &scan.mag_db, &p.scan.freqs_hz, &p.scan.mag_db)
    });
    let prev_uncal = scan.metrics.as_ref().map(|m| m.uncalibrated_low_bass).unwrap_or(false);
    let metrics = compute_measurement_metrics(
        &scan.freqs_hz,
        &scan.mag_db,
        &scan.target_db,
        &scan.corrected_db,
        scan.verified_mag_db.as_deref(),
        noise_floor_dbfs,
        snr_db,
        rep_db,
        prev_uncal,
    );
    scan.metrics = Some(metrics.clone());
    let run_num = session.runs.len() + 1;
    let id = format!("run_{}_{}", now_ms(), run_num);
    let run = SavedRun {
        id: id.clone(),
        label: format!("{label_prefix} #{run_num}"),
        timestamp_ms: now_ms(),
        data_source: data_source.to_string(),
        metrics,
        scan,
    };
    session.active_run_id = Some(id);
    session.runs.push(run.clone());
    if session.runs.len() > 25 {
        let drop_n = session.runs.len() - 25;
        session.runs.drain(0..drop_n);
    }
    save_studio_session(session);
    run
}

// ---------------------------------------------------------------------------
// Base64 decoding & image magic detection (pure Rust, zero extra crates)
// ---------------------------------------------------------------------------

fn decode_b64_char(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let raw = if let Some(idx) = input.find(";base64,") {
        &input[idx + 8..]
    } else {
        input
    };
    let clean: Vec<u8> = raw
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.is_empty() {
        return Err("Empty file data.".to_string());
    }
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    let mut buf = [0_u8; 4];
    let mut len = 0_usize;
    for b in clean {
        if b == b'=' {
            break;
        }
        let val = decode_b64_char(b).ok_or_else(|| "Invalid base64 encoding.".to_string())?;
        buf[len] = val;
        len += 1;
        if len == 4 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            out.push(((buf[1] & 0x0F) << 4) | (buf[2] >> 2));
            out.push(((buf[2] & 0x03) << 6) | buf[3]);
            len = 0;
        }
    }
    if len == 2 {
        out.push((buf[0] << 2) | (buf[1] >> 4));
    } else if len == 3 {
        out.push((buf[0] << 2) | (buf[1] >> 4));
        out.push(((buf[1] & 0x0F) << 4) | (buf[2] >> 2));
    } else if len == 1 {
        return Err("Truncated base64 stream.".to_string());
    }
    Ok(out)
}

fn detect_image_type(bytes: &[u8]) -> Option<(&'static str, &'static str)> {
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        Some(("image/jpeg", "jpg"))
    } else if bytes.len() >= 8 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
        Some(("image/png", "png"))
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some(("image/webp", "webp"))
    } else if bytes.len() >= 6 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a") {
        Some(("image/gif", "gif"))
    } else {
        None
    }
}

fn probe_image_dimensions(path: &Path) -> (Option<u32>, Option<u32>) {
    let out = match Command::new("identify")
        .args(["-format", "%w %h"])
        .arg(path)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).to_string(),
        _ => return (None, None),
    };
    let mut parts = out.split_whitespace();
    let w = parts.next().and_then(|s| s.parse::<u32>().ok());
    let h = parts.next().and_then(|s| s.parse::<u32>().ok());
    (w, h)
}

fn run_offline_ocr(path: &Path) -> (String, Vec<String>, Vec<String>, String) {
    let out = Command::new("timeout")
        .args(["6s", "tesseract"])
        .arg(path)
        .args(["stdout", "--psm", "11"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output();

    let text = match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout)
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join(" "),
        Ok(_) => {
            return (
                String::new(),
                vec![],
                vec![],
                "Photo saved — OCR could not read text cleanly; confirm gear below.".to_string(),
            );
        }
        Err(_) => {
            return (
                String::new(),
                vec![],
                vec![],
                "Photo saved — offline OCR tool unavailable; confirm gear below.".to_string(),
            );
        }
    };

    let lower = text.to_ascii_lowercase();
    let brand_list = [
        "Luxman", "Marantz", "Denon", "Yamaha", "Sony", "NAD", "Rotel", "Onkyo", "Pioneer",
        "Technics", "KEF", "Klipsch", "B&W", "ELAC", "SVS", "Genelec", "Focal", "Wharfedale",
        "Polk", "JBL", "Bose", "Sonos", "WiiM", "miniDSP", "Sennheiser", "Harman", "Cambridge",
    ];
    let control_list = [
        "Bass", "Treble", "Balance", "Loudness", "Tone", "Crossover", "Phase", "Gain", "Volume",
        "Subsonic", "Direct", "Filter", "Mono", "Sub",
    ];

    let detected_brands: Vec<String> = brand_list
        .iter()
        .filter(|b| lower.contains(&b.to_ascii_lowercase()))
        .map(|s| s.to_string())
        .collect();
    let detected_controls: Vec<String> = control_list
        .iter()
        .filter(|c| lower.contains(&c.to_ascii_lowercase()))
        .map(|s| s.to_string())
        .collect();

    let clipped_text: String = text.chars().take(400).collect();
    let status = if clipped_text.is_empty() {
        "Photo saved — no printed text readable; confirm gear below.".to_string()
    } else if !detected_brands.is_empty() || !detected_controls.is_empty() {
        "Read printed labels offline".to_string()
    } else {
        "Read text offline — confirm gear & dials below.".to_string()
    };

    (clipped_text, detected_brands, detected_controls, status)
}

// ---------------------------------------------------------------------------
// 1. Setup Endpoints (`GET/POST /api/setup`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct UpdateSetupRequest {
    pub gear_notes: Option<String>,
    pub current_dials: Option<CurrentDials>,
    pub speaker_type: Option<String>,
    pub lx: Option<f64>,
    pub ly: Option<f64>,
    pub lz: Option<f64>,
    pub speaker: Option<[f64; 3]>,
    pub mic: Option<[f64; 3]>,
    pub geometry_measured: Option<bool>,
    pub playback_source: Option<String>,
}

pub async fn api_get_setup(State(state): State<Arc<AppState>>) -> Json<StudioSession> {
    let mut sess = state.session.read().await.clone();
    sess.room = state.active_room.read().await.clone();
    Json(sess)
}

pub async fn api_update_setup(
    State(state): State<Arc<AppState>>,
    Json(req): Json<UpdateSetupRequest>,
) -> Json<StudioSession> {
    let mut room = state.active_room.read().await.clone();
    if let Some(st) = req.speaker_type.as_deref() {
        room.speaker_type = normalize_speaker_type(st);
    }
    if req.lx.is_some() || req.ly.is_some() || req.lz.is_some() {
        let prev_type = room.speaker_type.clone();
        let prev_m = room.geometry_measured;
        room = RoomProfile::from_dims(
            req.lx.unwrap_or(room.lx),
            req.ly.unwrap_or(room.ly),
            req.lz.unwrap_or(room.lz),
            "custom",
        );
        room.speaker_type = prev_type;
        room.geometry_measured = req.geometry_measured.unwrap_or(prev_m);
    }
    if let Some(gm) = req.geometry_measured {
        room.geometry_measured = gm;
    }
    if let Some(spk) = req.speaker {
        room.speaker = [
            round2(spk[0].clamp(0.2, room.lx - 0.2)),
            round2(spk[1].clamp(0.2, room.ly - 0.2)),
            round2(spk[2].clamp(0.2, room.lz - 0.2)),
        ];
    }
    if let Some(mic) = req.mic {
        room.mic = [
            round2(mic[0].clamp(0.2, room.lx - 0.2)),
            round2(mic[1].clamp(0.2, room.ly - 0.2)),
            round2(mic[2].clamp(0.2, room.lz - 0.2)),
        ];
    }
    *state.active_room.write().await = room.clone();

    let mut sess = state.session.write().await;
    sess.room = room;
    if let Some(notes) = req.gear_notes {
        sess.gear_notes = notes.chars().take(500).collect();
    }
    if let Some(dials) = req.current_dials {
        sess.current_dials = dials;
    }
    if let Some(src) = req.playback_source.as_deref() {
        sess.playback_source = match src {
            "external_analog" => "external_analog".to_string(),
            _ => "laptop".to_string(),
        };
    }
    save_studio_session(&sess);
    Json(sess.clone())
}

// ---------------------------------------------------------------------------
// 2. Photo Upload / Serve / Delete (`POST /api/setup/photo`, `GET/DELETE /api/setup/photo/:id`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct PhotoUploadRequest {
    pub filename: String,
    #[serde(default = "default_photo_tag")]
    pub tag: String,
    pub data_base64: String,
}

fn default_photo_tag() -> String {
    "gear".to_string()
}

pub async fn api_upload_photo(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PhotoUploadRequest>,
) -> Result<Json<UploadedPhoto>, (StatusCode, String)> {
    let bytes = decode_base64(&req.data_base64).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    if bytes.len() > MAX_PHOTO_BYTES {
        return Err((
            StatusCode::PAYLOAD_TOO_LARGE,
            "Photo exceeds 12 MB limit.".to_string(),
        ));
    }
    let (mime, ext) = detect_image_type(&bytes).ok_or_else(|| {
        (
            StatusCode::BAD_REQUEST,
            "Unsupported image format (use JPEG, PNG, WebP, or GIF).".to_string(),
        )
    })?;

    let id = format!("photo_{}_{}", now_ms(), ext);
    let safe_name = Path::new(&req.filename)
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| format!("upload.{ext}"));
    let tag = match req.tag.as_str() {
        "amp" | "speakers" | "room" | "subwoofer" | "gear" => req.tag.clone(),
        _ => "gear".to_string(),
    };

    let size_bytes = bytes.len();
    let dir = uploads_dir();
    let path = dir.join(format!("{id}.{ext}"));

    let (width, height, ocr_text, detected_brands, detected_controls, ocr_status) =
        tokio::task::spawn_blocking(move || -> Result<_, String> {
            fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            fs::write(&path, &bytes).map_err(|e| e.to_string())?;
            let (w, h) = probe_image_dimensions(&path);
            let (text, brands, ctrls, status) = run_offline_ocr(&path);
            Ok((w, h, text, brands, ctrls, status))
        })
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;

    let photo = UploadedPhoto {
        id,
        filename: safe_name,
        tag,
        mime: mime.to_string(),
        width,
        height,
        size_bytes,
        ocr_text,
        detected_brands,
        detected_controls,
        ocr_status,
        uploaded_at_ms: now_ms(),
    };

    let mut sess = state.session.write().await;
    sess.photos.push(photo.clone());
    save_studio_session(&sess);
    Ok(Json(photo))
}

fn find_photo_path(id: &str) -> Option<(PathBuf, &'static str)> {
    if !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        return None;
    }
    let dir = uploads_dir();
    for (ext, mime) in [
        ("jpg", "image/jpeg"),
        ("png", "image/png"),
        ("webp", "image/webp"),
        ("gif", "image/gif"),
    ] {
        let p = dir.join(format!("{id}.{ext}"));
        if p.is_file() {
            return Some((p, mime));
        }
    }
    None
}

pub async fn api_get_photo(AxumPath(id): AxumPath<String>) -> Result<Response, (StatusCode, String)> {
    let (path, mime) =
        find_photo_path(&id).ok_or_else(|| (StatusCode::NOT_FOUND, "Photo not found.".to_string()))?;
    let bytes = tokio::task::spawn_blocking(move || fs::read(path))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::NOT_FOUND, e.to_string()))?;
    Ok((
        StatusCode::OK,
        [(header::CONTENT_TYPE, mime), (header::CACHE_CONTROL, "no-store")],
        bytes,
    )
        .into_response())
}

pub async fn api_delete_photo(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Json<Value> {
    if let Some((path, _)) = find_photo_path(&id) {
        let _ = fs::remove_file(path);
    }
    let mut sess = state.session.write().await;
    sess.photos.retain(|p| p.id != id);
    save_studio_session(&sess);
    Json(serde_json::json!({ "deleted": id }))
}

// ---------------------------------------------------------------------------
// 3. Settings / REW Measurement Import (`POST /api/setup/import`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct ImportSettingsRequest {
    pub filename: String,
    pub content: String,
}

#[derive(Debug, Serialize)]
pub struct ImportSettingsResponse {
    pub kind: String,
    pub imported_eq: Option<ImportedEqSummary>,
    pub imported_run: Option<SavedRun>,
    pub message: String,
}

fn parse_eqapo_text(filename: &str, text: &str) -> Option<ImportedEqSummary> {
    let mut preamp_db = 0.0_f64;
    let mut bands = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix("Preamp:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(v) = tok.parse::<f64>() {
                    if v.is_finite() {
                        preamp_db = v;
                    }
                }
            }
        } else if line.starts_with("Filter ") && line.contains(": ON ") {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            let kind = if tokens.contains(&"LSC") || tokens.contains(&"LS") {
                BiquadKind::LowShelf
            } else if tokens.contains(&"HSC") || tokens.contains(&"HS") {
                BiquadKind::HighShelf
            } else {
                BiquadKind::Peaking
            };
            let mut freq_hz = None;
            let mut gain_db = None;
            let mut q = None;
            for w in tokens.windows(2) {
                match w[0] {
                    "Fc" => freq_hz = w[1].parse::<f64>().ok(),
                    "Gain" => gain_db = w[1].parse::<f64>().ok(),
                    "Q" => q = w[1].parse::<f64>().ok(),
                    _ => {}
                }
            }
            if let (Some(f), Some(g)) = (freq_hz, gain_db) {
                bands.push(BiquadBand {
                    kind,
                    freq_hz: f,
                    gain_db: g,
                    q: q.unwrap_or(1.0).max(0.1),
                    enabled: true,
                });
            }
        }
    }
    if bands.is_empty() && !text.contains("Preamp:") {
        return None;
    }
    let summary = format!(
        "Imported {} filter bands (preamp {:.1} dB) from Equalizer APO file.",
        bands.len(),
        preamp_db
    );
    Some(ImportedEqSummary {
        filename: filename.to_string(),
        format: "equalizer_apo".to_string(),
        preamp_db: round2(preamp_db),
        bands,
        summary,
    })
}

fn parse_easyeffects_json(filename: &str, text: &str) -> Option<ImportedEqSummary> {
    let val: Value = serde_json::from_str(text).ok()?;
    let eq = val.get("output")?.get("equalizer#0")?;
    let preamp_db = eq.get("input-gain").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let mut bands = Vec::new();
    if let Some(left) = eq.get("left").and_then(|v| v.as_object()) {
        let mut keys: Vec<_> = left.keys().collect();
        keys.sort();
        for k in keys {
            let b = &left[k];
            let f = b.get("frequency").and_then(|v| v.as_f64());
            let g = b.get("gain").and_then(|v| v.as_f64());
            let q = b.get("q").and_then(|v| v.as_f64()).unwrap_or(1.0);
            let mode = b.get("type").and_then(|v| v.as_str()).unwrap_or("Bell");
            let kind = if mode.to_ascii_lowercase().contains("low") {
                BiquadKind::LowShelf
            } else if mode.to_ascii_lowercase().contains("high") {
                BiquadKind::HighShelf
            } else {
                BiquadKind::Peaking
            };
            if let (Some(freq_hz), Some(gain_db)) = (f, g) {
                bands.push(BiquadBand {
                    kind,
                    freq_hz,
                    gain_db,
                    q: q.max(0.1),
                    enabled: true,
                });
            }
        }
    }
    if bands.is_empty() {
        return None;
    }
    let summary = format!(
        "Imported {} filter bands (input gain {:.1} dB) from EasyEffects JSON.",
        bands.len(),
        preamp_db
    );
    Some(ImportedEqSummary {
        filename: filename.to_string(),
        format: "easyeffects".to_string(),
        preamp_db: round2(preamp_db),
        bands,
        summary,
    })
}

fn parse_wavelet_text(filename: &str, text: &str) -> Option<ImportedEqSummary> {
    let body = text.trim().strip_prefix("GraphicEQ:")?;
    let mut bands = Vec::new();
    for seg in body.split(';') {
        let mut parts = seg.split_whitespace();
        if let (Some(fs), Some(gs)) = (parts.next(), parts.next()) {
            if let (Ok(f), Ok(g)) = (fs.parse::<f64>(), gs.parse::<f64>()) {
                bands.push(BiquadBand {
                    kind: BiquadKind::Peaking,
                    freq_hz: f,
                    gain_db: g,
                    q: 2.5,
                    enabled: g.abs() > 0.05,
                });
            }
        }
    }
    if bands.is_empty() {
        return None;
    }
    let active = bands.iter().filter(|b| b.enabled).count();
    let summary = format!(
        "Imported {}-band Wavelet GraphicEQ ({active} active adjustments).",
        bands.len()
    );
    Some(ImportedEqSummary {
        filename: filename.to_string(),
        format: "wavelet".to_string(),
        preamp_db: 0.0,
        bands,
        summary,
    })
}

fn parse_rew_fr_text(text: &str) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut freqs = Vec::new();
    let mut mags = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('*') || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split(|c: char| c.is_whitespace() || c == ',').filter(|s| !s.is_empty());
        let (Some(fs), Some(ms)) = (parts.next(), parts.next()) else {
            continue;
        };
        if let (Ok(f), Ok(m)) = (fs.parse::<f64>(), ms.parse::<f64>()) {
            if (10.0..=24_000.0).contains(&f) && m.is_finite() {
                freqs.push(f);
                mags.push(m);
            }
        }
    }
    if freqs.len() < 16 {
        None
    } else {
        Some((freqs, mags))
    }
}

pub async fn api_import_settings(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ImportSettingsRequest>,
) -> Result<Json<ImportSettingsResponse>, (StatusCode, String)> {
    let text = req.content.trim();
    if text.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "Uploaded file is empty.".to_string()));
    }

    if let Some(eq) = parse_eqapo_text(&req.filename, text)
        .or_else(|| parse_easyeffects_json(&req.filename, text))
        .or_else(|| parse_wavelet_text(&req.filename, text))
    {
        let msg = eq.summary.clone();
        let mut sess = state.session.write().await;
        sess.imported_eq = Some(eq.clone());
        save_studio_session(&sess);
        return Ok(Json(ImportSettingsResponse {
            kind: "eq_settings".to_string(),
            imported_eq: Some(eq),
            imported_run: None,
            message: msg,
        }));
    }

    if let Some((raw_freqs, raw_mags)) = parse_rew_fr_text(text) {
        let taste = *state.active_taste.read().await;
        let room = state.active_room.read().await.clone();
        let (scan, corr) = tokio::task::spawn_blocking(move || -> Result<_, String> {
            let f_min = raw_freqs[0].max(20.0);
            let f_max = raw_freqs[raw_freqs.len() - 1].min(20_000.0);
            let grid: Vec<f64> = (0..96)
                .map(|i| f_min * (f_max / f_min).powf(i as f64 / 95.0))
                .collect();
            let mag_db: Vec<f64> = grid
                .iter()
                .map(|&g| {
                    let idx = raw_freqs.partition_point(|&x| x < g);
                    if idx == 0 {
                        raw_mags[0]
                    } else if idx >= raw_freqs.len() {
                        raw_mags[raw_freqs.len() - 1]
                    } else {
                        let t = (g - raw_freqs[idx - 1]) / (raw_freqs[idx] - raw_freqs[idx - 1]).max(1e-9);
                        raw_mags[idx - 1] * (1.0 - t) + raw_mags[idx] * t
                    }
                })
                .collect();
            let mut mid: Vec<f64> = grid
                .iter()
                .zip(mag_db.iter())
                .filter(|(&f, _)| (400.0..=2000.0).contains(&f))
                .map(|(_, &v)| v)
                .collect();
            mid.sort_by(|a, b| a.total_cmp(b));
            let off = mid.get(mid.len() / 2).copied().unwrap_or(0.0);
            let mag_norm: Vec<f64> = mag_db.iter().map(|&v| round2((v - off).clamp(-24.0, 18.0))).collect();

            let raw_target = taste.evaluate_curve_db(&grid);
            let (_off, anchored, _pa) =
                anchor_target_curve(&grid, &mag_norm, &raw_target, None, 4.0, 1.0).map_err(|e| e.to_string())?;
            let corr = PerceptualDrcSolver::default()
                .solve(&grid, &mag_norm, &raw_target, 48_000, 10)
                .map_err(|e| e.to_string())?;
            let mut eq = vec![0.0; grid.len()];
            for b in &corr.channels[0].biquads {
                if !b.enabled {
                    continue;
                }
                if let Ok(c) = rbj_biquad_coeffs(b.kind, b.freq_hz, b.gain_db, b.q, 48_000.0) {
                    let m = biquad_mag_db(&c, &grid, 48_000.0);
                    for (dst, v) in eq.iter_mut().zip(m.iter()) {
                        *dst += *v;
                    }
                }
            }
            let corrected_db: Vec<f64> = mag_norm
                .iter()
                .zip(eq.iter())
                .map(|(m, d)| round2(m + d))
                .collect();
            let before = compute_sound_score(&grid, &mag_norm, &anchored).map_err(|e| e.to_string())?;
            let after = compute_sound_score(&grid, &corrected_db, &anchored).map_err(|e| e.to_string())?;
            let mut knobs = solve_analog_knobs(&grid, &mag_norm, &anchored).map_err(|e| e.to_string())?;
            knobs.summary = format_knob_advice(&knobs, &room.speaker_type);
            let plan = build_action_plan(&room, &before, &after, &knobs, &corr, -20.0, -6.0, false);
            let rg = RoomGeometry { lx: room.lx, ly: room.ly, lz: room.lz, ..RoomGeometry::default() };
            let rt60 = rg.sabine_rt60();
            let schr = rg.schroeder_freq(rt60).unwrap_or(200.0);
            let jargon_clean = find_banned_jargon(&knobs.summary).is_empty();
            let metrics = compute_measurement_metrics(&grid, &mag_norm, &anchored, &corrected_db, None, None, None, None, false);
            let scan = VirtualScanResponse {
                data_source: "imported_rew".to_string(),
                is_simulated: false,
                magic: MagicModeSummary {
                    sound_score: before,
                    sound_score_after: after,
                    analog_knobs: knobs,
                    jargon_clean,
                    jargon_hits: vec![],
                },
                freqs_hz: grid.iter().map(|&v| round2(v)).collect(),
                mag_db: mag_norm,
                target_db: anchored.iter().map(|&v| round2(v)).collect(),
                corrected_db,
                nmp_mask: None,
                drift_ppm: None,
                drift_target_ppm: 0.0,
                bsr_rattle: None,
                grade: None,
                sbir_notches: vec![],
                early_reflections: vec![],
                room_knowledge_pct: None,
                bark_quarantined_frames: 0,
                total_frames: raw_freqs.len(),
                kept_frames: raw_freqs.len(),
                biquads: corr.channels[0].biquads.clone(),
                preamp_db: round2(corr.preamp_db),
                headroom_loss_db: round2(corr.estimated_headroom_loss_db),
                room: RoomSummary {
                    lx: room.lx,
                    ly: room.ly,
                    lz: room.lz,
                    schroeder_hz: round2(schr),
                    rt60_s: round2(rt60),
                    speaker: room.speaker,
                    mic: room.mic,
                },
                action_plan: Some(plan),
                verified_mag_db: None,
                verified_score_after: None,
                verified_source: None,
                metrics: Some(metrics),
            };
            Ok((scan, corr))
        })
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;

        let mut sess = state.session.write().await;
        let run = record_saved_run(&mut sess, "Imported REW", "imported_rew", scan.clone(), None, None);
        drop(sess);
        *state.last_scan.write().await = Some(scan);
        *state.last_correction.write().await = Some(corr);
        return Ok(Json(ImportSettingsResponse {
            kind: "rew_measurement".to_string(),
            imported_eq: None,
            imported_run: Some(run),
            message: format!("Imported measurement curve from '{}'.", req.filename),
        }));
    }

    Err((
        StatusCode::BAD_REQUEST,
        "Unrecognized format. Upload Equalizer APO .txt, EasyEffects .json, Wavelet .txt, or REW frequency-response .txt.".to_string(),
    ))
}

// ---------------------------------------------------------------------------
// 4. Saved Runs & Target Balance Tuning
// ---------------------------------------------------------------------------

pub async fn api_list_runs(State(state): State<Arc<AppState>>) -> Json<Value> {
    let sess = state.session.read().await;
    Json(serde_json::json!({
        "active_run_id": sess.active_run_id,
        "runs": sess.runs,
    }))
}

pub async fn api_select_run(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<SavedRun>, (StatusCode, String)> {
    let run = {
        let mut sess = state.session.write().await;
        let found = sess
            .runs
            .iter()
            .find(|r| r.id == id)
            .cloned()
            .ok_or_else(|| (StatusCode::NOT_FOUND, "Run not found.".to_string()))?;
        sess.active_run_id = Some(id);
        save_studio_session(&sess);
        found
    };
    *state.last_scan.write().await = Some(run.scan.clone());
    *state.last_correction.write().await = Some(CanonicalCorrection {
        sample_rate: 48_000,
        preamp_db: run.scan.preamp_db,
        label: run.label.clone(),
        estimated_headroom_loss_db: run.scan.headroom_loss_db,
        max_pre_ring_db: -42.0,
        transient_crest_delta_db: 0.0,
        channels: vec![openschroeder_core::types::CanonicalChannelCorrection {
            channel: "L".to_string(),
            biquads: run.scan.biquads.clone(),
            fir_taps: None,
            fir_sample_rate: 48_000,
            delay_ms: 0.0,
            invert_polarity: false,
        }],
    });
    Ok(Json(run))
}

pub async fn api_delete_run(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Json<Value> {
    let mut sess = state.session.write().await;
    sess.runs.retain(|r| r.id != id);
    if sess.active_run_id.as_deref() == Some(&id) {
        sess.active_run_id = sess.runs.last().map(|r| r.id.clone());
    }
    save_studio_session(&sess);
    Json(serde_json::json!({ "deleted": id, "active_run_id": sess.active_run_id }))
}

#[derive(Debug, Deserialize)]
pub struct TargetTuneRequest {
    pub bass_db: Option<f64>,
    pub tilt_db_oct: Option<f64>,
    pub voice_db: Option<f64>,
}

pub async fn api_target_tune(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TargetTuneRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let mut taste = *state.active_taste.read().await;
    if let Some(b) = req.bass_db {
        taste.bass_db = b.clamp(-3.0, 8.0);
    }
    if let Some(t) = req.tilt_db_oct {
        taste.tilt_db_oct = t.clamp(-2.0, 0.5);
    }
    if let Some(v) = req.voice_db {
        taste.voice_db = v.clamp(-4.0, 4.0);
    }
    *state.active_taste.write().await = taste;

    let existing = state.last_scan.read().await.clone();
    let room = state.active_room.read().await.clone();
    let Some(scan) = existing else {
        return Ok(Json(serde_json::json!({ "taste": taste, "updated_scan": null })));
    };
    let (updated, corr) = tokio::task::spawn_blocking(move || re_solve_scan_for_taste(&scan, &taste, &room, 48_000))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;

    *state.last_scan.write().await = Some(updated.clone());
    *state.last_correction.write().await = Some(corr);
    {
        let mut sess = state.session.write().await;
        if let Some(active_id) = sess.active_run_id.clone() {
            if let Some(r) = sess.runs.iter_mut().find(|r| r.id == active_id) {
                if let Some(m) = updated.metrics.clone() {
                    r.metrics = m;
                }
                r.scan = updated.clone();
            }
            save_studio_session(&sess);
        }
    }
    Ok(Json(serde_json::json!({ "taste": taste, "updated_scan": updated })))
}

// ---------------------------------------------------------------------------
// 5. Microphone Calibration (.cal / .txt) Upload & Apply
// ---------------------------------------------------------------------------

pub fn parse_mic_cal_text(filename: &str, text: &str) -> Option<MicCalibration> {
    let mut points: Vec<[f64; 2]> = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty()
            || line.starts_with('*')
            || line.starts_with('#')
            || line.starts_with('"')
            || line.starts_with(';')
        {
            continue;
        }
        let mut parts = line
            .split(|c: char| c.is_whitespace() || c == ',' || c == '\t')
            .filter(|s| !s.is_empty());
        let (Some(fs), Some(dbs)) = (parts.next(), parts.next()) else {
            continue;
        };
        if let (Ok(f), Ok(db)) = (fs.parse::<f64>(), dbs.parse::<f64>()) {
            if (10.0..=24_000.0).contains(&f) && db.is_finite() && db.abs() <= 30.0 {
                points.push([f, db]);
            }
        }
    }
    if points.len() < 8 {
        return None;
    }
    points.sort_by(|a, b| a[0].total_cmp(&b[0]));
    points.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-6);
    if points.len() < 8 {
        return None;
    }
    let f_min_hz = round2(points[0][0]);
    let f_max_hz = round2(points[points.len() - 1][0]);
    let summary = format!(
        "Loaded {} calibration points ({:.0}–{:.0} Hz) from {}.",
        points.len(),
        f_min_hz,
        f_max_hz,
        filename
    );
    Some(MicCalibration {
        filename: filename.to_string(),
        points,
        f_min_hz,
        f_max_hz,
        summary,
    })
}

pub fn apply_mic_cal(freqs: &[f64], mag_db: &mut [f64], cal: &MicCalibration) {
    if cal.points.is_empty() || freqs.len() != mag_db.len() {
        return;
    }
    for (&f, m) in freqs.iter().zip(mag_db.iter_mut()) {
        let idx = cal.points.partition_point(|p| p[0] < f);
        let offset = if idx == 0 {
            cal.points[0][1]
        } else if idx >= cal.points.len() {
            cal.points[cal.points.len() - 1][1]
        } else {
            let p0 = cal.points[idx - 1];
            let p1 = cal.points[idx];
            let l0 = p0[0].max(1.0).ln();
            let l1 = p1[0].max(1.0).ln();
            let lf = f.max(1.0).ln();
            let t = ((lf - l0) / (l1 - l0).max(1e-9)).clamp(0.0, 1.0);
            p0[1] * (1.0 - t) + p1[1] * t
        };
        *m -= offset;
    }
    // Re-normalize midband (400–2000 Hz) median to 0 dB.
    let mut mid: Vec<f64> = freqs
        .iter()
        .zip(mag_db.iter())
        .filter(|(&f, _)| (400.0..=2000.0).contains(&f))
        .map(|(_, &v)| v)
        .collect();
    if !mid.is_empty() {
        mid.sort_by(|a, b| a.total_cmp(b));
        let med = mid[mid.len() / 2];
        for m in mag_db.iter_mut() {
            *m -= med;
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct MicCalUploadRequest {
    pub filename: String,
    pub content: String,
}

pub async fn api_upload_mic_cal(
    State(state): State<Arc<AppState>>,
    Json(req): Json<MicCalUploadRequest>,
) -> Result<Json<MicCalibration>, (StatusCode, String)> {
    let safe_name = Path::new(&req.filename)
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "mic.cal".to_string());
    let cal = parse_mic_cal_text(&safe_name, &req.content).ok_or_else(|| {
        (
            StatusCode::BAD_REQUEST,
            "Could not read mic calibration file. Expected at least 8 frequency/dB rows (UMIK-1, Dayton, or REW .cal/.txt).".to_string(),
        )
    })?;
    let mut sess = state.session.write().await;
    sess.mic_cal = Some(cal.clone());
    save_studio_session(&sess);
    Ok(Json(cal))
}

pub async fn api_delete_mic_cal(State(state): State<Arc<AppState>>) -> Json<Value> {
    let mut sess = state.session.write().await;
    sess.mic_cal = None;
    save_studio_session(&sess);
    Json(serde_json::json!({ "cleared": true }))
}
