use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Query, State,
    },
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use clap::{Parser, ValueEnum};
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use tokio::time::{sleep, Duration};
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;

mod dsp_api;

use dsp_api::{
    compute_drc_pareto, compute_modal_heatmap, compute_placement_step, compute_preference_next,
    compute_treatment_plan, export_config, run_virtual_scan, DrcParetoRequest, ExportRequest,
    ModalHeatmapRequest, PlacementStepRequest, PreferenceNextRequest, TreatmentPlanRequest,
    VirtualScanRequest, VirtualScanResponse,
};
use openschroeder_core::types::CanonicalCorrection;
use openschroeder_io::{list_audio_devices, AudioDeviceInfo};
use openschroeder_virtual_rig::{AcousticPlant, PlantConfig};

#[derive(Debug, Clone, Copy, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AudioBackendMode {
    Virtual,
    Live,
}

#[derive(Parser, Debug)]
#[command(
    name = "openschroeder-server",
    about = "Embedded HTTP/WebSocket server for the OpenSchroeder PWA"
)]
struct Cli {
    /// Port to listen on
    #[arg(long, default_value_t = 8765)]
    port: u16,

    /// Host interface to bind
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Audio backend mode
    #[arg(long, value_enum, default_value_t = AudioBackendMode::Virtual)]
    audio_backend: AudioBackendMode,

    /// Directory containing the static PWA assets
    #[arg(long, default_value = "web")]
    web_dir: PathBuf,
}

pub struct AppState {
    pub backend: AudioBackendMode,
    pub last_scan: RwLock<Option<VirtualScanResponse>>,
    pub last_correction: RwLock<Option<CanonicalCorrection>>,
}

impl AppState {
    pub fn new(backend: AudioBackendMode) -> Self {
        Self {
            backend,
            last_scan: RwLock::new(None),
            last_correction: RwLock::new(None),
        }
    }
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
    backend: &'static str,
    audio_devices_count: usize,
    audio_devices: Vec<AudioDeviceInfo>,
}

async fn api_health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let devices = list_audio_devices();
    let backend = match state.backend {
        AudioBackendMode::Virtual => "virtual",
        AudioBackendMode::Live => "live",
    };
    Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
        backend,
        audio_devices_count: devices.len(),
        audio_devices: devices,
    })
}

async fn api_virtual_scan(
    State(state): State<Arc<AppState>>,
    Json(req): Json<VirtualScanRequest>,
) -> Result<Json<VirtualScanResponse>, (StatusCode, String)> {
    let (resp, correction) = tokio::task::spawn_blocking(move || run_virtual_scan(&req))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;

    {
        let mut last_scan = state.last_scan.write().await;
        *last_scan = Some(resp.clone());
    }
    {
        let mut last_corr = state.last_correction.write().await;
        *last_corr = Some(correction);
    }
    Ok(Json(resp))
}

async fn api_modal_heatmap(
    Json(req): Json<ModalHeatmapRequest>,
) -> Result<Json<dsp_api::ModalHeatmapResponse>, (StatusCode, String)> {
    let resp = tokio::task::spawn_blocking(move || compute_modal_heatmap(&req))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    Ok(Json(resp))
}

async fn api_placement_step(
    Json(req): Json<PlacementStepRequest>,
) -> Result<Json<dsp_api::PlacementStepResponse>, (StatusCode, String)> {
    let resp = tokio::task::spawn_blocking(move || compute_placement_step(&req))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    Ok(Json(resp))
}

async fn api_drc_pareto(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DrcParetoRequest>,
) -> Result<Json<dsp_api::DrcParetoResponse>, (StatusCode, String)> {
    let fallback_scan = state.last_scan.read().await.clone();
    let resp = tokio::task::spawn_blocking(move || compute_drc_pareto(&req, fallback_scan.as_ref()))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    Ok(Json(resp))
}

async fn api_preference_next(
    Json(req): Json<PreferenceNextRequest>,
) -> Result<Json<dsp_api::PreferenceNextResponse>, (StatusCode, String)> {
    let resp = tokio::task::spawn_blocking(move || compute_preference_next(&req))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    Ok(Json(resp))
}

async fn api_treatment_plan(
    Json(req): Json<TreatmentPlanRequest>,
) -> Result<Json<dsp_api::TreatmentPlanResponse>, (StatusCode, String)> {
    let resp = tokio::task::spawn_blocking(move || compute_treatment_plan(&req))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    Ok(Json(resp))
}

async fn api_export(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ExportRequest>,
) -> Result<Json<dsp_api::ExportResponse>, (StatusCode, String)> {
    let cached = state.last_correction.read().await.clone();
    let resp = tokio::task::spawn_blocking(move || export_config(&req, cached))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    Ok(Json(resp))
}

#[derive(Deserialize)]
struct WsQuery {
    #[serde(default)]
    inject_bark: bool,
    #[serde(default = "default_ws_ticks")]
    ticks: usize,
}

fn default_ws_ticks() -> usize {
    16
}

#[derive(Serialize)]
struct LiveCaptureTick {
    tick: usize,
    total_ticks: usize,
    progress_pct: f64,
    frame_energy_db: f64,
    quarantined: bool,
    bark_count: usize,
    kept_frames: usize,
    room_knowledge_pct: f64,
    status_text: String,
    done: bool,
}

async fn ws_live(ws: WebSocketUpgrade, Query(query): Query<WsQuery>) -> impl IntoResponse {
    let inject_bark = query.inject_bark;
    let total_ticks = query.ticks.clamp(6, 40);
    ws.on_upgrade(move |socket| handle_ws_live(socket, inject_bark, total_ticks))
}

async fn handle_ws_live(mut socket: WebSocket, inject_bark: bool, total_ticks: usize) {
    let mut cfg = PlantConfig::default();
    cfg.ambient_noise_rms = 0.002;
    cfg.sample_rate = 48_000;
    let frame_len = 1024usize;
    let mut plant = AcousticPlant::new(cfg);

    let bark_a = total_ticks / 3;
    let bark_b = (2 * total_ticks) / 3;
    if inject_bark {
        plant.inject_bark(bark_a * frame_len, frame_len * 2, 22.0);
        plant.inject_bark(bark_b * frame_len, frame_len, 24.0);
    }

    let mut tx = vec![0.0_f64; frame_len];
    let mut rx = vec![0.0_f64; frame_len];
    let mut bark_count = 0usize;
    let mut kept_frames = 0usize;

    // Seed baseline energy from a deterministic multitone room probe
    let mut running_energies: Vec<f64> = Vec::with_capacity(total_ticks);

    for tick in 1..=total_ticks {
        for (i, s) in tx.iter_mut().enumerate() {
            let n = ((tick - 1) * frame_len + i) as f64;
            let fs = 48_000.0;
            *s = 0.04 * (2.0 * std::f64::consts::PI * 95.0 * n / fs).sin()
                + 0.03 * (2.0 * std::f64::consts::PI * 440.0 * n / fs).sin()
                + 0.02 * (2.0 * std::f64::consts::PI * 1900.0 * n / fs).sin();
        }
        plant.process_block(&tx, &mut rx);
        let rms = (rx.iter().map(|v| v * v).sum::<f64>() / frame_len as f64).sqrt();
        let energy_db = 20.0 * rms.max(1e-9).log10();

        let baseline = if running_energies.is_empty() {
            energy_db
        } else {
            let mut s = running_energies.clone();
            s.sort_by(|a, b| a.total_cmp(b));
            s[s.len() / 2]
        };

        let quarantined = energy_db > baseline + 6.0 && tick > 2;
        if quarantined {
            bark_count += 1;
        } else {
            kept_frames += 1;
            running_energies.push(energy_db);
        }

        let progress_pct = (tick as f64 / total_ticks as f64) * 100.0;
        let knowledge = if kept_frames == 0 {
            0.0
        } else {
            (100.0 * (1.0 - (-(kept_frames as f64) / 4.2).exp())).clamp(0.0, 99.4)
        };

        let status_text = if quarantined {
            "Loud noise spotted — skipped automatically!".to_string()
        } else if tick == total_ticks {
            "Room captured cleanly. Ready to listen!".to_string()
        } else if tick < total_ticks / 3 {
            "Listening softly to your room...".to_string()
        } else if tick < (2 * total_ticks) / 3 {
            "Mapping deep bass and wall echoes...".to_string()
        } else {
            "Double-checking every corner for balance...".to_string()
        };

        let payload = LiveCaptureTick {
            tick,
            total_ticks,
            progress_pct,
            frame_energy_db: (energy_db * 10.0).round() / 10.0,
            quarantined,
            bark_count,
            kept_frames,
            room_knowledge_pct: (knowledge * 10.0).round() / 10.0,
            status_text,
            done: tick == total_ticks,
        };

        let Ok(json) = serde_json::to_string(&payload) else {
            break;
        };
        if socket.send(Message::Text(json)).await.is_err() {
            break;
        }
        sleep(Duration::from_millis(140)).await;
    }

    let _ = socket.close().await;
}

pub fn build_router(state: Arc<AppState>, web_dir: PathBuf) -> Router {
    let serve_dir = ServeDir::new(web_dir).append_index_html_on_directories(true);
    Router::new()
        .route("/api/health", get(api_health))
        .route("/api/virtual/scan", post(api_virtual_scan))
        .route("/api/modal-heatmap", post(api_modal_heatmap))
        .route("/api/placement/step", post(api_placement_step))
        .route("/api/drc/pareto", post(api_drc_pareto))
        .route("/api/preference/next", post(api_preference_next))
        .route("/api/treatment/plan", post(api_treatment_plan))
        .route("/api/export", post(api_export))
        .route("/ws/live", get(ws_live))
        .fallback_service(serve_dir)
        .layer(CorsLayer::permissive())
        .with_state(state)
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let addr: SocketAddr = format!("{}:{}", cli.host, cli.port)
        .parse()
        .expect("invalid --host or --port");

    let state = Arc::new(AppState::new(cli.audio_backend));
    let app = build_router(state, cli.web_dir.clone());

    println!(
        "OpenSchroeder server listening on http://{} (backend={:?}, web_dir={})",
        addr,
        cli.audio_backend,
        cli.web_dir.display()
    );

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("failed to bind TCP listener");
    axum::serve(listener, app).await.expect("server error");
}

#[cfg(test)]
mod tests {
    use super::*;
    use openschroeder_core::ux::find_banned_jargon;

    fn extract_section_text(html: &str, section_id: &str) -> String {
        let marker = format!("id=\"{section_id}\"");
        let start = html
            .find(&marker)
            .unwrap_or_else(|| panic!("section {section_id} not found in HTML"));
        let rest = &html[start..];
        let content_start = rest.find('>').expect("opening tag closing bracket") + 1;
        let body = &rest[content_start..];

        // Track nested <section> tags so we capture the entire section cleanly.
        let mut depth = 1usize;
        let mut pos = 0usize;
        let bytes = body.as_bytes();
        let mut end = body.len();
        while pos < bytes.len() {
            if bytes[pos..].starts_with(b"<section") {
                depth += 1;
                pos += 8;
            } else if bytes[pos..].starts_with(b"</section>") {
                depth -= 1;
                if depth == 0 {
                    end = pos;
                    break;
                }
                pos += 10;
            } else {
                pos += 1;
            }
        }

        let section_html = &body[..end];
        // Strip HTML comments and tags to inspect visible text.
        let mut out = String::with_capacity(section_html.len());
        let mut chars = section_html.chars().peekable();
        let mut in_tag = false;
        let mut in_comment = false;
        while let Some(c) = chars.next() {
            if in_comment {
                if c == '-' && chars.peek() == Some(&'-') {
                    chars.next();
                    if chars.peek() == Some(&'>') {
                        chars.next();
                        in_comment = false;
                    }
                }
                continue;
            }
            if c == '<' {
                if chars.peek() == Some(&'!') {
                    in_comment = true;
                } else {
                    in_tag = true;
                }
                out.push(' ');
                continue;
            }
            if c == '>' {
                in_tag = false;
                out.push(' ');
                continue;
            }
            if !in_tag {
                out.push(c);
            }
        }
        out
    }

    #[test]
    fn magic_mode_html_contains_zero_banned_jargon() {
        let html_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../web/index.html");
        let html = std::fs::read_to_string(&html_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", html_path.display()));
        let magic_text = extract_section_text(&html, "view-magic");
        assert!(
            !magic_text.trim().is_empty(),
            "Magic Mode section text should not be empty"
        );
        let hits = find_banned_jargon(&magic_text);
        assert!(
            hits.is_empty(),
            "Magic Mode HTML contains banned jargon tokens: {hits:?}\nText snippet:\n{magic_text}"
        );
    }

    #[test]
    fn virtual_scan_api_computes_real_dsp_and_is_jargon_free() {
        let (resp, corr) = run_virtual_scan(&VirtualScanRequest {
            inject_bark: true,
            drift_ppm: 47.0,
            inject_rattle: true,
        })
        .expect("virtual scan should succeed");

        assert!(!resp.freqs_hz.is_empty());
        assert_eq!(resp.freqs_hz.len(), resp.mag_db.len());
        assert_eq!(resp.freqs_hz.len(), resp.target_db.len());
        assert_eq!(resp.freqs_hz.len(), resp.corrected_db.len());
        assert_eq!(resp.freqs_hz.len(), resp.nmp_mask.len());
        assert!(resp.magic.jargon_clean, "jargon hits: {:?}", resp.magic.jargon_hits);
        assert!(
            (resp.drift_ppm - 47.0).abs() < 5.0,
            "expected drift recovery near 47 ppm, got {}",
            resp.drift_ppm
        );
        assert!(
            resp.bark_quarantined_frames >= 1,
            "expected Lucky MMM to quarantine barking-dog frames"
        );
        assert!(!corr.channels.is_empty());
    }

    #[test]
    fn modal_heatmap_returns_24x24_grid() {
        let resp = compute_modal_heatmap(&ModalHeatmapRequest {
            freq_hz: 68.0,
            lx: 4.8,
            ly: 6.0,
            lz: 2.7,
            spk_x: 1.14,
            spk_y: 1.15,
        })
        .expect("modal heatmap should succeed");
        assert_eq!(resp.grid.len(), 24);
        assert!(resp.grid.iter().all(|row| row.len() == 24));
        assert!(resp.max_db > resp.min_db);
    }

    #[test]
    fn placement_pareto_preference_treatment_and_exports_work() {
        let step = compute_placement_step(&PlacementStepRequest {
            history: vec![
                dsp_api::PlacementHistoryPoint { x: 1.0, y: 1.1, cost: None },
                dsp_api::PlacementHistoryPoint { x: 1.25, y: 1.35, cost: None },
            ],
            bounds: None,
            lx: 4.8,
            ly: 6.0,
            lz: 2.7,
            mic_x: 3.22,
            mic_y: 2.05,
            preset: "hybrid".to_string(),
        })
        .expect("placement step should succeed");
        assert!(step.next_x >= 0.4 && step.next_x <= 2.4);

        let pareto = compute_drc_pareto(&DrcParetoRequest::default(), None)
            .expect("pareto frontier should succeed");
        assert!(pareto.points.len() >= 7);
        assert!(pareto.knee_index < pareto.points.len());

        let pref = compute_preference_next(&PreferenceNextRequest::default())
            .expect("preference next should succeed");
        assert!(find_banned_jargon(&pref.flavor_label).is_empty());
        assert!(find_banned_jargon(&pref.flavor_description).is_empty());

        let plan = compute_treatment_plan(&TreatmentPlanRequest {
            freq_hz: 68.0,
            thickness_cm: 10.0,
            prime: 7,
        })
        .expect("treatment plan should succeed");
        assert!(plan.qrd_stl.contains("solid openschroeder_qrd_n7"));
        assert!(plan.qrd_openscad.contains("prime_n = 7"));

        let all = export_config(
            &ExportRequest {
                format: "all".to_string(),
                label: Some("UnitTest".to_string()),
            },
            None,
        )
        .expect("export all should succeed");
        assert_eq!(all.artifacts.len(), 8);
    }
}
