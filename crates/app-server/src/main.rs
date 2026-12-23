use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        DefaultBodyLimit, Query, State,
    },
    http::StatusCode,
    response::IntoResponse,
    routing::{delete, get, post},
    Json, Router,
};
use clap::{Parser, ValueEnum};
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use tokio::time::{sleep, Duration};
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;

mod dsp_api;
mod live_api;
mod setup_api;

use dsp_api::{
    compute_drc_pareto, compute_modal_heatmap, compute_placement_step, compute_preference_next,
    compute_treatment_plan, export_config, re_solve_scan_for_taste, run_virtual_scan,
    DrcParetoRequest, ExportRequest, ModalHeatmapRequest, PlacementStepRequest,
    PreferenceNextRequest, RoomProfile, TreatmentPlanRequest, VirtualScanRequest,
    VirtualScanResponse,
};
use openschroeder_core::preference::TasteParams;
use openschroeder_core::types::CanonicalCorrection;
use openschroeder_io::{list_audio_devices, AudioDeviceInfo, LiveProbePlayer};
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
    pub active_taste: RwLock<TasteParams>,
    pub active_room: RwLock<RoomProfile>,
    pub probe_player: LiveProbePlayer,
    pub session: RwLock<setup_api::StudioSession>,
    pub ab_session: RwLock<Option<live_api::BlindAbSession>>,
}

impl AppState {
    pub fn new(backend: AudioBackendMode) -> Self {
        Self {
            backend,
            last_scan: RwLock::new(None),
            last_correction: RwLock::new(None),
            active_taste: RwLock::new(TasteParams::HARMAN_PRIOR),
            active_room: RwLock::new(RoomProfile::default()),
            probe_player: LiveProbePlayer::new(),
            session: RwLock::new(setup_api::StudioSession::default()),
            ab_session: RwLock::new(None),
        }
    }

    pub fn from_disk(backend: AudioBackendMode) -> Self {
        let sess = setup_api::load_studio_session();
        let active_room = sess.room.clone();
        let active_scan = sess
            .active_run_id
            .as_deref()
            .and_then(|id| sess.runs.iter().find(|r| r.id == id))
            .map(|r| r.scan.clone());
        let active_corr = active_scan.as_ref().map(|s| CanonicalCorrection {
            sample_rate: 48_000,
            preamp_db: s.preamp_db,
            label: "Active Studio Run".to_string(),
            estimated_headroom_loss_db: s.headroom_loss_db,
            max_pre_ring_db: -42.0,
            transient_crest_delta_db: 0.0,
            channels: vec![openschroeder_core::types::CanonicalChannelCorrection {
                channel: "L".to_string(),
                biquads: s.biquads.clone(),
                fir_taps: None,
                fir_sample_rate: 48_000,
                delay_ms: 0.0,
                invert_polarity: false,
            }],
        });
        Self {
            backend,
            last_scan: RwLock::new(active_scan),
            last_correction: RwLock::new(active_corr),
            active_taste: RwLock::new(TasteParams::HARMAN_PRIOR),
            active_room: RwLock::new(active_room),
            probe_player: LiveProbePlayer::new(),
            session: RwLock::new(sess),
            ab_session: RwLock::new(None),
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
    State(state): State<Arc<AppState>>,
    Json(req): Json<PreferenceNextRequest>,
) -> Result<Json<dsp_api::PreferenceNextResponse>, (StatusCode, String)> {
    let existing_scan = state.last_scan.read().await.clone();
    let room = state.active_room.read().await.clone();
    let (mut resp, updated_pair) = tokio::task::spawn_blocking(move || {
        let pref = compute_preference_next(&req)?;
        let re_solved = existing_scan
            .as_ref()
            .and_then(|scan| re_solve_scan_for_taste(scan, &pref.estimate, &room, 48_000).ok());
        Ok::<(dsp_api::PreferenceNextResponse, Option<(VirtualScanResponse, CanonicalCorrection)>), String>((pref, re_solved))
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (StatusCode::BAD_REQUEST, e))?;

    *state.active_taste.write().await = resp.estimate;
    if let Some((scan, corr)) = updated_pair {
        resp.updated_scan = Some(scan.clone());
        *state.last_scan.write().await = Some(scan);
        *state.last_correction.write().await = Some(corr);
    }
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
        .route("/api/room", get(live_api::api_get_room).post(live_api::api_set_room))
        .route("/api/setup", get(setup_api::api_get_setup).post(setup_api::api_update_setup))
        .route(
            "/api/setup/photo",
            post(setup_api::api_upload_photo).layer(DefaultBodyLimit::max(24 * 1024 * 1024)),
        )
        .route(
            "/api/setup/photo/:id",
            get(setup_api::api_get_photo).delete(setup_api::api_delete_photo),
        )
        .route(
            "/api/setup/import",
            post(setup_api::api_import_settings).layer(DefaultBodyLimit::max(8 * 1024 * 1024)),
        )
        .route(
            "/api/setup/mic-cal",
            post(setup_api::api_upload_mic_cal)
                .delete(setup_api::api_delete_mic_cal)
                .layer(DefaultBodyLimit::max(4 * 1024 * 1024)),
        )
        .route("/api/ab/start", post(live_api::api_ab_start))
        .route("/api/ab/listen", post(live_api::api_ab_listen))
        .route("/api/ab/vote", post(live_api::api_ab_vote))
        .route("/api/runs", get(setup_api::api_list_runs))
        .route("/api/runs/:id/select", post(setup_api::api_select_run))
        .route("/api/runs/:id", delete(setup_api::api_delete_run))
        .route("/api/target/tune", post(setup_api::api_target_tune))
        .route("/api/audio/stem/:name", get(live_api::api_audio_stem))
        .route("/api/live/probe/start", post(live_api::api_live_probe_start))
        .route("/api/live/probe/stop", post(live_api::api_live_probe_stop))
        .route("/api/live/capture-sweep", post(live_api::api_live_capture_sweep))
        .route(
            "/api/live/analyze-pcm",
            post(live_api::api_live_analyze_pcm).layer(DefaultBodyLimit::max(24 * 1024 * 1024)),
        )
        .route("/api/live/music-tune", post(live_api::api_live_music_tune))
        .route("/api/pipewire/status", get(live_api::api_pipewire_status))
        .route("/api/pipewire/apply", post(live_api::api_pipewire_apply))
        .route("/api/pipewire/bypass", post(live_api::api_pipewire_bypass))
        .route("/ws/live", get(ws_live))
        .fallback_service(serve_dir)
        .layer(CorsLayer::permissive())
        .with_state(state)
}

fn detect_lan_ipv4() -> Option<String> {
    let sock = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("1.1.1.1:80").ok()?;
    let ip = sock.local_addr().ok()?.ip();
    if ip.is_ipv4() && !ip.is_loopback() {
        Some(ip.to_string())
    } else {
        None
    }
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let addr: SocketAddr = format!("{}:{}", cli.host, cli.port)
        .parse()
        .expect("invalid --host or --port");

    let state = Arc::new(AppState::from_disk(cli.audio_backend));
    let app = build_router(state, cli.web_dir.clone());

    println!(
        "OpenSchroeder PWA ready -> http://127.0.0.1:{} (backend={:?}, web_dir={})",
        cli.port,
        cli.audio_backend,
        cli.web_dir.display()
    );
    if cli.host == "0.0.0.0" {
        if let Some(lan_ip) = detect_lan_ipv4() {
            println!("  Phone / LAN Wi-Fi URL -> http://{}:{}", lan_ip, cli.port);
        }
    }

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
        assert_eq!(resp.freqs_hz.len(), resp.nmp_mask.as_ref().expect("simulated nmp_mask").len());
        assert!(resp.is_simulated);
        assert_eq!(resp.data_source, "simulated_demo");
        assert!(resp.magic.jargon_clean, "jargon hits: {:?}", resp.magic.jargon_hits);
        let drift = resp.drift_ppm.expect("simulated drift_ppm");
        assert!(
            (drift - 47.0).abs() < 5.0,
            "expected drift recovery near 47 ppm, got {drift}",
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

    #[tokio::test]
    async fn live_stem_pcm_music_and_pipewire_endpoints_work() {
        use axum::extract::{Path, Query, State};

        let state = Arc::new(AppState::new(AudioBackendMode::Virtual));

        // 1. Musical audition stem WAV endpoint (before & after)
        for variant in ["before", "after", "taste_a", "taste_b"] {
            let res = live_api::api_audio_stem(
                State(state.clone()),
                Path("walking_bass".to_string()),
                Query(live_api::StemQuery {
                    variant: variant.to_string(),
                    bass_db: Some(4.0),
                    tilt_db_oct: Some(-0.8),
                    voice_db: Some(0.0),
                }),
            )
            .await
            .expect("stem endpoint should succeed");
            assert_eq!(res.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(res.into_body(), 10 * 1024 * 1024)
                .await
                .unwrap();
            assert_eq!(&bytes[0..4], b"RIFF");
            assert_eq!(&bytes[8..12], b"WAVE");
        }

        // 2. Wireless browser mic PCM analysis
        let pcm_mic: Vec<f32> = (0..16384)
            .map(|i| {
                let t = i as f32 / 48_000.0;
                0.08 * (2.0 * std::f32::consts::PI * 95.0 * t).sin()
                    + 0.05 * (2.0 * std::f32::consts::PI * 620.0 * t).sin()
                    + 0.03 * (2.0 * std::f32::consts::PI * 2400.0 * t).sin()
            })
            .collect();
        let pcm_resp = live_api::api_live_analyze_pcm(
            State(state.clone()),
            Json(live_api::AnalyzePcmRequest {
                sample_rate: 48_000,
                mode: "mmm".to_string(),
                pcm_mic,
                pcm_ref: None,
                voice_dsp_disabled: true,
                is_verification: false,
                silence_s: None,
            }),
        )
        .await
        .expect("analyze_pcm should succeed")
        .0;
        assert!(pcm_resp.jargon_clean);
        assert!(!pcm_resp.freqs_hz.is_empty());

        // 3. Music tune virtual endpoint
        let mt = live_api::api_live_music_tune(
            State(state.clone()),
            Json(live_api::MusicTuneRequest {
                mode: Some("virtual".to_string()),
                duration_s: 2.0,
            }),
        )
        .await
        .expect("music tune should succeed")
        .0;
        assert_eq!(mt.mode_used, "virtual");
        assert!(!mt.freqs_hz.is_empty());

        // 4. Temp-dir PipeWire apply -> status -> bypass
        let _guard = TEST_DATA_DIR_LOCK.lock().await;
        let tmp = std::env::temp_dir().join(format!(
            "openschroeder_srv_pw_{}",
            std::process::id()
        ));
        let pw_dir = tmp.join("pw");
        let data_dir = tmp.join("data");
        std::env::set_var("OPENSCHROEDER_PW_CONFIG_DIR", &pw_dir);
        std::env::set_var("OPENSCHROEDER_DATA_DIR", &data_dir);
        let applied = live_api::api_pipewire_apply(State(state.clone()))
            .await
            .expect("pipewire apply should succeed")
            .0;
        assert!(applied.applied);
        assert!(live_api::api_pipewire_status().await.0.applied);
        let bypassed = live_api::api_pipewire_bypass()
            .await
            .expect("pipewire bypass should succeed")
            .0;
        assert!(!bypassed.applied);
        std::env::remove_var("OPENSCHROEDER_PW_CONFIG_DIR");
        std::env::remove_var("OPENSCHROEDER_DATA_DIR");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn analyze_pcm_router_accepts_full_four_second_payload() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let state = Arc::new(AppState::new(AudioBackendMode::Virtual));
        let web_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../web");
        let app = build_router(state, web_dir);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let pcm_mic: Vec<f64> = (0..192_000)
            .map(|i| 0.02 * (2.0 * std::f64::consts::PI * 100.0 * i as f64 / 48_000.0).sin())
            .collect();
        let body = serde_json::json!({
            "sample_rate": 48_000,
            "mode": "mmm",
            "pcm_mic": pcm_mic,
            "voice_dsp_disabled": true,
        })
        .to_string();
        assert!(body.len() > 2 * 1024 * 1024, "payload should exceed default 2 MiB limit");

        let mut stream = tokio::net::TcpStream::connect(addr)
            .await
            .expect("connect to test server");
        let headers = format!(
            "POST /api/live/analyze-pcm HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(headers.as_bytes()).await.unwrap();
        stream.write_all(body.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();

        let mut response = String::new();
        stream.read_to_string(&mut response).await.unwrap();
        server.abort();

        let status_line = response.lines().next().unwrap_or("");
        assert!(
            status_line.starts_with("HTTP/1.1 200 OK"),
            "expected HTTP/1.1 200 OK, got: {status_line}\n{}",
            &response[..response.len().min(400)]
        );
        assert!(
            response.contains("\"jargon_clean\":true"),
            "expected jargon_clean:true in response"
        );
        assert!(
            response.contains("\"action_plan\""),
            "expected action_plan in analyze-pcm response"
        );
        assert!(
            state_check_hint(&response),
            "expected 3 actions in action_plan"
        );
    }

    fn state_check_hint(resp: &str) -> bool {
        resp.contains("\"enter_room_dims\"") && resp.contains("\"apply_pipewire\"")
    }

    #[tokio::test]
    async fn room_profile_probe_action_plan_and_taste_recompute_work() {
        let state = Arc::new(AppState::new(AudioBackendMode::Virtual));

        // 1. Default room & presets & custom dims
        let default_room = live_api::api_get_room(State(state.clone())).await.0;
        assert_eq!(default_room.preset_name, "living");
        let desk = live_api::api_set_room(
            State(state.clone()),
            Json(live_api::SetRoomRequest {
                preset_name: Some("desk".to_string()),
                lx: None,
                ly: None,
                lz: None,
                speaker: None,
                mic: None,
                geometry_measured: None,
                speaker_type: None,
            }),
        )
        .await
        .0;
        assert_eq!(desk.preset_name, "desk");
        assert!((desk.lx - 3.2).abs() < 0.01);

        let custom = live_api::api_set_room(
            State(state.clone()),
            Json(live_api::SetRoomRequest {
                preset_name: Some("custom".to_string()),
                lx: Some(5.4),
                ly: Some(6.8),
                lz: Some(2.9),
                speaker: None,
                mic: None,
                geometry_measured: None,
                speaker_type: None,
            }),
        )
        .await
        .0;
        assert!((custom.lx - 5.4).abs() < 0.01);

        // 2. Virtual probe start/stop
        let probe = live_api::api_live_probe_start(
            State(state.clone()),
            Json(live_api::ProbeStartRequest::default()),
        )
        .await
        .expect("virtual probe start should succeed")
        .0;
        assert!(!probe.playing);
        let stopped = live_api::api_live_probe_stop(State(state.clone())).await.0;
        assert!(!stopped.playing);

        // 3. Analyze PCM populates last_scan, last_correction, and jargon-free action_plan
        let pcm_mic: Vec<f32> = (0..16384)
            .map(|i| {
                let t = i as f32 / 48_000.0;
                0.08 * (2.0 * std::f32::consts::PI * 95.0 * t).sin()
                    + 0.05 * (2.0 * std::f32::consts::PI * 620.0 * t).sin()
                    + 0.03 * (2.0 * std::f32::consts::PI * 2400.0 * t).sin()
            })
            .collect();
        let pcm_resp = live_api::api_live_analyze_pcm(
            State(state.clone()),
            Json(live_api::AnalyzePcmRequest {
                sample_rate: 48_000,
                mode: "mmm".to_string(),
                pcm_mic,
                pcm_ref: None,
                voice_dsp_disabled: true,
                is_verification: false,
                silence_s: None,
            }),
        )
        .await
        .expect("analyze_pcm should succeed")
        .0;
        assert_eq!(pcm_resp.action_plan.actions.len(), 3);
        assert!(pcm_resp.jargon_clean);
        assert!(state.last_scan.read().await.is_some());
        assert!(state.last_correction.read().await.is_some());

        // 4. Preference choice persists taste and recomputes updated_scan
        let first_pref = api_preference_next(
            State(state.clone()),
            Json(PreferenceNextRequest::default()),
        )
        .await
        .expect("first preference should succeed")
        .0;
        assert!(first_pref.updated_scan.is_some());
        let second_pref = api_preference_next(
            State(state.clone()),
            Json(PreferenceNextRequest {
                choices: vec![dsp_api::PreferenceChoice {
                    a: first_pref.pair.a,
                    b: first_pref.pair.b,
                    outcome: "a".to_string(),
                }],
            }),
        )
        .await
        .expect("second preference should succeed")
        .0;
        assert_eq!(second_pref.n_choices, 1);
        assert!(second_pref.updated_scan.is_some());
        let stored_taste = *state.active_taste.read().await;
        assert!((stored_taste.bass_db - second_pref.estimate.bass_db).abs() < 1e-6);
    }

    #[test]
    fn web_app_does_not_auto_run_virtual_scan_on_boot() {
        let js_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../web/app.js");
        let js = std::fs::read_to_string(&js_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", js_path.display()));
        assert!(
            !js.contains("runQuickScanSilently();"),
            "web/app.js must NOT auto-load simulated demo data on boot"
        );
    }

    #[tokio::test]
    async fn phone_mic_analysis_does_not_fabricate_unmeasured_fields() {
        let state = Arc::new(AppState::new(AudioBackendMode::Virtual));
        let pcm_mic: Vec<f32> = (0..16384)
            .map(|i| {
                let t = i as f32 / 48_000.0;
                0.08 * (2.0 * std::f32::consts::PI * 180.0 * t).sin()
                    + 0.05 * (2.0 * std::f32::consts::PI * 750.0 * t).sin()
            })
            .collect();
        let resp = live_api::api_live_analyze_pcm(
            State(state.clone()),
            Json(live_api::AnalyzePcmRequest {
                sample_rate: 48_000,
                mode: "mmm".to_string(),
                pcm_mic,
                pcm_ref: None,
                voice_dsp_disabled: true,
                is_verification: false,
                silence_s: None,
            }),
        )
        .await
        .expect("analyze_pcm should succeed")
        .0;

        assert_eq!(resp.scan.data_source, "measured_phone_mic");
        assert!(!resp.scan.is_simulated);
        assert!(resp.scan.drift_ppm.is_none());
        assert!(resp.scan.grade.is_none());
        assert!(resp.scan.bsr_rattle.is_none());
        assert!(resp.scan.nmp_mask.is_none());
        assert!(resp.scan.room_knowledge_pct.is_none());
        assert!(resp.scan.sbir_notches.is_empty());
        assert!(resp.scan.early_reflections.is_empty());
        assert!(resp.action_plan.ghost_move.is_none());
    }

    #[tokio::test]
    async fn laptop_speaker_profile_never_emits_subwoofer_tips() {
        let state = Arc::new(AppState::new(AudioBackendMode::Virtual));
        let _ = live_api::api_set_room(
            State(state.clone()),
            Json(live_api::SetRoomRequest {
                preset_name: None,
                lx: None,
                ly: None,
                lz: None,
                speaker: None,
                mic: None,
                geometry_measured: None,
                speaker_type: Some("laptop".to_string()),
            }),
        )
        .await;

        let pcm_mic: Vec<f32> = (0..16384)
            .map(|i| 0.06 * (2.0 * std::f32::consts::PI * 900.0 * i as f32 / 48_000.0).sin())
            .collect();
        let resp = live_api::api_live_analyze_pcm(
            State(state),
            Json(live_api::AnalyzePcmRequest {
                sample_rate: 48_000,
                mode: "mmm".to_string(),
                pcm_mic,
                pcm_ref: None,
                voice_dsp_disabled: true,
                is_verification: false,
                silence_s: None,
            }),
        )
        .await
        .expect("analyze_pcm should succeed")
        .0;

        assert!(resp.freqs_hz[0] >= 259.0, "laptop profile should start >= 260 Hz, got {}", resp.freqs_hz[0]);
        assert!(!resp.analog_knobs_summary.to_ascii_lowercase().contains("sub"));
        assert!(!resp.analog_knobs_summary.to_ascii_lowercase().contains("crossover"));
        for a in &resp.action_plan.actions {
            let lower = format!("{} {}", a.title, a.detail).to_ascii_lowercase();
            assert!(!lower.contains("on your sub"), "laptop action leaked sub advice: {lower}");
            assert!(!lower.contains("crossover"), "laptop action leaked crossover advice: {lower}");
        }
    }

    #[tokio::test]
    async fn verification_pass_records_real_verified_after_score() {
        let state = Arc::new(AppState::new(AudioBackendMode::Virtual));
        let make_pcm = |gain_mid: f32| -> Vec<f32> {
            (0..16384)
                .map(|i| {
                    let t = i as f32 / 48_000.0;
                    0.05 * (2.0 * std::f32::consts::PI * 200.0 * t).sin()
                        + gain_mid * (2.0 * std::f32::consts::PI * 1000.0 * t).sin()
                })
                .collect()
        };

        let _base = live_api::api_live_analyze_pcm(
            State(state.clone()),
            Json(live_api::AnalyzePcmRequest {
                sample_rate: 48_000,
                mode: "mmm".to_string(),
                pcm_mic: make_pcm(0.08),
                pcm_ref: None,
                voice_dsp_disabled: true,
                is_verification: false,
                silence_s: None,
            }),
        )
        .await
        .expect("baseline analyze_pcm")
        .0;

        let verified = live_api::api_live_analyze_pcm(
            State(state.clone()),
            Json(live_api::AnalyzePcmRequest {
                sample_rate: 48_000,
                mode: "mmm".to_string(),
                pcm_mic: make_pcm(0.05),
                pcm_ref: None,
                voice_dsp_disabled: true,
                is_verification: true,
                silence_s: None,
            }),
        )
        .await
        .expect("verification analyze_pcm")
        .0;

        assert!(verified.scan.verified_score_after.is_some());
        assert!(verified.scan.verified_mag_db.is_some());
        assert_eq!(verified.scan.verified_source.as_deref(), Some("measured_phone_mic"));
    }

    static TEST_DATA_DIR_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    fn encode_test_b64(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity((bytes.len() + 2) / 3 * 4);
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[((n >> 6) & 0x3F) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(n & 0x3F) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    #[tokio::test]
    async fn photo_upload_saves_image_and_runs_offline_ocr() {
        use axum::extract::Path;
        let _guard = TEST_DATA_DIR_LOCK.lock().await;
        let tmp = std::env::temp_dir().join(format!(
            "openschroeder_test_photo_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::env::set_var("OPENSCHROEDER_DATA_DIR", &tmp);

        let state = Arc::new(AppState::new(AudioBackendMode::Virtual));
        // Minimal valid 1x1 PNG bytes.
        let png_bytes: &[u8] = &[
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00,
            0x00, 0x90, 0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08,
            0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D,
            0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        let uploaded = setup_api::api_upload_photo(
            State(state.clone()),
            Json(setup_api::PhotoUploadRequest {
                filename: "amp.png".to_string(),
                tag: "amp".to_string(),
                data_base64: encode_test_b64(png_bytes),
            }),
        )
        .await
        .expect("photo upload should succeed")
        .0;

        assert_eq!(uploaded.mime, "image/png");
        assert_eq!(uploaded.tag, "amp");
        assert_eq!(uploaded.size_bytes, png_bytes.len());

        let get_resp = setup_api::api_get_photo(Path(uploaded.id.clone()))
            .await
            .expect("get photo should succeed");
        assert_eq!(get_resp.status(), StatusCode::OK);
        let fetched = axum::body::to_bytes(get_resp.into_body(), 1024 * 1024)
            .await
            .expect("read photo bytes");
        assert_eq!(&fetched[..], png_bytes);

        let _ = setup_api::api_delete_photo(State(state.clone()), Path(uploaded.id.clone())).await;
        assert!(setup_api::api_get_photo(Path(uploaded.id)).await.is_err());
        assert!(state.session.read().await.photos.is_empty());

        std::env::remove_var("OPENSCHROEDER_DATA_DIR");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn settings_import_parses_eqapo_and_rew_files() {
        let _guard = TEST_DATA_DIR_LOCK.lock().await;
        let tmp = std::env::temp_dir().join(format!(
            "openschroeder_test_import_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::env::set_var("OPENSCHROEDER_DATA_DIR", &tmp);

        let state = Arc::new(AppState::new(AudioBackendMode::Virtual));

        let eqapo_text = "\
Preamp: -3.5 dB
Filter 1: ON PK Fc 68 Hz Gain -4.0 dB Q 4.5
Filter 2: ON LS Fc 110 Hz Gain 2.0 dB Q 0.71
Filter 3: OFF PK Fc 2500 Hz Gain 1.5 dB Q 2.0
";
        let eq_resp = setup_api::api_import_settings(
            State(state.clone()),
            Json(setup_api::ImportSettingsRequest {
                filename: "current_eq.txt".to_string(),
                content: eqapo_text.to_string(),
            }),
        )
        .await
        .expect("eqapo import should succeed")
        .0;
        assert_eq!(eq_resp.kind, "eq_settings");
        let eq = eq_resp.imported_eq.expect("imported_eq should be present");
        assert_eq!(eq.format, "equalizer_apo");
        assert!((eq.preamp_db - (-3.5)).abs() < 0.05);
        assert_eq!(eq.bands.len(), 2, "OFF filter should be skipped");
        assert_eq!(eq.bands[1].kind, openschroeder_core::types::BiquadKind::LowShelf);

        let mut rew_lines = vec!["* REW synthetic curve".to_string()];
        for i in 0..48 {
            let f = 30.0 * (16_000.0_f64 / 30.0).powf(i as f64 / 47.0);
            let m = 75.0 + 3.0 * (-(f - 70.0).powi(2) / (2.0 * 20.0_f64.powi(2))).exp();
            rew_lines.push(format!("{f:.2} {m:.2} 0.0"));
        }
        let rew_resp = setup_api::api_import_settings(
            State(state.clone()),
            Json(setup_api::ImportSettingsRequest {
                filename: "room_rew.txt".to_string(),
                content: rew_lines.join("\n"),
            }),
        )
        .await
        .expect("rew import should succeed")
        .0;
        assert_eq!(rew_resp.kind, "rew_measurement");
        let run = rew_resp.imported_run.expect("imported_run should be present");
        assert_eq!(run.data_source, "imported_rew");
        assert_eq!(state.session.read().await.runs.len(), 1);

        std::env::remove_var("OPENSCHROEDER_DATA_DIR");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn ess_phone_mic_mode_recovers_flat_response_and_snr() {
        let _guard = TEST_DATA_DIR_LOCK.lock().await;
        let tmp = std::env::temp_dir().join(format!(
            "openschroeder_test_ess_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::env::set_var("OPENSCHROEDER_DATA_DIR", &tmp);

        let state = Arc::new(AppState::new(AudioBackendMode::Virtual));
        let fs = 48_000u32;
        let (probe, _, _, _) = live_api::build_ess_probe_signal(fs);
        let silence_len = fs as usize;
        let mut pcm = Vec::with_capacity(silence_len + probe.len());
        for i in 0..silence_len {
            // Tiny deterministic noise floor (~-72 dBFS)
            pcm.push(0.00025 * ((i as f32 * 0.73).sin()));
        }
        for s in &probe {
            pcm.push(*s as f32);
        }

        let r1 = live_api::api_live_analyze_pcm(
            State(state.clone()),
            Json(live_api::AnalyzePcmRequest {
                sample_rate: fs,
                mode: "ess".to_string(),
                pcm_mic: pcm.clone(),
                pcm_ref: None,
                voice_dsp_disabled: true,
                is_verification: false,
                silence_s: Some(1.0),
            }),
        )
        .await
        .expect("ess run 1 should succeed")
        .0;

        assert_eq!(r1.scan.data_source, "measured_phone_sweep");
        let m1 = r1.scan.metrics.as_ref().expect("metrics should be present");
        let snr = m1.snr_db.expect("snr_db should be measured");
        assert!(snr > 25.0, "expected high SNR on clean ESS sweep, got {snr}");

        let r2 = live_api::api_live_analyze_pcm(
            State(state.clone()),
            Json(live_api::AnalyzePcmRequest {
                sample_rate: fs,
                mode: "ess".to_string(),
                pcm_mic: pcm,
                pcm_ref: None,
                voice_dsp_disabled: true,
                is_verification: false,
                silence_s: Some(1.0),
            }),
        )
        .await
        .expect("ess run 2 should succeed")
        .0;

        let m2 = r2.scan.metrics.as_ref().expect("metrics on run 2");
        let rep = m2
            .repeatability_rms_db
            .expect("repeatability_rms_db should be computed against run 1");
        assert!(
            rep <= 0.5,
            "expected identical ESS sweeps to repeat within 0.5 dB, got {rep}"
        );

        std::env::remove_var("OPENSCHROEDER_DATA_DIR");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn ir_snr_and_trust_gate_reject_low_snr_and_unrepeatable_runs() {
        let fs = 48_000u32;
        let mut ir = vec![0.0_f64; fs as usize];
        ir[4800] = 1.0;
        // Inject tiny deterministic noise floor in the late tail (~-60 dB)
        for (i, s) in ir.iter_mut().enumerate().skip(20_000) {
            *s = 0.001 * ((i as f64) * 0.37).sin();
        }
        let snr = live_api::compute_ir_snr_db(&ir, 4800, fs);
        assert!(snr > 50.0, "expected high IR SNR for clean spike, got {snr}");

        let freqs = vec![100.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
        let raw = vec![4.0, 3.0, 0.0, 0.0, -2.0, -3.0];
        let target = vec![0.0; 6];
        let corr = vec![0.5, 0.3, 0.0, 0.0, -0.2, -0.3];
        let ver_good = vec![0.6, 0.4, 0.0, 0.0, -0.3, -0.4];

        let m_low_snr = dsp_api::compute_measurement_metrics(
            &freqs, &raw, &target, &corr, Some(&ver_good), Some(-30.0), Some(8.0), Some(0.5), false,
        );
        assert_eq!(m_low_snr.trust_status, "low_snr");
        assert_eq!(m_low_snr.verification_significant, Some(false));

        let m_unrep = dsp_api::compute_measurement_metrics(
            &freqs, &raw, &target, &corr, Some(&ver_good), Some(-60.0), Some(42.0), Some(3.2), false,
        );
        assert_eq!(m_unrep.trust_status, "unrepeatable");
        assert_eq!(m_unrep.verification_significant, Some(false));

        let m_unconf = dsp_api::compute_measurement_metrics(
            &freqs, &raw, &target, &corr, None, Some(-60.0), Some(42.0), None, false,
        );
        assert_eq!(m_unconf.trust_status, "unconfirmed");

        let m_trusted = dsp_api::compute_measurement_metrics(
            &freqs, &raw, &target, &corr, Some(&ver_good), Some(-60.0), Some(42.0), Some(0.5), false,
        );
        assert_eq!(m_trusted.trust_status, "trusted");
        assert_eq!(m_trusted.verification_significant, Some(true));
        assert!(m_trusted.verification_delta_db.unwrap() > 1.0);
    }

    #[tokio::test]
    async fn mic_cal_upload_and_uncalibrated_phone_bass_gating() {
        let _guard = TEST_DATA_DIR_LOCK.lock().await;
        let tmp = std::env::temp_dir().join(format!(
            "openschroeder_test_miccal_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::env::set_var("OPENSCHROEDER_DATA_DIR", &tmp);

        let state = Arc::new(AppState::new(AudioBackendMode::Virtual));
        let pcm: Vec<f32> = (0..16384)
            .map(|i| 0.05 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 48_000.0).sin())
            .collect();

        // 1. Without .cal on bookshelf speakers (< 100 Hz), phone mic gates low bass >= 100 Hz.
        let uncal = live_api::api_live_analyze_pcm(
            State(state.clone()),
            Json(live_api::AnalyzePcmRequest {
                sample_rate: 48_000,
                mode: "mmm".to_string(),
                pcm_mic: pcm.clone(),
                pcm_ref: None,
                voice_dsp_disabled: true,
                is_verification: false,
                silence_s: None,
            }),
        )
        .await
        .expect("uncalibrated phone analyze_pcm")
        .0;
        assert!(uncal.freqs_hz[0] >= 99.0, "expected >= 100 Hz gate, got {}", uncal.freqs_hz[0]);
        assert!(uncal.scan.metrics.as_ref().unwrap().uncalibrated_low_bass);

        // 2. Upload valid UMIK-style .cal text -> unlocks < 100 Hz full bass correction.
        let cal_txt = "\
\"Sens Factor =-1.0dB\"
20.0 -2.5
40.0 -1.0
60.0 -0.4
100.0 0.0
250.0 0.2
1000.0 0.0
4000.0 0.5
10000.0 1.2
";
        let cal = setup_api::api_upload_mic_cal(
            State(state.clone()),
            Json(setup_api::MicCalUploadRequest {
                filename: "umik1.cal".to_string(),
                content: cal_txt.to_string(),
            }),
        )
        .await
        .expect("mic cal upload should succeed")
        .0;
        assert_eq!(cal.points.len(), 8);

        let cal_resp = live_api::api_live_analyze_pcm(
            State(state.clone()),
            Json(live_api::AnalyzePcmRequest {
                sample_rate: 48_000,
                mode: "mmm".to_string(),
                pcm_mic: pcm,
                pcm_ref: None,
                voice_dsp_disabled: true,
                is_verification: false,
                silence_s: None,
            }),
        )
        .await
        .expect("calibrated phone analyze_pcm")
        .0;
        assert!(cal_resp.freqs_hz[0] < 90.0, "calibrated mic should unlock < 90 Hz, got {}", cal_resp.freqs_hz[0]);
        assert!(!cal_resp.scan.metrics.as_ref().unwrap().uncalibrated_low_bass);

        let _ = setup_api::api_delete_mic_cal(State(state.clone())).await;
        assert!(state.session.read().await.mic_cal.is_none());

        std::env::remove_var("OPENSCHROEDER_DATA_DIR");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn blind_ab_session_runs_five_trials_and_computes_binomial_p() {
        let state = Arc::new(AppState::new(AudioBackendMode::Virtual));
        let started = live_api::api_ab_start(
            State(state.clone()),
            Json(live_api::AbStartRequest {
                mode: Some("stem".to_string()),
            }),
        )
        .await
        .0;
        assert_eq!(started.mode, "stem");
        assert_eq!(started.total_trials, 5);
        assert_eq!(started.current_trial, 1);

        let mut last_vote = None;
        for trial in 1..=5 {
            let a = live_api::api_ab_listen(
                State(state.clone()),
                Json(live_api::AbListenRequest { choice: "A".to_string() }),
            )
            .await
            .expect("listen A")
            .0;
            assert_eq!(a.trial, trial);
            assert!(a.stem_url.as_deref().unwrap().contains("/api/audio/stem/"));

            let b = live_api::api_ab_listen(
                State(state.clone()),
                Json(live_api::AbListenRequest { choice: "B".to_string() }),
            )
            .await
            .expect("listen B")
            .0;
            assert_ne!(a.stem_url, b.stem_url, "A and B must play opposite variants");

            let pref = if trial == 1 { "same" } else { "A" };
            let v = live_api::api_ab_vote(
                State(state.clone()),
                Json(live_api::AbVoteRequest { preferred: pref.to_string() }),
            )
            .await
            .expect("vote")
            .0;
            last_vote = Some(v);
        }

        let done = last_vote.unwrap();
        assert!(done.finished);
        assert_eq!(done.ties, 1);
        assert_eq!(done.filtered_wins + done.raw_wins, 4);
        assert!(done.p_value.is_some());
        assert!(done.verdict.is_some());
    }
}
