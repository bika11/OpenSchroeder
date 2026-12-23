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
mod live_api;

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

    let state = Arc::new(AppState::new(cli.audio_backend));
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
            }),
        )
        .await
        .expect("verification analyze_pcm")
        .0;

        assert!(verified.scan.verified_score_after.is_some());
        assert!(verified.scan.verified_mag_db.is_some());
        assert_eq!(verified.scan.verified_source.as_deref(), Some("measured_phone_mic"));
    }
}
