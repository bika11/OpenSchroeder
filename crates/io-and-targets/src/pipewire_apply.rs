//! 1-click PipeWire `libpipewire-module-parametric-equalizer` apply / bypass / status helpers.
//!
//! On Linux (when `OPENSCHROEDER_PW_CONFIG_DIR` is not overridden, or when
//! `OPENSCHROEDER_PW_LIVE=1`), applying also spawns a dedicated lightweight `pipewire -c`
//! client hosting `effect_input.openschroeder` and switches the default sink via `wpctl`
//! with **zero PipeWire daemon restart**, pinning `target.object` to the saved hardware
//! sink so no feedback loop can occur. Bypass restores the original sink and cleanly stops
//! only the managed client process (verified via `/proc/<pid>/cmdline`).
//!
//! Respects environment overrides so tests and sandboxes never touch the user's real PipeWire
//! configuration:
//! - `OPENSCHROEDER_PW_CONFIG_DIR` (default: `~/.config/pipewire/pipewire.conf.d`)
//! - `OPENSCHROEDER_DATA_DIR` (default: `~/.local/share/openschroeder`)
//! - `OPENSCHROEDER_PW_LIVE=1` (force live activation even with custom config dir)

use std::env;
use std::fs::{self, File};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

use openschroeder_core::traits::ExportTarget;
use openschroeder_core::types::CanonicalCorrection;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::audio::IoError;
use crate::exporters::EqualizerApoExporter;

const PW_CONFIG_ENV: &str = "OPENSCHROEDER_PW_CONFIG_DIR";
const DATA_DIR_ENV: &str = "OPENSCHROEDER_DATA_DIR";
const PW_LIVE_ENV: &str = "OPENSCHROEDER_PW_LIVE";
const EQ_FILENAME: &str = "openschroeder_eq.txt";
const PW_CONF_FILENAME: &str = "99-openschroeder-eq.conf";
const LIVE_CONF_FILENAME: &str = "openschroeder-live-eq.conf";
const LIVE_STATE_FILENAME: &str = "live_state.json";
const LIVE_LOG_FILENAME: &str = "live-eq.log";
const EFFECT_SINK_NAME: &str = "effect_input.openschroeder";

/// Status of the managed PipeWire parametric EQ drop-in configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipeWireApplyStatus {
    pub applied: bool,
    pub live_active: bool,
    pub sink_node_id: Option<u32>,
    pub conf_path: String,
    pub eq_path: String,
    pub band_count: usize,
    pub preamp_db: f64,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct LivePipeWireState {
    pid: Option<u32>,
    prev_sink_id: Option<u32>,
    prev_sink_name: Option<String>,
    sink_node_id: Option<u32>,
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    env::var_os(key).filter(|v| !v.is_empty()).map(PathBuf::from)
}

fn should_live_activate() -> bool {
    if !cfg!(target_os = "linux") {
        return false;
    }
    if env::var(PW_LIVE_ENV).ok().as_deref() == Some("1") {
        return true;
    }
    non_empty_env_path(PW_CONFIG_ENV).is_none()
}

fn home_dir() -> PathBuf {
    non_empty_env_path("HOME")
        .or_else(|| non_empty_env_path("USERPROFILE"))
        .unwrap_or_else(env::temp_dir)
}

fn resolve_pw_config_dir() -> PathBuf {
    if let Some(override_dir) = non_empty_env_path(PW_CONFIG_ENV) {
        return override_dir;
    }
    if let Some(xdg) = non_empty_env_path("XDG_CONFIG_HOME") {
        return xdg.join("pipewire").join("pipewire.conf.d");
    }
    home_dir()
        .join(".config")
        .join("pipewire")
        .join("pipewire.conf.d")
}

fn resolve_data_dir() -> PathBuf {
    if let Some(override_dir) = non_empty_env_path(DATA_DIR_ENV) {
        return override_dir;
    }
    if let Some(xdg) = non_empty_env_path("XDG_DATA_HOME") {
        return xdg.join("openschroeder");
    }
    home_dir().join(".local").join("share").join("openschroeder")
}

fn resolve_paths() -> (PathBuf, PathBuf, PathBuf, PathBuf) {
    let pw_dir = resolve_pw_config_dir();
    let data_dir = resolve_data_dir();
    let conf_path = pw_dir.join(PW_CONF_FILENAME);
    let eq_path = data_dir.join(EQ_FILENAME);
    (pw_dir, data_dir, conf_path, eq_path)
}

fn escape_pipewire_string(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn parse_eq_summary(eq_text: &str) -> (usize, f64) {
    let mut band_count = 0_usize;
    let mut preamp_db = 0.0_f64;

    for raw in eq_text.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix("Preamp:") {
            if let Some(num) = rest.split_whitespace().next() {
                if let Ok(parsed) = num.parse::<f64>() {
                    if parsed.is_finite() {
                        preamp_db = parsed;
                    }
                }
            }
        } else if line.starts_with("Filter ") && line.contains(": ON ") {
            band_count += 1;
        }
    }

    (band_count, preamp_db)
}

fn read_eq_summary(eq_path: &PathBuf) -> (usize, f64) {
    match fs::read_to_string(eq_path) {
        Ok(content) => parse_eq_summary(&content),
        Err(_) => (0, 0.0),
    }
}

fn read_live_state(data_dir: &Path) -> LivePipeWireState {
    let path = data_dir.join(LIVE_STATE_FILENAME);
    fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn write_live_state(data_dir: &Path, state: &LivePipeWireState) {
    let path = data_dir.join(LIVE_STATE_FILENAME);
    if let Ok(json) = serde_json::to_string_pretty(state) {
        let _ = fs::write(path, json);
    }
}

fn is_managed_pid_alive(pid: u32) -> bool {
    let cmdline_path = format!("/proc/{pid}/cmdline");
    match fs::read(&cmdline_path) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).contains(LIVE_CONF_FILENAME),
        Err(_) => false,
    }
}

fn stop_managed_pid(pid: u32) {
    if !is_managed_pid_alive(pid) {
        return;
    }
    let _ = Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    for _ in 0..10 {
        if !is_managed_pid_alive(pid) {
            return;
        }
        thread::sleep(Duration::from_millis(50));
    }
    let _ = Command::new("kill")
        .args(["-KILL", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

fn inspect_default_sink() -> (Option<u32>, Option<String>) {
    let out = match Command::new("wpctl")
        .args(["inspect", "@DEFAULT_AUDIO_SINK@"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).to_string(),
        _ => return (None, None),
    };

    let mut id: Option<u32> = None;
    let mut name: Option<String> = None;
    for raw in out.lines() {
        let line = raw.trim();
        if id.is_none() {
            if let Some(rest) = line.strip_prefix("id ") {
                if let Some(num_str) = rest.split(',').next() {
                    id = num_str.trim().parse::<u32>().ok();
                }
            }
        }
        if name.is_none() {
            if let Some(rest) = line.strip_prefix("node.name =") {
                let cleaned = rest.trim().trim_matches('"').to_string();
                if !cleaned.is_empty() {
                    name = Some(cleaned);
                }
            }
        }
    }
    (id, name)
}

fn find_pipewire_node_id(node_name: &str) -> Option<u32> {
    let out = Command::new("pw-dump")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let val: Value = serde_json::from_slice(&out.stdout).ok()?;
    let arr = val.as_array()?;
    for item in arr {
        let props = item.get("info").and_then(|i| i.get("props"));
        let name = props
            .and_then(|p| p.get("node.name"))
            .and_then(|v| v.as_str());
        if name == Some(node_name) {
            if let Some(id) = item.get("id").and_then(|v| v.as_u64()) {
                return u32::try_from(id).ok();
            }
        }
    }
    None
}

fn activate_live_pipewire(
    data_dir: &Path,
    eq_path_str: &str,
    label: &str,
) -> (bool, Option<u32>, String) {
    let prev_state = read_live_state(data_dir);
    if let Some(old_pid) = prev_state.pid {
        stop_managed_pid(old_pid);
        thread::sleep(Duration::from_millis(80));
    }

    let (curr_id, curr_name) = inspect_default_sink();
    let (prev_sink_id, prev_sink_name) = if curr_name.as_deref() == Some(EFFECT_SINK_NAME) {
        (prev_state.prev_sink_id, prev_state.prev_sink_name)
    } else {
        (curr_id, curr_name)
    };

    let escaped_eq = escape_pipewire_string(eq_path_str);
    let escaped_label = escape_pipewire_string(label);
    let target_line = prev_sink_name
        .as_deref()
        .filter(|n| !n.is_empty() && *n != EFFECT_SINK_NAME)
        .map(|n| format!("                target.object = \"{}\"\n", escape_pipewire_string(n)))
        .unwrap_or_default();

    let live_conf = format!(
        "# OpenSchroeder live zero-restart PipeWire room EQ client\n\
context.properties = {{\n\
    log.level = 0\n\
}}\n\
context.spa-libs = {{\n\
    audio.convert.* = audioconvert/libspa-audioconvert\n\
    support.*       = support/libspa-support\n\
}}\n\
context.modules = [\n\
    {{ name = libpipewire-module-rt\n\
        flags = [ ifexists nofail ]\n\
    }}\n\
    {{ name = libpipewire-module-protocol-native }}\n\
    {{ name = libpipewire-module-client-node }}\n\
    {{ name = libpipewire-module-adapter }}\n\
    {{ name = libpipewire-module-parametric-equalizer\n\
        args = {{\n\
            equalizer.filepath    = \"{escaped_eq}\"\n\
            equalizer.description = \"OpenSchroeder Room EQ\"\n\
            audio.channels        = 2\n\
            audio.position        = [ FL FR ]\n\
            capture.props = {{\n\
                node.name        = \"{EFFECT_SINK_NAME}\"\n\
                node.description = \"OpenSchroeder Room EQ ({escaped_label})\"\n\
                media.class      = Audio/Sink\n\
            }}\n\
            playback.props = {{\n\
                node.name    = \"effect_output.openschroeder\"\n\
{target_line}\
                node.passive = true\n\
            }}\n\
        }}\n\
    }}\n\
]\n"
    );

    let live_conf_path = data_dir.join(LIVE_CONF_FILENAME);
    if let Err(e) = fs::write(&live_conf_path, live_conf) {
        return (
            false,
            None,
            format!("Saved profile, but could not write live PipeWire config: {e}"),
        );
    }

    let log_path = data_dir.join(LIVE_LOG_FILENAME);
    let log_out = File::create(&log_path).ok();
    let log_err = log_out.as_ref().and_then(|f| f.try_clone().ok());

    let mut cmd = Command::new("pipewire");
    cmd.arg("-c").arg(&live_conf_path).stdin(Stdio::null());
    if let Some(f) = log_out {
        cmd.stdout(Stdio::from(f));
    } else {
        cmd.stdout(Stdio::null());
    }
    if let Some(f) = log_err {
        cmd.stderr(Stdio::from(f));
    } else {
        cmd.stderr(Stdio::null());
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return (
                false,
                None,
                format!("Saved profile. Live activation unavailable ({e}); reload PipeWire manually to use it."),
            );
        }
    };
    let pid = child.id();

    let mut found_id: Option<u32> = None;
    for _ in 0..20 {
        if let Ok(Some(_exit)) = child.try_wait() {
            break;
        }
        if let Some(id) = find_pipewire_node_id(EFFECT_SINK_NAME) {
            found_id = Some(id);
            break;
        }
        thread::sleep(Duration::from_millis(100));
    }

    if let Some(node_id) = found_id {
        let _ = Command::new("wpctl")
            .args(["set-default", &node_id.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        write_live_state(
            data_dir,
            &LivePipeWireState {
                pid: Some(pid),
                prev_sink_id,
                prev_sink_name,
                sink_node_id: Some(node_id),
            },
        );
        (
            true,
            Some(node_id),
            "Room Filter is LIVE on your speakers now! Play any song and flip Apply / Turn Off to compare.".to_string(),
        )
    } else {
        let _ = child.kill();
        let _ = child.wait();
        (
            false,
            None,
            "Saved profile, but the live Room Filter sink did not start in time. Check live-eq.log or reload PipeWire.".to_string(),
        )
    }
}

/// Write `openschroeder_eq.txt` and `99-openschroeder-eq.conf` using
/// `libpipewire-module-parametric-equalizer` syntax, and on real Linux desktops
/// activate it immediately with zero PipeWire restart.
pub fn apply_pipewire_correction(
    correction: &CanonicalCorrection,
) -> Result<PipeWireApplyStatus, IoError> {
    let eq_artifact = EqualizerApoExporter
        .export(correction)
        .map_err(|e| IoError::InvalidArgument(e.to_string()))?;

    let (pw_dir, data_dir, conf_path, eq_path) = resolve_paths();
    fs::create_dir_all(&data_dir)?;
    fs::create_dir_all(&pw_dir)?;

    fs::write(&eq_path, &eq_artifact.content)?;

    let eq_path_str = eq_path.to_string_lossy().to_string();
    let conf_path_str = conf_path.to_string_lossy().to_string();
    let escaped_eq = escape_pipewire_string(&eq_path_str);
    let escaped_label = escape_pipewire_string(&correction.label);

    let conf_content = format!(
        "# OpenSchroeder PipeWire parametric equalizer\n\
# Profile: {}\n\
context.modules = [\n\
    {{ name = libpipewire-module-parametric-equalizer\n\
        args = {{\n\
            equalizer.filepath    = \"{escaped_eq}\"\n\
            equalizer.description = \"OpenSchroeder DRC ({escaped_label})\"\n\
            audio.channels        = 2\n\
            audio.position        = [ FL FR ]\n\
            capture.props = {{\n\
                node.name   = \"{EFFECT_SINK_NAME}\"\n\
                media.class = Audio/Sink\n\
            }}\n\
            playback.props = {{\n\
                node.name    = \"effect_output.openschroeder\"\n\
                node.passive = true\n\
            }}\n\
        }}\n\
    }}\n\
]\n",
        correction.label
    );

    fs::write(&conf_path, conf_content)?;

    let (live_active, sink_node_id, message) = if should_live_activate() {
        activate_live_pipewire(&data_dir, &eq_path_str, &correction.label)
    } else {
        (
            false,
            None,
            "Applied PipeWire parametric EQ config. Reload PipeWire with `systemctl --user restart pipewire` (or let WirePlumber auto-pick the new module).".to_string(),
        )
    };

    let (band_count, preamp_db) = parse_eq_summary(&eq_artifact.content);
    Ok(PipeWireApplyStatus {
        applied: true,
        live_active,
        sink_node_id,
        conf_path: conf_path_str,
        eq_path: eq_path_str,
        band_count,
        preamp_db,
        message,
    })
}

/// Remove `99-openschroeder-eq.conf`, restore the original default sink, and stop
/// the managed live filter process cleanly (idempotent if already off).
pub fn bypass_pipewire_correction() -> Result<PipeWireApplyStatus, IoError> {
    let (_, data_dir, conf_path, eq_path) = resolve_paths();
    let _removed = match fs::remove_file(&conf_path) {
        Ok(()) => true,
        Err(e) if e.kind() == ErrorKind::NotFound => false,
        Err(e) => return Err(IoError::Io(e)),
    };

    if should_live_activate() {
        let state = read_live_state(&data_dir);
        if let Some(prev_id) = state.prev_sink_id {
            let _ = Command::new("wpctl")
                .args(["set-default", &prev_id.to_string()])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        if let Some(pid) = state.pid {
            stop_managed_pid(pid);
        }
        let _ = fs::remove_file(data_dir.join(LIVE_STATE_FILENAME));
    }

    let (band_count, preamp_db) = read_eq_summary(&eq_path);
    Ok(PipeWireApplyStatus {
        applied: false,
        live_active: false,
        sink_node_id: None,
        conf_path: conf_path.to_string_lossy().to_string(),
        eq_path: eq_path.to_string_lossy().to_string(),
        band_count,
        preamp_db,
        message: "Room Filter turned off — speakers are back to unmodified sound.".to_string(),
    })
}

/// Inspect the managed PipeWire parametric EQ drop-in config and live client status.
pub fn pipewire_correction_status() -> PipeWireApplyStatus {
    let (_, data_dir, conf_path, eq_path) = resolve_paths();
    let applied = conf_path.is_file();
    let (band_count, preamp_db) = read_eq_summary(&eq_path);

    let (live_active, sink_node_id) = if should_live_activate() {
        let state = read_live_state(&data_dir);
        let alive = state.pid.map(is_managed_pid_alive).unwrap_or(false);
        (alive, if alive { state.sink_node_id } else { None })
    } else {
        (false, None)
    };

    let message = if live_active {
        format!("Room Filter is LIVE on your speakers ({band_count} bands, headroom {preamp_db:.1} dB).")
    } else if applied {
        format!("Room Filter profile saved ({band_count} bands, headroom {preamp_db:.1} dB).")
    } else {
        "Room Filter is currently off.".to_string()
    };

    PipeWireApplyStatus {
        applied,
        live_active,
        sink_node_id,
        conf_path: conf_path.to_string_lossy().to_string(),
        eq_path: eq_path.to_string_lossy().to_string(),
        band_count,
        preamp_db,
        message,
    }
}
