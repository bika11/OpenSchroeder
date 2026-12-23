//! 1-click PipeWire `libpipewire-module-parametric-equalizer` apply / bypass / status helpers.
//!
//! Respects environment overrides so tests and sandboxes never touch the user's real PipeWire
//! configuration:
//! - `OPENSCHROEDER_PW_CONFIG_DIR` (default: `~/.config/pipewire/pipewire.conf.d`)
//! - `OPENSCHROEDER_DATA_DIR` (default: `~/.local/share/openschroeder`)

use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;

use openschroeder_core::traits::ExportTarget;
use openschroeder_core::types::CanonicalCorrection;
use serde::{Deserialize, Serialize};

use crate::audio::IoError;
use crate::exporters::EqualizerApoExporter;

const PW_CONFIG_ENV: &str = "OPENSCHROEDER_PW_CONFIG_DIR";
const DATA_DIR_ENV: &str = "OPENSCHROEDER_DATA_DIR";
const EQ_FILENAME: &str = "openschroeder_eq.txt";
const PW_CONF_FILENAME: &str = "99-openschroeder-eq.conf";

/// Status of the managed PipeWire parametric EQ drop-in configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipeWireApplyStatus {
    pub applied: bool,
    pub conf_path: String,
    pub eq_path: String,
    pub band_count: usize,
    pub preamp_db: f64,
    pub message: String,
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    env::var_os(key).filter(|v| !v.is_empty()).map(PathBuf::from)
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

/// Write `openschroeder_eq.txt` and `99-openschroeder-eq.conf` using
/// `libpipewire-module-parametric-equalizer` syntax.
///
/// Does not restart desktop PipeWire automatically; returns a friendly status message noting
/// how to reload.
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
                node.name   = \"effect_input.openschroeder\"\n\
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

    let (band_count, preamp_db) = parse_eq_summary(&eq_artifact.content);
    Ok(PipeWireApplyStatus {
        applied: true,
        conf_path: conf_path_str,
        eq_path: eq_path_str,
        band_count,
        preamp_db,
        message: "Applied PipeWire parametric EQ config. Reload PipeWire with `systemctl --user restart pipewire` (or let WirePlumber auto-pick the new module).".to_string(),
    })
}

/// Remove `99-openschroeder-eq.conf` cleanly (idempotent if already absent).
pub fn bypass_pipewire_correction() -> Result<PipeWireApplyStatus, IoError> {
    let (_, _, conf_path, eq_path) = resolve_paths();
    let removed = match fs::remove_file(&conf_path) {
        Ok(()) => true,
        Err(e) if e.kind() == ErrorKind::NotFound => false,
        Err(e) => return Err(IoError::Io(e)),
    };

    let (band_count, preamp_db) = read_eq_summary(&eq_path);
    let message = if removed {
        "Bypassed PipeWire EQ by removing 99-openschroeder-eq.conf. Reload PipeWire with `systemctl --user restart pipewire` (or let WirePlumber auto-pick the change).".to_string()
    } else {
        "PipeWire EQ is already bypassed (99-openschroeder-eq.conf not present).".to_string()
    };

    Ok(PipeWireApplyStatus {
        applied: false,
        conf_path: conf_path.to_string_lossy().to_string(),
        eq_path: eq_path.to_string_lossy().to_string(),
        band_count,
        preamp_db,
        message,
    })
}

/// Inspect the managed PipeWire parametric EQ drop-in config and report current status.
pub fn pipewire_correction_status() -> PipeWireApplyStatus {
    let (_, _, conf_path, eq_path) = resolve_paths();
    let applied = conf_path.is_file();
    let (band_count, preamp_db) = read_eq_summary(&eq_path);

    let message = if applied {
        format!(
            "PipeWire parametric EQ is active ({band_count} active bands, preamp {preamp_db:.2} dB)."
        )
    } else {
        "PipeWire parametric EQ is currently bypassed.".to_string()
    };

    PipeWireApplyStatus {
        applied,
        conf_path: conf_path.to_string_lossy().to_string(),
        eq_path: eq_path.to_string_lossy().to_string(),
        band_count,
        preamp_db,
        message,
    }
}
