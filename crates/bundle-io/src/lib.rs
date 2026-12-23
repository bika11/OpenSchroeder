//! Open Room Acoustics Bundle (`.orab`) deterministic ZIP serializer and SHA-256 verifier.
//!
//! Clean-room implementation of OpenSchroeder Spec 0006 §2.1 & §4 (`MIT OR Apache-2.0`).

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use thiserror::Error;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, DateTime, ZipArchive, ZipWriter};

/// Official media type for `.orab` bundles.
pub const ORAB_MEDIA_TYPE: &str = "application/vnd.openschroeder.roombundle+zip";

/// Default bundle schema version.
pub const ORAB_SCHEMA_VERSION: &str = "1.0.0";

const WAV_PREFIX: &str = "measurements/fallback_wav/";
const SOLUTIONS_PREFIX: &str = "solutions/";
const MANIFEST_NAME: &str = "manifest.json";
const ENVIRONMENT_NAME: &str = "environment.json";
const SPEAKERS_NAME: &str = "setup/speakers.json";
const AUDIT_LOG_NAME: &str = "provenance/audit_log.json";
const DRC_SOLUTION_NAME: &str = "solutions/drc_correction.json";
const PLACEMENT_SOLUTION_NAME: &str = "solutions/placement_trace.json";

/// Errors produced when reading, verifying, or writing `.orab` bundles.
#[derive(Debug, Error)]
pub enum BundleError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("ZIP error: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("WAV error: {0}")]
    Wav(#[from] hound::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("rejected unsafe archive member path: {0:?}")]
    UnsafePath(String),
    #[error("rejected symlink archive member: {0:?}")]
    SymlinkRejected(String),
    #[error("duplicate archive entry: {0:?}")]
    DuplicateEntry(String),
    #[error("missing manifest.json in .orab archive")]
    MissingManifest,
    #[error("invalid manifest.json: {0}")]
    InvalidManifest(String),
    #[error(".orab manifest mismatch: missing={missing:?}, undeclared={undeclared:?}")]
    ManifestMismatch {
        missing: Vec<String>,
        undeclared: Vec<String>,
    },
    #[error("SHA-256 mismatch for {member:?}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        member: String,
        expected: String,
        actual: String,
    },
    #[error("size mismatch for {member:?}: expected {expected}, got {actual}")]
    SizeMismatch {
        member: String,
        expected: u64,
        actual: u64,
    },
    #[error("sample rate mismatch for channel {channel:?}: {found} != {expected}")]
    SampleRateMismatch {
        channel: String,
        found: u32,
        expected: u32,
    },
}

/// Manifest checksum record for a single bundle member.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileIndexEntry {
    pub sha256: String,
    pub size_bytes: u64,
}

/// Input payload for [`write_orab_bundle`].
#[derive(Debug, Clone)]
pub struct OrabBundleWriteInput {
    /// Additional top-level manifest metadata merged alongside standard fields.
    pub manifest_extra: BTreeMap<String, Value>,
    /// Environmental metadata written to `environment.json`.
    pub environment: Value,
    /// Speaker poses & metadata written to `setup/speakers.json`.
    pub speakers: Value,
    /// Per-channel impulse responses (written as 32-bit IEEE float mono WAVs).
    pub rirs_by_channel: BTreeMap<String, Vec<f64>>,
    /// Sample rate in Hz for all RIR WAV mirrors.
    pub sample_rate: u32,
    /// Optional DRC correction payload written to `solutions/drc_correction.json`.
    pub drc_correction: Option<Value>,
    /// Optional placement trace written to `solutions/placement_trace.json`.
    pub placement_trace: Option<Value>,
    /// Optional provenance audit log written to `provenance/audit_log.json`.
    pub audit_log: Option<Value>,
}

/// Verified `.orab` bundle loaded into memory.
#[derive(Debug, Clone)]
pub struct OrabBundle {
    pub manifest: Value,
    pub environment: Value,
    pub speakers: Value,
    pub rirs_by_channel: BTreeMap<String, Vec<f64>>,
    pub sample_rate: u32,
    pub drc_correction: Option<Value>,
    pub placement_trace: Option<Value>,
    pub solutions: BTreeMap<String, Value>,
    pub audit_log: Value,
    pub verified: bool,
}

/// Compute lowercase hex SHA-256 digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{:02x}", b);
    }
    out
}

/// Recursively sort JSON object keys for canonical deterministic serialization.
fn sort_json_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by_key(|(k, _)| *k);
            let mut sorted = Map::with_capacity(entries.len());
            for (k, v) in entries {
                sorted.insert(k.clone(), sort_json_value(v));
            }
            Value::Object(sorted)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sort_json_value).collect()),
        other => other.clone(),
    }
}

/// Serialize a JSON value canonically with sorted keys, 2-space indent, and trailing newline.
pub fn canonical_json_bytes(value: &Value) -> Result<Vec<u8>, BundleError> {
    let sorted = sort_json_value(value);
    let mut bytes = serde_json::to_vec_pretty(&sorted)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn validate_channel_name(channel: &str) -> Result<&str, BundleError> {
    if channel.is_empty()
        || channel.contains('/')
        || channel.contains('\\')
        || channel.contains("..")
        || !channel
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
    {
        return Err(BundleError::InvalidInput(format!(
            "unsafe channel name for .orab archive: {channel:?}"
        )));
    }
    Ok(channel)
}

fn validate_zip_member_path(name: &str, unix_mode: Option<u32>) -> Result<(), BundleError> {
    if name.is_empty() || name.starts_with('/') || name.starts_with('\\') || name.contains('\\') {
        return Err(BundleError::UnsafePath(name.to_string()));
    }
    let first_seg = name.split('/').next().unwrap_or("");
    if first_seg.contains(':') {
        return Err(BundleError::UnsafePath(name.to_string()));
    }
    for part in name.split('/') {
        if part.is_empty() || part == ".." || part == "." {
            return Err(BundleError::UnsafePath(name.to_string()));
        }
    }
    if let Some(mode) = unix_mode {
        if (mode & 0o170000) == 0o120000 {
            return Err(BundleError::SymlinkRejected(name.to_string()));
        }
    }
    Ok(())
}

fn encode_wav_f32(samples: &[f64], sample_rate: u32) -> Result<Vec<u8>, BundleError> {
    if samples.is_empty() {
        return Err(BundleError::InvalidInput(
            "RIR array must not be empty".to_string(),
        ));
    }
    let mut buf = Cursor::new(Vec::with_capacity(44 + samples.len() * 4));
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    {
        let mut writer = WavWriter::new(&mut buf, spec)?;
        for &s in samples {
            if !s.is_finite() {
                return Err(BundleError::InvalidInput(
                    "RIR contains non-finite (NaN/Inf) sample".to_string(),
                ));
            }
            writer.write_sample(s as f32)?;
        }
        writer.finalize()?;
    }
    Ok(buf.into_inner())
}

fn decode_wav_to_f64(bytes: &[u8]) -> Result<(Vec<f64>, u32), BundleError> {
    let mut reader = WavReader::new(Cursor::new(bytes))?;
    let spec = reader.spec();
    if spec.channels != 1 {
        return Err(BundleError::InvalidInput(format!(
            "expected mono fallback WAV, got {} channels",
            spec.channels
        )));
    }
    let samples: Vec<f64> = match spec.sample_format {
        SampleFormat::Float => reader
            .samples::<f32>()
            .map(|r| r.map(|s| s as f64))
            .collect::<Result<Vec<_>, _>>()?,
        SampleFormat::Int => {
            let scale = ((1_i64) << (spec.bits_per_sample.saturating_sub(1))) as f64;
            reader
                .samples::<i32>()
                .map(|r| r.map(|s| s as f64 / scale))
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    if samples.iter().any(|s| !s.is_finite()) {
        return Err(BundleError::InvalidInput(
            "fallback WAV contains non-finite samples".to_string(),
        ));
    }
    Ok((samples, spec.sample_rate))
}

fn deterministic_zip_options() -> Result<SimpleFileOptions, BundleError> {
    let fixed_dt = DateTime::from_date_and_time(2026, 1, 1, 0, 0, 0)
        .map_err(|_| BundleError::InvalidInput("invalid fixed ZIP timestamp".to_string()))?;
    Ok(SimpleFileOptions::default()
        .compression_method(CompressionMethod::Deflated)
        .last_modified_time(fixed_dt)
        .unix_permissions(0o644))
}

/// Write a deterministic, SHA-256-indexed `.orab` ZIP bundle.
pub fn write_orab_bundle(
    path: impl AsRef<Path>,
    input: &OrabBundleWriteInput,
) -> Result<PathBuf, BundleError> {
    let out_path = path.as_ref().to_path_buf();
    if input.sample_rate == 0 {
        return Err(BundleError::InvalidInput(format!(
            "invalid sample rate: {}",
            input.sample_rate
        )));
    }
    if input.rirs_by_channel.is_empty() {
        return Err(BundleError::InvalidInput(
            "rirs_by_channel must not be empty".to_string(),
        ));
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let mut members: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    members.insert(
        ENVIRONMENT_NAME.to_string(),
        canonical_json_bytes(&input.environment)?,
    );
    members.insert(
        SPEAKERS_NAME.to_string(),
        canonical_json_bytes(&input.speakers)?,
    );

    let mut channel_names: Vec<String> = Vec::with_capacity(input.rirs_by_channel.len());
    for (ch, ir) in &input.rirs_by_channel {
        let safe_ch = validate_channel_name(ch)?;
        let wav_bytes = encode_wav_f32(ir, input.sample_rate)?;
        members.insert(format!("{WAV_PREFIX}{safe_ch}.wav"), wav_bytes);
        channel_names.push(safe_ch.to_string());
    }

    if let Some(drc) = &input.drc_correction {
        members.insert(DRC_SOLUTION_NAME.to_string(), canonical_json_bytes(drc)?);
    }
    if let Some(placement) = &input.placement_trace {
        members.insert(
            PLACEMENT_SOLUTION_NAME.to_string(),
            canonical_json_bytes(placement)?,
        );
    }

    let audit_val = match &input.audit_log {
        Some(v) => v.clone(),
        None => serde_json::json!({
            "openschroeder_bundle_version": env!("CARGO_PKG_VERSION"),
            "sample_rate_hz": input.sample_rate,
            "channels": channel_names,
            "deterministic_format": true,
        }),
    };
    members.insert(AUDIT_LOG_NAME.to_string(), canonical_json_bytes(&audit_val)?);

    let mut files_index: Map<String, Value> = Map::with_capacity(members.len());
    for (name, data) in &members {
        let entry = FileIndexEntry {
            sha256: sha256_hex(data),
            size_bytes: data.len() as u64,
        };
        files_index.insert(name.clone(), serde_json::to_value(entry)?);
    }

    let mut manifest_map: Map<String, Value> = Map::new();
    manifest_map.insert(
        "schema_version".to_string(),
        Value::String(ORAB_SCHEMA_VERSION.to_string()),
    );
    manifest_map.insert("format".to_string(), Value::String("orab".to_string()));
    manifest_map.insert(
        "media_type".to_string(),
        Value::String(ORAB_MEDIA_TYPE.to_string()),
    );
    manifest_map.insert("license".to_string(), Value::String("CC0-1.0".to_string()));
    manifest_map.insert(
        "sample_rate_hz".to_string(),
        Value::Number(serde_json::Number::from(input.sample_rate)),
    );
    for (k, v) in &input.manifest_extra {
        if k != "files" {
            manifest_map.insert(k.clone(), v.clone());
        }
    }
    manifest_map.insert("files".to_string(), Value::Object(files_index));

    let manifest_bytes = canonical_json_bytes(&Value::Object(manifest_map))?;

    let file = File::create(&out_path)?;
    let mut writer = ZipWriter::new(file);
    let opts = deterministic_zip_options()?;

    writer.start_file(MANIFEST_NAME, opts)?;
    writer.write_all(&manifest_bytes)?;
    for (name, data) in &members {
        writer.start_file(name, opts)?;
        writer.write_all(data)?;
    }
    writer.finish()?;

    Ok(out_path)
}

fn reject_duplicate_zip_entries(file: &mut File) -> Result<(), BundleError> {
    let file_len = file.metadata()?.len();
    let tail_len = file_len.min(65_557) as usize;
    file.seek(SeekFrom::End(-(tail_len as i64)))?;
    let mut tail = vec![0_u8; tail_len];
    file.read_exact(&mut tail)?;

    // Scan backwards for standard ZIP EOCD signature (0x06054b50).
    let mut eocd_pos = None;
    if tail.len() >= 22 {
        for i in (0..=tail.len() - 22).rev() {
            if tail[i..i + 4] == [0x50, 0x4b, 0x05, 0x06] {
                let comment_len = u16::from_le_bytes([tail[i + 20], tail[i + 21]]) as usize;
                if i + 22 + comment_len == tail.len() {
                    eocd_pos = Some(i);
                    break;
                }
            }
        }
    }

    if let Some(pos) = eocd_pos {
        let total_entries = u16::from_le_bytes([tail[pos + 10], tail[pos + 11]]) as usize;
        let cd_size = u32::from_le_bytes([
            tail[pos + 12],
            tail[pos + 13],
            tail[pos + 14],
            tail[pos + 15],
        ]) as usize;
        let cd_offset = u32::from_le_bytes([
            tail[pos + 16],
            tail[pos + 17],
            tail[pos + 18],
            tail[pos + 19],
        ]) as u64;

        // Skip raw scan for ZIP64 sentinel values; zip crate handles ZIP64.
        if total_entries != u16::MAX as usize
            && cd_offset != u32::MAX as u64
            && cd_offset.saturating_add(cd_size as u64) <= file_len
        {
            file.seek(SeekFrom::Start(cd_offset))?;
            let mut cd = vec![0_u8; cd_size];
            file.read_exact(&mut cd)?;
            let mut seen = HashSet::with_capacity(total_entries);
            let mut cursor = 0_usize;
            for _ in 0..total_entries {
                if cursor + 46 > cd.len() || cd[cursor..cursor + 4] != [0x50, 0x4b, 0x01, 0x02] {
                    break;
                }
                let name_len = u16::from_le_bytes([cd[cursor + 28], cd[cursor + 29]]) as usize;
                let extra_len = u16::from_le_bytes([cd[cursor + 30], cd[cursor + 31]]) as usize;
                let comment_len = u16::from_le_bytes([cd[cursor + 32], cd[cursor + 33]]) as usize;
                let name_start = cursor + 46;
                let name_end = name_start + name_len;
                if name_end > cd.len() {
                    break;
                }
                let name = String::from_utf8_lossy(&cd[name_start..name_end]).into_owned();
                if !seen.insert(name.clone()) {
                    return Err(BundleError::DuplicateEntry(name));
                }
                cursor = name_end + extra_len + comment_len;
            }
        }
    }

    file.seek(SeekFrom::Start(0))?;
    Ok(())
}

/// Validate ZIP path safety, manifest completeness, and SHA-256/size integrity, then load `.orab`.
pub fn verify_and_read_orab(path: impl AsRef<Path>) -> Result<OrabBundle, BundleError> {
    let mut file = File::open(path.as_ref())?;
    reject_duplicate_zip_entries(&mut file)?;
    let mut archive = ZipArchive::new(file)?;

    let mut seen: HashSet<String> = HashSet::with_capacity(archive.len());
    for idx in 0..archive.len() {
        let entry = archive.by_index(idx)?;
        let name = entry.name().to_string();
        validate_zip_member_path(&name, entry.unix_mode())?;
        if !seen.insert(name.clone()) {
            return Err(BundleError::DuplicateEntry(name));
        }
    }

    if !seen.contains(MANIFEST_NAME) {
        return Err(BundleError::MissingManifest);
    }

    let manifest_bytes = read_entry_bytes(&mut archive, MANIFEST_NAME)?;
    let manifest: Value = serde_json::from_slice(&manifest_bytes)?;
    let files_obj = manifest
        .get("files")
        .and_then(Value::as_object)
        .ok_or_else(|| BundleError::InvalidManifest("missing 'files' object".to_string()))?;

    let declared: HashSet<String> = files_obj.keys().cloned().collect();
    let actual: HashSet<String> = seen
        .into_iter()
        .filter(|name| name != MANIFEST_NAME)
        .collect();

    if declared != actual {
        let mut missing: Vec<String> = declared.difference(&actual).cloned().collect();
        let mut undeclared: Vec<String> = actual.difference(&declared).cloned().collect();
        missing.sort();
        undeclared.sort();
        return Err(BundleError::ManifestMismatch {
            missing,
            undeclared,
        });
    }

    let mut sorted_actual: Vec<String> = actual.into_iter().collect();
    sorted_actual.sort();

    let mut payloads: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for name in sorted_actual {
        let raw = read_entry_bytes(&mut archive, &name)?;
        let meta = files_obj.get(&name).ok_or_else(|| {
            BundleError::InvalidManifest(format!("missing metadata for member {name:?}"))
        })?;
        let expected_sha = meta
            .get("sha256")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                BundleError::InvalidManifest(format!("missing sha256 for member {name:?}"))
            })?;
        let actual_sha = sha256_hex(&raw);
        if actual_sha != expected_sha {
            return Err(BundleError::ChecksumMismatch {
                member: name,
                expected: expected_sha.to_string(),
                actual: actual_sha,
            });
        }
        if let Some(expected_size) = meta.get("size_bytes").and_then(Value::as_u64) {
            let actual_size = raw.len() as u64;
            if actual_size != expected_size {
                return Err(BundleError::SizeMismatch {
                    member: name,
                    expected: expected_size,
                    actual: actual_size,
                });
            }
        }
        payloads.insert(name, raw);
    }

    let environment: Value = parse_required_json(&payloads, ENVIRONMENT_NAME)?;
    let speakers: Value = parse_required_json(&payloads, SPEAKERS_NAME)?;
    let audit_log: Value = parse_required_json(&payloads, AUDIT_LOG_NAME)?;

    let mut solutions: BTreeMap<String, Value> = BTreeMap::new();
    for (name, bytes) in &payloads {
        if let Some(rest) = name.strip_prefix(SOLUTIONS_PREFIX) {
            if rest.ends_with(".json") {
                let parsed: Value = serde_json::from_slice(bytes)?;
                solutions.insert(rest.to_string(), parsed);
            }
        }
    }
    let drc_correction = solutions.get("drc_correction.json").cloned();
    let placement_trace = solutions.get("placement_trace.json").cloned();

    let mut rirs_by_channel: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut sample_rate_out: Option<u32> = None;
    for (name, bytes) in &payloads {
        if let Some(rest) = name.strip_prefix(WAV_PREFIX) {
            if let Some(ch) = rest.strip_suffix(".wav") {
                let (samples, sr) = decode_wav_to_f64(bytes)?;
                match sample_rate_out {
                    None => sample_rate_out = Some(sr),
                    Some(expected) if expected != sr => {
                        return Err(BundleError::SampleRateMismatch {
                            channel: ch.to_string(),
                            found: sr,
                            expected,
                        });
                    }
                    Some(_) => {}
                }
                rirs_by_channel.insert(ch.to_string(), samples);
            }
        }
    }

    let sample_rate = sample_rate_out.ok_or_else(|| {
        BundleError::InvalidManifest("no fallback WAV RIR measurements found".to_string())
    })?;
    if rirs_by_channel.is_empty() {
        return Err(BundleError::InvalidManifest(
            "no fallback WAV RIR measurements found".to_string(),
        ));
    }

    Ok(OrabBundle {
        manifest,
        environment,
        speakers,
        rirs_by_channel,
        sample_rate,
        drc_correction,
        placement_trace,
        solutions,
        audit_log,
        verified: true,
    })
}

fn read_entry_bytes(archive: &mut ZipArchive<File>, name: &str) -> Result<Vec<u8>, BundleError> {
    let mut entry = archive.by_name(name)?;
    let mut buf = Vec::with_capacity(entry.size() as usize);
    entry.read_to_end(&mut buf)?;
    Ok(buf)
}

fn parse_required_json(
    payloads: &BTreeMap<String, Vec<u8>>,
    name: &str,
) -> Result<Value, BundleError> {
    let bytes = payloads
        .get(name)
        .ok_or_else(|| BundleError::InvalidManifest(format!("missing required member {name:?}")))?;
    Ok(serde_json::from_slice(bytes)?)
}

/// Signal-to-noise ratio in dB between `reference` and `reconstructed`.
pub fn compute_snr_db(reference: &[f64], reconstructed: &[f64]) -> f64 {
    assert_eq!(
        reference.len(),
        reconstructed.len(),
        "SNR slices must have equal length"
    );
    let sig_pow: f64 = reference.iter().map(|x| x * x).sum();
    let err_pow: f64 = reference
        .iter()
        .zip(reconstructed.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    if err_pow == 0.0 {
        return f64::INFINITY;
    }
    if sig_pow == 0.0 {
        return f64::NEG_INFINITY;
    }
    10.0 * (sig_pow / err_pow).log10()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "openschroeder_bundle_test_{label}_{}_{nanos}.orab",
            std::process::id()
        ))
    }

    fn fixture_orab_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/sample_room.orab")
    }

    fn sample_write_input() -> OrabBundleWriteInput {
        let sr = 48_000_u32;
        let n = 4096_usize;
        let mut ir_l = Vec::with_capacity(n);
        let mut ir_r = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / sr as f64;
            let env = (-t * 14.0).exp();
            ir_l.push(env * (2.0 * PI * 180.0 * t).sin() * 0.8 + if i == 100 { 0.5 } else { 0.0 });
            ir_r.push(env * (2.0 * PI * 220.0 * t).cos() * 0.75 + if i == 104 { 0.45 } else { 0.0 });
        }

        let mut rirs_by_channel = BTreeMap::new();
        rirs_by_channel.insert("L".to_string(), ir_l);
        rirs_by_channel.insert("R".to_string(), ir_r);

        let mut manifest_extra = BTreeMap::new();
        manifest_extra.insert(
            "title".to_string(),
            Value::String("Rust Roundtrip Test".to_string()),
        );
        manifest_extra.insert(
            "uuid".to_string(),
            Value::String("00000000-0000-4000-8000-000000000099".to_string()),
        );

        OrabBundleWriteInput {
            manifest_extra,
            environment: serde_json::json!({
                "temperature_c": 21.0,
                "relative_humidity_pct": 48.0,
                "pressure_hpa": 1013.25,
                "c0_mps": 343.8,
                "noise_floor_dbfs": -85.0
            }),
            speakers: serde_json::json!({
                "L": { "position_m": [1.1, 1.2, 1.05], "toe_in_deg": 15.0 },
                "R": { "position_m": [1.1, 2.9, 1.05], "toe_in_deg": -15.0 }
            }),
            rirs_by_channel,
            sample_rate: sr,
            drc_correction: Some(serde_json::json!({
                "preamp_db": -3.0,
                "peq_bands": [{ "kind": "pk", "f0": 66.0, "gain_db": -4.0, "q": 5.0 }]
            })),
            placement_trace: Some(serde_json::json!({
                "grade_score": 86.5,
                "moves": []
            })),
            audit_log: Some(serde_json::json!({
                "generator": "openschroeder-bundle-test",
                "deterministic_rng_seed": 7
            })),
        }
    }

    fn write_raw_zip(entries: &[(&str, &[u8], Option<u32>)]) -> PathBuf {
        let path = temp_path("raw");
        let file = File::create(&path).unwrap();
        let mut zw = ZipWriter::new(file);
        for (name, data, mode) in entries {
            let mut opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            if let Some(m) = mode {
                opts = opts.unix_permissions(*m);
            }
            zw.start_file(*name, opts).unwrap();
            zw.write_all(data).unwrap();
        }
        zw.finish().unwrap();
        path
    }

    #[test]
    fn verify_python_sample_room_orab() {
        let path = fixture_orab_path();
        let raw = fs::read(&path).expect("sample_room.orab fixture must exist");
        assert_eq!(
            sha256_hex(&raw),
            "2b5b8f627fa24978e9e4d9100fa83d37986ceb67e3fe0fd700eb25b6fa8b918b"
        );

        let bundle = verify_and_read_orab(&path).expect("Python .orab must verify in Rust");
        assert!(bundle.verified);
        assert_eq!(bundle.sample_rate, 48_000);
        assert_eq!(
            bundle.manifest["title"].as_str(),
            Some("OpenSchroeder Tier-1 Golden Sample Room")
        );
        assert_eq!(
            bundle.manifest["media_type"].as_str(),
            Some(ORAB_MEDIA_TYPE)
        );
        assert_eq!(bundle.environment["c0_mps"].as_f64(), Some(343.2));
        assert!(bundle.rirs_by_channel.contains_key("L"));
        assert!(bundle.rirs_by_channel.contains_key("R"));
        assert!(!bundle.rirs_by_channel["L"].is_empty());
        assert!(!bundle.rirs_by_channel["R"].is_empty());
        assert!(bundle.rirs_by_channel["L"].iter().all(|s| s.is_finite()));
        assert!(bundle.rirs_by_channel["R"].iter().all(|s| s.is_finite()));
        assert!(bundle.drc_correction.is_some());
        assert!(bundle.placement_trace.is_some());
        assert_eq!(
            bundle.placement_trace.as_ref().unwrap()["grade_score"].as_f64(),
            Some(84.2)
        );
        assert_eq!(
            bundle.audit_log["generator"].as_str(),
            Some("openschroeder_ref.generate_fixtures")
        );
    }

    #[test]
    fn roundtrip_write_read_snr_above_120db_and_deterministic() {
        let input = sample_write_input();
        let p1 = temp_path("rt1");
        let p2 = temp_path("rt2");

        write_orab_bundle(&p1, &input).unwrap();
        write_orab_bundle(&p2, &input).unwrap();

        let b1 = fs::read(&p1).unwrap();
        let b2 = fs::read(&p2).unwrap();
        assert_eq!(b1, b2, "two writes of identical input must be byte-identical");

        let loaded = verify_and_read_orab(&p1).unwrap();
        assert!(loaded.verified);
        assert_eq!(loaded.sample_rate, 48_000);
        for (ch, orig) in &input.rirs_by_channel {
            let rec = &loaded.rirs_by_channel[ch];
            assert_eq!(orig.len(), rec.len());
            let snr = compute_snr_db(orig, rec);
            assert!(snr > 120.0, "channel {ch} SNR {snr:.2} dB must exceed 120 dB");
        }
        assert_eq!(loaded.solutions.len(), 2);

        let _ = fs::remove_file(p1);
        let _ = fs::remove_file(p2);
    }

    #[test]
    fn rejects_path_traversal_and_symlink_entries() {
        let bad_paths = [
            "../evil.txt",
            "measurements/../../evil.wav",
            "/etc/passwd",
            "setup\\speakers.json",
            "C:/windows/win.ini",
        ];
        for bad in bad_paths {
            let p = write_raw_zip(&[(bad, b"boom", Some(0o100644))]);
            let err = verify_and_read_orab(&p).unwrap_err();
            assert!(
                matches!(err, BundleError::UnsafePath(_)),
                "expected UnsafePath for {bad:?}, got {err:?}"
            );
            let _ = fs::remove_file(p);
        }

        let sym = temp_path("symlink");
        {
            let file = File::create(&sym).unwrap();
            let mut zw = ZipWriter::new(file);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
            zw.add_symlink("link.txt", "target", opts).unwrap();
            zw.finish().unwrap();
        }
        let err = verify_and_read_orab(&sym).unwrap_err();
        assert!(
            matches!(err, BundleError::SymlinkRejected(_)),
            "expected SymlinkRejected, got {err:?}"
        );
        let _ = fs::remove_file(sym);
    }

    #[test]
    fn rejects_tampered_checksum_and_size() {
        let input = sample_write_input();
        let clean = temp_path("clean");
        write_orab_bundle(&clean, &input).unwrap();

        let file = File::open(&clean).unwrap();
        let mut archive = ZipArchive::new(file).unwrap();
        let mut items: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..archive.len() {
            let mut e = archive.by_index(i).unwrap();
            let mut data = Vec::new();
            e.read_to_end(&mut data).unwrap();
            items.push((e.name().to_string(), data));
        }

        // Same size, flipped byte -> ChecksumMismatch
        let tampered_sha = temp_path("tamper_sha");
        {
            let mut zw = ZipWriter::new(File::create(&tampered_sha).unwrap());
            let opts = deterministic_zip_options().unwrap();
            for (name, data) in &items {
                let mut d = data.clone();
                if name == ENVIRONMENT_NAME {
                    d[0] = b' ';
                }
                zw.start_file(name, opts).unwrap();
                zw.write_all(&d).unwrap();
            }
            zw.finish().unwrap();
        }
        let err = verify_and_read_orab(&tampered_sha).unwrap_err();
        assert!(matches!(err, BundleError::ChecksumMismatch { .. }));

        // Modified manifest size_bytes with matching sha256 -> SizeMismatch
        let tampered_size = temp_path("tamper_size");
        {
            let mut zw = ZipWriter::new(File::create(&tampered_size).unwrap());
            let opts = deterministic_zip_options().unwrap();
            for (name, data) in &items {
                let d = if name == MANIFEST_NAME {
                    let mut m: Value = serde_json::from_slice(data).unwrap();
                    let cur = m["files"][ENVIRONMENT_NAME]["size_bytes"].as_u64().unwrap();
                    m["files"][ENVIRONMENT_NAME]["size_bytes"] = Value::from(cur + 10);
                    canonical_json_bytes(&m).unwrap()
                } else {
                    data.clone()
                };
                zw.start_file(name, opts).unwrap();
                zw.write_all(&d).unwrap();
            }
            zw.finish().unwrap();
        }
        let err = verify_and_read_orab(&tampered_size).unwrap_err();
        assert!(matches!(err, BundleError::SizeMismatch { .. }));

        let _ = fs::remove_file(clean);
        let _ = fs::remove_file(tampered_sha);
        let _ = fs::remove_file(tampered_size);
    }

    #[test]
    fn rejects_missing_and_undeclared_files() {
        let input = sample_write_input();
        let clean = temp_path("clean_mm");
        write_orab_bundle(&clean, &input).unwrap();

        let file = File::open(&clean).unwrap();
        let mut archive = ZipArchive::new(file).unwrap();
        let mut items: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..archive.len() {
            let mut e = archive.by_index(i).unwrap();
            let mut data = Vec::new();
            e.read_to_end(&mut data).unwrap();
            items.push((e.name().to_string(), data));
        }

        // Undeclared extra file
        let extra = temp_path("extra");
        {
            let mut zw = ZipWriter::new(File::create(&extra).unwrap());
            let opts = deterministic_zip_options().unwrap();
            for (name, data) in &items {
                zw.start_file(name, opts).unwrap();
                zw.write_all(data).unwrap();
            }
            zw.start_file("rogue.txt", opts).unwrap();
            zw.write_all(b"unexpected").unwrap();
            zw.finish().unwrap();
        }
        assert!(matches!(
            verify_and_read_orab(&extra).unwrap_err(),
            BundleError::ManifestMismatch { .. }
        ));

        // Missing declared file
        let missing = temp_path("missing");
        {
            let mut zw = ZipWriter::new(File::create(&missing).unwrap());
            let opts = deterministic_zip_options().unwrap();
            for (name, data) in &items {
                if name == AUDIT_LOG_NAME {
                    continue;
                }
                zw.start_file(name, opts).unwrap();
                zw.write_all(data).unwrap();
            }
            zw.finish().unwrap();
        }
        assert!(matches!(
            verify_and_read_orab(&missing).unwrap_err(),
            BundleError::ManifestMismatch { .. }
        ));

        let _ = fs::remove_file(clean);
        let _ = fs::remove_file(extra);
        let _ = fs::remove_file(missing);
    }

    #[test]
    fn rejects_unsafe_channel_names_on_write() {
        for bad in ["", "../L", "L/R", "L\\R", "L..R", "L R"] {
            let mut input = sample_write_input();
            input.rirs_by_channel.clear();
            input.rirs_by_channel.insert(bad.to_string(), vec![0.1, 0.2]);
            let p = temp_path("badch");
            let err = write_orab_bundle(&p, &input).unwrap_err();
            assert!(matches!(err, BundleError::InvalidInput(_)));
        }
    }

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn build_duplicate_entry_zip(name: &str, data: &[u8]) -> PathBuf {
        let p = temp_path("dup");
        let name_b = name.as_bytes();
        let crc = crc32_ieee(data);
        let mut out = Vec::new();
        let mut offsets = Vec::new();

        // Two stored local file entries with the exact same name
        for _ in 0..2 {
            offsets.push(out.len() as u32);
            out.extend_from_slice(&0x0403_4b50_u32.to_le_bytes()); // local header sig
            out.extend_from_slice(&20_u16.to_le_bytes()); // version needed
            out.extend_from_slice(&0_u16.to_le_bytes()); // flags
            out.extend_from_slice(&0_u16.to_le_bytes()); // compression (stored)
            out.extend_from_slice(&0_u16.to_le_bytes()); // mod time
            out.extend_from_slice(&0_u16.to_le_bytes()); // mod date
            out.extend_from_slice(&crc.to_le_bytes()); // valid crc32
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes()); // extra len
            out.extend_from_slice(name_b);
            out.extend_from_slice(data);
        }

        let cd_start = out.len() as u32;
        for offset in offsets {
            out.extend_from_slice(&0x0201_4b50_u32.to_le_bytes()); // CD header sig
            out.extend_from_slice(&20_u16.to_le_bytes()); // version made by
            out.extend_from_slice(&20_u16.to_le_bytes()); // version needed
            out.extend_from_slice(&0_u16.to_le_bytes()); // flags
            out.extend_from_slice(&0_u16.to_le_bytes()); // compression
            out.extend_from_slice(&0_u16.to_le_bytes()); // mod time
            out.extend_from_slice(&0_u16.to_le_bytes()); // mod date
            out.extend_from_slice(&crc.to_le_bytes()); // valid crc32
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes()); // extra len
            out.extend_from_slice(&0_u16.to_le_bytes()); // comment len
            out.extend_from_slice(&0_u16.to_le_bytes()); // disk start
            out.extend_from_slice(&0_u16.to_le_bytes()); // internal attr
            out.extend_from_slice(&0_u32.to_le_bytes()); // external attr
            out.extend_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(name_b);
        }
        let cd_size = out.len() as u32 - cd_start;
        out.extend_from_slice(&0x0605_4b50_u32.to_le_bytes()); // EOCD
        out.extend_from_slice(&0_u16.to_le_bytes()); // disk
        out.extend_from_slice(&0_u16.to_le_bytes()); // cd disk
        out.extend_from_slice(&2_u16.to_le_bytes()); // entries disk
        out.extend_from_slice(&2_u16.to_le_bytes()); // total entries
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_start.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes()); // comment len

        fs::write(&p, out).unwrap();
        p
    }

    #[test]
    fn rejects_duplicate_entries() {
        let p = build_duplicate_entry_zip("manifest.json", b"{}");
        let err = verify_and_read_orab(&p).unwrap_err();
        assert!(
            matches!(err, BundleError::DuplicateEntry(_) | BundleError::Zip(_)),
            "expected duplicate entry rejection, got {err:?}"
        );
        let _ = fs::remove_file(p);
    }
}
