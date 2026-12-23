//! Live hardware `cpal` full-duplex audio capture and PipeWire monitor/mic tap helper.
//!
//! Real-time `cpal` callbacks perform zero heap allocations, mutex locks, I/O, or logging.
//! Communication with the control thread uses pre-allocated lock-free `ringbuf::HeapRb`
//! queues and relaxed atomics.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, StreamConfig, SupportedStreamConfig, SupportedStreamConfigRange};
use ringbuf::traits::{Consumer, Producer, Split};
use ringbuf::HeapRb;
use serde::{Deserialize, Serialize};

use crate::audio::{rt_howling_interlock_step, rt_sanitize_clamp_and_meter, IoError};

const RT_BLOCK_FRAMES: usize = 256;
const HOWLING_THRESHOLD_RMS: f32 = 0.85;
const HOWLING_TRIP_SECONDS: f64 = 0.025; // 25 ms (< 30 ms safety limit)
const TAIL_DRAIN_SECONDS: f64 = 0.25;

/// Captured mono waveform and real-time safety telemetry from a live `cpal` duplex run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveCaptureBuffer {
    pub samples: Vec<f64>,
    pub sample_rate: u32,
    pub peak: f32,
    pub clipped: bool,
    pub howling_tripped: bool,
    pub input_device: String,
    pub output_device: String,
}

fn select_device<I>(
    devices: I,
    requested: Option<&str>,
    default_device: Option<Device>,
    kind: &str,
) -> Result<(Device, String), IoError>
where
    I: Iterator<Item = Device>,
{
    match requested.map(str::trim).filter(|s| !s.is_empty()) {
        None => {
            let dev = default_device.ok_or_else(|| {
                IoError::DeviceUnavailable(format!("no default cpal {kind} device available"))
            })?;
            let name = dev.name().unwrap_or_else(|_| format!("default-{kind}"));
            Ok((dev, name))
        }
        Some(target) => {
            let target_lower = target.to_ascii_lowercase();
            let mut partial_match: Option<(Device, String)> = None;
            for dev in devices {
                let name = match dev.name() {
                    Ok(n) => n,
                    Err(_) => continue,
                };
                if name == target {
                    return Ok((dev, name));
                }
                if partial_match.is_none() && name.to_ascii_lowercase().contains(&target_lower) {
                    partial_match = Some((dev, name));
                }
            }
            partial_match.ok_or_else(|| {
                IoError::DeviceUnavailable(format!("cpal {kind} device '{target}' not found"))
            })
        }
    }
}

fn pick_best_f32_config(
    ranges: Vec<SupportedStreamConfigRange>,
    default_cfg: Option<SupportedStreamConfig>,
    preferred_rate: u32,
    kind: &str,
) -> Result<(SupportedStreamConfig, u32), IoError> {
    let mut best: Option<(SupportedStreamConfig, u32, u64, u16)> = None;

    for range in ranges {
        if range.sample_format() != SampleFormat::F32 {
            continue;
        }
        let min_r = range.min_sample_rate().0;
        let max_r = range.max_sample_rate().0;
        let chosen_rate = preferred_rate.clamp(min_r, max_r);
        let rate_dist = (chosen_rate as i64 - preferred_rate as i64).unsigned_abs();
        let channels = range.channels();
        if channels == 0 {
            continue;
        }
        let is_better = match &best {
            None => true,
            Some((_, _, best_dist, best_ch)) => {
                (rate_dist, channels) < (*best_dist, *best_ch)
            }
        };
        if is_better {
            let cfg = range.with_sample_rate(cpal::SampleRate(chosen_rate));
            best = Some((cfg, chosen_rate, rate_dist, channels));
        }
    }

    if let Some((cfg, rate, _, _)) = best {
        return Ok((cfg, rate));
    }

    if let Some(cfg) = default_cfg {
        if cfg.sample_format() == SampleFormat::F32 {
            let rate = cfg.sample_rate().0;
            return Ok((cfg, rate));
        }
        return Err(IoError::DeviceUnavailable(format!(
            "cpal {kind} device does not expose an f32 stream format (default is {:?})",
            cfg.sample_format()
        )));
    }

    Err(IoError::DeviceUnavailable(format!(
        "cpal {kind} device has no supported f32 stream configuration"
    )))
}

fn select_duplex_configs(
    in_dev: &Device,
    out_dev: &Device,
    preferred_rate: u32,
) -> Result<(StreamConfig, u32, StreamConfig, u32), IoError> {
    let in_ranges: Vec<SupportedStreamConfigRange> = in_dev
        .supported_input_configs()
        .map(|iter| iter.collect())
        .unwrap_or_default();
    let out_ranges: Vec<SupportedStreamConfigRange> = out_dev
        .supported_output_configs()
        .map(|iter| iter.collect())
        .unwrap_or_default();

    let in_default = in_dev.default_input_config().ok();
    let out_default = out_dev.default_output_config().ok();

    let (mut in_cfg, mut in_rate) =
        pick_best_f32_config(in_ranges.clone(), in_default.clone(), preferred_rate, "input")?;
    let (mut out_cfg, mut out_rate) =
        pick_best_f32_config(out_ranges.clone(), out_default.clone(), preferred_rate, "output")?;

    if in_rate != out_rate {
        for candidate in [preferred_rate, 48_000, 44_100, in_rate, out_rate] {
            if let (Ok((ic, ir)), Ok((oc, or))) = (
                pick_best_f32_config(in_ranges.clone(), in_default.clone(), candidate, "input"),
                pick_best_f32_config(out_ranges.clone(), out_default.clone(), candidate, "output"),
            ) {
                if ir == or {
                    in_cfg = ic;
                    in_rate = ir;
                    out_cfg = oc;
                    out_rate = or;
                    break;
                }
            }
        }
    }

    Ok((in_cfg.into(), in_rate, out_cfg.into(), out_rate))
}

fn resample_linear_f32(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if src_rate == dst_rate || input.is_empty() {
        return input.to_vec();
    }
    let ratio = dst_rate as f64 / src_rate as f64;
    let out_len = ((input.len() as f64) * ratio).round().max(1.0) as usize;
    let max_idx = input.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = (i as f64) / ratio;
        let idx0 = src_pos.floor() as usize;
        if idx0 >= max_idx {
            out.push(input[max_idx]);
        } else {
            let frac = (src_pos - idx0 as f64) as f32;
            out.push(input[idx0] * (1.0 - frac) + input[idx0 + 1] * frac);
        }
    }
    out
}

/// Run a live full-duplex `cpal` playback/capture pass using lock-free `ringbuf::HeapRb` queues.
///
/// The input and output callbacks perform zero heap allocations, mutex locks, I/O, or logging.
/// Sustained high-level input triggers the howling safety interlock in `< 30 ms` and auto-mutes
/// output immediately.
pub fn run_cpal_duplex_capture(
    tx_mono: &[f32],
    sample_rate: u32,
    input_device: Option<&str>,
    output_device: Option<&str>,
) -> Result<LiveCaptureBuffer, IoError> {
    if sample_rate == 0 {
        return Err(IoError::InvalidArgument(
            "sample_rate must be > 0".to_string(),
        ));
    }
    if tx_mono.is_empty() {
        return Err(IoError::InvalidArgument(
            "tx_mono probe buffer must not be empty".to_string(),
        ));
    }

    let host = cpal::default_host();
    let in_iter = host.input_devices().map_err(|e| {
        IoError::DeviceUnavailable(format!("failed to enumerate cpal input devices: {e}"))
    })?;
    let (in_dev, in_name) =
        select_device(in_iter, input_device, host.default_input_device(), "input")?;

    let out_iter = host.output_devices().map_err(|e| {
        IoError::DeviceUnavailable(format!("failed to enumerate cpal output devices: {e}"))
    })?;
    let (out_dev, out_name) =
        select_device(out_iter, output_device, host.default_output_device(), "output")?;

    let (in_cfg, in_rate, out_cfg, out_rate) =
        select_duplex_configs(&in_dev, &out_dev, sample_rate)?;

    let in_channels = in_cfg.channels as usize;
    let out_channels = out_cfg.channels as usize;
    if in_channels == 0 || out_channels == 0 {
        return Err(IoError::DeviceUnavailable(
            "cpal stream config reported zero channels".to_string(),
        ));
    }

    // Resample probe on the control thread if hardware runs at a different rate.
    let tx_resampled = resample_linear_f32(tx_mono, sample_rate, out_rate);

    let tx_cap = tx_resampled
        .len()
        .clamp(4096, (out_rate as usize).saturating_mul(4).max(4096));
    let rx_cap = (in_rate as usize).saturating_mul(4).max(16_384);

    let (mut tx_prod, mut tx_cons) = HeapRb::<f32>::new(tx_cap).split();
    let (mut rx_prod, mut rx_cons) = HeapRb::<f32>::new(rx_cap).split();

    let mut tx_pushed = tx_prod.push_slice(&tx_resampled);

    let howling_flag = Arc::new(AtomicBool::new(false));
    let clipped_flag = Arc::new(AtomicBool::new(false));
    let peak_bits = Arc::new(AtomicU32::new(0.0_f32.to_bits()));
    let tx_frames_played = Arc::new(AtomicUsize::new(0));
    let out_err_flag = Arc::new(AtomicBool::new(false));
    let in_err_flag = Arc::new(AtomicBool::new(false));

    let out_howling = Arc::clone(&howling_flag);
    let out_played = Arc::clone(&tx_frames_played);
    let out_err = Arc::clone(&out_err_flag);

    let out_stream = out_dev
        .build_output_stream(
            &out_cfg,
            move |data: &mut [f32], _| {
                if out_howling.load(Ordering::Relaxed) {
                    data.fill(0.0);
                    return;
                }
                let mut mono_in = [0.0_f32; RT_BLOCK_FRAMES];
                let mut mono_out = [0.0_f32; RT_BLOCK_FRAMES];
                let chunk_len = RT_BLOCK_FRAMES * out_channels;
                for chunk in data.chunks_mut(chunk_len) {
                    let frames = chunk.len() / out_channels;
                    if frames == 0 {
                        chunk.fill(0.0);
                        continue;
                    }
                    let popped = tx_cons.pop_slice(&mut mono_in[..frames]);
                    if popped < frames {
                        mono_in[popped..frames].fill(0.0);
                    }
                    let mut block_peak = 0.0_f32;
                    let mut block_clipped = false;
                    rt_sanitize_clamp_and_meter(
                        &mono_in[..frames],
                        &mut mono_out[..frames],
                        1.0,
                        &mut block_peak,
                        &mut block_clipped,
                    );
                    if out_howling.load(Ordering::Relaxed) {
                        mono_out[..frames].fill(0.0);
                    }
                    for f in 0..frames {
                        let sample = mono_out[f];
                        let base = f * out_channels;
                        for ch in 0..out_channels {
                            chunk[base + ch] = sample;
                        }
                    }
                    let rem_start = frames * out_channels;
                    if rem_start < chunk.len() {
                        chunk[rem_start..].fill(0.0);
                    }
                    out_played.fetch_add(frames, Ordering::Relaxed);
                }
            },
            move |_err| {
                out_err.store(true, Ordering::Relaxed);
            },
            None,
        )
        .map_err(|e| IoError::DeviceUnavailable(format!("failed to build output stream: {e}")))?;

    let in_howling = Arc::clone(&howling_flag);
    let in_clipped = Arc::clone(&clipped_flag);
    let in_peak = Arc::clone(&peak_bits);
    let in_err = Arc::clone(&in_err_flag);
    let trip_samples = ((in_rate as f64) * HOWLING_TRIP_SECONDS).round().max(1.0) as usize;
    let inv_in_channels = 1.0_f32 / (in_channels as f32);
    let mut sustained_samples = 0_usize;

    let in_stream = in_dev
        .build_input_stream(
            &in_cfg,
            move |data: &[f32], _| {
                let mut mono_in = [0.0_f32; RT_BLOCK_FRAMES];
                let mut mono_out = [0.0_f32; RT_BLOCK_FRAMES];
                let chunk_len = RT_BLOCK_FRAMES * in_channels;
                for chunk in data.chunks(chunk_len) {
                    let frames = chunk.len() / in_channels;
                    if frames == 0 {
                        continue;
                    }
                    for f in 0..frames {
                        let base = f * in_channels;
                        let mut sum = 0.0_f32;
                        for ch in 0..in_channels {
                            sum += chunk[base + ch];
                        }
                        mono_in[f] = sum * inv_in_channels;
                    }
                    let mut block_peak = 0.0_f32;
                    let mut block_clipped = false;
                    rt_sanitize_clamp_and_meter(
                        &mono_in[..frames],
                        &mut mono_out[..frames],
                        1.0,
                        &mut block_peak,
                        &mut block_clipped,
                    );
                    if block_clipped {
                        in_clipped.store(true, Ordering::Relaxed);
                    }
                    // Safe for finite non-negative f32 produced by rt_sanitize_clamp_and_meter.
                    in_peak.fetch_max(block_peak.to_bits(), Ordering::Relaxed);
                    if rt_howling_interlock_step(
                        &mono_out[..frames],
                        HOWLING_THRESHOLD_RMS,
                        &mut sustained_samples,
                        trip_samples,
                    ) {
                        in_howling.store(true, Ordering::Relaxed);
                    }
                    let _ = rx_prod.push_slice(&mono_out[..frames]);
                }
            },
            move |_err| {
                in_err.store(true, Ordering::Relaxed);
            },
            None,
        )
        .map_err(|e| IoError::DeviceUnavailable(format!("failed to build input stream: {e}")))?;

    in_stream
        .play()
        .map_err(|e| IoError::DeviceUnavailable(format!("failed to start input stream: {e}")))?;
    out_stream
        .play()
        .map_err(|e| IoError::DeviceUnavailable(format!("failed to start output stream: {e}")))?;

    let drain_frames = ((out_rate as f64) * TAIL_DRAIN_SECONDS).round() as usize;
    let total_out_frames = tx_resampled.len().saturating_add(drain_frames);
    let expected_in_frames =
        ((in_rate as f64) * (total_out_frames as f64 / out_rate as f64)).round() as usize;
    let max_wait = Duration::from_secs_f64((total_out_frames as f64 / out_rate as f64) + 3.0);

    let mut captured = Vec::with_capacity(expected_in_frames.saturating_add(4096));
    let mut rx_scratch = [0.0_f32; 4096];
    let started = Instant::now();

    loop {
        if tx_pushed < tx_resampled.len() {
            tx_pushed += tx_prod.push_slice(&tx_resampled[tx_pushed..]);
        }

        loop {
            let n = rx_cons.pop_slice(&mut rx_scratch);
            if n == 0 {
                break;
            }
            for &s in &rx_scratch[..n] {
                captured.push(s as f64);
            }
        }

        if howling_flag.load(Ordering::Relaxed)
            || out_err_flag.load(Ordering::Relaxed)
            || in_err_flag.load(Ordering::Relaxed)
            || tx_frames_played.load(Ordering::Relaxed) >= total_out_frames
            || started.elapsed() >= max_wait
        {
            break;
        }

        thread::sleep(Duration::from_millis(5));
    }

    drop(in_stream);
    drop(out_stream);

    loop {
        let n = rx_cons.pop_slice(&mut rx_scratch);
        if n == 0 {
            break;
        }
        for &s in &rx_scratch[..n] {
            captured.push(s as f64);
        }
    }

    let peak = f32::from_bits(peak_bits.load(Ordering::Relaxed));
    let clipped = clipped_flag.load(Ordering::Relaxed);
    let howling_tripped = howling_flag.load(Ordering::Relaxed);

    Ok(LiveCaptureBuffer {
        samples: captured,
        sample_rate: in_rate,
        peak,
        clipped,
        howling_tripped,
        input_device: in_name,
        output_device: out_name,
    })
}

#[cfg(target_os = "linux")]
mod pw_capture {
    use super::IoError;
    use std::fs::{self, File};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempPair {
        ref_path: PathBuf,
        mic_path: PathBuf,
    }

    impl TempPair {
        fn new() -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let pid = std::process::id();
            let dir = std::env::temp_dir();
            Self {
                ref_path: dir.join(format!("openschroeder_pw_ref_{pid}_{nanos}.f32")),
                mic_path: dir.join(format!("openschroeder_pw_mic_{pid}_{nanos}.f32")),
            }
        }
    }

    impl Drop for TempPair {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.ref_path);
            let _ = fs::remove_file(&self.mic_path);
        }
    }

    fn find_in_path(bin: &str) -> Option<PathBuf> {
        let path_var = std::env::var_os("PATH")?;
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(bin);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    }

    fn read_raw_f32le(path: &Path, max_samples: usize) -> Result<Vec<f64>, IoError> {
        let bytes = fs::read(path)?;
        let count = (bytes.len() / 4).min(max_samples);
        let mut out = Vec::with_capacity(count);
        for chunk in bytes.chunks_exact(4).take(count) {
            let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            out.push(if val.is_finite() { val as f64 } else { 0.0 });
        }
        Ok(out)
    }

    fn capture_with_pw_record(
        pw_record: &Path,
        timeout_bin: Option<&Path>,
        duration_s: f32,
        sample_rate: u32,
        target_samples: usize,
        paths: &TempPair,
    ) -> Result<(Vec<f64>, Vec<f64>), IoError> {
        let timeout_secs = format!("{}s", (duration_s.ceil().max(1.0) as u64) + 3);
        let sr = sample_rate.to_string();
        let count = target_samples.to_string();

        let build_cmd = |is_monitor: bool, out_path: &Path| -> Command {
            let mut cmd = match timeout_bin {
                Some(t) => {
                    let mut c = Command::new(t);
                    c.arg("--signal=INT").arg(&timeout_secs).arg(pw_record);
                    c
                }
                None => Command::new(pw_record),
            };
            cmd.args(["--raw", "--rate", &sr, "--channels", "1", "--format", "f32", "-n", &count]);
            if is_monitor {
                cmd.args(["-P", "{ stream.capture.sink = true }"]);
            }
            cmd.arg(out_path)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            cmd
        };

        let mut ref_child = build_cmd(true, &paths.ref_path).spawn().map_err(|e| {
            IoError::DeviceUnavailable(format!("failed to spawn pw-record monitor: {e}"))
        })?;
        let mut mic_child = build_cmd(false, &paths.mic_path).spawn().map_err(|e| {
            let _ = ref_child.kill();
            let _ = ref_child.wait();
            IoError::DeviceUnavailable(format!("failed to spawn pw-record mic: {e}"))
        })?;

        let ref_status = ref_child.wait()?;
        let mic_status = mic_child.wait()?;
        if !ref_status.success() && !matches!(ref_status.code(), Some(124 | 130)) {
            return Err(IoError::DeviceUnavailable(
                "pw-record failed to capture default sink monitor".to_string(),
            ));
        }
        if !mic_status.success() && !matches!(mic_status.code(), Some(124 | 130)) {
            return Err(IoError::DeviceUnavailable(
                "pw-record failed to capture default microphone".to_string(),
            ));
        }

        let mut ref_samples = read_raw_f32le(&paths.ref_path, target_samples)?;
        let mut mic_samples = read_raw_f32le(&paths.mic_path, target_samples)?;
        if ref_samples.is_empty() || mic_samples.is_empty() {
            return Err(IoError::DeviceUnavailable(
                "pw-record returned empty monitor or mic stream (no active PipeWire sink/source)"
                    .to_string(),
            ));
        }
        let n = ref_samples.len().min(mic_samples.len());
        ref_samples.truncate(n);
        mic_samples.truncate(n);
        Ok((ref_samples, mic_samples))
    }

    fn capture_with_parec(
        parec: &Path,
        timeout_bin: &Path,
        duration_s: f32,
        sample_rate: u32,
        target_samples: usize,
        paths: &TempPair,
    ) -> Result<(Vec<f64>, Vec<f64>), IoError> {
        let dur_arg = format!("{duration_s:.2}s");
        let rate_arg = format!("--rate={sample_rate}");

        let ref_file = File::create(&paths.ref_path)?;
        let mic_file = File::create(&paths.mic_path)?;

        let mut ref_child = Command::new(timeout_bin)
            .args([
                "--signal=INT",
                &dur_arg,
            ])
            .arg(parec)
            .args([
                "--device=@DEFAULT_MONITOR@",
                &rate_arg,
                "--channels=1",
                "--format=float32le",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::from(ref_file))
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| IoError::DeviceUnavailable(format!("failed to spawn parec monitor: {e}")))?;

        let mut mic_child = Command::new(timeout_bin)
            .args([
                "--signal=INT",
                &dur_arg,
            ])
            .arg(parec)
            .args([
                "--device=@DEFAULT_SOURCE@",
                &rate_arg,
                "--channels=1",
                "--format=float32le",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::from(mic_file))
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| {
                let _ = ref_child.kill();
                let _ = ref_child.wait();
                IoError::DeviceUnavailable(format!("failed to spawn parec mic: {e}"))
            })?;

        let _ = ref_child.wait()?;
        let _ = mic_child.wait()?;

        let mut ref_samples = read_raw_f32le(&paths.ref_path, target_samples)?;
        let mut mic_samples = read_raw_f32le(&paths.mic_path, target_samples)?;
        if ref_samples.is_empty() || mic_samples.is_empty() {
            return Err(IoError::DeviceUnavailable(
                "parec returned empty monitor or mic stream (no active sink monitor)".to_string(),
            ));
        }
        let n = ref_samples.len().min(mic_samples.len());
        ref_samples.truncate(n);
        mic_samples.truncate(n);
        Ok((ref_samples, mic_samples))
    }

    pub fn capture_pair(duration_s: f32, sample_rate: u32) -> Result<(Vec<f64>, Vec<f64>), IoError> {
        let target_samples = ((duration_s as f64) * (sample_rate as f64)).round().max(1.0) as usize;
        let timeout_bin = find_in_path("timeout");
        let paths = TempPair::new();

        let mut last_err = None;
        if let Some(pw_record) = find_in_path("pw-record") {
            match capture_with_pw_record(
                &pw_record,
                timeout_bin.as_deref(),
                duration_s,
                sample_rate,
                target_samples,
                &paths,
            ) {
                Ok(pair) => return Ok(pair),
                Err(e) => last_err = Some(e),
            }
        }

        if let (Some(parec), Some(timeout)) = (find_in_path("parec"), timeout_bin.as_deref()) {
            match capture_with_parec(&parec, timeout, duration_s, sample_rate, target_samples, &paths)
            {
                Ok(pair) => return Ok(pair),
                Err(e) => last_err = Some(e),
            }
        }

        Err(last_err.unwrap_or_else(|| {
            IoError::DeviceUnavailable(
                "neither pw-record nor parec (with timeout) is available for PipeWire monitor capture"
                    .to_string(),
            )
        }))
    }
}

/// Capture a synchronized reference (default sink monitor) and microphone pair on Linux
/// via `pw-record` or `parec` for Any-Song Music Tuning.
pub fn capture_pipewire_monitor_pair(
    duration_s: f32,
    sample_rate: u32,
) -> Result<(Vec<f64>, Vec<f64>), IoError> {
    if !duration_s.is_finite() || duration_s <= 0.0 {
        return Err(IoError::InvalidArgument(
            "duration_s must be finite and > 0".to_string(),
        ));
    }
    if sample_rate == 0 {
        return Err(IoError::InvalidArgument(
            "sample_rate must be > 0".to_string(),
        ));
    }

    #[cfg(target_os = "linux")]
    {
        pw_capture::capture_pair(duration_s, sample_rate)
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = (duration_s, sample_rate);
        Err(IoError::DeviceUnavailable(
            "PipeWire monitor capture is only supported on Linux".to_string(),
        ))
    }
}

// ---------------------------------------------------------------------------
// Safe lock-free speaker probe playback (for synchronized phone-mic checks)
// ---------------------------------------------------------------------------

/// Status snapshot returned by [`LiveProbePlayer::start`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeStatus {
    pub playing: bool,
    pub output_device: Option<String>,
    pub sample_rate: u32,
    pub duration_s: f32,
    pub message: String,
}

/// Generate soft, RMS-normalized pink noise using a deterministic xorshift64 PRNG
/// and Paul Kellet's 7-pole pinking filter, with 200 ms raised-cosine fades and hard
/// peak clamp `[-0.35, 0.35]`.
pub fn generate_soft_pink_noise(sample_rate: u32, duration_s: f32, rms_target: f32) -> Vec<f32> {
    if sample_rate == 0 || !duration_s.is_finite() || duration_s <= 0.0 {
        return Vec::new();
    }
    let clamped_dur = duration_s.clamp(0.1, 15.0);
    let n = ((sample_rate as f64) * (clamped_dur as f64)).round().max(1.0) as usize;
    let target = if rms_target.is_finite() {
        rms_target.clamp(0.01, 0.18)
    } else {
        0.08
    };

    // Deterministic xorshift64 white noise source in [-1, 1].
    let mut state: u64 = 0x5EED_C0DE_A54A_19F3;
    let mut b0 = 0.0_f64;
    let mut b1 = 0.0_f64;
    let mut b2 = 0.0_f64;
    let mut b3 = 0.0_f64;
    let mut b4 = 0.0_f64;
    let mut b5 = 0.0_f64;
    let mut b6 = 0.0_f64;

    let mut out = Vec::with_capacity(n);
    let mut sum_sq = 0.0_f64;
    for _ in 0..n {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let white = ((state as f64) / (u64::MAX as f64)) * 2.0 - 1.0;

        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.96900 * b2 + white * 0.1538520;
        b3 = 0.86650 * b3 + white * 0.3104856;
        b4 = 0.55000 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.0168980;
        let pink = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362;
        b6 = white * 0.115926;

        out.push(pink as f32);
        sum_sq += pink * pink;
    }

    let rms = (sum_sq / (n as f64)).sqrt();
    let gain = if rms > 1e-9 { (target as f64) / rms } else { 0.0 };
    let fade_len = (((sample_rate as f64) * 0.2).round() as usize).min(n / 2);

    for (i, s) in out.iter_mut().enumerate() {
        let mut env = 1.0_f64;
        if fade_len > 0 {
            if i < fade_len {
                let x = (i as f64) / (fade_len as f64);
                env = 0.5 * (1.0 - (std::f64::consts::PI * x).cos());
            } else if i >= n - fade_len {
                let rem = n - 1 - i;
                let x = (rem as f64) / (fade_len as f64);
                env = 0.5 * (1.0 - (std::f64::consts::PI * x).cos());
            }
        }
        let val = (*s as f64) * gain * env;
        *s = (val as f32).clamp(-0.35, 0.35);
    }

    out
}

struct ActiveProbe {
    stop_flag: Arc<AtomicBool>,
    playing_flag: Arc<AtomicBool>,
    join_handle: Option<thread::JoinHandle<()>>,
}

/// Cloneable, stoppable lock-free `cpal` output player for soft room-probe playback.
///
/// The real-time audio callback performs zero heap allocations, locks, I/O, or logging.
/// Playback automatically stops on [`LiveProbePlayer::stop`], on drop, or when its hard
/// safety timeout elapses.
#[derive(Clone, Default)]
pub struct LiveProbePlayer {
    active: Arc<std::sync::Mutex<Option<ActiveProbe>>>,
}

impl LiveProbePlayer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_playing(&self) -> bool {
        let guard = match self.active.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        guard
            .as_ref()
            .map(|p| p.playing_flag.load(Ordering::Relaxed))
            .unwrap_or(false)
    }

    pub fn stop(&self) {
        let active = {
            let mut guard = match self.active.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            guard.take()
        };
        if let Some(mut probe) = active {
            probe.stop_flag.store(true, Ordering::Relaxed);
            if let Some(handle) = probe.join_handle.take() {
                let _ = handle.join();
            }
            probe.playing_flag.store(false, Ordering::Relaxed);
        }
    }

    pub fn start(
        &self,
        samples: Vec<f32>,
        sample_rate: u32,
        output_device: Option<&str>,
    ) -> Result<ProbeStatus, IoError> {
        if sample_rate == 0 {
            return Err(IoError::InvalidArgument(
                "sample_rate must be > 0".to_string(),
            ));
        }
        if samples.is_empty() {
            return Err(IoError::InvalidArgument(
                "probe samples must not be empty".to_string(),
            ));
        }

        // Stop any running probe first so two signals never overlap.
        self.stop();

        let host = cpal::default_host();
        let out_iter = host.output_devices().map_err(|e| {
            IoError::DeviceUnavailable(format!("failed to enumerate cpal output devices: {e}"))
        })?;
        let (out_dev, out_name) =
            select_device(out_iter, output_device, host.default_output_device(), "output")?;

        let out_ranges: Vec<SupportedStreamConfigRange> = out_dev
            .supported_output_configs()
            .map(|iter| iter.collect())
            .unwrap_or_default();
        let out_default = out_dev.default_output_config().ok();
        let (out_supported, out_rate) =
            pick_best_f32_config(out_ranges, out_default, sample_rate, "output")?;
        let out_cfg: StreamConfig = out_supported.into();
        let out_channels = out_cfg.channels as usize;
        if out_channels == 0 {
            return Err(IoError::DeviceUnavailable(
                "cpal output config reported zero channels".to_string(),
            ));
        }

        let resampled = resample_linear_f32(&samples, sample_rate, out_rate);
        let duration_s = (resampled.len() as f32) / (out_rate as f32);
        let total_frames = resampled.len();

        let ring_cap = total_frames
            .clamp(4096, (out_rate as usize).saturating_mul(4).max(4096));
        let (mut tx_prod, mut tx_cons) = HeapRb::<f32>::new(ring_cap).split();
        let mut pushed = tx_prod.push_slice(&resampled);

        let stop_flag = Arc::new(AtomicBool::new(false));
        let playing_flag = Arc::new(AtomicBool::new(true));
        let err_flag = Arc::new(AtomicBool::new(false));
        let played_frames = Arc::new(AtomicUsize::new(0));

        let cb_stop = Arc::clone(&stop_flag);
        let cb_played = Arc::clone(&played_frames);
        let cb_err = Arc::clone(&err_flag);

        let out_stream = out_dev
            .build_output_stream(
                &out_cfg,
                move |data: &mut [f32], _| {
                    if cb_stop.load(Ordering::Relaxed) {
                        data.fill(0.0);
                        return;
                    }
                    let mut mono_in = [0.0_f32; RT_BLOCK_FRAMES];
                    let mut mono_out = [0.0_f32; RT_BLOCK_FRAMES];
                    let chunk_len = RT_BLOCK_FRAMES * out_channels;
                    for chunk in data.chunks_mut(chunk_len) {
                        let frames = chunk.len() / out_channels;
                        if frames == 0 {
                            chunk.fill(0.0);
                            continue;
                        }
                        let popped = tx_cons.pop_slice(&mut mono_in[..frames]);
                        if popped < frames {
                            mono_in[popped..frames].fill(0.0);
                        }
                        let mut peak = 0.0_f32;
                        let mut clipped = false;
                        rt_sanitize_clamp_and_meter(
                            &mono_in[..frames],
                            &mut mono_out[..frames],
                            0.35,
                            &mut peak,
                            &mut clipped,
                        );
                        if cb_stop.load(Ordering::Relaxed) {
                            mono_out[..frames].fill(0.0);
                        }
                        for f in 0..frames {
                            let sample = mono_out[f];
                            let base = f * out_channels;
                            for ch in 0..out_channels {
                                chunk[base + ch] = sample;
                            }
                        }
                        let rem_start = frames * out_channels;
                        if rem_start < chunk.len() {
                            chunk[rem_start..].fill(0.0);
                        }
                        cb_played.fetch_add(frames, Ordering::Relaxed);
                    }
                },
                move |_err| {
                    cb_err.store(true, Ordering::Relaxed);
                },
                None,
            )
            .map_err(|e| IoError::DeviceUnavailable(format!("failed to build probe stream: {e}")))?;

        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();
        let w_stop = Arc::clone(&stop_flag);
        let w_playing = Arc::clone(&playing_flag);
        let max_wait = Duration::from_secs_f32(duration_s.min(15.0) + 1.0);

        let stream_send = SendStream(out_stream);
        let join_handle = thread::spawn(move || {
            let stream = stream_send.into_inner();
            if let Err(e) = stream.play() {
                let _ = ready_tx.send(Err(format!("failed to start probe playback: {e}")));
                w_playing.store(false, Ordering::Relaxed);
                return;
            }
            let _ = ready_tx.send(Ok(()));

            let started = Instant::now();
            while !w_stop.load(Ordering::Relaxed)
                && !err_flag.load(Ordering::Relaxed)
                && played_frames.load(Ordering::Relaxed) < total_frames
                && started.elapsed() < max_wait
            {
                if pushed < total_frames {
                    pushed += tx_prod.push_slice(&resampled[pushed..]);
                }
                thread::sleep(Duration::from_millis(10));
            }
            w_stop.store(true, Ordering::Relaxed);
            drop(stream);
            w_playing.store(false, Ordering::Relaxed);
        });

        match ready_rx.recv_timeout(Duration::from_secs(2)) {
            Ok(Ok(())) => {}
            Ok(Err(msg)) => {
                let _ = join_handle.join();
                return Err(IoError::DeviceUnavailable(msg));
            }
            Err(_) => {
                stop_flag.store(true, Ordering::Relaxed);
                let _ = join_handle.join();
                return Err(IoError::DeviceUnavailable(
                    "timed out starting probe playback stream".to_string(),
                ));
            }
        }

        {
            let mut guard = match self.active.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            *guard = Some(ActiveProbe {
                stop_flag,
                playing_flag,
                join_handle: Some(join_handle),
            });
        }

        Ok(ProbeStatus {
            playing: true,
            output_device: Some(out_name.clone()),
            sample_rate: out_rate,
            duration_s,
            message: format!("Playing soft rushing sound on '{out_name}'."),
        })
    }
}

struct SendStream(cpal::Stream);
// SAFETY: cpal::Stream is moved once into a dedicated playback worker thread that owns,
// plays, and drops it exclusively without sharing references across threads.
unsafe impl Send for SendStream {}
impl SendStream {
    fn into_inner(self) -> cpal::Stream {
        self.0
    }
}

impl Drop for LiveProbePlayer {
    fn drop(&mut self) {
        if Arc::strong_count(&self.active) == 1 {
            self.stop();
        }
    }
}
