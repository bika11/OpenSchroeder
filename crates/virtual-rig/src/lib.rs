//! Deterministic virtual acoustic testbench (`MIT OR Apache-2.0`).
//!
//! Clean-room implementation of OpenSchroeder Spec 0007 (`docs/specs/0007-virtual-acoustic-testbench.md`).

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use openschroeder_core::types::{RoomGeometry, Vec3};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::HeapRb;
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned by virtual room loading or processing.
#[derive(Debug, Error)]
pub enum VirtualRigError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("resampler error: {0}")]
    Resampler(String),
}

/// Optional Buzz/Squeak/Rattle (BSR) resonant nonlinear defect configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BsrRattleConfig {
    /// Resonant rattle burst frequency in Hz.
    pub freq_hz: f64,
    /// Delay lag between excitation peak and rattle burst onset in milliseconds.
    pub lag_ms: f64,
    /// Peak burst amplitude multiplier.
    pub amplitude: f64,
}

impl BsrRattleConfig {
    pub fn new(freq_hz: f64, lag_ms: f64) -> Self {
        Self {
            freq_hz,
            lag_ms,
            amplitude: 0.12,
        }
    }
}

/// Virtual microphone frequency-response profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MicProfile {
    /// Flat calibrated measurement microphone (e.g., UMIK-1).
    Flat,
    /// Uncalibrated phone mic with bass high-pass roll-off and mild HF attenuation.
    UncalibratedPhone,
}

/// Full deterministic configuration for [`AcousticPlant`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlantConfig {
    pub sample_rate: u32,
    pub room: RoomGeometry,
    pub speaker_pos: Vec3,
    pub mic_pos: Vec3,
    /// Optional speaker coloration FIR taps. `None` behaves as a flat unity impulse `[1.0]`.
    pub speaker_ir: Option<Vec<f64>>,
    /// Memoryless Hammerstein 2nd-order coefficient (`y = x + a2*x^2 + a3*x^3`).
    pub a2: f64,
    /// Memoryless Hammerstein 3rd-order coefficient (`y = x + a2*x^2 + a3*x^3`).
    pub a3: f64,
    /// Optional BSR cabinet/fixture rattle burst generator.
    pub bsr_rattle: Option<BsrRattleConfig>,
    /// Async ADC/DAC clock drift in ppm (applied via `rubato::SincFixedIn<f64>` when `|drift_ppm| > 0.01`).
    pub drift_ppm: f64,
    /// Seeded ambient HVAC/noise floor RMS amplitude.
    pub ambient_noise_rms: f64,
    /// Closed-loop acoustic feedback gain for howling interlock tests.
    pub feedback_gain: f64,
    /// Virtual microphone profile.
    pub mic_profile: MicProfile,
    /// Hard symmetric ADC clipping rail (`|y| <= clip_rail`).
    pub clip_rail: f64,
    /// Deterministic RNG seed.
    pub rng_seed: u64,
    /// Maximum 3D Image-Source Method reflection order (`0..=4`).
    pub max_image_order: i32,
    /// Equal-power crossfade duration on `move_speaker` in milliseconds.
    pub crossfade_ms: f64,
}

impl Default for PlantConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            room: RoomGeometry::default(),
            speaker_pos: Vec3::new(1.14, 1.15, 1.05),
            mic_pos: Vec3::new(3.22, 2.05, 1.05),
            speaker_ir: None,
            a2: 0.0,
            a3: 0.0,
            bsr_rattle: None,
            drift_ppm: 0.0,
            ambient_noise_rms: 0.0,
            feedback_gain: 0.0,
            mic_profile: MicProfile::Flat,
            clip_rail: 1.0,
            rng_seed: 42,
            max_image_order: 2,
            crossfade_ms: 50.0,
        }
    }
}

impl PlantConfig {
    /// Realistic living-room test preset matching Spec 0007 defaults (`a2=0.05, a3=0.02, +47 ppm`).
    pub fn realistic_default() -> Self {
        Self {
            a2: 0.05,
            a3: 0.02,
            bsr_rattle: Some(BsrRattleConfig::new(68.0, 18.0)),
            drift_ppm: 47.0,
            ambient_noise_rms: 0.001,
            ..Self::default()
        }
    }
}

/// Modal metadata entry inside a Tier-1 room fixture JSON file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoomModeInfo {
    pub freq_hz: f64,
    pub indices: [usize; 3],
    #[serde(rename = "type")]
    pub mode_type: String,
}

/// Schema of `tests/fixtures/tier1_rooms/room_XX.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tier1RoomFixture {
    pub id: String,
    pub slug: String,
    pub category: String,
    pub dimensions_m: [f64; 3],
    pub c0_mps: f64,
    pub rt60_s: f64,
    pub schroeder_hz: f64,
    pub volume_m3: f64,
    pub listening_seat_m: [f64; 3],
    pub speakers_m: BTreeMap<String, [f64; 3]>,
    pub first_modes: Vec<RoomModeInfo>,
}

impl Tier1RoomFixture {
    /// Convert Sabine RT60 into a uniform-absorption [`RoomGeometry`].
    pub fn to_room_geometry(&self) -> RoomGeometry {
        let [lx, ly, lz] = self.dimensions_m;
        let vol = lx * ly * lz;
        let area = 2.0 * (lx * ly + lx * lz + ly * lz);
        let rt60 = self.rt60_s.max(0.08);
        let alpha = (0.161 * vol / (area * rt60)).clamp(0.05, 0.95);
        RoomGeometry {
            lx,
            ly,
            lz,
            alphas: [alpha; 6],
            speed_of_sound: self.c0_mps,
        }
    }

    /// Build a [`PlantConfig`] for the selected speaker channel (defaults to `"L"` or first speaker).
    pub fn to_plant_config(&self, channel: &str, sample_rate: u32) -> PlantConfig {
        let spk = self
            .speakers_m
            .get(channel)
            .or_else(|| self.speakers_m.values().next())
            .copied()
            .unwrap_or([self.dimensions_m[0] * 0.22, self.dimensions_m[1] * 0.28, 1.05]);
        PlantConfig {
            sample_rate,
            room: self.to_room_geometry(),
            speaker_pos: Vec3::new(spk[0], spk[1], spk[2]),
            mic_pos: Vec3::new(
                self.listening_seat_m[0],
                self.listening_seat_m[1],
                self.listening_seat_m[2],
            ),
            ..PlantConfig::default()
        }
    }
}

/// Load and sort all Tier-1 synthetic room JSON fixtures from `dir`.
pub fn load_tier1_rooms(dir: impl AsRef<Path>) -> Result<Vec<Tier1RoomFixture>, VirtualRigError> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir.as_ref())? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("json") {
            paths.push(path);
        }
    }
    paths.sort();

    let mut rooms = Vec::with_capacity(paths.len());
    for path in paths {
        let text = fs::read_to_string(&path)?;
        let room: Tier1RoomFixture = serde_json::from_str(&text)?;
        rooms.push(room);
    }
    Ok(rooms)
}

#[derive(Debug, Clone, Copy)]
struct ImageTap {
    delay_samples: f64,
    gain: f64,
}

#[derive(Debug, Clone, Copy)]
struct BarkEvent {
    start_sample: usize,
    end_sample: usize,
    amplitude: f64,
}

/// Simple second-order Direct Form II transposed biquad filter in `f64`.
#[derive(Debug, Clone, Copy)]
struct BiquadState {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl BiquadState {
    fn bandpass(fs: f64, f0: f64, q: f64) -> Self {
        let fc = f0.clamp(20.0, 0.45 * fs);
        let qv = q.max(0.2);
        let w0 = 2.0 * PI * fc / fs;
        let cos_w = w0.cos();
        let alpha = w0.sin() / (2.0 * qv);
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn highpass(fs: f64, f0: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * f0 / fs;
        let cos_w = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w) * 0.5) / a0,
            b1: (-(1.0 + cos_w)) / a0,
            b2: ((1.0 + cos_w) * 0.5) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn highshelf(fs: f64, f0: f64, gain_db: f64, q: f64) -> Self {
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * f0 / fs;
        let cos_w = w0.cos();
        let sin_w = w0.sin();
        let alpha = sin_w / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha;
        Self {
            b0: (a * ((a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha)) / a0,
            b1: (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w)) / a0,
            b2: (a * ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha)) / a0,
            a1: (2.0 * ((a - 1.0) - (a + 1.0) * cos_w)) / a0,
            a2: ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Deterministic stateful physical room + speaker + drift + mic plant in `f64`.
pub struct AcousticPlant {
    config: PlantConfig,
    speaker_ir: Vec<f64>,
    speaker_buf: Vec<f64>,
    speaker_pos: usize,

    curr_taps: Vec<ImageTap>,
    prev_taps: Vec<ImageTap>,
    crossfade_remaining: usize,
    crossfade_total: usize,

    room_buf: Vec<f64>,
    room_write_idx: usize,

    rattle_trigger_buf: Vec<f64>,
    rattle_write_idx: usize,
    rattle_phase: f64,
    rattle_bp: BiquadState,
    rattle_bp_env: f64,
    rattle_bb_env: f64,
    rattle_active_samples: usize,
    rattle_total_samples: usize,
    rattle_cooldown: usize,

    phone_hp: BiquadState,
    phone_hs: BiquadState,

    last_feedback_sample: f64,
    sample_counter: usize,
    barks: Vec<BarkEvent>,
    rng: StdRng,
}

impl AcousticPlant {
    /// Construct a new deterministic [`AcousticPlant`].
    pub fn new(config: PlantConfig) -> Self {
        let fs = config.sample_rate.max(8_000) as f64;
        let speaker_ir = match &config.speaker_ir {
            Some(ir) if !ir.is_empty() => ir.clone(),
            _ => vec![1.0],
        };
        let curr_taps = build_ism_taps(&config.room, config.speaker_pos, config.mic_pos, config.sample_rate, config.max_image_order);
        let max_delay = curr_taps
            .iter()
            .map(|t| t.delay_samples.ceil() as usize)
            .max()
            .unwrap_or(64);
        let room_buf_len = (max_delay + 16).max(4096).next_power_of_two();
        let crossfade_total = ((config.crossfade_ms.max(1.0) * fs) / 1000.0).round() as usize;

        let rattle_delay_samples = config
            .bsr_rattle
            .map(|r| ((r.lag_ms.max(0.0) * fs) / 1000.0).round() as usize)
            .unwrap_or(0);
        let rattle_buf_len = (rattle_delay_samples + 16).max(256);
        let rattle_freq = config.bsr_rattle.map(|r| r.freq_hz).unwrap_or(68.0);
        let rattle_total_samples = ((0.048 * fs).round() as usize).max(64);

        Self {
            speaker_pos: 0,
            speaker_buf: vec![0.0; speaker_ir.len().max(1)],
            speaker_ir,
            prev_taps: curr_taps.clone(),
            curr_taps,
            crossfade_remaining: 0,
            crossfade_total: crossfade_total.max(1),
            room_buf: vec![0.0; room_buf_len],
            room_write_idx: 0,
            rattle_trigger_buf: vec![0.0; rattle_buf_len],
            rattle_write_idx: 0,
            rattle_phase: 0.0,
            rattle_bp: BiquadState::bandpass(fs, rattle_freq, 4.5),
            rattle_bp_env: 0.0,
            rattle_bb_env: 0.0,
            rattle_active_samples: 0,
            rattle_total_samples,
            rattle_cooldown: 0,
            phone_hp: BiquadState::highpass(fs, 150.0, 0.7071),
            phone_hs: BiquadState::highshelf(fs, 7500.0, -4.5, 0.7071),
            last_feedback_sample: 0.0,
            sample_counter: 0,
            barks: Vec::new(),
            rng: StdRng::seed_from_u64(config.rng_seed),
            config,
        }
    }

    pub fn config(&self) -> &PlantConfig {
        &self.config
    }

    pub fn speaker_position(&self) -> Vec3 {
        self.config.speaker_pos
    }

    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }

    /// Dynamically move the virtual speaker by `(delta_x, delta_y)` with equal-power crossfade.
    pub fn move_speaker(&mut self, delta_x: f64, delta_y: f64) {
        let new_pos = Vec3::new(
            (self.config.speaker_pos.x + delta_x).clamp(0.05, (self.config.room.lx - 0.05).max(0.1)),
            (self.config.speaker_pos.y + delta_y).clamp(0.05, (self.config.room.ly - 0.05).max(0.1)),
            self.config.speaker_pos.z,
        );
        self.set_speaker_position(new_pos);
    }

    /// Move the virtual speaker to an absolute 3D pose with equal-power crossfade.
    pub fn set_speaker_position(&mut self, position: Vec3) {
        self.prev_taps = self.curr_taps.clone();
        self.config.speaker_pos = position;
        self.curr_taps = build_ism_taps(
            &self.config.room,
            self.config.speaker_pos,
            self.config.mic_pos,
            self.config.sample_rate,
            self.config.max_image_order,
        );

        let max_delay = self
            .curr_taps
            .iter()
            .chain(self.prev_taps.iter())
            .map(|t| t.delay_samples.ceil() as usize)
            .max()
            .unwrap_or(64);
        if max_delay + 16 > self.room_buf.len() {
            let new_len = (max_delay + 16).next_power_of_two();
            self.room_buf.resize(new_len, 0.0);
        }

        self.crossfade_remaining = self.crossfade_total;
    }

    /// Schedule a deterministic broadband + formant "barking dog" transient burst.
    pub fn inject_bark(&mut self, at_sample: usize, duration_samples: usize, gain_db: f64) {
        let ref_amp = 0.05_f64.max(self.config.ambient_noise_rms * 5.0);
        let amplitude = (ref_amp * 10.0_f64.powf(gain_db / 20.0)).min(self.config.clip_rail * 0.95);
        self.barks.push(BarkEvent {
            start_sample: at_sample,
            end_sample: at_sample.saturating_add(duration_samples),
            amplitude,
        });
    }

    /// Render the current room RIR into a dense `len`-sample slice for inspection/comparison.
    pub fn current_rir(&self, len: usize) -> Vec<f64> {
        let mut ir = vec![0.0; len];
        for tap in &self.curr_taps {
            let i0 = tap.delay_samples.floor() as usize;
            let frac = tap.delay_samples - i0 as f64;
            if i0 < len {
                ir[i0] += tap.gain * (1.0 - frac);
            }
            if i0 + 1 < len {
                ir[i0 + 1] += tap.gain * frac;
            }
        }
        ir
    }

    /// Reset dynamic filter states and sample counter while keeping config and queued barks cleared.
    pub fn reset(&mut self) {
        self.speaker_buf.fill(0.0);
        self.speaker_pos = 0;
        self.room_buf.fill(0.0);
        self.room_write_idx = 0;
        self.rattle_trigger_buf.fill(0.0);
        self.rattle_write_idx = 0;
        self.rattle_phase = 0.0;
        self.rattle_bp.reset();
        self.rattle_bp_env = 0.0;
        self.rattle_bb_env = 0.0;
        self.rattle_active_samples = 0;
        self.rattle_cooldown = 0;
        self.phone_hp.reset();
        self.phone_hs.reset();
        self.last_feedback_sample = 0.0;
        self.sample_counter = 0;
        self.crossfade_remaining = 0;
        self.barks.clear();
        self.rng = StdRng::seed_from_u64(self.config.rng_seed);
    }

    /// Process a block synchronously without clock-drift resampling (zero allocations).
    pub fn process_block(&mut self, tx: &[f64], rx: &mut [f64]) -> usize {
        let n = tx.len().min(rx.len());
        for i in 0..n {
            rx[i] = self.tick_sample(tx[i]);
        }
        n
    }

    /// Process an entire stimulus faster-than-real-time, applying `rubato::SincFixedIn<f64>`
    /// clock-drift resampling when `config.drift_ppm.abs() > 0.01`.
    pub fn process_accelerated(&mut self, tx: &[f64]) -> Result<Vec<f64>, VirtualRigError> {
        let mut dry_out = Vec::with_capacity(tx.len());
        for &s in tx {
            dry_out.push(self.tick_sample(s));
        }

        if self.config.drift_ppm.abs() <= 0.01 || dry_out.is_empty() {
            return Ok(dry_out);
        }

        apply_sinc_clock_drift(&dry_out, self.config.drift_ppm, self.config.clip_rail)
    }

    #[inline]
    fn tick_sample(&mut self, tx_sample: f64) -> f64 {
        let safe_tx = if tx_sample.is_finite() { tx_sample } else { 0.0 };

        // 1. Acoustic feedback loop (for howling interlock verification).
        let driven = safe_tx + self.config.feedback_gain * self.last_feedback_sample;

        // 2. Virtual speaker FIR coloration.
        let spk_colored = if self.speaker_ir.len() == 1 {
            driven * self.speaker_ir[0]
        } else {
            self.speaker_buf[self.speaker_pos] = driven;
            let len = self.speaker_buf.len();
            let mut acc = 0.0;
            for (k, &h) in self.speaker_ir.iter().enumerate() {
                let idx = (self.speaker_pos + len - k) % len;
                acc += h * self.speaker_buf[idx];
            }
            self.speaker_pos = (self.speaker_pos + 1) % len;
            acc
        };

        // 3. Memoryless Hammerstein nonlinearity: y = x + a2*x^2 + a3*x^3.
        let x2 = spk_colored * spk_colored;
        let x3 = x2 * spk_colored;
        let nonlinear = spk_colored + self.config.a2 * x2 + self.config.a3 * x3;

        // 4. Optional BSR resonant contact-chatter rattle burst delayed by lag_ms.
        let rattle = if let Some(r) = self.config.bsr_rattle {
            let fs = self.config.sample_rate.max(8_000) as f64;
            let lag_samples = ((r.lag_ms.max(0.0) * fs) / 1000.0)
                .round()
                .min((self.rattle_trigger_buf.len() - 1) as f64) as usize;
            let buf_len = self.rattle_trigger_buf.len();
            let read_idx = (self.rattle_write_idx + buf_len - lag_samples) % buf_len;
            let trig_sig = self.rattle_trigger_buf[read_idx];
            self.rattle_trigger_buf[self.rattle_write_idx] = spk_colored;
            self.rattle_write_idx = (self.rattle_write_idx + 1) % buf_len;

            // Bandpass resonator tuned at r.freq_hz detects excitation near the rattle mode.
            let bp = self.rattle_bp.tick(trig_sig).abs();
            let bb = trig_sig.abs();
            let prev_bb_env = self.rattle_bb_env;
            let att = 1.0 - (-1.0 / (0.004 * fs)).exp();
            let rel = 1.0 - (-1.0 / (0.020 * fs)).exp();
            self.rattle_bp_env +=
                (if bp > self.rattle_bp_env { att } else { rel }) * (bp - self.rattle_bp_env);
            let att_bb = 1.0 - (-1.0 / (0.015 * fs)).exp();
            self.rattle_bb_env +=
                (if bb > self.rattle_bb_env { att_bb } else { rel }) * (bb - self.rattle_bb_env);

            if self.rattle_cooldown > 0 {
                self.rattle_cooldown -= 1;
            }
            let res_hit =
                self.rattle_bb_env > 0.08 && self.rattle_bp_env > 0.52 * self.rattle_bb_env;
            let imp_hit = prev_bb_env < 0.08 && bb > 0.35;
            if self.rattle_cooldown == 0 && (res_hit || imp_hit) {
                self.rattle_active_samples = self.rattle_total_samples;
                self.rattle_phase = 0.0;
                self.rattle_cooldown = (0.250 * fs).round() as usize;
            }

            if self.rattle_active_samples > 0 {
                let elapsed = (self.rattle_total_samples - self.rattle_active_samples) as f64;
                let total = self.rattle_total_samples.max(1) as f64;
                let burst_win = (PI * elapsed / total).sin().powf(0.35);
                self.rattle_active_samples -= 1;

                // Sharp periodic contact impulses spaced strictly at 1 / r.freq_hz
                // modulating high-order harmonics (14..=24) that pass Klippel/Seidel HPF.
                let cyc = (self.rattle_phase / (2.0 * PI)).rem_euclid(1.0);
                let sigma = (0.00075 * r.freq_hz).clamp(0.025, 0.10);
                let d = (cyc - 0.5) / sigma;
                let pulse = (-0.5 * d * d).exp();
                let mut carrier = 0.0_f64;
                for k in 14_u32..=24 {
                    carrier += (k as f64 * (self.rattle_phase - PI)).cos();
                }
                carrier /= 11.0;

                self.rattle_phase += 2.0 * PI * r.freq_hz / fs;
                if self.rattle_phase > 2.0 * PI {
                    self.rattle_phase -= 2.0 * PI;
                }
                r.amplitude * 1.4 * burst_win * pulse * carrier
            } else {
                0.0
            }
        } else {
            0.0
        };

        // 5. Virtual room ISM delay line with optional 50 ms equal-power crossfade.
        let room_in = nonlinear + rattle;
        let mask = self.room_buf.len() - 1;
        self.room_buf[self.room_write_idx] = room_in;

        let mut room_out = eval_taps(&self.room_buf, self.room_write_idx, mask, &self.curr_taps);
        if self.crossfade_remaining > 0 {
            let prev_out = eval_taps(&self.room_buf, self.room_write_idx, mask, &self.prev_taps);
            let progress = 1.0 - (self.crossfade_remaining as f64 / self.crossfade_total as f64);
            let theta = 0.5 * PI * progress;
            room_out = prev_out * theta.cos() + room_out * theta.sin();
            self.crossfade_remaining -= 1;
        }
        self.room_write_idx = (self.room_write_idx + 1) & mask;

        // 6. Seeded ambient noise + injectable dog-bark transient.
        let mut ambient = 0.0;
        if self.config.ambient_noise_rms > 0.0 {
            let u: f64 = self.rng.gen_range(-1.0..1.0);
            ambient += u * self.config.ambient_noise_rms * 3.0_f64.sqrt();
        }
        let sample_idx = self.sample_counter;
        self.sample_counter += 1;
        for bark in &self.barks {
            if sample_idx >= bark.start_sample && sample_idx < bark.end_sample {
                let rel = (sample_idx - bark.start_sample) as f64;
                let dur = (bark.end_sample - bark.start_sample).max(1) as f64;
                let env = (PI * rel / dur).sin();
                let fs = self.config.sample_rate.max(8_000) as f64;
                let bark_tone = 0.65 * (2.0 * PI * 620.0 * rel / fs).sin()
                    + 0.35 * self.rng.gen_range(-1.0..1.0);
                ambient += bark.amplitude * env * bark_tone;
            }
        }

        // 7. Virtual microphone profile + hard rail clip.
        let combined = room_out + ambient;
        let mic_out = match self.config.mic_profile {
            MicProfile::Flat => combined,
            MicProfile::UncalibratedPhone => self.phone_hs.tick(self.phone_hp.tick(combined)),
        };
        let rail = self.config.clip_rail.abs().max(1e-6);
        let clipped = if mic_out.is_nan() {
            0.0
        } else {
            mic_out.clamp(-rail, rail)
        };
        self.last_feedback_sample = clipped;
        clipped
    }
}

#[inline]
fn eval_taps(buf: &[f64], write_idx: usize, mask: usize, taps: &[ImageTap]) -> f64 {
    let mut sum = 0.0;
    for tap in taps {
        let d0 = tap.delay_samples.floor() as usize;
        let frac = tap.delay_samples - d0 as f64;
        let i0 = write_idx.wrapping_sub(d0) & mask;
        let i1 = write_idx.wrapping_sub(d0 + 1) & mask;
        sum += tap.gain * (buf[i0] * (1.0 - frac) + buf[i1] * frac);
    }
    sum
}

/// Generate Allen & Berkley 3D image-source taps normalized so direct path has gain `1.0`.
fn build_ism_taps(
    room: &RoomGeometry,
    src: Vec3,
    mic: Vec3,
    sample_rate: u32,
    max_order: i32,
) -> Vec<ImageTap> {
    let fs = sample_rate as f64;
    let c = room.speed_of_sound.max(200.0);
    let r = [
        (1.0 - room.alphas[0].clamp(0.0, 0.999)).sqrt(),
        (1.0 - room.alphas[1].clamp(0.0, 0.999)).sqrt(),
        (1.0 - room.alphas[2].clamp(0.0, 0.999)).sqrt(),
        (1.0 - room.alphas[3].clamp(0.0, 0.999)).sqrt(),
        (1.0 - room.alphas[4].clamp(0.0, 0.999)).sqrt(),
        (1.0 - room.alphas[5].clamp(0.0, 0.999)).sqrt(),
    ];

    let direct_dist = src.dist(&mic).max(0.1);
    let order = max_order.clamp(0, 4);
    let mut taps = Vec::new();

    for nx in -order..=order {
        let (x_img, rx0_cnt, rx1_cnt) = image_coord_1d(src.x, room.lx, nx);
        for ny in -order..=order {
            let (y_img, ry0_cnt, ry1_cnt) = image_coord_1d(src.y, room.ly, ny);
            for nz in -order..=order {
                let (z_img, rz0_cnt, rz1_cnt) = image_coord_1d(src.z, room.lz, nz);
                let dist = Vec3::new(x_img, y_img, z_img).dist(&mic).max(0.1);
                let refl = r[0].powi(rx0_cnt)
                    * r[1].powi(rx1_cnt)
                    * r[2].powi(ry0_cnt)
                    * r[3].powi(ry1_cnt)
                    * r[4].powi(rz0_cnt)
                    * r[5].powi(rz1_cnt);
                let gain = refl * (direct_dist / dist);
                if gain.abs() >= 1e-4 {
                    taps.push(ImageTap {
                        delay_samples: (dist / c) * fs,
                        gain,
                    });
                }
            }
        }
    }

    taps.sort_by(|a, b| a.delay_samples.partial_cmp(&b.delay_samples).unwrap());
    taps
}

/// 1D image coordinate and wall-bounce counts for `x=0` and `x=len`.
fn image_coord_1d(pos: f64, len: f64, n: i32) -> (f64, i32, i32) {
    if n == 0 {
        return (pos, 0, 0);
    }
    let abs_n = n.abs();
    let img = if n.rem_euclid(2) == 0 {
        n as f64 * len + pos
    } else {
        (n + 1) as f64 * len - pos
    };
    let bounces_low = if n < 0 { (abs_n + 1) / 2 } else { abs_n / 2 };
    let bounces_high = if n > 0 { (abs_n + 1) / 2 } else { abs_n / 2 };
    (img, bounces_low, bounces_high)
}

/// Apply async ADC/DAC clock drift using `rubato::SincFixedIn<f64>`.
///
/// Positive `drift_ppm` means the capture clock runs faster than playback, producing
/// `len * (1 + drift_ppm * 1e-6)` samples.
pub fn apply_sinc_clock_drift(
    input: &[f64],
    drift_ppm: f64,
    clip_rail: f64,
) -> Result<Vec<f64>, VirtualRigError> {
    let ratio = 1.0 + drift_ppm * 1e-6;
    if !(0.5..=2.0).contains(&ratio) {
        return Err(VirtualRigError::InvalidConfig(format!(
            "drift_ppm out of valid range: {drift_ppm}"
        )));
    }
    let chunk_size = 1024_usize.min(input.len().max(64));
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Cubic,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };

    let mut resampler = SincFixedIn::<f64>::new(ratio, 1.05, params, chunk_size, 1)
        .map_err(|e| VirtualRigError::Resampler(e.to_string()))?;

    let delay = resampler.output_delay();
    let expected_len = ((input.len() as f64) * ratio).round() as usize;
    let pad_tail = delay + chunk_size * 2;
    let mut padded = Vec::with_capacity(input.len() + pad_tail);
    padded.extend_from_slice(input);
    padded.resize(input.len() + pad_tail, 0.0);

    let mut out = Vec::with_capacity(expected_len + delay + chunk_size);
    let mut idx = 0;
    while idx + chunk_size <= padded.len() {
        let wave_in = [&padded[idx..idx + chunk_size]];
        let waves_out = resampler
            .process(&wave_in, None)
            .map_err(|e| VirtualRigError::Resampler(e.to_string()))?;
        out.extend_from_slice(&waves_out[0]);
        idx += chunk_size;
    }

    let start = delay.min(out.len());
    let end = (start + expected_len).min(out.len());
    let rail = clip_rail.abs().max(1e-6);
    Ok(out[start..end]
        .iter()
        .map(|&s| if s.is_nan() { 0.0 } else { s.clamp(-rail, rail) })
        .collect())
}

/// Lock-free SPSC `ringbuf`-backed virtual audio session for paced UI demos and tests.
pub struct VirtualAudioSession {
    plant: AcousticPlant,
    tx_prod: ringbuf::HeapProd<f32>,
    tx_cons: ringbuf::HeapCons<f32>,
    rx_prod: ringbuf::HeapProd<f32>,
    rx_cons: ringbuf::HeapCons<f32>,
    quantum_frames: usize,
    tx_scratch: Vec<f64>,
    rx_scratch: Vec<f64>,
}

impl VirtualAudioSession {
    /// Create a new virtual audio session with lock-free `ringbuf` queues.
    pub fn new(config: PlantConfig, quantum_frames: usize, queue_capacity: usize) -> Self {
        let cap = queue_capacity.max(quantum_frames * 4).max(1024);
        let (tx_prod, tx_cons) = HeapRb::<f32>::new(cap).split();
        let (rx_prod, rx_cons) = HeapRb::<f32>::new(cap).split();
        let q = quantum_frames.max(1);
        Self {
            plant: AcousticPlant::new(config),
            tx_prod,
            tx_cons,
            rx_prod,
            rx_cons,
            quantum_frames: q,
            tx_scratch: vec![0.0; q],
            rx_scratch: vec![0.0; q],
        }
    }

    pub fn quantum_frames(&self) -> usize {
        self.quantum_frames
    }

    pub fn sample_rate(&self) -> u32 {
        self.plant.sample_rate()
    }

    pub fn plant(&self) -> &AcousticPlant {
        &self.plant
    }

    pub fn plant_mut(&mut self) -> &mut AcousticPlant {
        &mut self.plant
    }

    /// Push playback frames into the lock-free TX ring buffer.
    pub fn push_tx(&mut self, samples: &[f32]) -> usize {
        self.tx_prod.push_slice(samples)
    }

    /// Pop captured microphone frames from the lock-free RX ring buffer.
    pub fn pop_rx(&mut self, out: &mut [f32]) -> usize {
        self.rx_cons.pop_slice(out)
    }

    /// Return the number of captured frames currently available in RX.
    pub fn rx_available(&self) -> usize {
        self.rx_cons.occupied_len()
    }

    /// Process exactly one audio quantum (`quantum_frames`), pulling silence on TX underrun.
    pub fn step_quantum(&mut self) -> usize {
        let q = self.quantum_frames;
        for i in 0..q {
            self.tx_scratch[i] = self.tx_cons.try_pop().unwrap_or(0.0) as f64;
        }
        let processed = self.plant.process_block(&self.tx_scratch[..q], &mut self.rx_scratch[..q]);
        let mut pushed = 0;
        for i in 0..processed {
            if self.rx_prod.try_push(self.rx_scratch[i] as f32).is_ok() {
                pushed += 1;
            } else {
                break;
            }
        }
        pushed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn tier1_rooms_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tier1_rooms")
    }

    fn rms(xs: &[f64]) -> f64 {
        if xs.is_empty() {
            return 0.0;
        }
        (xs.iter().map(|x| x * x).sum::<f64>() / xs.len() as f64).sqrt()
    }

    #[test]
    fn loads_all_24_tier1_rooms() {
        let rooms = load_tier1_rooms(tier1_rooms_dir()).expect("tier1_rooms must load");
        assert_eq!(rooms.len(), 24);
        assert_eq!(rooms[0].id, "room_00");
        assert_eq!(rooms[0].dimensions_m, [5.2, 4.1, 2.7]);
        let geom = rooms[0].to_room_geometry();
        assert!((geom.volume_m3() - 57.564).abs() < 1e-6);
        assert!(geom.alphas.iter().all(|&a| (0.05..=0.95).contains(&a)));

        let cfg = rooms[0].to_plant_config("L", 48_000);
        let mut plant = AcousticPlant::new(cfg);
        let out = plant.process_accelerated(&[1.0; 256]).unwrap();
        assert_eq!(out.len(), 256);
    }

    #[test]
    fn deterministic_and_clips_nan_inf() {
        let cfg = PlantConfig {
            ambient_noise_rms: 0.002,
            clip_rail: 0.75,
            ..PlantConfig::default()
        };
        let mut tx = vec![0.0; 2048];
        tx[100] = 5.0;
        tx[200] = f64::NAN;
        tx[201] = f64::INFINITY;
        tx[202] = f64::NEG_INFINITY;

        let mut p1 = AcousticPlant::new(cfg.clone());
        let mut p2 = AcousticPlant::new(cfg);
        let y1 = p1.process_accelerated(&tx).unwrap();
        let y2 = p2.process_accelerated(&tx).unwrap();
        assert_eq!(y1, y2, "plant must be bit-exact deterministic for same seed");
        assert!(y1.iter().all(|&s| s.is_finite() && s.abs() <= 0.75));
    }

    #[test]
    fn hammerstein_generates_2nd_and_3rd_harmonics() {
        let sr = 48_000_u32;
        let n = 48_000_usize;
        let f0 = 200.0;
        let tx: Vec<f64> = (0..n)
            .map(|i| 0.4 * (2.0 * PI * f0 * i as f64 / sr as f64).sin())
            .collect();

        let cfg = PlantConfig {
            sample_rate: sr,
            a2: 0.05,
            a3: 0.02,
            max_image_order: 0, // isolate speaker nonlinearity
            ..PlantConfig::default()
        };
        let mut plant = AcousticPlant::new(cfg);
        let y = plant.process_accelerated(&tx).unwrap();

        let dft_mag = |freq_hz: f64| -> f64 {
            let start = 4_800;
            let len = y.len() - start;
            let mut re = 0.0;
            let mut im = 0.0;
            for (k, &s) in y[start..].iter().enumerate() {
                let ang = 2.0 * PI * freq_hz * k as f64 / sr as f64;
                re += s * ang.cos();
                im -= s * ang.sin();
            }
            (re * re + im * im).sqrt() / len as f64
        };

        let h1 = dft_mag(200.0);
        let h2 = dft_mag(400.0);
        let h3 = dft_mag(600.0);
        // 500 Hz is an exact integer cycle bin over 0.9 s (450 cycles), avoiding spectral leakage.
        let noise_bin = dft_mag(500.0);
        assert!(
            h2 > noise_bin * 100.0,
            "2nd harmonic missing: h2={h2}, floor={noise_bin}"
        );
        assert!(
            h3 > noise_bin * 100.0,
            "3rd harmonic missing: h3={h3}, floor={noise_bin}"
        );
        assert!(h1 > h2 && h2 > h3);
    }

    #[test]
    fn bsr_rattle_triggers_delayed_burst() {
        let sr = 48_000_u32;
        let n = 4800_usize; // 100 ms
        let mut tx = vec![0.0; n];
        // Short strong tone burst at t=0..2ms
        for (i, s) in tx.iter_mut().take(96).enumerate() {
            *s = 0.6 * (2.0 * PI * 100.0 * i as f64 / sr as f64).sin();
        }
        let cfg = PlantConfig {
            sample_rate: sr,
            max_image_order: 0,
            bsr_rattle: Some(BsrRattleConfig {
                freq_hz: 68.0,
                lag_ms: 18.0,
                amplitude: 0.25,
            }),
            ..PlantConfig::default()
        };
        let mut plant = AcousticPlant::new(cfg);
        let y = plant.process_accelerated(&tx).unwrap();
        // Direct arrival (~2.27 m / 343 m/s = 6.6 ms = ~317 samples, duration 2 ms -> ends ~413).
        // Quiet window is 12..18 ms (576..864), cleanly after direct pulse and before 6.6+18=24.6 ms rattle.
        let early_quiet = rms(&y[576..864]);
        let delayed_rattle = rms(&y[1200..2200]); // 25..46 ms (during delayed rattle burst)
        assert!(
            delayed_rattle > early_quiet * 5.0 + 1e-3,
            "expected delayed BSR rattle energy after 18 ms: quiet={early_quiet}, rattle={delayed_rattle}"
        );
    }

    #[test]
    fn clock_drift_uses_rubato_sinc_and_bypasses_when_tiny() {
        let sr = 48_000_u32;
        let tx: Vec<f64> = (0..sr as usize)
            .map(|i| 0.3 * (2.0 * PI * 1000.0 * i as f64 / sr as f64).sin())
            .collect();

        // Bypass when |drift_ppm| <= 0.01
        let mut plant_zero = AcousticPlant::new(PlantConfig {
            sample_rate: sr,
            drift_ppm: 0.005,
            max_image_order: 0,
            ..PlantConfig::default()
        });
        let y_zero = plant_zero.process_accelerated(&tx).unwrap();
        assert_eq!(y_zero.len(), tx.len());

        // Active rubato SincFixedIn resampling when |drift_ppm| > 0.01
        let mut plant_drift = AcousticPlant::new(PlantConfig {
            sample_rate: sr,
            drift_ppm: 47.0,
            max_image_order: 0,
            ..PlantConfig::default()
        });
        let y_drift = plant_drift.process_accelerated(&tx).unwrap();
        let expected = (tx.len() as f64 * (1.0 + 47.0e-6)).round() as isize;
        let diff = (y_drift.len() as isize - expected).abs();
        assert!(
            diff <= 1,
            "expected ~{expected} samples for +47 ppm drift over 1s, got {}",
            y_drift.len()
        );
    }

    #[test]
    fn move_speaker_crossfades_and_updates_rir() {
        let mut plant = AcousticPlant::new(PlantConfig {
            max_image_order: 2,
            crossfade_ms: 50.0,
            ..PlantConfig::default()
        });
        let rir_before = plant.current_rir(1024);
        let before_pos = plant.speaker_position();

        let tx = vec![0.1; 4096];
        let mut part1 = vec![0.0; 2048];
        plant.process_block(&tx[..2048], &mut part1);

        plant.move_speaker(0.45, -0.25);
        let after_pos = plant.speaker_position();
        assert!((after_pos.x - before_pos.x - 0.45).abs() < 1e-9);
        assert!((after_pos.y - before_pos.y + 0.25).abs() < 1e-9);

        let rir_after = plant.current_rir(1024);
        let delta: f64 = rir_before
            .iter()
            .zip(rir_after.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(delta > 0.01, "moving speaker must change RIR");

        let mut part2 = vec![0.0; 2048];
        plant.process_block(&tx[2048..], &mut part2);
        assert!(part2.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn inject_bark_adds_loud_50ms_transient() {
        let sr = 48_000_u32;
        let mut plant = AcousticPlant::new(PlantConfig {
            sample_rate: sr,
            ambient_noise_rms: 0.001,
            max_image_order: 0,
            ..PlantConfig::default()
        });
        plant.inject_bark(4800, 2400, 20.0); // 50 ms at +20 dB
        let tx = vec![0.0; 12_000];
        let y = plant.process_accelerated(&tx).unwrap();
        let baseline = rms(&y[0..4000]);
        let bark_rms = rms(&y[4800..7200]);
        let delta_db = 20.0 * (bark_rms / baseline.max(1e-9)).log10();
        assert!(
            delta_db > 20.0,
            "bark delta {delta_db:.2} dB must exceed +20 dB"
        );
    }

    #[test]
    fn phone_mic_rolls_off_bass_vs_flat() {
        let sr = 48_000_u32;
        let low_tx: Vec<f64> = (0..12_000)
            .map(|i| 0.3 * (2.0 * PI * 50.0 * i as f64 / sr as f64).sin())
            .collect();
        let mut flat = AcousticPlant::new(PlantConfig {
            sample_rate: sr,
            mic_profile: MicProfile::Flat,
            max_image_order: 0,
            ..PlantConfig::default()
        });
        let mut phone = AcousticPlant::new(PlantConfig {
            sample_rate: sr,
            mic_profile: MicProfile::UncalibratedPhone,
            max_image_order: 0,
            ..PlantConfig::default()
        });
        let y_flat = flat.process_accelerated(&low_tx).unwrap();
        let y_phone = phone.process_accelerated(&low_tx).unwrap();
        assert!(
            rms(&y_phone[6000..]) < rms(&y_flat[6000..]) * 0.4,
            "uncalibrated phone must significantly attenuate 50 Hz"
        );
    }

    #[test]
    fn feedback_gain_causes_rapid_growth() {
        let mut plant = AcousticPlant::new(PlantConfig {
            feedback_gain: 1.5,
            ambient_noise_rms: 0.01,
            max_image_order: 0,
            ..PlantConfig::default()
        });
        // Speaker-mic round-trip delay is ~317 samples (~6.6 ms), so run 4096 samples (~12 round-trips).
        let y = plant.process_accelerated(&vec![0.0; 4096]).unwrap();
        assert!(
            rms(&y[3500..4096]) > 0.5,
            "expected runaway feedback energy, got rms={}",
            rms(&y[3500..4096])
        );
    }

    #[test]
    fn virtual_audio_session_ringbuf_roundtrip_and_speed() {
        let mut session = VirtualAudioSession::new(PlantConfig::default(), 256, 2048);
        let impulse: Vec<f32> = (0..512).map(|i| if i == 0 { 0.8 } else { 0.0 }).collect();
        assert_eq!(session.push_tx(&impulse), 512);
        assert_eq!(session.step_quantum(), 256);
        assert_eq!(session.step_quantum(), 256);
        assert_eq!(session.rx_available(), 512);
        let mut rx = vec![0.0_f32; 512];
        assert_eq!(session.pop_rx(&mut rx), 512);
        assert!(rx.iter().any(|&s| s.abs() > 0.1));

        // Accelerated throughput smoke check (0.5 s audio should run far faster than RT).
        let mut plant = AcousticPlant::new(PlantConfig::default());
        let start = Instant::now();
        let _ = plant.process_accelerated(&vec![0.05; 24_000]).unwrap();
        let elapsed = start.elapsed();
        assert!(
            elapsed.as_secs_f64() < 0.5,
            "accelerated simulation must run faster than RT (took {elapsed:?})"
        );
    }
}
