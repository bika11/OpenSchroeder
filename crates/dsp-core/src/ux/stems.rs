//! Copyright-free, deterministic, LUFS-matched psychoacoustic musical audition stems
//! and WAV PCM-16 encoder for OpenSchroeder Magic Mode & Taste Wizard.

use crate::convolver::BiquadCascadeF64;
use crate::drc::rbj_biquad_coeffs;
use crate::preference::{measure_lufs_ebur128, TasteParams};
use crate::types::{BiquadBand, BiquadKind, SosCoeffs};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Maximum peak amplitude allowed for freshly synthesized audition stems.
pub const MAX_STEM_PEAK: f64 = 0.70;
/// Hard safety ceiling applied during loudness-matched playback rendering.
const MAX_RENDER_PEAK: f64 = 0.98;
/// Target tolerance for LUFS matching between `before` and `after` stems.
const LUFS_TOLERANCE: f64 = 0.05;

/// Four copyright-free, deterministic stereo audition stems for listening tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuditionStem {
    /// Warm 12-note upright double-bass staircase (`41.2 Hz E1` → `164.8 Hz E3`).
    WalkingBass,
    /// Warm centered formant-shaped vibrato phrase (`180–3500 Hz`, strictly `L = R`).
    CenterVocal,
    /// Filtered-noise multi-tap studio handclaps + wood rimshots spaced `1.2 s` apart.
    CrispClaps,
    /// LEDR-inspired stereo pinna-cue shaker/woodblock arcing Up (L/R) and Over (L→R).
    StageArc,
}

impl AuditionStem {
    /// All four canonical audition stems in recommended listening order.
    pub const ALL: [Self; 4] = [
        Self::WalkingBass,
        Self::CenterVocal,
        Self::CrispClaps,
        Self::StageArc,
    ];

    /// Parse a stem identifier slug (case-insensitive, accepts `_` or `-`).
    pub fn from_slug(slug: &str) -> Option<Self> {
        let norm = slug.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "walking_bass" | "bass" => Some(Self::WalkingBass),
            "center_vocal" | "vocal" => Some(Self::CenterVocal),
            "crisp_claps" | "claps" => Some(Self::CrispClaps),
            "stage_arc" | "stage" | "ledr" => Some(Self::StageArc),
            _ => None,
        }
    }

    /// Canonical snake_case slug.
    pub fn slug(&self) -> &'static str {
        match self {
            Self::WalkingBass => "walking_bass",
            Self::CenterVocal => "center_vocal",
            Self::CrispClaps => "crisp_claps",
            Self::StageArc => "stage_arc",
        }
    }

    /// Plain-language display name (zero banned Magic Mode jargon).
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::WalkingBass => "Walking Bass",
            Self::CenterVocal => "Center Vocal",
            Self::CrispClaps => "Crisp Claps",
            Self::StageArc => "Stage Arc",
        }
    }

    /// Plain-language description explaining what to listen for.
    pub fn description(&self) -> &'static str {
        match self {
            Self::WalkingBass => {
                "Warm plucked upright bass climbing smoothly so boomy or missing notes jump right out."
            }
            Self::CenterVocal => {
                "Centered vocal-style phrase for checking singer focus and lower-voice warmth."
            }
            Self::CrispClaps => {
                "Studio handclaps and wood rimshots spaced apart to reveal room slap and flutter."
            }
            Self::StageArc => {
                "Airy shaker and woodblock cues sweeping up above each speaker and overhead from left to right."
            }
        }
    }
}

/// Deterministic xorshift64 PRNG returning values in `[-1.0, 1.0)`.
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.max(1),
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    #[inline]
    fn next_bipolar(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1_u64 << 53) as f64);
        2.0 * u - 1.0
    }
}

/// Simple DF2T biquad state for synthesis shaping (bandpass / resonant formant filters).
#[derive(Clone, Copy)]
struct SynthBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    s1: f64,
    s2: f64,
}

impl SynthBiquad {
    fn bandpass(fs: f64, f0: f64, q: f64) -> Self {
        let fc = f0.clamp(20.0, 0.45 * fs);
        let qv = q.max(0.2);
        let w0 = 2.0 * PI * fc / fs;
        let alpha = w0.sin() / (2.0 * qv);
        let cos_w0 = w0.cos();
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            s1: 0.0,
            s2: 0.0,
        }
    }

    fn notch(fs: f64, f0: f64, q: f64) -> Self {
        let fc = f0.clamp(20.0, 0.45 * fs);
        let qv = q.max(0.2);
        let w0 = 2.0 * PI * fc / fs;
        let alpha = w0.sin() / (2.0 * qv);
        let cos_w0 = w0.cos();
        let a0 = 1.0 + alpha;
        Self {
            b0: 1.0 / a0,
            b1: (-2.0 * cos_w0) / a0,
            b2: 1.0 / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            s1: 0.0,
            s2: 0.0,
        }
    }

    fn set_bandpass(&mut self, fs: f64, f0: f64, q: f64) {
        let next = Self::bandpass(fs, f0, q);
        self.b0 = next.b0;
        self.b1 = next.b1;
        self.b2 = next.b2;
        self.a1 = next.a1;
        self.a2 = next.a2;
    }

    fn set_notch(&mut self, fs: f64, f0: f64, q: f64) {
        let next = Self::notch(fs, f0, q);
        self.b0 = next.b0;
        self.b1 = next.b1;
        self.b2 = next.b2;
        self.a1 = next.a1;
        self.a2 = next.a2;
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.s1;
        self.s1 = self.b1 * x - self.a1 * y + self.s2;
        self.s2 = self.b2 * x - self.a2 * y;
        y
    }
}

fn peak_stereo(left: &[f64], right: &[f64]) -> f64 {
    let mut p = 0.0_f64;
    for (&l, &r) in left.iter().zip(right.iter()) {
        p = p.max(l.abs()).max(r.abs());
    }
    p
}

fn scale_stereo(left: &mut [f64], right: &mut [f64], gain: f64) {
    for l in left.iter_mut() {
        *l *= gain;
    }
    for r in right.iter_mut() {
        *r *= gain;
    }
}

fn apply_loop_fades(left: &mut [f64], right: &mut [f64], sample_rate: u32, fade_ms: f64) {
    let n = left.len().min(right.len());
    let fade = ((fade_ms * sample_rate as f64) / 1000.0)
        .round()
        .max(1.0) as usize;
    let m = fade.min(n / 4);
    for i in 0..m {
        let w = 0.5 * (1.0 - (PI * i as f64 / m as f64).cos());
        left[i] *= w;
        right[i] *= w;
        let end = n - 1 - i;
        left[end] *= w;
        right[end] *= w;
    }
}

fn normalize_peak(left: &mut [f64], right: &mut [f64], target_peak: f64) {
    let pk = peak_stereo(left, right);
    if pk > 1e-12 {
        scale_stereo(left, right, target_peak / pk);
    }
}

/// Synthesize a pleasant, deterministic, stereo, loopable ~6–8 s audition stem
/// guaranteed to keep peak amplitude `<= 0.70`.
pub fn synthesize_stem(stem: AuditionStem, sample_rate: u32) -> (Vec<f64>, Vec<f64>) {
    let fs_u = sample_rate.max(8_000);
    let (mut left, mut right) = match stem {
        AuditionStem::WalkingBass => synth_walking_bass(fs_u),
        AuditionStem::CenterVocal => synth_center_vocal(fs_u),
        AuditionStem::CrispClaps => synth_crisp_claps(fs_u),
        AuditionStem::StageArc => synth_stage_arc(fs_u),
    };
    apply_loop_fades(&mut left, &mut right, fs_u, 12.0);
    normalize_peak(&mut left, &mut right, 0.65_f64.min(MAX_STEM_PEAK));
    (left, right)
}

/// 12-note upright double-bass staircase (`41.2 Hz E1` → `164.8 Hz E3`) with woody decay & clean gaps.
fn synth_walking_bass(fs_u: u32) -> (Vec<f64>, Vec<f64>) {
    let fs = fs_u as f64;
    let notes_hz: [f64; 12] = [
        41.20,  // E1
        46.25,  // F#1
        51.91,  // G#1
        58.27,  // A#1
        65.41,  // C2
        73.42,  // D2
        82.41,  // E2
        92.50,  // F#2
        103.83, // G#2
        116.54, // A#2
        138.59, // C#3
        164.81, // E3
    ];
    let step_s = 0.60; // 12 * 0.60 = 7.2 s loop
    let note_s = 0.42; // 0.18 s clean gap between notes
    let total_samples = (notes_hz.len() as f64 * step_s * fs).round() as usize;
    let mut mono = vec![0.0_f64; total_samples];
    let mut rng = XorShift64::new(0xBA55_1201_2026_0001);
    let mut body_bp = SynthBiquad::bandpass(fs, 195.0, 2.2);
    let mut pluck_bp = SynthBiquad::bandpass(fs, 620.0, 1.8);

    for (idx, &f0) in notes_hz.iter().enumerate() {
        let start = (idx as f64 * step_s * fs).round() as usize;
        let len = (note_s * fs).round() as usize;
        let mut phase = 0.0_f64;
        // Compensate perceived bass tilt slightly so low E1 stays rich and clear.
        let level = 1.0 - 0.18 * (idx as f64 / 11.0);
        let attack_s = 0.008;
        let release_s = 0.035;

        for k in 0..len {
            let pos = start + k;
            if pos >= total_samples {
                break;
            }
            let t = k as f64 / fs;
            let attack = if t < attack_s {
                0.5 * (1.0 - (PI * t / attack_s).cos())
            } else {
                1.0
            };
            let release = if t > note_s - release_s {
                let r = ((note_s - t) / release_s).clamp(0.0, 1.0);
                0.5 * (1.0 - (PI * r).cos())
            } else {
                1.0
            };

            // Slight plucked pitch bend (+0.7%) that relaxes within ~25 ms.
            let f_inst = f0 * (1.0 + 0.007 * (-t / 0.025).exp());
            phase += 2.0 * PI * f_inst / fs;

            // Warm upright double bass harmonics: upper partials decay progressively faster.
            let e1 = (-t / 0.28).exp();
            let e2 = (-t / 0.19).exp();
            let e3 = (-t / 0.12).exp();
            let e4 = (-t / 0.075).exp();
            let string = 1.00 * e1 * phase.sin()
                + 0.48 * e2 * (2.0 * phase + 0.3).sin()
                + 0.22 * e3 * (3.0 * phase + 0.7).sin()
                + 0.10 * e4 * (4.0 * phase + 1.1).sin();

            // Subtle woody finger-pluck transient.
            let noise = rng.next_bipolar();
            let pluck = pluck_bp.tick(noise) * (-t / 0.011).exp() * 0.28;
            let body = body_bp.tick(string) * 0.25;

            mono[pos] += level * attack * release * (string + body + pluck);
        }
    }

    let left = mono.clone();
    (left, mono)
}

/// Warm centered formant-shaped vibrato vocal phrase (`180–3500 Hz`), strictly `L == R`.
fn synth_center_vocal(fs_u: u32) -> (Vec<f64>, Vec<f64>) {
    let fs = fs_u as f64;
    // 4-syllable musical phrase: (f0_hz, start_s, dur_s, F1, F2, F3)
    let syllables: [(f64, f64, f64, f64, f64, f64); 4] = [
        (196.00, 0.15, 1.35, 680.0, 1180.0, 2550.0), // "ah" G3
        (220.00, 1.65, 1.35, 480.0, 920.0, 2450.0),  // "oh" A3
        (246.94, 3.15, 1.40, 320.0, 2150.0, 2950.0), // "ee" B3
        (220.00, 4.70, 1.45, 640.0, 1150.0, 2520.0), // "ah" A3
    ];
    let total_s = 6.4;
    let total_samples = (total_s * fs).round() as usize;
    let mut mono = vec![0.0_f64; total_samples];
    let mut rng = XorShift64::new(0x00CA_1F0C_0520_0002);

    let mut f1 = SynthBiquad::bandpass(fs, 680.0, 6.0);
    let mut f2 = SynthBiquad::bandpass(fs, 1180.0, 8.5);
    let mut f3 = SynthBiquad::bandpass(fs, 2550.0, 10.0);
    let mut breath_bp = SynthBiquad::bandpass(fs, 2200.0, 1.5);

    let mut cur_f1 = 680.0;
    let mut cur_f2 = 1180.0;
    let mut cur_f3 = 2550.0;
    let mut phase = 0.0_f64;
    let smooth = 1.0 - (-1.0 / (0.045 * fs)).exp();

    for &(f0, start_s, dur_s, t1, t2, t3) in &syllables {
        let i0 = (start_s * fs).round() as usize;
        let len = (dur_s * fs).round() as usize;
        for k in 0..len {
            let pos = i0 + k;
            if pos >= total_samples {
                break;
            }
            let t = k as f64 / fs;
            // Smoothly glide formants between vowels.
            cur_f1 += smooth * (t1 - cur_f1);
            cur_f2 += smooth * (t2 - cur_f2);
            cur_f3 += smooth * (t3 - cur_f3);
            if k % 32 == 0 {
                f1.set_bandpass(fs, cur_f1, 5.5);
                f2.set_bandpass(fs, cur_f2, 8.0);
                f3.set_bandpass(fs, cur_f3, 9.5);
            }

            // Gentle delayed vibrato (natural singer onset).
            let vib_depth = 0.008 * ((t - 0.18) / 0.22).clamp(0.0, 1.0);
            let vib = 1.0 + vib_depth * (2.0 * PI * 5.2 * t).sin();
            phase += 2.0 * PI * (f0 * vib) / fs;

            // Band-limited warm glottal source capped cleanly below 3.5 kHz.
            let max_h = (3500.0 / f0).floor() as usize;
            let mut src = 0.0_f64;
            for h in 1..=max_h.min(18) {
                let hf = h as f64;
                // Natural -6 dB/oct spectral rolloff above fundamental.
                src += (hf.powf(-0.95)) * (hf * phase).sin();
            }

            let voiced = 0.55 * f1.tick(src) + 0.38 * f2.tick(src) + 0.24 * f3.tick(src);
            let breath = 0.03 * breath_bp.tick(rng.next_bipolar());

            let att = (t / 0.085).clamp(0.0, 1.0);
            let rel = ((dur_s - t) / 0.14).clamp(0.0, 1.0);
            let env = (0.5 * (1.0 - (PI * att).cos())) * (0.5 * (1.0 - (PI * rel).cos()));

            mono[pos] += env * (voiced + breath);
        }
    }

    let left = mono.clone();
    (left, mono)
}

/// Filtered-noise multi-tap studio handclaps + wood rimshots spaced `1.2 s` apart.
fn synth_crisp_claps(fs_u: u32) -> (Vec<f64>, Vec<f64>) {
    let fs = fs_u as f64;
    let spacing_s = 1.2;
    let hits = 6usize; // 7.2 s loop
    let total_samples = (hits as f64 * spacing_s * fs).round() as usize;
    let mut left = vec![0.0_f64; total_samples];
    let mut right = vec![0.0_f64; total_samples];
    let mut rng = XorShift64::new(0xC1A9_570D_1026_0003);

    for h in 0..hits {
        let start = (h as f64 * spacing_s * fs).round() as usize + (0.08 * fs).round() as usize;
        let is_clap = h % 2 == 0;
        if is_clap {
            // Multi-tap studio handclap (4 tight bursts + short crisp tail).
            let mut bp_l = SynthBiquad::bandpass(fs, 1450.0, 1.3);
            let mut bp_r = SynthBiquad::bandpass(fs, 1520.0, 1.3);
            let mut air_bp = SynthBiquad::bandpass(fs, 2750.0, 1.6);
            let taps_ms = [0.0, 9.5, 19.0, 28.5];
            let tap_gains = [0.95, 0.72, 0.65, 1.00];
            let clap_len = (0.19 * fs).round() as usize;

            for k in 0..clap_len {
                let pos = start + k;
                if pos >= total_samples {
                    break;
                }
                let t_ms = 1000.0 * k as f64 / fs;
                let mut env = 0.0_f64;
                for (&tm, &g) in taps_ms.iter().zip(tap_gains.iter()) {
                    let dt = t_ms - tm;
                    if dt >= 0.0 {
                        let tau = if tm > 25.0 { 32.0 } else { 4.8 };
                        env += g * (-dt / tau).exp();
                    }
                }
                let nl = rng.next_bipolar();
                let nr = rng.next_bipolar();
                let air = 0.30 * air_bp.tick(0.5 * (nl + nr));
                // Keep claps centered with subtle natural hand width.
                let cl = 0.85 * bp_l.tick(nl) + 0.15 * bp_r.tick(nr) + air;
                let cr = 0.85 * bp_r.tick(nr) + 0.15 * bp_l.tick(nl) + air;
                left[pos] += env * cl;
                right[pos] += env * cr;
            }
        } else {
            // Crisp wood rimshot: woody body resonance + tight stick crack.
            let mut crack_bp = SynthBiquad::bandpass(fs, 2350.0, 2.0);
            let rim_len = (0.14 * fs).round() as usize;
            let mut ph1 = 0.0_f64;
            let mut ph2 = 0.0_f64;
            for k in 0..rim_len {
                let pos = start + k;
                if pos >= total_samples {
                    break;
                }
                let t = k as f64 / fs;
                ph1 += 2.0 * PI * 420.0 / fs;
                ph2 += 2.0 * PI * 1680.0 / fs;
                let body = 0.55 * (-t / 0.018).exp() * ph1.sin()
                    + 0.48 * (-t / 0.0085).exp() * ph2.sin();
                let crack = 0.50 * (-t / 0.0038).exp() * crack_bp.tick(rng.next_bipolar());
                let s = body + crack;
                left[pos] += s;
                right[pos] += s;
            }
        }
    }

    (left, right)
}

/// LEDR-inspired stereo pinna-cue shaker/woodblock sweeping Up (L), Up (R), and Over (L→R arc).
fn synth_stage_arc(fs_u: u32) -> (Vec<f64>, Vec<f64>) {
    let fs = fs_u as f64;
    let total_s = 7.2;
    let total_samples = (total_s * fs).round() as usize;
    let mut left = vec![0.0_f64; total_samples];
    let mut right = vec![0.0_f64; total_samples];
    let mut rng = XorShift64::new(0x1ED2_A2C0_2026_0004);

    // Pre-generate clean broadband shaker + woodblock excitation in mono buffer.
    let mut mono = vec![0.0_f64; total_samples];
    let mut shaker_bp = SynthBiquad::bandpass(fs, 6200.0, 0.75);
    let hit_period_s = 0.15;
    let n_hits = (total_s / hit_period_s).floor() as usize;
    for h in 0..n_hits {
        let start = (h as f64 * hit_period_s * fs).round() as usize;
        let dur_s = 0.11;
        let len = (dur_s * fs).round() as usize;
        let mut wood_ph = 0.0_f64;
        // Alternate soft shaker and subtle woodblock accent.
        let is_accent = h % 2 == 0;
        let f_wood = if is_accent { 980.0 } else { 1180.0 };
        for k in 0..len {
            let pos = start + k;
            if pos >= total_samples {
                break;
            }
            let t = k as f64 / fs;
            let shaker_env = ((t / 0.008).min(1.0)) * (-t / 0.028).exp();
            let shaker = 0.90 * shaker_env * shaker_bp.tick(rng.next_bipolar());
            wood_ph += 2.0 * PI * f_wood / fs;
            let wood = if is_accent {
                0.28 * (-t / 0.011).exp() * wood_ph.sin()
            } else {
                0.14 * (-t / 0.009).exp() * wood_ph.sin()
            };
            mono[pos] += shaker + wood;
        }
    }

    // ITD delay buffer (max +/-0.65 ms Woodworth spherical head delay).
    let max_itd = ((0.00068 * fs).ceil() as usize).max(2);
    let mut delay_buf = vec![0.0_f64; max_itd + 4];
    let mut d_idx = 0usize;

    let mut notch_l = SynthBiquad::notch(fs, 6000.0, 2.8);
    let mut notch_r = SynthBiquad::notch(fs, 6000.0, 2.8);
    let mut chest_l = SynthBiquad::bandpass(fs, 8200.0, 1.2);
    let mut chest_r = SynthBiquad::bandpass(fs, 8200.0, 1.2);

    let read_frac = |buf: &[f64], write: usize, delay_samps: f64| -> f64 {
        let len = buf.len();
        let d0 = delay_samps.floor() as usize;
        let frac = delay_samps - d0 as f64;
        let i0 = (write + len - (d0 % len)) % len;
        let i1 = (write + len - ((d0 + 1) % len)) % len;
        buf[i0] * (1.0 - frac) + buf[i1] * frac
    };

    for i in 0..total_samples {
        let t = i as f64 / fs;
        // (pan in [-1, 1], elevation in [0, 1])
        let (pan, elev) = if t < 1.8 {
            // Up above Left speaker
            let u = t / 1.8;
            (-0.92, u)
        } else if t < 3.6 {
            // Up above Right speaker
            let u = (t - 1.8) / 1.8;
            (0.92, u)
        } else {
            // Smooth overhead rainbow arc L -> R
            let u = ((t - 3.6) / 3.6).clamp(0.0, 1.0);
            (-1.0 + 2.0 * u, (PI * u).sin())
        };

        // Modulate pinna elevation cues periodically (control-rate update every 32 samples).
        if i % 32 == 0 {
            let f_notch = 4600.0 + 5200.0 * elev;
            let f_elev = 6800.0 + 3600.0 * elev;
            notch_l.set_notch(fs, f_notch, 2.6);
            notch_r.set_notch(fs, f_notch * 1.015, 2.6);
            chest_l.set_bandpass(fs, f_elev, 1.1);
            chest_r.set_bandpass(fs, f_elev, 1.1);
        }

        let x = mono[i];
        delay_buf[d_idx] = x;

        // Equal-power ILD panning + physical ITD delay.
        let angle = 0.25 * PI * (pan + 1.0);
        let gain_l = angle.cos();
        let gain_r = angle.sin();
        let itd_samps = (0.00062 * fs) * pan.abs();
        let (xl_raw, xr_raw) = if pan >= 0.0 {
            // Source on right: left ear arrives later.
            (read_frac(&delay_buf, d_idx, itd_samps), x)
        } else {
            // Source on left: right ear arrives later.
            (x, read_frac(&delay_buf, d_idx, itd_samps))
        };
        d_idx = (d_idx + 1) % delay_buf.len();

        let lift = 0.35 * elev;
        let xl = (1.0 - lift) * notch_l.tick(xl_raw) + lift * (0.75 * xl_raw + 0.55 * chest_l.tick(xl_raw));
        let xr = (1.0 - lift) * notch_r.tick(xr_raw) + lift * (0.75 * xr_raw + 0.55 * chest_r.tick(xr_raw));

        left[i] = gain_l * xl;
        right[i] = gain_r * xr;
    }

    (left, right)
}

fn interleave_stereo(left: &[f64], right: &[f64]) -> Vec<f64> {
    let n = left.len().min(right.len());
    let mut out = Vec::with_capacity(2 * n);
    for i in 0..n {
        out.push(left[i]);
        out.push(right[i]);
    }
    out
}

fn bands_to_sos(biquads: &[BiquadBand], fs: f64) -> Vec<SosCoeffs> {
    let mut coeffs = Vec::with_capacity(biquads.len());
    for band in biquads {
        if !band.enabled {
            continue;
        }
        if let Ok(c) = rbj_biquad_coeffs(band.kind, band.freq_hz, band.gain_db, band.q, fs) {
            coeffs.push(c);
        }
    }
    coeffs
}

fn process_stereo_biquads(
    stem: &(Vec<f64>, Vec<f64>),
    sample_rate: u32,
    biquads: &[BiquadBand],
    preamp_db: f64,
) -> (Vec<f64>, Vec<f64>) {
    let fs = sample_rate.max(8_000) as f64;
    let coeffs = bands_to_sos(biquads, fs);
    let gain = 10.0_f64.powf(preamp_db / 20.0);

    let mut left: Vec<f64> = stem.0.iter().map(|&v| v * gain).collect();
    let mut right: Vec<f64> = stem.1.iter().map(|&v| v * gain).collect();

    if !coeffs.is_empty() {
        if let (Ok(mut cas_l), Ok(mut cas_r)) = (
            BiquadCascadeF64::new(coeffs.clone()),
            BiquadCascadeF64::new(coeffs),
        ) {
            cas_l.process_block(&mut left);
            cas_r.process_block(&mut right);
        }
    }
    (left, right)
}

fn match_loudness_in_place(
    target_lufs: f64,
    before: Option<(&mut [f64], &mut [f64])>,
    after_l: &mut [f64],
    after_r: &mut [f64],
    sample_rate: u32,
) -> f64 {
    let mut total_gain_db = 0.0_f64;
    for _ in 0..3 {
        let inter = interleave_stereo(after_l, after_r);
        let Ok(cur_lufs) = measure_lufs_ebur128(&inter, 2, sample_rate) else {
            break;
        };
        if !cur_lufs.is_finite() {
            break;
        }
        let delta_db = (target_lufs - cur_lufs).clamp(-24.0, 24.0);
        if delta_db.abs() <= LUFS_TOLERANCE {
            break;
        }
        let g = 10.0_f64.powf(delta_db / 20.0);
        scale_stereo(after_l, after_r, g);
        total_gain_db += delta_db;
    }

    // Prevent clipping above MAX_RENDER_PEAK; if `before` is provided, apply the
    // same shared attenuation so loudness matching between A and B is preserved.
    let pk_after = peak_stereo(after_l, after_r);
    if let Some((before_l, before_r)) = before {
        let pk_max = pk_after.max(peak_stereo(before_l, before_r));
        if pk_max > MAX_RENDER_PEAK {
            let safe = MAX_RENDER_PEAK / pk_max;
            scale_stereo(before_l, before_r, safe);
            scale_stereo(after_l, after_r, safe);
        }
    } else if pk_after > MAX_RENDER_PEAK {
        let safe = MAX_RENDER_PEAK / pk_after;
        scale_stereo(after_l, after_r, safe);
    }

    total_gain_db
}

/// Process `stem` through `biquads` + `preamp_db` and match `after`'s integrated EBU R128
/// loudness to `before` within `±0.15 LUFS`, guaranteeing neither clips above `0.98`.
///
/// Returns `(before, after, applied_match_gain_db)`.
pub fn render_lufs_matched_pair(
    stem: &(Vec<f64>, Vec<f64>),
    sample_rate: u32,
    biquads: &[BiquadBand],
    preamp_db: f64,
) -> ((Vec<f64>, Vec<f64>), (Vec<f64>, Vec<f64>), f64) {
    let mut before_l = stem.0.clone();
    let mut before_r = stem.1.clone();
    let (mut after_l, mut after_r) = process_stereo_biquads(stem, sample_rate, biquads, preamp_db);

    let before_inter = interleave_stereo(&before_l, &before_r);
    let target_lufs = measure_lufs_ebur128(&before_inter, 2, sample_rate).unwrap_or(f64::NAN);
    let applied_gain_db = if target_lufs.is_finite() {
        match_loudness_in_place(
            target_lufs,
            Some((&mut before_l, &mut before_r)),
            &mut after_l,
            &mut after_r,
            sample_rate,
        )
    } else {
        0.0
    };

    ((before_l, before_r), (after_l, after_r), applied_gain_db)
}

/// Convert 3D listener [`TasteParams`] into a playable cascade of 4 RBJ biquad bands:
/// LowShelf @ 105 Hz, gentle tilt shelves @ 1 kHz & 4 kHz, and Peaking @ 2.8 kHz.
pub fn taste_params_to_biquads(taste: &TasteParams) -> Vec<BiquadBand> {
    let t = taste.clamped();
    vec![
        BiquadBand {
            kind: BiquadKind::LowShelf,
            freq_hz: 105.0,
            gain_db: t.bass_db,
            q: 0.707,
            enabled: true,
        },
        BiquadBand {
            kind: BiquadKind::LowShelf,
            freq_hz: 1000.0,
            gain_db: -2.8 * t.tilt_db_oct,
            q: 0.42,
            enabled: true,
        },
        BiquadBand {
            kind: BiquadKind::HighShelf,
            freq_hz: 4000.0,
            gain_db: 2.4 * t.tilt_db_oct,
            q: 0.48,
            enabled: true,
        },
        BiquadBand {
            kind: BiquadKind::Peaking,
            freq_hz: 2800.0,
            gain_db: t.voice_db,
            q: 1.4,
            enabled: true,
        },
    ]
}

/// Render an audition stem filtered by [`TasteParams`] and LUFS-matched to `ref_lufs`
/// (or the input stem's integrated loudness when `ref_lufs` is `None`).
pub fn render_taste_stem(
    stem: &(Vec<f64>, Vec<f64>),
    sample_rate: u32,
    taste: &TasteParams,
    ref_lufs: Option<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let biquads = taste_params_to_biquads(taste);
    let (mut left, mut right) = process_stereo_biquads(stem, sample_rate, &biquads, 0.0);

    let target_lufs = match ref_lufs {
        Some(v) if v.is_finite() => Some(v),
        _ => {
            let inter = interleave_stereo(&stem.0, &stem.1);
            measure_lufs_ebur128(&inter, 2, sample_rate).ok()
        }
    };
    if let Some(target) = target_lufs {
        if target.is_finite() {
            let _ = match_loudness_in_place(target, None, &mut left, &mut right, sample_rate);
        }
    }

    (left, right)
}

/// Standalone 44-byte RIFF/WAVE PCM-16 little-endian stereo encoder (zero extra deps).
pub fn encode_stereo_wav_pcm16(left: &[f64], right: &[f64], sample_rate: u32) -> Vec<u8> {
    let n_frames = left.len().min(right.len());
    let num_channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let byte_rate: u32 = sample_rate * block_align as u32;
    let data_bytes: u32 = (n_frames * block_align as usize) as u32;
    let riff_size: u32 = 36 + data_bytes;

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");

    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM format tag = 1
    out.extend_from_slice(&num_channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());

    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for i in 0..n_frames {
        for sample in [left[i], right[i]] {
            let s = if sample.is_finite() {
                sample.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let q = (s * 32767.0).round() as i16;
            out.extend_from_slice(&q.to_le_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drc::biquad_mag_db;
    use crate::ux::contains_banned_jargon;

    #[test]
    fn stem_metadata_slugs_and_jargon_free() {
        for stem in AuditionStem::ALL {
            assert_eq!(AuditionStem::from_slug(stem.slug()), Some(stem));
            assert_eq!(
                AuditionStem::from_slug(&stem.slug().replace('_', "-")),
                Some(stem)
            );
            assert!(!contains_banned_jargon(stem.display_name()));
            assert!(!contains_banned_jargon(stem.description()));
        }
        assert_eq!(AuditionStem::from_slug("unknown_track"), None);
    }

    #[test]
    fn synthesize_all_stems_deterministic_duration_and_safe_peak() {
        let fs = 48_000u32;
        for stem in AuditionStem::ALL {
            let (l1, r1) = synthesize_stem(stem, fs);
            let (l2, r2) = synthesize_stem(stem, fs);
            assert_eq!(l1, l2, "{stem:?} left not deterministic");
            assert_eq!(r1, r2, "{stem:?} right not deterministic");
            assert_eq!(l1.len(), r1.len());

            let dur_s = l1.len() as f64 / fs as f64;
            assert!(
                (6.0..=8.0).contains(&dur_s),
                "{stem:?} duration {dur_s:.2}s outside 6..=8s"
            );

            let pk = peak_stereo(&l1, &r1);
            assert!(
                pk > 0.2 && pk <= MAX_STEM_PEAK + 1e-12,
                "{stem:?} peak {pk:.4} outside safe range"
            );
            assert!(l1.iter().all(|v| v.is_finite()));
            assert!(r1.iter().all(|v| v.is_finite()));

            // CenterVocal and WalkingBass must be strictly identical L == R.
            if matches!(stem, AuditionStem::CenterVocal | AuditionStem::WalkingBass) {
                assert_eq!(l1, r1, "{stem:?} must be strictly centered L==R");
            }
            // StageArc must have genuine stereo difference (L != R).
            if stem == AuditionStem::StageArc {
                let diff: f64 = l1
                    .iter()
                    .zip(r1.iter())
                    .map(|(a, b)| (a - b).abs())
                    .sum();
                assert!(diff > 10.0, "StageArc must pan across stereo channels");
            }
        }
    }

    #[test]
    fn lufs_matched_pair_within_0_15_lufs_for_all_stems() {
        let fs = 48_000u32;
        let eq = vec![
            BiquadBand {
                kind: BiquadKind::Peaking,
                freq_hz: 68.0,
                gain_db: -6.5,
                q: 4.0,
                enabled: true,
            },
            BiquadBand {
                kind: BiquadKind::LowShelf,
                freq_hz: 110.0,
                gain_db: 4.5,
                q: 0.707,
                enabled: true,
            },
            BiquadBand {
                kind: BiquadKind::HighShelf,
                freq_hz: 4500.0,
                gain_db: -2.5,
                q: 0.6,
                enabled: true,
            },
        ];

        for stem in AuditionStem::ALL {
            let raw = synthesize_stem(stem, fs);
            let ((bl, br), (al, ar), gain_db) = render_lufs_matched_pair(&raw, fs, &eq, -4.0);
            let lufs_b = measure_lufs_ebur128(&interleave_stereo(&bl, &br), 2, fs).unwrap();
            let lufs_a = measure_lufs_ebur128(&interleave_stereo(&al, &ar), 2, fs).unwrap();
            let delta = (lufs_a - lufs_b).abs();
            println!(
                "STEM_LUFS {}: before={lufs_b:.3} after={lufs_a:.3} delta={delta:.4} gain_db={gain_db:.3} pk_b={:.3} pk_a={:.3}",
                stem.slug(),
                peak_stereo(&bl, &br),
                peak_stereo(&al, &ar)
            );
            assert!(
                delta <= 0.15,
                "{stem:?} LUFS mismatch {delta:.4} > 0.15 (before={lufs_b:.3}, after={lufs_a:.3})"
            );
            assert!(peak_stereo(&bl, &br) <= MAX_RENDER_PEAK + 1e-12);
            assert!(peak_stereo(&al, &ar) <= MAX_RENDER_PEAK + 1e-12);
        }
    }

    #[test]
    fn taste_biquads_and_render_taste_stem_match_loudness() {
        let fs = 48_000u32;
        let taste = TasteParams {
            bass_db: 5.0,
            tilt_db_oct: -1.0,
            voice_db: 1.5,
        };
        let bands = taste_params_to_biquads(&taste);
        assert_eq!(bands.len(), 4);

        // Verify tilt + bass produce higher low-end response than high-end.
        let freqs = [60.0, 1000.0, 8000.0];
        let mut mag = vec![0.0; freqs.len()];
        for b in &bands {
            let c = rbj_biquad_coeffs(b.kind, b.freq_hz, b.gain_db, b.q, fs as f64).unwrap();
            let m = biquad_mag_db(&c, &freqs, fs as f64);
            for i in 0..freqs.len() {
                mag[i] += m[i];
            }
        }
        assert!(mag[0] > mag[1] && mag[1] > mag[2], "unexpected taste curve: {mag:?}");

        let raw = synthesize_stem(AuditionStem::CenterVocal, fs);
        let ref_lufs = measure_lufs_ebur128(&interleave_stereo(&raw.0, &raw.1), 2, fs).unwrap();
        let (tl, tr) = render_taste_stem(&raw, fs, &taste, Some(ref_lufs));
        let taste_lufs = measure_lufs_ebur128(&interleave_stereo(&tl, &tr), 2, fs).unwrap();
        assert!(
            (taste_lufs - ref_lufs).abs() <= 0.15,
            "taste stem LUFS mismatch: ref={ref_lufs:.3} taste={taste_lufs:.3}"
        );
        assert!(peak_stereo(&tl, &tr) <= MAX_RENDER_PEAK + 1e-12);
    }

    #[test]
    fn wav_pcm16_encoder_header_and_payload() {
        let left = [0.0, 0.5, -0.5, 2.0, f64::NAN];
        let right = [0.0, -0.5, 0.5, -2.0, f64::INFINITY];
        let wav = encode_stereo_wav_pcm16(&left, &right, 48_000);
        assert_eq!(wav.len(), 44 + left.len() * 4);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(&wav[36..40], b"data");
        let sr = u32::from_le_bytes(wav[24..28].try_into().unwrap());
        assert_eq!(sr, 48_000);
        let channels = u16::from_le_bytes(wav[22..24].try_into().unwrap());
        assert_eq!(channels, 2);
        let bits = u16::from_le_bytes(wav[34..36].try_into().unwrap());
        assert_eq!(bits, 16);
        // Verify hard clamp & NaN->0 safety.
        let s3_l = i16::from_le_bytes(wav[44 + 12..44 + 14].try_into().unwrap());
        let s3_r = i16::from_le_bytes(wav[44 + 14..44 + 16].try_into().unwrap());
        let s4_l = i16::from_le_bytes(wav[44 + 16..44 + 18].try_into().unwrap());
        assert_eq!(s3_l, 32767);
        assert_eq!(s3_r, -32767);
        assert_eq!(s4_l, 0);
    }
}
