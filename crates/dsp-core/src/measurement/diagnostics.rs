//! Klippel/Seidel BSR rattle detector & zero-alloc howling safety interlock (`< 30 ms`).

use std::sync::Arc;

use realfft::{RealFftPlanner, RealToComplex};
use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

use super::ess::EssMeta;
use super::{
    argmax_abs, argmax_val, excess_kurtosis_unbiased, frame_1d, hann_periodic, hilbert_envelope,
    irfft_f64, median_f64, next_pow2, parabolic_peak, rfft_f64, EPS, SPEED_OF_SOUND_M_S,
};

/// Source classification for a detected BSR rattle event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RattleSource {
    SpeakerDefect,
    RoomRattle,
}

/// A single detected BSR buzz/rattle burst.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RattleEvent {
    pub f_exc_hz: f64,
    pub t_burst_s: f64,
    pub crest_db: f64,
    pub kurtosis: f64,
    pub lag_s: f64,
    pub lag_ms: f64,
    pub extra_path_m: f64,
    pub ac_confidence: f64,
    pub source_type: RattleSource,
}

/// Output of [`detect_bsr_rattle`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BsrRattleReport {
    pub detected: bool,
    pub events: Vec<RattleEvent>,
    pub residual: Vec<f64>,
    pub crest_db_max: f64,
    pub kurtosis_max: f64,
    pub f_exc_hz: Option<f64>,
    pub lag_s: Option<f64>,
    pub extra_path_m: Option<f64>,
    pub source_type: Option<RattleSource>,
}

/// Strip fundamental + 2nd–9th harmonics using a tracking STFT HPF at `order_cutoff * f(t)`.
fn tracking_hpf_residual(
    y: &[f64],
    f1: f64,
    l: f64,
    t_dur: f64,
    fs: f64,
    order_cutoff: f64,
) -> Vec<f64> {
    let nperseg = 1024_usize;
    let hop = 256_usize; // 75% overlap
    let win = hann_periodic(nperseg);
    let n_bins = nperseg / 2 + 1;
    let df = fs / nperseg as f64;

    // Zero-pad front/back by nperseg/2 to match boundary="zeros" center-aligned STFT.
    let pad = nperseg / 2;
    let mut padded = vec![0.0_f64; y.len() + 2 * pad];
    padded[pad..pad + y.len()].copy_from_slice(y);
    let n_frames = 1 + (padded.len().saturating_sub(nperseg)) / hop;

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(nperseg);
    let c2r = planner.plan_fft_inverse(nperseg);
    let mut time_buf = vec![0.0_f64; nperseg];
    let mut spec_buf = r2c.make_output_vec();
    let mut scratch_fwd = r2c.make_scratch_vec();
    let mut scratch_inv = c2r.make_scratch_vec();

    let out_len = (n_frames - 1) * hop + nperseg;
    let mut acc = vec![0.0_f64; out_len];
    let mut win_sq = vec![0.0_f64; out_len];
    let inv_n = 1.0 / nperseg as f64;

    for fi in 0..n_frames {
        let start = fi * hop;
        for i in 0..nperseg {
            time_buf[i] = padded.get(start + i).copied().unwrap_or(0.0) * win[i];
        }
        r2c.process_with_scratch(&mut time_buf, &mut spec_buf, &mut scratch_fwd)
            .expect("STFT forward failed");

        let t_center = (start as f64) / fs; // relative to original y[0] because of `pad = nperseg/2`
        let t_clamped = t_center.clamp(0.0, t_dur);
        let f_exc = f1 * (t_clamped / l).exp();
        let f_hp = (order_cutoff * f_exc).min(0.45 * fs);

        spec_buf[0] = Complex::new(0.0, 0.0);
        for b in 1..n_bins {
            let f = b as f64 * df;
            let ratio = (f_hp / f).clamp(0.0, 1e6);
            let gain = 1.0 / (1.0 + ratio.powi(12)).sqrt();
            spec_buf[b] *= gain;
        }
        if nperseg % 2 == 0 {
            spec_buf[n_bins - 1].im = 0.0;
        }

        c2r.process_with_scratch(&mut spec_buf, &mut time_buf, &mut scratch_inv)
            .expect("ISTFT inverse failed");

        for i in 0..nperseg {
            let wi = win[i];
            acc[start + i] += time_buf[i] * inv_n * wi;
            win_sq[start + i] += wi * wi;
        }
    }

    let mut residual = vec![0.0_f64; y.len()];
    for i in 0..y.len() {
        let src = pad + i;
        let denom = win_sq.get(src).copied().unwrap_or(0.0);
        if denom > 1e-12 {
            residual[i] = acc[src] / denom;
        }
    }
    residual
}

/// Estimate excitation fundamental frequency from a rattle residual burst.
fn estimate_burst_fundamental(seg: &[f64], fs: f64, f_approx: f64) -> (f64, f64) {
    let n = seg.len();
    if n < 32 || f_approx <= 1.0 {
        return (f_approx, 0.0);
    }
    let f_lo = (0.45 * f_approx).max(15.0);
    let f_hi = (1.25 * f_approx).min(0.2 * fs);
    let lag_min = ((fs / f_hi).floor() as usize).max(1);
    let lag_max = ((fs / f_lo).ceil() as usize).min(n.saturating_sub(2));
    if lag_max <= lag_min + 2 {
        return (f_approx, 0.0);
    }

    let nfft = next_pow2(2 * n);
    let mean = seg.iter().sum::<f64>() / n as f64;
    let centered: Vec<f64> = seg.iter().map(|&v| v - mean).collect();
    let s = rfft_f64(&centered, nfft);
    let ps: Vec<_> = s.iter().map(|c| Complex::new(c.norm_sqr(), 0.0)).collect();
    let ac = irfft_f64(&ps, nfft);
    let ac0 = ac[0] / n as f64;
    if ac0 <= EPS {
        return (f_approx, 0.0);
    }

    let mut env = hilbert_envelope(seg);
    let env_mean = env.iter().sum::<f64>() / n as f64;
    for e in &mut env {
        *e -= env_mean;
    }
    let se = rfft_f64(&env, nfft);
    let pse: Vec<_> = se.iter().map(|c| Complex::new(c.norm_sqr(), 0.0)).collect();
    let ace = irfft_f64(&pse, nfft);
    let ace0 = (ace[0] / n as f64).max(EPS);

    let mut combined = Vec::with_capacity(n);
    for lag in 0..n {
        let denom = (n - lag).max(1) as f64;
        let ac_n = (ac[lag] / denom) / ac0;
        let ace_n = (ace[lag] / denom) / ace0;
        combined.push(ac_n.max(0.9 * ace_n));
    }

    let rel_idx = argmax_val(&combined[lag_min..=lag_max]);
    let lag_idx = lag_min + rel_idx;
    let conf = combined[lag_idx];
    let lag_ref = parabolic_peak(&combined, lag_idx);
    if lag_ref <= 0.0 {
        (f_approx, 0.0)
    } else {
        (fs / lag_ref, conf)
    }
}

/// Detect BSR buzz & rattle and compute lag-offset extra path length.
///
/// Distinguishes `RattleSource::SpeakerDefect` (`lag < 2 ms`) from
/// `RattleSource::RoomRattle` (`lag >= 2 ms`, `extra_path_m = c * lag`).
pub fn detect_bsr_rattle(y: &[f64], ir: &[f64], meta: &EssMeta, fs: u32) -> BsrRattleReport {
    let fs_f = fs as f64;
    let peak_idx = argmax_abs(ir);
    let t_global_offset = ((peak_idx as isize - (meta.n_samples as isize - 1)) as f64 / fs_f).max(0.0);

    let residual = tracking_hpf_residual(y, meta.f1, meta.l, meta.t_s, fs_f, 10.0);
    let win_len = ((0.060 * fs_f).round() as usize).max(256);
    let hop_len = ((0.005 * fs_f).round() as usize).max(64);
    if residual.len() < win_len {
        return BsrRattleReport {
            detected: false,
            events: Vec::new(),
            residual,
            crest_db_max: 0.0,
            kurtosis_max: 0.0,
            f_exc_hz: None,
            lag_s: None,
            extra_path_m: None,
            source_type: None,
        };
    }

    let frames = frame_1d(&residual, win_len, hop_len);
    let n_frames = frames.len();
    let mut rms = Vec::with_capacity(n_frames);
    let mut crest_db = Vec::with_capacity(n_frames);
    let mut kurt = Vec::with_capacity(n_frames);
    let mut valid_time = Vec::with_capacity(n_frames);

    for (i, f) in frames.iter().enumerate() {
        let r = (f.iter().map(|v| v * v).sum::<f64>() / f.len() as f64).sqrt();
        let p = f.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        rms.push(r);
        crest_db.push(20.0 * (p.max(EPS) / r.max(EPS)).log10());
        let k = excess_kurtosis_unbiased(f);
        kurt.push(if k.is_finite() { k } else { 0.0 });
        let tc = (i * hop_len) as f64 / fs_f + 0.5 * win_len as f64 / fs_f - t_global_offset;
        valid_time.push(tc >= 0.02 && tc <= meta.t_s * 0.96);
    }

    let valid_rms: Vec<f64> = rms
        .iter()
        .zip(valid_time.iter())
        .filter_map(|(&r, &vt)| if vt { Some(r) } else { None })
        .collect();
    let noise_floor_rms = if valid_rms.is_empty() {
        1e-5
    } else {
        median_f64(&valid_rms).max(1e-5)
    };

    let mut flagged = Vec::with_capacity(n_frames);
    let mut crest_max = 0.0_f64;
    let mut kurt_max = 0.0_f64;
    for i in 0..n_frames {
        let ok = valid_time[i] && rms[i] > 5.0 * noise_floor_rms;
        if ok {
            if crest_db[i] > crest_max {
                crest_max = crest_db[i];
            }
            if kurt[i] > kurt_max {
                kurt_max = kurt[i];
            }
        }
        flagged.push(ok && crest_db[i] > 12.0 && kurt[i] > 6.0);
    }

    let mut events = Vec::new();
    let mut i = 0_usize;
    while i < n_frames {
        if !flagged[i] {
            i += 1;
            continue;
        }
        let s = i;
        while i < n_frames && flagged[i] {
            i += 1;
        }
        let e = i;

        let mut best = s;
        let mut best_score = f64::NEG_INFINITY;
        for idx in s..e {
            let sc = crest_db[idx] * kurt[idx].max(1.0);
            if sc > best_score {
                best_score = sc;
                best = idx;
            }
        }

        let w_lo = s * hop_len;
        let w_hi = ((e - 1) * hop_len + win_len).min(residual.len());
        let seg_full = &residual[w_lo..w_hi];

        let mut sq_sum = 0.0_f64;
        let mut weighted_t = 0.0_f64;
        let mut c_idx = 0_usize;
        let mut c_max = -1.0_f64;
        for (j, &v) in seg_full.iter().enumerate() {
            let sq = v * v;
            sq_sum += sq;
            weighted_t += (j as f64 / fs_f) * sq;
            if sq > c_max {
                c_max = sq;
                c_idx = j;
            }
        }
        if sq_sum <= EPS {
            continue;
        }

        let t_burst_s = w_lo as f64 / fs_f + weighted_t / sq_sum - t_global_offset;
        let t_burst_clamped = t_burst_s.clamp(0.0, meta.t_s);
        let f_at_burst = meta.f1 * (t_burst_clamped / meta.l).exp();

        let half_ac = ((0.045 * fs_f).round() as usize).min(seg_full.len());
        let a_lo = c_idx.saturating_sub(half_ac);
        let a_hi = (c_idx + half_ac).min(seg_full.len());
        let (f_est, conf) = estimate_burst_fundamental(&seg_full[a_lo..a_hi], fs_f, f_at_burst);

        let (f_exc_hz, lag_s) = if conf >= 0.35 {
            let t_exc = meta.l * (f_est.max(meta.f1) / meta.f1).ln();
            (f_est, (t_burst_s - t_exc).max(0.0))
        } else {
            (f_at_burst, 0.0)
        };
        let extra_path_m = SPEED_OF_SOUND_M_S * lag_s;
        let source_type = if lag_s < 0.002 {
            RattleSource::SpeakerDefect
        } else {
            RattleSource::RoomRattle
        };

        events.push(RattleEvent {
            f_exc_hz,
            t_burst_s,
            crest_db: crest_db[best],
            kurtosis: kurt[best],
            lag_s,
            lag_ms: lag_s * 1000.0,
            extra_path_m,
            ac_confidence: conf,
            source_type,
        });
    }

    events.sort_by(|a, b| {
        (b.crest_db * b.kurtosis)
            .partial_cmp(&(a.crest_db * a.kurtosis))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let primary = events.first();
    BsrRattleReport {
        detected: !events.is_empty(),
        f_exc_hz: primary.map(|p| p.f_exc_hz),
        lag_s: primary.map(|p| p.lag_s),
        extra_path_m: primary.map(|p| p.extra_path_m),
        source_type: primary.map(|p| p.source_type),
        events,
        residual,
        crest_db_max: crest_max,
        kurtosis_max: kurt_max,
    }
}

/// Snapshot of the latest frame metrics from [`HowlingInterlock`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HowlingMetrics {
    pub papr_db: f64,
    pub phpr_db: f64,
    pub imsd_db: f64,
    pub mean_slope_db: f64,
    pub peak_freq_hz: f64,
    pub peak_db: f64,
}

/// Real-time narrowband feedback detector (van Waterschoot & Moonen 2011).
///
/// Pre-allocates all FFT plans and scratch buffers at construction time so
/// [`HowlingInterlock::process_frame`] performs **zero heap allocations**.
pub struct HowlingInterlock {
    pub fs: u32,
    pub frame_len: usize,
    pub nfft: usize,
    pub n_bins: usize,
    pub n_history: usize,
    pub papr_db: f64,
    pub phpr_db: f64,
    pub imsd_max_db: f64,
    pub min_slope_db: f64,
    pub min_peak_db: f64,

    window: Vec<f64>,
    win_norm: f64,
    freqs: Vec<f64>,
    r2c: Arc<dyn RealToComplex<f64>>,
    time_buf: Vec<f64>,
    spec_buf: Vec<Complex<f64>>,
    scratch_buf: Vec<Complex<f64>>,
    power_buf: Vec<f64>,
    mag_db_buf: Vec<f64>,
    history_ring: Vec<f64>,
    history_write: usize,
    history_count: usize,
    hist_vals: Vec<f64>,

    pub tripped: bool,
    pub trip_sample: Option<usize>,
    pub trip_time_ms: Option<f64>,
    pub trip_freq_hz: Option<f64>,
    pub samples_processed: usize,
    pub last_metrics: HowlingMetrics,
}

impl HowlingInterlock {
    /// Construct a new pre-allocated howling interlock with default Spec 0001 thresholds.
    pub fn new(fs: u32, frame_len: usize) -> Self {
        Self::with_params(fs, frame_len, 4, 12.0, 12.0, 4.0, 0.4, -60.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_params(
        fs: u32,
        frame_len: usize,
        n_history: usize,
        papr_db: f64,
        phpr_db: f64,
        imsd_max_db: f64,
        min_slope_db: f64,
        min_peak_db: f64,
    ) -> Self {
        assert!(fs > 0 && frame_len >= 32 && n_history >= 3, "invalid HowlingInterlock params");
        let nfft = next_pow2(2 * frame_len).max(512);
        let n_bins = nfft / 2 + 1;
        let window = hann_periodic(frame_len);
        let win_norm = window.iter().sum::<f64>().max(EPS);
        let df = fs as f64 / nfft as f64;
        let freqs: Vec<f64> = (0..n_bins).map(|k| k as f64 * df).collect();

        let mut planner = RealFftPlanner::<f64>::new();
        let r2c = planner.plan_fft_forward(nfft);
        let spec_buf = r2c.make_output_vec();
        let scratch_buf = r2c.make_scratch_vec();

        Self {
            fs,
            frame_len,
            nfft,
            n_bins,
            n_history,
            papr_db,
            phpr_db,
            imsd_max_db,
            min_slope_db,
            min_peak_db,
            window,
            win_norm,
            freqs,
            r2c,
            time_buf: vec![0.0; nfft],
            spec_buf,
            scratch_buf,
            power_buf: vec![0.0; n_bins],
            mag_db_buf: vec![0.0; n_bins],
            history_ring: vec![0.0; n_history * n_bins],
            history_write: 0,
            history_count: 0,
            hist_vals: vec![0.0; n_history],
            tripped: false,
            trip_sample: None,
            trip_time_ms: None,
            trip_freq_hz: None,
            samples_processed: 0,
            last_metrics: HowlingMetrics::default(),
        }
    }

    /// Clear ring history and reset latched mute state (zero allocations).
    pub fn reset(&mut self) {
        self.history_ring.fill(0.0);
        self.history_write = 0;
        self.history_count = 0;
        self.tripped = false;
        self.trip_sample = None;
        self.trip_time_ms = None;
        self.trip_freq_hz = None;
        self.samples_processed = 0;
        self.last_metrics = HowlingMetrics::default();
    }

    /// Process one audio frame with **zero heap allocations**. Returns `true` if tripped.
    pub fn process_frame(&mut self, frame: &[f64]) -> bool {
        self.samples_processed += self.frame_len;
        if self.tripped {
            return true;
        }

        // Fill pre-allocated FFT input buffer (zero-pad tail).
        let copy_len = frame.len().min(self.frame_len);
        for i in 0..copy_len {
            self.time_buf[i] = frame[i] * self.window[i];
        }
        for i in copy_len..self.nfft {
            self.time_buf[i] = 0.0;
        }

        // Real FFT using pre-allocated scratch buffer (no allocations).
        self.r2c
            .process_with_scratch(&mut self.time_buf, &mut self.spec_buf, &mut self.scratch_buf)
            .expect("realfft forward failed");

        let scale = 2.0 / self.win_norm;
        let row_offset = self.history_write * self.n_bins;
        let mut mean_pow_sum = 0.0_f64;
        let mut k_peak = 2_usize.min(self.n_bins - 1);
        let mut p_peak = -1.0_f64;

        for b in 0..self.n_bins {
            let mag = self.spec_buf[b].norm() * scale;
            let pow = mag * mag;
            let db = 20.0 * mag.max(EPS).log10();
            self.power_buf[b] = pow;
            self.mag_db_buf[b] = db;
            self.history_ring[row_offset + b] = db;
            if b >= 1 {
                mean_pow_sum += pow;
            }
            if b >= 2 && pow > p_peak {
                p_peak = pow;
                k_peak = b;
            }
        }

        self.history_write = (self.history_write + 1) % self.n_history;
        if self.history_count < self.n_history {
            self.history_count += 1;
        }

        let peak_db = self.mag_db_buf[k_peak];
        let mean_pow = (mean_pow_sum / (self.n_bins - 1).max(1) as f64).max(EPS);
        let papr = 10.0 * (p_peak / mean_pow).max(EPS).log10();

        // PHPR against 2nd and 3rd harmonic bins (±1 bin neighborhood).
        let mut phpr = f64::INFINITY;
        for h in [2_usize, 3_usize] {
            let kh = h * k_peak;
            if kh < self.n_bins {
                let lo = kh.saturating_sub(1);
                let hi = (kh + 2).min(self.n_bins);
                let mut p_harm = EPS;
                for b in lo..hi {
                    if self.power_buf[b] > p_harm {
                        p_harm = self.power_buf[b];
                    }
                }
                let val = 10.0 * (p_peak / p_harm).max(EPS).log10();
                if val < phpr {
                    phpr = val;
                }
            }
        }
        if !phpr.is_finite() {
            phpr = 60.0;
        }

        // IMSD over tracked ring history at peak bin (oldest -> newest).
        let mut mean_slope = 0.0_f64;
        let mut imsd = 999.0_f64;
        if self.history_count >= self.n_history {
            let oldest = self.history_write; // ring is full, write cursor points to oldest slot
            for i in 0..self.n_history {
                let slot = (oldest + i) % self.n_history;
                self.hist_vals[i] = self.history_ring[slot * self.n_bins + k_peak];
            }
            let n_slopes = (self.n_history - 1) as f64;
            let mut sum_s = 0.0_f64;
            for i in 0..(self.n_history - 1) {
                sum_s += self.hist_vals[i + 1] - self.hist_vals[i];
            }
            mean_slope = sum_s / n_slopes;
            let mut var_s = 0.0_f64;
            for i in 0..(self.n_history - 1) {
                let d = (self.hist_vals[i + 1] - self.hist_vals[i]) - mean_slope;
                var_s += d * d;
            }
            imsd = (var_s / n_slopes).sqrt();
        }

        self.last_metrics = HowlingMetrics {
            papr_db: papr,
            phpr_db: phpr,
            imsd_db: imsd,
            mean_slope_db: mean_slope,
            peak_freq_hz: self.freqs[k_peak],
            peak_db,
        };

        if self.history_count >= self.n_history
            && peak_db >= self.min_peak_db
            && papr >= self.papr_db
            && phpr >= self.phpr_db
            && mean_slope >= self.min_slope_db
            && imsd <= self.imsd_max_db
        {
            self.tripped = true;
            self.trip_sample = Some(self.samples_processed);
            self.trip_time_ms = Some(1000.0 * self.samples_processed as f64 / self.fs as f64);
            self.trip_freq_hz = Some(self.freqs[k_peak]);
        }
        self.tripped
    }
}
