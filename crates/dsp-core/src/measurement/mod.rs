//! Pure-Rust acoustic measurement, bioacoustics, and array DSP (Spec 0001).
//!
//! Clean-room `f64` implementation of:
//! - Novak-synchronized Farina exponential sine sweep (ESS) & deconvolution
//! - Dual-chirp asynchronous clock-drift estimation & `rubato::SincFixedIn` resampling
//! - Lucky MMM coherence-gated & Winsorized sigma-clipped spectral aggregation
//! - 5-stage corrupted-capture rejection
//! - MESM simultaneous staggered multi-channel sweeps
//! - Klippel/Seidel BSR rattle detection & lag-offset ranging
//! - van Waterschoot & Moonen howling safety interlock (`< 30 ms`, zero-alloc hot path)
//! - Exact 6-step Lundeby (1995) truncation & ISO 3382-1 Schroeder metrics
//! - Dual-channel LTW `H1` transfer function with GCC-PHAT alignment
//! - 2-mic DMA WNG-regularized virtual Fig-8 & ISO 3382-1 `J_LF` (`LF80`)

pub mod acoustics;
pub mod diagnostics;
pub mod drift;
pub mod ess;
pub mod quality;
#[cfg(test)]
mod tests;

pub use acoustics::*;
pub use diagnostics::*;
pub use drift::*;
pub use ess::*;
pub use quality::*;

use nalgebra::ComplexField;
use realfft::RealFftPlanner;
use rustfft::num_complex::Complex;
use rustfft::FftPlanner;
use std::f64::consts::PI;

/// Default speed of sound in dry air at ~20 °C (m/s).
pub const SPEED_OF_SOUND_M_S: f64 = 343.0;
/// Numerical floor avoiding log10(0) and division by zero.
pub const EPS: f64 = 1e-18;

/// Smallest power of 2 `>= max(n, 1)`.
#[inline]
pub(crate) fn next_pow2(n: usize) -> usize {
    n.max(1).next_power_of_two()
}

/// Real forward FFT zero-padded/truncated to length `nfft`.
pub(crate) fn rfft_f64(x: &[f64], nfft: usize) -> Vec<Complex<f64>> {
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(nfft);
    let mut input = vec![0.0_f64; nfft];
    let copy_len = x.len().min(nfft);
    input[..copy_len].copy_from_slice(&x[..copy_len]);
    let mut output = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    r2c.process_with_scratch(&mut input, &mut output, &mut scratch)
        .expect("realfft forward failed");
    output
}

/// Real inverse FFT of length `nfft`, normalized by `1 / nfft`.
pub(crate) fn irfft_f64(spec: &[Complex<f64>], nfft: usize) -> Vec<f64> {
    let mut planner = RealFftPlanner::<f64>::new();
    let c2r = planner.plan_fft_inverse(nfft);
    let mut input = c2r.make_input_vec();
    let copy_len = spec.len().min(input.len());
    input[..copy_len].copy_from_slice(&spec[..copy_len]);
    if let Some(first) = input.first_mut() {
        first.im = 0.0;
    }
    if nfft % 2 == 0 {
        if let Some(last) = input.last_mut() {
            last.im = 0.0;
        }
    }
    let mut output = c2r.make_output_vec();
    let mut scratch = c2r.make_scratch_vec();
    c2r.process_with_scratch(&mut input, &mut output, &mut scratch)
        .expect("realfft inverse failed");
    let inv_n = 1.0 / nfft as f64;
    for v in &mut output {
        *v *= inv_n;
    }
    output
}

/// Analytic signal envelope `|hilbert(x)|` using `rustfft`.
pub(crate) fn hilbert_envelope(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mut planner = FftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(n);
    let inv = planner.plan_fft_inverse(n);
    let mut buf: Vec<Complex<f64>> = x.iter().map(|&v| Complex::new(v, 0.0)).collect();
    fwd.process(&mut buf);

    if n % 2 == 0 {
        for v in &mut buf[1..n / 2] {
            *v *= 2.0;
        }
        for v in &mut buf[(n / 2 + 1)..] {
            *v = Complex::new(0.0, 0.0);
        }
    } else {
        for v in &mut buf[1..((n + 1) / 2)] {
            *v *= 2.0;
        }
        for v in &mut buf[((n + 1) / 2)..] {
            *v = Complex::new(0.0, 0.0);
        }
    }

    inv.process(&mut buf);
    let inv_n = 1.0 / n as f64;
    buf.into_iter().map(|c| c.norm() * inv_n).collect()
}

/// Unit window with half-Hann fade-in and fade-out.
pub(crate) fn half_hann_fade(n_samples: usize, n_in: usize, n_out: usize) -> Vec<f64> {
    let mut win = vec![1.0_f64; n_samples];
    if n_in > 0 {
        let m = n_in.min(n_samples);
        for (k, w) in win.iter_mut().take(m).enumerate() {
            *w *= 0.5 * (1.0 - (PI * k as f64 / m as f64).cos());
        }
    }
    if n_out > 0 {
        let m = n_out.min(n_samples);
        let start = n_samples - m;
        for (k, w) in win[start..].iter_mut().enumerate() {
            *w *= 0.5 * (1.0 + (PI * (k as f64 + 1.0) / m as f64).cos());
        }
    }
    win
}

/// Periodic Hann window (`sym = false`, matching `scipy.signal.windows.hann(n, sym=False)`).
pub(crate) fn hann_periodic(n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    (0..n)
        .map(|k| 0.5 * (1.0 - (2.0 * PI * k as f64 / n as f64).cos()))
        .collect()
}

/// Symmetric Tukey window (`scipy.signal.windows.tukey(n, alpha)`).
pub(crate) fn tukey_window(n: usize, alpha: f64) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 || alpha <= 0.0 {
        return vec![1.0; n];
    }
    if alpha >= 1.0 {
        return (0..n)
            .map(|k| 0.5 * (1.0 - (2.0 * PI * k as f64 / (n - 1) as f64).cos()))
            .collect();
    }
    let width = alpha * (n - 1) as f64 / 2.0;
    (0..n)
        .map(|k| {
            let kf = k as f64;
            if kf < width {
                0.5 * (1.0 + (PI * (2.0 * kf / (alpha * (n - 1) as f64) - 1.0)).cos())
            } else if kf <= (n - 1) as f64 * (1.0 - alpha / 2.0) {
                1.0
            } else {
                0.5 * (1.0
                    + (PI * (2.0 * kf / (alpha * (n - 1) as f64) - 2.0 / alpha + 1.0)).cos())
            }
        })
        .collect()
}

/// 3-point parabolic sub-sample peak refinement around index `idx`.
pub(crate) fn parabolic_peak(y: &[f64], idx: usize) -> f64 {
    if idx == 0 || idx + 1 >= y.len() {
        return idx as f64;
    }
    let ym = y[idx - 1];
    let y0 = y[idx];
    let yp = y[idx + 1];
    let denom = ym - 2.0 * y0 + yp;
    if denom.abs() < 1e-30 {
        return idx as f64;
    }
    let delta = (0.5 * (ym - yp) / denom).clamp(-0.5, 0.5);
    idx as f64 + delta
}

/// Normalized cardinal sine `sin(pi * x) / (pi * x)`.
#[inline]
pub(crate) fn sinc_norm(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// 16× local windowed-sinc upsampling followed by 3-point parabolic peak fit.
pub(crate) fn sinc_parabolic_peak(y: &[f64], idx: usize, factor: usize, half_span: usize) -> f64 {
    let lo = idx.saturating_sub(half_span);
    let hi = (idx + half_span + 1).min(y.len());
    if hi - lo < 5 {
        return parabolic_peak(y, idx);
    }
    let seg = &y[lo..hi];
    let center = (idx - lo) as f64;
    let q_start = (center - 1.5).max(0.0);
    let q_end = (center + 1.5).min((seg.len() - 1) as f64);
    let n_q = 3 * factor + 1;
    let dt = if n_q > 1 {
        (q_end - q_start) / (n_q - 1) as f64
    } else {
        1.0
    };
    let span2 = (2 * half_span) as f64;

    let mut vals = Vec::with_capacity(n_q);
    for q in 0..n_q {
        let tq = q_start + q as f64 * dt;
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (i, &s) in seg.iter().enumerate() {
            let diff = tq - i as f64;
            let u = ((diff + half_span as f64) / span2).clamp(0.0, 1.0);
            let win = 0.5 * (1.0 - (2.0 * PI * u).cos());
            let w = sinc_norm(diff) * win;
            num += w * s;
            den += w;
        }
        vals.push(num / den.max(EPS));
    }

    let (j, _) = vals
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or((0, &0.0));
    let t_ref = parabolic_peak(&vals, j);
    lo as f64 + q_start + t_ref * dt
}

/// Slice a 1D signal into overlapping frames of length `frame_len` with step `hop`.
pub(crate) fn frame_1d(x: &[f64], frame_len: usize, hop: usize) -> Vec<Vec<f64>> {
    let hop = hop.max(1);
    if x.len() < frame_len {
        let mut padded = vec![0.0_f64; frame_len];
        padded[..x.len()].copy_from_slice(x);
        return vec![padded];
    }
    let n_frames = 1 + (x.len() - frame_len) / hop;
    (0..n_frames)
        .map(|i| {
            let s = i * hop;
            x[s..s + frame_len].to_vec()
        })
        .collect()
}

/// Median of a slice (ignores NaNs). Returns `f64::NAN` if empty/all-NaN.
pub(crate) fn median_f64(values: &[f64]) -> f64 {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return f64::NAN;
    }
    finite.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = finite.len() / 2;
    if finite.len() % 2 == 1 {
        finite[mid]
    } else {
        0.5 * (finite[mid - 1] + finite[mid])
    }
}

/// Linear-interpolated percentile `p` in `[0, 100]` (matches `np.percentile`).
pub(crate) fn percentile_f64(values: &[f64], p: f64) -> f64 {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return 0.0;
    }
    finite.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if finite.len() == 1 {
        return finite[0];
    }
    let pos = (p.clamp(0.0, 100.0) / 100.0) * (finite.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(finite.len() - 1);
    let frac = pos - lo as f64;
    finite[lo] * (1.0 - frac) + finite[hi] * frac
}

/// Unbiased Fisher excess kurtosis (`scipy.stats.kurtosis(x, fisher=True, bias=False)`).
pub(crate) fn excess_kurtosis_unbiased(x: &[f64]) -> f64 {
    let n = x.len();
    if n <= 3 {
        return 0.0;
    }
    let nf = n as f64;
    let mean = x.iter().sum::<f64>() / nf;
    let mut m2 = 0.0_f64;
    let mut m4 = 0.0_f64;
    for &v in x {
        let d = v - mean;
        let d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    m2 /= nf;
    m4 /= nf;
    if m2 <= 1e-30 {
        return 0.0;
    }
    let g2 = m4 / (m2 * m2) - 3.0;
    ((nf - 1.0) / ((nf - 2.0) * (nf - 3.0))) * ((nf + 1.0) * g2 + 6.0)
}

/// Index of maximum absolute value in `x`.
#[inline]
pub(crate) fn argmax_abs(x: &[f64]) -> usize {
    let mut best_i = 0_usize;
    let mut best_v = -1.0_f64;
    for (i, &v) in x.iter().enumerate() {
        let a = v.abs();
        if a > best_v {
            best_v = a;
            best_i = i;
        }
    }
    best_i
}

/// Index of maximum value in `x`.
#[inline]
pub(crate) fn argmax_val(x: &[f64]) -> usize {
    let mut best_i = 0_usize;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// Single normalized biquad section `[b0, b1, b2, a1, a2]` with `a0 = 1`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BiquadSection {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

/// Design a 4th-order Butterworth digital bandpass filter as 4 cascaded biquads
/// using the exact analog LP→BP transform + bilinear transform with pre-warping.
pub(crate) fn butterworth_bandpass_sos(order: usize, flo_hz: f64, fhi_hz: f64, fs: f64) -> Vec<BiquadSection> {
    let w1 = 2.0 * fs * (PI * flo_hz / fs).tan();
    let w2 = 2.0 * fs * (PI * fhi_hz / fs).tan();
    let w0 = (w1 * w2).sqrt();
    let bw = w2 - w1;
    let two_fs = 2.0 * fs;

    // Collect normalized analog low-pass poles in the left half-plane.
    let mut sections = Vec::with_capacity(order);
    let mut poles_bp: Vec<nalgebra::Complex<f64>> = Vec::with_capacity(2 * order);

    for k in 0..order {
        let theta = PI * (2 * k + order + 1) as f64 / (2 * order) as f64;
        let pk = nalgebra::Complex::new(theta.cos(), theta.sin());
        let half = pk * (0.5 * bw);
        let disc = (half * half - nalgebra::Complex::new(w0 * w0, 0.0)).sqrt();
        poles_bp.push(half + disc);
        poles_bp.push(half - disc);
    }

    // Group conjugate pairs (positive imag with negative imag).
    let mut used = vec![false; poles_bp.len()];
    let mut real_poles = Vec::new();
    for i in 0..poles_bp.len() {
        if used[i] {
            continue;
        }
        let p = poles_bp[i];
        if p.im.abs() < 1e-12 {
            used[i] = true;
            real_poles.push(p.re);
            continue;
        }
        // Find closest conjugate
        let mut conj_idx = None;
        let mut best_dist = f64::INFINITY;
        for j in (i + 1)..poles_bp.len() {
            if used[j] {
                continue;
            }
            let d = (poles_bp[j] - p.conj()).norm();
            if d < best_dist {
                best_dist = d;
                conj_idx = Some(j);
            }
        }
        used[i] = true;
        if let Some(j) = conj_idx {
            used[j] = true;
            let q = poles_bp[j];
            // Bilinear map of conjugate pair (p, q) + one zero at s=0 (z=+1) and one at s=inf (z=-1)
            let zp = (nalgebra::Complex::new(two_fs, 0.0) + p)
                / (nalgebra::Complex::new(two_fs, 0.0) - p);
            let zq = (nalgebra::Complex::new(two_fs, 0.0) + q)
                / (nalgebra::Complex::new(two_fs, 0.0) - q);
            let a1 = -(zp + zq).re;
            let a2 = (zp * zq).re;
            sections.push(BiquadSection {
                b0: 1.0,
                b1: 0.0,
                b2: -1.0,
                a1,
                a2,
            });
        } else {
            real_poles.push(p.re);
        }
    }

    // Pair any remaining real poles (unlikely for even bandpass).
    let mut idx = 0;
    while idx + 1 < real_poles.len() {
        let p1 = real_poles[idx];
        let p2 = real_poles[idx + 1];
        let z1 = (two_fs + p1) / (two_fs - p1);
        let z2 = (two_fs + p2) / (two_fs - p2);
        sections.push(BiquadSection {
            b0: 1.0,
            b1: 0.0,
            b2: -1.0,
            a1: -(z1 + z2),
            a2: z1 * z2,
        });
        idx += 2;
    }

    // Normalize overall gain to 1.0 at geometric center frequency f0 = sqrt(flo * fhi).
    let f0 = (flo_hz * fhi_hz).sqrt();
    let omega0 = 2.0 * PI * f0 / fs;
    let ejw = nalgebra::Complex::new(omega0.cos(), -omega0.sin());
    let ej2w = ejw * ejw;
    let mut h_total = nalgebra::Complex::new(1.0, 0.0);
    for s in &sections {
        let num = nalgebra::Complex::new(s.b0, 0.0) + ejw * s.b1 + ej2w * s.b2;
        let den = nalgebra::Complex::new(1.0, 0.0) + ejw * s.a1 + ej2w * s.a2;
        h_total *= num / den;
    }
    let gain_inv = 1.0 / h_total.norm().max(EPS);
    let per_sec = gain_inv.powf(1.0 / sections.len().max(1) as f64);
    for s in &mut sections {
        s.b0 *= per_sec;
        s.b1 *= per_sec;
        s.b2 *= per_sec;
    }
    sections
}

/// Apply cascaded Direct-Form II Transposed SOS filter forward.
pub(crate) fn sosfilt(sos: &[BiquadSection], x: &[f64]) -> Vec<f64> {
    let mut y = x.to_vec();
    for s in sos {
        let mut z1 = 0.0_f64;
        let mut z2 = 0.0_f64;
        for sample in &mut y {
            let xi = *sample;
            let yi = s.b0 * xi + z1;
            z1 = s.b1 * xi - s.a1 * yi + z2;
            z2 = s.b2 * xi - s.a2 * yi;
            *sample = yi;
        }
    }
    y
}

/// Zero-phase forward-backward SOS filtering with odd reflection padding.
pub(crate) fn sosfiltfilt(sos: &[BiquadSection], x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let pad = 3 * (2 * sos.len() + 1);
    if n <= pad + 1 {
        return sosfilt(sos, x);
    }
    let mut ext = Vec::with_capacity(n + 2 * pad);
    let x0 = x[0];
    for i in (1..=pad).rev() {
        ext.push(2.0 * x0 - x[i]);
    }
    ext.extend_from_slice(x);
    let xn = x[n - 1];
    for i in 1..=pad {
        ext.push(2.0 * xn - x[n - 1 - i]);
    }

    let mut fwd = sosfilt(sos, &ext);
    fwd.reverse();
    let mut bwd = sosfilt(sos, &fwd);
    bwd.reverse();
    bwd[pad..pad + n].to_vec()
}
