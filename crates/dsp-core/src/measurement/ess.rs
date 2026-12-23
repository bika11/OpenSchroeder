//! Novak-synchronized Farina ESS, deconvolution, harmonic/THD separation, and MESM.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::{half_hann_fade, irfft_f64, next_pow2, rfft_f64, tukey_window, argmax_abs, EPS};

/// Metadata describing a Novak-synchronized exponential sine sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EssMeta {
    pub l: f64,
    pub t_s: f64,
    pub f1: f64,
    pub f2: f64,
    pub fs: u32,
    pub peak_amp: f64,
    pub n_samples: usize,
    pub n_fade_in: usize,
    pub n_fade_out: usize,
}

/// Output of Farina harmonic impulse response separation and THD estimation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HarmonicsThdResult {
    pub peak_idx: usize,
    pub harmonics: Vec<Vec<f64>>,
    pub harmonic_indices: Vec<isize>,
    pub harmonic_lags_s: Vec<f64>,
    /// Ratios for harmonics `k = 2..=n_harmonics` (index 0 corresponds to `k = 2`).
    pub harmonic_ratios: Vec<f64>,
    /// Levels in dB for harmonics `k = 2..=n_harmonics`.
    pub harmonic_levels_db: Vec<f64>,
    pub thd_ratio: f64,
    pub thd_percent: f64,
    pub thd_db: f64,
    pub freqs_hz: Vec<f64>,
    pub thd_spectrum: Vec<f64>,
    pub harmonic_spectra_db: Vec<Vec<f64>>,
}

/// Re-synthesize the unwindowed Novak ESS directly from metadata.
pub fn synthesize_unwindowed_ess(meta: &EssMeta) -> Vec<f64> {
    let fs = meta.fs as f64;
    let two_pi_f1_l = 2.0 * PI * meta.f1 * meta.l;
    (0..meta.n_samples)
        .map(|n| {
            let t = n as f64 / fs;
            let phase = two_pi_f1_l * (t / meta.l).exp_m1();
            meta.peak_amp * phase.sin()
        })
        .collect()
}

/// Generate a Novak-synchronized Farina exponential sine sweep (ESS).
///
/// Enforces `L = round(f1 * nominal_duration / ln(f2 / f1)) / f1` and
/// `T = L * ln(f2 / f1)` so the sweep completes an exact integer number of cycles.
pub fn generate_novak_ess(
    fs: u32,
    f1: f64,
    f2: f64,
    nominal_duration: f64,
    peak_amp: f64,
) -> (Vec<f64>, EssMeta) {
    assert!(fs > 0, "fs must be positive");
    assert!(
        f1 > 0.0 && f2 > f1 && f2 < 0.5 * fs as f64,
        "invalid sweep band: f1={f1}, f2={f2}, fs={fs}"
    );
    assert!(nominal_duration > 0.0, "nominal_duration must be positive");
    assert!(peak_amp > 0.0 && peak_amp <= 1.0, "peak_amp must be in (0, 1]");

    let ln_ratio = (f2 / f1).ln();
    let cycles_int = ((f1 * nominal_duration / ln_ratio).round() as usize).max(1);
    let l = cycles_int as f64 / f1;
    let t_s = l * ln_ratio;
    let n_samples = (t_s * fs as f64).round() as usize;

    let fs_f = fs as f64;
    let two_pi_f1_l = 2.0 * PI * f1 * l;
    let t_in = (0.010_f64.max(2.0 / f1)).min(0.25 * t_s);
    let t_out = 0.005_f64.min(0.10 * t_s);
    let n_in = (t_in * fs_f).round() as usize;
    let n_out = (t_out * fs_f).round() as usize;
    let fade = half_hann_fade(n_samples, n_in, n_out);

    let x: Vec<f64> = (0..n_samples)
        .map(|n| {
            let t = n as f64 / fs_f;
            let phase = two_pi_f1_l * (t / l).exp_m1();
            peak_amp * phase.sin() * fade[n]
        })
        .collect();

    let meta = EssMeta {
        l,
        t_s,
        f1,
        f2,
        fs,
        peak_amp,
        n_samples,
        n_fade_in: n_in,
        n_fade_out: n_out,
    };
    (x, meta)
}

/// Build the discrete-time Farina inverse filter with `-6.02 dB/oct` decay.
///
/// Uses the exact discrete-convolution normalization (L-20261223-02):
/// `4 * f2 / (A0^2 * L * fs^2) * exp(-n / (L * fs)) * x_unwin[N - 1 - n]`.
pub fn build_farina_inverse(x_unwin: Option<&[f64]>, meta: &EssMeta) -> Vec<f64> {
    let synthesized;
    let x_arr = match x_unwin {
        Some(slice) => slice,
        None => {
            synthesized = synthesize_unwindowed_ess(meta);
            &synthesized
        }
    };

    let fs = meta.fs as f64;
    let scale = (4.0 * meta.f2) / (meta.peak_amp * meta.peak_amp * meta.l * fs * fs);
    let l_fs = meta.l * fs;
    let n_x = x_arr.len();

    (0..n_x)
        .map(|n| {
            let env = (-(n as f64) / l_fs).exp();
            scale * env * x_arr[n_x - 1 - n]
        })
        .collect()
}

/// Deconvolve recorded sweep `y` with inverse filter `inv` via zero-padded linear FFT convolution.
pub fn deconvolve_ess(y: &[f64], inv: &[f64]) -> (Vec<f64>, usize) {
    assert!(!y.is_empty() && !inv.is_empty(), "inputs must be non-empty");
    let n_lin = y.len() + inv.len() - 1;
    let nfft = next_pow2(n_lin);
    let sy = rfft_f64(y, nfft);
    let si = rfft_f64(inv, nfft);
    let prod: Vec<_> = sy.iter().zip(si.iter()).map(|(a, b)| a * b).collect();
    let mut ir = irfft_f64(&prod, nfft);
    ir.truncate(n_lin);
    let peak_idx = argmax_abs(&ir);
    (ir, peak_idx)
}

/// Linear interpolation on uniformly spaced ascending array `xp`.
fn linear_interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if xp.is_empty() {
        return 0.0;
    }
    if x <= xp[0] {
        return fp[0];
    }
    let last = xp.len() - 1;
    if x >= xp[last] {
        return fp[last];
    }
    let idx = xp.partition_point(|&v| v < x);
    let i0 = idx - 1;
    let i1 = idx;
    let t = (x - xp[i0]) / (xp[i1] - xp[i0]).max(EPS);
    fp[i0] * (1.0 - t) + fp[i1] * t
}

/// Separate Farina harmonic impulse responses `h_1..h_K` and estimate THD.
pub fn estimate_harmonics_thd(
    ir: &[f64],
    meta: &EssMeta,
    n_harmonics: usize,
) -> HarmonicsThdResult {
    assert!(n_harmonics >= 2, "n_harmonics must be >= 2");
    assert!(!ir.is_empty(), "ir must be non-empty");

    let fs = meta.fs as f64;
    let l = meta.l;
    let f1 = meta.f1;
    let f2 = meta.f2;

    let peak_idx = argmax_abs(ir);
    let centers: Vec<isize> = (1..=n_harmonics)
        .map(|k| peak_idx as isize - (l * (k as f64).ln() * fs).round() as isize)
        .collect();
    let harmonic_lags_s: Vec<f64> = (1..=n_harmonics).map(|k| -l * (k as f64).ln()).collect();

    let mut harmonics = Vec::with_capacity(n_harmonics);
    for k in 1..=n_harmonics {
        let c = centers[k - 1];
        let (half_left, half_right) = if k == 1 {
            let hl = ((0.35 * l * 2.0_f64.ln() * fs).round() as isize)
                .min((0.05 * fs).round() as isize)
                .min(c.max(0));
            let hr = ((0.5 * fs).round() as isize).min((ir.len() as isize - 1 - c).max(0));
            (hl, hr)
        } else {
            let gap_right = (centers[k - 2] - c).max(0);
            let gap_left = if k < n_harmonics {
                (c - centers[k]).max(0)
            } else {
                gap_right
            };
            let hr = ((0.45 * gap_right as f64).round() as isize)
                .min((0.25 * fs).round() as isize)
                .max(1);
            let hl = ((0.45 * gap_left as f64).round() as isize)
                .min((0.25 * fs).round() as isize)
                .max(1);
            (hl, hr)
        };

        let lo = (c - half_left).max(0) as usize;
        let hi = (c + half_right + 1).clamp(0, ir.len() as isize) as usize;
        let seg = if hi > lo {
            let taper = tukey_window(hi - lo, 0.1);
            ir[lo..hi]
                .iter()
                .zip(taper.iter())
                .map(|(v, w)| v * w)
                .collect()
        } else {
            Vec::new()
        };
        harmonics.push(seg);
    }

    let max_len = harmonics.iter().map(|h| h.len()).max().unwrap_or(0);
    let nfft = next_pow2(max_len.max(8192));
    let df = fs / nfft as f64;
    let n_bins = nfft / 2 + 1;
    let freqs: Vec<f64> = (0..n_bins).map(|i| i as f64 * df).collect();

    let h1_mag: Vec<f64> = rfft_f64(&harmonics[0], nfft)
        .into_iter()
        .map(|c| c.norm())
        .collect();

    let mut f_exc_lo = (2.0 * f1).max(50.0);
    let mut f_exc_hi = (f2 / (n_harmonics as f64 * 1.15)).min(2000.0);
    if f_exc_hi <= f_exc_lo {
        f_exc_lo = (f1 * 1.2).max(freqs.get(1).copied().unwrap_or(1.0));
        f_exc_hi = (f_exc_lo * 1.5).max(f2 / (n_harmonics as f64 * 1.1));
    }

    let mut f_exc = Vec::new();
    let mut h1_ref = Vec::new();
    for (i, &f) in freqs.iter().enumerate() {
        if f >= f_exc_lo && f <= f_exc_hi {
            f_exc.push(f);
            h1_ref.push(h1_mag[i].max(EPS));
        }
    }

    let h1_rms = (h1_ref.iter().map(|v| v * v).sum::<f64>() / f_exc.len().max(1) as f64).sqrt();

    let mut harmonic_ratios = Vec::with_capacity(n_harmonics - 1);
    let mut harmonic_levels_db = Vec::with_capacity(n_harmonics - 1);
    let mut harmonic_spectra_db = Vec::with_capacity(n_harmonics - 1);
    let mut thd_sq_spec = vec![0.0_f64; f_exc.len()];

    for k in 2..=n_harmonics {
        let hk_mag: Vec<f64> = rfft_f64(&harmonics[k - 1], nfft)
            .into_iter()
            .map(|c| c.norm())
            .collect();
        let mut hk_sq_sum = 0.0_f64;
        let mut spec_db = Vec::with_capacity(f_exc.len());
        for (idx, &fe) in f_exc.iter().enumerate() {
            let hk_val = linear_interp(k as f64 * fe, &freqs, &hk_mag);
            hk_sq_sum += hk_val * hk_val;
            let sr = hk_val / h1_ref[idx];
            spec_db.push(20.0 * sr.max(EPS).log10());
            thd_sq_spec[idx] += sr * sr;
        }
        let hk_rms = (hk_sq_sum / f_exc.len().max(1) as f64).sqrt();
        let ratio = hk_rms / h1_rms.max(EPS);
        harmonic_ratios.push(ratio);
        harmonic_levels_db.push(20.0 * ratio.max(EPS).log10());
        harmonic_spectra_db.push(spec_db);
    }

    let thd_ratio = harmonic_ratios.iter().map(|r| r * r).sum::<f64>().sqrt();
    let thd_db = 20.0 * thd_ratio.max(EPS).log10();
    let thd_spectrum: Vec<f64> = thd_sq_spec.into_iter().map(|v| v.sqrt()).collect();

    HarmonicsThdResult {
        peak_idx,
        harmonics,
        harmonic_indices: centers,
        harmonic_lags_s,
        harmonic_ratios,
        harmonic_levels_db,
        thd_ratio,
        thd_percent: 100.0 * thd_ratio,
        thd_db,
        freqs_hz: f_exc,
        thd_spectrum,
        harmonic_spectra_db,
    }
}

/// Generate staggered multi-channel MESM sweeps (Majdak et al., JAES 2007).
///
/// Returns `(tx_matrix, offsets_samples)` with channel `k` starting at
/// `offsets_samples[k] = k * ceil(ir_len_s * fs)`.
pub fn generate_mesm_staggered(
    ess: &[f64],
    meta: &EssMeta,
    n_channels: usize,
    ir_len_s: f64,
) -> (Vec<Vec<f64>>, Vec<usize>) {
    assert!(n_channels >= 1, "n_channels must be >= 1");
    assert!(ir_len_s > 0.0, "ir_len_s must be positive");
    let fs = meta.fs as f64;
    let tau1 = (ir_len_s * fs).ceil() as usize;
    let offsets: Vec<usize> = (0..n_channels).map(|k| k * tau1).collect();
    let total_len = ess.len() + offsets[n_channels - 1] + tau1;

    let mut tx = Vec::with_capacity(n_channels);
    for &off in &offsets {
        let mut ch = vec![0.0_f64; total_len];
        ch[off..off + ess.len()].copy_from_slice(ess);
        tx.push(ch);
    }
    (tx, offsets)
}

/// Deconvolve a single-pass MESM recording into per-channel impulse responses.
pub fn deconvolve_mesm(y: &[f64], inv: &[f64], offsets_samples: &[usize]) -> Vec<Vec<f64>> {
    assert!(!offsets_samples.is_empty(), "offsets_samples must be non-empty");
    let (ir_full, _) = deconvolve_ess(y, inv);
    let base = inv.len() - 1;
    let n_ch = offsets_samples.len();
    let slice_len = if n_ch >= 2 {
        offsets_samples[1].saturating_sub(offsets_samples[0]).max(1)
    } else {
        ir_full.len().saturating_sub(base).max(1)
    };

    let mut irs = Vec::with_capacity(n_ch);
    for &off in offsets_samples {
        let start = base + off;
        let end = start + slice_len;
        let mut ch_ir = vec![0.0_f64; slice_len];
        if start < ir_full.len() && end > 0 {
            let src_lo = start;
            let src_hi = end.min(ir_full.len());
            let copy_len = src_hi - src_lo;
            ch_ir[..copy_len].copy_from_slice(&ir_full[src_lo..src_hi]);
        }
        irs.push(ch_ir);
    }
    irs
}
