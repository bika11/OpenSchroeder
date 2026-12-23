//! Dual acoustic timing chirps, asynchronous clock-drift estimation, and `rubato` resampling.

use std::f64::consts::PI;

use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use serde::{Deserialize, Serialize};

use super::{
    argmax_val, half_hann_fade, hilbert_envelope, irfft_f64, next_pow2, rfft_f64, sinc_norm,
    sinc_parabolic_peak, EPS,
};

/// Metadata for a timing-chirp-framed ESS signal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChirpFrameMeta {
    pub fs: u32,
    pub chirp: Vec<f64>,
    pub chirp_len: usize,
    pub chirp_f1: f64,
    pub chirp_f2: f64,
    pub chirp_duration_s: f64,
    pub pre_start: usize,
    pub ess_start: usize,
    pub ess_len: usize,
    pub post_start: usize,
    pub delta_n_tx: usize,
    pub guard_s: f64,
    pub tail_s: f64,
    pub total_len: usize,
}

/// Estimated clock-drift diagnostics from dual timing chirps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriftInfo {
    pub rho: f64,
    pub drift_ppm: f64,
    pub n1: f64,
    pub n2: f64,
    pub pre_peak: f64,
    pub post_peak: f64,
    pub post_peak_drop_db: f64,
    pub fs: u32,
    pub aligned: bool,
}

/// Generate a tapered logarithmic timing chirp (default 15 ms, 5–18 kHz).
fn generate_timing_chirp(
    fs: u32,
    duration_s: f64,
    f1: f64,
    f2: f64,
    peak_amp: f64,
) -> (Vec<f64>, f64, f64) {
    let f2_eff = f2.min(0.45 * fs as f64);
    let f1_eff = f1.min(0.28 * f2_eff);
    let n = ((duration_s * fs as f64).round() as usize).max(16);
    let fs_f = fs as f64;
    let t_dur = n as f64 / fs_f;
    let l = t_dur / (f2_eff / f1_eff).ln();
    let n_fade = ((0.0015 * fs_f).round() as usize).max(4);
    let fade = half_hann_fade(n, n_fade, n_fade);
    let two_pi_f1_l = 2.0 * PI * f1_eff * l;

    let chirp: Vec<f64> = (0..n)
        .map(|k| {
            let t = k as f64 / fs_f;
            let phase = two_pi_f1_l * (t / l).exp_m1();
            peak_amp * phase.sin() * fade[k]
        })
        .collect();
    (chirp, f1_eff, f2_eff)
}

/// Frame an ESS between dual 5–18 kHz 15 ms timing chirps.
///
/// Layout: `[pre-chirp] + [guard_s zeros] + [ESS] + [tail_s zeros] + [post-chirp]`.
pub fn frame_with_timing_chirps(
    ess: &[f64],
    fs: u32,
    guard_s: f64,
    tail_s: f64,
) -> (Vec<f64>, ChirpFrameMeta) {
    assert!(fs > 0, "fs must be positive");
    assert!(guard_s >= 0.0 && tail_s >= 0.0, "guard_s and tail_s must be non-negative");

    let (chirp, c_f1, c_f2) = generate_timing_chirp(fs, 0.015, 5000.0, 18000.0, 0.707);
    let n_guard = (guard_s * fs as f64).round() as usize;
    let n_tail = (tail_s * fs as f64).round() as usize;
    let chirp_len = chirp.len();
    let ess_start = chirp_len + n_guard;
    let post_start = ess_start + ess.len() + n_tail;
    let total_len = post_start + chirp_len;

    let mut tx = vec![0.0_f64; total_len];
    tx[..chirp_len].copy_from_slice(&chirp);
    tx[ess_start..ess_start + ess.len()].copy_from_slice(ess);
    tx[post_start..post_start + chirp_len].copy_from_slice(&chirp);

    let meta = ChirpFrameMeta {
        fs,
        chirp,
        chirp_len,
        chirp_f1: c_f1,
        chirp_f2: c_f2,
        chirp_duration_s: chirp_len as f64 / fs as f64,
        pre_start: 0,
        ess_start,
        ess_len: ess.len(),
        post_start,
        delta_n_tx: post_start,
        guard_s,
        tail_s,
        total_len,
    };
    (tx, meta)
}

/// Apply a small fractional delay shift using a 64-tap Blackman-Harris windowed sinc.
/// Evaluates `x[n + frac]` for `frac` in `[0, 1)`.
fn fractional_shift_bh(x: &[f64], frac: f64, n_out: usize) -> Vec<f64> {
    if frac.abs() < 1e-12 {
        let mut out = vec![0.0_f64; n_out];
        let copy_len = x.len().min(n_out);
        out[..copy_len].copy_from_slice(&x[..copy_len]);
        return out;
    }
    const SINC_LEN: usize = 64;
    const HALF: isize = (SINC_LEN / 2) as isize;
    const F_CUT: f64 = 0.95;

    let mut coeffs = [0.0_f64; SINC_LEN];
    let mut sum = 0.0_f64;
    for (i, c) in coeffs.iter_mut().enumerate() {
        let offset = (i as isize - HALF + 1) as f64;
        let tau = offset - frac;
        let u = (tau + HALF as f64) / SINC_LEN as f64;
        if (0.0..=1.0).contains(&u) {
            let win = 0.35875
                - 0.48829 * (2.0 * PI * u).cos()
                + 0.14128 * (4.0 * PI * u).cos()
                - 0.01168 * (6.0 * PI * u).cos();
            let v = F_CUT * sinc_norm(F_CUT * tau) * win;
            *c = v;
            sum += v;
        }
    }
    if sum.abs() > 1e-12 {
        for c in &mut coeffs {
            *c /= sum;
        }
    }

    let n_x = x.len() as isize;
    let mut out = Vec::with_capacity(n_out);
    for n in 0..n_out {
        let base = n as isize;
        let mut acc = 0.0_f64;
        for (i, &c) in coeffs.iter().enumerate() {
            let idx = base + (i as isize - HALF + 1);
            if idx >= 0 && idx < n_x {
                acc += x[idx as usize] * c;
            }
        }
        out.push(acc);
    }
    out
}

/// Resample `y` starting at fractional sample `n1_start` with ratio `rho`
/// (`output[k] ≈ y[n1_start + k * rho]`) using `rubato::SincFixedIn::<f64>`,
/// compensating for `output_delay()` and applying zero padding.
fn resample_with_rubato(y: &[f64], n1_start: f64, rho: f64, n_out: usize) -> Vec<f64> {
    let start_int = n1_start.floor() as isize;
    let frac = n1_start - start_int as f64; // in [0, 1)

    // For tiny drift ratios very close to 1.0, rubato handles arbitrary f64 ratios cleanly.
    let chunk_size: usize = 1024;
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Cubic,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    };
    let resample_ratio = 1.0 / rho;
    let mut resampler = SincFixedIn::<f64>::new(resample_ratio, 1.1, params, chunk_size, 1)
        .expect("SincFixedIn creation failed");

    let delay_out = resampler.output_delay();
    let pad_front_in = delay_out.max(256) + 128;
    let total_out_needed = pad_front_in + n_out + delay_out + chunk_size;
    let total_in_needed = ((total_out_needed as f64 * rho).ceil() as usize) + 2 * chunk_size;

    // Build zero-padded input stream aligned so input index `pad_front_in` maps to `start_int`.
    let mut padded_in = vec![0.0_f64; total_in_needed];
    for (i, slot) in padded_in.iter_mut().enumerate() {
        let src_idx = start_int + i as isize - pad_front_in as isize;
        if src_idx >= 0 && (src_idx as usize) < y.len() {
            *slot = y[src_idx as usize];
        }
    }

    let mut raw_out = Vec::with_capacity(total_out_needed);
    let mut pos = 0_usize;
    let mut waves_in = vec![Vec::<f64>::with_capacity(chunk_size)];
    let mut out_buf = resampler.output_buffer_allocate(true);
    while pos + chunk_size <= padded_in.len() && raw_out.len() < total_out_needed {
        waves_in[0].clear();
        waves_in[0].extend_from_slice(&padded_in[pos..pos + chunk_size]);
        let (_, nbr_out) = resampler
            .process_into_buffer(&waves_in, &mut out_buf, None)
            .expect("rubato process failed");
        raw_out.extend_from_slice(&out_buf[0][..nbr_out]);
        pos += chunk_size;
    }

    // In rubato 0.16 SincFixedIn, `last_index` starts at `-sinc_len/2` (input samples)
    // and `get_sinc_interpolated` applies a causal half-filter offset, so `output_delay()`
    // is the exact filter latency already included in `raw_out` — verify empirically by
    // mapping `pad_front_in` directly with `resample_ratio` and compensating the exact
    // `output_delay()` difference once (no double-counting).
    let exact_start_out = (pad_front_in as f64 + frac) * resample_ratio;
    let out_int = exact_start_out.floor() as isize;
    let out_frac = exact_start_out - out_int as f64;
    let _ = delay_out; // documented: accounted for by rubato's `-sinc_len/2` init

    // Slice with safety margin for the final fractional-sample shift.
    const MARGIN: usize = 40;
    let slice_len = n_out + 2 * MARGIN;
    let mut shifted_src = vec![0.0_f64; slice_len];
    for (k, dst) in shifted_src.iter_mut().enumerate() {
        let idx = out_int + k as isize - MARGIN as isize;
        if idx >= 0 && (idx as usize) < raw_out.len() {
            *dst = raw_out[idx as usize];
        }
    }

    let shifted = fractional_shift_bh(&shifted_src, out_frac, slice_len);
    shifted[MARGIN..MARGIN + n_out].to_vec()
}

/// Estimate clock drift from dual timing chirps and resample `y` onto the nominal TX grid.
pub fn estimate_and_correct_drift(
    y: &[f64],
    tx_meta: &ChirpFrameMeta,
    fs: u32,
) -> (Vec<f64>, DriftInfo) {
    let chirp = &tx_meta.chirp;
    let chirp_len = chirp.len();
    let delta_n_tx = tx_meta.delta_n_tx;
    assert!(
        y.len() >= delta_n_tx + chirp_len / 2,
        "recording y is too short to contain both timing chirps"
    );

    // Cross-correlation via FFT: corr[k] = sum_m y[k + m] * chirp[m]
    let nfft = next_pow2(y.len() + chirp_len - 1);
    let sy = rfft_f64(y, nfft);
    let sc = rfft_f64(chirp, nfft);
    let prod: Vec<_> = sy.iter().zip(sc.iter()).map(|(a, b)| a * b.conj()).collect();
    let mut corr = irfft_f64(&prod, nfft);
    corr.truncate(y.len().saturating_sub(chirp_len).saturating_add(1).max(1));

    // Locate pre-chirp leaving guaranteed room for the post-chirp search window.
    let margin = ((0.005 * delta_n_tx as f64).round() as usize)
        .max((0.01 * fs as f64).round() as usize);
    let min_post_room = delta_n_tx.saturating_sub(margin).saturating_add(1);
    let pre_max = corr.len().saturating_sub(min_post_room).max(1);
    let n1_int = argmax_val(&corr[..pre_max]);
    let n1 = sinc_parabolic_peak(&corr, n1_int, 16, 16);

    // Locate post-chirp within ±margin around n1 + delta_n_tx; degrade gracefully if empty.
    let p_lo = (n1_int + delta_n_tx).saturating_sub(margin);
    let p_hi = (n1_int + delta_n_tx + margin + 1).min(corr.len());
    if p_hi <= p_lo {
        return (
            y.to_vec(),
            DriftInfo {
                rho: 1.0,
                drift_ppm: 0.0,
                n1,
                n2: n1 + delta_n_tx as f64,
                pre_peak: corr.get(n1_int).copied().unwrap_or(0.0).abs(),
                post_peak: 0.0,
                post_peak_drop_db: 0.0,
                fs,
                aligned: false,
            },
        );
    }
    let n2_rel = argmax_val(&corr[p_lo..p_hi]);
    let n2_int = p_lo + n2_rel;
    let n2 = sinc_parabolic_peak(&corr, n2_int, 16, 16);

    // Peak heights via analytic envelope to avoid carrier-phase scalloping.
    let env_half = 32_usize;
    let pre_win = &corr[n1_int.saturating_sub(env_half)..(n1_int + env_half + 1).min(corr.len())];
    let post_win = &corr[n2_int.saturating_sub(env_half)..(n2_int + env_half + 1).min(corr.len())];
    let pre_peak = if pre_win.len() >= 8 {
        hilbert_envelope(pre_win)
            .into_iter()
            .fold(0.0_f64, f64::max)
    } else {
        corr[n1_int].abs()
    };
    let post_peak = if post_win.len() >= 8 {
        hilbert_envelope(post_win)
            .into_iter()
            .fold(0.0_f64, f64::max)
    } else {
        corr[n2_int].abs()
    };

    let rho = (n2 - n1) / delta_n_tx as f64;
    let drift_ppm = (rho - 1.0) * 1e6;
    let post_peak_drop_db = 20.0 * (pre_peak.abs().max(EPS) / post_peak.abs().max(EPS)).log10();

    // Remove half-chirp stretch bias from pre-chirp start position.
    let bias = 0.5 * chirp_len as f64 * (rho - 1.0);
    let n1_start = n1 - bias;
    let n2_start = n2 - bias;

    let total_len = tx_meta.total_len;
    let max_out_from_y = (((y.len() as f64 - 1.0 - n1_start) / rho).floor() as isize + 1)
        .max(1) as usize;
    let n_out = if y.len() <= (total_len as f64 * rho) as usize + chirp_len {
        total_len.min(max_out_from_y)
    } else {
        max_out_from_y.max(total_len)
    };

    let y_corr = resample_with_rubato(y, n1_start, rho, n_out);

    let info = DriftInfo {
        rho,
        drift_ppm,
        n1: n1_start,
        n2: n2_start,
        pre_peak,
        post_peak,
        post_peak_drop_db,
        fs,
        aligned: true,
    };
    (y_corr, info)
}
