//! Lundeby (1995) ISO 3382-1 metrics, dual-channel LTW `H1`, and 2-mic DMA `J_LF` (`LF80`).

use std::f64::consts::PI;

use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

use super::{
    argmax_abs, argmax_val, butterworth_bandpass_sos, frame_1d, hann_periodic, irfft_f64,
    next_pow2, rfft_f64, sosfilt, sosfiltfilt, EPS, SPEED_OF_SOUND_M_S,
};

/// ISO 3382-1 reverberation and energy metrics with exact Lundeby (1995) truncation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Iso3382Metrics {
    pub edt: f64,
    pub t20: f64,
    pub t30: f64,
    pub c50: f64,
    pub c80: f64,
    pub d50: f64,
    pub ts_ms: f64,
    pub tc_s: f64,
    pub t_late: f64,
    pub snr_db: f64,
    pub c_disc: f64,
    pub l_noise_db: f64,
    pub peak_idx: usize,
    pub edc_db: Vec<f64>,
}

/// Least-squares linear fit returning `(slope, intercept)`.
fn fit_line(t: &[f64], y: &[f64]) -> (f64, f64) {
    let n = t.len() as f64;
    if n == 0.0 {
        return (0.0, 0.0);
    }
    let t_mean = t.iter().sum::<f64>() / n;
    let y_mean = y.iter().sum::<f64>() / n;
    let mut denom = 0.0_f64;
    let mut numer = 0.0_f64;
    for (&ti, &yi) in t.iter().zip(y.iter()) {
        let dt = ti - t_mean;
        denom += dt * dt;
        numer += dt * (yi - y_mean);
    }
    if denom <= EPS {
        (0.0, y_mean)
    } else {
        let slope = numer / denom;
        (slope, y_mean - slope * t_mean)
    }
}

/// Average squared IR energy into non-overlapping bins of `bin_len` samples.
fn bin_energy(e: &[f64], bin_len: usize, fs: f64) -> (Vec<f64>, Vec<f64>) {
    let n_bins = (e.len() / bin_len).max(1);
    let mut t_b = Vec::with_capacity(n_bins);
    let mut p_b = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        let start = b * bin_len;
        let end = (start + bin_len).min(e.len());
        let mean = e[start..end].iter().sum::<f64>() / (end - start).max(1) as f64;
        p_b.push(mean);
        t_b.push((b as f64 + 0.5) * bin_len as f64 / fs);
    }
    (t_b, p_b)
}

/// Compute ISO 3382-1 metrics with the exact 6-step Lundeby (1995) truncation algorithm.
///
/// Uses the exact discrete Schroeder tail correction:
/// `C_disc = fs * 10^(L_fit(tc) / 10) * T_late / (6 * ln(10))`.
pub fn lundeby_iso3382(ir: &[f64], fs: u32) -> Iso3382Metrics {
    assert!(fs > 0 && ir.len() >= 16, "invalid inputs to lundeby_iso3382");
    let fs_f = fs as f64;
    let peak_idx = argmax_abs(ir);
    let h = &ir[peak_idx..];
    let n = h.len();
    let duration_s = n as f64 / fs_f;
    let e: Vec<f64> = h.iter().map(|v| v * v).collect();

    // Step 1: Initial energy binning (~30 ms intervals).
    let bin_len = ((0.030 * fs_f).round() as usize)
        .min((n / 20).max(1))
        .max(1);
    let (mut t_b, mut p_b) = bin_energy(&e, bin_len, fs_f);
    let mut l_b: Vec<f64> = p_b.iter().map(|&p| 10.0 * p.max(EPS).log10()).collect();
    let mut l_peak = l_b.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    // Step 2: Initial noise floor from tail 10%.
    let n_tail = ((0.10 * t_b.len() as f64).ceil() as usize).max(2).min(p_b.len());
    let mut noise_e = p_b[p_b.len() - n_tail..].iter().sum::<f64>() / n_tail as f64;
    let mut l_noise = 10.0 * noise_e.max(EPS).log10();

    // Step 3: Initial regression slope between peak and (L_noise + 10 dB).
    let mut ft = Vec::new();
    let mut fl = Vec::new();
    for (&t, &l) in t_b.iter().zip(l_b.iter()) {
        if l >= l_noise + 10.0 && l <= l_peak - 2.0 {
            ft.push(t);
            fl.push(l);
        }
    }
    if ft.len() < 3 {
        ft.clear();
        fl.clear();
        for (&t, &l) in t_b.iter().zip(l_b.iter()) {
            if l >= l_noise + 5.0 {
                ft.push(t);
                fl.push(l);
            }
        }
    }
    let (mut slope, mut intercept) = if ft.len() < 3 {
        (-60.0 / (duration_s * 0.5).max(0.05), l_peak)
    } else {
        let (s, b) = fit_line(&ft, &fl);
        if s >= -1e-3 {
            (-60.0 / (duration_s * 0.5).max(0.05), l_peak)
        } else {
            (s, b)
        }
    };

    let mut t_late = (-60.0 / slope).clamp(0.02, duration_s * 5.0);
    // Step 4: Preliminary crosspoint t_c.
    let mut t_c = ((l_noise - intercept) / slope).clamp(bin_len as f64 / fs_f, duration_s);

    // Step 5: Re-bin to ~5 intervals per 10 dB of decay.
    let bin_len_new = (((t_late / 30.0) * fs_f).round() as usize)
        .min((n / 20).max(1))
        .max(1);
    if bin_len_new != bin_len {
        let (tb2, pb2) = bin_energy(&e, bin_len_new, fs_f);
        t_b = tb2;
        p_b = pb2;
        l_b = p_b.iter().map(|&p| 10.0 * p.max(EPS).log10()).collect();
        l_peak = l_b.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    }

    // Step 6: Iterate up to 6 times to converge crosspoint & late decay slope.
    for _ in 0..6 {
        let t_c_prev = t_c;
        let noise_start_t = (t_c + 0.10 * t_late).min(0.90 * duration_s);
        let mut nsum = 0.0_f64;
        let mut ncnt = 0_usize;
        for (&t, &p) in t_b.iter().zip(p_b.iter()) {
            if t >= noise_start_t {
                nsum += p;
                ncnt += 1;
            }
        }
        noise_e = if ncnt >= 2 {
            nsum / ncnt as f64
        } else {
            let k = (t_b.len() / 10).max(2).min(p_b.len());
            p_b[p_b.len() - k..].iter().sum::<f64>() / k as f64
        };
        l_noise = 10.0 * noise_e.max(EPS).log10();

        let mut lo_db = l_noise + 7.0;
        let mut hi_db = (l_noise + 27.0).min(l_peak - 2.0);
        if hi_db - lo_db < 6.0 {
            lo_db = l_noise + 5.0;
            hi_db = l_peak;
        }
        ft.clear();
        fl.clear();
        for (&t, &l) in t_b.iter().zip(l_b.iter()) {
            if t <= t_c && l >= lo_db && l <= hi_db {
                ft.push(t);
                fl.push(l);
            }
        }
        if ft.len() < 3 {
            ft.clear();
            fl.clear();
            for (&t, &l) in t_b.iter().zip(l_b.iter()) {
                if t <= t_c && l >= l_noise + 5.0 {
                    ft.push(t);
                    fl.push(l);
                }
            }
        }
        if ft.len() >= 3 {
            let (s_new, b_new) = fit_line(&ft, &fl);
            if s_new < -1e-3 {
                slope = s_new;
                intercept = b_new;
                t_late = (-60.0 / slope).clamp(0.02, duration_s * 5.0);
            }
        }

        t_c = ((l_noise - intercept) / slope).clamp(bin_len_new as f64 / fs_f, duration_s);
        if (t_c - t_c_prev).abs() < 0.001 {
            break;
        }
    }

    // Exact discrete Schroeder tail correction (6 * ln(10), NOT 60 * ln(10)).
    let n_c = ((t_c * fs_f).round() as usize).clamp(1, n);
    t_c = n_c as f64 / fs_f;
    let l_fit_tc = intercept + slope * t_c;
    let mut c_disc = (fs_f * 10.0_f64.powf(l_fit_tc / 10.0) * t_late) / (6.0 * 10.0_f64.ln());
    if !c_disc.is_finite() || c_disc < 0.0 {
        c_disc = 0.0;
    }

    let mut edc = vec![0.0_f64; n_c];
    let mut acc = c_disc;
    for i in (0..n_c).rev() {
        acc += e[i];
        edc[i] = acc;
    }
    let edc0 = edc[0].max(EPS);
    let edc_db: Vec<f64> = edc.iter().map(|&v| 10.0 * (v.max(EPS) / edc0).log10()).collect();
    let t_vec: Vec<f64> = (0..n_c).map(|i| i as f64 / fs_f).collect();

    let snr_db = if noise_e <= EPS {
        120.0
    } else {
        (l_peak - l_noise).min(120.0)
    };

    let fit_rt = |top_db: f64, bot_db: f64, min_snr: f64| -> f64 {
        if snr_db < min_snr {
            return f64::NAN;
        }
        let mut mt = Vec::new();
        let mut my = Vec::new();
        for (&ti, &yi) in t_vec.iter().zip(edc_db.iter()) {
            if yi <= top_db && yi >= bot_db {
                mt.push(ti);
                my.push(yi);
            }
        }
        if mt.len() < 3 {
            return f64::NAN;
        }
        let (s, _) = fit_line(&mt, &my);
        if s >= -1e-6 { f64::NAN } else { -60.0 / s }
    };

    let edt = fit_rt(0.0, -10.0, 15.0);
    let t20 = fit_rt(-5.0, -25.0, 35.0);
    let t30 = fit_rt(-5.0, -35.0, 45.0);

    let n50 = ((0.050 * fs_f).round() as usize).min(n_c);
    let n80 = ((0.080 * fs_f).round() as usize).min(n_c);
    let e_total = edc[0].max(EPS);
    let e_50 = e[..n50].iter().sum::<f64>();
    let e_80 = e[..n80].iter().sum::<f64>();
    let c50 = 10.0 * (e_50.max(EPS) / (e_total - e_50).max(EPS)).log10();
    let c80 = 10.0 * (e_80.max(EPS) / (e_total - e_80).max(EPS)).log10();
    let d50 = (e_50 / e_total).clamp(0.0, 1.0);

    let tau_tail = t_late / (6.0 * 10.0_f64.ln());
    let first_moment = t_vec
        .iter()
        .zip(e[..n_c].iter())
        .map(|(&ti, &ei)| ti * ei)
        .sum::<f64>()
        + c_disc * (t_c + tau_tail);
    let ts_ms = 1000.0 * first_moment / e_total;

    Iso3382Metrics {
        edt,
        t20,
        t30,
        c50,
        c80,
        d50,
        ts_ms,
        tc_s: t_c,
        t_late,
        snr_db,
        c_disc,
        l_noise_db: l_noise,
        peak_idx,
        edc_db,
    }
}

/// Output of dual-channel music LTW `H1` transfer function estimation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LtwTransferFunction {
    pub delay_samples: isize,
    pub delay_ms: f64,
    pub freqs: Vec<f64>,
    pub h1_re: Vec<f64>,
    pub h1_im: Vec<f64>,
    pub mag_db: Vec<f64>,
    pub phase_rad: Vec<f64>,
    pub coherence: Vec<f64>,
    pub valid: Vec<bool>,
    pub freqs_lin: Vec<f64>,
    pub coherence_lin: Vec<f64>,
}

/// Compute dual-channel `H1 = Gxy / Gxx` with GCC-PHAT delay alignment and coherence gating.
pub fn music_ltw_transfer_function(
    ref_sig: &[f64],
    mic_sig: &[f64],
    fs: u32,
    ppo: usize,
    min_coherence: f64,
) -> LtwTransferFunction {
    let n_common = ref_sig.len().min(mic_sig.len());
    assert!(n_common >= 256 && ppo > 0, "invalid inputs to music_ltw_transfer_function");
    let ref_arr = &ref_sig[..n_common];
    let mic_arr = &mic_sig[..n_common];
    let fs_f = fs as f64;

    // Step 1: GCC-PHAT delay estimation (mic relative to ref).
    let gcc_len = n_common.min(4 * fs as usize);
    let nfft_gcc = next_pow2(2 * gcc_len);
    let sm = rfft_f64(&mic_arr[..gcc_len], nfft_gcc);
    let sr = rfft_f64(&ref_arr[..gcc_len], nfft_gcc);
    let r_phat: Vec<_> = sm
        .iter()
        .zip(sr.iter())
        .map(|(m, r)| {
            let prod = m * r.conj();
            prod / prod.norm().max(1e-12)
        })
        .collect();
    let cc = irfft_f64(&r_phat, nfft_gcc);
    let max_lag = (gcc_len / 2).min((0.5 * fs_f).round() as usize);
    let mut cc_centered = Vec::with_capacity(2 * max_lag + 1);
    cc_centered.extend_from_slice(&cc[nfft_gcc - max_lag..]);
    cc_centered.extend_from_slice(&cc[..=max_lag]);
    let mut delay_samples = argmax_val(&cc_centered) as isize - max_lag as isize;

    let (ref_a, mic_a) = if delay_samples > 0 && (delay_samples as usize) < n_common - 128 {
        let d = delay_samples as usize;
        (&ref_arr[..n_common - d], &mic_arr[d..])
    } else if delay_samples < 0 && ((-delay_samples) as usize) < n_common - 128 {
        let d = (-delay_samples) as usize;
        (&ref_arr[d..], &mic_arr[..n_common - d])
    } else {
        delay_samples = 0;
        (ref_arr, mic_arr)
    };

    // Step 2: Welch/STFT cross-spectral H1 with 75% overlap.
    let raw_pow = (ref_a.len() as f64 / 4.0).max(512.0).log2().floor() as u32;
    let mut nfft = (1_usize << raw_pow).clamp(512, 8192);
    nfft = nfft.min(next_pow2(ref_a.len())).min(ref_a.len());
    let hop = (nfft / 4).max(1);
    let win = hann_periodic(nfft);
    let win_energy = win.iter().map(|w| w * w).sum::<f64>().max(EPS);

    let frames_x = frame_1d(ref_a, nfft, hop);
    let frames_y = frame_1d(mic_a, nfft, hop);
    let n_frames = frames_x.len().min(frames_y.len());
    let n_bins = nfft / 2 + 1;
    let mut g_xx = vec![0.0_f64; n_bins];
    let mut g_yy = vec![0.0_f64; n_bins];
    let mut g_xy = vec![Complex::new(0.0, 0.0); n_bins];
    let mut wx = vec![0.0_f64; nfft];
    let mut wy = vec![0.0_f64; nfft];

    for i in 0..n_frames {
        for j in 0..nfft {
            wx[j] = frames_x[i][j] * win[j];
            wy[j] = frames_y[i][j] * win[j];
        }
        let sx = rfft_f64(&wx, nfft);
        let sy = rfft_f64(&wy, nfft);
        for b in 0..n_bins {
            g_xx[b] += sx[b].norm_sqr();
            g_yy[b] += sy[b].norm_sqr();
            g_xy[b] += sy[b] * sx[b].conj();
        }
    }
    let scale = 1.0 / (n_frames as f64 * win_energy);
    for b in 0..n_bins {
        g_xx[b] *= scale;
        g_yy[b] *= scale;
        g_xy[b] *= scale;
    }

    let df = fs_f / nfft as f64;
    let freqs_lin: Vec<f64> = (0..n_bins).map(|b| b as f64 * df).collect();
    let h1_lin: Vec<Complex<f64>> = (0..n_bins)
        .map(|b| g_xy[b] / g_xx[b].max(EPS))
        .collect();
    let coherence_lin: Vec<f64> = (0..n_bins)
        .map(|b| (g_xy[b].norm_sqr() / (g_xx[b] * g_yy[b]).max(EPS)).clamp(0.0, 1.0))
        .collect();

    // Step 3: 1/ppo-octave log-spaced bucket aggregation + coherence gating.
    let f_min = 20.0_f64.max(freqs_lin.get(1).copied().unwrap_or(20.0));
    let f_max = 20000.0_f64.min(0.45 * fs_f);
    let n_bands = ((ppo as f64 * (f_max / f_min).log2()).floor() as usize) + 1;
    let half_bw = 2.0_f64.powf(0.5 / ppo as f64);

    let mut freqs = Vec::with_capacity(n_bands);
    let mut h1_re = Vec::with_capacity(n_bands);
    let mut h1_im = Vec::with_capacity(n_bands);
    let mut mag_db = Vec::with_capacity(n_bands);
    let mut phase_rad = Vec::with_capacity(n_bands);
    let mut coherence = Vec::with_capacity(n_bands);
    let mut valid = Vec::with_capacity(n_bands);

    for i in 0..n_bands {
        let fc = f_min * 2.0_f64.powf(i as f64 / ppo as f64);
        let flo = fc / half_bw;
        let fhi = fc * half_bw;
        let mut s_xy = Complex::new(0.0, 0.0);
        let mut s_xx = 0.0_f64;
        let mut s_coh = 0.0_f64;
        let mut cnt = 0_usize;
        for (b, &fl) in freqs_lin.iter().enumerate() {
            if fl >= flo && fl <= fhi {
                s_xy += g_xy[b];
                s_xx += g_xx[b];
                s_coh += coherence_lin[b];
                cnt += 1;
            }
        }
        let (h_val, c_val) = if cnt == 0 {
            let mut nearest = 0_usize;
            let mut best_d = f64::INFINITY;
            for (b, &fl) in freqs_lin.iter().enumerate() {
                let d = (fl - fc).abs();
                if d < best_d {
                    best_d = d;
                    nearest = b;
                }
            }
            (h1_lin[nearest], coherence_lin[nearest])
        } else {
            (s_xy / (s_xx / cnt as f64).max(EPS) / cnt as f64, s_coh / cnt as f64)
        };
        freqs.push(fc);
        h1_re.push(h_val.re);
        h1_im.push(h_val.im);
        mag_db.push(20.0 * h_val.norm().max(EPS).log10());
        phase_rad.push(h_val.im.atan2(h_val.re));
        coherence.push(c_val);
        valid.push(c_val >= min_coherence);
    }

    LtwTransferFunction {
        delay_samples,
        delay_ms: 1000.0 * delay_samples as f64 / fs_f,
        freqs,
        h1_re,
        h1_im,
        mag_db,
        phase_rad,
        coherence,
        valid,
        freqs_lin,
        coherence_lin,
    }
}

/// Output of 2-mic DMA virtual figure-of-8 synthesis and ISO 3382-1 `J_LF` (`LF80`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmaLf80Result {
    pub fig8: Vec<f64>,
    pub omni: Vec<f64>,
    pub j_lf: f64,
    pub j_lf_broadband: f64,
    pub j_lf_octaves: Vec<(u32, f64)>,
    pub peak_idx: usize,
    pub wng_lambda: f64,
}

/// Synthesize a WNG-regularized virtual Fig-8 from a 2-mic DMA and compute `J_LF`.
pub fn dma_virtual_fig8_lf80(m1: &[f64], m2: &[f64], fs: u32, d_m: f64) -> DmaLf80Result {
    dma_virtual_fig8_lf80_with_lambda(m1, m2, fs, d_m, 2.5e-4)
}

/// Variant exposing the WNG Tikhonov regularization parameter `wng_lambda`.
pub fn dma_virtual_fig8_lf80_with_lambda(
    m1: &[f64],
    m2: &[f64],
    fs: u32,
    d_m: f64,
    wng_lambda: f64,
) -> DmaLf80Result {
    let n = m1.len().min(m2.len());
    assert!(n >= 32 && fs > 0 && d_m > 0.0, "invalid inputs to dma_virtual_fig8_lf80");
    let fs_f = fs as f64;
    let tau_d = d_m / SPEED_OF_SOUND_M_S;

    let pad = ((0.02 * fs_f).round() as usize).max(256);
    let nfft = next_pow2(n + pad);
    let df = fs_f / nfft as f64;

    let s1 = rfft_f64(&m1[..n], nfft);
    let s2 = rfft_f64(&m2[..n], nfft);
    let mut o_spec = Vec::with_capacity(s1.len());
    let mut f8_spec = Vec::with_capacity(s1.len());
    for (b, (&a, &c)) in s1.iter().zip(s2.iter()).enumerate() {
        o_spec.push(0.5 * (a + c));
        if b == 0 {
            f8_spec.push(Complex::new(0.0, 0.0));
        } else {
            let omega = 2.0 * PI * b as f64 * df;
            let hd_im = 2.0 * (0.5 * omega * tau_d).sin();
            let hd = Complex::new(0.0, hd_im);
            let e_reg = hd.conj() / (hd_im * hd_im + wng_lambda);
            f8_spec.push((a - c) * e_reg);
        }
    }

    let mut omni = irfft_f64(&o_spec, nfft);
    let mut fig8 = irfft_f64(&f8_spec, nfft);
    omni.truncate(n);
    fig8.truncate(n);

    let peak_idx = argmax_abs(&omni);
    let n5 = (0.005 * fs_f).round() as usize;
    let n80 = (0.080 * fs_f).round() as usize;

    let compute_lf = |o_sig: &[f64], f_sig: &[f64], n_pre: usize| -> f64 {
        let o_lo = peak_idx.saturating_sub(n_pre);
        let o_hi = (peak_idx + n80).min(o_sig.len());
        let f_lo = peak_idx + n5;
        let f_hi = (peak_idx + n80).min(f_sig.len());
        if f_hi <= f_lo || o_hi <= o_lo {
            return 0.0;
        }
        let e_omni = o_sig[o_lo..o_hi].iter().map(|v| v * v).sum::<f64>();
        let e_fig8 = f_sig[f_lo..f_hi].iter().map(|v| v * v).sum::<f64>();
        if e_omni <= EPS { 0.0 } else { e_fig8 / e_omni }
    };

    let nyq = 0.5 * fs_f;
    let sqrt2 = 2.0_f64.sqrt();
    let mut j_lf_octaves = Vec::with_capacity(4);
    for fc in [125_u32, 250, 500, 1000] {
        let flo = fc as f64 / sqrt2;
        let fhi = (fc as f64 * sqrt2).min(0.95 * nyq);
        if flo >= fhi {
            continue;
        }
        let sos = butterworth_bandpass_sos(4, flo, fhi, fs_f);
        let (o_bp, f_bp, n_pre) = if omni.len() > 30 {
            (
                sosfiltfilt(&sos, &omni),
                sosfiltfilt(&sos, &fig8),
                ((3.0 / fc as f64) * fs_f).round() as usize,
            )
        } else {
            (sosfilt(&sos, &omni), sosfilt(&sos, &fig8), 0)
        };
        j_lf_octaves.push((fc, compute_lf(&o_bp, &f_bp, n_pre)));
    }

    let flo_bb = 125.0 / sqrt2;
    let fhi_bb = (1000.0 * sqrt2).min(0.95 * nyq);
    let sos_bb = butterworth_bandpass_sos(4, flo_bb, fhi_bb, fs_f);
    let (o_bb, f_bb, n_pre_bb) = if omni.len() > 30 {
        (
            sosfiltfilt(&sos_bb, &omni),
            sosfiltfilt(&sos_bb, &fig8),
            ((3.0 / 125.0) * fs_f).round() as usize,
        )
    } else {
        (sosfilt(&sos_bb, &omni), sosfilt(&sos_bb, &fig8), 0)
    };
    let j_lf_broadband = compute_lf(&o_bb, &f_bb, n_pre_bb);

    let j_lf = if j_lf_octaves.is_empty() {
        j_lf_broadband
    } else {
        j_lf_octaves.iter().map(|&(_, v)| v).sum::<f64>() / j_lf_octaves.len() as f64
    };

    DmaLf80Result {
        fig8,
        omni,
        j_lf,
        j_lf_broadband,
        j_lf_octaves,
        peak_idx,
        wng_lambda,
    }
}
