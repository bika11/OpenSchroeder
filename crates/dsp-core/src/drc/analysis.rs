//! Acoustic analysis, psychoacoustics, cepstral MP/EP split, and target anchoring.

use crate::types::DspError;
use rustfft::{num_complex::Complex64, FftPlanner};
use std::f64::consts::PI;

pub(crate) fn next_pow2(n: usize) -> usize {
    if n <= 1 {
        1
    } else {
        n.next_power_of_two()
    }
}

pub(crate) fn validate_finite(slice: &[f64], name: &str) -> Result<(), DspError> {
    if slice.iter().any(|v| !v.is_finite()) {
        return Err(DspError::InvalidInput(format!(
            "{name} contains non-finite values"
        )));
    }
    Ok(())
}

/// Linear interpolation helper matching `numpy.interp` clamping behavior.
pub(crate) fn interp_linear(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    debug_assert_eq!(xs.len(), ys.len());
    let n = xs.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 || x <= xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    let idx = xs.partition_point(|&v| v < x);
    let i0 = idx.saturating_sub(1);
    let i1 = idx.min(n - 1);
    let x0 = xs[i0];
    let x1 = xs[i1];
    let dx = x1 - x0;
    if dx.abs() <= 1e-30 {
        ys[i0]
    } else {
        let t = (x - x0) / dx;
        ys[i0] + t * (ys[i1] - ys[i0])
    }
}

/// Coherence/trust-weighted RMS (power) average of linear magnitude spectra.
///
/// `mags_list`: slice of `M` spectra, each length `F`.
/// `weights`: optional slice of `M` per-mic scalar weights (broadcast across frequency).
pub fn spatial_rms_average(
    mags_list: &[&[f64]],
    weights: Option<&[f64]>,
) -> Result<Vec<f64>, DspError> {
    if mags_list.is_empty() {
        return Err(DspError::InvalidInput(
            "mags_list must contain at least one spectrum".into(),
        ));
    }
    let n_mics = mags_list.len();
    let n_bins = mags_list[0].len();
    if n_bins == 0 {
        return Err(DspError::InvalidInput("spectra must be non-empty".into()));
    }
    for m in mags_list {
        if m.len() != n_bins {
            return Err(DspError::InvalidInput(
                "all spectra in mags_list must have equal length".into(),
            ));
        }
        validate_finite(m, "mags_list")?;
    }

    let w_norm: Vec<f64> = match weights {
        None => vec![1.0 / n_mics as f64; n_mics],
        Some(ws) => {
            if ws.len() != n_mics {
                return Err(DspError::InvalidInput(
                    "weights length must match mags_list length".into(),
                ));
            }
            validate_finite(ws, "weights")?;
            let clamped: Vec<f64> = ws.iter().map(|&w| w.max(0.0)).collect();
            let sum: f64 = clamped.iter().sum();
            if sum > 0.0 {
                clamped.into_iter().map(|w| w / sum).collect()
            } else {
                vec![1.0 / n_mics as f64; n_mics]
            }
        }
    };

    let mut out = vec![0.0; n_bins];
    for (k, o) in out.iter_mut().enumerate() {
        let mut power = 0.0;
        for (m, &wm) in mags_list.iter().zip(w_norm.iter()) {
            power += wm * m[k] * m[k];
        }
        *o = power.max(0.0).sqrt();
    }
    Ok(out)
}

/// Coherence/trust-weighted RMS average with 2D per-mic, per-bin weights.
pub fn spatial_rms_average_2d(
    mags_list: &[&[f64]],
    weights: &[&[f64]],
) -> Result<Vec<f64>, DspError> {
    if mags_list.is_empty() || weights.len() != mags_list.len() {
        return Err(DspError::InvalidInput(
            "mags_list and weights must be non-empty with matching mic count".into(),
        ));
    }
    let n_mics = mags_list.len();
    let n_bins = mags_list[0].len();
    for i in 0..n_mics {
        if mags_list[i].len() != n_bins || weights[i].len() != n_bins {
            return Err(DspError::InvalidInput(
                "all spectra and weight rows must have identical length".into(),
            ));
        }
        validate_finite(mags_list[i], "mags_list")?;
        validate_finite(weights[i], "weights")?;
    }

    let mut out = vec![0.0; n_bins];
    for (k, o) in out.iter_mut().enumerate() {
        let denom: f64 = weights.iter().map(|w| w[k].max(0.0)).sum();
        let mut power = 0.0;
        if denom > 0.0 {
            for i in 0..n_mics {
                let w = weights[i][k].max(0.0) / denom;
                power += w * mags_list[i][k] * mags_list[i][k];
            }
        } else {
            let w = 1.0 / n_mics as f64;
            for m in mags_list {
                power += w * m[k] * m[k];
            }
        }
        *o = power.max(0.0).sqrt();
    }
    Ok(out)
}

fn third_octave_band_db(mags_lin: &[f64], freqs: &[f64]) -> Vec<f64> {
    let f_min = freqs
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(20.0);
    let f_max = freqs
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        .min(20_000.0);
    let k_lo = (3.0 * (f_min / 1000.0).log2()).floor() as i32;
    let k_hi = (3.0 * (f_max / 1000.0).log2()).ceil() as i32;
    let edge_factor = 2.0_f64.powf(1.0 / 6.0);
    let mut vals = Vec::new();
    for k in k_lo..=k_hi {
        let fc = 1000.0 * 2.0_f64.powf(k as f64 / 3.0);
        let lo = fc / edge_factor;
        let hi = fc * edge_factor;
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for (&f, &m) in freqs.iter().zip(mags_lin.iter()) {
            if f >= lo && f < hi {
                sum += m * m;
                cnt += 1;
            }
        }
        if cnt > 0 {
            let p = sum / cnt as f64;
            vals.push(10.0 * p.max(1e-24).log10());
        }
    }
    if vals.is_empty() {
        let p = mags_lin.iter().map(|&m| m * m).sum::<f64>() / mags_lin.len().max(1) as f64;
        vals.push(10.0 * p.max(1e-24).log10());
    }
    vals
}

/// Convert marginal 1/3-octave RMS dB change between latest two running captures to `[0, 100]%`.
///
/// Maps `delta_db == 0.0 -> 100.0%` and `delta_db == target_delta_db (0.3 dB) -> 90.0%`.
pub fn room_knowledge_pct(
    running_history: &[&[f64]],
    freqs: Option<&[f64]>,
    target_delta_db: f64,
) -> Result<f64, DspError> {
    if target_delta_db <= 0.0 || !target_delta_db.is_finite() {
        return Err(DspError::InvalidInput(
            "target_delta_db must be positive and finite".into(),
        ));
    }
    if running_history.len() < 2 {
        return Ok(0.0);
    }
    let n = running_history.len();
    let prev = running_history[n - 2];
    let curr = running_history[n - 1];
    if prev.len() != curr.len() || prev.is_empty() {
        return Err(DspError::InvalidInput(
            "running_history rows must be non-empty and match length".into(),
        ));
    }
    validate_finite(prev, "running_history[-2]")?;
    validate_finite(curr, "running_history[-1]")?;

    let prev_safe: Vec<f64> = prev.iter().map(|&v| v.max(1e-12)).collect();
    let curr_safe: Vec<f64> = curr.iter().map(|&v| v.max(1e-12)).collect();

    let (prev_db, curr_db) = match freqs {
        Some(f) => {
            if f.len() != prev.len() {
                return Err(DspError::InvalidInput(
                    "freqs length must match running_history feature axis".into(),
                ));
            }
            validate_finite(f, "freqs")?;
            (
                third_octave_band_db(&prev_safe, f),
                third_octave_band_db(&curr_safe, f),
            )
        }
        None => (
            prev_safe.iter().map(|&v| 20.0 * v.log10()).collect(),
            curr_safe.iter().map(|&v| 20.0 * v.log10()).collect(),
        ),
    };

    let mse = prev_db
        .iter()
        .zip(curr_db.iter())
        .map(|(&p, &c)| (c - p) * (c - p))
        .sum::<f64>()
        / prev_db.len().max(1) as f64;
    let delta_db = mse.sqrt();
    let pct = 100.0 * 0.9_f64.powf(delta_db / target_delta_db);
    Ok(pct.clamp(0.0, 100.0))
}

/// Evaluate constant-Q symmetric Tukey Frequency-Dependent Windowing (FDW) DTFT directly
/// on an arbitrary (typically log-spaced) frequency grid.
///
/// Phase is referenced to `peak_idx` so a pure unit impulse at `peak_idx` yields `1 + 0j`.
pub fn fdw_response(
    ir: &[f64],
    peak_idx: usize,
    fs: f64,
    freqs: &[f64],
    n_cycles: f64,
    alpha: f64,
) -> Result<Vec<Complex64>, DspError> {
    if ir.is_empty() {
        return Err(DspError::InvalidInput("ir must be non-empty".into()));
    }
    if fs <= 0.0 || !fs.is_finite() {
        return Err(DspError::InvalidInput("fs must be positive".into()));
    }
    if !(0.0..=1.0).contains(&alpha) || !alpha.is_finite() {
        return Err(DspError::InvalidInput("alpha must be in [0, 1]".into()));
    }
    if n_cycles <= 0.0 || !n_cycles.is_finite() {
        return Err(DspError::InvalidInput("n_cycles must be positive".into()));
    }
    validate_finite(ir, "ir")?;
    validate_finite(freqs, "freqs")?;

    let n_len = ir.len();
    let p0 = peak_idx.min(n_len - 1);
    let t_min = 0.001_f64;
    let t_max = n_len as f64 / fs;
    let two_pi_over_fs = 2.0 * PI / fs;
    let flat_end = 1.0 - alpha;

    let mut out = Vec::with_capacity(freqs.len());
    for &fk in freqs {
        let fk_safe = fk.max(1.0);
        let t_w = (n_cycles / fk_safe).clamp(t_min, t_max);
        let half_w = (0.5 * t_w * fs).max(1.0);
        let lo = (p0 as f64 - half_w).floor().max(0.0) as usize;
        let hi = ((p0 as f64 + half_w).ceil() as usize + 1).min(n_len);

        let mut re = 0.0;
        let mut im = 0.0;
        for (i, &hi_val) in ir[lo..hi].iter().enumerate() {
            let idx = lo + i;
            let dn = idx as f64 - p0 as f64;
            let w = if idx == p0 {
                1.0
            } else {
                let u = dn.abs() / half_w;
                if alpha <= 0.0 {
                    if u <= 1.0 {
                        1.0
                    } else {
                        0.0
                    }
                } else if u <= flat_end {
                    1.0
                } else if u <= 1.0 {
                    0.5 * (1.0 + (PI * (u - flat_end) / alpha).cos())
                } else {
                    0.0
                }
            };
            let phase = -two_pi_over_fs * fk * dn;
            let hw = hi_val * w;
            re += hw * phase.cos();
            im += hw * phase.sin();
        }
        out.push(Complex64::new(re, im));
    }
    Ok(out)
}

/// Split an impulse response into `(H_min, H_ex)` via ≥4× zero-padded real cepstrum.
///
/// Returns full-spectrum complex arrays of length `n_fft_eff`.
/// When `n_fft` is `None`, pads to `next_pow2(max(4 * ir.len(), 65536))`.
pub fn cepstrum_min_phase_split(
    ir: &[f64],
    n_fft: Option<usize>,
) -> Result<(Vec<Complex64>, Vec<Complex64>), DspError> {
    if ir.is_empty() {
        return Err(DspError::InvalidInput("ir must be non-empty".into()));
    }
    validate_finite(ir, "ir")?;

    let n_fft_eff = match n_fft {
        None => next_pow2((4 * ir.len()).max(65_536)),
        Some(n) => next_pow2(n.max(ir.len())),
    };

    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(n_fft_eff);
    let fft_inv = planner.plan_fft_inverse(n_fft_eff);

    let mut h_spec: Vec<Complex64> = ir
        .iter()
        .map(|&x| Complex64::new(x, 0.0))
        .chain(std::iter::repeat_n(
            Complex64::new(0.0, 0.0),
            n_fft_eff - ir.len(),
        ))
        .collect();
    fft_fwd.process(&mut h_spec);

    let peak = h_spec
        .iter()
        .map(|c| c.norm())
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    let floor = 1e-10 * peak;

    let mut log_mag: Vec<Complex64> = h_spec
        .iter()
        .map(|c| Complex64::new(c.norm().max(floor).ln(), 0.0))
        .collect();
    fft_inv.process(&mut log_mag);

    let inv_n = 1.0 / n_fft_eff as f64;
    let mut folded = vec![Complex64::new(0.0, 0.0); n_fft_eff];
    folded[0] = Complex64::new(log_mag[0].re * inv_n, 0.0);
    let half = n_fft_eff / 2;
    for i in 1..half {
        folded[i] = Complex64::new(2.0 * log_mag[i].re * inv_n, 0.0);
    }
    if n_fft_eff % 2 == 0 {
        folded[half] = Complex64::new(log_mag[half].re * inv_n, 0.0);
    }

    fft_fwd.process(&mut folded);

    let h_min: Vec<Complex64> = folded.iter().map(|c| c.exp()).collect();
    let h_ex: Vec<Complex64> = h_spec
        .iter()
        .zip(h_min.iter())
        .map(|(&h, &hm)| {
            if hm.norm() > 1e-30 {
                h / hm
            } else {
                h / Complex64::new(1e-30, 0.0)
            }
        })
        .collect();
    Ok((h_min, h_ex))
}

fn log_freq_smooth(freqs: &[f64], vals: &[f64], width_oct: f64) -> Vec<f64> {
    let n = freqs.len();
    let log_f: Vec<f64> = freqs.iter().map(|&f| f.max(1.0).log2()).collect();
    let sigma = width_oct / 2.354_820_045_030_949_3;
    let inv_two_sig2 = 0.5 / (sigma * sigma);

    if n <= 2048 {
        let mut out = vec![0.0; n];
        for i in 0..n {
            let li = log_f[i];
            let mut w_sum = 0.0;
            let mut v_sum = 0.0;
            for j in 0..n {
                let d = li - log_f[j];
                let w = (-d * d * inv_two_sig2).exp();
                w_sum += w;
                v_sum += w * vals[j];
            }
            out[i] = v_sum / w_sum.max(1e-30);
        }
        return out;
    }

    let n_grid = 512usize;
    let lf_min = log_f[0];
    let lf_max = log_f[n - 1];
    let grid_lf: Vec<f64> = (0..n_grid)
        .map(|i| lf_min + (lf_max - lf_min) * (i as f64 / (n_grid - 1) as f64))
        .collect();
    let grid_vals: Vec<f64> = grid_lf
        .iter()
        .map(|&gl| interp_linear(gl, &log_f, vals))
        .collect();
    let mut grid_smooth = vec![0.0; n_grid];
    for i in 0..n_grid {
        let li = grid_lf[i];
        let mut w_sum = 0.0;
        let mut v_sum = 0.0;
        for j in 0..n_grid {
            let d = li - grid_lf[j];
            let w = (-d * d * inv_two_sig2).exp();
            w_sum += w;
            v_sum += w * grid_vals[j];
        }
        grid_smooth[i] = v_sum / w_sum.max(1e-30);
    }
    log_f
        .iter()
        .map(|&lf| interp_linear(lf, &grid_lf, &grid_smooth))
        .collect()
}

fn unwrap_phase(angles: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(angles.len());
    if angles.is_empty() {
        return out;
    }
    out.push(angles[0]);
    for i in 1..angles.len() {
        let mut diff = angles[i] - angles[i - 1];
        while diff > PI {
            diff -= 2.0 * PI;
        }
        while diff < -PI {
            diff += 2.0 * PI;
        }
        out.push(out[i - 1] + diff);
    }
    out
}

/// Non-uniform central-difference gradient matching `numpy.gradient(y, x)`.
fn gradient_nonuniform(y: &[f64], x: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut g = vec![0.0; n];
    if n < 2 {
        return g;
    }
    let dx0 = x[1] - x[0];
    g[0] = if dx0.abs() > 1e-30 {
        (y[1] - y[0]) / dx0
    } else {
        0.0
    };
    let dxn = x[n - 1] - x[n - 2];
    g[n - 1] = if dxn.abs() > 1e-30 {
        (y[n - 1] - y[n - 2]) / dxn
    } else {
        0.0
    };
    for i in 1..n - 1 {
        let hs = x[i] - x[i - 1];
        let hd = x[i + 1] - x[i];
        if hs.abs() <= 1e-30 || hd.abs() <= 1e-30 {
            g[i] = 0.0;
        } else {
            // Second-order Lagrange derivative for non-uniform spacing
            g[i] = (hs * hs * y[i + 1] + (hd * hd - hs * hs) * y[i] - hd * hd * y[i - 1])
                / (hs * hd * (hs + hd));
        }
    }
    g
}

fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    }
}

/// 3-signal boost-inhibition mask `M_boost(f)` in `[0, 1]`.
///
/// Combines:
/// 1. Excess group delay + 1/6-oct excess-phase slope with DecayCore sigmoid gate
/// 2. Spatial variance penalty (`sigma_dB > 4.0 dB`)
/// 3. Narrow deep notch penalty (dip `> 6 dB` below 1-oct envelope, `Q > 3`)
pub fn nmp_null_mask(
    freqs: &[f64],
    h_complex: &[Complex64],
    h_min: &[Complex64],
    spatial_std_db: Option<&[f64]>,
) -> Result<Vec<f64>, DspError> {
    let n = freqs.len();
    if h_complex.len() != n || h_min.len() != n {
        return Err(DspError::InvalidInput(
            "freqs, h_complex, and h_min must have identical length".into(),
        ));
    }
    validate_finite(freqs, "freqs")?;
    if let Some(s) = spatial_std_db {
        if s.len() != n {
            return Err(DspError::InvalidInput(
                "spatial_std_db must match freqs length".into(),
            ));
        }
        validate_finite(s, "spatial_std_db")?;
    }
    if n < 3 {
        return Ok(vec![1.0; n]);
    }

    let f_safe: Vec<f64> = freqs.iter().map(|&f| f.max(1.0)).collect();
    let omega: Vec<f64> = freqs.iter().map(|&f| 2.0 * PI * f).collect();
    let angles_ex: Vec<f64> = h_complex
        .iter()
        .zip(h_min.iter())
        .map(|(&hc, &hm)| {
            let denom = if hm.norm() > 1e-30 {
                hm
            } else {
                Complex64::new(1e-30, 0.0)
            };
            (hc / denom).arg()
        })
        .collect();
    let phi_ex = unwrap_phase(&angles_ex);

    let dphi = gradient_nonuniform(&phi_ex, &omega);
    let tau_bulk = median(&dphi);
    let phi_ex_det: Vec<f64> = phi_ex
        .iter()
        .zip(omega.iter())
        .map(|(&p, &w)| p - tau_bulk * w)
        .collect();
    let tau_ex: Vec<f64> = gradient_nonuniform(&phi_ex_det, &omega)
        .into_iter()
        .map(|g| -g)
        .collect();

    let half_band = 2.0_f64.powf(1.0 / 12.0);
    let mag_db: Vec<f64> = h_complex
        .iter()
        .map(|c| 20.0 * c.norm().max(1e-12).log10())
        .collect();
    let env_db = log_freq_smooth(&f_safe, &mag_db, 1.0);
    let log_f: Vec<f64> = f_safe.iter().map(|&f| f.log2()).collect();

    let mut mask = Vec::with_capacity(n);
    for i in 0..n {
        let fi = f_safe[i];
        let gd_cycles = tau_ex[i].abs() * fi;
        let gd_margin = (gd_cycles - 0.5) * 4.0;
        let c_gd = 1.0 / (1.0 + (1.5 * gd_margin).clamp(-60.0, 60.0).exp());

        let phi_lo = interp_linear(fi / half_band, &f_safe, &phi_ex_det);
        let phi_hi = interp_linear(fi * half_band, &f_safe, &phi_ex_det);
        let dphi_sixth = (phi_hi - phi_lo).abs();
        let dphi_margin = (dphi_sixth / (0.5 * PI) - 1.0) * 4.0;
        let c_dphi = 1.0 / (1.0 + (1.5 * dphi_margin).clamp(-60.0, 60.0).exp());

        let c_spatial = match spatial_std_db {
            Some(s) => 1.0 / (1.0 + (1.5 * (s[i] - 4.0)).clamp(-60.0, 60.0).exp()),
            None => 1.0,
        };

        let dip_db = (env_db[i] - mag_db[i]).max(0.0);
        let d_lo = interp_linear(log_f[i] - 1.0 / 6.0, &log_f, &mag_db);
        let d_hi = interp_linear(log_f[i] + 1.0 / 6.0, &log_f, &mag_db);
        let sharp_db = (0.5 * (d_lo + d_hi) - mag_db[i]).max(0.0);
        let is_narrow = ((sharp_db - 2.0) / 3.0).clamp(0.0, 1.0);
        let notch_sig = 1.0 / (1.0 + (1.5 * (dip_db - 6.0)).clamp(-60.0, 60.0).exp());
        let c_notch = 1.0 - is_narrow * (1.0 - notch_sig);

        mask.push((c_gd * c_dphi * c_spatial * c_notch).clamp(0.0, 1.0));
    }
    Ok(mask)
}

/// Glasberg & Moore (1990) ERB-rate scale in Cam.
#[inline]
pub fn erb_cam(f_hz: f64) -> f64 {
    21.4 * (0.00437 * f_hz.max(0.0) + 1.0).log10()
}

/// Inverse Glasberg & Moore ERB-rate scale (Cam -> Hz).
#[inline]
pub fn cam_to_hz(cam: f64) -> f64 {
    (10.0_f64.powf(cam / 21.4) - 1.0) / 0.00437
}

/// Compute asymmetric Glasberg-Moore RoEx auditory excitation on a uniform Cam grid.
///
/// Returns `(cam_grid, excitation_power)`. Each filter row sums to `1.0` so a flat
/// power spectrum maps to a flat excitation pattern.
pub fn roex_excitation_pattern(
    freqs: &[f64],
    power: &[f64],
    level_db: f64,
    cam_step: f64,
) -> Result<(Vec<f64>, Vec<f64>), DspError> {
    if freqs.len() != power.len() || freqs.len() < 2 {
        return Err(DspError::InvalidInput(
            "freqs and power must have matching length >= 2".into(),
        ));
    }
    if cam_step <= 0.0 || !cam_step.is_finite() {
        return Err(DspError::InvalidInput("cam_step must be positive".into()));
    }
    validate_finite(freqs, "freqs")?;
    validate_finite(power, "power")?;

    let f_min = freqs
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(20.0);
    let f_max = freqs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let cam_lo = erb_cam(f_min);
    let cam_hi = erb_cam(f_max);
    let n_steps = ((cam_hi - cam_lo) / cam_step).floor().max(1.0) as usize + 1;
    let cam_grid: Vec<f64> = (0..n_steps)
        .map(|i| cam_lo + (cam_hi - cam_lo) * (i as f64 / (n_steps - 1) as f64))
        .collect();
    let slope_scale = (1.0 - 0.35 * (level_db - 51.0) / 51.0).clamp(0.3, 1.5);

    let mut excitation = Vec::with_capacity(n_steps);
    for &cam in &cam_grid {
        let fc = cam_to_hz(cam);
        let erb_hz = 24.7 * (4.37 * (fc / 1000.0) + 1.0);
        let p_base = 4.0 * fc / erb_hz;
        let p_lower = p_base * slope_scale;
        let p_upper = p_base;

        let mut w_sum = 0.0;
        let mut p_sum = 0.0;
        for (&f, &p_raw) in freqs.iter().zip(power.iter()) {
            let g = (f - fc) / fc;
            let abs_g = g.abs();
            if abs_g <= 4.0 {
                let pm = if g < 0.0 { p_lower } else { p_upper };
                let pg = pm * abs_g;
                let w = (1.0 + pg) * (-pg.min(80.0)).exp();
                w_sum += w;
                p_sum += w * p_raw.max(0.0);
            }
        }
        if w_sum <= 1e-30 {
            let nearest = freqs
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    ((**a - fc).abs())
                        .partial_cmp(&(**b - fc).abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            excitation.push(power[nearest].max(0.0));
        } else {
            excitation.push(p_sum / w_sum);
        }
    }
    Ok((cam_grid, excitation))
}

/// Fazenda (JASA 2015) modal-decay audibility threshold in seconds.
///
/// Interpolates log-linearly through `0.51 s @ 63 Hz -> 0.12 s @ 250 Hz`.
#[inline]
pub fn fazenda_decay_limit(f_hz: f64) -> f64 {
    let f = f_hz.max(1.0);
    let exponent = (0.12_f64 / 0.51).ln() / (250.0_f64 / 63.0).ln();
    0.51 * (f / 63.0).powf(exponent)
}

/// Excursion-aware Shannon water-filling per-bin boost power allocation.
///
/// `P_i* = max(0, mu / c_i - eta / |H_i|^2)`, with `c_i = 1 + (f_speaker_hz / f_i)^4`.
pub fn water_filling_boost_budget(
    freqs: &[f64],
    h_mag: &[f64],
    f_speaker_hz: f64,
    p_budget: f64,
) -> Result<Vec<f64>, DspError> {
    if freqs.len() != h_mag.len() {
        return Err(DspError::InvalidInput(
            "freqs and h_mag must have identical length".into(),
        ));
    }
    validate_finite(freqs, "freqs")?;
    validate_finite(h_mag, "h_mag")?;
    if p_budget <= 0.0 || freqs.is_empty() {
        return Ok(vec![0.0; freqs.len()]);
    }

    let fs_safe = f_speaker_hz.max(1.0);
    let inv_cost: Vec<f64> = freqs
        .iter()
        .map(|&f| {
            let ratio = fs_safe / f.max(1.0);
            1.0 / (1.0 + ratio * ratio * ratio * ratio)
        })
        .collect();
    let h_pow: Vec<f64> = h_mag
        .iter()
        .map(|&m| {
            let ms = m.max(1e-12);
            ms * ms
        })
        .collect();
    let eta = median(&h_pow);
    let threshold: Vec<f64> = h_pow.iter().map(|&hp| eta / hp.max(1e-24)).collect();

    let mut mu_lo = 0.0;
    let mut mu_hi = 1.0_f64;
    for (&thr, &ic) in threshold.iter().zip(inv_cost.iter()) {
        mu_hi = mu_hi.max((thr + p_budget) / ic.max(1e-30));
    }

    for _ in 0..120 {
        let mu_mid = 0.5 * (mu_lo + mu_hi);
        let p_sum: f64 = inv_cost
            .iter()
            .zip(threshold.iter())
            .map(|(&ic, &thr)| (mu_mid * ic - thr).max(0.0))
            .sum();
        if p_sum < p_budget {
            mu_lo = mu_mid;
        } else {
            mu_hi = mu_mid;
        }
        if (p_sum - p_budget).abs() <= 1e-12 * p_budget {
            break;
        }
    }

    let mu_star = 0.5 * (mu_lo + mu_hi);
    let mut alloc: Vec<f64> = inv_cost
        .iter()
        .zip(threshold.iter())
        .map(|(&ic, &thr)| (mu_star * ic - thr).max(0.0))
        .collect();
    let total: f64 = alloc.iter().sum();
    if total > 0.0 {
        let scale = p_budget / total;
        for a in &mut alloc {
            *a *= scale;
        }
    }
    Ok(alloc)
}

/// Pure-Rust 1D Brent's minimization method on `[a, b]`.
pub(crate) fn brent_minimize<F>(f: F, mut a: f64, mut b: f64, tol: f64, max_iter: usize) -> f64
where
    F: Fn(f64) -> f64,
{
    let phi = 0.381_966_011_250_105_1; // (3 - sqrt(5)) / 2
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    let mut x = a + phi * (b - a);
    let mut w = x;
    let mut v = x;
    let mut fx = f(x);
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0_f64;
    let mut e = 0.0_f64;

    for _ in 0..max_iter {
        let xm = 0.5 * (a + b);
        let tol1 = tol * x.abs() + 1e-10;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            break;
        }

        let mut use_golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u = x + d;
                if (u - a) < tol2 || (b - u) < tol2 {
                    d = if x < xm { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = phi * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else if d > 0.0 {
            x + tol1
        } else {
            x - tol1
        };

        let fu = f(u);
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    x
}

/// Solve 1D convex offset `c*` via Brent's method minimizing asymmetric EQ cost.
///
/// Returns `(offset_db, target_anchored_db, preamp_db)`.
pub fn anchor_target_curve(
    freqs: &[f64],
    mag_db: &[f64],
    target_shape_db: &[f64],
    weights: Option<&[f64]>,
    lambda_boost: f64,
    lambda_cut: f64,
) -> Result<(f64, Vec<f64>, f64), DspError> {
    let n = freqs.len();
    if n == 0 || mag_db.len() != n || target_shape_db.len() != n {
        return Err(DspError::InvalidInput(
            "freqs, mag_db, and target_shape_db must be non-empty with identical length".into(),
        ));
    }
    validate_finite(freqs, "freqs")?;
    validate_finite(mag_db, "mag_db")?;
    validate_finite(target_shape_db, "target_shape_db")?;

    let w_norm: Vec<f64> = match weights {
        None => vec![1.0 / n as f64; n],
        Some(ws) => {
            if ws.len() != n {
                return Err(DspError::InvalidInput(
                    "weights must match freqs length".into(),
                ));
            }
            validate_finite(ws, "weights")?;
            let clamped: Vec<f64> = ws.iter().map(|&v| v.max(0.0)).collect();
            let sum = clamped.iter().sum::<f64>().max(1e-30);
            clamped.into_iter().map(|v| v / sum).collect()
        }
    };

    let base_diff: Vec<f64> = target_shape_db
        .iter()
        .zip(mag_db.iter())
        .map(|(&t, &m)| t - m)
        .collect();
    let m_minus_t: Vec<f64> = base_diff.iter().map(|&d| -d).collect();
    let c_center = median(&m_minus_t);

    let loss = |c: f64| -> f64 {
        let mut cost = 0.0;
        let mut max_boost = 0.0_f64;
        for (&d, &w) in base_diff.iter().zip(w_norm.iter()) {
            let r = d + c;
            let asym = if r > 0.0 { lambda_boost } else { lambda_cut };
            cost += w * asym * r * r;
            if r > max_boost {
                max_boost = r;
            }
        }
        cost + 0.05 * max_boost * max_boost
    };

    let c_star = brent_minimize(loss, c_center - 40.0, c_center + 40.0, 1e-7, 200);
    let anchored: Vec<f64> = target_shape_db.iter().map(|&t| t + c_star).collect();
    let max_eq_db = anchored
        .iter()
        .zip(mag_db.iter())
        .map(|(&a, &m)| a - m)
        .fold(0.0_f64, f64::max);
    let preamp_db = -max_eq_db - 0.5;
    Ok((c_star, anchored, preamp_db))
}

// ---------------------------------------------------------------------------
// ISO 226:2023 Equal-Loudness-Level Contour Delta
// ---------------------------------------------------------------------------

const ISO226_2023_FREQS: [f64; 29] = [
    20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0,
    500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0,
    8000.0, 10000.0, 12500.0,
];

const ISO226_2023_ALPHA: [f64; 29] = [
    0.635, 0.602, 0.569, 0.537, 0.509, 0.482, 0.456, 0.433, 0.412, 0.391, 0.373, 0.357, 0.343,
    0.330, 0.320, 0.311, 0.303, 0.250, 0.246, 0.244, 0.243, 0.243, 0.243, 0.242, 0.242, 0.245,
    0.254, 0.271, 0.301,
];

const ISO226_2023_LU: [f64; 29] = [
    -31.6, -27.2, -23.0, -19.1, -15.9, -13.0, -10.3, -8.1, -6.2, -4.5, -3.1, -2.0, -1.1, -0.4, 0.0,
    0.3, 0.5, 0.0, -2.7, -4.1, -1.0, 1.7, 2.5, 1.2, -2.1, -7.1, -11.2, -10.7, -3.1,
];

const ISO226_2023_TF: [f64; 29] = [
    78.5, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9, 14.4, 11.4, 8.6, 6.2, 4.4, 3.0,
    2.2, 2.4, 3.5, 1.7, -1.3, -4.2, -6.0, -5.4, -1.5, 6.0, 12.6, 13.9, 12.3,
];

fn iso226_spl_at_phon(phon: f64) -> [f64; 29] {
    let ln = phon.clamp(10.0, 90.0);
    let mut spl = [0.0; 29];
    for i in 0..29 {
        let af = 4.47e-3 * (10.0_f64.powf(0.025 * ln) - 1.15)
            + (0.4 * 10.0_f64.powf((ISO226_2023_TF[i] + ISO226_2023_LU[i]) / 10.0 - 9.0))
                .powf(ISO226_2023_ALPHA[i]);
        spl[i] =
            (10.0 / ISO226_2023_ALPHA[i]) * af.max(1e-30).log10() - ISO226_2023_LU[i] + 94.0;
    }
    spl
}

/// Compute ISO 226:2023 relative equal-loudness EQ delta (dB) between `play_phon`
/// and `ref_phon`, normalized to `0.0 dB` at `1 kHz`.
pub fn iso226_2023_loudness_delta(freqs: &[f64], play_phon: f64, ref_phon: f64) -> Vec<f64> {
    let spl_play = iso226_spl_at_phon(play_phon);
    let spl_ref = iso226_spl_at_phon(ref_phon);
    let idx_1k = 17; // ISO226_2023_FREQS[17] == 1000.0
    let mut delta_table = [0.0; 29];
    for i in 0..29 {
        delta_table[i] = (spl_play[i] - spl_play[idx_1k]) - (spl_ref[i] - spl_ref[idx_1k]);
    }
    let log_ft: [f64; 29] = ISO226_2023_FREQS.map(|f| f.log10());
    let f_lo = ISO226_2023_FREQS[0];
    let f_hi = ISO226_2023_FREQS[28];
    freqs
        .iter()
        .map(|&f| {
            let lf = f.clamp(f_lo, f_hi).log10();
            interp_linear(lf, &log_ft, &delta_table)
        })
        .collect()
}
