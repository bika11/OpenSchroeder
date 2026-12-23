//! Exact float64 RBJ biquad design, cancellation-safe magnitude response, PEQ fitting,
//! and wrap-free circular cosine APF2 crossover phase alignment.

use crate::drc::analysis::validate_finite;
use crate::types::{BiquadBand, BiquadKind, DspError, SosCoeffs};
use std::f64::consts::PI;

/// Compute normalized `f64` RBJ biquad coefficients (`a0 = 1.0`).
pub fn rbj_biquad_coeffs(
    kind: BiquadKind,
    f0: f64,
    gain_db: f64,
    q: f64,
    fs: f64,
) -> Result<SosCoeffs, DspError> {
    if fs <= 0.0 || !fs.is_finite() {
        return Err(DspError::InvalidInput("fs must be positive".into()));
    }
    if !(f0 > 0.0 && f0 < 0.5 * fs) || !f0.is_finite() {
        return Err(DspError::InvalidInput(format!(
            "f0={f0} must be in (0, fs/2={})",
            0.5 * fs
        )));
    }
    if kind != BiquadKind::AllPass1 && (q <= 0.0 || !q.is_finite()) {
        return Err(DspError::InvalidInput(format!("q={q} must be positive")));
    }

    let w0 = 2.0 * PI * f0 / fs;
    let cos_w0 = w0.cos();
    let sin_w0 = w0.sin();
    let amp = 10.0_f64.powf(gain_db / 40.0);

    let (b0, b1, b2, a0, a1, a2) = match kind {
        BiquadKind::Peaking => {
            let alpha = sin_w0 / (2.0 * q);
            (
                1.0 + alpha * amp,
                -2.0 * cos_w0,
                1.0 - alpha * amp,
                1.0 + alpha / amp,
                -2.0 * cos_w0,
                1.0 - alpha / amp,
            )
        }
        BiquadKind::LowShelf => {
            let alpha = sin_w0 / (2.0 * q);
            let two_sqrt_a_alpha = 2.0 * amp.sqrt() * alpha;
            (
                amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha),
                2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cos_w0),
                amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha),
                (amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha,
                -2.0 * ((amp - 1.0) + (amp + 1.0) * cos_w0),
                (amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha,
            )
        }
        BiquadKind::HighShelf => {
            let alpha = sin_w0 / (2.0 * q);
            let two_sqrt_a_alpha = 2.0 * amp.sqrt() * alpha;
            (
                amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha),
                -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cos_w0),
                amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha),
                (amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha,
                2.0 * ((amp - 1.0) - (amp + 1.0) * cos_w0),
                (amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha,
            )
        }
        BiquadKind::AllPass2 => {
            let alpha = sin_w0 / (2.0 * q);
            (
                1.0 - alpha,
                -2.0 * cos_w0,
                1.0 + alpha,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            )
        }
        BiquadKind::AllPass1 => {
            let t = (PI * f0 / fs).tan();
            let a = (t - 1.0) / (t + 1.0);
            (a, 1.0, 0.0, 1.0, a, 0.0)
        }
    };

    Ok(SosCoeffs {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    })
}

/// Cancellation-safe biquad magnitude response in dB using `u = sin²(πf/fs)`.
pub fn biquad_mag_db(c: &SosCoeffs, freqs: &[f64], fs: f64) -> Vec<f64> {
    let num_dc = 0.5 * (c.b0 + c.b1 + c.b2);
    let den_dc = 0.5 * (1.0 + c.a1 + c.a2);
    let num_dc2 = num_dc * num_dc;
    let den_dc2 = den_dc * den_dc;
    let num_lin = c.b0 * c.b1 + 4.0 * c.b0 * c.b2 + c.b1 * c.b2;
    let num_quad = 4.0 * c.b0 * c.b2;
    let den_lin = c.a1 + 4.0 * c.a2 + c.a1 * c.a2;
    let den_quad = 4.0 * c.a2;
    let k = PI / fs;

    freqs
        .iter()
        .map(|&f| {
            let s = (k * f).sin();
            let u = s * s;
            let num = (num_dc2 - u * num_lin + num_quad * u * u).max(1e-30);
            let den = (den_dc2 - u * den_lin + den_quad * u * u).max(1e-30);
            10.0 * (num / den).log10()
        })
        .collect()
}

/// Biquad phase response in radians on `freqs`.
pub fn biquad_phase_rad(c: &SosCoeffs, freqs: &[f64], fs: f64) -> Vec<f64> {
    let k = -2.0 * PI / fs;
    freqs
        .iter()
        .map(|&f| {
            let w = k * f;
            let (s1, c1) = w.sin_cos();
            let c2 = c1 * c1 - s1 * s1;
            let s2 = 2.0 * s1 * c1;
            let num_re = c.b0 + c.b1 * c1 + c.b2 * c2;
            let num_im = c.b1 * s1 + c.b2 * s2;
            let den_re = 1.0 + c.a1 * c1 + c.a2 * c2;
            let den_im = c.a1 * s1 + c.a2 * s2;
            // arg(num / den) = arg(num * conj(den))
            let re = num_re * den_re + num_im * den_im;
            let im = num_im * den_re - num_re * den_im;
            im.atan2(re)
        })
        .collect()
}

fn eval_peq_stack_db(params: &[f64], freqs: &[f64], fs: f64) -> Vec<f64> {
    let n_bands = params.len() / 3;
    let mut total = vec![0.0; freqs.len()];
    for i in 0..n_bands {
        let f0 = params[3 * i].exp();
        let g = params[3 * i + 1];
        let q = params[3 * i + 2].exp();
        if let Ok(c) = rbj_biquad_coeffs(BiquadKind::Peaking, f0, g, q, fs) {
            let m = biquad_mag_db(&c, freqs, fs);
            for (t, v) in total.iter_mut().zip(m.iter()) {
                *t += *v;
            }
        }
    }
    total
}

fn huber_cost(
    params: &[f64],
    freqs: &[f64],
    mag_db: &[f64],
    target_db: &[f64],
    blim: &[f64],
    fs: f64,
) -> f64 {
    let eq = eval_peq_stack_db(params, freqs, fs);
    let delta = 1.5_f64;
    let mut cost = 0.0;
    for i in 0..freqs.len() {
        let r = (mag_db[i] + eq[i] - target_db[i]).abs();
        let h = if r <= delta {
            0.5 * r * r
        } else {
            delta * (r - 0.5 * delta)
        };
        let excess = (eq[i] - blim[i]).max(0.0);
        // Strong asymmetric quadratic barrier to strictly honor per-bin boost limits (NMP nulls)
        cost += h + 100.0 * excess * excess;
    }
    cost
}

/// Fit peaking biquads via greedy peak-picking + damped coordinate / Gauss-Newton polish
/// in `(ln f_i, gain_db_i, ln Q_i)` space honoring per-bin `boost_limit_db` and `max_bands`.
pub fn fit_peq_biquads(
    freqs: &[f64],
    mag_db: &[f64],
    target_db: &[f64],
    boost_limit_db: &[f64],
    max_bands: usize,
    fs: f64,
) -> Result<Vec<BiquadBand>, DspError> {
    let n = freqs.len();
    if n == 0 || mag_db.len() != n || target_db.len() != n || boost_limit_db.len() != n {
        return Err(DspError::InvalidInput(
            "freqs, mag_db, target_db, and boost_limit_db must be non-empty with equal length"
                .into(),
        ));
    }
    validate_finite(freqs, "freqs")?;
    validate_finite(mag_db, "mag_db")?;
    validate_finite(target_db, "target_db")?;
    validate_finite(boost_limit_db, "boost_limit_db")?;

    let blim: Vec<f64> = boost_limit_db.iter().map(|&v| v.max(0.0)).collect();
    let f_min_in = freqs.iter().copied().fold(f64::INFINITY, f64::min);
    let f_max_in = freqs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let f_lo = 20.0_f64.max(f_min_in);
    let f_hi = (20_000.0_f64).min(0.45 * fs).min(f_max_in);
    if f_lo >= f_hi || max_bands == 0 {
        return Ok(Vec::new());
    }

    let mut active: Vec<bool> = freqs.iter().map(|&f| f >= f_lo && f <= f_hi).collect();
    let mut cur_eq = vec![0.0; n];
    let mut seeds: Vec<(f64, f64, f64)> = Vec::new();

    for _ in 0..max_bands {
        let mut best_idx = None;
        let mut best_abs = 0.0_f64;
        let mut best_g = 0.0_f64;
        for i in 0..n {
            if !active[i] {
                continue;
            }
            let err = target_db[i] - (mag_db[i] + cur_eq[i]);
            let rem_boost = (blim[i] - cur_eq[i]).max(0.0);
            let desired = if err > 0.0 { err.min(rem_boost) } else { err };
            if desired.abs() > best_abs {
                best_abs = desired.abs();
                best_g = desired;
                best_idx = Some(i);
            }
        }
        let Some(idx) = best_idx else {
            break;
        };
        if best_abs < 0.25 {
            break;
        }
        let f0 = freqs[idx].clamp(f_lo, f_hi);
        let gain_init = best_g.clamp(-18.0, blim[idx].min(12.0));
        if gain_init.abs() < 0.1 {
            active[idx] = false;
            continue;
        }

        let half = 0.5 * best_g.abs();
        let sign = if best_g > 0.0 { 1.0 } else { -1.0 };
        let desired_at = |k: usize| -> f64 {
            let err = target_db[k] - (mag_db[k] + cur_eq[k]);
            let rem_boost = (blim[k] - cur_eq[k]).max(0.0);
            if err > 0.0 {
                err.min(rem_boost)
            } else {
                err
            }
        };
        let mut lo_i = idx;
        while lo_i > 0 && sign * desired_at(lo_i) > half {
            lo_i -= 1;
        }
        let mut hi_i = idx;
        while hi_i + 1 < n && sign * desired_at(hi_i) > half {
            hi_i += 1;
        }
        let bw = (freqs[hi_i] - freqs[lo_i]).max(f0 / 12.0);
        let q_max = if f0 > 300.0 { 6.0 } else { 12.0 };
        let q_init = (f0 / bw).clamp(0.5, q_max);

        let c = rbj_biquad_coeffs(BiquadKind::Peaking, f0, gain_init, q_init, fs)?;
        let m = biquad_mag_db(&c, freqs, fs);
        for (ce, v) in cur_eq.iter_mut().zip(m.iter()) {
            *ce += *v;
        }
        seeds.push((f0, gain_init, q_init));
    }

    if seeds.is_empty() {
        return Ok(Vec::new());
    }

    let n_b = seeds.len();
    let mut x = Vec::with_capacity(3 * n_b);
    let mut lb = Vec::with_capacity(3 * n_b);
    let mut ub = Vec::with_capacity(3 * n_b);
    for &(f0, g0, q0) in &seeds {
        let q_hi: f64 = if f0 > 300.0 { 6.0 } else { 12.0 };
        x.extend_from_slice(&[f0.ln(), g0, q0.ln()]);
        lb.extend_from_slice(&[f_lo.ln(), -18.0, 0.35_f64.ln()]);
        ub.extend_from_slice(&[f_hi.ln(), 12.0, q_hi.ln()]);
    }

    // Damped coordinate / pattern polish in (ln f, gain, ln Q) space
    let mut best_cost = huber_cost(&x, freqs, mag_db, target_db, &blim, fs);
    let mut step_sizes = [0.20_f64, 2.0_f64, 0.35_f64];
    for _round in 0..8 {
        let mut improved = false;
        for b in 0..n_b {
            for d in 0..3 {
                let idx = 3 * b + d;
                let step = step_sizes[d];
                let orig = x[idx];
                let mut found = false;
                for dir in [-1.0_f64, 1.0_f64] {
                    let cand = (orig + dir * step).clamp(lb[idx], ub[idx]);
                    if (cand - orig).abs() < 1e-9 {
                        continue;
                    }
                    x[idx] = cand;
                    let c = huber_cost(&x, freqs, mag_db, target_db, &blim, fs);
                    if c + 1e-9 < best_cost {
                        best_cost = c;
                        improved = true;
                        found = true;
                        break;
                    }
                }
                if !found {
                    x[idx] = orig;
                }
            }
        }
        if !improved {
            for s in &mut step_sizes {
                *s *= 0.5;
            }
            if step_sizes[1] < 0.03 {
                break;
            }
        }
    }

    let mut bands = Vec::with_capacity(n_b);
    for b in 0..n_b {
        let f0 = x[3 * b].exp();
        let g = x[3 * b + 1];
        let q = x[3 * b + 2].exp();
        if g.abs() < 0.1 {
            continue;
        }
        bands.push(BiquadBand {
            kind: BiquadKind::Peaking,
            freq_hz: f0,
            gain_db: g,
            q,
            enabled: true,
        });
    }
    Ok(bands)
}

/// Which branch receives the optimizing 2nd-order all-pass filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApfTarget {
    Sub,
    Main,
}

/// Result of wrap-free circular cosine APF2 crossover phase alignment.
#[derive(Debug, Clone, PartialEq)]
pub struct ApfCrossoverSolution {
    pub target: ApfTarget,
    pub polarity: i8,
    pub f0_hz: f64,
    pub q: f64,
    pub coherence: f64,
    pub coeffs: SosCoeffs,
}

/// Optimize a 2nd-order all-pass filter + polarity via wrap-free circular cosine loss
/// `mean(cos(delta_phi))` across `[0.5 * fc_hz, 2.0 * fc_hz]`.
pub fn optimize_apf_crossover(
    freqs: &[f64],
    phi_mb: &[f64],
    phi_sub: &[f64],
    fc_hz: f64,
    fs: f64,
) -> Result<ApfCrossoverSolution, DspError> {
    let n = freqs.len();
    if n == 0 || phi_mb.len() != n || phi_sub.len() != n {
        return Err(DspError::InvalidInput(
            "freqs, phi_mb, and phi_sub must be non-empty with identical length".into(),
        ));
    }
    validate_finite(freqs, "freqs")?;
    validate_finite(phi_mb, "phi_mb")?;
    validate_finite(phi_sub, "phi_sub")?;

    let mut fb = Vec::new();
    let mut pmb = Vec::new();
    let mut psb = Vec::new();
    for i in 0..n {
        if freqs[i] >= 0.5 * fc_hz && freqs[i] <= 2.0 * fc_hz {
            fb.push(freqs[i]);
            pmb.push(phi_mb[i]);
            psb.push(phi_sub[i]);
        }
    }
    if fb.len() < 3 {
        fb = freqs.to_vec();
        pmb = phi_mb.to_vec();
        psb = phi_sub.to_vec();
    }

    let f_lo = 10.0_f64.max(0.25 * fc_hz);
    let f_hi = (0.45 * fs).min(4.0 * fc_hz);

    let eval_coh = |target: ApfTarget, polarity: i8, f0: f64, q: f64| -> f64 {
        let Ok(c) = rbj_biquad_coeffs(BiquadKind::AllPass2, f0, 0.0, q, fs) else {
            return -2.0;
        };
        let phi_apf = biquad_phase_rad(&c, &fb, fs);
        let pol_shift = if polarity == 1 { 0.0 } else { PI };
        let sum: f64 = (0..fb.len())
            .map(|i| {
                let delta = match target {
                    ApfTarget::Sub => pmb[i] - (psb[i] + pol_shift + phi_apf[i]),
                    ApfTarget::Main => (pmb[i] + phi_apf[i]) - (psb[i] + pol_shift),
                };
                delta.cos()
            })
            .sum();
        sum / fb.len() as f64
    };

    let mut best_score = -2.0_f64;
    let mut best_target = ApfTarget::Sub;
    let mut best_pol = 1_i8;
    let mut best_f0 = fc_hz.clamp(f_lo, f_hi);
    let mut best_q = 0.707_f64;

    let n_f = 17usize;
    let n_q = 9usize;
    for &pol in &[1_i8, -1_i8] {
        for &target in &[ApfTarget::Sub, ApfTarget::Main] {
            for fi in 0..n_f {
                let f0 = f_lo * (f_hi / f_lo).powf(fi as f64 / (n_f - 1) as f64);
                for qi in 0..n_q {
                    let q = 0.35 * (3.5_f64 / 0.35).powf(qi as f64 / (n_q - 1) as f64);
                    let coh = eval_coh(target, pol, f0, q);
                    if coh > best_score {
                        best_score = coh;
                        best_target = target;
                        best_pol = pol;
                        best_f0 = f0;
                        best_q = q;
                    }
                }
            }
        }
    }

    // Local pattern polish in (ln f0, ln Q)
    let mut lf = best_f0.ln();
    let mut lq = best_q.ln();
    let lf_lo = f_lo.ln();
    let lf_hi = f_hi.ln();
    let lq_lo = 0.3_f64.ln();
    let lq_hi = 5.0_f64.ln();
    let mut step = 0.12_f64;
    for _ in 0..24 {
        let mut improved = false;
        for &(df, dq) in &[
            (step, 0.0),
            (-step, 0.0),
            (0.0, step),
            (0.0, -step),
            (step, step),
            (step, -step),
            (-step, step),
            (-step, -step),
        ] {
            let nf = (lf + df).clamp(lf_lo, lf_hi);
            let nq = (lq + dq).clamp(lq_lo, lq_hi);
            let c = eval_coh(best_target, best_pol, nf.exp(), nq.exp());
            if c > best_score + 1e-8 {
                best_score = c;
                lf = nf;
                lq = nq;
                improved = true;
            }
        }
        if !improved {
            step *= 0.5;
            if step < 1e-4 {
                break;
            }
        }
    }

    let f0_opt = lf.exp();
    let q_opt = lq.exp();
    let coeffs = rbj_biquad_coeffs(BiquadKind::AllPass2, f0_opt, 0.0, q_opt, fs)?;
    Ok(ApfCrossoverSolution {
        target: best_target,
        polarity: best_pol,
        f0_hz: f0_opt,
        q: q_opt,
        coherence: best_score,
        coeffs,
    })
}
