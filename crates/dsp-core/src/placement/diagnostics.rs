//! ITU-R BS.1116 / GRADE room diagnostics with Barron & Lee (1988) baseline,
//! Lokki BDR anti-overdamping checks, and Acoustic Strehl Ratio.

use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};

use crate::types::DspError;

/// Early reflection severity classification per ITU-R BS.1116 / GRADE.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReflectionSeverity {
    /// Early reflection exceeding `-10 dB` within `15 ms`.
    Warning,
    /// Early reflection exceeding `-15 dB` within `15 ms`.
    CriticalBs1116,
}

/// Early reflection exceeding ITU-R BS.1116 / GRADE threshold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlaggedReflection {
    pub delay_ms: f64,
    pub path_diff_cm: f64,
    pub level_db_rel: f64,
    pub severity: ReflectionSeverity,
}

/// GRADE-style room diagnostic summary with Barron & Lee baseline and Lokki BDR check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GradeReport {
    pub direct_index: usize,
    pub t_m_target_s: f64,
    pub rt60_est_s: f64,
    pub c50_db: f64,
    pub c80_db: f64,
    pub c80_barron_db: f64,
    pub ts_ms: f64,
    pub flagged_reflections: Vec<FlaggedReflection>,
    pub bs1116_15db_reflections: Vec<FlaggedReflection>,
    pub overdamped_warning: bool,
    pub warnings: Vec<String>,
}

/// Exact analytic-signal envelope via discrete Hilbert transform (`scipy.signal.hilbert`).
pub fn hilbert_envelope(signal: &[f64]) -> Vec<f64> {
    let n = signal.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![signal[0].abs()];
    }
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    let ifft = planner.plan_fft_inverse(n);

    let mut buf: Vec<Complex64> = signal.iter().map(|&x| Complex64::new(x, 0.0)).collect();
    fft.process(&mut buf);

    if n % 2 == 0 {
        for v in &mut buf[1..n / 2] {
            *v *= 2.0;
        }
        for v in &mut buf[n / 2 + 1..] {
            *v = Complex64::new(0.0, 0.0);
        }
    } else {
        for v in &mut buf[1..(n + 1) / 2] {
            *v *= 2.0;
        }
        for v in &mut buf[(n + 1) / 2..] {
            *v = Complex64::new(0.0, 0.0);
        }
    }

    ifft.process(&mut buf);
    let inv_n = 1.0 / n as f64;
    buf.into_iter().map(|z| z.norm() * inv_n).collect()
}

/// Peak finder with height, prominence, and minimum spacing suppression
/// matching `scipy.signal.find_peaks` semantics.
fn find_peaks_with_prominence(
    x: &[f64],
    min_height: f64,
    min_distance: usize,
    min_prominence: f64,
) -> Vec<usize> {
    let n = x.len();
    if n < 3 {
        return Vec::new();
    }
    // Step 1: local maxima (handling flat plateaus by selecting midpoint).
    let mut candidates = Vec::new();
    let mut i = 1;
    while i < n - 1 {
        if x[i - 1] < x[i] {
            let mut i_ahead = i + 1;
            while i_ahead < n - 1 && x[i_ahead] == x[i] {
                i_ahead += 1;
            }
            if x[i_ahead] < x[i] {
                let peak = (i + i_ahead - 1) / 2;
                if x[peak] >= min_height {
                    candidates.push(peak);
                }
            }
            i = i_ahead;
        } else {
            i += 1;
        }
    }

    // Step 2: prominence filtering.
    let prom_filtered: Vec<usize> = candidates
        .into_iter()
        .filter(|&p| {
            let h = x[p];
            let mut left_min = h;
            let mut j = p;
            while j > 0 {
                j -= 1;
                if x[j] > h {
                    break;
                }
                if x[j] < left_min {
                    left_min = x[j];
                }
            }
            let mut right_min = h;
            let mut k = p;
            while k + 1 < n {
                k += 1;
                if x[k] > h {
                    break;
                }
                if x[k] < right_min {
                    right_min = x[k];
                }
            }
            let base = left_min.max(right_min);
            (h - base) >= min_prominence
        })
        .collect();

    if min_distance <= 1 || prom_filtered.is_empty() {
        return prom_filtered;
    }

    // Step 3: greedy distance suppression from highest peak down.
    let mut order: Vec<usize> = (0..prom_filtered.len()).collect();
    order.sort_by(|&a, &b| x[prom_filtered[b]].total_cmp(&x[prom_filtered[a]]));

    let mut keep = vec![true; prom_filtered.len()];
    for &idx in &order {
        if !keep[idx] {
            continue;
        }
        let pos = prom_filtered[idx];
        for (other, keep_flag) in keep.iter_mut().enumerate() {
            if other != idx && *keep_flag {
                let opos = prom_filtered[other];
                let d = pos.abs_diff(opos);
                if d < min_distance {
                    *keep_flag = false;
                }
            }
        }
    }

    prom_filtered
        .into_iter()
        .enumerate()
        .filter_map(|(i, p)| if keep[i] { Some(p) } else { None })
        .collect()
}

fn estimate_rt60_schroeder(ir_tail: &[f64], fs: u32) -> Option<f64> {
    let min_len = (0.08 * fs as f64) as usize;
    if ir_tail.len() < min_len {
        return None;
    }
    let n = ir_tail.len();
    let mut edc = vec![0.0_f64; n];
    let mut acc = 0.0;
    for i in (0..n).rev() {
        acc += ir_tail[i] * ir_tail[i];
        edc[i] = acc;
    }
    let e0 = edc[0];
    if e0 <= 1e-24 {
        return None;
    }
    let min_pts = 16usize.max((0.01 * fs as f64) as usize);
    let mut sum_t = 0.0;
    let mut sum_y = 0.0;
    let mut sum_tt = 0.0;
    let mut sum_ty = 0.0;
    let mut count = 0usize;
    let inv_fs = 1.0 / fs as f64;
    for (i, &e) in edc.iter().enumerate() {
        let db = 10.0 * (e / e0).max(1e-12).log10();
        if (-25.0..=-5.0).contains(&db) {
            let t = i as f64 * inv_fs;
            sum_t += t;
            sum_y += db;
            sum_tt += t * t;
            sum_ty += t * db;
            count += 1;
        }
    }
    if count < min_pts {
        return None;
    }
    let cf = count as f64;
    let denom = cf * sum_tt - sum_t * sum_t;
    if denom.abs() < 1e-24 {
        return None;
    }
    let slope = (cf * sum_ty - sum_t * sum_y) / denom;
    if slope >= -1.0 {
        return None;
    }
    Some((-60.0 / slope).clamp(0.05, 5.0))
}

/// Analyze an impulse response with ITU-R BS.1116, Barron & Lee (1988), and Lokki BDR rules.
pub fn analyze_grade(
    ir: &[f64],
    fs: u32,
    volume_m3: f64,
    c: f64,
    source_distance_m: f64,
    rt60_est: Option<f64>,
    j_lf: Option<f64>,
) -> Result<GradeReport, DspError> {
    if ir.is_empty() {
        return Err(DspError::InvalidInput("ir must be non-empty".into()));
    }
    if fs == 0 || volume_m3 <= 0.0 || source_distance_m <= 0.0 || c <= 0.0 {
        return Err(DspError::InvalidInput(
            "fs, volume_m3, source_distance_m, and c must be strictly positive".into(),
        ));
    }

    let (idx0, _) = ir
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap();
    let h_post = &ir[idx0..];
    let env = hilbert_envelope(h_post);

    let ref_end = 1usize.max((0.002 * fs as f64) as usize).min(env.len());
    let mut env_ref = env[..ref_end].iter().copied().fold(0.0_f64, f64::max);
    if env_ref <= 1e-20 {
        env_ref = env.iter().copied().fold(0.0_f64, f64::max) + 1e-20;
    }
    let etc_db: Vec<f64> = env
        .iter()
        .map(|&v| 20.0 * (v / env_ref).max(1e-12).log10())
        .collect();

    // Flag early reflections inside 1–15 ms after direct arrival.
    let win_start = 1usize.max((0.001 * fs as f64).round() as usize);
    let win_end = h_post
        .len()
        .min((0.015 * fs as f64).round() as usize + 1);
    let min_dist_samp = 1usize.max((0.0005 * fs as f64).round() as usize);

    let mut flagged_10 = Vec::new();
    let mut flagged_15 = Vec::new();

    if win_end > win_start + 2 {
        let segment = &etc_db[win_start..win_end];
        let peaks = find_peaks_with_prominence(segment, -15.0, min_dist_samp, 2.0);
        for p in peaks {
            let samp = win_start + p;
            let lvl = etc_db[samp];
            let dt_ms = 1000.0 * samp as f64 / fs as f64;
            let dd_cm = c * (dt_ms * 0.001) * 100.0;
            if lvl > -10.0 {
                let item = FlaggedReflection {
                    delay_ms: dt_ms,
                    path_diff_cm: dd_cm,
                    level_db_rel: lvl,
                    severity: ReflectionSeverity::Warning,
                };
                flagged_10.push(item.clone());
                flagged_15.push(item);
            } else if lvl > -15.0 {
                flagged_15.push(FlaggedReflection {
                    delay_ms: dt_ms,
                    path_diff_cm: dd_cm,
                    level_db_rel: lvl,
                    severity: ReflectionSeverity::CriticalBs1116,
                });
            }
        }
    }

    // ISO 3382-1 energy ratios (C50, C80, Ts).
    let n50 = h_post.len().min((0.050 * fs as f64).round() as usize);
    let n80 = h_post.len().min((0.080 * fs as f64).round() as usize);
    let mut e_50 = 0.0;
    let mut e_late50 = 0.0;
    let mut e_80 = 0.0;
    let mut e_late80 = 0.0;
    let mut e_total = 0.0;
    let mut t_e_sum = 0.0;
    let inv_fs = 1.0 / fs as f64;
    for (i, &h) in h_post.iter().enumerate() {
        let e = h * h;
        e_total += e;
        t_e_sum += (i as f64 * inv_fs) * e;
        if i < n50 {
            e_50 += e;
        } else {
            e_late50 += e;
        }
        if i < n80 {
            e_80 += e;
        } else {
            e_late80 += e;
        }
    }
    let e_total_safe = e_total + 1e-30;
    let c50_db = 10.0 * (e_50.max(1e-30) / e_late50.max(1e-30)).log10();
    let c80_db = 10.0 * (e_80.max(1e-30) / e_late80.max(1e-30)).log10();
    let ts_ms = 1000.0 * t_e_sum / e_total_safe;

    // ITU-R BS.1116 reverberation target.
    let t_m_target = 0.25 * (volume_m3 / 100.0).cbrt();

    // Barron & Lee (1988) Revised Theory baseline for C80.
    let rt60 = rt60_est
        .or_else(|| estimate_rt60_schroeder(h_post, fs))
        .unwrap_or(t_m_target)
        .max(0.05);
    let d_barron = 100.0 / (source_distance_m * source_distance_m);
    let att = (-0.04 * source_distance_m / rt60).exp();
    let rev_scale = (31200.0 * rt60 / volume_m3) * att;
    let e_barron = rev_scale * (1.0 - (-1.11 / rt60).exp());
    let l_barron = rev_scale * (-1.11 / rt60).exp();
    let c80_barron_db = 10.0 * ((d_barron + e_barron).max(1e-30) / l_barron.max(1e-30)).log10();

    // Lokki BDR anti-overdamping rule.
    let overdamped = ts_ms < 6.0 || c80_db > 22.0 || j_lf.is_some_and(|v| v < 0.08);
    let mut warnings = Vec::new();
    if !flagged_10.is_empty() {
        let worst = flagged_10
            .iter()
            .max_by(|a, b| a.level_db_rel.total_cmp(&b.level_db_rel))
            .unwrap();
        warnings.push(format!(
            "{} early reflection(s) > -10 dB within 15 ms (worst at {:.2} ms).",
            flagged_10.len(),
            worst.delay_ms
        ));
    }
    if overdamped {
        let mut reasons = Vec::new();
        if ts_ms < 6.0 {
            reasons.push(format!("Ts={ts_ms:.1} ms < 6 ms"));
        }
        if c80_db > 22.0 {
            reasons.push(format!("C80={c80_db:.1} dB > +22 dB"));
        }
        if let Some(j) = j_lf {
            if j < 0.08 {
                reasons.push(format!("J_LF={j:.3} < 0.08"));
            }
        }
        warnings.push(format!(
            "Lokki BDR anti-overdamping warning: {}.",
            reasons.join(", ")
        ));
    }

    Ok(GradeReport {
        direct_index: idx0,
        t_m_target_s: t_m_target,
        rt60_est_s: rt60,
        c50_db,
        c80_db,
        c80_barron_db,
        ts_ms,
        flagged_reflections: flagged_10,
        bs1116_15db_reflections: flagged_15,
        overdamped_warning: overdamped,
        warnings,
    })
}

/// Per-frequency Acoustic Strehl Ratio `S(f) = |(1/M) * sum_m exp(i * phi[m][f])|^2`
/// across listening-sphere positions `m`.
pub fn acoustic_strehl_per_freq(phase_rad_matrix: &[Vec<f64>]) -> Result<Vec<f64>, DspError> {
    if phase_rad_matrix.is_empty() {
        return Err(DspError::InvalidInput(
            "phase_rad_matrix must have at least one row".into(),
        ));
    }
    let n_freq = phase_rad_matrix[0].len();
    if n_freq == 0 {
        return Err(DspError::InvalidInput(
            "phase_rad_matrix rows must be non-empty".into(),
        ));
    }
    if phase_rad_matrix.iter().any(|row| row.len() != n_freq) {
        return Err(DspError::InvalidInput(
            "phase_rad_matrix must be rectangular".into(),
        ));
    }
    let inv_m = 1.0 / phase_rad_matrix.len() as f64;
    let mut out = Vec::with_capacity(n_freq);
    for col in 0..n_freq {
        let mut sum_re = 0.0;
        let mut sum_im = 0.0;
        for row in phase_rad_matrix {
            let p = row[col];
            sum_re += p.cos();
            sum_im += p.sin();
        }
        let mr = sum_re * inv_m;
        let mi = sum_im * inv_m;
        out.push((mr * mr + mi * mi).clamp(0.0, 1.0));
    }
    Ok(out)
}

/// Scalar sweet-spot Acoustic Strehl Ratio averaged across frequencies (`[0.0, 1.0]`).
///
/// Equals `1.0` when all spatial positions are phase-aligned and decays as
/// `exp(-sigma_phi^2)` (Maréchal approximation) for small phase errors.
pub fn acoustic_strehl_ratio(phase_rad_matrix: &[Vec<f64>]) -> Result<f64, DspError> {
    let per_freq = acoustic_strehl_per_freq(phase_rad_matrix)?;
    Ok(per_freq.iter().sum::<f64>() / per_freq.len() as f64)
}
