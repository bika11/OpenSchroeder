//! Joint L+R inverse acoustic chirp trilateration via Huber-IRLS Levenberg–Marquardt
//! (`nalgebra`, Spec 0005 §2.3).

use nalgebra::{SMatrix, SVector};
use serde::{Deserialize, Serialize};

use crate::types::{DspError, Vec3};

/// Result of joint L+R speaker pinning with shared clock-offset estimation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerPinResult {
    pub left: Vec3,
    pub right: Vec3,
    /// Shared DAC/ADC clock offset expressed as path length `b = c * tau_0` (meters).
    pub clock_offset_m: f64,
    /// Shared DAC/ADC clock offset in seconds (`tau_0 = b / c`).
    pub clock_offset_s: f64,
    /// RMSE across all measurements (meters).
    pub rmse_m: f64,
    /// RMSE across inlier measurements (`|residual| <= 0.10 m`).
    pub inlier_rmse_m: f64,
    pub iterations: usize,
    pub left_residuals_m: Vec<f64>,
    pub right_residuals_m: Vec<f64>,
    pub outlier_indices_left: Vec<usize>,
    pub outlier_indices_right: Vec<usize>,
}

/// Huber weight for residual `r` and threshold `delta`.
#[inline]
fn huber_weight(r: f64, delta: f64) -> f64 {
    let a = r.abs();
    if a <= delta { 1.0 } else { delta / a }
}

/// Huber loss contribution for residual `r` and threshold `delta`.
#[inline]
fn huber_loss(r: f64, delta: f64) -> f64 {
    let a = r.abs();
    if a <= delta {
        0.5 * a * a
    } else {
        delta * (a - 0.5 * delta)
    }
}

/// Tukey biweight (redescending M-estimator) that completely zeros out
/// same-sign acoustic multipath outliers (`|r| >= c_tukey`).
#[inline]
fn tukey_weight(r: f64, c_tukey: f64) -> f64 {
    let u = (r / c_tukey).abs();
    if u >= 1.0 {
        0.0
    } else {
        let t = 1.0 - u * u;
        t * t
    }
}

/// Tukey biweight loss `rho(r)`.
#[inline]
fn tukey_loss(r: f64, c_tukey: f64) -> f64 {
    let c2 = c_tukey * c_tukey;
    let u = (r / c_tukey).abs();
    if u >= 1.0 {
        c2 / 6.0
    } else {
        let t = 1.0 - u * u;
        (c2 / 6.0) * (1.0 - t * t * t)
    }
}

/// Median helper for slice of `f64`.
fn median(vals: &[f64]) -> f64 {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let m = s.len() / 2;
    if s.len() % 2 == 1 {
        s[m]
    } else {
        0.5 * (s[m - 1] + s[m])
    }
}

/// Total weighted robust objective for state `theta = [sLx, sLy, sLz, sRx, sRy, sRz, b]`.
fn total_robust_loss(
    theta: &SVector<f64, 7>,
    mics: &[Vec3],
    r_left: &[f64],
    r_right: &[f64],
    delta: f64,
    use_tukey: bool,
) -> f64 {
    let sl = Vec3::new(theta[0], theta[1], theta[2]);
    let sr = Vec3::new(theta[3], theta[4], theta[5]);
    let b = theta[6];
    let mut loss = 0.0_f64;
    for k in 0..mics.len() {
        let el = mics[k].dist(&sl) + b - r_left[k];
        let er = mics[k].dist(&sr) + b - r_right[k];
        if use_tukey {
            loss += tukey_loss(el, delta) + tukey_loss(er, delta);
        } else {
            loss += huber_loss(el, delta) + huber_loss(er, delta);
        }
    }
    loss
}

/// Solve one IRLS Levenberg–Marquardt stage starting from `theta`.
fn run_lm_stage(
    mut theta: SVector<f64, 7>,
    mics: &[Vec3],
    r_left: &[f64],
    r_right: &[f64],
    delta: f64,
    use_tukey: bool,
    max_iters: usize,
) -> (SVector<f64, 7>, usize) {
    let mut lambda = 1e-3_f64;
    let mut current_loss = total_robust_loss(&theta, mics, r_left, r_right, delta, use_tukey);
    let mut iters = 0_usize;

    for _ in 0..max_iters {
        iters += 1;
        let sl = Vec3::new(theta[0], theta[1], theta[2]);
        let sr = Vec3::new(theta[3], theta[4], theta[5]);
        let b = theta[6];

        let mut h = SMatrix::<f64, 7, 7>::zeros();
        let mut g = SVector::<f64, 7>::zeros();

        for k in 0..mics.len() {
            let p = mics[k];

            // Left speaker residual row
            let dl_vec = [sl.x - p.x, sl.y - p.y, sl.z - p.z];
            let dl = (dl_vec[0] * dl_vec[0] + dl_vec[1] * dl_vec[1] + dl_vec[2] * dl_vec[2])
                .sqrt()
                .max(1e-9);
            let el = dl + b - r_left[k];
            let wl = if use_tukey {
                tukey_weight(el, delta)
            } else {
                huber_weight(el, delta)
            };
            let jl = SVector::<f64, 7>::from_column_slice(&[
                dl_vec[0] / dl,
                dl_vec[1] / dl,
                dl_vec[2] / dl,
                0.0,
                0.0,
                0.0,
                1.0,
            ]);
            h += jl * jl.transpose() * wl;
            g += jl * (wl * el);

            // Right speaker residual row
            let dr_vec = [sr.x - p.x, sr.y - p.y, sr.z - p.z];
            let dr = (dr_vec[0] * dr_vec[0] + dr_vec[1] * dr_vec[1] + dr_vec[2] * dr_vec[2])
                .sqrt()
                .max(1e-9);
            let er = dr + b - r_right[k];
            let wr = if use_tukey {
                tukey_weight(er, delta)
            } else {
                huber_weight(er, delta)
            };
            let jr = SVector::<f64, 7>::from_column_slice(&[
                0.0,
                0.0,
                0.0,
                dr_vec[0] / dr,
                dr_vec[1] / dr,
                dr_vec[2] / dr,
                1.0,
            ]);
            h += jr * jr.transpose() * wr;
            g += jr * (wr * er);
        }

        // Damped normal equations (Marquardt scaling).
        let mut accepted = false;
        for _ in 0..12 {
            let mut h_damp = h;
            for d in 0..7 {
                h_damp[(d, d)] += lambda * h[(d, d)].max(1e-6) + 1e-12;
            }
            let Some(chol) = h_damp.cholesky() else {
                lambda *= 10.0;
                continue;
            };
            let step = -chol.solve(&g);
            if !step.iter().all(|v| v.is_finite()) {
                lambda *= 10.0;
                continue;
            }
            let cand = theta + step;
            let cand_loss = total_robust_loss(&cand, mics, r_left, r_right, delta, use_tukey);
            if cand_loss < current_loss {
                let step_norm = step.norm();
                theta = cand;
                current_loss = cand_loss;
                lambda = (lambda * 0.3).max(1e-12);
                accepted = true;
                if step_norm < 1e-11 {
                    return (theta, iters);
                }
                break;
            }
            lambda = (lambda * 5.0).min(1e12);
        }

        if !accepted {
            break;
        }
    }

    (theta, iters)
}

/// Jointly trilaterate `(s_L, s_R, b)` under a shared asynchronous DAC/ADC clock offset
/// `b = c * tau_0` using two-stage Huber-IRLS Levenberg–Marquardt (`nalgebra`).
///
/// Requires `K >= 6` diverse 3D microphone poses (Spec 0005 §2.3) so all 7 unknowns
/// are well-constrained even in the presence of multipath outlier frames.
pub fn pin_speakers_joint_lr_trilateration(
    mic_positions: &[Vec3],
    toa_left_s: &[f64],
    toa_right_s: &[f64],
    c: f64,
) -> Result<SpeakerPinResult, DspError> {
    let k = mic_positions.len();
    if k < 6 {
        return Err(DspError::InsufficientData(format!(
            "joint L+R trilateration requires >= 6 mic poses, got {k}"
        )));
    }
    if toa_left_s.len() != k || toa_right_s.len() != k {
        return Err(DspError::InvalidInput(
            "mic_positions, toa_left_s, and toa_right_s must have identical lengths".into(),
        ));
    }
    if !c.is_finite() || c <= 0.0 {
        return Err(DspError::InvalidInput(
            "speed of sound c must be positive and finite".into(),
        ));
    }

    let r_left: Vec<f64> = toa_left_s.iter().map(|&t| t * c).collect();
    let r_right: Vec<f64> = toa_right_s.iter().map(|&t| t * c).collect();

    // Centroid of mic walk poses.
    let cx = mic_positions.iter().map(|p| p.x).sum::<f64>() / k as f64;
    let cy = mic_positions.iter().map(|p| p.y).sum::<f64>() / k as f64;
    let cz = mic_positions.iter().map(|p| p.z).sum::<f64>() / k as f64;

    let mut all_r = Vec::with_capacity(2 * k);
    all_r.extend_from_slice(&r_left);
    all_r.extend_from_slice(&r_right);
    let r_med = median(&all_r);
    let b_init = r_med - 2.5;

    // Multi-start hypotheses around the mic walk centroid to avoid local minima / mirror flips.
    let seeds: [(Vec3, Vec3); 4] = [
        (Vec3::new(cx - 1.0, cy + 2.0, cz), Vec3::new(cx + 1.0, cy + 2.0, cz)),
        (Vec3::new(cx - 1.0, cy - 2.0, cz), Vec3::new(cx + 1.0, cy - 2.0, cz)),
        (Vec3::new(cx + 1.0, cy + 2.0, cz), Vec3::new(cx - 1.0, cy + 2.0, cz)),
        (Vec3::new(cx - 1.0, cy, cz + 2.0), Vec3::new(cx + 1.0, cy, cz + 2.0)),
    ];

    let mut best_theta = SVector::<f64, 7>::zeros();
    let mut best_loss = f64::INFINITY;
    let mut total_iters = 0_usize;

    for (sl0, sr0) in seeds {
        let init = SVector::<f64, 7>::from_column_slice(&[
            sl0.x, sl0.y, sl0.z, sr0.x, sr0.y, sr0.z, b_init,
        ]);
        // Stage 1-2: convex Huber-IRLS LM for global basin convergence.
        let (t1, i1) = run_lm_stage(init, mic_positions, &r_left, &r_right, 0.8, false, 120);
        let (t2, i2) = run_lm_stage(t1, mic_positions, &r_left, &r_right, 0.05, false, 160);
        // Stage 3: redescending Tukey-biweight LM zeroes out same-sign multipath outliers.
        let (t3, i3) = run_lm_stage(t2, mic_positions, &r_left, &r_right, 0.10, true, 160);
        // Stage 4: exact unweighted Gauss-Newton/LM polish on hard inliers (|e| <= 0.06 m).
        let (t4, i4) = run_lm_stage(t3, mic_positions, &r_left, &r_right, 0.06, true, 160);
        total_iters += i1 + i2 + i3 + i4;

        let loss = total_robust_loss(&t4, mic_positions, &r_left, &r_right, 0.06, true);
        if loss < best_loss {
            best_loss = loss;
            best_theta = t4;
        }
    }

    if !best_theta.iter().all(|v| v.is_finite()) {
        return Err(DspError::SolverFailed(
            "trilateration diverged to non-finite coordinates".into(),
        ));
    }

    let left = Vec3::new(best_theta[0], best_theta[1], best_theta[2]);
    let right = Vec3::new(best_theta[3], best_theta[4], best_theta[5]);
    let b = best_theta[6];

    let mut left_residuals_m = Vec::with_capacity(k);
    let mut right_residuals_m = Vec::with_capacity(k);
    let mut outlier_indices_left = Vec::new();
    let mut outlier_indices_right = Vec::new();
    let mut sq_all = 0.0_f64;
    let mut sq_in = 0.0_f64;
    let mut n_in = 0_usize;

    for idx in 0..k {
        let el = mic_positions[idx].dist(&left) + b - r_left[idx];
        let er = mic_positions[idx].dist(&right) + b - r_right[idx];
        left_residuals_m.push(el);
        right_residuals_m.push(er);
        sq_all += el * el + er * er;
        if el.abs() > 0.10 {
            outlier_indices_left.push(idx);
        } else {
            sq_in += el * el;
            n_in += 1;
        }
        if er.abs() > 0.10 {
            outlier_indices_right.push(idx);
        } else {
            sq_in += er * er;
            n_in += 1;
        }
    }

    let rmse_m = (sq_all / (2 * k) as f64).sqrt();
    let inlier_rmse_m = if n_in > 0 {
        (sq_in / n_in as f64).sqrt()
    } else {
        rmse_m
    };

    Ok(SpeakerPinResult {
        left,
        right,
        clock_offset_m: b,
        clock_offset_s: b / c,
        rmse_m,
        inlier_rmse_m,
        iterations: total_iters,
        left_residuals_m,
        right_residuals_m,
        outlier_indices_left,
        outlier_indices_right,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::room_mesh::floorplan::{
        build_watertight_shoebox_or_l_polygon, Point2D, WallSegment2D,
    };
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn gaussian(rng: &mut StdRng) -> f64 {
        let u1: f64 = rng.gen::<f64>().max(1e-12);
        let u2: f64 = rng.gen::<f64>();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    #[test]
    fn watertight_shoebox_floorplan_and_prism() {
        // Shuffled & partially reversed segments for a 4.8 × 6.0 m room
        let segs = vec![
            WallSegment2D::new(Point2D::new(4.8, 6.0), Point2D::new(0.0, 6.0)),
            WallSegment2D::new(Point2D::new(0.0, 0.0), Point2D::new(4.8, 0.0)),
            WallSegment2D::new(Point2D::new(0.0, 6.0), Point2D::new(0.0, 0.0)),
            WallSegment2D::new(Point2D::new(4.8, 0.0), Point2D::new(4.8, 6.0)),
        ];
        let fp = build_watertight_shoebox_or_l_polygon(&segs).unwrap();
        assert!(fp.is_ccw && fp.is_simple && fp.is_watertight);
        assert!((fp.area_m2 - 28.8).abs() < 1e-6);
        assert!((fp.perimeter_m - 21.6).abs() < 1e-6);
        assert!((fp.volume_m3() - 28.8 * 2.7).abs() < 1e-6);
        assert!(fp.contains_point(Point2D::new(2.4, 3.0)));
        assert!(!fp.contains_point(Point2D::new(5.5, 3.0)));

        let prism = fp.extrude_prism().unwrap();
        assert!(prism.is_manifold_watertight);
        assert_eq!(prism.euler_characteristic, 2);
    }

    #[test]
    fn watertight_l_shape_with_sensor_jitter() {
        // L-shape: 6×5 m minus 2×2 m cutout = 26 m^2
        // Add tiny 1.5 cm sensor snapping jitter at corners
        let pts = [
            Point2D::new(0.0, 0.0),
            Point2D::new(6.0, 0.0),
            Point2D::new(6.0, 3.0),
            Point2D::new(4.0, 3.0),
            Point2D::new(4.0, 5.0),
            Point2D::new(0.0, 5.0),
        ];
        let mut segs = Vec::new();
        for i in 0..pts.len() {
            let j = (i + 1) % pts.len();
            // Add tiny endpoint offset well within 5 cm snap tolerance
            let jitter = if i % 2 == 0 { 0.01 } else { -0.008 };
            segs.push(WallSegment2D::new(
                Point2D::new(pts[i].x + jitter, pts[i].z),
                Point2D::new(pts[j].x, pts[j].z + jitter * 0.5),
            ));
        }
        let fp = build_watertight_shoebox_or_l_polygon(&segs).unwrap();
        let rel_err = (fp.area_m2 - 26.0).abs() / 26.0;
        assert!(rel_err < 0.03, "L-shape area err {:.2}%", rel_err * 100.0);
        assert!(fp.is_simple && fp.is_watertight);
        assert!(fp.contains_point(Point2D::new(1.0, 4.0)));
        assert!(!fp.contains_point(Point2D::new(5.0, 4.0)));

        let prism = fp.extrude_prism().unwrap();
        assert!(prism.is_manifold_watertight);
        assert_eq!(prism.euler_characteristic, 2);
    }

    #[test]
    fn joint_lr_trilateration_180ms_offset_and_outliers() {
        let c = 343.0_f64;
        let s_l_true = Vec3::new(1.15, 4.20, 0.98);
        let s_r_true = Vec3::new(3.65, 4.25, 0.96);
        let tau0_s = 0.180_f64; // +180 ms async DAC/ADC offset (~61.74 m!)

        // Diverse 3D arc of 12 phone poses in front of the speakers.
        let mics = vec![
            Vec3::new(1.6, 1.3, 0.8),
            Vec3::new(2.0, 1.5, 1.1),
            Vec3::new(2.4, 1.2, 1.4),
            Vec3::new(2.8, 1.6, 0.9),
            Vec3::new(3.2, 1.4, 1.3),
            Vec3::new(2.2, 2.0, 1.5),
            Vec3::new(1.8, 1.9, 0.7),
            Vec3::new(3.0, 2.1, 1.2),
            Vec3::new(2.5, 0.9, 1.0),
            Vec3::new(1.4, 1.7, 1.35),
            Vec3::new(3.4, 1.8, 0.75),
            Vec3::new(2.6, 2.3, 1.45),
        ];

        let mut rng = StdRng::seed_from_u64(42);
        let mut toa_l = Vec::with_capacity(mics.len());
        let mut toa_r = Vec::with_capacity(mics.len());
        for (i, p) in mics.iter().enumerate() {
            // ~1.5 mm ranging jitter (~0.2 samples at 48 kHz matched-filter chirp peak).
            let nl = 0.0015 * gaussian(&mut rng);
            let nr = 0.0015 * gaussian(&mut rng);
            let mut rl = p.dist(&s_l_true) + c * tau0_s + nl;
            let mut rr = p.dist(&s_r_true) + c * tau0_s + nr;
            // Inject 2 strong multipath outlier frames (+0.45 m and +0.62 m).
            if i == 3 {
                rl += 0.45;
            }
            if i == 8 {
                rr += 0.62;
            }
            toa_l.push(rl / c);
            toa_r.push(rr / c);
        }

        let res = pin_speakers_joint_lr_trilateration(&mics, &toa_l, &toa_r, c).unwrap();
        let err_l = res.left.dist(&s_l_true);
        let err_r = res.right.dist(&s_r_true);
        let rmse_3d = (0.5 * (err_l * err_l + err_r * err_r)).sqrt();
        let tau_err_ms = (res.clock_offset_s - tau0_s).abs() * 1000.0;

        assert!(
            rmse_3d <= 0.030,
            "3D speaker RMSE {:.4} m > 0.030 m (err_l={:.4}, err_r={:.4}, b_err={:.4} m)",
            rmse_3d,
            err_l,
            err_r,
            (res.clock_offset_m - c * tau0_s).abs()
        );
        assert!(tau_err_ms < 0.1, "clock offset error {:.4} ms", tau_err_ms);
        assert!(res.outlier_indices_left.contains(&3));
        assert!(res.outlier_indices_right.contains(&8));
    }
}
