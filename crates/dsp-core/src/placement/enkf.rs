//! Sequential Ensemble Kalman Filter (EnKF) for 6 wall absorption coefficients
//! and air speed of sound calibration using `nalgebra` Cholesky factorization.

use std::f64::consts::PI;

use nalgebra::{Cholesky, DMatrix};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::types::{DspError, RoomGeometry, Vec3};

/// Box-Muller standard normal sample using only `rand::Rng`.
fn rand_standard_normal(rng: &mut impl Rng) -> f64 {
    let u1: f64 = rng.gen::<f64>().clamp(1e-12, 1.0 - 1e-12);
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

/// Evaluate modal magnitude (dB) for each EnKF ensemble member.
///
/// Each row of `ensemble_params` is `[alpha_x0, alpha_x1, alpha_y0, alpha_y1, alpha_z0, alpha_z1, c_air]`.
pub fn enkf_predict_mag_db(
    ensemble_params: &DMatrix<f64>,
    freqs: &[f64],
    src: Vec3,
    mic: Vec3,
    room_dims: [f64; 3],
    f_max: f64,
) -> Result<DMatrix<f64>, DspError> {
    if ensemble_params.ncols() != 7 {
        return Err(DspError::InvalidInput(format!(
            "ensemble_params must have 7 columns, got {}",
            ensemble_params.ncols()
        )));
    }
    let n_e = ensemble_params.nrows();
    let n_f = freqs.len();
    let mut preds = DMatrix::zeros(n_e, n_f);

    for i in 0..n_e {
        let alphas = [
            ensemble_params[(i, 0)].clamp(0.02, 0.95),
            ensemble_params[(i, 1)].clamp(0.02, 0.95),
            ensemble_params[(i, 2)].clamp(0.02, 0.95),
            ensemble_params[(i, 3)].clamp(0.02, 0.95),
            ensemble_params[(i, 4)].clamp(0.02, 0.95),
            ensemble_params[(i, 5)].clamp(0.02, 0.95),
        ];
        let c_air = ensemble_params[(i, 6)].clamp(315.0, 370.0);
        let room = RoomGeometry {
            lx: room_dims[0],
            ly: room_dims[1],
            lz: room_dims[2],
            alphas,
            speed_of_sound: c_air,
        };
        let mag_db = room.modal_response_mag_db(src, mic, freqs, None, f_max)?;
        for (j, &v) in mag_db.iter().enumerate() {
            preds[(i, j)] = v;
        }
    }
    Ok(preds)
}

/// Sequential Ensemble Kalman Filter update over 6 wall absorptions and `c_air`
/// using a deterministic seed when no RNG is supplied.
#[allow(clippy::too_many_arguments)]
pub fn modal_enkf_update(
    ensemble_params: &DMatrix<f64>,
    obs_mag_db: &[f64],
    freqs: &[f64],
    src: Vec3,
    mic: Vec3,
    room_dims: [f64; 3],
    obs_std_db: f64,
    seed: u64,
) -> Result<DMatrix<f64>, DspError> {
    let mut rng = StdRng::seed_from_u64(seed);
    modal_enkf_update_with_rng(
        ensemble_params,
        obs_mag_db,
        freqs,
        src,
        mic,
        room_dims,
        obs_std_db,
        &mut rng,
    )
}

/// Sequential Ensemble Kalman Filter update accepting an explicit `rand::Rng`.
///
/// `ensemble_params` has shape `(N_e, 7)` (recommended `N_e = 64`), columns
/// `[alpha_x0, alpha_x1, alpha_y0, alpha_y1, alpha_z0, alpha_z1, c_air]`.
#[allow(clippy::too_many_arguments)]
pub fn modal_enkf_update_with_rng(
    ensemble_params: &DMatrix<f64>,
    obs_mag_db: &[f64],
    freqs: &[f64],
    src: Vec3,
    mic: Vec3,
    room_dims: [f64; 3],
    obs_std_db: f64,
    rng: &mut impl Rng,
) -> Result<DMatrix<f64>, DspError> {
    let n_e = ensemble_params.nrows();
    let d = ensemble_params.ncols();
    if d != 7 {
        return Err(DspError::InvalidInput(format!(
            "ensemble_params must have shape (N_e, 7), got ({n_e}, {d})"
        )));
    }
    if n_e < 4 {
        return Err(DspError::InsufficientData(
            "need at least 4 ensemble members for EnKF".into(),
        ));
    }
    let m = freqs.len();
    if obs_mag_db.len() != m || m == 0 {
        return Err(DspError::InvalidInput(
            "obs_mag_db and freqs must be non-empty with matching lengths".into(),
        ));
    }
    if obs_std_db <= 0.0 {
        return Err(DspError::InvalidInput(
            "obs_std_db must be strictly positive".into(),
        ));
    }

    let y_pred = enkf_predict_mag_db(ensemble_params, freqs, src, mic, room_dims, 350.0)?;
    let x_mat = ensemble_params.transpose(); // (7, N_e)
    let y_mat = y_pred.transpose(); // (M, N_e)

    let inv_ne = 1.0 / n_e as f64;
    let mut a_x = DMatrix::zeros(d, n_e);
    for r in 0..d {
        let mean = x_mat.row(r).sum() * inv_ne;
        for c in 0..n_e {
            a_x[(r, c)] = x_mat[(r, c)] - mean;
        }
    }
    let mut a_y = DMatrix::zeros(m, n_e);
    for r in 0..m {
        let mean = y_mat.row(r).sum() * inv_ne;
        for c in 0..n_e {
            a_y[(r, c)] = y_mat[(r, c)] - mean;
        }
    }

    let inv_df = 1.0 / (n_e - 1) as f64;
    let p_xy = (&a_x * a_y.transpose()) * inv_df; // (7, M)
    let mut s_cov = (&a_y * a_y.transpose()) * inv_df; // (M, M)
    let r_var = obs_std_db * obs_std_db;
    for i in 0..m {
        s_cov[(i, i)] += r_var;
    }

    // Solve S * K^T = P_xy^T using Cholesky with jitter fallback.
    let rhs = p_xy.transpose(); // (M, 7)
    let mut kt_opt = Cholesky::new(s_cov.clone()).map(|chol| chol.solve(&rhs));
    if kt_opt.is_none() {
        for exp in -6..=-2 {
            let jitter = 10.0_f64.powi(exp);
            let mut s_j = s_cov.clone();
            for i in 0..m {
                s_j[(i, i)] += jitter;
            }
            if let Some(chol) = Cholesky::new(s_j) {
                kt_opt = Some(chol.solve(&rhs));
                break;
            }
        }
    }
    let kt = kt_opt.ok_or_else(|| DspError::SolverFailed("EnKF Cholesky failed".into()))?;
    let kalman_gain = kt.transpose(); // (7, M)

    // Zero-mean observation perturbations keep the ensemble mean update exact.
    let mut d_mat = DMatrix::zeros(m, n_e);
    for r in 0..m {
        let mut row_sum = 0.0;
        for c in 0..n_e {
            let e = obs_std_db * rand_standard_normal(rng);
            d_mat[(r, c)] = e;
            row_sum += e;
        }
        let row_mean = row_sum * inv_ne;
        let obs = obs_mag_db[r];
        for c in 0..n_e {
            d_mat[(r, c)] = obs + (d_mat[(r, c)] - row_mean);
        }
    }

    let x_upd = x_mat + kalman_gain * (d_mat - y_mat);
    let mut out = x_upd.transpose();
    for i in 0..n_e {
        for j in 0..6 {
            out[(i, j)] = out[(i, j)].clamp(0.02, 0.95);
        }
        out[(i, 6)] = out[(i, 6)].clamp(315.0, 370.0);
    }
    Ok(out)
}
