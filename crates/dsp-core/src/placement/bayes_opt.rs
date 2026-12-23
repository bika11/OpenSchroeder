//! 7-term asymmetric placement cost (4 Pareto presets) and pure-Rust Cholesky
//! Matérn-5/2 Residual GP Bayesian Optimization with Effort-Penalized Noisy EI.

use std::f64::consts::PI;
use std::sync::Arc;

use nalgebra::{Cholesky, DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::traits::PlacementOptimizer;
use crate::types::DspError;

/// Multi-objective placement preset balancing bass peaks/nulls, symmetry, ETC,
/// phantom imaging, and multi-seat variance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlacementPreset {
    PureAnalog,
    Hybrid,
    Soundstage,
    HomeTheater,
}

/// Weight vector for the 7-term asymmetric placement cost.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PresetWeights {
    pub gamma_peak: f64,
    pub gamma_dip: f64,
    pub w_bass: f64,
    pub w_null: f64,
    pub w_decay: f64,
    pub w_sym: f64,
    pub w_etc: f64,
    pub w_phantom: f64,
    pub w_msv: f64,
}

impl PlacementPreset {
    pub fn weights(self) -> PresetWeights {
        match self {
            PlacementPreset::PureAnalog => PresetWeights {
                gamma_peak: 1.0,
                gamma_dip: 1.2,
                w_bass: 1.0,
                w_null: 1.2,
                w_decay: 1.5,
                w_sym: 1.2,
                w_etc: 1.0,
                w_phantom: 1.5,
                w_msv: 0.4,
            },
            PlacementPreset::Hybrid => PresetWeights {
                gamma_peak: 0.5,
                gamma_dip: 2.5,
                w_bass: 1.0,
                w_null: 2.5,
                w_decay: 1.8,
                w_sym: 1.6,
                w_etc: 1.6,
                w_phantom: 1.2,
                w_msv: 0.6,
            },
            PlacementPreset::Soundstage => PresetWeights {
                gamma_peak: 0.8,
                gamma_dip: 1.5,
                w_bass: 0.8,
                w_null: 1.2,
                w_decay: 1.3,
                w_sym: 2.5,
                w_etc: 2.2,
                w_phantom: 2.4,
                w_msv: 0.3,
            },
            PlacementPreset::HomeTheater => PresetWeights {
                gamma_peak: 0.6,
                gamma_dip: 2.2,
                w_bass: 1.0,
                w_null: 2.4,
                w_decay: 1.2,
                w_sym: 0.8,
                w_etc: 1.0,
                w_phantom: 0.6,
                w_msv: 2.6,
            },
        }
    }
}

/// 7-term asymmetric placement cost favoring cuttable peaks over un-EQable nulls.
#[allow(clippy::too_many_arguments)]
pub fn placement_cost(
    mag_db: &[f64],
    freqs: &[f64],
    target_db: &[f64],
    sym_err_db: f64,
    etc_penalty: f64,
    preset: PlacementPreset,
    decay_penalty: f64,
    phantom_penalty: f64,
    msv_penalty: f64,
) -> Result<f64, DspError> {
    if mag_db.is_empty() || mag_db.len() != freqs.len() || mag_db.len() != target_db.len() {
        return Err(DspError::InvalidInput(
            "mag_db, freqs, and target_db must be non-empty with equal lengths".into(),
        ));
    }
    let w = preset.weights();

    let mut bass_sq = 0.0;
    let mut bass_n = 0usize;
    let mut null_sq = 0.0;
    let mut null_n = 0usize;

    for i in 0..mag_db.len() {
        let f = freqs[i];
        let e = mag_db[i] - target_db[i];
        if (25.0..=300.0).contains(&f) {
            let we = if e >= 0.0 {
                w.gamma_peak * e
            } else {
                w.gamma_dip * e
            };
            bass_sq += we * we;
            bass_n += 1;
        }
        if (30.0..=250.0).contains(&f) {
            let dip_excess = (-e - 6.0).max(0.0);
            null_sq += dip_excess * dip_excess;
            null_n += 1;
        }
    }

    let j_bass = if bass_n > 0 {
        (bass_sq / bass_n as f64).sqrt()
    } else {
        let s: f64 = mag_db
            .iter()
            .zip(target_db.iter())
            .map(|(m, t)| {
                let e = m - t;
                let we = if e >= 0.0 {
                    w.gamma_peak * e
                } else {
                    w.gamma_dip * e
                };
                we * we
            })
            .sum();
        (s / mag_db.len() as f64).sqrt()
    };

    let j_null = if null_n > 0 {
        (null_sq / null_n as f64).sqrt()
    } else {
        let s: f64 = mag_db
            .iter()
            .zip(target_db.iter())
            .map(|(m, t)| {
                let dip = (-(m - t) - 6.0).max(0.0);
                dip * dip
            })
            .sum();
        (s / mag_db.len() as f64).sqrt()
    };

    Ok(w.w_bass * j_bass
        + w.w_null * j_null
        + w.w_decay * decay_penalty
        + w.w_sym * sym_err_db
        + w.w_etc * etc_penalty
        + w.w_phantom * phantom_penalty
        + w.w_msv * msv_penalty)
}

/// Abramowitz & Stegun 7.1.26 error function approximation (max abs err < 1.5e-7).
fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[inline]
fn std_norm_cdf(z: f64) -> f64 {
    0.5 * (1.0 + erf_approx(z / std::f64::consts::SQRT_2))
}

#[inline]
fn std_norm_pdf(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * PI).sqrt()
}

/// Pure-Rust Cholesky Matérn-5/2 Residual GP Bayesian Optimizer with Effort-Penalized
/// Noisy Expected Improvement and an `8 cm` minimum step floor.
///
/// Models `J_real(x) = J_sim(x) + delta(x)` where `delta ~ GP(0, k_Matern52)`.
pub struct ResidualGpBo {
    pub bounds: Vec<(f64, f64)>,
    pub dim: usize,
    sim_fn: Arc<dyn Fn(&[f64]) -> f64 + Send + Sync>,
    pub lengthscale: Vec<f64>,
    pub signal_var: f64,
    pub noise_var: f64,
    pub min_step_m: f64,
    pub effort_lambda: f64,
    x_obs: Vec<Vec<f64>>,
    y_real: Vec<f64>,
    y_sim: Vec<f64>,
    chol: Option<Cholesky<f64, nalgebra::Dyn>>,
    alpha: Option<DVector<f64>>,
}

impl ResidualGpBo {
    /// Construct a new `ResidualGpBo` with default hyperparameters (`min_step_m = 0.08`).
    pub fn new<F>(bounds: Vec<(f64, f64)>, sim_fn: F) -> Result<Self, DspError>
    where
        F: Fn(&[f64]) -> f64 + Send + Sync + 'static,
    {
        Self::new_with_config(bounds, Arc::new(sim_fn), 0.40, 3.0, 0.25, 0.08, 0.20)
    }

    /// Construct a `ResidualGpBo` with zero simulator prior (`J_sim(x) = 0`).
    pub fn with_zero_prior(bounds: Vec<(f64, f64)>) -> Result<Self, DspError> {
        Self::new(bounds, |_| 0.0)
    }

    /// Construct a `ResidualGpBo` with explicit hyperparameters.
    pub fn new_with_config(
        bounds: Vec<(f64, f64)>,
        sim_fn: Arc<dyn Fn(&[f64]) -> f64 + Send + Sync>,
        lengthscale: f64,
        signal_std: f64,
        noise_std: f64,
        min_step_m: f64,
        effort_lambda: f64,
    ) -> Result<Self, DspError> {
        if bounds.is_empty() || bounds.iter().any(|&(lo, hi)| hi <= lo) {
            return Err(DspError::InvalidInput(
                "bounds must be non-empty with high > low for every dimension".into(),
            ));
        }
        let dim = bounds.len();
        let ls = lengthscale.clamp(0.15, 0.75);
        Ok(Self {
            bounds,
            dim,
            sim_fn,
            lengthscale: vec![ls; dim],
            signal_var: signal_std * signal_std,
            noise_var: (noise_std * noise_std).max(1e-8),
            min_step_m,
            effort_lambda,
            x_obs: Vec::new(),
            y_real: Vec::new(),
            y_sim: Vec::new(),
            chol: None,
            alpha: None,
        })
    }

    #[inline]
    fn matern52_pair(&self, a: &[f64], b: &[f64], ls: &[f64]) -> f64 {
        let mut r2 = 0.0;
        for d in 0..self.dim {
            let diff = (a[d] - b[d]) / ls[d];
            r2 += diff * diff;
        }
        let r = r2.sqrt();
        let sr5 = 5.0_f64.sqrt() * r;
        self.signal_var * (1.0 + sr5 + (5.0 / 3.0) * r2) * (-sr5).exp()
    }

    fn factorize(
        &self,
        resid: &DVector<f64>,
        ls: &[f64],
    ) -> Option<(Cholesky<f64, nalgebra::Dyn>, DVector<f64>, f64)> {
        let n = self.x_obs.len();
        let mut k = DMatrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                let v = self.matern52_pair(&self.x_obs[i], &self.x_obs[j], ls);
                k[(i, j)] = v;
                k[(j, i)] = v;
            }
            k[(i, i)] += self.noise_var;
        }

        let mut chol_opt = None;
        let mut jitter = 1e-10;
        for _ in 0..7 {
            let mut kj = k.clone();
            for i in 0..n {
                kj[(i, i)] += jitter;
            }
            if let Some(c) = Cholesky::new(kj) {
                chol_opt = Some(c);
                break;
            }
            jitter *= 10.0;
        }
        let chol = chol_opt.or_else(|| {
            let mut kj = k;
            for i in 0..n {
                kj[(i, i)] += 1e-3;
            }
            Cholesky::new(kj)
        })?;

        let alpha = chol.solve(resid);
        let l = chol.l();
        let mut log_det = 0.0;
        for i in 0..n {
            log_det += l[(i, i)].max(1e-30).ln();
        }
        log_det *= 2.0;
        let lml = -0.5 * resid.dot(&alpha) - 0.5 * log_det - 0.5 * n as f64 * (2.0 * PI).ln();
        Some((chol, alpha, lml))
    }

    fn fit_gp(&mut self) {
        let n = self.x_obs.len();
        let resid_vec: Vec<f64> = self
            .y_real
            .iter()
            .zip(self.y_sim.iter())
            .map(|(yr, ys)| yr - ys)
            .collect();
        let resid = DVector::from_vec(resid_vec.clone());

        if n >= 3 {
            let mean = resid_vec.iter().sum::<f64>() / n as f64;
            let emp_var = resid_vec
                .iter()
                .map(|r| (r - mean) * (r - mean))
                .sum::<f64>()
                / n as f64;
            self.signal_var = emp_var.clamp(0.25, 100.0);
        }

        if n >= 4 {
            let mut best_lml = f64::NEG_INFINITY;
            let mut best_ls = self.lengthscale.clone();
            for &l_val in &[0.15, 0.25, 0.35, 0.50, 0.65, 0.75] {
                let cand = vec![l_val; self.dim];
                if let Some((_, _, lml)) = self.factorize(&resid, &cand) {
                    if lml > best_lml {
                        best_lml = lml;
                        best_ls = cand;
                    }
                }
            }
            self.lengthscale = best_ls;
        }

        if let Some((chol, alpha, _)) = self.factorize(&resid, &self.lengthscale) {
            self.chol = Some(chol);
            self.alpha = Some(alpha);
        }
    }

    /// Record a measured objective value at `x`.
    pub fn observe(&mut self, x: &[f64], y_real: f64, y_sim: Option<f64>) -> Result<(), DspError> {
        if x.len() != self.dim {
            return Err(DspError::InvalidInput(format!(
                "expected point of length {}, got {}",
                self.dim,
                x.len()
            )));
        }
        let sim_val = y_sim.unwrap_or_else(|| (self.sim_fn)(x));
        self.x_obs.push(x.to_vec());
        self.y_real.push(y_real);
        self.y_sim.push(sim_val);
        self.fit_gp();
        Ok(())
    }

    /// Predict posterior `(mean, std)` at candidate points.
    pub fn predict(&self, candidates: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
        let m = candidates.len();
        let mut means = Vec::with_capacity(m);
        let mut stds = Vec::with_capacity(m);

        let (chol, alpha) = match (&self.chol, &self.alpha) {
            (Some(c), Some(a)) => (c, a),
            _ => {
                let s = self.signal_var.sqrt();
                for cand in candidates {
                    means.push((self.sim_fn)(cand));
                    stds.push(s);
                }
                return (means, stds);
            }
        };

        let n = self.x_obs.len();
        let l = chol.l();
        for cand in candidates {
            let sim_val = (self.sim_fn)(cand);
            let mut k_star = DVector::zeros(n);
            for i in 0..n {
                k_star[i] = self.matern52_pair(&self.x_obs[i], cand, &self.lengthscale);
            }
            let mu = sim_val + k_star.dot(alpha);
            // Solve L * v = k_star via forward substitution.
            let mut v = vec![0.0_f64; n];
            let mut v_norm2 = 0.0;
            for i in 0..n {
                let mut sum = k_star[i];
                for (j, &vj) in v.iter().enumerate().take(i) {
                    sum -= l[(i, j)] * vj;
                }
                let vi = sum / l[(i, i)].max(1e-30);
                v[i] = vi;
                v_norm2 += vi * vi;
            }
            let var = (self.signal_var - v_norm2).max(1e-12);
            means.push(mu);
            stds.push(var.sqrt());
        }
        (means, stds)
    }

    /// Compute `(EI, effort_penalized_EI)` for minimizing `J_real(x)`.
    pub fn expected_improvement(
        &self,
        candidates: &[Vec<f64>],
        x_current: Option<&[f64]>,
    ) -> (Vec<f64>, Vec<f64>) {
        if self.x_obs.is_empty() || candidates.is_empty() {
            return (vec![0.0; candidates.len()], vec![0.0; candidates.len()]);
        }
        let (mu, std) = self.predict(candidates);
        let (mu_obs, _) = self.predict(&self.x_obs);
        let f_best = mu_obs.iter().copied().fold(f64::INFINITY, f64::min);
        let curr = x_current.unwrap_or_else(|| self.x_obs.last().unwrap().as_slice());

        let mut ei = Vec::with_capacity(candidates.len());
        let mut ep_ei = Vec::with_capacity(candidates.len());
        for i in 0..candidates.len() {
            let s = std[i].max(1e-12);
            let imp = f_best - mu[i];
            let z = imp / s;
            let e = (imp * std_norm_cdf(z) + s * std_norm_pdf(z)).max(0.0);
            let dist = candidates[i]
                .iter()
                .zip(curr.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            ei.push(e);
            ep_ei.push(e / (1.0 + self.effort_lambda * dist));
        }
        (ei, ep_ei)
    }

    fn default_candidates(&self, n_grid: usize) -> Vec<Vec<f64>> {
        if self.dim == 1 {
            let (lo, hi) = self.bounds[0];
            let n = n_grid.max(2);
            return (0..n)
                .map(|i| vec![lo + (hi - lo) * i as f64 / (n - 1) as f64])
                .collect();
        }
        if self.dim == 2 {
            let side = (n_grid as f64).sqrt().ceil().max(2.0) as usize;
            let (x0, x1) = self.bounds[0];
            let (y0, y1) = self.bounds[1];
            let mut out = Vec::with_capacity(side * side);
            for i in 0..side {
                let x = x0 + (x1 - x0) * i as f64 / (side - 1) as f64;
                for j in 0..side {
                    let y = y0 + (y1 - y0) * j as f64 / (side - 1) as f64;
                    out.push(vec![x, y]);
                }
            }
            return out;
        }
        let mut rng = StdRng::seed_from_u64(42);
        let mut out = Vec::with_capacity(n_grid);
        for _ in 0..n_grid {
            let pt = self
                .bounds
                .iter()
                .map(|&(lo, hi)| rng.gen_range(lo..=hi))
                .collect();
            out.push(pt);
        }
        out
    }

    /// Propose the next physical move enforcing `min_step_m`, returning `(x_next, ei)`.
    pub fn suggest(
        &self,
        candidates: Option<&[Vec<f64>]>,
        n_grid: usize,
    ) -> Result<(Vec<f64>, f64), DspError> {
        let owned;
        let cands: &[Vec<f64>] = match candidates {
            Some(c) => c,
            None => {
                owned = self.default_candidates(n_grid);
                &owned
            }
        };
        if cands.is_empty() {
            return Err(DspError::InvalidInput("candidates must be non-empty".into()));
        }

        if self.x_obs.is_empty() {
            let (best_idx, _) = cands
                .iter()
                .enumerate()
                .map(|(i, c)| (i, (self.sim_fn)(c)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            return Ok((cands[best_idx].clone(), f64::INFINITY));
        }

        let valid: Vec<Vec<f64>> = cands
            .iter()
            .filter(|c| {
                self.x_obs.iter().all(|obs| {
                    let d2: f64 = c
                        .iter()
                        .zip(obs.iter())
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum();
                    d2.sqrt() >= self.min_step_m
                })
            })
            .cloned()
            .collect();

        if valid.is_empty() {
            return Err(DspError::SolverFailed(
                "no candidate satisfies the minimum step floor constraint".into(),
            ));
        }

        let (ei, ep_ei) = self.expected_improvement(&valid, None);
        let (best_idx, _) = ep_ei
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        Ok((valid[best_idx].clone(), ei[best_idx]))
    }

    /// Return the best observed `(x, y_real)` pair.
    pub fn best(&self) -> Result<(Vec<f64>, f64), DspError> {
        if self.x_obs.is_empty() {
            return Err(DspError::InsufficientData("no observations recorded yet".into()));
        }
        let (idx, &y) = self
            .y_real
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        Ok((self.x_obs[idx].clone(), y))
    }
}

impl PlacementOptimizer for ResidualGpBo {
    fn propose_next_move(
        &self,
        history: &[(Vec<f64>, f64)],
        bounds: &[(f64, f64)],
    ) -> Result<Vec<f64>, DspError> {
        let mut opt = Self::new_with_config(
            bounds.to_vec(),
            Arc::clone(&self.sim_fn),
            self.lengthscale.first().copied().unwrap_or(0.40),
            self.signal_var.sqrt(),
            self.noise_var.sqrt(),
            self.min_step_m,
            self.effort_lambda,
        )?;
        for (x, y) in history {
            opt.observe(x, *y, None)?;
        }
        let (next, _) = opt.suggest(None, 900)?;
        Ok(next)
    }
}
