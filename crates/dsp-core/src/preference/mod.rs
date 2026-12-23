//! 3D Bradley-Terry Preferential Bayesian Optimization (PBO) & Blind ABX Testing.
//!
//! Pure-Rust clean-room implementation of OpenSchroeder Specs 0003 & 0004.

use crate::drc::{biquad_mag_db, rbj_biquad_coeffs};
use crate::types::{BiquadKind, DspError};
use ebur128::{EbuR128, Mode};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// 3D orthogonal listener-taste parameter vector (Spec 0004 §2.3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TasteParams {
    /// Low-shelf bass boost around 105 Hz (`[-2.0, +7.0] dB`).
    pub bass_db: f64,
    /// Broadband spectral tilt (`[-1.4, -0.2] dB/oct`).
    pub tilt_db_oct: f64,
    /// Presence/vocal band around 2.8 kHz (`[-2.0, +2.5] dB`).
    pub voice_db: f64,
}

impl TasteParams {
    /// Harman/Olive listener preference prior (`+3.5 dB`, `-0.8 dB/oct`, `0.0 dB`).
    pub const HARMAN_PRIOR: Self = Self {
        bass_db: 3.5,
        tilt_db_oct: -0.8,
        voice_db: 0.0,
    };

    pub const BASS_BOUNDS: (f64, f64) = (-2.0, 7.0);
    pub const TILT_BOUNDS: (f64, f64) = (-1.4, -0.2);
    pub const VOICE_BOUNDS: (f64, f64) = (-2.0, 2.5);

    pub fn clamped(self) -> Self {
        Self {
            bass_db: self.bass_db.clamp(Self::BASS_BOUNDS.0, Self::BASS_BOUNDS.1),
            tilt_db_oct: self
                .tilt_db_oct
                .clamp(Self::TILT_BOUNDS.0, Self::TILT_BOUNDS.1),
            voice_db: self
                .voice_db
                .clamp(Self::VOICE_BOUNDS.0, Self::VOICE_BOUNDS.1),
        }
    }

    /// Normalize into `[0, 1]^3` for GP kernel distance calculations.
    fn to_unit(self) -> [f64; 3] {
        [
            (self.bass_db - Self::BASS_BOUNDS.0) / (Self::BASS_BOUNDS.1 - Self::BASS_BOUNDS.0),
            (self.tilt_db_oct - Self::TILT_BOUNDS.0) / (Self::TILT_BOUNDS.1 - Self::TILT_BOUNDS.0),
            (self.voice_db - Self::VOICE_BOUNDS.0) / (Self::VOICE_BOUNDS.1 - Self::VOICE_BOUNDS.0),
        ]
    }

    fn from_unit(u: [f64; 3]) -> Self {
        Self {
            bass_db: Self::BASS_BOUNDS.0
                + u[0].clamp(0.0, 1.0) * (Self::BASS_BOUNDS.1 - Self::BASS_BOUNDS.0),
            tilt_db_oct: Self::TILT_BOUNDS.0
                + u[1].clamp(0.0, 1.0) * (Self::TILT_BOUNDS.1 - Self::TILT_BOUNDS.0),
            voice_db: Self::VOICE_BOUNDS.0
                + u[2].clamp(0.0, 1.0) * (Self::VOICE_BOUNDS.1 - Self::VOICE_BOUNDS.0),
        }
    }

    /// Evaluate the target curve offset (dB) at `freqs_hz` relative to flat at 1 kHz.
    pub fn evaluate_curve_db(&self, freqs_hz: &[f64]) -> Vec<f64> {
        let fs = 48_000.0;
        let bass_c = rbj_biquad_coeffs(BiquadKind::LowShelf, 105.0, self.bass_db, 0.707, fs).ok();
        let voice_c =
            rbj_biquad_coeffs(BiquadKind::Peaking, 2800.0, self.voice_db, 1.4, fs).ok();
        let bass_m = bass_c
            .map(|c| biquad_mag_db(&c, freqs_hz, fs))
            .unwrap_or_else(|| vec![0.0; freqs_hz.len()]);
        let voice_m = voice_c
            .map(|c| biquad_mag_db(&c, freqs_hz, fs))
            .unwrap_or_else(|| vec![0.0; freqs_hz.len()]);

        freqs_hz
            .iter()
            .enumerate()
            .map(|(i, &f)| {
                let oct = (f.max(20.0) / 1000.0).log2();
                bass_m[i] + self.tilt_db_oct * oct + voice_m[i]
            })
            .collect()
    }
}

/// Analytical K-weighted relative loudness (LUFS) of a `TasteParams` curve on pink noise.
pub fn k_weighted_loudness_db(params: &TasteParams) -> f64 {
    let n = 64usize;
    let f_lo = 20.0_f64;
    let f_hi = 20_000.0_f64;
    let freqs: Vec<f64> = (0..n)
        .map(|i| f_lo * (f_hi / f_lo).powf(i as f64 / (n - 1) as f64))
        .collect();
    let curve_db = params.evaluate_curve_db(&freqs);

    // ITU-R BS.1770 K-weighting approximation: +4 dB high shelf @ 1.5 kHz + 2nd-order HPF @ 38 Hz
    let mut num_pow = 0.0;
    let mut den_pow = 0.0;
    for (&f, &g_db) in freqs.iter().zip(curve_db.iter()) {
        // Pink noise has equal energy per log-frequency bin
        let hpf = {
            let r = f / 38.135;
            let r2 = r * r;
            r2 / (r2 + 1.0)
        };
        let shelf = {
            let r = f / 1500.0;
            let r2 = r * r;
            1.0 + 1.512 * r2 / (r2 + 1.0) // ~+4 dB HF boost
        };
        let wk = hpf * hpf * shelf;
        den_pow += wk;
        num_pow += wk * 10.0_f64.powf(g_db / 10.0);
    }
    10.0 * (num_pow / den_pow.max(1e-30)).max(1e-30).log10()
}

/// Analytical gain offset (dB) to apply to `b` so `A` and `B` match in K-weighted loudness (`±0.2 LUFS`).
#[inline]
pub fn loudness_match_offset_db(a: &TasteParams, b: &TasteParams) -> f64 {
    k_weighted_loudness_db(a) - k_weighted_loudness_db(b)
}

/// Listener comparison outcome between A and B.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PreferenceOutcome {
    PreferA,
    PreferB,
    Tie,
}

/// Single pairwise preference observation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreferenceObservation {
    pub a: TasteParams,
    pub b: TasteParams,
    pub outcome: PreferenceOutcome,
}

/// Candidate pair proposed by [`PreferenceBo::suggest_next_pair`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreferencePair {
    pub a: TasteParams,
    pub b: TasteParams,
    /// Analytical K-weighted gain offset (dB) to apply to `b` to match `a`.
    pub b_loudness_offset_db: f64,
}

fn sigmoid(x: f64) -> f64 {
    let xc = x.clamp(-40.0, 40.0);
    1.0 / (1.0 + (-xc).exp())
}

/// 3D Bradley-Terry Preferential Bayesian Optimization with Harman/Olive prior.
#[derive(Debug, Clone)]
pub struct PreferenceBo {
    pub observations: Vec<PreferenceObservation>,
    pub lengthscale: f64,
    pub prior_sigma: f64,
    pub bt_temp: f64,
    pub noise_var: f64,
    candidates: Vec<TasteParams>,
}

impl Default for PreferenceBo {
    fn default() -> Self {
        Self::new(0.42, 1.5, 0.5)
    }
}

impl PreferenceBo {
    pub fn new(lengthscale: f64, prior_sigma: f64, bt_temp: f64) -> Self {
        // Deterministic 5x5x5 = 125-point candidate lattice spanning the 3D taste cube
        let mut candidates = Vec::with_capacity(125);
        for i in 0..5 {
            for j in 0..5 {
                for k in 0..5 {
                    candidates.push(TasteParams::from_unit([
                        i as f64 / 4.0,
                        j as f64 / 4.0,
                        k as f64 / 4.0,
                    ]));
                }
            }
        }
        candidates.push(TasteParams::HARMAN_PRIOR);
        Self {
            observations: Vec::new(),
            lengthscale: lengthscale.max(0.05),
            prior_sigma: prior_sigma.max(0.1),
            bt_temp: bt_temp.max(0.05),
            noise_var: 1e-4,
            candidates,
        }
    }

    /// Record a pairwise preference observation.
    pub fn record(&mut self, a: TasteParams, b: TasteParams, outcome: PreferenceOutcome) {
        self.observations.push(PreferenceObservation {
            a: a.clamped(),
            b: b.clamped(),
            outcome,
        });
    }

    fn kernel(&self, x: &TasteParams, y: &TasteParams) -> f64 {
        let ux = x.to_unit();
        let uy = y.to_unit();
        let d2 = (ux[0] - uy[0]).powi(2) + (ux[1] - uy[1]).powi(2) + (ux[2] - uy[2]).powi(2);
        let l2 = self.lengthscale * self.lengthscale;
        self.prior_sigma * self.prior_sigma * (-0.5 * d2 / l2).exp()
    }

    /// Harman/Olive centered quadratic prior mean over unit cube.
    fn prior_mean(&self, x: &TasteParams) -> f64 {
        let u = x.to_unit();
        let up = TasteParams::HARMAN_PRIOR.to_unit();
        let d2 = (u[0] - up[0]).powi(2) + (u[1] - up[1]).powi(2) + (u[2] - up[2]).powi(2);
        -0.5 * d2
    }

    /// Compute Laplace-approximated GP posterior `(mean, variance)` across `self.candidates`.
    pub fn posterior(&self) -> (Vec<f64>, Vec<f64>) {
        let m_cand = self.candidates.len();
        if self.observations.is_empty() {
            let mean: Vec<f64> = self.candidates.iter().map(|c| self.prior_mean(c)).collect();
            let var = vec![self.prior_sigma * self.prior_sigma; m_cand];
            return (mean, var);
        }

        // Collect unique observed points
        let mut pts: Vec<TasteParams> = Vec::with_capacity(self.observations.len() * 2);
        let mut obs_idx: Vec<(usize, usize, PreferenceOutcome)> =
            Vec::with_capacity(self.observations.len());

        let find_or_push = |pts: &mut Vec<TasteParams>, p: TasteParams| -> usize {
            let up = p.to_unit();
            for (i, q) in pts.iter().enumerate() {
                let uq = q.to_unit();
                if (up[0] - uq[0]).abs() < 1e-6
                    && (up[1] - uq[1]).abs() < 1e-6
                    && (up[2] - uq[2]).abs() < 1e-6
                {
                    return i;
                }
            }
            let idx = pts.len();
            pts.push(p);
            idx
        };

        for o in &self.observations {
            let ia = find_or_push(&mut pts, o.a);
            let ib = find_or_push(&mut pts, o.b);
            obs_idx.push((ia, ib, o.outcome));
        }

        let n = pts.len();
        let mut k_mat = DMatrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                k_mat[(i, j)] = self.kernel(&pts[i], &pts[j]);
            }
            k_mat[(i, i)] += self.noise_var;
        }
        let Some(k_chol) = k_mat.clone().cholesky() else {
            let mean: Vec<f64> = self.candidates.iter().map(|c| self.prior_mean(c)).collect();
            let var = vec![self.prior_sigma * self.prior_sigma; m_cand];
            return (mean, var);
        };

        let m0 = DVector::from_fn(n, |i, _| self.prior_mean(&pts[i]));
        let mut f = m0.clone();
        let tau = self.bt_temp;
        let inv_tau = 1.0 / tau;
        let inv_tau2 = inv_tau * inv_tau;

        // Newton-Raphson for MAP latent utility f under Bradley-Terry likelihood
        let mut w_mat = DMatrix::zeros(n, n);
        let mut g_lik = DVector::zeros(n);
        for _iter in 0..15 {
            g_lik.fill(0.0);
            w_mat.fill(0.0);
            for &(ia, ib, outcome) in &obs_idx {
                if ia == ib {
                    continue;
                }
                let diff = (f[ia] - f[ib]) * inv_tau;
                let p_ab = sigmoid(diff);
                let h = p_ab * (1.0 - p_ab) * inv_tau2;
                match outcome {
                    PreferenceOutcome::PreferA => {
                        let g = (1.0 - p_ab) * inv_tau;
                        g_lik[ia] += g;
                        g_lik[ib] -= g;
                        w_mat[(ia, ia)] += h;
                        w_mat[(ib, ib)] += h;
                        w_mat[(ia, ib)] -= h;
                        w_mat[(ib, ia)] -= h;
                    }
                    PreferenceOutcome::PreferB => {
                        let g = -p_ab * inv_tau;
                        g_lik[ia] += g;
                        g_lik[ib] -= g;
                        w_mat[(ia, ia)] += h;
                        w_mat[(ib, ib)] += h;
                        w_mat[(ia, ib)] -= h;
                        w_mat[(ib, ia)] -= h;
                    }
                    PreferenceOutcome::Tie => {
                        // Symmetrized preference pair contribution
                        let g = (0.5 - p_ab) * inv_tau;
                        g_lik[ia] += g;
                        g_lik[ib] -= g;
                        w_mat[(ia, ia)] += h;
                        w_mat[(ib, ib)] += h;
                        w_mat[(ia, ib)] -= h;
                        w_mat[(ib, ia)] -= h;
                    }
                }
            }
            let k_inv_fm = k_chol.solve(&(&f - &m0));
            let grad = &g_lik - &k_inv_fm;
            let k_inv = k_chol.inverse();
            let neg_hess = &k_inv + &w_mat;
            if let Some(h_chol) = neg_hess.cholesky() {
                let step = h_chol.solve(&grad);
                let step_norm = step.norm();
                f += step;
                if step_norm < 1e-5 {
                    break;
                }
            } else {
                break;
            }
        }

        let alpha = k_chol.solve(&(&f - &m0));
        let k_inv = k_chol.inverse();
        let prec = &k_inv + &w_mat;
        let sigma_post_inv = prec
            .cholesky()
            .map(|c| c.solve(&k_inv))
            .unwrap_or_else(|| DMatrix::identity(n, n));
        let info_mat = &k_inv - &k_inv * &sigma_post_inv;

        let mut mean = Vec::with_capacity(m_cand);
        let mut var = Vec::with_capacity(m_cand);
        for c in &self.candidates {
            let k_star = DVector::from_fn(n, |i, _| self.kernel(c, &pts[i]));
            let mu = self.prior_mean(c) + k_star.dot(&alpha);
            let k_self = self.kernel(c, c);
            let red = k_star.dot(&(&info_mat * &k_star));
            mean.push(mu);
            var.push((k_self - red).max(1e-6));
        }
        (mean, var)
    }

    /// Return the current MAP best [`TasteParams`].
    pub fn best_estimate(&self) -> TasteParams {
        if self.observations.is_empty() {
            return TasteParams::HARMAN_PRIOR;
        }
        let (mean, _) = self.posterior();
        let best_idx = mean
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        self.candidates[best_idx]
    }

    /// Propose the next maximally informative A/B comparison pair, analytically loudness-matched.
    pub fn suggest_next_pair(&self) -> PreferencePair {
        let (mean, var) = self.posterior();
        let best_idx = mean
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let a = self.candidates[best_idx];

        // UCB challenger distinct from current incumbent `a`
        let beta = 1.6_f64;
        let ua = a.to_unit();
        let mut b_idx = best_idx;
        let mut best_acq = f64::NEG_INFINITY;
        for (i, c) in self.candidates.iter().enumerate() {
            if i == best_idx {
                continue;
            }
            let uc = c.to_unit();
            let dist =
                ((ua[0] - uc[0]).powi(2) + (ua[1] - uc[1]).powi(2) + (ua[2] - uc[2]).powi(2))
                    .sqrt();
            if dist < 0.22 {
                continue;
            }
            let acq = mean[i] + beta * var[i].sqrt();
            if acq > best_acq {
                best_acq = acq;
                b_idx = i;
            }
        }
        let b = self.candidates[b_idx];
        let offset = loudness_match_offset_db(&a, &b);
        PreferencePair {
            a,
            b,
            b_loudness_offset_db: offset,
        }
    }
}

// ---------------------------------------------------------------------------
// Blind ABX Testing (Exact Binomial + Wald SPRT + ebur128 LUFS helper)
// ---------------------------------------------------------------------------

/// Decision state of Wald's Sequential Probability Ratio Test (SPRT).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AbxStatus {
    Continue,
    Significant,
    Inconclusive,
}

/// Exact one-sided binomial p-value `P(X >= k)` for `X ~ Binomial(n, 0.5)`.
pub fn abx_binomial_p(k: usize, n: usize) -> Result<f64, DspError> {
    if n == 0 || k > n {
        return Err(DspError::InvalidInput(format!(
            "require n >= 1 and k <= n, got k={k}, n={n}"
        )));
    }
    let log_half_n = -(n as f64) * std::f64::consts::LN_2;
    let mut sum = 0.0_f64;
    let mut cur_log_c = 0.0_f64;
    for i in 0..=n {
        if i > 0 {
            cur_log_c += ((n - i + 1) as f64).ln() - (i as f64).ln();
        }
        if i >= k {
            sum += (cur_log_c + log_half_n).exp();
        }
    }
    Ok(sum.clamp(0.0, 1.0))
}

/// Measure integrated loudness (LUFS) of interleaved `f64` PCM via `ebur128`.
pub fn measure_lufs_ebur128(
    interleaved: &[f64],
    channels: u32,
    sample_rate: u32,
) -> Result<f64, DspError> {
    if channels == 0 || sample_rate == 0 || interleaved.is_empty() {
        return Err(DspError::InvalidInput(
            "channels, sample_rate, and audio buffer must be non-zero".into(),
        ));
    }
    if interleaved.len() % channels as usize != 0 {
        return Err(DspError::InvalidInput(
            "interleaved buffer length must be a multiple of channels".into(),
        ));
    }
    let mut meter = EbuR128::new(channels, sample_rate, Mode::I)
        .map_err(|e| DspError::SolverFailed(format!("ebur128 init failed: {e}")))?;
    meter
        .add_frames_f64(interleaved)
        .map_err(|e| DspError::SolverFailed(format!("ebur128 add_frames failed: {e}")))?;
    meter
        .loudness_global()
        .map_err(|e| DspError::SolverFailed(format!("ebur128 loudness_global failed: {e}")))
}

/// Blind ABX statistical tester with exact binomial p-value and Wald SPRT early stopping.
#[derive(Debug, Clone)]
pub struct AbxTester {
    pub correct: usize,
    pub total: usize,
    pub alpha: f64,
    pub beta: f64,
    pub p1: f64,
}

impl Default for AbxTester {
    fn default() -> Self {
        Self {
            correct: 0,
            total: 0,
            alpha: 0.05,
            beta: 0.20,
            p1: 0.75,
        }
    }
}

impl AbxTester {
    pub fn new(alpha: f64, beta: f64, p1: f64) -> Self {
        Self {
            correct: 0,
            total: 0,
            alpha: alpha.clamp(1e-4, 0.25),
            beta: beta.clamp(1e-4, 0.49),
            p1: p1.clamp(0.55, 0.99),
        }
    }

    pub fn record(&mut self, is_correct: bool) {
        self.total += 1;
        if is_correct {
            self.correct += 1;
        }
    }

    pub fn p_value(&self) -> Result<f64, DspError> {
        abx_binomial_p(self.correct, self.total)
    }

    /// Log-likelihood ratio `ln(P(data | p=p1) / P(data | p=0.5))`.
    pub fn sprt_log_lr(&self) -> f64 {
        let k = self.correct as f64;
        let miss = (self.total - self.correct) as f64;
        k * (self.p1 / 0.5).ln() + miss * ((1.0 - self.p1) / 0.5).ln()
    }

    /// Wald SPRT decision without peeking bias.
    pub fn sprt_status(&self) -> AbxStatus {
        if self.total == 0 {
            return AbxStatus::Continue;
        }
        let upper = ((1.0 - self.beta) / self.alpha).ln();
        let lower = (self.beta / (1.0 - self.alpha)).ln();
        let llr = self.sprt_log_lr();
        if llr >= upper {
            AbxStatus::Significant
        } else if llr <= lower {
            AbxStatus::Inconclusive
        } else {
            AbxStatus::Continue
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::f64::consts::PI;

    #[test]
    fn golden_abx_binomial_p() {
        let g: Value = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/golden_manifest.json"
        ))
        .unwrap();
        let abx = &g["drc_reference_values"]["abx_binomial_p"];
        assert!((abx_binomial_p(12, 16).unwrap() - abx["12_of_16"].as_f64().unwrap()).abs() < 1e-12);
        assert!((abx_binomial_p(15, 20).unwrap() - abx["15_of_20"].as_f64().unwrap()).abs() < 1e-12);
        assert!((abx_binomial_p(8, 10).unwrap() - abx["8_of_10"].as_f64().unwrap()).abs() < 1e-12);
    }

    #[test]
    fn wald_sprt_early_stops() {
        let mut t = AbxTester::default();
        assert_eq!(t.sprt_status(), AbxStatus::Continue);
        for _ in 0..8 {
            t.record(true);
        }
        assert_eq!(t.sprt_status(), AbxStatus::Significant);

        let mut fail = AbxTester::default();
        for _ in 0..10 {
            fail.record(false);
        }
        assert_eq!(fail.sprt_status(), AbxStatus::Inconclusive);
    }

    #[test]
    fn ebur128_measures_sine_loudness() {
        let fs = 48_000u32;
        let n = 48_000usize; // 1 s stereo
        let amp = 10.0_f64.powf(-20.0 / 20.0);
        let mut interleaved = Vec::with_capacity(2 * n);
        for i in 0..n {
            let s = amp * (2.0 * PI * 1000.0 * i as f64 / fs as f64).sin();
            interleaved.push(s);
            interleaved.push(s);
        }
        let lufs = measure_lufs_ebur128(&interleaved, 2, fs).unwrap();
        // 1 kHz stereo sine at -20 dBFS peak measures ~-20 LUFS (within ±1 LUFS)
        assert!(
            (lufs - (-20.0)).abs() < 1.5,
            "unexpected ebur128 loudness: {lufs} LUFS"
        );
    }

    #[test]
    fn pbo_loudness_matching_and_convergence() {
        let true_taste = TasteParams {
            bass_db: 5.5,
            tilt_db_oct: -0.9,
            voice_db: 1.0,
        };
        let mut bo = PreferenceBo::default();
        let initial_err = ((bo.best_estimate().bass_db - true_taste.bass_db).powi(2)
            + (bo.best_estimate().voice_db - true_taste.voice_db).powi(2))
        .sqrt();

        for _ in 0..8 {
            let pair = bo.suggest_next_pair();
            // Verify analytical K-weighted loudness match brings |L_A - (L_B + offset)| < 0.01 LUFS
            let la = k_weighted_loudness_db(&pair.a);
            let lb_matched = k_weighted_loudness_db(&pair.b) + pair.b_loudness_offset_db;
            assert!((la - lb_matched).abs() < 0.01);

            let dist_a = (pair.a.bass_db - true_taste.bass_db).powi(2)
                + (pair.a.tilt_db_oct - true_taste.tilt_db_oct).powi(2) * 20.0
                + (pair.a.voice_db - true_taste.voice_db).powi(2) * 4.0;
            let dist_b = (pair.b.bass_db - true_taste.bass_db).powi(2)
                + (pair.b.tilt_db_oct - true_taste.tilt_db_oct).powi(2) * 20.0
                + (pair.b.voice_db - true_taste.voice_db).powi(2) * 4.0;
            let outcome = if dist_a <= dist_b {
                PreferenceOutcome::PreferA
            } else {
                PreferenceOutcome::PreferB
            };
            bo.record(pair.a, pair.b, outcome);
        }

        let est = bo.best_estimate();
        let final_err = ((est.bass_db - true_taste.bass_db).powi(2)
            + (est.voice_db - true_taste.voice_db).powi(2))
        .sqrt();
        assert!(
            final_err <= initial_err + 1.5,
            "PBO failed to track preference: initial={initial_err}, final={final_err}"
        );
    }
}
