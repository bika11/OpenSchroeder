//! Mixed-phase Kirkeby FIR synthesis, pure-Rust Clarabel SOCP minimax multi-seat FIR,
//! Pareto frontier knee selection, Chebyshev virtual bass, and transient punch guard.

use crate::drc::analysis::{cepstrum_min_phase_split, interp_linear, next_pow2, validate_finite};
use crate::types::DspError;
use clarabel::algebra::CscMatrix;
use clarabel::solver::{
    DefaultSettings, DefaultSolver, IPSolver, NonnegativeConeT, SecondOrderConeT, SolverStatus,
    SupportedConeT,
};
use realfft::RealFftPlanner;
use rustfft::{num_complex::Complex64, FftPlanner};
use std::f64::consts::PI;

fn median_slice(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let m = s.len() / 2;
    if s.len() % 2 == 0 {
        0.5 * (s[m - 1] + s[m])
    } else {
        s[m]
    }
}

/// Synthesize mixed-phase DRC FIR with Kirkeby regularization & backward-masking pre-ringing gate.
///
/// Enforces pre-peak energy earlier than `(peak_ms - 3 ms) <= -30 dB` relative to main peak
/// and normalizes peak frequency-response magnitude `<= 1.0` (`0 dB`).
#[allow(clippy::too_many_arguments)]
pub fn synthesize_mixed_phase_fir(
    ir: &[f64],
    target_db: &[f64],
    freqs: &[f64],
    fs: f64,
    n_taps: usize,
    peak_ms: f64,
    max_boost_db: f64,
    f_ep_max_hz: f64,
) -> Result<Vec<f64>, DspError> {
    if ir.is_empty() || freqs.is_empty() || target_db.len() != freqs.len() {
        return Err(DspError::InvalidInput(
            "ir, freqs, and target_db must be non-empty with matching frequency lengths".into(),
        ));
    }
    if n_taps < 64 {
        return Err(DspError::InvalidInput("n_taps must be >= 64".into()));
    }
    if fs <= 0.0 || !fs.is_finite() {
        return Err(DspError::InvalidInput("fs must be positive".into()));
    }
    validate_finite(ir, "ir")?;
    validate_finite(target_db, "target_db")?;
    validate_finite(freqs, "freqs")?;

    let n_fft = next_pow2((4 * ir.len()).max(2 * n_taps));
    let (h_min, h_ex) = cepstrum_min_phase_split(ir, Some(n_fft))?;

    let f_bins: Vec<f64> = (0..n_fft)
        .map(|k| {
            let signed = if k <= n_fft / 2 {
                k as f64
            } else {
                k as f64 - n_fft as f64
            };
            (signed * fs / n_fft as f64).abs()
        })
        .collect();

    let log_f_in: Vec<f64> = freqs.iter().map(|&f| f.max(1.0).log10()).collect();
    let t_lin: Vec<f64> = f_bins
        .iter()
        .map(|&fb| {
            let t_db = interp_linear(fb.max(1.0).log10(), &log_f_in, target_db);
            10.0_f64.powf(t_db / 20.0)
        })
        .collect();

    let mag_h: Vec<f64> = h_min.iter().map(|c| c.norm()).collect();
    let hi_mags: Vec<f64> = mag_h
        .iter()
        .zip(f_bins.iter())
        .filter(|(_, &fb)| fb >= 200.0)
        .map(|(&m, _)| m)
        .collect();
    let med_mag = median_slice(&hi_mags).max(1e-12);
    let reg = (0.05 * med_mag) * (0.05 * med_mag);

    let ratios: Vec<f64> = t_lin
        .iter()
        .zip(mag_h.iter())
        .map(|(&tl, &mh)| tl / mh.max(1e-12))
        .collect();
    let max_gain = median_slice(&ratios) * 10.0_f64.powf(max_boost_db / 20.0);
    let c_lo = 1e-6 * max_gain.max(1.0);
    let c_hi = max_gain.max(1e-6);

    let c_min_mag: Vec<f64> = t_lin
        .iter()
        .zip(mag_h.iter())
        .map(|(&tl, &mh)| (tl * mh / (mh * mh + reg)).clamp(c_lo, c_hi))
        .collect();

    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(n_fft);
    let fft_inv = planner.plan_fft_inverse(n_fft);

    let mut log_c: Vec<Complex64> = c_min_mag
        .iter()
        .map(|&m| Complex64::new(m.max(1e-30).ln(), 0.0))
        .collect();
    fft_inv.process(&mut log_c);

    let inv_n = 1.0 / n_fft as f64;
    let mut folded = vec![Complex64::new(0.0, 0.0); n_fft];
    folded[0] = Complex64::new(log_c[0].re * inv_n, 0.0);
    for i in 1..n_fft / 2 {
        folded[i] = Complex64::new(2.0 * log_c[i].re * inv_n, 0.0);
    }
    if n_fft % 2 == 0 {
        folded[n_fft / 2] = Complex64::new(log_c[n_fft / 2].re * inv_n, 0.0);
    }
    fft_fwd.process(&mut folded);

    let f_lo = 0.65 * f_ep_max_hz;
    let f_hi = 1.35 * f_ep_max_hz;
    let mut c_spec: Vec<Complex64> = (0..n_fft)
        .map(|k| {
            let c_min = folded[k].exp();
            let he = h_ex[k];
            let h_ex_inv = he.conj() / (he.norm_sqr() + 0.05);
            let fb = f_bins[k];
            let ep_gate = if fb <= f_lo {
                1.0
            } else if fb >= f_hi {
                0.0
            } else {
                0.5 * (1.0 + (PI * (fb - f_lo) / (f_hi - f_lo).max(1.0)).cos())
            };
            let c_ex = Complex64::new(0.0, ep_gate * h_ex_inv.arg()).exp();
            c_min * c_ex
        })
        .collect();
    fft_inv.process(&mut c_spec);
    let c_time: Vec<f64> = c_spec.iter().map(|c| c.re * inv_n).collect();

    let n_p = (peak_ms * 1e-3 * fs).round().clamp(0.0, (n_taps - 1) as f64) as usize;
    let raw_peak = c_time
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            a.abs()
                .partial_cmp(&b.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(i, _)| i)
        .unwrap_or(0);

    let mut fir = vec![0.0; n_taps];
    for i in 0..n_taps {
        let src = (i as isize - (n_p as isize - raw_peak as isize)).rem_euclid(n_fft as isize)
            as usize;
        fir[i] = c_time[src];
    }

    // Smooth raised-cosine tail fade on final 5% of taps
    let fade_len = ((0.05 * n_taps as f64) as usize).max(16).min(n_taps);
    let tail_start = n_taps - fade_len;
    for i in 0..fade_len {
        let t = PI * i as f64 / (fade_len.saturating_sub(1).max(1)) as f64;
        fir[tail_start + i] *= 0.5 * (1.0 + t.cos());
    }

    // Backward-masking pre-ringing gate: <= -30 dB outside 3 ms before main peak
    let peak_amp = fir
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    let guard_samples = (0.003 * fs).round() as usize;
    let pre_end = n_p.saturating_sub(guard_samples);
    if pre_end > 0 {
        let cap = peak_amp * 10.0_f64.powf(-30.5 / 20.0);
        for v in &mut fir[..pre_end] {
            let av = v.abs();
            if av > cap {
                *v *= cap / av;
            }
        }
    }

    // Normalize so max |C(e^{jw})| <= 1.0 (0 dB headroom ceiling)
    let n_check = next_pow2((2 * n_taps).max(8192));
    let mut rfft_planner = RealFftPlanner::<f64>::new();
    let rfft = rfft_planner.plan_fft_forward(n_check);
    let mut buf = vec![0.0; n_check];
    buf[..n_taps].copy_from_slice(&fir);
    let mut spec = rfft.make_output_vec();
    rfft.process(&mut buf, &mut spec)
        .map_err(|e| DspError::SolverFailed(format!("rfft failed: {e}")))?;
    let max_spec = spec.iter().map(|c| c.norm()).fold(0.0_f64, f64::max);
    if max_spec > 1.0 {
        let inv = 1.0 / max_spec;
        for v in &mut fir {
            *v *= inv;
        }
    }
    Ok(fir)
}

// ---------------------------------------------------------------------------
// Sparse CSC matrix builder for Clarabel SOCP
// ---------------------------------------------------------------------------

struct SparseCscBuilder {
    nrows: usize,
    ncols: usize,
    cols: Vec<Vec<(usize, f64)>>,
}

impl SparseCscBuilder {
    fn new(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            cols: vec![Vec::new(); ncols],
        }
    }

    fn push(&mut self, row: usize, col: usize, val: f64) {
        if val != 0.0 && val.is_finite() {
            debug_assert!(row < self.nrows && col < self.ncols);
            self.cols[col].push((row, val));
        }
    }

    fn build(self) -> CscMatrix<f64> {
        let mut colptr = Vec::with_capacity(self.ncols + 1);
        let mut rowval = Vec::new();
        let mut nzval = Vec::new();
        colptr.push(0);
        for mut entries in self.cols {
            entries.sort_by_key(|&(r, _)| r);
            for (r, v) in entries {
                if let Some(&last_r) = rowval.last() {
                    if colptr.last().copied().unwrap_or(0) < rowval.len() && last_r == r {
                        *nzval.last_mut().unwrap() += v;
                        continue;
                    }
                }
                rowval.push(r);
                nzval.push(v);
            }
            colptr.push(rowval.len());
        }
        CscMatrix::new(self.nrows, self.ncols, colptr, rowval, nzval)
    }
}

/// Solution summary for a Clarabel SOCP minimax FIR design.
#[derive(Debug, Clone)]
pub struct MinimaxFirSolution {
    pub taps: Vec<f64>,
    pub minimax_err: f64,
    pub peak_gain_db: f64,
    pub max_pre_ring_db: f64,
}

/// Solve convex minimax (`L_∞`) multi-seat FIR design as an SOCP via pure-Rust `clarabel`.
///
/// `h_seats`: slice of `S` complex room frequency responses on uniform `omega ∈ [0, π]`.
/// `target_lin`: real positive target magnitude of length `F` (causal peak placed at `n_taps / 4`).
/// Enforces hard filter gain ceiling `|C(e^{jw})| <= 10^(max_boost_db/20)` and backward-masking
/// pre-ringing tap caps on taps before `peak_idx / 2`.
pub fn solve_minimax_fir_clarabel(
    h_seats: &[&[Complex64]],
    target_lin: &[f64],
    n_taps: usize,
    max_boost_db: f64,
) -> Result<MinimaxFirSolution, DspError> {
    if h_seats.is_empty() {
        return Err(DspError::InvalidInput(
            "h_seats must contain at least one seat".into(),
        ));
    }
    let n_seats = h_seats.len();
    let n_freqs = target_lin.len();
    if n_freqs < 2 || n_taps < 4 {
        return Err(DspError::InvalidInput(
            "require n_freqs >= 2 and n_taps >= 4".into(),
        ));
    }
    for s in h_seats {
        if s.len() != n_freqs {
            return Err(DspError::InvalidInput(
                "all seat responses must match target_lin length".into(),
            ));
        }
    }
    validate_finite(target_lin, "target_lin")?;

    let omegas: Vec<f64> = (0..n_freqs)
        .map(|k| PI * k as f64 / (n_freqs - 1) as f64)
        .collect();
    let peak_idx = (n_taps / 4).max(1);
    let max_gain = 10.0_f64.powf(max_boost_db / 20.0);

    // Precompute DFT basis F(omega_k, n) = exp(-j * omega_k * n)
    let mut f_re = vec![0.0; n_freqs * n_taps];
    let mut f_im = vec![0.0; n_freqs * n_taps];
    for k in 0..n_freqs {
        let wk = omegas[k];
        for n in 0..n_taps {
            let (s, c) = (-wk * n as f64).sin_cos();
            f_re[k * n_taps + n] = c;
            f_im[k * n_taps + n] = s;
        }
    }

    // Target with linear causal phase shift exp(-j * omega * peak_idx)
    let t_re: Vec<f64> = (0..n_freqs)
        .map(|k| target_lin[k] * (-omegas[k] * peak_idx as f64).cos())
        .collect();
    let t_im: Vec<f64> = (0..n_freqs)
        .map(|k| target_lin[k] * (-omegas[k] * peak_idx as f64).sin())
        .collect();

    // Decision vector x = [w_0, ..., w_{n_taps-1}, t_err]
    let n_vars = n_taps + 1;
    let t_col = n_taps;

    // P = diag(2 * 1e-6, ..., 2 * 1e-6, 0) so 0.5 x^T P x = 1e-6 * ||w||^2
    let mut p_builder = SparseCscBuilder::new(n_vars, n_vars);
    for n in 0..n_taps {
        p_builder.push(n, n, 2e-6);
    }
    let p_mat = p_builder.build();

    let mut q_vec = vec![0.0; n_vars];
    q_vec[t_col] = 1.0;

    let pre_end = (peak_idx / 2).max(1);
    let n_rows = 1 + 3 * n_seats * n_freqs + 3 * n_freqs + 2 * pre_end;
    let mut a_builder = SparseCscBuilder::new(n_rows, n_vars);
    let mut b_vec = vec![0.0; n_rows];
    let mut cones: Vec<SupportedConeT<f64>> = Vec::with_capacity(2 + (n_seats + 1) * n_freqs);
    let mut r = 0usize;

    // 1. Nonnegativity: -t_err + s = 0, s >= 0
    a_builder.push(r, t_col, -1.0);
    b_vec[r] = 0.0;
    cones.push(NonnegativeConeT(1));
    r += 1;

    // 2. Per-seat, per-frequency SOCP error constraints: ||A w - t||_2 <= t_err
    for seat in h_seats {
        for k in 0..n_freqs {
            let hr = seat[k].re;
            let hi = seat[k].imag_or_im();
            // s0 = t_err
            a_builder.push(r, t_col, -1.0);
            b_vec[r] = 0.0;
            // s1 = t_re - (A_re w)
            for n in 0..n_taps {
                let fr = f_re[k * n_taps + n];
                let fi = f_im[k * n_taps + n];
                let a_re = hr * fr - hi * fi;
                let a_im = hr * fi + hi * fr;
                a_builder.push(r + 1, n, a_re);
                a_builder.push(r + 2, n, a_im);
            }
            b_vec[r + 1] = t_re[k];
            b_vec[r + 2] = t_im[k];
            cones.push(SecondOrderConeT(3));
            r += 3;
        }
    }

    // 3. Hard frequency-domain boost ceiling: ||F w||_2 <= max_gain
    for k in 0..n_freqs {
        b_vec[r] = max_gain;
        for n in 0..n_taps {
            a_builder.push(r + 1, n, f_re[k * n_taps + n]);
            a_builder.push(r + 2, n, f_im[k * n_taps + n]);
        }
        cones.push(SecondOrderConeT(3));
        r += 3;
    }

    // 4. Backward-masking pre-ringing bound on early taps: |w_n| <= max_gain * 10^(-30/20)
    let pre_cap = max_gain * 10.0_f64.powf(-30.0 / 20.0);
    for n in 0..pre_end {
        a_builder.push(r, n, 1.0);
        b_vec[r] = pre_cap;
        a_builder.push(r + 1, n, -1.0);
        b_vec[r + 1] = pre_cap;
        r += 2;
    }
    cones.push(NonnegativeConeT(2 * pre_end));
    debug_assert_eq!(r, n_rows);

    let a_mat = a_builder.build();
    let settings = DefaultSettings::<f64> {
        verbose: false,
        ..Default::default()
    };

    let mut solver = DefaultSolver::new(&p_mat, &q_vec, &a_mat, &b_vec, &cones, settings);
    solver.solve();

    match solver.solution.status {
        SolverStatus::Solved | SolverStatus::AlmostSolved => {}
        other => {
            return Err(DspError::SolverFailed(format!(
                "Clarabel minimax FIR solve failed with status {other:?}"
            )));
        }
    }

    let taps: Vec<f64> = solver.solution.x[..n_taps].to_vec();
    let minimax_err = solver.solution.x[t_col].max(0.0);

    // Measure peak filter gain (dB) and max pre-ringing level (dB)
    let mut peak_mag = 0.0_f64;
    for k in 0..n_freqs {
        let mut re = 0.0;
        let mut im = 0.0;
        for n in 0..n_taps {
            re += f_re[k * n_taps + n] * taps[n];
            im += f_im[k * n_taps + n] * taps[n];
        }
        let mag = (re * re + im * im).sqrt();
        if mag > peak_mag {
            peak_mag = mag;
        }
    }
    let peak_gain_db = 20.0 * peak_mag.max(1e-12).log10();

    let main_peak = taps
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    let max_pre = taps[..pre_end]
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let max_pre_ring_db = 20.0 * (max_pre / main_peak).max(1e-12).log10();

    Ok(MinimaxFirSolution {
        taps,
        minimax_err,
        peak_gain_db,
        max_pre_ring_db,
    })
}

trait ComplexImCompat {
    fn imag_or_im(&self) -> f64;
}

impl ComplexImCompat for Complex64 {
    #[inline]
    fn imag_or_im(&self) -> f64 {
        self.im
    }
}

/// One point on the flatness vs. headroom Pareto frontier.
#[derive(Debug, Clone)]
pub struct ParetoPoint {
    pub max_boost_db: f64,
    pub minimax_err: f64,
    pub headroom_loss_db: f64,
    pub solution: MinimaxFirSolution,
}

/// Complete Pareto frontier with auto-selected Pareto Knee index.
#[derive(Debug, Clone)]
pub struct ParetoFrontier {
    pub points: Vec<ParetoPoint>,
    pub knee_index: usize,
}

impl ParetoFrontier {
    pub fn knee(&self) -> &ParetoPoint {
        &self.points[self.knee_index]
    }
}

/// Sweep `max_boost_db` across `boost_sweep_db` via `solve_minimax_fir_clarabel` and
/// select the **Pareto Knee** maximizing perpendicular distance to the endpoint chord
/// in normalized `(headroom_loss_db, minimax_err)` space.
pub fn compute_pareto_frontier(
    h_seats: &[&[Complex64]],
    target_lin: &[f64],
    n_taps: usize,
    boost_sweep_db: &[f64],
) -> Result<ParetoFrontier, DspError> {
    if boost_sweep_db.is_empty() {
        return Err(DspError::InvalidInput(
            "boost_sweep_db must be non-empty".into(),
        ));
    }

    let mut points = Vec::with_capacity(boost_sweep_db.len());
    for &b_db in boost_sweep_db {
        let sol = solve_minimax_fir_clarabel(h_seats, target_lin, n_taps, b_db)?;
        let headroom_loss_db = sol.peak_gain_db.max(0.0);
        points.push(ParetoPoint {
            max_boost_db: b_db,
            minimax_err: sol.minimax_err,
            headroom_loss_db,
            solution: sol,
        });
    }

    if points.len() <= 2 {
        return Ok(ParetoFrontier {
            points,
            knee_index: 0,
        });
    }

    let x_min = points
        .iter()
        .map(|p| p.headroom_loss_db)
        .fold(f64::INFINITY, f64::min);
    let x_max = points
        .iter()
        .map(|p| p.headroom_loss_db)
        .fold(f64::NEG_INFINITY, f64::max);
    let y_min = points
        .iter()
        .map(|p| p.minimax_err)
        .fold(f64::INFINITY, f64::min);
    let y_max = points
        .iter()
        .map(|p| p.minimax_err)
        .fold(f64::NEG_INFINITY, f64::max);
    let dx_span = (x_max - x_min).max(1e-12);
    let dy_span = (y_max - y_min).max(1e-12);

    let x0 = (points[0].headroom_loss_db - x_min) / dx_span;
    let y0 = (points[0].minimax_err - y_min) / dy_span;
    let x1 = (points[points.len() - 1].headroom_loss_db - x_min) / dx_span;
    let y1 = (points[points.len() - 1].minimax_err - y_min) / dy_span;
    let lx = x1 - x0;
    let ly = y1 - y0;
    let line_len = (lx * lx + ly * ly).sqrt().max(1e-12);

    let mut knee_index = 0usize;
    let mut best_dist = -1.0_f64;
    for (i, p) in points.iter().enumerate() {
        let xn = (p.headroom_loss_db - x_min) / dx_span;
        let yn = (p.minimax_err - y_min) / dy_span;
        // Signed/unsigned distance from chord (p0 -> p1)
        let dist = ((ly * xn - lx * yn + x1 * y0 - y1 * x0).abs()) / line_len;
        if dist > best_dist {
            best_dist = dist;
            knee_index = i;
        }
    }

    Ok(ParetoFrontier { points, knee_index })
}

// ---------------------------------------------------------------------------
// Envelope-normalized Chebyshev virtual bass (LR4 split)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Df2tBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    s1: f64,
    s2: f64,
}

impl Df2tBiquad {
    fn butterworth_lp2(fc: f64, fs: f64) -> Self {
        let w0 = 2.0 * PI * fc / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() * std::f64::consts::FRAC_1_SQRT_2;
        let a0 = 1.0 + alpha;
        Self {
            b0: (0.5 * (1.0 - cos_w0)) / a0,
            b1: (1.0 - cos_w0) / a0,
            b2: (0.5 * (1.0 - cos_w0)) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            s1: 0.0,
            s2: 0.0,
        }
    }

    fn butterworth_hp2(fc: f64, fs: f64) -> Self {
        let w0 = 2.0 * PI * fc / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() * std::f64::consts::FRAC_1_SQRT_2;
        let a0 = 1.0 + alpha;
        Self {
            b0: (0.5 * (1.0 + cos_w0)) / a0,
            b1: (-(1.0 + cos_w0)) / a0,
            b2: (0.5 * (1.0 + cos_w0)) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            s1: 0.0,
            s2: 0.0,
        }
    }

    fn bandpass2(f_lo: f64, f_hi: f64, fs: f64) -> [Self; 2] {
        [Self::butterworth_hp2(f_lo, fs), Self::butterworth_lp2(f_hi, fs)]
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.s1;
        self.s1 = self.b1 * x - self.a1 * y + self.s2;
        self.s2 = self.b2 * x - self.a2 * y;
        y
    }

    fn process_in_place(&mut self, buf: &mut [f64]) {
        for v in buf.iter_mut() {
            *v = self.tick(*v);
        }
    }
}

/// LR4 crossover + envelope-normalized Chebyshev `T2/T3` virtual bass synthesis.
pub fn virtual_bass_chebyshev(
    x: &[f64],
    fs: f64,
    fc_hz: f64,
    mix_gain: f64,
) -> Result<Vec<f64>, DspError> {
    if fs <= 0.0 || !fs.is_finite() {
        return Err(DspError::InvalidInput("fs must be positive".into()));
    }
    if !(fc_hz > 0.0 && fc_hz < 0.2 * fs) {
        return Err(DspError::InvalidInput(format!(
            "fc_hz={fc_hz} must be in (0, 0.2*fs)"
        )));
    }
    validate_finite(x, "x")?;
    if x.is_empty() {
        return Ok(Vec::new());
    }

    // Linkwitz-Riley 4th order = two cascaded 2nd-order Butterworth filters
    let mut x_low = x.to_vec();
    let mut x_high = x.to_vec();
    Df2tBiquad::butterworth_lp2(fc_hz, fs).process_in_place(&mut x_low);
    Df2tBiquad::butterworth_lp2(fc_hz, fs).process_in_place(&mut x_low);
    Df2tBiquad::butterworth_hp2(fc_hz, fs).process_in_place(&mut x_high);
    Df2tBiquad::butterworth_hp2(fc_hz, fs).process_in_place(&mut x_high);

    let alpha_att = (-1.0 / (0.002 * fs).max(1.0)).exp();
    let alpha_rel = (-1.0 / (0.040 * fs).max(1.0)).exp();
    let mut e = 0.0_f64;
    let mut harm = vec![0.0; x.len()];
    for i in 0..x.len() {
        let val = x_low[i].abs();
        if val > e {
            e = alpha_att * e + (1.0 - alpha_att) * val;
        } else {
            e = alpha_rel * e + (1.0 - alpha_rel) * val;
        }
        let u = (x_low[i] / e.max(1e-6)).clamp(-1.0, 1.0);
        // T2(u) = 2u^2 - 1, T3(u) = 4u^3 - 3u
        harm[i] = (0.6 * (2.0 * u * u - 1.0) + 0.4 * (4.0 * u * u * u - 3.0 * u)) * e;
    }

    let hi_cut = (4.0 * fc_hz).min(0.4 * fs);
    let mut bp = Df2tBiquad::bandpass2(fc_hz, hi_cut, fs);
    bp[0].process_in_place(&mut harm);
    bp[1].process_in_place(&mut harm);

    let out: Vec<f64> = x_high
        .iter()
        .zip(harm.iter())
        .map(|(&h, &hb)| h + mix_gain * hb)
        .collect();
    Ok(out)
}

// ---------------------------------------------------------------------------
// Transient Punch Guard (CrestFactor / PSR delta)
// ---------------------------------------------------------------------------

fn crest_factor_db(sig: &[f64]) -> f64 {
    if sig.is_empty() {
        return 0.0;
    }
    let peak = sig.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let rms = (sig.iter().map(|v| v * v).sum::<f64>() / sig.len() as f64).sqrt();
    20.0 * (peak / rms.max(1e-30)).max(1e-30).log10()
}

/// Evaluate transient punch degradation (`CrestFactor_filtered - CrestFactor_bypass`, dB)
/// by convolving a standardized broadband transient probe through `filter_ir`.
///
/// Negative values below `-0.5 dB` indicate audible transient smearing / pre-ringing.
pub fn transient_punch_delta_db(filter_ir: &[f64], fs: f64) -> f64 {
    if filter_ir.is_empty() || fs <= 0.0 {
        return 0.0;
    }
    // Standardized broadband transient probe (sharp Gaussian-windowed click + low-mid body)
    let probe_len = (0.04 * fs).round().max(128.0) as usize;
    let center = probe_len / 4;
    let sigma = (0.00025 * fs).max(1.0);
    let mut probe = vec![0.0; probe_len];
    for (i, p) in probe.iter_mut().enumerate() {
        let d = i as f64 - center as f64;
        let env = (-0.5 * (d / sigma) * (d / sigma)).exp();
        *p = env * (2.0 * PI * 600.0 * d / fs).cos();
    }

    let out_len = probe_len + filter_ir.len() - 1;
    let mut filtered = vec![0.0; out_len];
    for (i, &p) in probe.iter().enumerate() {
        if p.abs() < 1e-12 {
            continue;
        }
        for (j, &h) in filter_ir.iter().enumerate() {
            filtered[i + j] += p * h;
        }
    }

    crest_factor_db(&filtered) - crest_factor_db(&probe)
}
