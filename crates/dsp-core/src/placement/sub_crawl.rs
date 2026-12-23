//! Reciprocity multi-subwoofer crawl subset selector minimizing Mean Spatial Variance (MSV)
//! over all `C(M, K)` candidate combinations with gain/delay/polarity optimization.

use std::f64::consts::PI;

use rustfft::num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::types::DspError;

/// Optimal multi-subwoofer subset selected via acoustic reciprocity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubCrawlResult {
    pub indices: Vec<usize>,
    pub gains_db: Vec<f64>,
    pub delays_ms: Vec<f64>,
    pub polarities: Vec<f64>,
    pub msv: f64,
    /// Combined complex transfer function with shape `(n_seats, n_freq)`.
    pub combined_tf: Vec<Vec<(f64, f64)>>,
    pub n_subsets_evaluated: usize,
}

fn sub_msv_objective(combined: &[Vec<Complex64>], multi_seat: bool) -> f64 {
    let n_seats = combined.len();
    let n_freq = combined[0].len();
    let mut mag_db = vec![vec![0.0_f64; n_freq]; n_seats];
    let mut total_sum = 0.0;
    for s in 0..n_seats {
        for f in 0..n_freq {
            let m = 20.0 * combined[s][f].norm().max(1e-12).log10();
            mag_db[s][f] = m;
            total_sum += m;
        }
    }
    let total_mean = total_sum / (n_seats * n_freq) as f64;

    if multi_seat {
        let mut spatial_var_sum = 0.0;
        let mut seat_means = vec![0.0_f64; n_freq];
        for f in 0..n_freq {
            let mut mean_f = 0.0;
            for row in &mag_db {
                mean_f += row[f];
            }
            mean_f /= n_seats as f64;
            seat_means[f] = mean_f - total_mean;
            let mut var_f = 0.0;
            for row in &mag_db {
                let d = row[f] - mean_f;
                var_f += d * d;
            }
            spatial_var_sum += var_f / n_seats as f64;
        }
        let spatial_var = spatial_var_sum / n_freq as f64;
        let mu_freq = seat_means.iter().sum::<f64>() / n_freq as f64;
        let freq_var = seat_means
            .iter()
            .map(|&v| {
                let d = v - mu_freq;
                d * d
            })
            .sum::<f64>()
            / n_freq as f64;
        spatial_var + 0.5 * freq_var
    } else {
        let mut var = 0.0;
        for &m in &mag_db[0] {
            let d = m - total_mean;
            var += d * d;
        }
        var / n_freq as f64
    }
}

fn combinations(m: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(k);
    fn backtrack(start: usize, m: usize, k: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if cur.len() == k {
            out.push(cur.clone());
            return;
        }
        let remaining = k - cur.len();
        for i in start..=(m - remaining) {
            cur.push(i);
            backtrack(i + 1, m, k, cur, out);
            cur.pop();
        }
    }
    backtrack(0, m, k, &mut cur, &mut out);
    out
}

fn combine_subset(
    tfs: &[Vec<Vec<Complex64>>],
    omega: &[f64],
    indices: &[usize],
    gains_db: &[f64],
    delays_ms: &[f64],
    polarities: &[f64],
    out: &mut [Vec<Complex64>],
) {
    let n_seats = out.len();
    let n_freq = omega.len();
    for row in out.iter_mut() {
        row.fill(Complex64::new(0.0, 0.0));
    }
    for (k, &idx) in indices.iter().enumerate() {
        let scale = polarities[k] * 10.0_f64.powf(gains_db[k] / 20.0);
        let delay_s = delays_ms[k] * 0.001;
        for f in 0..n_freq {
            let ang = -omega[f] * delay_s;
            let ph = Complex64::new(scale * ang.cos(), scale * ang.sin());
            for s in 0..n_seats {
                out[s][f] += tfs[idx][s][f] * ph;
            }
        }
    }
}

/// Bounded coordinate pattern search refining gains and delays for a fixed polarity vector.
fn refine_gains_delays<F>(
    x0: &mut [f64],
    bounds: &[(f64, f64)],
    mut obj: F,
) -> f64
where
    F: FnMut(&[f64]) -> f64,
{
    let n = x0.len();
    let mut best_val = obj(x0);
    let mut steps: Vec<f64> = bounds.iter().map(|&(lo, hi)| 0.15 * (hi - lo)).collect();

    for _round in 0..18 {
        let mut improved = false;
        for i in 0..n {
            let (lo, hi) = bounds[i];
            let orig = x0[i];
            let step = steps[i];

            let plus = (orig + step).clamp(lo, hi);
            x0[i] = plus;
            let v_plus = obj(x0);
            if v_plus < best_val {
                best_val = v_plus;
                improved = true;
                continue;
            }

            let minus = (orig - step).clamp(lo, hi);
            x0[i] = minus;
            let v_minus = obj(x0);
            if v_minus < best_val {
                best_val = v_minus;
                improved = true;
            } else {
                x0[i] = orig;
            }
        }
        if !improved {
            for s in &mut steps {
                *s *= 0.5;
            }
            if steps.iter().all(|&s| s < 1e-3) {
                break;
            }
        }
    }
    best_val
}

/// Single-seat convenience wrapper for `reciprocity_sub_crawl_select`.
pub fn reciprocity_sub_crawl_select_single(
    tfs: &[Vec<Complex64>],
    freqs: &[f64],
    n_subs: usize,
    band_hz: (f64, f64),
    max_delay_ms: f64,
    gain_bounds_db: (f64, f64),
) -> Result<SubCrawlResult, DspError> {
    let tfs_3d: Vec<Vec<Vec<Complex64>>> = tfs.iter().map(|row| vec![row.clone()]).collect();
    reciprocity_sub_crawl_select(&tfs_3d, freqs, n_subs, band_hz, max_delay_ms, gain_bounds_db)
}

/// Evaluate every `C(M, K)` multi-subwoofer subset with gain/delay/polarity search
/// minimizing Mean Spatial Variance (MSV).
///
/// `tfs` has shape `(M, S, F)`: `M` candidate floor positions, `S` listener seats, `F` frequencies.
pub fn reciprocity_sub_crawl_select(
    tfs: &[Vec<Vec<Complex64>>],
    freqs: &[f64],
    n_subs: usize,
    band_hz: (f64, f64),
    max_delay_ms: f64,
    gain_bounds_db: (f64, f64),
) -> Result<SubCrawlResult, DspError> {
    let m_spots = tfs.len();
    if m_spots == 0 || tfs[0].is_empty() || freqs.is_empty() {
        return Err(DspError::InvalidInput(
            "tfs and freqs must be non-empty".into(),
        ));
    }
    let n_seats = tfs[0].len();
    let n_freq = freqs.len();
    if n_subs < 1 || n_subs > m_spots {
        return Err(DspError::InvalidInput(format!(
            "n_subs must be in [1, {m_spots}], got {n_subs}"
        )));
    }
    if tfs
        .iter()
        .any(|spot| spot.len() != n_seats || spot.iter().any(|s| s.len() != n_freq))
    {
        return Err(DspError::InvalidInput(
            "tfs must be rectangular with shape (M, S, F) matching freqs length".into(),
        ));
    }

    let multi_seat = n_seats > 1;
    let mut band_indices: Vec<usize> = freqs
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| {
            if f >= band_hz.0 && f <= band_hz.1 {
                Some(i)
            } else {
                None
            }
        })
        .collect();
    if band_indices.is_empty() {
        band_indices = (0..n_freq).collect();
    }

    let omega_band: Vec<f64> = band_indices.iter().map(|&i| 2.0 * PI * freqs[i]).collect();
    let omega_full: Vec<f64> = freqs.iter().map(|&f| 2.0 * PI * f).collect();
    let tfs_band: Vec<Vec<Vec<Complex64>>> = tfs
        .iter()
        .map(|spot| {
            spot.iter()
                .map(|seat| band_indices.iter().map(|&i| seat[i]).collect())
                .collect()
        })
        .collect();

    let n_delay = 16usize;
    let delay_grid: Vec<f64> = (0..n_delay)
        .map(|i| max_delay_ms * i as f64 / (n_delay - 1) as f64)
        .collect();
    let n_gain = 7usize;
    let gain_grid: Vec<f64> = (0..n_gain)
        .map(|i| gain_bounds_db.0 + (gain_bounds_db.1 - gain_bounds_db.0) * i as f64 / (n_gain - 1) as f64)
        .collect();

    let combos = combinations(m_spots, n_subs);
    let n_evaluated = combos.len();

    let mut work_base = vec![vec![Complex64::new(0.0, 0.0); omega_band.len()]; n_seats];
    let mut work_comb = vec![vec![Complex64::new(0.0, 0.0); omega_band.len()]; n_seats];

    let mut best_score = f64::INFINITY;
    let mut best_combo = Vec::new();
    let mut best_gains = Vec::new();
    let mut best_delays = Vec::new();
    let mut best_pols = Vec::new();

    for combo in &combos {
        let mut gains = vec![0.0_f64; n_subs];
        let mut delays = vec![0.0_f64; n_subs];
        let mut pols = vec![1.0_f64; n_subs];

        let score = if n_subs == 1 {
            combine_subset(&tfs_band, &omega_band, combo, &gains, &delays, &pols, &mut work_comb);
            sub_msv_objective(&work_comb, multi_seat)
        } else {
            // Sequential greedy grid warm-start for each non-reference subwoofer.
            for k in 1..n_subs {
                combine_subset(
                    &tfs_band,
                    &omega_band,
                    &combo[..k],
                    &gains[..k],
                    &delays[..k],
                    &pols[..k],
                    &mut work_base,
                );
                let sub_k = &tfs_band[combo[k]];
                let mut bk = (f64::INFINITY, 0.0, 0.0, 1.0);
                for &p_val in &[1.0_f64, -1.0_f64] {
                    for &d_ms in &delay_grid {
                        let delay_s = d_ms * 0.001;
                        let mut shifted = vec![vec![Complex64::new(0.0, 0.0); omega_band.len()]; n_seats];
                        for f in 0..omega_band.len() {
                            let ang = -omega_band[f] * delay_s;
                            let ph = Complex64::new(p_val * ang.cos(), p_val * ang.sin());
                            for s in 0..n_seats {
                                shifted[s][f] = sub_k[s][f] * ph;
                            }
                        }
                        for &g_db in &gain_grid {
                            let g_lin = 10.0_f64.powf(g_db / 20.0);
                            for s in 0..n_seats {
                                for f in 0..omega_band.len() {
                                    work_comb[s][f] = work_base[s][f] + shifted[s][f] * g_lin;
                                }
                            }
                            let val = sub_msv_objective(&work_comb, multi_seat);
                            if val < bk.0 {
                                bk = (val, g_db, d_ms, p_val);
                            }
                        }
                    }
                }
                gains[k] = bk.1;
                delays[k] = bk.2;
                pols[k] = bk.3;
            }

            // Bounded continuous refinement holding polarities fixed.
            let m_free = n_subs - 1;
            let mut x = Vec::with_capacity(2 * m_free);
            x.extend_from_slice(&gains[1..]);
            x.extend_from_slice(&delays[1..]);
            let mut bounds = Vec::with_capacity(2 * m_free);
            for _ in 0..m_free {
                bounds.push(gain_bounds_db);
            }
            for _ in 0..m_free {
                bounds.push((0.0, max_delay_ms));
            }

            let val = refine_gains_delays(&mut x, &bounds, |params| {
                let mut g_cur = vec![0.0; n_subs];
                let mut d_cur = vec![0.0; n_subs];
                g_cur[1..].copy_from_slice(&params[..m_free]);
                d_cur[1..].copy_from_slice(&params[m_free..]);
                combine_subset(&tfs_band, &omega_band, combo, &g_cur, &d_cur, &pols, &mut work_comb);
                sub_msv_objective(&work_comb, multi_seat)
            });
            gains[1..].copy_from_slice(&x[..m_free]);
            delays[1..].copy_from_slice(&x[m_free..]);
            val
        };

        if score < best_score {
            best_score = score;
            best_combo = combo.clone();
            best_gains = gains;
            best_delays = delays;
            best_pols = pols;
        }
    }

    let mut full_comb = vec![vec![Complex64::new(0.0, 0.0); n_freq]; n_seats];
    combine_subset(
        tfs,
        &omega_full,
        &best_combo,
        &best_gains,
        &best_delays,
        &best_pols,
        &mut full_comb,
    );
    let combined_tf = full_comb
        .into_iter()
        .map(|row| row.into_iter().map(|z| (z.re, z.im)).collect())
        .collect();

    Ok(SubCrawlResult {
        indices: best_combo,
        gains_db: best_gains,
        delays_ms: best_delays,
        polarities: best_pols,
        msv: best_score,
        combined_tf,
        n_subsets_evaluated: n_evaluated,
    })
}
