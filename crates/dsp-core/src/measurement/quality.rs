//! Lucky MMM coherence-gated spectral stacking & 5-stage corrupted-capture rejection.

use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

use super::{
    argmax_abs, excess_kurtosis_unbiased, frame_1d, hann_periodic, irfft_f64, median_f64,
    next_pow2, percentile_f64, rfft_f64, EPS,
};

/// Result of Lucky MMM frame quarantine and Winsorized sigma clipping.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LuckyMmmResult {
    pub freqs: Vec<f64>,
    pub psd: Vec<f64>,
    pub mag_db: Vec<f64>,
    pub coherence: Option<Vec<f64>>,
    pub tf_mag_db: Option<Vec<f64>>,
    pub n_frames_total: usize,
    pub n_frames_kept: usize,
    pub quarantined_indices: Vec<usize>,
    pub frame_mask: Vec<bool>,
    pub valid_bin_fraction: f64,
    pub band_snr_db: [(String, f64); 3],
}

/// Aggregate MMM frames using frame quarantine + per-bin Winsorized sigma clipping.
///
/// Accepts slices of equal-length frames (`mic_frames`, optional `ref_frames`).
/// For continuous 1D streams, use [`lucky_mmm_stream`].
pub fn lucky_mmm_spectrum(
    mic_frames: &[Vec<f64>],
    ref_frames: Option<&[Vec<f64>]>,
    fs: u32,
    nfft: usize,
    sigma: f64,
) -> LuckyMmmResult {
    assert!(!mic_frames.is_empty(), "mic_frames must contain at least one frame");
    let frame_len = mic_frames[0].len();
    assert!(frame_len > 0, "frames must be non-empty");
    let eff_nfft = nfft.max(frame_len);
    let n_bins = eff_nfft / 2 + 1;
    let df = fs as f64 / eff_nfft as f64;
    let freqs: Vec<f64> = (0..n_bins).map(|k| k as f64 * df).collect();

    let n_frames = match ref_frames {
        Some(rf) => mic_frames.len().min(rf.len()),
        None => mic_frames.len(),
    };
    assert!(n_frames > 0, "at least one common frame required");

    let win = hann_periodic(frame_len);
    let win_energy = win.iter().map(|w| w * w).sum::<f64>().max(EPS);

    let mut y_spec: Vec<Vec<Complex<f64>>> = Vec::with_capacity(n_frames);
    let mut py: Vec<Vec<f64>> = Vec::with_capacity(n_frames);
    let mut windowed = vec![0.0_f64; frame_len];
    for frame in mic_frames.iter().take(n_frames) {
        for (i, w) in win.iter().enumerate() {
            windowed[i] = frame.get(i).copied().unwrap_or(0.0) * w;
        }
        let spec = rfft_f64(&windowed, eff_nfft);
        let pow = spec.iter().map(|c| c.norm_sqr() / win_energy).collect();
        y_spec.push(spec);
        py.push(pow);
    }

    let (x_spec, px) = if let Some(rf) = ref_frames {
        let mut xs = Vec::with_capacity(n_frames);
        let mut pxs = Vec::with_capacity(n_frames);
        for frame in rf.iter().take(n_frames) {
            for (i, w) in win.iter().enumerate() {
                windowed[i] = frame.get(i).copied().unwrap_or(0.0) * w;
            }
            let spec = rfft_f64(&windowed, eff_nfft);
            let pow: Vec<f64> = spec.iter().map(|c| c.norm_sqr() / win_energy).collect();
            xs.push(spec);
            pxs.push(pow);
        }
        (Some(xs), Some(pxs))
    } else {
        (None, None)
    };

    // Statistic used for outlier rejection: normalized ratio if ref provided.
    let stat_power: Vec<Vec<f64>> = match &px {
        Some(pxs) => py
            .iter()
            .zip(pxs.iter())
            .map(|(y_row, x_row)| {
                y_row
                    .iter()
                    .zip(x_row.iter())
                    .map(|(yv, xv)| yv / (xv + EPS))
                    .collect()
            })
            .collect(),
        None => py.clone(),
    };

    // Stage A: Frame-level quarantine via broadband energy excess (> max(6 dB, sigma * MAD)).
    let frame_energy_db: Vec<f64> = stat_power
        .iter()
        .map(|row| {
            let mean = row.iter().sum::<f64>() / row.len() as f64;
            10.0 * mean.max(EPS).log10()
        })
        .collect();
    let med_e = median_f64(&frame_energy_db);
    let abs_dev_e: Vec<f64> = frame_energy_db.iter().map(|&v| (v - med_e).abs()).collect();
    let mad_e = (1.4826 * median_f64(&abs_dev_e)).max(0.5);
    let frame_thresh_db = 6.0_f64.max(sigma * mad_e);
    let mut frame_mask: Vec<bool> = frame_energy_db
        .iter()
        .map(|&v| v <= med_e + frame_thresh_db)
        .collect();
    if !frame_mask.iter().any(|&k| k) {
        frame_mask.fill(true);
    }

    let kept_indices: Vec<usize> = frame_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &k)| if k { Some(i) } else { None })
        .collect();
    let quarantined_indices: Vec<usize> = frame_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &k)| if !k { Some(i) } else { None })
        .collect();
    let n_kept = kept_indices.len();

    // Stage B: Per-bin iterative Winsorized sigma clipping on log-power.
    let sub_log: Vec<Vec<f64>> = kept_indices
        .iter()
        .map(|&i| {
            stat_power[i]
                .iter()
                .map(|&v| 10.0 * v.max(EPS).log10())
                .collect()
        })
        .collect();
    let mut valid_bin = vec![vec![true; n_bins]; n_kept];
    let mut col = Vec::with_capacity(n_kept);
    let mut dev = Vec::with_capacity(n_kept);
    let lower_sig = (sigma * 1.5).max(4.0);

    for _ in 0..2 {
        for b in 0..n_bins {
            col.clear();
            for r in 0..n_kept {
                if valid_bin[r][b] {
                    col.push(sub_log[r][b]);
                }
            }
            let med_b = median_f64(&col);
            let mad_b = if med_b.is_finite() {
                dev.clear();
                for &v in &col {
                    dev.push((v - med_b).abs());
                }
                let m = 1.4826 * median_f64(&dev);
                if m.is_finite() { m.max(0.5) } else { 0.5 }
            } else {
                0.5
            };
            let upper = med_b + sigma * mad_b;
            let lower = med_b - lower_sig * mad_b;
            for r in 0..n_kept {
                let v = sub_log[r][b];
                valid_bin[r][b] = med_b.is_finite() && v <= upper && v >= lower;
            }
        }
    }

    let mut psd = vec![0.0_f64; n_bins];
    let mut count_bin = vec![0_usize; n_bins];
    let mut valid_total = 0_usize;
    for b in 0..n_bins {
        let mut sum_py = 0.0_f64;
        let mut cnt = 0_usize;
        col.clear();
        for (r, &orig_idx) in kept_indices.iter().enumerate() {
            let p = py[orig_idx][b];
            col.push(p);
            if valid_bin[r][b] {
                sum_py += p;
                cnt += 1;
            }
        }
        count_bin[b] = cnt;
        valid_total += cnt;
        psd[b] = if cnt > 0 {
            sum_py / cnt as f64
        } else {
            median_f64(&col)
        };
    }
    let mag_db: Vec<f64> = psd.iter().map(|&p| 10.0 * p.max(EPS).log10()).collect();

    let (coherence, tf_mag_db) = if let (Some(xs), Some(pxs)) = (&x_spec, &px) {
        let mut coh = vec![0.0_f64; n_bins];
        let mut tf_db = vec![0.0_f64; n_bins];
        for b in 0..n_bins {
            let mut g_xy = Complex::new(0.0, 0.0);
            let mut g_xx = 0.0_f64;
            let mut g_yy = 0.0_f64;
            let mut sum_px = 0.0_f64;
            let mut sum_py = 0.0_f64;
            for (r, &orig_idx) in kept_indices.iter().enumerate() {
                if valid_bin[r][b] {
                    g_xy += y_spec[orig_idx][b] * xs[orig_idx][b].conj();
                    g_xx += pxs[orig_idx][b] * win_energy;
                    g_yy += py[orig_idx][b] * win_energy;
                    sum_px += pxs[orig_idx][b];
                    sum_py += py[orig_idx][b];
                }
            }
            coh[b] = (g_xy.norm_sqr() / (g_xx * g_yy).max(EPS)).clamp(0.0, 1.0);
            tf_db[b] = 10.0 * (sum_py / sum_px.max(EPS)).max(EPS).log10();
        }
        (Some(coh), Some(tf_db))
    } else {
        (None, None)
    };

    let band_defs = [
        ("20-100Hz", 20.0, 100.0),
        ("100-500Hz", 100.0, 500.0),
        ("500-20000Hz", 500.0, 20000.0),
    ];
    let mut band_snr_db = [
        ("20-100Hz".to_string(), 0.0),
        ("100-500Hz".to_string(), 0.0),
        ("500-20000Hz".to_string(), 0.0),
    ];
    for (bi, (name, flo, fhi)) in band_defs.iter().enumerate() {
        let mut stds = Vec::new();
        let mut cnts = Vec::new();
        for (b, &f) in freqs.iter().enumerate() {
            if f >= *flo && f <= *fhi {
                let mean = sub_log.iter().map(|row| row[b]).sum::<f64>() / n_kept as f64;
                let var = sub_log
                    .iter()
                    .map(|row| (row[b] - mean) * (row[b] - mean))
                    .sum::<f64>()
                    / n_kept as f64;
                stds.push(var.sqrt());
                cnts.push(count_bin[b] as f64);
            }
        }
        let snr = if !stds.is_empty() {
            let b_std = median_f64(&stds);
            let n_eff = median_f64(&cnts).max(1.0);
            (20.0 * n_eff.sqrt().log10() + 15.0 - b_std).max(0.0)
        } else {
            0.0
        };
        band_snr_db[bi] = ((*name).to_string(), snr);
    }

    let valid_bin_fraction = valid_total as f64 / (n_kept * n_bins).max(1) as f64;
    LuckyMmmResult {
        freqs,
        psd,
        mag_db,
        coherence,
        tf_mag_db,
        n_frames_total: n_frames,
        n_frames_kept: n_kept,
        quarantined_indices,
        frame_mask,
        valid_bin_fraction,
        band_snr_db,
    }
}

/// Convenience wrapper for continuous 1D streams (75% overlap framing).
pub fn lucky_mmm_stream(
    mic_stream: &[f64],
    ref_stream: Option<&[f64]>,
    fs: u32,
    nfft: usize,
    sigma: f64,
) -> LuckyMmmResult {
    let hop = (nfft / 4).max(1);
    let mic_frames = frame_1d(mic_stream, nfft, hop);
    let ref_frames = ref_stream.map(|rs| frame_1d(rs, nfft, hop));
    lucky_mmm_spectrum(&mic_frames, ref_frames.as_deref(), fs, nfft, sigma)
}

/// Diagnostic result of a single capture-quality gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityStage {
    pub name: String,
    pub passed: bool,
    pub metric: f64,
    pub threshold: f64,
    pub reason: String,
}

/// Result of the 5-stage corrupted-capture rejection check (Spec 0001 §2.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptureQualityReport {
    pub ok: bool,
    pub rejected_stages: Vec<String>,
    pub warnings: Vec<String>,
    pub stages: Vec<QualityStage>,
    pub snr_db: f64,
    pub peak_abs: f64,
    pub drift_ppm: f64,
}

/// Longest consecutive run of elements satisfying `pred`.
fn max_consecutive_run<F: Fn(f64) -> bool>(x: &[f64], pred: F) -> usize {
    let mut best = 0_usize;
    let mut cur = 0_usize;
    for &v in x {
        if pred(v) {
            cur += 1;
            if cur > best {
                best = cur;
            }
        } else {
            cur = 0;
        }
    }
    best
}

/// Run the 5-stage corrupted-capture rejection checks from Spec 0001 §2.4:
/// 1. `hard_clip`
/// 2. `transient_burst`
/// 3. `dropout`
/// 4. `low_snr`
/// 5. `excessive_drift`
pub fn check_capture_quality(
    y: &[f64],
    ess: &[f64],
    fs: u32,
    drift_ppm: f64,
) -> CaptureQualityReport {
    assert!(fs > 0, "fs must be positive");
    assert!(!y.is_empty() && !ess.is_empty(), "y and ess must be non-empty");

    // Locate active sweep region via FFT cross-correlation.
    let nfft = next_pow2(y.len() + ess.len() - 1);
    let sy = rfft_f64(y, nfft);
    let se = rfft_f64(ess, nfft);
    let prod: Vec<_> = sy.iter().zip(se.iter()).map(|(a, b)| a * b.conj()).collect();
    let xcorr = irfft_f64(&prod, nfft);
    let max_start = y.len().saturating_sub(ess.len()).saturating_add(1).max(1);
    let ess_start = argmax_abs(&xcorr[..max_start.min(xcorr.len())]);
    let ess_end = (ess_start + ess.len()).min(y.len());
    let y_active = &y[ess_start..ess_end];

    let mut stages = Vec::with_capacity(5);
    let mut rejected = Vec::new();
    let mut warnings = Vec::new();

    // Stage 1: Hard rail clipping.
    let peak_abs = y.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let max_consec_rail = max_consecutive_run(y, |v| v.abs() >= 0.998);
    let clip_pass = peak_abs < 0.999 && max_consec_rail < 3;
    stages.push(QualityStage {
        name: "hard_clip".to_string(),
        passed: clip_pass,
        metric: peak_abs,
        threshold: 0.999,
        reason: if clip_pass {
            String::new()
        } else {
            format!("Clipped (peak={peak_abs:.4}, consec={max_consec_rail})")
        },
    });
    if !clip_pass {
        rejected.push("hard_clip".to_string());
    }

    // Stage 2: Pre-deconv transient burst (20 ms frame RMS spike & excess kurtosis).
    let win_len = ((0.020 * fs as f64).round() as usize).max(16);
    let hop_len = (win_len / 2).max(8);
    let frames = frame_1d(y_active, win_len, hop_len);
    let frame_rms: Vec<f64> = frames
        .iter()
        .map(|f| (f.iter().map(|v| v * v).sum::<f64>() / f.len() as f64).sqrt())
        .collect();

    let (inner_rms, inner_frames) = if frame_rms.len() > 6 {
        (&frame_rms[2..frame_rms.len() - 2], &frames[2..frames.len() - 2])
    } else {
        (&frame_rms[..], &frames[..])
    };
    let med_rms = median_f64(inner_rms).max(EPS);
    let max_rms = inner_rms.iter().copied().fold(0.0_f64, f64::max);
    let mut max_spike_db = 20.0 * (max_rms / med_rms).max(EPS).log10();
    let max_kurt = inner_frames
        .iter()
        .map(|f| excess_kurtosis_unbiased(f))
        .fold(f64::NEG_INFINITY, f64::max);

    let mut pre_kurt = -3.0_f64;
    if ess_start >= win_len * 2 {
        let pre_frames = frame_1d(&y[..ess_start], win_len, hop_len);
        for pf in &pre_frames {
            let prms = (pf.iter().map(|v| v * v).sum::<f64>() / pf.len() as f64).sqrt();
            let pspike = 20.0 * (prms / med_rms).max(EPS).log10();
            if pspike > max_spike_db {
                max_spike_db = pspike;
            }
            if prms > 1e-6 {
                let k = excess_kurtosis_unbiased(pf);
                if k > pre_kurt {
                    pre_kurt = k;
                }
            }
        }
    }
    let worst_kurt = max_kurt.max(pre_kurt);
    let burst_pass = max_spike_db <= 12.0 && max_kurt <= 10.0 && pre_kurt <= 10.0;
    stages.push(QualityStage {
        name: "transient_burst".to_string(),
        passed: burst_pass,
        metric: max_spike_db,
        threshold: 12.0,
        reason: if burst_pass {
            String::new()
        } else {
            format!("Transient burst (spike={max_spike_db:.1} dB, kurt={worst_kurt:.1})")
        },
    });
    if !burst_pass {
        rejected.push("transient_burst".to_string());
    }

    // Stage 3: Buffer xrun / dropout inside active sweep body (trim fades).
    let trim = ((0.05 * fs as f64) as usize).min(y_active.len() / 10);
    let body = if y_active.len() > 2 * trim + 64 {
        &y_active[trim..y_active.len() - trim]
    } else {
        y_active
    };
    let max_zero_run = max_consecutive_run(body, |v| v.abs() < 1e-4);
    let dropout_thresh = ((0.0005 * fs as f64).round() as usize).max(24);
    let dropout_pass = max_zero_run < dropout_thresh;
    stages.push(QualityStage {
        name: "dropout".to_string(),
        passed: dropout_pass,
        metric: max_zero_run as f64,
        threshold: dropout_thresh as f64,
        reason: if dropout_pass {
            String::new()
        } else {
            format!("Dropout gap of {max_zero_run} samples")
        },
    });
    if !dropout_pass {
        rejected.push("dropout".to_string());
    }

    // Stage 4: Broadband SNR floor (pre-deconv domain).
    let sig_power = y_active.iter().map(|v| v * v).sum::<f64>() / y_active.len() as f64;
    let mut quiet = Vec::new();
    if ess_start >= (0.1 * fs as f64) as usize {
        quiet.extend_from_slice(&y[..ess_start]);
    }
    if y.len() - ess_end >= (0.3 * fs as f64) as usize {
        let half_tail = ess_end + (y.len() - ess_end) / 2;
        if y.len() - half_tail >= win_len {
            quiet.extend_from_slice(&y[half_tail..]);
        }
    }

    let noise_power = if !quiet.is_empty() {
        let q_frames = frame_1d(&quiet, win_len, hop_len);
        let q_pow: Vec<f64> = q_frames
            .iter()
            .map(|f| f.iter().map(|v| v * v).sum::<f64>() / f.len() as f64)
            .collect();
        percentile_f64(&q_pow, 25.0)
    } else if y_active.len() == ess.len() {
        let denom: f64 = ess.iter().map(|v| v * v).sum();
        if denom > EPS {
            let alpha: f64 = y_active
                .iter()
                .zip(ess.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
                / denom;
            y_active
                .iter()
                .zip(ess.iter())
                .map(|(a, b)| {
                    let r = a - alpha * b;
                    r * r
                })
                .sum::<f64>()
                / y_active.len() as f64
        } else {
            let p5: Vec<f64> = frame_rms.iter().map(|r| r * r).collect();
            percentile_f64(&p5, 5.0) * 0.01
        }
    } else {
        let p5: Vec<f64> = frame_rms.iter().map(|r| r * r).collect();
        percentile_f64(&p5, 5.0) * 0.01
    };

    let snr_db = if noise_power <= EPS {
        120.0
    } else {
        let snr_lin = if noise_power < sig_power {
            (sig_power / noise_power - 1.0).max(EPS)
        } else {
            sig_power / noise_power
        };
        (10.0 * snr_lin.max(EPS).log10()).min(120.0)
    };
    let snr_pass = snr_db >= 25.0;
    if snr_pass && snr_db < 35.0 {
        warnings.push("moderate_snr".to_string());
    }
    stages.push(QualityStage {
        name: "low_snr".to_string(),
        passed: snr_pass,
        metric: snr_db,
        threshold: 25.0,
        reason: if snr_pass {
            String::new()
        } else {
            format!("Low SNR ({snr_db:.1} dB < 25 dB)")
        },
    });
    if !snr_pass {
        rejected.push("low_snr".to_string());
    }

    // Stage 5: Excessive clock drift / movement glitch.
    let drift_pass = drift_ppm.abs() <= 1500.0;
    stages.push(QualityStage {
        name: "excessive_drift".to_string(),
        passed: drift_pass,
        metric: drift_ppm,
        threshold: 1500.0,
        reason: if drift_pass {
            String::new()
        } else {
            format!("Excessive clock drift ({drift_ppm:.1} ppm)")
        },
    });
    if !drift_pass {
        rejected.push("excessive_drift".to_string());
    }

    CaptureQualityReport {
        ok: rejected.is_empty(),
        rejected_stages: rejected,
        warnings,
        stages,
        snr_db,
        peak_abs,
        drift_ppm,
    }
}
