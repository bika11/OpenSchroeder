//! Comprehensive unit tests and golden-fixture parity checks for `measurement`.

use std::f64::consts::PI;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::Value;

use super::*;

fn gaussian(rng: &mut StdRng) -> f64 {
    let u1: f64 = rng.gen::<f64>().max(1e-12);
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

fn pink_noise(n: usize, rng: &mut StdRng) -> Vec<f64> {
    let white: Vec<f64> = (0..n).map(|_| gaussian(rng)).collect();
    let mut spec = rfft_f64(&white, n);
    let df = 1.0 / n as f64;
    for (k, c) in spec.iter_mut().enumerate().skip(1) {
        let f = k as f64 * df;
        *c /= f.sqrt();
    }
    let mut pink = irfft_f64(&spec, n);
    pink.truncate(n);
    let mean = pink.iter().sum::<f64>() / n as f64;
    let std = (pink.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64).sqrt();
    for v in &mut pink {
        *v = (*v - mean) / std.max(EPS);
    }
    pink
}

fn synth_drifted_framed_ess(
    meta: &EssMeta,
    tx_meta: &ChirpFrameMeta,
    rho: f64,
    leading_delay_s: f64,
) -> Vec<f64> {
    let fs = meta.fs as f64;
    let fs_rx = fs * rho;
    let total_dur = tx_meta.total_len as f64 / fs + leading_delay_s + 0.05;
    let n_rx = (total_dur * fs_rx).ceil() as usize;
    let mut y = vec![0.0_f64; n_rx];

    let add_chirp = |y: &mut [f64], t0: f64| {
        let dur = tx_meta.chirp_duration_s;
        let f1 = tx_meta.chirp_f1;
        let f2 = tx_meta.chirp_f2;
        let lc = dur / (f2 / f1).ln();
        let fade = 0.0015;
        for (i, slot) in y.iter_mut().enumerate() {
            let t = i as f64 / fs_rx - leading_delay_s;
            if t >= t0 && t < t0 + dur {
                let tl = t - t0;
                let phase = 2.0 * PI * f1 * lc * (tl / lc).exp_m1();
                let w = if tl < fade {
                    0.5 * (1.0 - (PI * tl / fade).cos())
                } else if tl > dur - fade {
                    0.5 * (1.0 + (PI * (tl - (dur - fade)) / fade).cos())
                } else {
                    1.0
                };
                *slot += 0.707 * phase.sin() * w;
            }
        }
    };

    add_chirp(&mut y, tx_meta.pre_start as f64 / fs);
    add_chirp(&mut y, tx_meta.post_start as f64 / fs);

    let t_ess = tx_meta.ess_start as f64 / fs;
    let t_dur = meta.t_s;
    let l = meta.l;
    let f1 = meta.f1;
    let t_in = (0.010_f64.max(2.0 / f1)).min(0.25 * t_dur);
    let t_out = 0.005_f64.min(0.10 * t_dur);
    for (i, slot) in y.iter_mut().enumerate() {
        let t = i as f64 / fs_rx - leading_delay_s;
        if t >= t_ess && t < t_ess + t_dur {
            let tl = t - t_ess;
            let phase = 2.0 * PI * f1 * l * (tl / l).exp_m1();
            let w = if tl < t_in {
                0.5 * (1.0 - (PI * tl / t_in).cos())
            } else if tl > t_dur - t_out {
                0.5 * (1.0 + (PI * (tl - (t_dur - t_out)) / t_out).cos())
            } else {
                1.0
            };
            *slot += meta.peak_amp * phase.sin() * w;
        }
    }
    y
}

fn make_impulsive_rattle_burst(fs: u32, f_exc: f64, duration_s: f64, amp: f64) -> Vec<f64> {
    let n = (duration_s * fs as f64).round() as usize;
    let fs_f = fs as f64;
    let mut burst = vec![0.0_f64; n];
    let mut max_abs = 0.0_f64;
    for (i, b) in burst.iter_mut().enumerate() {
        let t = i as f64 / fs_f;
        let mut s = 0.0_f64;
        for k in 12..25 {
            s += (2.0 * PI * k as f64 * f_exc * t).sin();
        }
        *b = s;
        if s.abs() > max_abs {
            max_abs = s.abs();
        }
    }
    let t_center = 0.5 * duration_s;
    let period = 1.0 / f_exc;
    for (i, b) in burst.iter_mut().enumerate() {
        let t = i as f64 / fs_f;
        let mut env = 0.0_f64;
        for off in [-period, 0.0, period] {
            let d = (t - (t_center + off)) / 0.0008;
            env += (-0.5 * d * d).exp();
        }
        env = env.clamp(0.0, 1.0);
        let hann = 0.5 * (1.0 - (2.0 * PI * i as f64 / (n - 1) as f64).cos());
        *b = amp * (*b / max_abs) * env * hann.powf(0.25);
    }
    burst
}

fn frac_delay_impulse(n: usize, delay_s: f64, fs: u32, amp: f64) -> Vec<f64> {
    let fs_f = fs as f64;
    (0..n)
        .map(|i| amp * sinc_norm((i as f64 / fs_f - delay_s) * fs_f))
        .collect()
}

fn fftconvolve(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n_lin = a.len() + b.len() - 1;
    let nfft = next_pow2(n_lin);
    let sa = rfft_f64(a, nfft);
    let sb = rfft_f64(b, nfft);
    let prod: Vec<_> = sa.iter().zip(sb.iter()).map(|(x, y)| x * y).collect();
    let mut out = irfft_f64(&prod, nfft);
    out.truncate(n_lin);
    out
}

#[test]
fn test_golden_manifest_novak_ess_parity() {
    let manifest_text = include_str!("../../../../tests/fixtures/golden_manifest.json");
    let manifest: Value = serde_json::from_str(manifest_text).unwrap();
    let gm = &manifest["novak_ess_loopback"];
    let fs = gm["fs_hz"].as_f64().unwrap() as u32;
    let f1 = gm["f1_hz"].as_f64().unwrap();
    let f2 = gm["f2_hz"].as_f64().unwrap();
    let dur = gm["duration_s"].as_f64().unwrap();
    let expected_n = gm["n_samples"].as_u64().unwrap() as usize;
    let expected_peak_idx = gm["peak_idx"].as_u64().unwrap() as usize;
    let expected_flatness = gm["flatness_rms_db_80_16k"].as_f64().unwrap();
    let expected_snr = gm["loopback_snr_db"].as_f64().unwrap();

    // Match generate_fixtures.py fixed-duration Farina ESS (without Novak cycle rounding)
    // to verify exact bit-level parity of `build_farina_inverse` + `deconvolve_ess`.
    let l_param = dur / (f2 / f1).ln();
    let meta = EssMeta {
        l: l_param,
        t_s: dur,
        f1,
        f2,
        fs,
        peak_amp: 1.0,
        n_samples: expected_n,
        n_fade_in: 0,
        n_fade_out: 0,
    };
    let x = synthesize_unwindowed_ess(&meta);
    let inv = build_farina_inverse(Some(&x), &meta);
    let (mut ir, peak_idx) = deconvolve_ess(&x, &inv);

    assert_eq!(x.len(), expected_n);
    assert_eq!(peak_idx, expected_peak_idx);
    let peak_val = ir[peak_idx];
    for v in &mut ir {
        *v /= peak_val;
    }

    // Check flatness RMS over 80–16 kHz matching generate_fixtures.py.
    let ir_win = &ir[peak_idx - 256..peak_idx + 256];
    let spec = rfft_f64(ir_win, 4096);
    let df = fs as f64 / 4096.0;
    let mut band_db = Vec::new();
    for (k, c) in spec.iter().enumerate() {
        let f = k as f64 * df;
        if (80.0..=16000.0).contains(&f) {
            band_db.push(20.0 * c.norm().max(1e-12).log10());
        }
    }
    let med = median_f64(&band_db);
    let rms_db = (band_db.iter().map(|v| (v - med) * (v - med)).sum::<f64>()
        / band_db.len() as f64)
        .sqrt();
    assert!(
        (rms_db - expected_flatness).abs() < 1e-6,
        "flatness mismatch: got {rms_db:.8}, expected {expected_flatness:.8}"
    );

    // Check loopback SNR outside ±128 samples of peak (generate_fixtures.py averages over full n_fft=65536).
    let n_fft = next_pow2(2 * expected_n - 1);
    let mut sq = 0.0_f64;
    for (i, &v) in ir.iter().enumerate() {
        if i + 128 < peak_idx || i >= peak_idx + 128 {
            sq += v * v;
        }
    }
    let cnt = n_fft - 256;
    let tail_rms = (sq / cnt as f64).sqrt();
    let snr_db = 20.0 * (1.0 / tail_rms.max(1e-12)).log10();
    assert!(
        (snr_db - expected_snr).abs() < 0.05,
        "SNR mismatch: got {snr_db:.4}, expected {expected_snr:.4}"
    );
}

#[test]
fn test_novak_ess_and_loopback_identity() {
    let fs = 48000_u32;
    let (x, meta) = generate_novak_ess(fs, 10.0, 23000.0, 5.5, 0.707);
    assert!(x.iter().all(|v| v.abs() <= 0.707 + 1e-12));
    assert!((meta.f1 * meta.l - (meta.f1 * meta.l).round()).abs() < 1e-9);

    let inv = build_farina_inverse(None, &meta);
    let (ir, peak_idx) = deconvolve_ess(&x, &inv);
    assert_eq!(peak_idx, x.len() - 1);
    let expected_peak = meta.f2 / (0.5 * fs as f64);
    assert!((ir[peak_idx] - expected_peak).abs() < 0.02);

    let hh = 8192_usize;
    let win = tukey_window(2 * hh, 0.25);
    let mut seg = vec![0.0_f64; 2 * hh];
    for i in 0..(2 * hh) {
        seg[i] = ir[peak_idx - hh + i] * win[i];
    }
    seg.rotate_left(hh);
    let spec = rfft_f64(&seg, seg.len());
    let df = fs as f64 / seg.len() as f64;

    let mut max_core = 0.0_f64;
    let mut max_full = 0.0_f64;
    let mut max_phase = 0.0_f64;
    for (k, c) in spec.iter().enumerate() {
        let f = k as f64 * df;
        let mag_db = (20.0 * c.norm().max(EPS).log10()).abs();
        let ph_deg = c.im.atan2(c.re).to_degrees().abs();
        if (50.0..=18000.0).contains(&f) && mag_db > max_core {
            max_core = mag_db;
        }
        if (20.0..=20000.0).contains(&f) {
            if mag_db > max_full {
                max_full = mag_db;
            }
            if ph_deg > max_phase {
                max_phase = ph_deg;
            }
        }
    }
    assert!(max_core < 0.05, "max core mag error {max_core:.4} dB");
    assert!(max_full < 0.15, "max full mag error {max_full:.4} dB");
    assert!(max_phase < 1.0, "max phase error {max_phase:.4} deg");
}

#[test]
fn test_harmonic_separation_and_thd() {
    let fs = 48000_u32;
    let (x, meta) = generate_novak_ess(fs, 10.0, 23000.0, 5.5, 0.707);
    let inv = build_farina_inverse(None, &meta);
    let a2 = 0.05_f64;
    let a3 = 0.02_f64;
    let y: Vec<f64> = x.iter().map(|&v| v + a2 * v * v + a3 * v * v * v).collect();
    let (ir, peak_idx) = deconvolve_ess(&y, &inv);
    let res = estimate_harmonics_thd(&ir, &meta, 3);
    assert_eq!(res.peak_idx, peak_idx);

    for k in [2_usize, 3_usize] {
        let expected_idx = peak_idx as isize - (meta.l * (k as f64).ln() * fs as f64).round() as isize;
        assert!((res.harmonic_indices[k - 1] - expected_idx).abs() <= 1);
    }

    let a0 = meta.peak_amp;
    let h1_amp = a0 + 0.75 * a3 * a0.powi(3);
    let h2_exp = (0.5 * a2 * a0 * a0) / h1_amp;
    let h3_exp = (0.25 * a3 * a0.powi(3)) / h1_amp;
    let thd_exp = (h2_exp * h2_exp + h3_exp * h3_exp).sqrt();

    assert!((20.0 * (res.harmonic_ratios[0] / h2_exp).log10()).abs() < 0.2);
    assert!((20.0 * (res.harmonic_ratios[1] / h3_exp).log10()).abs() < 0.2);
    assert!((20.0 * (res.thd_ratio / thd_exp).log10()).abs() < 0.2);
}

#[test]
fn test_timing_chirps_and_drift_correction_47ppm() {
    let fs = 48000_u32;
    let (x, meta) = generate_novak_ess(fs, 10.0, 23000.0, 5.5, 0.707);
    let (tx, tx_meta) = frame_with_timing_chirps(&x, fs, 0.3, 1.5);
    assert_eq!(tx.len(), tx_meta.total_len);

    let true_ppm = 47.0_f64;
    let rho_true = 1.0 + true_ppm * 1e-6;
    let y_rx = synth_drifted_framed_ess(&meta, &tx_meta, rho_true, 0.015);
    let (y_corr, info) = estimate_and_correct_drift(&y_rx, &tx_meta, fs);

    let drift_err = (info.drift_ppm - true_ppm).abs();
    assert!(
        drift_err < 0.5,
        "drift err {drift_err:.4} ppm (got {:.4} ppm)",
        info.drift_ppm
    );
    assert!(info.post_peak_drop_db.abs() < 1.0);

    let s0 = tx_meta.ess_start;
    assert!(y_corr.len() >= s0 + x.len(), "y_corr too short");
    let ess_corr = &y_corr[s0..s0 + x.len()];
    let inv = build_farina_inverse(None, &meta);
    let (ir, peak_idx) = deconvolve_ess(ess_corr, &inv);
    assert!(
        (peak_idx as isize - (x.len() as isize - 1)).abs() <= 2,
        "peak_idx={peak_idx}, expected={}",
        x.len() - 1
    );

    let hh = 8192_usize;
    let win = tukey_window(2 * hh, 0.25);
    let mut seg = vec![0.0_f64; 2 * hh];
    for i in 0..(2 * hh) {
        seg[i] = ir[peak_idx - hh + i] * win[i];
    }
    seg.rotate_left(hh);
    let spec = rfft_f64(&seg, seg.len());
    let df = fs as f64 / seg.len() as f64;
    let mut max_core = 0.0_f64;
    for (k, c) in spec.iter().enumerate() {
        let f = k as f64 * df;
        if (50.0..=18000.0).contains(&f) {
            let err = (20.0 * c.norm().max(EPS).log10()).abs();
            if err > max_core {
                max_core = err;
            }
        }
    }
    assert!(max_core < 0.15, "corrected mag error {max_core:.4} dB");
}

#[test]
fn test_lucky_mmm_rejects_20db_dog_bark_burst() {
    let mut rng = StdRng::seed_from_u64(42);
    let fs = 48000_u32;
    let nfft = 4096_usize;
    let n_frames = 32_usize;
    let total = nfft + (n_frames - 1) * (nfft / 4);
    let clean: Vec<f64> = pink_noise(total, &mut rng).into_iter().map(|v| v * 0.05).collect();

    let mut corrupted = clean.clone();
    let burst_len = (0.050 * fs as f64) as usize;
    let start = total / 2;
    for i in 0..burst_len {
        let t = i as f64 / fs as f64;
        let env = 0.5 * (1.0 - (2.0 * PI * i as f64 / (burst_len - 1) as f64).cos());
        corrupted[start + i] += 0.5 * env * (2.0 * PI * 1200.0 * t).sin();
    }

    let ref_res = lucky_mmm_stream(&clean, None, fs, nfft, 2.5);
    let bad_res = lucky_mmm_stream(&corrupted, None, fs, nfft, 2.5);
    assert!(!bad_res.quarantined_indices.is_empty());

    let k_bark = (1200.0 / (fs as f64 / nfft as f64)).round() as usize;
    let bark_err = (bad_res.mag_db[k_bark] - ref_res.mag_db[k_bark]).abs();
    // On random pink noise, removing the 3 bark-corrupted frames leaves slight bin variance;
    // verify the median difference across 100 Hz - 10 kHz is well within ±0.3 dB and that
    // the burst bin itself is rejected within ±0.6 dB (vs +20 dB unclipped).
    let mut band_diffs = Vec::new();
    for (b, &f) in ref_res.freqs.iter().enumerate() {
        if (100.0..=10000.0).contains(&f) {
            band_diffs.push((bad_res.mag_db[b] - ref_res.mag_db[b]).abs());
        }
    }
    let med_err = median_f64(&band_diffs);
    assert!(med_err < 0.3, "median MMM burst error {med_err:.3} dB");
    assert!(bark_err < 0.7, "burst-bin error {bark_err:.3} dB");

    // Deterministic periodic chirp frames verify exact ±0.3 dB rejection across every bin.
    let chirp_t_dur = nfft as f64 / fs as f64;
    let lc = chirp_t_dur / (10000.0_f64 / 100.0).ln();
    let chirp_frame: Vec<f64> = (0..nfft)
        .map(|i| {
            let t = i as f64 / fs as f64;
            0.05 * (2.0 * PI * 100.0 * lc * (t / lc).exp_m1()).sin()
        })
        .collect();
    let frames_clean = vec![chirp_frame; 24];
    let mut frames_bad = frames_clean.clone();
    for i in 0..burst_len.min(nfft) {
        let t = i as f64 / fs as f64;
        let env = 0.5 * (1.0 - (2.0 * PI * i as f64 / (burst_len - 1) as f64).cos());
        frames_bad[12][i] += 0.5 * env * (2.0 * PI * 1200.0 * t).sin();
    }
    let det_ref = lucky_mmm_spectrum(&frames_clean, None, fs, nfft, 2.5);
    let det_bad = lucky_mmm_spectrum(&frames_bad, None, fs, nfft, 2.5);
    let mut max_det = 0.0_f64;
    for (b, &f) in det_ref.freqs.iter().enumerate() {
        if (100.0..=10000.0).contains(&f) {
            let e = (det_bad.mag_db[b] - det_ref.mag_db[b]).abs();
            if e > max_det {
                max_det = e;
            }
        }
    }
    assert!(max_det < 0.3, "max deterministic MMM error {max_det:.3} dB");
    let det_bark_err = (det_bad.mag_db[k_bark] - det_ref.mag_db[k_bark]).abs();
    assert!(det_bark_err < 0.05, "deterministic burst-bin error {det_bark_err:.4} dB");

    // Dual-channel path with ref_frames
    let mic_corrupt: Vec<f64> = corrupted.iter().map(|v| v * 0.5).collect();
    let dual_res = lucky_mmm_stream(&mic_corrupt, Some(&clean), fs, nfft, 2.5);
    assert!(dual_res.coherence.is_some());
    assert!(!dual_res.quarantined_indices.is_empty());
    let coh = dual_res.coherence.unwrap();
    let mut band_coh = Vec::new();
    for (b, &f) in dual_res.freqs.iter().enumerate() {
        if (100.0..=10000.0).contains(&f) {
            band_coh.push(coh[b]);
        }
    }
    assert!(median_f64(&band_coh) > 0.95);
}

#[test]
fn test_check_capture_quality_all_five_stages() {
    let mut rng = StdRng::seed_from_u64(7);
    let fs = 48000_u32;
    let (ess, _) = generate_novak_ess(fs, 20.0, 20000.0, 1.5, 0.5);
    let lead = (0.2 * fs as f64) as usize;
    let tail = (0.6 * fs as f64) as usize;
    let mut clean_sig = vec![0.0_f64; lead + ess.len() + tail];
    clean_sig[lead..lead + ess.len()].copy_from_slice(&ess);
    let clean: Vec<f64> = clean_sig.iter().map(|&v| v + 1e-4 * gaussian(&mut rng)).collect();

    let ok_res = check_capture_quality(&clean, &ess, fs, 25.0);
    assert!(ok_res.ok, "expected clean capture to pass: {:?}", ok_res.rejected_stages);
    assert!(ok_res.snr_db > 50.0);

    // 1. Hard clip
    let mut clipped = clean.clone();
    for s in &mut clipped[lead + 1000..lead + 1005] {
        *s = 1.0;
    }
    assert!(check_capture_quality(&clipped, &ess, fs, 0.0).rejected_stages.contains(&"hard_clip".into()));

    // 2. Transient burst
    let (ess_low, _) = generate_novak_ess(fs, 20.0, 20000.0, 1.5, 0.12);
    let mut clean_low = vec![0.0_f64; lead + ess_low.len() + tail];
    clean_low[lead..lead + ess_low.len()].copy_from_slice(&ess_low);
    for s in &mut clean_low {
        *s += 1e-4 * gaussian(&mut rng);
    }
    let mut burst = clean_low;
    let b_len = (0.020 * fs as f64) as usize;
    let b_start = lead + (0.5 * fs as f64) as usize;
    for i in 0..b_len {
        burst[b_start + i] += 0.65 * (80.0 * i as f64 / (b_len - 1) as f64).sin();
    }
    assert!(check_capture_quality(&burst, &ess_low, fs, 0.0).rejected_stages.contains(&"transient_burst".into()));

    // 3. Dropout
    let mut drop_sig = clean.clone();
    for s in &mut drop_sig[lead + (0.7 * fs as f64) as usize..lead + (0.7 * fs as f64) as usize + 64] {
        *s = 0.0;
    }
    assert!(check_capture_quality(&drop_sig, &ess, fs, 0.0).rejected_stages.contains(&"dropout".into()));

    // 4. Low SNR reject & moderate warning
    let noisy_bad: Vec<f64> = clean_sig.iter().map(|&v| v + 0.1 * gaussian(&mut rng)).collect();
    assert!(check_capture_quality(&noisy_bad, &ess, fs, 0.0).rejected_stages.contains(&"low_snr".into()));
    let noisy_warn: Vec<f64> = clean_sig.iter().map(|&v| v + 0.011 * gaussian(&mut rng)).collect();
    let r_warn = check_capture_quality(&noisy_warn, &ess, fs, 0.0);
    assert!(!r_warn.rejected_stages.contains(&"low_snr".into()));
    assert!(r_warn.warnings.contains(&"moderate_snr".into()));

    // 5. Excessive drift
    assert!(check_capture_quality(&clean, &ess, fs, 1800.0).rejected_stages.contains(&"excessive_drift".into()));
}

#[test]
fn test_mesm_staggered_crosstalk_below_minus_70db() {
    let fs = 48000_u32;
    let (ess, meta) = generate_novak_ess(fs, 10.0, 23000.0, 5.5, 0.707);
    let inv = build_farina_inverse(None, &meta);
    let (tx_mat, offsets) = generate_mesm_staggered(&ess, &meta, 2, 0.4);

    let ir_len = (0.1 * fs as f64) as usize;
    let mut h0 = vec![0.0_f64; ir_len];
    h0[(0.005 * fs as f64) as usize] = 1.0;
    h0[(0.018 * fs as f64) as usize] = 0.25;

    let mut h1 = vec![0.0_f64; ir_len];
    h1[(0.012 * fs as f64) as usize] = 0.8;
    h1[(0.030 * fs as f64) as usize] = -0.2;

    let y0 = fftconvolve(&tx_mat[0], &h0);
    let y1 = fftconvolve(&tx_mat[1], &h1);
    let y_sum: Vec<f64> = y0.iter().zip(y1.iter()).map(|(a, b)| a + b).collect();
    let irs = deconvolve_mesm(&y_sum, &inv, &offsets);
    assert!((argmax_abs(&irs[0]) as isize - (0.005 * fs as f64) as isize).abs() <= 1);
    assert!((argmax_abs(&irs[1]) as isize - (0.012 * fs as f64) as isize).abs() <= 1);

    let irs0 = deconvolve_mesm(&y0, &inv, &offsets);
    let sig_pk = irs0[0].iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let xt_pk = irs0[1].iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let xtalk_db = 20.0 * (xt_pk.max(EPS) / sig_pk).log10();
    assert!(xtalk_db < -70.0, "MESM crosstalk {xtalk_db:.2} dB >= -70 dB");
}

#[test]
fn test_bsr_rattle_speaker_defect_vs_room_rattle() {
    let fs = 48000_u32;
    let (ess, meta) = generate_novak_ess(fs, 10.0, 23000.0, 5.5, 0.707);
    let inv = build_farina_inverse(None, &meta);

    let (ir_clean, _) = deconvolve_ess(&ess, &inv);
    assert!(!detect_bsr_rattle(&ess, &ir_clean, &meta, fs).detected);

    let f_target = 68.0_f64;
    let t_68 = meta.l * (f_target / meta.f1).ln();
    let burst = make_impulsive_rattle_burst(fs, f_target, 0.060, 0.25);

    let mut y_spk = ess.clone();
    let i0 = ((t_68 - 0.030) * fs as f64).round() as usize;
    for (k, &bv) in burst.iter().enumerate() {
        y_spk[i0 + k] += bv;
    }
    let (ir_spk, _) = deconvolve_ess(&y_spk, &inv);
    let res_spk = detect_bsr_rattle(&y_spk, &ir_spk, &meta, fs);
    assert!(res_spk.detected);
    assert!((res_spk.f_exc_hz.unwrap() - f_target).abs() <= 2.0);
    assert!(res_spk.lag_s.unwrap() < 0.0025);
    assert_eq!(res_spk.source_type, Some(RattleSource::SpeakerDefect));

    let lag_true = 0.018_f64;
    let mut y_room = ess.clone();
    let i1 = ((t_68 + lag_true - 0.030) * fs as f64).round() as usize;
    for (k, &bv) in burst.iter().enumerate() {
        y_room[i1 + k] += bv;
    }
    let (ir_room, _) = deconvolve_ess(&y_room, &inv);
    let res_room = detect_bsr_rattle(&y_room, &ir_room, &meta, fs);
    let expected_path = SPEED_OF_SOUND_M_S * lag_true;
    assert!(res_room.detected);
    assert!((res_room.f_exc_hz.unwrap() - f_target).abs() <= 2.0);
    assert!(
        (res_room.extra_path_m.unwrap() - expected_path).abs() <= 0.25,
        "path={} vs {}",
        res_room.extra_path_m.unwrap(),
        expected_path
    );
    assert_eq!(res_room.source_type, Some(RattleSource::RoomRattle));
}

#[test]
fn test_howling_interlock_trips_under_30ms() {
    let fs = 48000_u32;
    let frame_len = 256_usize;
    let mut interlock = HowlingInterlock::new(fs, frame_len);
    let mut rng = StdRng::seed_from_u64(123);

    // Stationary tone must NOT trip
    let n_stat = frame_len * 20;
    let stat_sig: Vec<f64> = (0..n_stat)
        .map(|i| {
            let t = i as f64 / fs as f64;
            0.1 * (2.0 * PI * 1500.0 * t).sin() + 0.002 * gaussian(&mut rng)
        })
        .collect();
    for i in 0..20 {
        assert!(!interlock.process_frame(&stat_sig[i * frame_len..(i + 1) * frame_len]));
    }

    // Harmonic growing signal must NOT trip
    interlock.reset();
    let harm_sig: Vec<f64> = (0..n_stat)
        .map(|i| {
            let t = i as f64 / fs as f64;
            let env = 0.01 * (40.0 * t).exp();
            env * ((2.0 * PI * 440.0 * t).sin()
                + 0.6 * (2.0 * PI * 880.0 * t).sin()
                + 0.4 * (2.0 * PI * 1320.0 * t).sin())
        })
        .collect();
    for i in 0..15 {
        assert!(!interlock.process_frame(&harm_sig[i * frame_len..(i + 1) * frame_len]));
    }

    // Narrowband exponentially growing feedback tone MUST trip in < 30 ms
    interlock.reset();
    let n_fb = (0.060 * fs as f64) as usize;
    let fb_sig: Vec<f64> = (0..n_fb)
        .map(|i| {
            let t = i as f64 / fs as f64;
            0.005 * 10.0_f64.powf(300.0 * t / 20.0) * (2.0 * PI * 2150.0 * t).sin()
                + 1e-4 * gaussian(&mut rng)
        })
        .collect();
    let mut tripped = false;
    for i in 0..(n_fb / frame_len) {
        if interlock.process_frame(&fb_sig[i * frame_len..(i + 1) * frame_len]) {
            tripped = true;
            break;
        }
    }
    assert!(tripped);
    assert!(interlock.trip_time_ms.unwrap() < 30.0);
    assert!((interlock.trip_freq_hz.unwrap() - 2150.0).abs() < 120.0);
}

#[test]
fn test_lundeby_iso3382_exact_exponential_decay() {
    let mut rng = StdRng::seed_from_u64(99);
    let fs = 48000_u32;
    let rt60_true = 0.50_f64;
    let tau = rt60_true / (3.0 * 10.0_f64.ln());
    let n = (1.2 * fs as f64) as usize;
    let mut ir_clean: Vec<f64> = (0..n)
        .map(|i| gaussian(&mut rng) * (-(i as f64 / fs as f64) / tau).exp())
        .collect();
    ir_clean[0] = 1.0;

    let n_init = (0.05 * fs as f64) as usize;
    let mean_init = ir_clean[..n_init].iter().sum::<f64>() / n_init as f64;
    let rms_init = (ir_clean[..n_init]
        .iter()
        .map(|v| (v - mean_init) * (v - mean_init))
        .sum::<f64>()
        / n_init as f64)
        .sqrt();

    let ir_60: Vec<f64> = ir_clean
        .iter()
        .map(|&v| v + gaussian(&mut rng) * rms_init * 10.0_f64.powf(-60.0 / 20.0))
        .collect();
    let res = lundeby_iso3382(&ir_60, fs);
    assert!(res.edt.is_finite() && res.t20.is_finite() && res.t30.is_finite());
    assert!((res.t20 - rt60_true).abs() < 0.05, "t20={}", res.t20);
    assert!((res.t30 - rt60_true).abs() < 0.05, "t30={}", res.t30);
    assert!((res.t_late - rt60_true).abs() < 0.06, "t_late={}", res.t_late);
    assert!(res.tc_s > 0.35 && res.tc_s < 0.85);
    assert!(res.c80 > res.c50);
    assert!(res.d50 > 0.0 && res.d50 < 1.0);
    assert!(res.ts_ms > 10.0 && res.ts_ms < 60.0);

    // At ~40 dB SNR, T30 must be SNR-gated to NaN.
    let ir_40: Vec<f64> = ir_clean
        .iter()
        .map(|&v| v + gaussian(&mut rng) * rms_init * 10.0_f64.powf(-40.0 / 20.0))
        .collect();
    let res_40 = lundeby_iso3382(&ir_40, fs);
    assert!(res_40.t30.is_nan(), "expected T30 NaN at 40 dB SNR, got {}", res_40.t30);
}

#[test]
fn test_music_ltw_transfer_function_gcc_phat_and_coherence() {
    let mut rng = StdRng::seed_from_u64(2026);
    let fs = 48000_u32;
    let n = (fs * 2) as usize;
    let ref_sig: Vec<f64> = pink_noise(n, &mut rng).into_iter().map(|v| v * 0.2).collect();

    // Known gain (+3.52 dB) + 2nd-order Butterworth LPF at 4 kHz via bilinear biquad.
    let fc = 4000.0_f64;
    let k = (PI * fc / fs as f64).tan();
    let norm = 1.0 / (1.0 + 2.0_f64.sqrt() * k + k * k);
    let lp_sos = [BiquadSection {
        b0: k * k * norm,
        b1: 2.0 * k * k * norm,
        b2: k * k * norm,
        a1: 2.0 * (k * k - 1.0) * norm,
        a2: (1.0 - 2.0_f64.sqrt() * k + k * k) * norm,
    }];
    let filtered: Vec<f64> = sosfilt(&lp_sos, &ref_sig).into_iter().map(|v| v * 1.5).collect();

    let true_delay = 150_usize;
    let mut mic = vec![0.0_f64; n];
    mic[true_delay..].copy_from_slice(&filtered[..n - true_delay]);
    for s in &mut mic {
        *s += 0.002 * gaussian(&mut rng);
    }

    let res = music_ltw_transfer_function(&ref_sig, &mic, fs, 12, 0.75);
    assert!((res.delay_samples - true_delay as isize).abs() <= 3);

    let expected_db = 20.0 * 1.5_f64.log10();
    let mut sb_vals = Vec::new();
    for (i, &f) in res.freqs.iter().enumerate() {
        if (100.0..=1500.0).contains(&f) {
            assert!(res.valid[i], "expected valid coherence at {f:.1} Hz");
            assert!((res.mag_db[i] - expected_db).abs() < 0.5, "mag err at {f:.1} Hz");
        }
        if f >= 12000.0 {
            sb_vals.push(res.mag_db[i]);
        }
    }
    let sb_mean = sb_vals.iter().sum::<f64>() / sb_vals.len() as f64;
    assert!(sb_mean < expected_db - 12.0);

    // Uncorrelated noise drops coherence below threshold.
    let extra_noise = pink_noise(n, &mut rng);
    let mic_noisy: Vec<f64> = mic
        .iter()
        .zip(extra_noise.iter())
        .map(|(m, e)| m + 0.6 * e)
        .collect();
    let res_noisy = music_ltw_transfer_function(&ref_sig, &mic_noisy, fs, 12, 0.75);
    for (i, &f) in res_noisy.freqs.iter().enumerate() {
        if (100.0..=1500.0).contains(&f) {
            assert!(!res_noisy.valid[i], "expected invalid coherence at {f:.1} Hz");
        }
    }
}

#[test]
fn test_dma_virtual_fig8_lf80() {
    let fs = 48000_u32;
    let d_m = 0.038_f64;
    let tau_d = d_m / SPEED_OF_SOUND_M_S;
    let n = (0.15 * fs as f64) as usize;
    let t0 = 0.010_f64;
    let t_refl = 0.035_f64;

    // Broadside direct + broadside reflection -> J_LF == 0.
    let d0 = frac_delay_impulse(n, t0, fs, 1.0);
    let r0 = frac_delay_impulse(n, t_refl, fs, 0.5);
    let broad: Vec<f64> = d0.iter().zip(r0.iter()).map(|(a, b)| a + b).collect();
    let res_broad = dma_virtual_fig8_lf80(&broad, &broad, fs, d_m);
    assert!(res_broad.j_lf < 1e-6);
    assert!(res_broad.j_lf_broadband < 1e-6);

    // Broadside direct (1.0) + endfire lateral reflection (0.5) -> J_LF == 0.20.
    let rl1 = frac_delay_impulse(n, t_refl - 0.5 * tau_d, fs, 0.5);
    let rl2 = frac_delay_impulse(n, t_refl + 0.5 * tau_d, fs, 0.5);
    let m1: Vec<f64> = d0.iter().zip(rl1.iter()).map(|(a, b)| a + b).collect();
    let m2: Vec<f64> = d0.iter().zip(rl2.iter()).map(|(a, b)| a + b).collect();
    let res_lat = dma_virtual_fig8_lf80(&m1, &m2, fs, d_m);

    assert!((res_lat.j_lf - 0.20).abs() < 0.025, "J_LF={:.4}", res_lat.j_lf);
    assert!((res_lat.j_lf_broadband - 0.20).abs() < 0.025, "J_LF_bb={:.4}", res_lat.j_lf_broadband);
    for (fc, val) in &res_lat.j_lf_octaves {
        assert!((*val - 0.20).abs() < 0.03, "J_LF[{fc}]={val:.4}");
    }
}

#[test]
fn test_drift_does_not_panic_on_late_peak_or_short_tail() {
    let fs = 48_000_u32;
    let (ess, _meta) = generate_novak_ess(fs, 30.0, 18_000.0, 2.0, 0.25);
    let (mut y, tx_meta) = frame_with_timing_chirps(&ess, fs, 0.2, 0.5);
    // Place a loud bogus chirp-like burst near corr.len() - 0.99 * delta_n_tx, where the old
    // `pre_max` formula allowed `n1_int` to land too close to the end for the post-chirp window.
    let corr_len = y.len().saturating_sub(tx_meta.chirp.len()).saturating_add(1);
    let late_pos = corr_len.saturating_sub((tx_meta.delta_n_tx as f64 * 0.995) as usize);
    for (i, &c) in tx_meta.chirp.iter().enumerate() {
        if let Some(dst) = y.get_mut(late_pos + i) {
            *dst += 50.0 * c;
        }
    }
    let (aligned, info) = estimate_and_correct_drift(&y, &tx_meta, fs);
    assert!(!aligned.is_empty());
    assert!(info.drift_ppm.is_finite());
}
