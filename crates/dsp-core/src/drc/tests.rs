use super::*;
use crate::drc::analysis::next_pow2;
use crate::types::BiquadKind;
use rustfft::{num_complex::Complex64, FftPlanner};
use serde_json::Value;
use std::f64::consts::PI;

fn load_golden() -> Value {
    let manifest = include_str!("../../../../tests/fixtures/golden_manifest.json");
    serde_json::from_str(manifest).expect("valid golden_manifest.json")
}

fn logspace(f_lo: f64, f_hi: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| f_lo * (f_hi / f_lo).powf(i as f64 / (n - 1) as f64))
        .collect()
}

#[test]
fn golden_biquad_20hz_96khz() {
    let g = load_golden();
    let sec = &g["biquad_20hz_96khz"];
    let f0 = sec["f0_hz"].as_f64().unwrap();
    let fs = sec["fs_hz"].as_f64().unwrap();
    let gain_db = sec["gain_db"].as_f64().unwrap();
    let q = sec["q"].as_f64().unwrap();
    let freqs: Vec<f64> = sec["freqs_hz"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let expected_mag: Vec<f64> = sec["mag_db_safe"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let expected_pk: Vec<f64> = sec["coeffs_pk"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let expected_lsc: Vec<f64> = sec["coeffs_lsc_80hz"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let expected_apf2: Vec<f64> = sec["coeffs_apf2_80hz"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();

    let pk = rbj_biquad_coeffs(BiquadKind::Peaking, f0, gain_db, q, fs).unwrap();
    assert!((pk.b0 - expected_pk[0]).abs() < 1e-12);
    assert!((pk.b1 - expected_pk[1]).abs() < 1e-12);
    assert!((pk.b2 - expected_pk[2]).abs() < 1e-12);
    assert!((pk.a1 - expected_pk[4]).abs() < 1e-12);
    assert!((pk.a2 - expected_pk[5]).abs() < 1e-12);

    let lsc = rbj_biquad_coeffs(BiquadKind::LowShelf, 80.0, 3.0, 0.707, fs).unwrap();
    assert!((lsc.b0 - expected_lsc[0]).abs() < 1e-12);
    assert!((lsc.a1 - expected_lsc[4]).abs() < 1e-12);

    let apf2 = rbj_biquad_coeffs(BiquadKind::AllPass2, 80.0, 0.0, 0.707, fs).unwrap();
    assert!((apf2.b0 - expected_apf2[0]).abs() < 1e-12);
    assert!((apf2.b2 - expected_apf2[2]).abs() < 1e-12);

    let mag_db = biquad_mag_db(&pk, &freqs, fs);
    for (got, exp) in mag_db.iter().zip(expected_mag.iter()) {
        assert!((got - exp).abs() < 0.02, "got {got} vs exp {exp}");
    }

    // All-pass magnitude is unity everywhere
    let apf_mag = biquad_mag_db(&apf2, &freqs, fs);
    for &m in &apf_mag {
        assert!(m.abs() < 1e-6, "APF2 mag deviated: {m} dB");
    }
    let apf1 = rbj_biquad_coeffs(BiquadKind::AllPass1, 80.0, 0.0, 0.707, fs).unwrap();
    for &m in &biquad_mag_db(&apf1, &freqs, fs) {
        assert!(m.abs() < 1e-6, "APF1 mag deviated: {m} dB");
    }
    let hsc = rbj_biquad_coeffs(BiquadKind::HighShelf, 4000.0, 3.0, 0.707, fs).unwrap();
    let hsc_mag = biquad_mag_db(&hsc, &[20.0, 20000.0], fs);
    assert!(hsc_mag[0].abs() < 0.05);
    assert!((hsc_mag[1] - 3.0).abs() < 0.1);
}

#[test]
fn golden_erb_fazenda_iso226() {
    let g = load_golden();
    let drc = &g["drc_reference_values"];

    let erb_f = drc["erb_cam_freqs_hz"].as_array().unwrap();
    let erb_exp = drc["erb_cam"].as_array().unwrap();
    for (f, e) in erb_f.iter().zip(erb_exp.iter()) {
        let got = erb_cam(f.as_f64().unwrap());
        assert!((got - e.as_f64().unwrap()).abs() < 1e-9);
        assert!((cam_to_hz(got) - f.as_f64().unwrap()).abs() < 1e-6);
    }

    let faz_f = drc["fazenda_freqs_hz"].as_array().unwrap();
    let faz_exp = drc["fazenda_decay_limit_s"].as_array().unwrap();
    for (f, e) in faz_f.iter().zip(faz_exp.iter()) {
        let got = fazenda_decay_limit(f.as_f64().unwrap());
        assert!((got - e.as_f64().unwrap()).abs() < 1e-9);
    }

    let iso_f: Vec<f64> = drc["iso226_2023_freqs_hz"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let iso_exp: Vec<f64> = drc["iso226_2023_delta_60_vs_80_db"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let iso_got = iso226_2023_loudness_delta(&iso_f, 60.0, 80.0);
    for (got, exp) in iso_got.iter().zip(iso_exp.iter()) {
        assert!((got - exp).abs() < 1e-9, "got {got} vs exp {exp}");
    }
}

#[test]
fn golden_cepstral_nmp_zero_and_boost_guard() {
    let g = load_golden();
    let sec = &g["cepstral_nmp_zero"];
    let f0 = sec["f0_hz"].as_f64().unwrap();
    let fs = sec["fs_hz"].as_f64().unwrap();
    let r = sec["zero_radius"].as_f64().unwrap();
    let n_fft = sec["n_fft"].as_u64().unwrap() as usize;

    // Synthetic mixed-phase FIR with NMP zero pair at z = r * exp(±j w0)
    let w0 = 2.0 * PI * f0 / fs;
    let ir = vec![1.0, -2.0 * r * w0.cos(), r * r];

    let (h_min, h_ex) = cepstrum_min_phase_split(&ir, Some(n_fft)).unwrap();
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let mut h_true: Vec<Complex64> = ir
        .iter()
        .map(|&v| Complex64::new(v, 0.0))
        .chain(std::iter::repeat_n(Complex64::new(0.0, 0.0), n_fft - ir.len()))
        .collect();
    fft.process(&mut h_true);

    let mut max_err_db = 0.0_f64;
    for k in 0..n_fft {
        let m_true = 20.0 * h_true[k].norm().max(1e-12).log10();
        let m_min = 20.0 * h_min[k].norm().max(1e-12).log10();
        let err = (m_true - m_min).abs();
        if err > max_err_db {
            max_err_db = err;
        }
        // Check H_min * H_ex == H_true
        let rec = h_min[k] * h_ex[k];
        assert!((rec - h_true[k]).norm() < 1e-9);
    }
    assert!(
        max_err_db < 1e-4,
        "cepstral roundtrip error {max_err_db} dB >= 1e-4 dB"
    );

    // Evaluate NMP mask on positive frequency bins
    let half = n_fft / 2;
    let freqs: Vec<f64> = (1..half).map(|k| k as f64 * fs / n_fft as f64).collect();
    let hc: Vec<Complex64> = h_true[1..half].to_vec();
    let hm: Vec<Complex64> = h_min[1..half].to_vec();
    let mask = nmp_null_mask(&freqs, &hc, &hm, None).unwrap();

    let idx_f0 = freqs
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| ((**a - f0).abs()).partial_cmp(&((**b - f0).abs())).unwrap())
        .unwrap()
        .0;
    let idx_2k5 = freqs
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            ((**a - 2500.0).abs())
                .partial_cmp(&((**b - 2500.0).abs()))
                .unwrap()
        })
        .unwrap()
        .0;
    assert!(
        mask[idx_f0] < 0.35,
        "NMP mask should suppress boost at f0, got {}",
        mask[idx_f0]
    );
    assert!(
        mask[idx_2k5] > 0.7,
        "NMP mask should allow boost away from null, got {}",
        mask[idx_2k5]
    );

    // Verify PEQ respects boost limit <= 0.5 dB at f0
    let mag_db: Vec<f64> = hc.iter().map(|c| 20.0 * c.norm().max(1e-12).log10()).collect();
    let target_db = vec![0.0; freqs.len()];
    let blim: Vec<f64> = mask.iter().map(|&m| 3.0 * m).collect();
    let bands = fit_peq_biquads(&freqs, &mag_db, &target_db, &blim, 6, fs).unwrap();
    let mut eq_at_f0 = 0.0;
    for b in &bands {
        let c = rbj_biquad_coeffs(b.kind, b.freq_hz, b.gain_db, b.q, fs).unwrap();
        eq_at_f0 += biquad_mag_db(&c, &[f0], fs)[0];
    }
    assert!(
        eq_at_f0 <= 0.5,
        "PEQ boost at NMP null f0 exceeded 0.5 dB: {eq_at_f0}"
    );
}

#[test]
fn spatial_rms_room_knowledge_fdw_roex_waterfill_anchor() {
    let m1 = [1.0, 2.0, 3.0];
    let m2 = [1.0, 0.0, 1.0];
    let avg = spatial_rms_average(&[&m1, &m2], None).unwrap();
    assert!((avg[0] - 1.0).abs() < 1e-12);
    assert!((avg[1] - 2.0_f64.sqrt()).abs() < 1e-12);
    assert!((avg[2] - 5.0_f64.sqrt()).abs() < 1e-12);

    let pct_same = room_knowledge_pct(&[&m1, &m1], None, 0.3).unwrap();
    assert!((pct_same - 100.0).abs() < 1e-9);
    let m_shifted: Vec<f64> = m1.iter().map(|v| v * 10.0_f64.powf(0.3 / 20.0)).collect();
    let pct_target = room_knowledge_pct(&[&m1, &m_shifted], None, 0.3).unwrap();
    assert!((pct_target - 90.0).abs() < 1e-6);

    // Pure impulse at peak_idx yields 1 + 0j in FDW
    let mut ir = vec![0.0; 2048];
    ir[512] = 1.0;
    let freqs = logspace(40.0, 12000.0, 24);
    let fdw = fdw_response(&ir, 512, 48000.0, &freqs, 15.0, 0.25).unwrap();
    for c in fdw {
        assert!((c - Complex64::new(1.0, 0.0)).norm() < 1e-12);
    }

    // Flat spectrum through RoEx remains flat
    let f_roex = logspace(30.0, 15000.0, 128);
    let flat_p = vec![2.5; f_roex.len()];
    let (_cam, exc) = roex_excitation_pattern(&f_roex, &flat_p, 60.0, 0.25).unwrap();
    for &e in &exc {
        assert!((e - 2.5).abs() < 1e-9);
    }

    // Water-filling suppresses sub-resonance & deep nulls while conserving budget
    let f_wf = [20.0, 40.0, 80.0, 160.0, 500.0];
    let h_wf = [1.0, 0.05, 1.0, 1.0, 1.0];
    let alloc = water_filling_boost_budget(&f_wf, &h_wf, 50.0, 1.0).unwrap();
    assert!((alloc.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    assert!(alloc[0] < alloc[4]);
    assert_eq!(alloc[1], 0.0);

    // Anchor target curve returns valid offset and negative preamp
    let mag_db = vec![-2.0, 4.0, 1.0, -1.0, 0.0];
    let shape = vec![0.0; 5];
    let (_c, anchored, preamp) =
        anchor_target_curve(&f_wf, &mag_db, &shape, None, 4.0, 1.0).unwrap();
    assert_eq!(anchored.len(), 5);
    assert!(preamp <= -0.5);
}

#[test]
fn apf_crossover_and_mixed_phase_fir_and_vb_and_tpi() {
    let fs = 48000.0;
    let freqs = logspace(25.0, 200.0, 64);
    let target_apf = rbj_biquad_coeffs(BiquadKind::AllPass2, 85.0, 0.0, 0.9, fs).unwrap();
    let phi_apf = biquad_phase_rad(&target_apf, &freqs, fs);
    let phi_mb: Vec<f64> = phi_apf.iter().map(|&p| p + 0.1).collect();
    let phi_sub = vec![0.1; freqs.len()];
    let sol = optimize_apf_crossover(&freqs, &phi_mb, &phi_sub, 80.0, fs).unwrap();
    assert!(sol.coherence > 0.99, "expected high APF coherence, got {}", sol.coherence);

    // Mixed-phase FIR obeys pre-ringing <= -30 dB and max |C(e^jw)| <= 1.0
    let mut ir = vec![0.0; 512];
    ir[16] = 1.0;
    ir[17] = 0.35;
    ir[24] = -0.2;
    let fir_freqs = logspace(20.0, 20000.0, 128);
    let fir_target = vec![0.0; fir_freqs.len()];
    let fir = synthesize_mixed_phase_fir(&ir, &fir_target, &fir_freqs, fs, 4096, 30.0, 3.0, 1500.0)
        .unwrap();
    assert_eq!(fir.len(), 4096);
    assert!(fir.iter().all(|v| v.is_finite()));

    let n_p = (0.030 * fs).round() as usize;
    let guard = (0.003 * fs).round() as usize;
    let peak_amp = fir.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let pre_max = fir[..n_p - guard].iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let pre_db = 20.0 * (pre_max / peak_amp).max(1e-12).log10();
    assert!(pre_db <= -30.0, "pre-ringing {pre_db} dB exceeded -30 dB");

    let n_check = next_pow2(2 * fir.len());
    let mut planner = realfft::RealFftPlanner::<f64>::new();
    let rfft = planner.plan_fft_forward(n_check);
    let mut buf = vec![0.0; n_check];
    buf[..fir.len()].copy_from_slice(&fir);
    let mut spec = rfft.make_output_vec();
    rfft.process(&mut buf, &mut spec).unwrap();
    let max_spec = spec.iter().map(|c| c.norm()).fold(0.0_f64, f64::max);
    assert!(max_spec <= 1.0 + 1e-9, "FIR peak gain {max_spec} > 1.0");

    // Virtual bass generates finite signal with harmonic energy above fc
    let n = 4096;
    let x: Vec<f64> = (0..n).map(|i| (2.0 * PI * 40.0 * i as f64 / fs).sin()).collect();
    let y = virtual_bass_chebyshev(&x, fs, 60.0, 0.5).unwrap();
    assert_eq!(y.len(), n);
    assert!(y.iter().all(|v| v.is_finite()));
    let rms_y = (y.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
    assert!(rms_y > 0.05);

    // Transient punch guard: unit impulse has 0 dB delta, smeared filter has negative delta
    let delta_imp = transient_punch_delta_db(&[1.0], fs);
    assert!(delta_imp.abs() < 1e-6);
    let mut smear = vec![0.0; 512];
    for (i, v) in smear.iter_mut().enumerate() {
        *v = (-(i as f64) / 120.0).exp() * (2.0 * PI * 600.0 * i as f64 / fs).sin();
    }
    let delta_smear = transient_punch_delta_db(&smear, fs);
    assert!(delta_smear < -0.5, "expected ringing filter delta < -0.5 dB, got {delta_smear}");
}

#[test]
fn clarabel_minimax_fir_and_pareto_frontier() {
    let n_freqs = 48;
    let n_taps = 48;
    // Two slightly different room seats with gentle resonance
    let seat1: Vec<Complex64> = (0..n_freqs)
        .map(|k| {
            let w = PI * k as f64 / (n_freqs - 1) as f64;
            let bump = 0.4 * (-((w - 0.5) / 0.15).powi(2)).exp();
            Complex64::new(1.0 + bump, -0.1 * w.sin())
        })
        .collect();
    let seat2: Vec<Complex64> = (0..n_freqs)
        .map(|k| {
            let w = PI * k as f64 / (n_freqs - 1) as f64;
            let dip = -0.35 * (-((w - 0.5) / 0.18).powi(2)).exp();
            Complex64::new(1.0 + dip, 0.08 * w.sin())
        })
        .collect();
    let target = vec![1.0; n_freqs];

    let sol = solve_minimax_fir_clarabel(&[&seat1, &seat2], &target, n_taps, 3.0).unwrap();
    assert_eq!(sol.taps.len(), n_taps);
    assert!(sol.peak_gain_db <= 3.05, "boost exceeded ceiling: {}", sol.peak_gain_db);
    assert!(sol.minimax_err < 0.8, "unexpectedly large minimax err: {}", sol.minimax_err);
    assert!(sol.taps.iter().all(|v| v.is_finite()));

    let sweep = [0.0, 1.0, 2.0, 3.0, 4.5, 6.0];
    let frontier = compute_pareto_frontier(&[&seat1, &seat2], &target, n_taps, &sweep).unwrap();
    assert_eq!(frontier.points.len(), sweep.len());
    assert!(frontier.knee_index < sweep.len());
    // Higher boost ceiling must never worsen optimal minimax error
    assert!(
        frontier.points.last().unwrap().minimax_err
            <= frontier.points.first().unwrap().minimax_err + 1e-4
    );
}

#[test]
fn perceptual_drc_solver_trait() {
    let solver = PerceptualDrcSolver::default();
    let freqs = logspace(20.0, 20000.0, 128);
    let mag_db: Vec<f64> = freqs
        .iter()
        .map(|&f| 6.0 * (-((f.ln() - 80.0_f64.ln()) / 0.15).powi(2)).exp())
        .collect();
    let target_db = vec![0.0; freqs.len()];
    let corr = solver.solve(&freqs, &mag_db, &target_db, 48000, 10).unwrap();
    assert_eq!(corr.sample_rate, 48000);
    assert!(corr.preamp_db <= -0.5);
    assert!(!corr.channels[0].biquads.is_empty());
}
