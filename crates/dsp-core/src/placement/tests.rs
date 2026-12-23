use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rustfft::num_complex::Complex64;
use serde_json::Value;

use super::*;
use crate::traits::{PlacementOptimizer, RoomModel};
use crate::types::{RoomGeometry, SpeakerPose, Vec3};

fn load_golden() -> Value {
    let raw = include_str!("../../../../tests/fixtures/golden_manifest.json");
    serde_json::from_str(raw).expect("valid golden_manifest.json")
}

#[test]
fn golden_shoebox_modes_and_schroeder() {
    let g = load_golden();
    let sb = &g["shoebox_modes"];
    let dims = sb["dimensions_m"].as_array().unwrap();
    let room = RoomGeometry {
        lx: dims[0].as_f64().unwrap(),
        ly: dims[1].as_f64().unwrap(),
        lz: dims[2].as_f64().unwrap(),
        alphas: [0.15; 6],
        speed_of_sound: sb["c0_mps"].as_f64().unwrap(),
    };

    let rt60 = sb["rt60_s"].as_f64().unwrap();
    let expected_fs = sb["schroeder_hz"].as_f64().unwrap();
    let got_fs = room.schroeder_freq(rt60).unwrap();
    assert!(
        (got_fs - expected_fs).abs() < 1e-10,
        "schroeder mismatch: got {got_fs}, expected {expected_fs}"
    );

    let modes = room.eigenmodes(120.0, false);
    let expected_modes = sb["modes"].as_array().unwrap();
    assert!(modes.len() >= expected_modes.len());
    for (i, exp_m) in expected_modes.iter().enumerate() {
        let idx = exp_m["indices"].as_array().unwrap();
        assert_eq!(modes[i].nx, idx[0].as_u64().unwrap() as usize);
        assert_eq!(modes[i].ny, idx[1].as_u64().unwrap() as usize);
        assert_eq!(modes[i].nz, idx[2].as_u64().unwrap() as usize);
        assert_eq!(modes[i].kind.as_str(), exp_m["type"].as_str().unwrap());
        let exp_f = exp_m["freq_hz"].as_f64().unwrap();
        assert!(
            (modes[i].freq_hz - exp_f).abs() < 1e-10,
            "mode {i} freq mismatch: got {}, expected {exp_f}",
            modes[i].freq_hz
        );
    }
}

#[test]
fn golden_miki_helmholtz_and_qrd() {
    let g = load_golden();
    let mhq = &g["miki_helmholtz_qrd"];

    // Miki 1990 normal-incidence alpha
    let miki = &mhq["miki_1990"];
    let freqs: Vec<f64> = miki["freqs_hz"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let exp_alpha: Vec<f64> = miki["alpha_normal"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let thickness = miki["thickness_m"].as_f64().unwrap();
    let sigma = miki["sigma_pa_s_m2"].as_f64().unwrap();
    let res = miki_surface_impedance(&freqs, thickness, sigma, 0.0, 1.21, 343.2).unwrap();
    for (i, (&got, &exp)) in res.alpha.iter().zip(exp_alpha.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1e-3,
            "Miki alpha[{i}] mismatch at {} Hz: got {got}, expected {exp}",
            freqs[i]
        );
    }
    // Also verify default wrapper produces values in [0, 1] and improves LF with air gap.
    let no_gap = miki_porous_absorber(&[125.0], 0.1, 16_000.0, 0.0).unwrap()[0];
    let with_gap = miki_porous_absorber(&[125.0], 0.1, 16_000.0, 0.1).unwrap()[0];
    assert!(with_gap > no_gap, "air gap should boost 125 Hz absorption");

    // Helmholtz flanged circular port
    let hh = &mhq["helmholtz"];
    let r = hh["port_radius_m"].as_f64().unwrap();
    let l = hh["neck_length_m"].as_f64().unwrap();
    let v = hh["volume_m3"].as_f64().unwrap();
    let exp_f = hh["f_res_hz"].as_f64().unwrap();
    let got_f = helmholtz_port_freq(r, l, v, 343.2).unwrap();
    assert!(
        (got_f - exp_f).abs() < 1e-10,
        "helmholtz mismatch: got {got_f}, expected {exp_f}"
    );

    // QRD N=7 well depths
    let qg = &mhq["qrd_n7"];
    let prime = qg["prime"].as_u64().unwrap() as usize;
    let f_des = qg["design_freq_hz"].as_f64().unwrap();
    let exp_depths: Vec<f64> = qg["well_depths_m"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let qrd = qrd_diffuser(prime, f_des, 343.2).unwrap();
    assert_eq!(qrd.sequence, vec![0, 1, 4, 2, 2, 4, 1]);
    for (i, (&got, &exp)) in qrd.well_depths_m.iter().zip(exp_depths.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1e-12,
            "QRD well {i} mismatch: got {got}, expected {exp}"
        );
    }
}

#[test]
fn room_sim_sbir_cabin_gain_reciprocity_and_ism() {
    let room = RoomGeometry::default();
    let src = Vec3::new(1.1, 0.8, 0.9);
    let mic = Vec3::new(2.4, 3.6, 1.0);

    // Modal reciprocity: H(src, mic) == H(mic, src)
    let freqs: Vec<f64> = (20..=200).step_by(5).map(|f| f as f64).collect();
    let h_ab = room.modal_response(src, mic, &freqs, Some(0.02), 350.0).unwrap();
    let h_ba = room.modal_response(mic, src, &freqs, Some(0.02), 350.0).unwrap();
    for (a, b) in h_ab.iter().zip(h_ba.iter()) {
        assert!((a - b).norm() < 1e-12);
    }

    // 6-boundary SBIR mirror points lie strictly on their wall planes
    let notches = room.sbir_notches(src, mic);
    assert_eq!(notches.len(), 6);
    assert!((notches[0].mirror_point.x - 0.0).abs() < 1e-12);
    assert!((notches[1].mirror_point.x - room.lx).abs() < 1e-12);
    assert!((notches[2].mirror_point.y - 0.0).abs() < 1e-12);
    assert!((notches[3].mirror_point.y - room.ly).abs() < 1e-12);
    assert!((notches[4].mirror_point.z - 0.0).abs() < 1e-12);
    assert!((notches[5].mirror_point.z - room.lz).abs() < 1e-12);

    // Cabin pressure zone: exact +12.04 dB/oct slope for f_leak << f << f1, capped below f_leak.
    let car = RoomGeometry {
        lx: 1.5,
        ly: 2.2,
        lz: 1.2,
        alphas: [0.2; 6],
        speed_of_sound: 343.0,
    };
    let f1 = car.f1_hz();
    let f_leak = 1.0;
    let g_lo = car.cabin_pressure_zone(&[10.0, 20.0, 0.05, 500.0], f_leak).unwrap();
    let slope_db_per_oct = g_lo[0] - g_lo[1];
    assert!(
        (slope_db_per_oct - 12.0412).abs() < 0.05,
        "expected ~12.04 dB/oct, got {slope_db_per_oct}"
    );
    let cap_expected = 40.0 * (f1 / f_leak).log10();
    assert!((g_lo[2] - cap_expected).abs() < 0.05);
    assert!(g_lo[3].abs() < 0.05);

    // 3D ISM up to order 2
    let ism = ism_early_reflections(&room, src, mic, 2, 48_000, 0.15).unwrap();
    assert_eq!(ism.first_reflections.len(), 6);
    assert!(ism.reflections.iter().any(|r| r.order == 0));
    assert!(ism.reflections.iter().any(|r| r.order == 1));
    assert!(ism.reflections.iter().any(|r| r.order == 2));
    assert!(ism.itdg_ms > 0.0 && ism.itdg_ms.is_finite());

    let (peak_idx, _) = ism
        .ir
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap();
    let expected_idx = (ism.direct_delay_s * 48_000.0).round() as isize;
    assert!((peak_idx as isize - expected_idx).abs() <= 1);

    // DualBandRoomModel implements RoomModel trait
    let model = DualBandRoomModel::default();
    let speaker = SpeakerPose {
        channel: "L".into(),
        position: src,
        toe_in_deg: 15.0,
        model: None,
        f3_hz: Some(42.0),
    };
    let band_freqs = [40.0, 80.0, 160.0, 320.0, 1000.0, 4000.0];
    let mag_db = model.predict_mag_db(&room, &speaker, mic, &band_freqs).unwrap();
    assert_eq!(mag_db.len(), band_freqs.len());
    assert!(mag_db.iter().all(|v| v.is_finite()));
}

#[test]
fn diagnostics_grade_and_strehl() {
    let fs = 48_000u32;
    let n = (0.30 * fs as f64) as usize;
    let mut ir = vec![0.0_f64; n];
    // Direct arrival + strong early reflection at 5.0 ms (-6 dB)
    ir[100] = 1.0;
    ir[100 + (0.005 * fs as f64) as usize] = 0.5;
    // Add mild decaying tail so RT60 can be estimated
    let mut rng = StdRng::seed_from_u64(7);
    for i in 120..n {
        let t = (i - 100) as f64 / fs as f64;
        let decay = (-6.9078 * t / 0.35).exp();
        ir[i] += 0.04 * decay * rng.gen_range(-1.0..1.0);
    }

    let rep = analyze_grade(&ir, fs, 77.76, 343.0, 2.5, None, None).unwrap();
    assert_eq!(rep.direct_index, 100);
    assert!(
        !rep.flagged_reflections.is_empty(),
        "expected strong 5 ms reflection to be flagged"
    );
    let r0 = &rep.flagged_reflections[0];
    assert!((r0.delay_ms - 5.0).abs() < 0.2);
    assert!(r0.level_db_rel > -10.0);
    assert!((rep.t_m_target_s - 0.25 * (77.76_f64 / 100.0).cbrt()).abs() < 1e-12);
    assert!(rep.c80_barron_db.is_finite());

    // Dry single-impulse IR triggers Lokki BDR anti-overdamping warning
    let mut dry = vec![0.0_f64; 4096];
    dry[0] = 1.0;
    let dry_rep = analyze_grade(&dry, fs, 60.0, 343.0, 2.0, Some(0.15), Some(0.05)).unwrap();
    assert!(dry_rep.overdamped_warning);

    // Acoustic Strehl Ratio: aligned = 1.0; small phase spread ~ exp(-sigma^2)
    let aligned = vec![vec![0.3, -1.2, 2.1], vec![0.3, -1.2, 2.1], vec![0.3, -1.2, 2.1]];
    assert!((acoustic_strehl_ratio(&aligned).unwrap() - 1.0).abs() < 1e-12);

    let sigma = 0.25_f64;
    let mut rng_s = StdRng::seed_from_u64(11);
    let rows: Vec<Vec<f64>> = (0..200)
        .map(|_| {
            (0..8)
                .map(|_| {
                    let u1: f64 = rng_s.gen::<f64>().clamp(1e-12, 1.0);
                    let u2: f64 = rng_s.gen::<f64>();
                    sigma * (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
                })
                .collect()
        })
        .collect();
    let s = acoustic_strehl_ratio(&rows).unwrap();
    let marechal = (-sigma * sigma).exp();
    assert!(
        (s - marechal).abs() < 0.03,
        "Strehl {s} should match Marechal {marechal}"
    );
}

#[test]
fn sparse_spike_fista_recovers_three_reflections() {
    let fs = 24_000.0_f64;
    let n = 480usize; // 20 ms
    let m = 41usize;
    let wavelet: Vec<f64> = (0..m)
        .map(|i| {
            let t = (i as f64 - 12.0) / 3.0;
            (1.0 - 2.0 * t * t) * (-t * t).exp() // Ricker wavelet
        })
        .collect();

    let true_delays_ms = [1.5_f64, 5.2, 11.8];
    let true_amps = [1.0_f64, 0.55, -0.38];
    let mut true_spikes = vec![0.0_f64; n];
    for (&dt, &amp) in true_delays_ms.iter().zip(true_amps.iter()) {
        let idx = (dt * 0.001 * fs).round() as usize;
        true_spikes[idx] = amp;
    }

    let mut ir = vec![0.0_f64; n];
    for (i, &amp) in true_spikes.iter().enumerate() {
        if amp != 0.0 {
            for j in 0..m {
                if i + j < n {
                    ir[i + j] += amp * wavelet[j];
                }
            }
        }
    }

    let rec = sparse_spike_fista(&ir, &wavelet, 0.08, 400).unwrap();
    // Extract top 3 separated spike locations
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| rec[b].abs().total_cmp(&rec[a].abs()));
    let mut found_idx: Vec<usize> = Vec::new();
    for idx in order {
        if rec[idx].abs() < 0.05 {
            break;
        }
        if found_idx.iter().all(|&f| f.abs_diff(idx) > 6) {
            found_idx.push(idx);
            if found_idx.len() == 3 {
                break;
            }
        }
    }
    found_idx.sort();
    assert_eq!(found_idx.len(), 3, "expected 3 recovered spikes");
    for (&fidx, &t_ms) in found_idx.iter().zip(true_delays_ms.iter()) {
        let est_ms = 1000.0 * fidx as f64 / fs;
        assert!(
            (est_ms - t_ms).abs() <= 0.15,
            "spike delay error: est {est_ms:.3} ms vs true {t_ms:.3} ms"
        );
    }
}

#[test]
fn enkf_update_reduces_error_and_respects_bounds() {
    let dims = [4.8, 6.0, 2.7];
    let true_alphas = [0.28, 0.24, 0.18, 0.22, 0.35, 0.16];
    let true_c = 346.5;
    let src = Vec3::new(1.0, 0.9, 1.0);
    let mic = Vec3::new(2.4, 3.8, 1.0);
    let freqs: Vec<f64> = (30..=160).step_by(5).map(|f| f as f64).collect();

    let true_room = RoomGeometry {
        lx: dims[0],
        ly: dims[1],
        lz: dims[2],
        alphas: true_alphas,
        speed_of_sound: true_c,
    };
    let obs_mag_db = true_room.modal_response_mag_db(src, mic, &freqs, None, 350.0).unwrap();

    let n_e = 64usize;
    let mut rng = StdRng::seed_from_u64(123);
    let mut ens = DMatrix::zeros(n_e, 7);
    for i in 0..n_e {
        for j in 0..6 {
            ens[(i, j)] = rng.gen_range(0.08..0.48);
        }
        ens[(i, 6)] = rng.gen_range(336.0..352.0);
    }

    let c_prior_mean = ens.column(6).mean();
    let upd = modal_enkf_update(&ens, &obs_mag_db, &freqs, src, mic, dims, 1.0, 42).unwrap();
    assert_eq!(upd.nrows(), n_e);
    assert_eq!(upd.ncols(), 7);
    for i in 0..n_e {
        for j in 0..6 {
            assert!((0.02..=0.95).contains(&upd[(i, j)]));
        }
        assert!((315.0..=370.0).contains(&upd[(i, 6)]));
    }
    let c_post_mean = upd.column(6).mean();
    assert!(
        (c_post_mean - true_c).abs() <= (c_prior_mean - true_c).abs() + 0.5,
        "EnKF posterior c_air ({c_post_mean:.2}) should move toward true ({true_c:.2}) from prior ({c_prior_mean:.2})"
    );
}

#[test]
fn bayes_opt_presets_step_floor_and_convergence() {
    let freqs = [40.0, 80.0, 120.0, 200.0];
    let target = [0.0; 4];
    let peak = [6.0, 0.0, 0.0, 0.0];
    let dip = [-6.0, 0.0, 0.0, 0.0];

    let c_peak = placement_cost(&peak, &freqs, &target, 0.0, 0.0, PlacementPreset::Hybrid, 0.0, 0.0, 0.0).unwrap();
    let c_dip = placement_cost(&dip, &freqs, &target, 0.0, 0.0, PlacementPreset::Hybrid, 0.0, 0.0, 0.0).unwrap();
    assert!(c_dip > c_peak, "Hybrid must penalize dips more heavily than peaks");

    let c_ht = placement_cost(&peak, &freqs, &target, 0.0, 0.0, PlacementPreset::HomeTheater, 0.0, 0.0, 2.0).unwrap();
    let c_ss = placement_cost(&peak, &freqs, &target, 0.0, 0.0, PlacementPreset::Soundstage, 0.0, 0.0, 2.0).unwrap();
    assert!(c_ht > c_ss, "HomeTheater weights MSV much higher than Soundstage");

    // Residual GP BO on a shifted quadratic: sim minimum at (0.5, 0.5), real minimum at (0.68, 0.42)
    let bounds = vec![(0.0, 1.5), (0.0, 1.5)];
    let sim_fn = |x: &[f64]| 2.0 * ((x[0] - 0.5).powi(2) + (x[1] - 0.5).powi(2));
    let real_fn = |x: &[f64]| 2.0 * ((x[0] - 0.68).powi(2) + (x[1] - 0.42).powi(2)) + 0.15;

    let mut bo = ResidualGpBo::new(bounds.clone(), sim_fn).unwrap();
    let mut history: Vec<(Vec<f64>, f64)> = Vec::new();
    for _ in 0..6 {
        let (x_next, _) = bo.suggest(None, 400).unwrap();
        for (prev, _) in &history {
            let dist = ((x_next[0] - prev[0]).powi(2) + (x_next[1] - prev[1]).powi(2)).sqrt();
            assert!(dist >= 0.08 - 1e-12, "8 cm minimum step floor violated: {dist}");
        }
        let y = real_fn(&x_next);
        bo.observe(&x_next, y, None).unwrap();
        history.push((x_next, y));
    }
    let (_, best_y) = bo.best().unwrap();
    assert!(best_y < 0.25, "BO should get close to global min (0.15), got {best_y}");

    // Verify PlacementOptimizer trait implementation
    let trait_next = bo.propose_next_move(&history, &bounds).unwrap();
    assert_eq!(trait_next.len(), 2);
}

#[test]
fn sub_crawl_selects_optimal_subset() {
    let freqs: Vec<f64> = (20..=140).step_by(5).map(|f| f as f64).collect();
    // Construct 4 candidate sub spots where spots 0 and 2 are exact complementary notches
    // across 2 seats when combined with polarity inversion or delay.
    let mut tfs: Vec<Vec<Vec<Complex64>>> = Vec::new();
    for m in 0..4 {
        let mut seats = Vec::new();
        for s in 0..2 {
            let row: Vec<Complex64> = freqs
                .iter()
                .map(|&f| {
                    let ph = 2.0 * PI * f * (0.002 * s as f64);
                    let base = match m {
                        0 => 1.0 + 0.6 * (2.0 * PI * f / 120.0).sin(),
                        1 => 1.0 + 0.9 * (2.0 * PI * f / 45.0).cos(),
                        2 => 1.0 - 0.6 * (2.0 * PI * f / 120.0).sin(),
                        _ => 0.4 + 0.8 * (2.0 * PI * f / 35.0).sin(),
                    };
                    Complex64::new(base * ph.cos(), base * ph.sin())
                })
                .collect();
            seats.push(row);
        }
        tfs.push(seats);
    }

    let single = reciprocity_sub_crawl_select(&tfs, &freqs, 1, (20.0, 140.0), 15.0, (-6.0, 6.0)).unwrap();
    let dual = reciprocity_sub_crawl_select(&tfs, &freqs, 2, (20.0, 140.0), 15.0, (-6.0, 6.0)).unwrap();
    assert_eq!(single.n_subsets_evaluated, 4);
    assert_eq!(dual.n_subsets_evaluated, 6); // C(4, 2) = 6
    assert_eq!(dual.indices, vec![0, 2]);
    assert!(
        dual.msv < single.msv,
        "dual sub MSV ({:.4}) should beat single sub ({:.4})",
        dual.msv,
        single.msv
    );
}

#[test]
fn treatments_calculators_openscad_and_watertight_stl() {
    let f_slat = helmholtz_slat_freq(0.015, 0.085, 0.018, 0.15, 343.0).unwrap();
    assert!(f_slat > 50.0 && f_slat < 500.0, "unexpected slat freq: {f_slat}");

    let f_mem = membrane_trap_freq(4.0, 0.10).unwrap();
    assert!((f_mem - 60.0 / (0.4_f64).sqrt()).abs() < 1e-12);

    let qrd = qrd_diffuser(7, 1000.0, 343.0).unwrap();
    let scad = qrd_to_openscad(&qrd);
    assert!(scad.contains("prime_n = 7;"));
    assert!(scad.contains("union()"));

    let stl = qrd_to_ascii_stl(&qrd);
    assert!(stl.starts_with("solid openschroeder_qrd_n7"));
    assert!(stl.trim_end().ends_with("endsolid openschroeder_qrd_n7"));

    // Parse back every triangle and verify strict watertight 2-manifold topology.
    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[[i64; 3]; 3]> = Vec::new();
    let mut cur_tri: Vec<[f64; 3]> = Vec::new();
    for line in stl.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("vertex ") {
            let nums: Vec<f64> = rest
                .split_whitespace()
                .map(|s| s.parse::<f64>().unwrap())
                .collect();
            assert_eq!(nums.len(), 3);
            cur_tri.push([nums[0], nums[1], nums[2]]);
            if cur_tri.len() == 3 {
                let q = |p: [f64; 3]| {
                    [
                        (p[0] * 1000.0).round() as i64,
                        (p[1] * 1000.0).round() as i64,
                        (p[2] * 1000.0).round() as i64,
                    ]
                };
                verts.extend_from_slice(&cur_tri);
                tris.push([q(cur_tri[0]), q(cur_tri[1]), q(cur_tri[2])]);
                cur_tri.clear();
            }
        }
    }
    assert!(!tris.is_empty());

    let mut unique_verts: HashSet<[i64; 3]> = HashSet::new();
    let mut half_edges: HashMap<([i64; 3], [i64; 3]), usize> = HashMap::new();
    let mut signed_vol = 0.0_f64;
    for (ti, tri) in tris.iter().enumerate() {
        for &v in tri {
            unique_verts.insert(v);
        }
        // Directed half-edges
        for k in 0..3 {
            let e = (tri[k], tri[(k + 1) % 3]);
            *half_edges.entry(e).or_insert(0) += 1;
        }
        // Check non-degenerate + accumulate signed volume
        let a = verts[3 * ti];
        let b = verts[3 * ti + 1];
        let c = verts[3 * ti + 2];
        let cx = b[1] * c[2] - b[2] * c[1];
        let cy = b[2] * c[0] - b[0] * c[2];
        let cz = b[0] * c[1] - b[1] * c[0];
        signed_vol += (a[0] * cx + a[1] * cy + a[2] * cz) / 6.0;

        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let nx = ab[1] * ac[2] - ab[2] * ac[1];
        let ny = ab[2] * ac[0] - ab[0] * ac[2];
        let nz = ab[0] * ac[1] - ab[1] * ac[0];
        assert!(nx * nx + ny * ny + nz * nz > 1e-12, "degenerate triangle found");
    }

    for (&(u, v), &count) in &half_edges {
        assert_eq!(count, 1, "duplicate directed half-edge");
        assert_eq!(
            half_edges.get(&(v, u)).copied().unwrap_or(0),
            1,
            "unmatched/open edge detected — mesh is not watertight!"
        );
    }

    // Verify Euler characteristic V - E + F = 2 (genus-0 closed shell)
    let v_count = unique_verts.len() as i64;
    let e_count = (half_edges.len() / 2) as i64;
    let f_count = tris.len() as i64;
    assert_eq!(
        v_count - e_count + f_count,
        2,
        "Euler characteristic V={v_count} E={e_count} F={f_count} != 2"
    );

    // Verify exact analytical volume of QRD panel (mm^3)
    let fin_mm = (qrd.well_width_m * 1000.0 * 0.12).clamp(2.0, 6.0);
    let backing_mm = 6.0_f64;
    let panel_h_mm = (qrd.total_width_m * 1000.0).max(200.0);
    let well_w_mm = qrd.well_width_m * 1000.0;
    let max_d_mm = qrd.max_depth_m * 1000.0;
    let total_w_mm = qrd.prime_n as f64 * well_w_mm + (qrd.prime_n + 1) as f64 * fin_mm;
    let exp_vol = panel_h_mm
        * (total_w_mm * (backing_mm + max_d_mm)
            - qrd.well_depths_m.iter().map(|d| d * 1000.0 * well_w_mm).sum::<f64>());
    assert!(
        signed_vol > 0.0 && (signed_vol - exp_vol).abs() / exp_vol < 1e-4,
        "signed volume mismatch: got {signed_vol:.2}, expected {exp_vol:.2}"
    );

    // Coiled-space metamaterial plan & OpenSCAD
    let plan = coiled_metamaterial_plan(60.0, 343.0, 1.21).unwrap();
    assert!((plan.effective_length_m - 343.0 / 240.0).abs() < 1e-12);
    assert!((plan.target_surface_resistance_rayl - 1.21 * 343.0).abs() < 1e-12);
    let meta_scad = coiled_metamaterial_openscad(&plan);
    assert!(meta_scad.contains("difference()"));
    assert!(meta_scad.contains("n_channels"));
}
