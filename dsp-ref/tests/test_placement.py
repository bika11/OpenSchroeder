"""Verification tests for openschroeder_ref.placement (Spec 0002)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openschroeder_ref.placement import (
    WALL_NAMES,
    ResidualGpBo,
    ShoeboxRoom,
    analyze_grade,
    coiled_metamaterial_length,
    enkf_predict_mag_db,
    helmholtz_slat_freq,
    ism_early_reflections,
    membrane_trap_freq,
    miki_porous_absorber,
    miki_surface_impedance,
    modal_enkf_update,
    placement_cost,
    qrd_diffuser,
    reciprocity_sub_crawl_select,
    sparse_spike_fista,
)


class TestShoeboxRoom:
    def test_modal_peaks_match_analytical_eigenmodes(self) -> None:
        room = ShoeboxRoom(lx=5.2, ly=4.1, lz=2.7, alphas=0.12, c=343.0)
        freqs = np.linspace(20.0, 200.0, 1801)  # 0.1 Hz resolution
        src = (0.2, 0.2, 0.2)
        mic = (4.9, 3.8, 2.4)

        h = room.modal_response(src, mic, freqs, damping=0.02, f_max=350.0)
        assert h.dtype == np.complex128
        mag = np.abs(h)

        # Check lowest 3 axial modes (1,0,0), (0,1,0), (0,0,1).
        # Use x = lx / 4 for (0,0,1) to suppress the adjacent (2,0,0) mode at 65.96 Hz.
        for label, f_expected, mic_pos in [
            ("(1,0,0)", 343.0 / (2.0 * 5.2), mic),
            ("(0,1,0)", 343.0 / (2.0 * 4.1), mic),
            ("(0,0,1)", 343.0 / (2.0 * 2.7), (5.2 / 4.0, 3.8, 2.4)),
        ]:
            m_cur = np.abs(room.modal_response(src, mic_pos, freqs, damping=0.02, f_max=350.0))
            win = (freqs >= f_expected - 3.0) & (freqs <= f_expected + 3.0)
            f_peak = float(freqs[win][np.argmax(m_cur[win])])
            assert abs(f_peak - f_expected) <= 0.5, f"{label}: peak {f_peak} vs {f_expected}"

    def test_modal_reciprocity_and_node_null(self) -> None:
        room = ShoeboxRoom(5.0, 4.0, 2.8, alphas=0.15)
        freqs = np.linspace(20.0, 250.0, 231)
        src = (0.6, 0.9, 1.1)
        mic = (3.7, 2.8, 1.2)
        h_sr = room.modal_response(src, mic, freqs, damping=0.02)
        h_rs = room.modal_response(mic, src, freqs, damping=0.02)
        np.testing.assert_allclose(h_sr, h_rs, rtol=1e-12, atol=1e-12)

        # Putting receiver at x = lx/2 cancels the (1,0,0) axial mode.
        f100 = np.array([343.0 / (2.0 * 5.0)])
        h_corner = abs(room.modal_response((0.1, 0.1, 0.1), (4.9, 0.1, 0.1), f100)[0])
        h_mid = abs(room.modal_response((0.1, 0.1, 0.1), (2.5, 0.1, 0.1), f100)[0])
        assert h_mid < 0.25 * h_corner

    def test_modal_wall_damping_responds_to_alphas(self) -> None:
        freqs = np.array([343.0 / (2.0 * 5.0)])
        low_abs = ShoeboxRoom(5.0, 4.0, 2.7, alphas=0.05)
        high_abs = ShoeboxRoom(5.0, 4.0, 2.7, alphas=0.45)
        src, mic = (0.2, 0.2, 0.2), (4.8, 3.8, 2.5)
        m_low = abs(low_abs.modal_response(src, mic, freqs, damping=None)[0])
        m_high = abs(high_abs.modal_response(src, mic, freqs, damping=None)[0])
        assert m_low > 3.0 * m_high

    def test_alpha_input_variants_and_schroeder(self) -> None:
        r_scalar = ShoeboxRoom(5.0, 4.0, 2.7, alphas=0.2)
        r_list = ShoeboxRoom(5.0, 4.0, 2.7, alphas=[0.2] * 6)
        r_dict = ShoeboxRoom(
            5.0,
            4.0,
            2.7,
            alphas={
                "left": 0.2,
                "right": 0.2,
                "front": 0.2,
                "rear": 0.2,
                "floor": 0.2,
                "ceiling": 0.2,
            },
        )
        np.testing.assert_allclose(r_scalar.alphas, r_list.alphas)
        np.testing.assert_allclose(r_scalar.alphas, r_dict.alphas)
        expected_fs = 2000.0 * math.sqrt(0.4 / (5.0 * 4.0 * 2.7))
        assert math.isclose(r_scalar.schroeder_freq(0.4), expected_fs, rel_tol=1e-12)

    def test_sbir_notches_all_six_walls(self) -> None:
        room = ShoeboxRoom(5.0, 4.5, 2.8, alphas=0.15, c=343.0)
        # Speaker 0.5 m from front wall (y0), far from mic directly along +y.
        src = (2.5, 0.5, 1.0)
        mic = (2.5, 3.8, 1.0)
        notches = room.sbir_notches(src, mic)
        assert len(notches) == 6
        assert {n.wall for n in notches} == set(WALL_NAMES)

        by_wall = {n.wall: n for n in notches}
        # Normal front-wall bounce: delta_r = 2 * 0.5 = 1.0 m -> f_null = c / (4*0.5) = 171.5 Hz.
        y0 = by_wall["y0"]
        assert math.isclose(y0.path_diff_m, 1.0, abs_tol=1e-12)
        assert math.isclose(y0.f_null_hz, 343.0 / (4.0 * 0.5), abs_tol=1e-9)
        np.testing.assert_allclose(y0.mirror_point, [2.5, 0.0, 1.0], atol=1e-12)

        # Verify every mirror point lies on its wall plane and obeys exact path length.
        for n in notches:
            axis = WALL_NAMES.index(n.wall) // 2
            plane_val = 0.0 if n.wall.endswith("0") else float(room.dims[axis])
            assert math.isclose(n.mirror_point[axis], plane_val, abs_tol=1e-12)
            path_len = float(
                np.linalg.norm(n.mirror_point - np.array(src))
                + np.linalg.norm(np.array(mic) - n.mirror_point)
            )
            assert math.isclose(path_len, n.reflection_dist_m, abs_tol=1e-12)

    def test_cabin_pressure_zone_slope_and_cap(self) -> None:
        # Car-like cabin: max dim 2.6 m -> f1 = 343 / 5.2 = 65.96 Hz.
        cabin = ShoeboxRoom(2.6, 1.5, 1.2, alphas=0.35, c=343.0)
        assert math.isclose(cabin.f1_hz, 343.0 / 5.2, rel_tol=1e-12)

        freqs = np.array([1.0, 2.0, 12.5, 25.0, 200.0, 500.0])
        gain_db = cabin.cabin_pressure_zone(freqs, f_leak=5.0)

        # Above f1: approaches 0 dB.
        assert abs(gain_db[-1]) < 0.01
        # Below f1 with f_leak well below band: exact +12.0412 dB/oct slope.
        gain_wide = cabin.cabin_pressure_zone(np.array([10.0, 20.0]), f_leak=0.5)
        assert abs((gain_wide[0] - gain_wide[1]) - 12.0412) < 0.05
        # With f_leak=5 Hz, 12.5 -> 25 Hz still rises strongly below the f1 knee.
        assert float(gain_db[2] - gain_db[3]) > 10.5
        # Below f_leak: smoothly capped at 40 * log10(f1 / f_leak).
        expected_cap = 40.0 * math.log10(cabin.f1_hz / 5.0)
        assert abs(gain_db[0] - expected_cap) < 0.05


class TestIsmAndGrade:
    def test_ism_early_reflections_and_mirror_points(self) -> None:
        room = ShoeboxRoom(5.0, 4.2, 2.7, alphas=0.18, c=343.0)
        src = (1.1, 0.8, 1.0)
        mic = (2.6, 3.0, 1.1)
        res = ism_early_reflections(room, src, mic, max_order=2, fs=48000, ir_len_s=0.15)

        assert res.ir.dtype == np.float64
        assert res.ir.size == int(round(0.15 * 48000))
        assert set(res.first_reflections.keys()) == set(WALL_NAMES)

        # Direct peak in synthesized IR matches direct arrival time within 1 sample.
        peak_idx = int(np.argmax(np.abs(res.ir)))
        assert abs(peak_idx / res.fs - res.direct_delay_s) <= 1.0 / res.fs

        # First-order reflections match exact SBIR mirror points and path differences.
        notches = {n.wall: n for n in room.sbir_notches(src, mic)}
        for wall, refl in res.first_reflections.items():
            assert refl.order == 1
            assert refl.mirror_point is not None
            np.testing.assert_allclose(refl.mirror_point, notches[wall].mirror_point, atol=1e-12)
            assert math.isclose(refl.delay_ms, notches[wall].delay_ms, abs_tol=1e-9)

        assert res.itdg_ms > 0.0
        assert math.isclose(res.itdg_ms, min(r.delay_ms for r in res.first_reflections.values()))

    def test_analyze_grade_flags_early_reflection_and_barron_baseline(self) -> None:
        fs = 48000
        vol = 60.0
        n = int(0.30 * fs)
        ir = np.zeros(n, dtype=np.float64)
        idx0 = 100
        ir[idx0] = 1.0
        # Inject strong reflection at +6.0 ms (-6 dB) -> must flag > -10 dB.
        ir[idx0 + int(0.006 * fs)] = 0.501
        # Inject weak reflection at +11.0 ms (-18 dB) -> must NOT flag.
        ir[idx0 + int(0.011 * fs)] = 0.125
        # Add realistic exponentially decaying noise tail (RT60 ~ 0.4 s).
        rng = np.random.default_rng(123)
        t_tail = np.arange(n - idx0 - 1, dtype=np.float64) / fs
        decay = np.exp(-3.0 * math.log(10.0) * t_tail / 0.40)
        ir[idx0 + 1 :] += 0.04 * decay * rng.normal(size=t_tail.size)

        report = analyze_grade(ir, fs=fs, volume_m3=vol, source_distance_m=2.5, rt60_est=0.40)
        assert len(report.flagged_reflections) == 1
        flagged = report.flagged_reflections[0]
        assert abs(flagged.delay_ms - 6.0) <= 0.15
        assert flagged.level_db_rel > -10.0
        assert math.isclose(
            flagged.path_diff_cm, 343.0 * (flagged.delay_ms * 0.001) * 100.0, rel_tol=1e-9
        )

        # Verify Barron & Lee (1988) baseline exactness.
        d = 100.0 / (2.5**2)
        rev = (31200.0 * 0.40 / vol) * math.exp(-0.04 * 2.5 / 0.40)
        expected_c80_barron = 10.0 * math.log10(
            (d + rev * (1.0 - math.exp(-1.11 / 0.40))) / (rev * math.exp(-1.11 / 0.40))
        )
        assert math.isclose(report.c80_barron_db, expected_c80_barron, abs_tol=1e-9)
        assert math.isclose(report.t_m_target_s, 0.25 * (vol / 100.0) ** (1.0 / 3.0), abs_tol=1e-12)
        assert not report.overdamped_warning

    def test_analyze_grade_lokki_overdamping_warning(self) -> None:
        fs = 48000
        ir = np.zeros(int(0.20 * fs), dtype=np.float64)
        ir[50] = 1.0
        ir[50 + int(0.002 * fs)] = 0.05  # virtually anechoic -> Ts < 6 ms, C80 > +22 dB
        report = analyze_grade(ir, fs=fs, volume_m3=50.0)
        assert report.overdamped_warning
        assert any("Lokki BDR" in w for w in report.warnings)


class TestSparseSpikeFista:
    def test_recovers_three_injected_reflections_within_015ms(self) -> None:
        fs = 16000
        n = int(0.030 * fs)  # 30 ms window
        # Realistic damped-cosine direct-sound wavelet (~1.5 ms).
        tw = np.arange(24, dtype=np.float64) / fs
        wavelet = np.exp(-tw / 0.00035) * np.cos(2.0 * np.pi * 2200.0 * tw)

        true_delays_ms = [3.5, 11.2, 19.7]
        true_amps = [1.0, -0.55, 0.35]
        r_true = np.zeros(n, dtype=np.float64)
        for d_ms, amp in zip(true_delays_ms, true_amps, strict=True):
            r_true[int(round(d_ms * 0.001 * fs))] = amp

        rng = np.random.default_rng(7)
        ir = np.convolve(r_true, wavelet, mode="full")[:n] + 0.005 * rng.normal(size=n)

        r_hat = sparse_spike_fista(ir, wavelet, lam=0.05, n_iter=400)
        assert r_hat.shape == (n,)

        # Pick top 3 separated spike locations.
        abs_r = np.abs(r_hat)
        est_indices: list[int] = []
        work = abs_r.copy()
        guard = max(1, int(0.001 * fs))
        for _ in range(3):
            idx = int(np.argmax(work))
            est_indices.append(idx)
            work[max(0, idx - guard) : min(n, idx + guard + 1)] = 0.0
        est_delays_ms = sorted(1000.0 * idx / fs for idx in est_indices)

        for d_est, d_true in zip(est_delays_ms, true_delays_ms, strict=True):
            assert abs(d_est - d_true) <= 0.15, f"Recovered {est_delays_ms} vs {true_delays_ms}"


class TestModalEnkf:
    def test_enkf_uncertainty_collapses_after_sequential_updates(self) -> None:
        rng = np.random.default_rng(42)
        dims = (5.0, 4.1, 2.7)
        true_alphas = np.array([0.22, 0.18, 0.30, 0.15, 0.25, 0.12], dtype=np.float64)
        true_c = 345.5  # warmer room (+2.5 m/s shift)
        true_room = ShoeboxRoom(*dims, alphas=true_alphas, c=true_c)
        freqs = np.linspace(30.0, 140.0, 45)

        # N_e = 64 ensemble around biased initial guess.
        n_e = 64
        prior_alphas = np.clip(rng.normal(0.15, 0.07, size=(n_e, 6)), 0.03, 0.60)
        prior_c = rng.normal(341.0, 4.0, size=(n_e, 1))
        ens0 = np.hstack([prior_alphas, prior_c])

        positions = [
            ((0.5, 0.6, 1.0), (3.8, 3.2, 1.1)),
            ((4.3, 0.7, 0.9), (2.2, 2.9, 1.2)),
            ((0.7, 3.4, 0.8), (3.5, 1.3, 1.1)),
        ]

        # Prior predictive uncertainty at position 0.
        src0, mic0 = positions[0]
        pred0 = enkf_predict_mag_db(ens0, freqs, src0, mic0, dims)
        prior_pred_std = float(np.mean(np.std(pred0, axis=0)))
        prior_c_std = float(np.std(ens0[:, 6]))
        prior_alpha_std = float(np.mean(np.std(ens0[:, :6], axis=0)))
        prior_c_err = abs(float(np.mean(ens0[:, 6])) - true_c)

        ens = ens0.copy()
        for idx, (src, mic) in enumerate(positions):
            h_true = true_room.modal_response(src, mic, freqs, damping=None)
            obs_db = 20.0 * np.log10(np.maximum(np.abs(h_true), 1e-12))
            obs_db = obs_db + rng.normal(0.0, 1.0, size=freqs.size)
            ens = modal_enkf_update(
                ens,
                obs_db,
                freqs,
                src,
                mic,
                dims,
                obs_std_db=1.5,
                rng=np.random.default_rng(100 + idx),
            )
            assert ens.shape == (n_e, 7)

        pred_post = enkf_predict_mag_db(ens, freqs, src0, mic0, dims)
        post_pred_std = float(np.mean(np.std(pred_post, axis=0)))
        post_c_std = float(np.std(ens[:, 6]))
        post_alpha_std = float(np.mean(np.std(ens[:, :6], axis=0)))
        post_c_err = abs(float(np.mean(ens[:, 6])) - true_c)

        assert post_c_std < 0.5 * prior_c_std
        assert post_alpha_std < prior_alpha_std
        assert post_pred_std < 0.5 * prior_pred_std
        assert post_c_err < prior_c_err


class TestPlacementCostAndResidualGpBo:
    def test_placement_cost_asymmetry_and_presets(self) -> None:
        freqs = np.linspace(20.0, 350.0, 100)
        target = np.zeros_like(freqs)
        # Inject identical 12 dB deviation as peak vs null in 60–100 Hz.
        peak = np.zeros_like(freqs)
        dip = np.zeros_like(freqs)
        band = (freqs >= 60.0) & (freqs <= 100.0)
        peak[band] = 12.0
        dip[band] = -12.0

        c_peak = placement_cost(peak, freqs, target, preset="hybrid")
        c_dip = placement_cost(dip, freqs, target, preset="hybrid")
        assert c_dip > 3.0 * c_peak

        c_soundstage = placement_cost(
            target, freqs, target, sym_err_db=2.0, etc_penalty=1.0, phantom_penalty=1.0, preset="soundstage"
        )
        c_theater = placement_cost(
            target, freqs, target, sym_err_db=2.0, etc_penalty=1.0, phantom_penalty=1.0, preset="home_theater"
        )
        assert c_soundstage > c_theater

        c_ht_msv = placement_cost(target, freqs, target, msv_penalty=3.0, preset="home_theater")
        c_ss_msv = placement_cost(target, freqs, target, msv_penalty=3.0, preset="soundstage")
        assert c_ht_msv > 4.0 * c_ss_msv

    def test_residual_gp_bo_converges_within_1db_in_6_moves(self) -> None:
        # Perturbed synthetic room: simulator assumes nominal room, real room has +8% width shift,
        # unmodeled asymmetric wall absorption, and smooth furniture/doorway discrepancy.
        freqs = np.geomspace(30.0, 220.0, 240)
        target = np.zeros_like(freqs)
        smooth_k = np.ones(7, dtype=np.float64) / 7.0  # ~1/12-oct bass smoothing per Spec 0002
        sim_room = ShoeboxRoom(4.8, 4.2, 2.7, alphas=0.18, c=343.0)
        real_room = ShoeboxRoom(
            4.8 * 1.08,
            4.2,
            2.7,
            alphas=[0.18, 0.30, 0.18, 0.25, 0.22, 0.18],
            c=343.0,
        )

        def eval_room(room: ShoeboxRoom, x: np.ndarray) -> float:
            d_front, w_sep = float(x[0]), float(x[1])
            mic = (0.5 * room.lx, 0.78 * room.ly, 1.0)
            src_l = (0.5 * room.lx - 0.5 * w_sep, d_front, 1.0)
            src_r = (0.5 * room.lx + 0.5 * w_sep, d_front, 1.0)
            h = 0.5 * (room.modal_response(src_l, mic, freqs) + room.modal_response(src_r, mic, freqs))
            raw_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
            mag_db = np.convolve(np.pad(raw_db, 3, mode="edge"), smooth_k, mode="valid")
            mag_db -= float(np.median(mag_db))
            return placement_cost(mag_db, freqs, target, preset="hybrid")

        def sim_fn(x: np.ndarray) -> float:
            return eval_room(sim_room, x)

        def real_fn(x: np.ndarray) -> float:
            bias = 1.2 * math.sin(1.8 * x[0]) * math.cos(1.3 * x[1])
            return eval_room(real_room, x) + bias

        bounds = np.array([[0.35, 1.45], [1.40, 2.80]], dtype=np.float64)
        # Compute reference global optimum on dense grid.
        g0 = np.linspace(bounds[0, 0], bounds[0, 1], 20)
        g1 = np.linspace(bounds[1, 0], bounds[1, 1], 20)
        aa, bb = np.meshgrid(g0, g1, indexing="ij")
        grid = np.column_stack([aa.ravel(), bb.ravel()])
        grid_costs = np.array([real_fn(pt) for pt in grid], dtype=np.float64)
        global_opt = float(np.min(grid_costs))

        bo = ResidualGpBo(
            bounds=bounds,
            sim_fn=sim_fn,
            lengthscale=0.45,
            signal_std=2.0,
            noise_std=0.15,
            min_step_m=0.08,
            effort_lambda=0.05,
        )

        # 6 physical moves total (Move 1 seeded by calibrated sim_fn, Moves 2-6 by Residual GP BO).
        seen: list[np.ndarray] = []
        for _ in range(6):
            x_next, _ = bo.suggest(candidates=grid)
            for prev in seen:
                assert float(np.linalg.norm(x_next - prev)) >= 0.08 - 1e-12
            seen.append(x_next)
            bo.observe(x_next, real_fn(x_next))

        _, best_val = bo.best()
        assert best_val - global_opt <= 1.0, f"Best {best_val:.2f} vs global opt {global_opt:.2f}"


class TestReciprocitySubCrawl:
    def test_selects_optimal_multi_sub_pair_minimizing_msv(self) -> None:
        freqs = np.linspace(25.0, 130.0, 50)
        # Construct 6 candidate floor spots and 3 seats.
        # Spots 1 and 4 are complementary (flat + uniform when summed); others have deep dips.
        room = ShoeboxRoom(5.4, 4.3, 2.7, alphas=0.16)
        spots = [
            (0.4, 0.4, 0.3),
            (0.4, 2.15, 0.3),  # front-left midpoint (cancels width axial mode)
            (1.6, 0.4, 0.3),
            (2.7, 2.15, 0.3),
            (5.0, 2.15, 0.3),  # right midpoint (opposing complementary spot)
            (5.0, 3.9, 0.3),
        ]
        seats = [(2.1, 3.2, 1.0), (2.7, 3.2, 1.0), (3.3, 3.2, 1.0)]
        tfs = np.empty((len(spots), len(seats), freqs.size), dtype=np.complex128)
        for i, s_pos in enumerate(spots):
            for j, r_pos in enumerate(seats):
                tfs[i, j] = room.modal_response(s_pos, r_pos, freqs, damping=0.025)

        res1 = reciprocity_sub_crawl_select(tfs, freqs, n_subs=1)
        res2 = reciprocity_sub_crawl_select(tfs, freqs, n_subs=2)

        assert res1.n_subsets_evaluated == math.comb(6, 1)
        assert res2.n_subsets_evaluated == math.comb(6, 2)
        assert len(res2.indices) == 2
        assert len(set(res2.indices)) == 2
        assert res2.msv < res1.msv
        assert res2.combined_tf.shape == (len(seats), freqs.size)
        assert np.all(np.isin(res2.polarities, [-1.0, 1.0]))

        # Also test single-seat (M, F) interface.
        res_single = reciprocity_sub_crawl_select(tfs[:, 1, :], freqs, n_subs=2)
        assert res_single.combined_tf.shape == (freqs.size,)
        assert res_single.n_subsets_evaluated == math.comb(6, 2)


class TestPhysicalTreatmentCalculators:
    def test_miki_porous_absorber_and_air_gap(self) -> None:
        freqs = np.array([63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0])
        z_s, refl, alpha_100 = miki_surface_impedance(freqs, thickness_m=0.10, flow_resistivity=16000.0)
        assert np.all(np.real(z_s) > 0.0)  # passive
        assert np.all((np.abs(refl) <= 1.0 + 1e-12) & (alpha_100 >= 0.0) & (alpha_100 <= 1.0))

        # Verify wrapper matches and matches classic 100 mm rockwool normal-incidence curve.
        alpha_wrap = miki_porous_absorber(freqs, thickness_m=0.10, flow_resistivity=16000.0)
        np.testing.assert_allclose(alpha_wrap, alpha_100, atol=1e-12)
        assert alpha_100[freqs == 500.0][0] > 0.85
        assert alpha_100[freqs == 1000.0][0] > 0.90

        # Adding a 100 mm air gap behind 100 mm porous wool boosts 125–250 Hz absorption.
        alpha_gap = miki_porous_absorber(
            freqs, thickness_m=0.10, flow_resistivity=16000.0, air_gap_m=0.10
        )
        assert alpha_gap[freqs == 125.0][0] > alpha_100[freqs == 125.0][0]
        assert alpha_gap[freqs == 250.0][0] > alpha_100[freqs == 250.0][0]

        # Thicker porous panel improves low-frequency absorption.
        alpha_50 = miki_porous_absorber(freqs, thickness_m=0.05, flow_resistivity=16000.0)
        assert alpha_100[0] > alpha_50[0]

    def test_helmholtz_slat_freq(self) -> None:
        w, b, t, d, c = 0.01, 0.09, 0.019, 0.10, 343.0
        eps = w / (w + b)
        t_eff = t - (2.0 * w / math.pi) * math.log(math.sin(0.5 * math.pi * eps))
        expected = (c / (2.0 * math.pi)) * math.sqrt(eps / (d * t_eff))
        f0 = helmholtz_slat_freq(slot_w_m=w, slat_b_m=b, panel_t_m=t, cavity_d_m=d, c=c)
        assert math.isclose(f0, expected, abs_tol=1e-9)
        # Deeper cavity lowers resonant frequency.
        assert helmholtz_slat_freq(w, b, t, 0.20, c) < f0
        # Narrower slot lowers resonant frequency.
        assert helmholtz_slat_freq(0.005, b, t, d, c) < f0

    def test_membrane_trap_freq(self) -> None:
        f0 = membrane_trap_freq(mass_kg_m2=10.0, cavity_d_m=0.10)
        assert math.isclose(f0, 60.0, abs_tol=1e-9)
        f1 = membrane_trap_freq(mass_kg_m2=5.0, cavity_d_m=0.20)
        assert math.isclose(f1, 60.0, abs_tol=1e-9)
        assert membrane_trap_freq(10.0, 0.25) < f0

    def test_qrd_diffuser(self) -> None:
        spec = qrd_diffuser(prime_n=7, f_design=1000.0, c=343.0)
        np.testing.assert_array_equal(spec.sequence, np.array([0, 1, 4, 2, 2, 4, 1]))
        expected_depths = np.array([0, 1, 4, 2, 2, 4, 1], dtype=np.float64) * (343.0 / 14000.0)
        np.testing.assert_allclose(spec.well_depths_m, expected_depths, atol=1e-12)
        assert math.isclose(spec.max_depth_m, 0.098, abs_tol=1e-12)
        assert spec.f_low_hz < spec.f_design_hz < spec.f_high_hz

        with pytest.raises(ValueError):
            qrd_diffuser(prime_n=8)
        with pytest.raises(ValueError):
            qrd_diffuser(prime_n=9)

    def test_coiled_metamaterial_length(self) -> None:
        spec = coiled_metamaterial_length(target_hz=50.0, c=343.0, rho0=1.21)
        assert math.isclose(spec.effective_length_m, 343.0 / 200.0, abs_tol=1e-12)
        assert math.isclose(spec.wavelength_m, 343.0 / 50.0, abs_tol=1e-12)
        assert math.isclose(spec.target_surface_resistance_rayl, 1.21 * 343.0, abs_tol=1e-9)
        assert spec.target_imag_impedance_rayl == 0.0
        assert "critical coupling" in spec.critical_coupling_hint.lower()
