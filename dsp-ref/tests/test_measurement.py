# Copyright (c) 2026 OpenSchroeder Contributors
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Tests for openschroeder_ref.measurement (Spec 0001)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import signal

from openschroeder_ref.measurement import (
    SPEED_OF_SOUND_M_S,
    HowlingInterlock,
    build_farina_inverse,
    check_capture_quality,
    deconvolve_ess,
    deconvolve_mesm,
    detect_bsr_rattle,
    dma_virtual_fig8_lf80,
    estimate_and_correct_drift,
    estimate_harmonics_thd,
    frame_with_timing_chirps,
    generate_mesm_staggered,
    generate_novak_ess,
    lucky_mmm_spectrum,
    lundeby_iso3382,
    music_ltw_transfer_function,
)


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate deterministic 1/f pink noise normalized to unit RMS."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(spec * scale, n=n)
    return pink / np.std(pink)


def _synth_drifted_framed_ess(
    meta: dict,
    tx_meta: dict,
    rho: float,
    leading_delay_s: float = 0.0,
) -> np.ndarray:
    """Analytically synthesize a timing-chirped ESS sampled at fs_rx = rho * fs."""
    fs = float(meta["fs"])
    fs_rx = fs * rho
    total_dur = (tx_meta["total_len"] / fs) + leading_delay_s + 0.05
    n_rx = int(math.ceil(total_dur * fs_rx))
    t = np.arange(n_rx, dtype=np.float64) / fs_rx - leading_delay_s

    y = np.zeros(n_rx, dtype=np.float64)

    def _add_chirp(t0: float) -> None:
        dur = tx_meta["chirp_duration_s"]
        f1 = tx_meta["chirp_f1"]
        f2 = tx_meta["chirp_f2"]
        Lc = dur / math.log(f2 / f1)
        m = (t >= t0) & (t < t0 + dur)
        tl = t[m] - t0
        phase = 2.0 * np.pi * f1 * Lc * np.expm1(tl / Lc)
        w = np.ones_like(tl)
        fade = 0.0015
        fi = tl < fade
        fo = tl > (dur - fade)
        w[fi] = 0.5 * (1.0 - np.cos(np.pi * tl[fi] / fade))
        w[fo] = 0.5 * (1.0 + np.cos(np.pi * (tl[fo] - (dur - fade)) / fade))
        y[m] += 0.707 * np.sin(phase) * w

    # Pre- and post-chirps
    _add_chirp(tx_meta["pre_start"] / fs)
    _add_chirp(tx_meta["post_start"] / fs)

    # ESS
    t_ess = tx_meta["ess_start"] / fs
    T = meta["T"]
    L = meta["L"]
    f1 = meta["f1"]
    m_e = (t >= t_ess) & (t < t_ess + T)
    tl = t[m_e] - t_ess
    phase = 2.0 * np.pi * f1 * L * np.expm1(tl / L)
    t_in = min(max(0.010, 2.0 / f1), 0.25 * T)
    t_out = min(0.005, 0.10 * T)
    w = np.ones_like(tl)
    fi = tl < t_in
    fo = tl > (T - t_out)
    w[fi] = 0.5 * (1.0 - np.cos(np.pi * tl[fi] / t_in))
    w[fo] = 0.5 * (1.0 + np.cos(np.pi * (tl[fo] - (T - t_out)) / t_out))
    y[m_e] += meta["peak_amp"] * np.sin(phase) * w
    return y


def _make_impulsive_rattle_burst(
    fs: int,
    f_exc: float,
    duration_s: float = 0.060,
    amp: float = 0.25,
) -> np.ndarray:
    """Create a synthetic high-order harmonic buzz/rattle burst triggered by f_exc.

    Contains harmonics k=12..24 shaped with sharp once-per-cycle impulsive clicks
    (characteristic of a buzzing voice coil or rattling window pane).
    """
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=np.float64) / float(fs)
    burst = np.zeros(n, dtype=np.float64)
    # High-order harmonics (> 10 * f_exc so tracking HPF passes them cleanly)
    for k in range(12, 25):
        burst += np.sin(2.0 * np.pi * k * f_exc * t)
    burst /= np.max(np.abs(burst))

    # Sharp impulsive envelope repeating at f_exc (gives high Crest Factor & Kurtosis)
    t_center = 0.5 * duration_s
    period = 1.0 / f_exc
    env = np.zeros(n, dtype=np.float64)
    for offset in (-period, 0.0, period):
        tc = t_center + offset
        env += np.exp(-0.5 * ((t - tc) / 0.0008) ** 2)
    env = np.clip(env, 0.0, 1.0)
    # Outer taper to keep exact energy centroid at duration_s / 2
    env *= np.hanning(n) ** 0.25
    return amp * burst * env


# ---------------------------------------------------------------------------
# 1 & 2. Novak ESS, Farina Inverse, Loopback & Harmonic THD
# ---------------------------------------------------------------------------


def test_novak_ess_and_loopback_identity() -> None:
    fs = 48000
    x, meta = generate_novak_ess(fs=fs, f1=10.0, f2=23000.0, nominal_duration=5.5, peak_amp=0.707)

    assert x.dtype == np.float64
    assert np.max(np.abs(x)) <= 0.707 + 1e-12
    assert math.isclose(meta["f1"] * meta["L"], round(meta["f1"] * meta["L"]), abs_tol=1e-9)
    assert math.isclose(meta["T"], meta["L"] * math.log(meta["f2"] / meta["f1"]), rel_tol=1e-12)

    inv = build_farina_inverse(None, meta)
    ir, peak_idx = deconvolve_ess(x, inv)

    assert ir.dtype == np.float64
    assert peak_idx == x.size - 1
    # Band-limited impulse [10 Hz, 23 kHz] peaks near f2 / (fs / 2) = 0.9583
    expected_peak = meta["f2"] / (0.5 * fs)
    assert abs(ir[peak_idx] - expected_peak) < 0.02

    # Window symmetrically around the linear IR peak and shift peak to index 0
    hh = 8192
    seg = ir[peak_idx - hh : peak_idx + hh] * signal.windows.tukey(2 * hh, 0.25)
    H = np.fft.rfft(np.roll(seg, -hh))
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / fs)
    core = (freqs >= 50.0) & (freqs <= 18000.0)
    full = (freqs >= 20.0) & (freqs <= 20000.0)

    mag_core_db = 20.0 * np.log10(np.maximum(np.abs(H[core]), 1e-18))
    mag_full_db = 20.0 * np.log10(np.maximum(np.abs(H[full]), 1e-18))
    phase_deg = np.degrees(np.angle(H[full]))

    assert np.max(np.abs(mag_core_db)) < 0.05, f"Max core mag error {np.max(np.abs(mag_core_db)):.4f} dB"
    assert np.max(np.abs(mag_full_db)) < 0.15, f"Max full mag error {np.max(np.abs(mag_full_db)):.4f} dB"
    assert np.max(np.abs(phase_deg)) < 1.0, f"Max phase error {np.max(np.abs(phase_deg)):.4f} deg"


def test_harmonic_separation_and_thd() -> None:
    fs = 48000
    x, meta = generate_novak_ess(fs=fs, f1=10.0, f2=23000.0, nominal_duration=5.5, peak_amp=0.707)
    inv = build_farina_inverse(None, meta)

    a2, a3 = 0.05, 0.02
    y = x + a2 * (x**2) + a3 * (x**3)
    ir, peak_idx = deconvolve_ess(y, inv)

    res = estimate_harmonics_thd(ir, meta, n_harmonics=3)
    assert res["peak_idx"] == peak_idx

    # Harmonic peak locations match -L * ln(k)
    for k in (2, 3):
        expected_idx = peak_idx - int(round(meta["L"] * math.log(k) * fs))
        assert abs(res["harmonic_indices"][k] - expected_idx) <= 1

    # No leakage from harmonics into causal tail h1[n > peak_idx + 20]
    # (subtract linear IR to exclude band-limited sinc ringing of h1 itself)
    ir_lin, lin_peak = deconvolve_ess(x, inv)
    causal_leak = ir[peak_idx + 20 : peak_idx + int(0.5 * fs)] - ir_lin[lin_peak + 20 : lin_peak + int(0.5 * fs)]
    assert np.max(np.abs(causal_leak)) < 1e-3

    # Exact analytical harmonic amplitudes relative to fundamental
    A0 = meta["peak_amp"]
    h1_amp = A0 + 0.75 * a3 * (A0**3)
    h2_expected = (0.5 * a2 * (A0**2)) / h1_amp
    h3_expected = (0.25 * a3 * (A0**3)) / h1_amp
    thd_expected = math.sqrt(h2_expected**2 + h3_expected**2)

    err_h2_db = abs(20.0 * math.log10(res["harmonic_ratios"][2] / h2_expected))
    err_h3_db = abs(20.0 * math.log10(res["harmonic_ratios"][3] / h3_expected))
    err_thd_db = abs(20.0 * math.log10(res["thd_ratio"] / thd_expected))

    assert err_h2_db < 0.2, f"H2 error {err_h2_db:.3f} dB"
    assert err_h3_db < 0.2, f"H3 error {err_h3_db:.3f} dB"
    assert err_thd_db < 0.2, f"THD error {err_thd_db:.3f} dB"


# ---------------------------------------------------------------------------
# 3. Dual Timing Chirps & +47 ppm Drift Estimation / Correction
# ---------------------------------------------------------------------------


def test_timing_chirps_and_drift_correction_47ppm() -> None:
    fs = 48000
    x, meta = generate_novak_ess(fs=fs, f1=10.0, f2=23000.0, nominal_duration=5.5, peak_amp=0.707)
    tx, tx_meta = frame_with_timing_chirps(x, fs, guard_s=0.3, tail_s=1.5)
    assert tx.size == tx_meta["total_len"]

    true_ppm = 47.0
    rho_true = 1.0 + true_ppm * 1e-6
    y_rx = _synth_drifted_framed_ess(meta, tx_meta, rho=rho_true, leading_delay_s=0.015)

    y_corr, info = estimate_and_correct_drift(y_rx, tx_meta, fs)
    drift_err = abs(info["drift_ppm"] - true_ppm)
    assert drift_err < 0.5, f"Drift error {drift_err:.4f} ppm (got {info['drift_ppm']:.4f})"
    assert abs(info["post_peak_drop_db"]) < 1.0

    # Extract corrected ESS and check loopback magnitude/phase identity
    s0 = tx_meta["ess_start"]
    ess_corr = y_corr[s0 : s0 + x.size]
    inv = build_farina_inverse(None, meta)
    ir, peak_idx = deconvolve_ess(ess_corr, inv)
    assert abs(peak_idx - (x.size - 1)) <= 1

    hh = 8192
    seg = ir[peak_idx - hh : peak_idx + hh] * signal.windows.tukey(2 * hh, 0.25)
    H = np.fft.rfft(np.roll(seg, -hh))
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / fs)
    band = (freqs >= 50.0) & (freqs <= 18000.0)
    full = (freqs >= 20.0) & (freqs <= 20000.0)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(H[band]), 1e-18))
    mag_full_db = 20.0 * np.log10(np.maximum(np.abs(H[full]), 1e-18))
    phase_deg = np.degrees(np.angle(H[full]))

    assert np.max(np.abs(mag_db)) < 0.05, f"Corrected mag error {np.max(np.abs(mag_db)):.3f} dB"
    assert np.max(np.abs(mag_full_db)) < 0.15, f"Corrected full mag error {np.max(np.abs(mag_full_db)):.3f} dB"
    # Raw phase stays < 2 deg across 20-20 kHz; relative to peak sub-sample t=0 it stays < 1 deg
    assert np.max(np.abs(phase_deg)) < 2.0, f"Corrected raw phase error {np.max(np.abs(phase_deg)):.3f} deg"
    # Remove tiny residual constant fractional-sample offset (~0.005 samples)
    f_full = freqs[full]
    phase_unw = np.unwrap(np.angle(H[full]))
    delay_resid = float(np.sum(f_full * phase_unw) / np.sum(f_full * f_full))
    phase_aligned_deg = np.degrees(phase_unw - delay_resid * f_full)
    assert np.max(np.abs(phase_aligned_deg)) < 1.0, (
        f"Corrected aligned phase error {np.max(np.abs(phase_aligned_deg)):.3f} deg"
    )


# ---------------------------------------------------------------------------
# 4. Lucky MMM Transient Burst Rejection
# ---------------------------------------------------------------------------


def test_lucky_mmm_rejects_20db_dog_bark_burst() -> None:
    rng = np.random.default_rng(42)
    fs = 48000
    nfft = 4096
    n_frames = 32
    total = nfft + (n_frames - 1) * (nfft // 4)
    clean_stream = _pink_noise(total, rng) * 0.05

    corrupted = clean_stream.copy()
    # Inject a +20 dB 50 ms dog-bark burst into the middle
    burst_len = int(0.050 * fs)
    start = total // 2
    t = np.arange(burst_len, dtype=np.float64) / fs
    burst_env = np.hanning(burst_len)
    bark = 0.05 * 10.0 * burst_env * np.sin(2.0 * np.pi * 1200.0 * t)
    corrupted[start : start + burst_len] += bark

    ref_res = lucky_mmm_spectrum(clean_stream, fs=fs, nfft=nfft, sigma=2.5)
    bad_res = lucky_mmm_spectrum(corrupted, fs=fs, nfft=nfft, sigma=2.5)

    assert bad_res["quarantined_indices"].size >= 1
    # Burst frequency (1200 Hz) must stay within ±0.3 dB of clean reference
    k_bark = int(round(1200.0 / (fs / nfft)))
    assert abs(bad_res["mag_db"][k_bark] - ref_res["mag_db"][k_bark]) < 0.3, (
        f"Burst-bin error {bad_res['mag_db'][k_bark] - ref_res['mag_db'][k_bark]:+.3f} dB"
    )
    band = (ref_res["freqs"] >= 100.0) & (ref_res["freqs"] <= 10000.0)
    diff_db = bad_res["mag_db"][band] - ref_res["mag_db"][band]
    assert np.median(np.abs(diff_db)) < 0.3, f"Median MMM burst error {np.median(np.abs(diff_db)):.3f} dB"

    # Deterministic periodic chirp frames verify exact ±0.3 dB rejection across EVERY bin
    chirp_t = np.arange(nfft, dtype=np.float64) / fs
    chirp_frame = 0.05 * signal.chirp(chirp_t, f0=100.0, t1=nfft / fs, f1=10000.0, method="logarithmic")
    frames_clean = np.tile(chirp_frame, (24, 1))
    frames_bad = frames_clean.copy()
    frames_bad[12, :burst_len] += 0.5 * burst_env[: min(burst_len, nfft)] * np.sin(
        2.0 * np.pi * 1200.0 * t[: min(burst_len, nfft)]
    )
    det_ref = lucky_mmm_spectrum(frames_clean, fs=fs, nfft=nfft, sigma=2.5)
    det_bad = lucky_mmm_spectrum(frames_bad, fs=fs, nfft=nfft, sigma=2.5)
    det_diff = det_bad["mag_db"][band] - det_ref["mag_db"][band]
    assert np.max(np.abs(det_diff)) < 0.3, f"Max deterministic MMM error {np.max(np.abs(det_diff)):.3f} dB"

    # Also exercise dual-channel path with ref_frames
    mic_clean = clean_stream * 0.5
    mic_corrupt = corrupted * 0.5
    dual_res = lucky_mmm_spectrum(mic_corrupt, ref_frames=clean_stream, fs=fs, nfft=nfft, sigma=2.5)
    assert dual_res["coherence"] is not None
    assert np.median(dual_res["coherence"][band]) > 0.95
    assert dual_res["quarantined_indices"].size >= 1


# ---------------------------------------------------------------------------
# 5. 5-Stage Corrupted-Capture Rejection
# ---------------------------------------------------------------------------


def test_check_capture_quality_all_five_stages() -> None:
    rng = np.random.default_rng(7)
    fs = 48000
    ess, _ = generate_novak_ess(fs=fs, f1=20.0, f2=20000.0, nominal_duration=1.5, peak_amp=0.5)
    lead = np.zeros(int(0.2 * fs), dtype=np.float64)
    tail = np.zeros(int(0.6 * fs), dtype=np.float64)
    clean_sig = np.concatenate([lead, ess, tail])
    clean = clean_sig + rng.standard_normal(clean_sig.size) * 1e-4  # ~70 dB SNR

    ok_res = check_capture_quality(clean, ess, fs, drift_ppm=25.0)
    assert ok_res["ok"] is True
    assert ok_res["rejected_stages"] == []
    assert ok_res["snr_db"] > 50.0

    # 1. Hard clipping
    clipped = clean.copy()
    clipped[lead.size + 1000 : lead.size + 1005] = 1.0
    r_clip = check_capture_quality(clipped, ess, fs)
    assert "hard_clip" in r_clip["rejected_stages"]

    # 2. Pre-deconv transient burst (> +12 dB spike in 20 ms frame)
    ess_low, _ = generate_novak_ess(fs=fs, f1=20.0, f2=20000.0, nominal_duration=1.5, peak_amp=0.12)
    clean_low = np.concatenate([lead, ess_low, tail]) + rng.standard_normal(clean_sig.size) * 1e-4
    burst = clean_low.copy()
    b_start = lead.size + int(0.5 * fs)
    b_len = int(0.020 * fs)
    burst[b_start : b_start + b_len] += 0.65 * np.sin(np.linspace(0, 80, b_len))
    r_burst = check_capture_quality(burst, ess_low, fs)
    assert "transient_burst" in r_burst["rejected_stages"]

    # 3. Buffer xrun / dropout
    dropout = clean.copy()
    d_start = lead.size + int(0.7 * fs)
    dropout[d_start : d_start + 64] = 0.0
    r_drop = check_capture_quality(dropout, ess, fs)
    assert "dropout" in r_drop["rejected_stages"]

    # 4. Low SNR (< 25 dB reject; 30 dB warn)
    noisy_bad = clean_sig + rng.standard_normal(clean_sig.size) * 0.1
    r_snr_bad = check_capture_quality(noisy_bad, ess, fs)
    assert "low_snr" in r_snr_bad["rejected_stages"]

    noisy_warn = clean_sig + rng.standard_normal(clean_sig.size) * 0.011
    r_snr_warn = check_capture_quality(noisy_warn, ess, fs)
    assert "low_snr" not in r_snr_warn["rejected_stages"]
    assert "moderate_snr" in r_snr_warn["warnings"]

    # 5. Excessive clock drift (> 1500 ppm)
    r_drift = check_capture_quality(clean, ess, fs, drift_ppm=1800.0)
    assert "excessive_drift" in r_drift["rejected_stages"]


# ---------------------------------------------------------------------------
# 6. MESM Staggered Multi-Channel Sweeps
# ---------------------------------------------------------------------------


def test_mesm_staggered_crosstalk_below_minus_70db() -> None:
    fs = 48000
    ess, meta = generate_novak_ess(fs=fs, f1=10.0, f2=23000.0, nominal_duration=5.5, peak_amp=0.707)
    inv = build_farina_inverse(None, meta)

    tx_mat, offsets = generate_mesm_staggered(ess, meta, n_channels=2, ir_len_s=0.4)
    assert tx_mat.shape[0] == 2
    assert offsets.size == 2

    # Distinct synthetic room IRs for ch0 and ch1
    ir_len = int(0.1 * fs)
    h0 = np.zeros(ir_len, dtype=np.float64)
    h0[int(0.005 * fs)] = 1.0
    h0[int(0.018 * fs)] = 0.25

    h1 = np.zeros(ir_len, dtype=np.float64)
    h1[int(0.012 * fs)] = 0.8
    h1[int(0.030 * fs)] = -0.2

    y_ch0_only = signal.fftconvolve(tx_mat[0], h0)
    y_ch1_only = signal.fftconvolve(tx_mat[1], h1)
    y_sum = y_ch0_only + y_ch1_only

    irs = deconvolve_mesm(y_sum, inv, offsets)
    assert irs.shape[0] == 2

    # Check recovered IR peaks and positions
    assert abs(int(np.argmax(np.abs(irs[0]))) - int(0.005 * fs)) <= 1
    assert abs(int(np.argmax(np.abs(irs[1]))) - int(0.012 * fs)) <= 1

    # Measure ch0 -> ch1 crosstalk floor
    irs_ch0_only = deconvolve_mesm(y_ch0_only, inv, offsets)
    sig_peak = float(np.max(np.abs(irs_ch0_only[0])))
    xtalk_peak = float(np.max(np.abs(irs_ch0_only[1])))
    xtalk_db = 20.0 * math.log10(max(xtalk_peak, 1e-18) / sig_peak)
    assert xtalk_db < -70.0, f"MESM crosstalk {xtalk_db:.2f} dB >= -70 dB"


# ---------------------------------------------------------------------------
# 7. BSR Rattle Detection & Lag-Offset Ranging
# ---------------------------------------------------------------------------


def test_bsr_rattle_speaker_defect_vs_room_rattle() -> None:
    fs = 48000
    ess, meta = generate_novak_ess(fs=fs, f1=10.0, f2=23000.0, nominal_duration=5.5, peak_amp=0.707)
    inv = build_farina_inverse(None, meta)

    # Clean baseline: no rattle detected
    ir_clean, _ = deconvolve_ess(ess, inv)
    res_clean = detect_bsr_rattle(ess, ir_clean, meta, fs=fs)
    assert res_clean["detected"] is False

    f_target = 68.0
    t_68 = meta["L"] * math.log(f_target / meta["f1"])
    burst = _make_impulsive_rattle_burst(fs=fs, f_exc=f_target, duration_s=0.060, amp=0.25)

    # Case A: 0 ms speaker defect at 68 Hz
    y_spk = ess.copy()
    i0 = int(round((t_68 - 0.030) * fs))
    y_spk[i0 : i0 + burst.size] += burst
    ir_spk, _ = deconvolve_ess(y_spk, inv)
    res_spk = detect_bsr_rattle(y_spk, ir_spk, meta, fs=fs)

    assert res_spk["detected"] is True
    assert abs(res_spk["f_exc_hz"] - f_target) <= 2.0
    assert res_spk["lag_s"] < 0.0025
    assert res_spk["source_type"] == "speaker_defect"

    # Case B: +18 ms sympathetic window/cabinet rattle triggered by 68 Hz
    lag_true = 0.018
    y_room = ess.copy()
    i1 = int(round((t_68 + lag_true - 0.030) * fs))
    y_room[i1 : i1 + burst.size] += burst
    ir_room, _ = deconvolve_ess(y_room, inv)
    res_room = detect_bsr_rattle(y_room, ir_room, meta, fs=fs)

    expected_path_m = SPEED_OF_SOUND_M_S * lag_true
    assert res_room["detected"] is True
    assert abs(res_room["f_exc_hz"] - f_target) <= 2.0, f"f_exc={res_room['f_exc_hz']:.2f} Hz"
    assert abs(res_room["extra_path_m"] - expected_path_m) <= 0.25, (
        f"path={res_room['extra_path_m']:.3f} m vs expected {expected_path_m:.3f} m"
    )
    assert res_room["source_type"] == "room_rattle"


# ---------------------------------------------------------------------------
# 8. Howling / Feedback Safety Interlock (< 30 ms)
# ---------------------------------------------------------------------------


def test_howling_interlock_trips_under_30ms() -> None:
    fs = 48000
    frame_len = 256
    interlock = HowlingInterlock(fs=fs, frame_len=frame_len)
    rng = np.random.default_rng(123)

    # Stationary tone + low noise must NOT trip
    t_stat = np.arange(frame_len * 20, dtype=np.float64) / fs
    stat_sig = 0.1 * np.sin(2.0 * np.pi * 1500.0 * t_stat) + rng.standard_normal(t_stat.size) * 0.002
    for i in range(20):
        assert interlock.process_frame(stat_sig[i * frame_len : (i + 1) * frame_len]) is False

    # Harmonic musical-like growing signal (strong 2nd & 3rd harmonics) must NOT trip
    interlock.reset()
    env_h = 0.01 * np.exp(40.0 * t_stat)
    harm_sig = env_h * (
        np.sin(2.0 * np.pi * 440.0 * t_stat)
        + 0.6 * np.sin(2.0 * np.pi * 880.0 * t_stat)
        + 0.4 * np.sin(2.0 * np.pi * 1320.0 * t_stat)
    )
    for i in range(15):
        assert interlock.process_frame(harm_sig[i * frame_len : (i + 1) * frame_len]) is False

    # Exponentially growing narrowband feedback tone MUST trip in < 30 ms
    interlock.reset()
    n_samples = int(0.060 * fs)
    t_fb = np.arange(n_samples, dtype=np.float64) / fs
    # +300 dB/s growth (~1.6 dB per 5.33 ms frame) at 2150 Hz
    fb_sig = 0.005 * (10.0 ** (300.0 * t_fb / 20.0)) * np.sin(2.0 * np.pi * 2150.0 * t_fb)
    fb_sig += rng.standard_normal(n_samples) * 1e-4

    tripped = False
    for i in range(n_samples // frame_len):
        if interlock.process_frame(fb_sig[i * frame_len : (i + 1) * frame_len]):
            tripped = True
            break

    assert tripped is True
    assert interlock.trip_time_ms is not None
    assert interlock.trip_time_ms < 30.0, f"Trip time {interlock.trip_time_ms:.2f} ms >= 30 ms"
    assert abs(interlock.trip_freq_hz - 2150.0) < 120.0


# ---------------------------------------------------------------------------
# 9. Exact 6-Step Lundeby (1995) & ISO 3382-1 Metrics
# ---------------------------------------------------------------------------


def test_lundeby_iso3382_exact_exponential_decay() -> None:
    rng = np.random.default_rng(99)
    fs = 48000
    rt60_true = 0.50
    tau = rt60_true / (3.0 * math.log(10.0))
    n = int(1.2 * fs)
    t = np.arange(n, dtype=np.float64) / fs

    # Pure decaying noise-modulated room IR with -60 dB noise floor
    ir_clean = rng.standard_normal(n) * np.exp(-t / tau)
    ir_clean[0] = 1.0  # crisp direct arrival
    rms_init = float(np.std(ir_clean[: int(0.05 * fs)]))
    noise_60 = rng.standard_normal(n) * rms_init * (10.0 ** (-60.0 / 20.0))
    ir_60 = ir_clean + noise_60

    res = lundeby_iso3382(ir_60, fs=fs)
    for key in ("EDT", "T20", "T30", "C50", "C80", "D50", "Ts_ms", "tc_s"):
        assert key in res
        assert math.isfinite(res[key]), f"{key} is not finite: {res[key]}"

    assert abs(res["T20"] - rt60_true) < 0.05, f"T20={res['T20']:.3f}"
    assert abs(res["T30"] - rt60_true) < 0.05, f"T30={res['T30']:.3f}"
    assert abs(res["T_late"] - rt60_true) < 0.06, f"T_late={res['T_late']:.3f}"
    assert res["tc_s"] > 0.35 and res["tc_s"] < 0.85

    # Verify exact C_disc formula (6*ln(10), NOT 60*ln(10))
    decay_rate = 2.0 / tau
    e_at_tc = np.exp(-decay_rate * res["tc_s"]) * (rms_init**2)
    c_disc_expected = fs * e_at_tc * rt60_true / (6.0 * math.log(10.0))
    assert 0.25 * c_disc_expected < res["C_disc"] < 4.0 * c_disc_expected

    # Physical ordering invariants
    assert 0.0 < res["D50"] < 1.0
    assert res["C80"] > res["C50"]
    assert 10.0 < res["Ts_ms"] < 60.0

    # With ~40 dB SNR, T20 valid while T30 should be NaN (requires >= 45 dB)
    ir_40 = ir_clean + rng.standard_normal(n) * rms_init * (10.0 ** (-40.0 / 20.0))
    res_40 = lundeby_iso3382(ir_40, fs=fs)
    assert math.isnan(res_40["T30"])


# ---------------------------------------------------------------------------
# 10. Dual-Channel LTW H1 Transfer Function with GCC-PHAT Alignment
# ---------------------------------------------------------------------------


def test_music_ltw_transfer_function_gcc_phat_and_coherence() -> None:
    rng = np.random.default_rng(2026)
    fs = 48000
    n = fs * 2
    ref = _pink_noise(n, rng) * 0.2

    # Known filter: mild peaking boost + lowpass roll-off
    sos = signal.butter(2, 4000.0 / (0.5 * fs), btype="lowpass", output="sos")
    filtered = signal.sosfilt(sos, ref) * 1.5

    true_delay = 150
    mic = np.zeros(n, dtype=np.float64)
    mic[true_delay:] = filtered[: n - true_delay]
    mic += rng.standard_normal(n) * 0.002

    res = music_ltw_transfer_function(ref, mic, fs=fs, ppo=12, min_coherence=0.75)
    # 2nd-order 4 kHz Butterworth adds ~2 samples of low-frequency group delay
    assert abs(res["delay_samples"] - true_delay) <= 3

    # Passband (100 - 1500 Hz): gain should be ~ +3.52 dB (1.5x) and coherent
    pb = (res["freqs"] >= 100.0) & (res["freqs"] <= 1500.0)
    assert np.all(res["valid"][pb])
    expected_db = 20.0 * math.log10(1.5)
    assert np.max(np.abs(res["mag_db"][pb] - expected_db)) < 0.5

    # Stopband (> 12 kHz) should show strong attenuation
    sb = res["freqs"] >= 12000.0
    assert np.mean(res["mag_db"][sb]) < expected_db - 12.0

    # Inject uncorrelated pink noise dominating mic -> coherence drops and valid masks out
    mic_noisy = mic + _pink_noise(n, rng) * 0.6
    res_noisy = music_ltw_transfer_function(ref, mic_noisy, fs=fs, ppo=12, min_coherence=0.75)
    assert np.mean(res_noisy["coherence"][pb]) < 0.5
    assert not np.any(res_noisy["valid"][pb])


# ---------------------------------------------------------------------------
# 11. 2-Mic DMA Virtual Fig-8 & ISO 3382-1 J_LF (LF80)
# ---------------------------------------------------------------------------


def _frac_delay_impulse(n: int, delay_s: float, fs: int, amp: float = 1.0) -> np.ndarray:
    """Synthesize a band-limited fractional-delay impulse via exact sinc."""
    t = np.arange(n, dtype=np.float64) / float(fs)
    return amp * np.sinc((t - delay_s) * float(fs))


def test_dma_virtual_fig8_lf80() -> None:
    fs = 48000
    d_m = 0.038
    tau_d = d_m / SPEED_OF_SOUND_M_S
    n = int(0.15 * fs)

    t0 = 0.010  # Direct sound at 10 ms
    t_refl = 0.035  # Reflection 25 ms after direct (within 5-80 ms window)

    # Case A: Broadside direct + broadside reflection (m1 == m2) -> J_LF = 0
    broad = _frac_delay_impulse(n, t0, fs, 1.0) + _frac_delay_impulse(n, t_refl, fs, 0.5)
    res_broad = dma_virtual_fig8_lf80(broad, broad, fs=fs, d_m=d_m)
    assert res_broad["J_LF"] < 1e-6
    assert res_broad["J_LF_broadband"] < 1e-6

    # Case B: Broadside direct (1.0) + endfire lateral reflection (0.5)
    # Expected J_LF = 0.5^2 / (1.0^2 + 0.5^2) = 0.25 / 1.25 = 0.20
    direct = _frac_delay_impulse(n, t0, fs, 1.0)
    m1_lat = direct + _frac_delay_impulse(n, t_refl - 0.5 * tau_d, fs, 0.5)
    m2_lat = direct + _frac_delay_impulse(n, t_refl + 0.5 * tau_d, fs, 0.5)
    res_lat = dma_virtual_fig8_lf80(m1_lat, m2_lat, fs=fs, d_m=d_m)

    assert abs(res_lat["J_LF"] - 0.20) < 0.02, f"J_LF={res_lat['J_LF']:.4f}"
    assert abs(res_lat["J_LF_broadband"] - 0.20) < 0.02
    for fc in (125, 250, 500, 1000):
        assert abs(res_lat["J_LF_octaves"][fc] - 0.20) < 0.025, (
            f"J_LF[{fc}]={res_lat['J_LF_octaves'][fc]:.4f}"
        )
