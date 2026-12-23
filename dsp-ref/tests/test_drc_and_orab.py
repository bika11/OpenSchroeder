# SPDX-License-Identifier: MIT OR Apache-2.0
"""Comprehensive verification suite for drc.py, orab.py, and golden fixtures."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from openschroeder_ref.drc import (
    abx_binomial_p,
    anchor_target_curve,
    biquad_mag_db,
    cepstrum_min_phase_split,
    erb_cam,
    fazenda_decay_limit,
    fdw_response,
    fit_peq_biquads,
    iso226_2023_loudness_delta,
    nmp_null_mask,
    optimize_apf_crossover,
    rbj_biquad_coeffs,
    roex_excitation_pattern,
    room_knowledge_pct,
    solve_minimax_fir_clarabel,
    spatial_rms_average,
    synthesize_mixed_phase_fir,
    virtual_bass_chebyshev,
    water_filling_boost_budget,
)
from openschroeder_ref.orab import verify_and_read_orab, write_orab_bundle

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_spatial_rms_and_room_knowledge() -> None:
    m1 = np.array([1.0, 2.0, 4.0])
    m2 = np.array([3.0, 2.0, 0.0])
    rms = spatial_rms_average([m1, m2])
    expected = np.sqrt(0.5 * (m1**2 + m2**2))
    assert np.allclose(rms, expected, rtol=1e-12)

    # Zero-weight fallback stays finite and exact
    rms_w = spatial_rms_average([m1, m2], weights=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    assert np.allclose(rms_w, [1.0, 2.0, 0.0], atol=1e-12)

    # Room knowledge hits >= 90% iff marginal RMS delta <= 0.3 dB
    base = np.ones(16)
    small_change = base * (10.0 ** (0.2 / 20.0))
    big_change = base * (10.0 ** (1.5 / 20.0))
    assert room_knowledge_pct([base]) == 0.0
    assert room_knowledge_pct([base, small_change]) >= 90.0
    assert room_knowledge_pct([base, big_change]) < 90.0


def test_fdw_response_unit_impulse() -> None:
    fs = 48000.0
    ir = np.zeros(8192)
    ir[2048] = 1.0
    freqs = np.geomspace(20.0, 20000.0, 64)
    resp = fdw_response(ir, peak_idx=2048, fs=fs, freqs=freqs, n_cycles=15.0, alpha=0.25)
    assert np.allclose(np.abs(resp), 1.0, atol=1e-12)
    assert np.allclose(np.angle(resp), 0.0, atol=1e-12)


def test_cepstrum_roundtrip_and_nmp_null_mask() -> None:
    fs = 48000.0
    f0 = 1000.0
    r = 1.05
    w0 = 2.0 * np.pi * f0 / fs
    b_nmp = np.array([1.0, -2.0 * r * np.cos(w0), r * r])
    sos = butter(2, 6000.0, btype="lowpass", fs=fs, output="sos")
    imp = np.zeros(512)
    imp[0] = 1.0
    ir = np.convolve(sosfilt(sos, imp), b_nmp)[:512]

    n_fft = 8192
    h_spec = np.fft.fft(ir, n=n_fft)
    h_min, h_ex = cepstrum_min_phase_split(ir, n_fft=n_fft)
    half = n_fft // 2 + 1
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    mag_spec = np.abs(h_spec[:half])
    mag_min = np.abs(h_min[:half])
    active = mag_spec >= 1e-6 * float(np.max(mag_spec))
    err_db = np.abs(
        20.0 * np.log10(mag_min[active]) - 20.0 * np.log10(mag_spec[active])
    )
    assert np.max(err_db) < 1e-4
    assert np.allclose(np.abs(h_ex[:half][active]), 1.0, atol=1e-4)

    mask = nmp_null_mask(freqs, h_spec[:half], h_min[:half])
    assert mask[np.argmin(np.abs(freqs - f0))] < 0.1
    assert mask[np.argmin(np.abs(freqs - 2500.0))] > 0.8

    # Spatial variance > 4 dB inhibits boost
    mask_sp = nmp_null_mask(
        freqs, h_min[:half], h_min[:half], spatial_std_db=np.full_like(freqs, 8.0)
    )
    assert np.all(mask_sp < 0.01)


def test_erb_roex_and_fazenda() -> None:
    assert abs(erb_cam(0.0)) < 1e-12
    assert 15.0 < erb_cam(1000.0) < 16.5
    assert np.isclose(fazenda_decay_limit(63.0), 0.51, rtol=1e-12)
    assert np.isclose(fazenda_decay_limit(250.0), 0.12, rtol=1e-12)
    assert fazenda_decay_limit(63.0) > fazenda_decay_limit(125.0) > fazenda_decay_limit(250.0)

    freqs = np.geomspace(20.0, 20000.0, 256)
    cam, exc = roex_excitation_pattern(freqs, np.ones_like(freqs))
    assert np.allclose(np.diff(cam), np.diff(cam)[0], atol=1e-6)
    assert np.allclose(exc, 1.0, atol=1e-6)


def test_water_filling_excursion_and_null_guard() -> None:
    freqs = np.geomspace(15.0, 1000.0, 128)
    h_mag = np.ones_like(freqs)
    null_idx = int(np.argmin(np.abs(freqs - 120.0)))
    h_mag[null_idx] = 0.05  # deep null (-26 dB)
    alloc = water_filling_boost_budget(freqs, h_mag, f_speaker_hz=45.0, p_budget=1.0)
    assert np.isclose(np.sum(alloc), 1.0, rtol=1e-9)
    assert alloc[null_idx] == 0.0
    assert alloc[freqs < 25.0].max() < alloc[freqs > 200.0].mean() * 0.1


def test_target_anchoring_and_biquad_accuracy() -> None:
    freqs = np.geomspace(20.0, 20000.0, 200)
    mag_db = np.zeros_like(freqs)
    mag_db[freqs < 100.0] = 6.0  # room bump
    target_shape = np.zeros_like(freqs)
    offset, anchored, preamp = anchor_target_curve(freqs, mag_db, target_shape)
    assert offset > 0.0  # pulls target up toward bump less aggressively than symmetric
    assert np.allclose(anchored, target_shape + offset)
    assert preamp <= -0.5

    # Biquad stability stress test: 20 Hz @ 96 kHz
    fs = 96000.0
    b0, b1, b2, a0, a1, a2 = rbj_biquad_coeffs("pk", 20.0, 6.0, 4.0, fs)
    assert a0 == 1.0
    f_chk = np.array([10.0, 20.0, 40.0, 1000.0, 20000.0])
    mag_safe = biquad_mag_db(b0, b1, b2, a1, a2, f_chk, fs)
    z1 = np.exp(-1j * 2.0 * np.pi * f_chk / fs)
    h_ref = (b0 + b1 * z1 + b2 * z1 * z1) / (1.0 + a1 * z1 + a2 * z1 * z1)
    assert np.max(np.abs(mag_safe - 20.0 * np.log10(np.abs(h_ref)))) < 0.02
    assert abs(mag_safe[1] - 6.0) < 0.01

    for kind in ("lsc", "hsc", "apf1", "apf2"):
        c = rbj_biquad_coeffs(kind, 120.0, 3.0, 0.707, fs)
        assert len(c) == 6 and c[3] == 1.0 and np.all(np.isfinite(c))


def test_fit_peq_respects_nmp_null_mask() -> None:
    fs = 48000.0
    freqs = np.geomspace(25.0, 10000.0, 200)
    # One positive peak at 80 Hz (+8 dB) and one sharp NMP null at 140 Hz (-10 dB)
    mag_db = (
        8.0 * np.exp(-0.5 * (np.log2(freqs / 80.0) / 0.12) ** 2)
        - 10.0 * np.exp(-0.5 * (np.log2(freqs / 140.0) / 0.06) ** 2)
    )
    target_db = np.zeros_like(freqs)
    boost_limit = np.full_like(freqs, 3.0)
    boost_limit[np.abs(np.log2(freqs / 140.0)) < 0.12] = 0.0

    bands = fit_peq_biquads(freqs, mag_db, target_db, boost_limit, max_bands=6, fs=fs)
    assert len(bands) >= 1
    eq_total = np.zeros_like(freqs)
    for b in bands:
        b0, b1, b2, _a0, a1, a2 = b["coeffs"]
        eq_total += biquad_mag_db(b0, b1, b2, a1, a2, freqs, fs)
    idx_null = int(np.argmin(np.abs(freqs - 140.0)))
    assert eq_total[idx_null] <= 0.5
    assert np.sqrt(np.mean((mag_db + eq_total - target_db) ** 2)) < np.sqrt(np.mean(mag_db**2))


def test_optimize_apf_crossover_wrap_free() -> None:
    fs = 48000.0
    freqs = np.geomspace(20.0, 300.0, 160)
    b0, b1, b2, _a0, a1, a2 = rbj_biquad_coeffs("apf2", 85.0, 0.0, 0.85, fs)
    z1 = np.exp(-1j * 2.0 * np.pi * freqs / fs)
    apf_phase = np.angle((b0 + b1 * z1 + b2 * z1 * z1) / (1.0 + a1 * z1 + a2 * z1 * z1))
    phi_mb = np.zeros_like(freqs)
    # Inverted polarity + APF lag on sub
    phi_sub = np.angle(np.exp(1j * (np.pi - apf_phase)))
    res = optimize_apf_crossover(freqs, phi_mb, phi_sub, fc_hz=80.0, fs=fs)
    assert res["polarity"] == -1
    assert res["coherence"] > 0.99


def test_mixed_phase_fir_pre_ringing_gate() -> None:
    fs = 48000.0
    sos = butter(2, 200.0, btype="highpass", fs=fs, output="sos")
    imp = np.zeros(1024)
    imp[16] = 1.0
    ir = sosfilt(sos, imp)
    freqs = np.geomspace(20.0, 20000.0, 256)
    target_db = np.zeros_like(freqs)
    fir = synthesize_mixed_phase_fir(ir, target_db, freqs, fs=fs, n_taps=8192, peak_ms=30.0)
    assert fir.shape == (8192,)
    assert np.all(np.isfinite(fir))

    peak_amp = float(np.max(np.abs(fir)))
    n_p = int(round(0.030 * fs))
    pre_end = n_p - int(round(0.003 * fs))
    assert float(np.max(np.abs(fir[:pre_end]))) <= peak_amp * (10.0 ** (-30.0 / 20.0))
    max_spec = float(np.max(np.abs(np.fft.rfft(fir, n=16384))))
    assert max_spec <= 1.0 + 1e-9


def test_solve_minimax_fir_clarabel_socp() -> None:
    n_freqs = 64
    n_taps = 48
    omegas = np.linspace(0.0, np.pi, n_freqs)
    # 2 seats with mild room ripples
    h1 = 1.0 + 0.25 * np.exp(-1j * 3.0 * omegas)
    h2 = 1.0 + 0.20 * np.exp(-1j * 5.0 * omegas)
    h_seats = np.vstack([h1, h2])
    target_lin = np.full(n_freqs, 0.9)

    w = solve_minimax_fir_clarabel(h_seats, target_lin, n_taps=n_taps, max_boost_db=3.0)
    assert w.shape == (n_taps,)
    assert np.all(np.isfinite(w))

    # Verify hard frequency-domain boost ceiling <= +3 dB
    n_idx = np.arange(n_taps)
    c_resp = np.exp(-1j * omegas[:, None] * n_idx[None, :]) @ w
    max_gain = 10.0 ** (3.0 / 20.0)
    assert float(np.max(np.abs(c_resp))) <= max_gain + 1e-5


def test_iso226_virtual_bass_and_abx() -> None:
    freqs = np.array([31.5, 63.0, 125.0, 500.0, 1000.0, 4000.0, 10000.0])
    delta = iso226_2023_loudness_delta(freqs, play_phon=60.0, ref_phon=80.0)
    assert abs(delta[4]) < 1e-12  # exactly 0 dB at 1 kHz
    assert delta[0] > delta[1] > 0.0  # bass boost required at quiet level

    fs = 48000.0
    t = np.arange(4800, dtype=np.float64) / fs
    x = 0.5 * np.sin(2.0 * np.pi * 45.0 * t)
    y = virtual_bass_chebyshev(x, fs=fs, fc_hz=60.0)
    assert y.shape == x.shape and np.all(np.isfinite(y))
    # Verify harmonic energy generated at 90 Hz / 135 Hz
    spec = np.abs(np.fft.rfft(y * np.hanning(y.size)))
    f_fft = np.fft.rfftfreq(y.size, d=1.0 / fs)
    e_90 = spec[np.argmin(np.abs(f_fft - 90.0))]
    e_135 = spec[np.argmin(np.abs(f_fft - 135.0))]
    assert (e_90 + e_135) > 10.0

    # Exact one-sided binomial p-values
    assert np.isclose(abx_binomial_p(10, 10), 1.0 / 1024.0, rtol=1e-12)
    assert np.isclose(abx_binomial_p(0, 10), 1.0, rtol=1e-12)
    assert abx_binomial_p(15, 20) < 0.05


def test_orab_roundtrip_and_security(tmp_path: Path) -> None:
    fs = 48000
    rng = np.random.default_rng(7)
    ir_l = rng.normal(0.0, 0.2, 2048).astype(np.float32)
    ir_r = rng.normal(0.0, 0.2, 2048).astype(np.float32)
    p1 = tmp_path / "a.orab"
    p2 = tmp_path / "b.orab"
    kwargs = dict(
        manifest={"uuid": "test-uuid"},
        environment={"temperature_c": 21.0, "c0_mps": 343.8},
        speakers={"L": {"position_m": [1.0, 1.0, 1.0]}},
        rirs_by_channel={"L": ir_l, "R": ir_r},
        fs=fs,
        drc_correction={"preamp_db": -2.5},
        placement_trace={"grade_score": 88.0},
    )
    write_orab_bundle(p1, **kwargs)
    write_orab_bundle(p2, **kwargs)
    # Byte-for-byte deterministic output
    assert p1.read_bytes() == p2.read_bytes()

    loaded = verify_and_read_orab(p1)
    assert loaded["verified"] is True
    assert loaded["fs"] == fs
    for ch, orig in (("L", ir_l), ("R", ir_r)):
        err = orig.astype(np.float64) - loaded["rirs_by_channel"][ch]
        snr_db = 10.0 * np.log10(np.sum(orig.astype(np.float64) ** 2) / max(np.sum(err**2), 1e-30))
        assert snr_db > 120.0

    # Reject tampered SHA-256
    tampered = tmp_path / "tampered.orab"
    with zipfile.ZipFile(p1, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "environment.json":
                data = data.replace(b"21.0", b"22.0")
            zout.writestr(info, data)
    with pytest.raises(ValueError, match="SHA-256"):
        verify_and_read_orab(tampered)

    # Reject path traversal
    evil = tmp_path / "evil.orab"
    with zipfile.ZipFile(p1, "r") as zin, zipfile.ZipFile(evil, "w") as zout:
        for info in zin.infolist():
            zout.writestr(info, zin.read(info.filename))
        zout.writestr("../escape.txt", b"boom")
    with pytest.raises(ValueError, match="path-traversal"):
        verify_and_read_orab(evil)


def test_committed_golden_fixtures_valid() -> None:
    manifest_path = _REPO_ROOT / "tests" / "fixtures" / "golden_manifest.json"
    rooms_dir = _REPO_ROOT / "tests" / "fixtures" / "tier1_rooms"
    baseline_path = _REPO_ROOT / "tests" / "baselines" / "tier1_golden.json"
    orab_path = _REPO_ROOT / "tests" / "fixtures" / "sample_room.orab"

    assert manifest_path.is_file()
    assert baseline_path.is_file()
    assert orab_path.is_file()
    assert len(list(rooms_dir.glob("room_*.json"))) == 24

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["cepstral_nmp_zero"]["max_roundtrip_mag_err_db"] < 1e-4
    assert manifest["cepstral_nmp_zero"]["peq_boost_at_f0_db"] <= 0.5
    assert manifest["biquad_20hz_96khz"]["max_abs_diff_vs_complex_db"] < 0.02

    loaded = verify_and_read_orab(orab_path)
    assert loaded["verified"] is True
    assert set(loaded["rirs_by_channel"].keys()) == {"L", "R"}
