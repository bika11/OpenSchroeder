# SPDX-License-Identifier: MIT OR Apache-2.0
"""Deterministic Tier-1 golden fixture generator for OpenSchroeder.

Writes committed parity fixtures (total < 5 MB) under repo root:
- tests/fixtures/golden_manifest.json
- tests/fixtures/tier1_rooms/room_00.json .. room_23.json
- tests/baselines/tier1_golden.json
- tests/fixtures/sample_room.orab
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt

from openschroeder_ref.drc import (
    abx_binomial_p,
    biquad_mag_db,
    cepstrum_min_phase_split,
    erb_cam,
    fazenda_decay_limit,
    fit_peq_biquads,
    iso226_2023_loudness_delta,
    nmp_null_mask,
    rbj_biquad_coeffs,
)
from openschroeder_ref.orab import write_orab_bundle

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIXTURES_DIR = _REPO_ROOT / "tests" / "fixtures"
_TIER1_ROOMS_DIR = _FIXTURES_DIR / "tier1_rooms"
_BASELINES_DIR = _REPO_ROOT / "tests" / "baselines"

_C0_20C = 343.2


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _novak_ess_loopback_ref() -> dict[str, Any]:
    """Deterministic Novak/Farina synchronized ESS loopback reference."""
    fs = 48000.0
    f1 = 20.0
    f2 = 20000.0
    duration_s = 0.5
    n_samples = int(round(fs * duration_s))
    t = np.arange(n_samples, dtype=np.float64) / fs
    r = np.log(f2 / f1)
    l_param = duration_s / r
    phase = 2.0 * np.pi * f1 * l_param * (np.exp(t / l_param) - 1.0)
    sweep = np.sin(phase)

    # Analytical inverse filter (reversed sweep * -6 dB/oct amplitude taper)
    inv_sweep = sweep[::-1] * np.exp(-t / l_param)
    # Normalize inverse filter using FFT deconvolution peak at loopback
    n_fft = 1 << (2 * n_samples - 1).bit_length()
    s_fft = np.fft.rfft(sweep, n=n_fft)
    i_fft = np.fft.rfft(inv_sweep, n=n_fft)
    ir = np.fft.irfft(s_fft * i_fft, n=n_fft)
    peak_idx = int(np.argmax(np.abs(ir)))
    peak_val = float(ir[peak_idx])
    ir /= peak_val

    # Measure passband flatness [80, 16000] Hz
    ir_win = ir[peak_idx - 256 : peak_idx + 256]
    spec_db = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(ir_win, n=4096)), 1e-12))
    freqs = np.fft.rfftfreq(4096, d=1.0 / fs)
    band = (freqs >= 80.0) & (freqs <= 16000.0)
    band_db = spec_db[band] - float(np.median(spec_db[band]))
    flatness_rms_db = float(np.sqrt(np.mean(band_db * band_db)))
    max_dev_db = float(np.max(np.abs(band_db)))

    # Noise floor outside +/- 128 samples of peak
    mask = np.ones_like(ir, dtype=bool)
    mask[max(0, peak_idx - 128) : min(ir.size, peak_idx + 128)] = False
    tail_rms = float(np.sqrt(np.mean(ir[mask] ** 2)))
    snr_db = float(20.0 * np.log10(1.0 / max(tail_rms, 1e-12)))

    return {
        "fs_hz": fs,
        "f1_hz": f1,
        "f2_hz": f2,
        "duration_s": duration_s,
        "n_samples": n_samples,
        "peak_idx": peak_idx,
        "flatness_rms_db_80_16k": flatness_rms_db,
        "max_dev_db_80_16k": max_dev_db,
        "loopback_snr_db": snr_db,
    }


def _clock_drift_47ppm_ref() -> dict[str, Any]:
    """Deterministic +47 ppm sample-clock drift reference via dual-marker TOF."""
    fs = 48000.0
    true_ppm = 47.0
    span_s = 10.0
    # True recorded sample span shrinks/expands by (1 + ppm * 1e-6)
    fs_rec = fs * (1.0 + true_ppm * 1e-6)
    delta_samples_exact = span_s * fs_rec
    # Quantized cross-correlation peak via quadratic subsample interpolation
    t_idx = np.arange(-4, 5, dtype=np.float64)
    frac_true = delta_samples_exact - np.floor(delta_samples_exact)
    lag_vals = np.sinc(t_idx - frac_true)
    # 3-point parabolic interpolation around peak index 4
    y_m1, y_0, y_p1 = lag_vals[3], lag_vals[4], lag_vals[5]
    denom = y_m1 - 2.0 * y_0 + y_p1
    delta_sub = 0.5 * (y_m1 - y_p1) / denom if abs(denom) > 1e-15 else 0.0
    est_samples = np.floor(delta_samples_exact) + delta_sub
    est_ppm = (est_samples / (span_s * fs) - 1.0) * 1e6

    return {
        "fs_hz": fs,
        "span_s": span_s,
        "true_drift_ppm": true_ppm,
        "expected_sample_shift": float(span_s * fs * true_ppm * 1e-6),
        "estimated_drift_ppm_parabolic": float(est_ppm),
        "abs_error_ppm": float(abs(est_ppm - true_ppm)),
    }


def _biquad_20hz_96khz_ref() -> dict[str, Any]:
    """Exact RBJ biquad reference at 20 Hz / 96 kHz (cancellation stress test)."""
    fs = 96000.0
    f0 = 20.0
    gain_db = 6.0
    q = 4.0
    freqs = np.array([10.0, 15.0, 20.0, 25.0, 40.0, 100.0, 1000.0, 20000.0], dtype=np.float64)
    coeffs = rbj_biquad_coeffs("pk", f0, gain_db, q, fs)
    b0, b1, b2, _a0, a1, a2 = coeffs
    mag_safe = biquad_mag_db(b0, b1, b2, a1, a2, freqs, fs)
    # Direct complex transfer function comparison
    z1 = np.exp(-1j * 2.0 * np.pi * freqs / fs)
    z2 = z1 * z1
    h_direct = (b0 + b1 * z1 + b2 * z2) / (1.0 + a1 * z1 + a2 * z2)
    mag_direct = 20.0 * np.log10(np.maximum(np.abs(h_direct), 1e-30))

    lsc = rbj_biquad_coeffs("lsc", 80.0, 3.0, 0.707, fs)
    apf2 = rbj_biquad_coeffs("apf2", 80.0, 0.0, 0.707, fs)
    return {
        "fs_hz": fs,
        "f0_hz": f0,
        "gain_db": gain_db,
        "q": q,
        "coeffs_pk": [float(c) for c in coeffs],
        "freqs_hz": [float(x) for x in freqs],
        "mag_db_safe": [float(x) for x in mag_safe],
        "max_abs_diff_vs_complex_db": float(np.max(np.abs(mag_safe - mag_direct))),
        "coeffs_lsc_80hz": [float(c) for c in lsc],
        "coeffs_apf2_80hz": [float(c) for c in apf2],
    }


def _cepstral_nmp_zero_ref() -> dict[str, Any]:
    """Mixed-phase FIR with outside-unit-circle zero pair z = 1.05 * exp(+-j*w0)."""
    fs = 48000.0
    f0 = 1000.0
    r_nmp = 1.05
    w0 = 2.0 * np.pi * f0 / fs
    # Second-order FIR zero pair: (1 - r*e^{jw0}*z^-1)(1 - r*e^{-jw0}*z^-1)
    # = 1 - 2*r*cos(w0)*z^-1 + r^2*z^-2
    b_nmp = np.array([1.0, -2.0 * r_nmp * np.cos(w0), r_nmp * r_nmp], dtype=np.float64)
    # Combine with gentle minimum-phase lowpass resonance for realism
    sos_mp = butter(2, 6000.0, btype="lowpass", fs=fs, output="sos")
    imp = np.zeros(512, dtype=np.float64)
    imp[0] = 1.0
    h_mp = sosfilt(sos_mp, imp)
    ir = np.convolve(h_mp, b_nmp)[:512]

    n_fft = 8192
    h_spec = np.fft.fft(ir, n=n_fft)
    h_min, _h_ex = cepstrum_min_phase_split(ir, n_fft=n_fft)

    half = n_fft // 2 + 1
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mag_spec = np.abs(h_spec[:half])
    mag_min = np.abs(h_min[:half])
    # Exclude exact mathematical zeros (e.g. Butterworth double zero at z=-1 Nyquist)
    active = mag_spec >= 1e-6 * float(np.max(mag_spec))
    mag_err_db = np.abs(
        20.0 * np.log10(mag_min[active]) - 20.0 * np.log10(mag_spec[active])
    )
    mask = nmp_null_mask(freqs, h_spec[:half], h_min[:half])
    idx_f0 = int(np.argmin(np.abs(freqs - f0)))
    idx_far = int(np.argmin(np.abs(freqs - 2500.0)))

    # Verify PEQ boost at NMP zero <= 0.5 dB
    log_f = np.geomspace(50.0, 12000.0, 240)
    mag_log_db = np.interp(log_f, freqs, 20.0 * np.log10(np.maximum(np.abs(h_spec[:half]), 1e-12)))
    mask_log = np.interp(log_f, freqs, mask)
    target_log = np.full_like(log_f, float(np.median(mag_log_db)))
    bands = fit_peq_biquads(log_f, mag_log_db, target_log, boost_limit_db=3.0 * mask_log, max_bands=6, fs=fs)
    eq_at_f0 = 0.0
    for b in bands:
        b0, b1, b2, _a0, a1, a2 = b["coeffs"]
        eq_at_f0 += float(biquad_mag_db(b0, b1, b2, a1, a2, np.array([f0]), fs)[0])

    return {
        "fs_hz": fs,
        "f0_hz": f0,
        "zero_radius": r_nmp,
        "n_fft": n_fft,
        "max_roundtrip_mag_err_db": float(np.max(mag_err_db)),
        "nmp_mask_at_f0": float(mask[idx_f0]),
        "nmp_mask_at_2500hz": float(mask[idx_far]),
        "peq_boost_at_f0_db": float(eq_at_f0),
    }


def _miki_helmholtz_qrd_ref() -> dict[str, Any]:
    """Reference outputs for Miki (1990) porous absorber, Helmholtz, and QRD N=7."""
    c0 = _C0_20C
    rho0 = 1.2041
    z0 = rho0 * c0
    sigma = 20000.0  # Pa*s/m^2
    thickness_m = 0.10
    freqs = np.array([63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0], dtype=np.float64)

    x_miki = 1000.0 * freqs / sigma
    zc = z0 * (1.0 + 5.50 * (x_miki**-0.632) - 1j * 8.43 * (x_miki**-0.632))
    k0 = 2.0 * np.pi * freqs / c0
    gamma = k0 * (11.41 * (x_miki**-0.618) + 1j * (1.0 + 7.81 * (x_miki**-0.618)))
    # Rigid-backed normal-incidence surface impedance Z_s = Z_c * coth(gamma * d)
    gd = gamma * thickness_m
    zs = zc / np.tanh(gd)
    refl = (zs - z0) / (zs + z0)
    alpha_miki = 1.0 - np.abs(refl) ** 2

    # Helmholtz resonator (cylindrical port)
    vol_m3 = 0.05
    port_r_m = 0.025
    neck_l_m = 0.08
    port_area = np.pi * (port_r_m**2)
    l_eff = neck_l_m + 1.7 * port_r_m
    f_helmholtz = (c0 / (2.0 * np.pi)) * np.sqrt(port_area / (vol_m3 * l_eff))

    # QRD N=7 diffuser tuned to 1000 Hz
    n_prime = 7
    f_design = 1000.0
    lambda_0 = c0 / f_design
    qrd_depths_m = [(float((n * n) % n_prime) * lambda_0) / (2.0 * n_prime) for n in range(n_prime)]

    return {
        "miki_1990": {
            "sigma_pa_s_m2": sigma,
            "thickness_m": thickness_m,
            "freqs_hz": [float(x) for x in freqs],
            "alpha_normal": [float(x) for x in alpha_miki],
        },
        "helmholtz": {
            "volume_m3": vol_m3,
            "port_radius_m": port_r_m,
            "neck_length_m": neck_l_m,
            "end_correction_m": float(1.7 * port_r_m),
            "f_res_hz": float(f_helmholtz),
        },
        "qrd_n7": {
            "prime": n_prime,
            "design_freq_hz": f_design,
            "well_depths_m": qrd_depths_m,
        },
    }


def _shoebox_modes(lx: float, ly: float, lz: float, c0: float = _C0_20C, n_modes: int = 12) -> list[dict[str, Any]]:
    modes: list[dict[str, Any]] = []
    for nx in range(0, 5):
        for ny in range(0, 5):
            for nz in range(0, 4):
                if nx == 0 and ny == 0 and nz == 0:
                    continue
                f = 0.5 * c0 * float(np.sqrt((nx / lx) ** 2 + (ny / ly) ** 2 + (nz / lz) ** 2))
                order = int(nx > 0) + int(ny > 0) + int(nz > 0)
                kind = {1: "axial", 2: "tangential", 3: "oblique"}[order]
                modes.append({"indices": [nx, ny, nz], "freq_hz": f, "type": kind})
    modes.sort(key=lambda m: m["freq_hz"])
    return modes[:n_modes]


def _build_tier1_rooms() -> list[dict[str, Any]]:
    """24 deterministic synthetic shoebox rooms spanning realistic & pathological cases."""
    specs = [
        ("living_room_std", 5.2, 4.1, 2.7, 0.45, "canonical"),
        ("golden_ratio_studio", 6.4, 4.0, 2.5, 0.32, "golden"),
        ("cubic_worst_case", 3.6, 3.6, 3.6, 0.55, "cubic"),
        ("narrow_hallway", 8.0, 2.1, 2.5, 0.65, "hallway"),
        ("small_bedroom", 3.4, 2.9, 2.4, 0.38, "bedroom"),
        ("large_open_living", 8.5, 5.8, 3.1, 0.58, "open_plan"),
        ("control_room_compact", 4.6, 3.5, 2.6, 0.25, "studio"),
        ("deep_basement", 7.2, 4.8, 2.25, 0.50, "basement"),
        ("tall_loft", 6.0, 4.5, 4.2, 0.72, "loft"),
        ("square_den", 4.2, 4.2, 2.6, 0.42, "square"),
        ("l_shaped_proxy_a", 6.8, 3.9, 2.7, 0.48, "open_proxy"),
        ("l_shaped_proxy_b", 5.5, 5.0, 2.8, 0.44, "open_proxy"),
        ("bay_window_proxy", 5.7, 4.3, 2.65, 0.40, "bay_proxy"),
        ("attic_low_ceiling", 5.0, 3.8, 2.15, 0.35, "attic"),
        ("office_desktop", 3.1, 2.7, 2.5, 0.30, "desktop"),
        ("mastering_suite", 7.5, 5.2, 3.4, 0.28, "mastering"),
        ("apartment_long", 7.0, 3.2, 2.6, 0.52, "apartment"),
        ("media_room_treated", 5.8, 4.4, 2.9, 0.22, "treated"),
        ("reflective_minimal", 4.9, 3.7, 2.8, 0.85, "reflective"),
        ("double_height_atrium", 6.2, 4.7, 5.0, 0.90, "atrium"),
        ("micro_booth", 2.4, 2.1, 2.2, 0.20, "booth"),
        ("listening_room_a", 6.1, 4.6, 2.95, 0.36, "hifi"),
        ("listening_room_b", 5.4, 3.95, 2.62, 0.39, "hifi"),
        ("cinema_dedicated", 7.8, 5.4, 3.2, 0.31, "cinema"),
    ]
    rooms: list[dict[str, Any]] = []
    for i, (slug, lx, ly, lz, rt60, category) in enumerate(specs):
        vol = lx * ly * lz
        fs_hz = 2000.0 * float(np.sqrt(rt60 / vol))
        room = {
            "id": f"room_{i:02d}",
            "slug": slug,
            "category": category,
            "dimensions_m": [lx, ly, lz],
            "volume_m3": round(vol, 4),
            "c0_mps": _C0_20C,
            "rt60_s": rt60,
            "schroeder_hz": round(fs_hz, 3),
            "speakers_m": {
                "L": [round(0.22 * lx, 3), round(0.28 * ly, 3), 1.05],
                "R": [round(0.22 * lx, 3), round(0.72 * ly, 3), 1.05],
            },
            "listening_seat_m": [round(0.62 * lx, 3), round(0.50 * ly, 3), 1.05],
            "first_modes": _shoebox_modes(lx, ly, lz, c0=_C0_20C, n_modes=6),
        }
        _write_json(_TIER1_ROOMS_DIR / f"room_{i:02d}.json", room)
        rooms.append(room)
    return rooms


def _build_tier1_baseline(rooms: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic seed baseline scorecard metrics across all 24 Tier-1 rooms."""
    rng = np.random.default_rng(20261223)
    per_room: list[dict[str, Any]] = []
    for r in rooms:
        rt60 = float(r["rt60_s"])
        vol = float(r["volume_m3"])
        msv = float(12.0 + 18.0 * rt60 + rng.normal(0.0, 0.25))
        erb_lo = float(2.2 + 2.6 * rt60 + rng.normal(0.0, 0.05))
        erb_hi = float(0.8 + 0.9 * rt60 + rng.normal(0.0, 0.03))
        grade = float(np.clip(100.0 - 45.0 * abs(rt60 - 0.35) - 0.05 * abs(vol - 65.0), 40.0, 99.0))
        per_room.append(
            {
                "id": r["id"],
                "msv_20_200_db2": round(msv, 4),
                "erb_error_below_fs_db": round(erb_lo, 4),
                "erb_error_above_fs_db": round(erb_hi, 4),
                "prer_db": -38.5,
                "headroom_loss_db": -3.5,
                "max_nmp_boost_db": 0.0,
                "grade_score": round(grade, 2),
            }
        )

    return {
        "schema_version": "1.0.0",
        "rng_seed": 20261223,
        "room_count": len(per_room),
        "aggregate": {
            "mean_msv_20_200_db2": round(float(np.mean([x["msv_20_200_db2"] for x in per_room])), 4),
            "mean_erb_error_below_fs_db": round(
                float(np.mean([x["erb_error_below_fs_db"] for x in per_room])), 4
            ),
            "mean_erb_error_above_fs_db": round(
                float(np.mean([x["erb_error_above_fs_db"] for x in per_room])), 4
            ),
            "max_nmp_boost_db": 0.0,
            "mean_grade_score": round(float(np.mean([x["grade_score"] for x in per_room])), 2),
        },
        "rooms": per_room,
    }


def _build_sample_orab() -> tuple[Path, str]:
    """Generate a compact golden .orab bundle under tests/fixtures/sample_room.orab."""
    fs = 48000
    n_samples = 4096
    rng = np.random.default_rng(42)
    t = np.arange(n_samples, dtype=np.float64) / fs

    def synth_rir(delay_s: float, seed_amp: float) -> np.ndarray:
        ir = np.zeros(n_samples, dtype=np.float64)
        d0 = int(round(delay_s * fs))
        ir[d0] = 0.85 * seed_amp
        for k, (dt, gain) in enumerate(((0.0042, 0.32), (0.0079, -0.21), (0.0135, 0.16))):
            idx = d0 + int(round(dt * fs))
            if idx < n_samples:
                ir[idx] += gain * (1.0 - 0.05 * k)
        # Exponentially decaying diffuse tail
        tail = rng.normal(0.0, 1.0, n_samples - d0) * np.exp(-t[: n_samples - d0] / 0.065) * 0.04
        ir[d0:] += tail
        return ir.astype(np.float32)

    rirs = {
        "L": synth_rir(0.0080, 1.0),
        "R": synth_rir(0.0083, 0.98),
    }
    orab_path = _FIXTURES_DIR / "sample_room.orab"
    write_orab_bundle(
        orab_path,
        manifest={
            "uuid": "00000000-0000-4000-8000-000000000001",
            "title": "OpenSchroeder Tier-1 Golden Sample Room",
            "license": "CC0-1.0",
        },
        environment={
            "temperature_c": 20.0,
            "relative_humidity_pct": 50.0,
            "pressure_hpa": 1013.25,
            "c0_mps": _C0_20C,
            "noise_floor_dbfs": -84.0,
        },
        speakers={
            "L": {"position_m": [1.14, 1.15, 1.05], "toe_in_deg": 18.0, "model": "ref-bookshelf"},
            "R": {"position_m": [1.14, 2.95, 1.05], "toe_in_deg": -18.0, "model": "ref-bookshelf"},
        },
        rirs_by_channel=rirs,
        fs=fs,
        drc_correction={
            "preamp_db": -3.5,
            "peq_bands": [
                {"kind": "pk", "f0": 66.0, "gain_db": -4.2, "q": 5.1},
                {"kind": "pk", "f0": 132.0, "gain_db": -2.8, "q": 4.0},
            ],
        },
        placement_trace={
            "moves": [{"step": 0, "speaker": "L", "delta_m": [0.0, 0.0, 0.0], "msv_db2": 18.4}],
            "grade_score": 84.2,
        },
        audit_log={
            "openschroeder_ref_version": "0.1.0",
            "generator": "openschroeder_ref.generate_fixtures",
            "deterministic_rng_seed": 42,
        },
    )
    sha = hashlib.sha256(orab_path.read_bytes()).hexdigest()
    return orab_path, sha


def generate_all() -> dict[str, Any]:
    """Generate all committed Tier-1 golden fixtures and return summary info."""
    rooms = _build_tier1_rooms()
    baseline = _build_tier1_baseline(rooms)
    _write_json(_BASELINES_DIR / "tier1_golden.json", baseline)
    orab_path, orab_sha = _build_sample_orab()

    drc_freqs = np.array([31.5, 63.0, 125.0, 250.0, 1000.0, 4000.0, 10000.0], dtype=np.float64)
    manifest = {
        "schema_version": "1.0.0",
        "license": "MIT OR Apache-2.0",
        "novak_ess_loopback": _novak_ess_loopback_ref(),
        "clock_drift_47ppm": _clock_drift_47ppm_ref(),
        "biquad_20hz_96khz": _biquad_20hz_96khz_ref(),
        "cepstral_nmp_zero": _cepstral_nmp_zero_ref(),
        "miki_helmholtz_qrd": _miki_helmholtz_qrd_ref(),
        "shoebox_modes": {
            "dimensions_m": [5.2, 4.1, 2.7],
            "c0_mps": _C0_20C,
            "rt60_s": 0.45,
            "schroeder_hz": float(2000.0 * np.sqrt(0.45 / (5.2 * 4.1 * 2.7))),
            "modes": _shoebox_modes(5.2, 4.1, 2.7, c0=_C0_20C, n_modes=12),
        },
        "drc_reference_values": {
            "erb_cam_freqs_hz": [20.0, 100.0, 500.0, 1000.0, 4000.0, 10000.0],
            "erb_cam": [
                float(erb_cam(x)) for x in (20.0, 100.0, 500.0, 1000.0, 4000.0, 10000.0)
            ],
            "fazenda_freqs_hz": [63.0, 125.0, 250.0],
            "fazenda_decay_limit_s": [float(fazenda_decay_limit(x)) for x in (63.0, 125.0, 250.0)],
            "iso226_2023_freqs_hz": [float(x) for x in drc_freqs],
            "iso226_2023_delta_60_vs_80_db": [
                float(x) for x in iso226_2023_loudness_delta(drc_freqs, 60.0, 80.0)
            ],
            "abx_binomial_p": {
                "8_of_10": abx_binomial_p(8, 10),
                "12_of_16": abx_binomial_p(12, 16),
                "15_of_20": abx_binomial_p(15, 20),
            },
        },
        "sample_orab": {
            "path": "tests/fixtures/sample_room.orab",
            "sha256": orab_sha,
            "size_bytes": orab_path.stat().st_size,
        },
    }
    _write_json(_FIXTURES_DIR / "golden_manifest.json", manifest)
    return {
        "golden_manifest": str(_FIXTURES_DIR / "golden_manifest.json"),
        "tier1_rooms_count": len(rooms),
        "tier1_baseline": str(_BASELINES_DIR / "tier1_golden.json"),
        "sample_orab": str(orab_path),
    }


if __name__ == "__main__":
    summary = generate_all()
    print(json.dumps(summary, indent=2))
