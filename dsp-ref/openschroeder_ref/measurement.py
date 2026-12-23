# Copyright (c) 2026 OpenSchroeder Contributors
# SPDX-License-Identifier: MIT OR Apache-2.0
"""OpenSchroeder float64 reference measurement, bioacoustics, and array DSP.

Clean-room reference implementation of Spec 0001:
- Novak-synchronized Farina exponential sine sweep (ESS) & deconvolution
- Dual-chirp asynchronous clock-drift estimation & windowed-sinc resampling
- Lucky MMM coherence-gated & sigma-clipped spectral aggregation
- 5-stage corrupted-capture rejection
- MESM simultaneous staggered multi-channel sweeps
- Klippel/Seidel BSR rattle detection & lag-offset ranging
- van Waterschoot & Moonen howling safety interlock (PAPR + PHPR + IMSD)
- Exact 6-step Lundeby (1995) truncation & ISO 3382-1 Schroeder metrics
- Dual-channel LTW H1 transfer function with GCC-PHAT alignment
- 2-mic DMA WNG-regularized virtual Fig-8 & ISO 3382-1 J_LF (LF80)
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal, stats

Float64Array = NDArray[np.float64]
Complex128Array = NDArray[np.complex128]

SPEED_OF_SOUND_M_S: float = 343.0
EPS: float = 1e-18


def _next_pow2(n: int) -> int:
    """Return the smallest power of 2 >= max(n, 1)."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _as_f64_1d(x: ArrayLike, name: str = "signal") -> Float64Array:
    """Convert input to a contiguous 1D float64 array."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    return np.ascontiguousarray(arr)


def _half_hann_fade(n_samples: int, n_in: int, n_out: int) -> Float64Array:
    """Construct a unit window with half-Hann fade-in and fade-out."""
    win = np.ones(n_samples, dtype=np.float64)
    if n_in > 0:
        n_in = min(n_in, n_samples)
        k = np.arange(n_in, dtype=np.float64)
        win[:n_in] *= 0.5 * (1.0 - np.cos(np.pi * k / float(n_in)))
    if n_out > 0:
        n_out = min(n_out, n_samples)
        k = np.arange(n_out, dtype=np.float64)
        win[-n_out:] *= 0.5 * (1.0 + np.cos(np.pi * (k + 1.0) / float(n_out)))
    return win


def _parabolic_peak(y: Float64Array, idx: int) -> float:
    """3-point parabolic sub-sample refinement around peak index ``idx``."""
    n = y.size
    if idx <= 0 or idx >= n - 1:
        return float(idx)
    ym = float(y[idx - 1])
    y0 = float(y[idx])
    yp = float(y[idx + 1])
    denom = ym - 2.0 * y0 + yp
    if abs(denom) < 1e-30:
        return float(idx)
    delta = 0.5 * (ym - yp) / denom
    delta = float(np.clip(delta, -0.5, 0.5))
    return float(idx) + delta


def _sinc_parabolic_peak(y: Float64Array, idx: int, factor: int = 16, half_span: int = 16) -> float:
    """16× local windowed-sinc upsampling followed by 3-point parabolic peak fit."""
    lo = max(0, idx - half_span)
    hi = min(y.size, idx + half_span + 1)
    if hi - lo < 5:
        return _parabolic_peak(y, idx)
    seg = y[lo:hi]
    t_in = np.arange(seg.size, dtype=np.float64)
    # Query dense grid within ±1.5 samples of the integer peak
    center = float(idx - lo)
    t_q = np.linspace(max(0.0, center - 1.5), min(float(seg.size - 1), center + 1.5), 3 * factor + 1)
    diff = t_q[:, None] - t_in[None, :]
    # Symmetric Hann window centered on each query point
    u = np.clip((diff + float(half_span)) / float(2 * half_span), 0.0, 1.0)
    win = 0.5 * (1.0 - np.cos(2.0 * np.pi * u))
    k = np.sinc(diff) * win
    k /= np.maximum(np.sum(k, axis=1, keepdims=True), EPS)
    vals = k @ seg
    j = int(np.argmax(vals))
    t_ref = _parabolic_peak(vals, j)
    dt = float(t_q[1] - t_q[0]) if t_q.size > 1 else 1.0
    return float(lo) + float(t_q[0]) + t_ref * dt


def _synthesize_unwindowed_ess(meta: dict[str, Any]) -> Float64Array:
    """Re-synthesize the unwindowed Novak ESS from its metadata dictionary."""
    fs = float(meta["fs"])
    f1 = float(meta["f1"])
    L = float(meta["L"])
    peak_amp = float(meta["peak_amp"])
    n_samples = int(meta.get("n_samples", round(float(meta["T"]) * fs)))
    t = np.arange(n_samples, dtype=np.float64) / fs
    phase = 2.0 * np.pi * f1 * L * np.expm1(t / L)
    return peak_amp * np.sin(phase)


def _design_sinc_table(
    sinc_len: int = 128,
    oversampling: int = 256,
    f_cutoff: float = 0.95,
) -> Float64Array:
    """Precompute Blackman-Harris windowed sinc polyphase table.

    Returns array of shape ``(oversampling + 1, sinc_len)`` where row ``p``
    corresponds to fractional delay ``mu = p / oversampling`` in ``[0, 1]``.
    """
    half = sinc_len // 2
    offsets = np.arange(-half + 1, half + 1, dtype=np.float64)  # length sinc_len
    mus = np.linspace(0.0, 1.0, oversampling + 1, dtype=np.float64)[:, None]
    tau = offsets[None, :] - mus  # distance from tap to query point

    # Ideal lowpass sinc kernel
    x = f_cutoff * tau
    sinc_vals = f_cutoff * np.sinc(x)

    # 4-term Blackman-Harris window over [-half, half]
    u = (tau + half) / float(sinc_len)
    in_win = (u >= 0.0) & (u <= 1.0)
    u_c = np.clip(u, 0.0, 1.0)
    win = (
        0.35875
        - 0.48829 * np.cos(2.0 * np.pi * u_c)
        + 0.14128 * np.cos(4.0 * np.pi * u_c)
        - 0.01168 * np.cos(6.0 * np.pi * u_c)
    )
    win = np.where(in_win, win, 0.0)
    table = sinc_vals * win
    row_sums = np.sum(table, axis=1, keepdims=True)
    table /= np.where(np.abs(row_sums) > 1e-12, row_sums, 1.0)
    return table


def _sinc_resample(
    y: Float64Array,
    positions: Float64Array,
    sinc_len: int = 128,
    oversampling: int = 256,
    f_cutoff: float = 0.95,
    chunk_size: int = 8192,
) -> Float64Array:
    """Evaluate 1D signal ``y`` at arbitrary fractional sample ``positions``.

    Uses a Blackman-Harris windowed sinc polyphase table with linear
    interpolation between adjacent oversampled phases. Input is zero-padded
    on both sides so edge positions never read out of bounds.
    """
    half = sinc_len // 2
    table = _design_sinc_table(sinc_len=sinc_len, oversampling=oversampling, f_cutoff=f_cutoff)
    pad = half + 2
    y_pad = np.pad(y, (pad, pad), mode="constant", constant_values=0.0)
    n_pad = y_pad.size
    tap_offsets = np.arange(-half + 1, half + 1, dtype=np.int64) + pad

    out = np.empty(positions.size, dtype=np.float64)
    n_out = positions.size
    for start in range(0, n_out, chunk_size):
        end = min(start + chunk_size, n_out)
        pos = positions[start:end]
        idx_floor = np.floor(pos).astype(np.int64)
        mu = pos - idx_floor
        pf = mu * float(oversampling)
        p0 = np.clip(pf.astype(np.int64), 0, oversampling - 1)
        alpha = (pf - p0)[:, None]

        # Interpolate polyphase filter coefficients
        coeffs = (1.0 - alpha) * table[p0] + alpha * table[p0 + 1]

        gather_idx = idx_floor[:, None] + tap_offsets[None, :]
        valid = (gather_idx >= 0) & (gather_idx < n_pad)
        gather_clipped = np.clip(gather_idx, 0, n_pad - 1)
        samples = np.where(valid, y_pad[gather_clipped], 0.0)
        out[start:end] = np.sum(samples * coeffs, axis=1)
    return out


# ---------------------------------------------------------------------------
# 1. Novak-Synchronized Exponential Sine Sweep (ESS)
# ---------------------------------------------------------------------------


def generate_novak_ess(
    fs: int = 48000,
    f1: float = 10.0,
    f2: float = 23000.0,
    nominal_duration: float = 5.5,
    peak_amp: float = 0.707,
) -> tuple[Float64Array, dict[str, Any]]:
    """Generate a Novak-synchronized Farina exponential sine sweep (ESS).

    Enforces ``L = round(f1 * nominal_duration / ln(f2 / f1)) / f1`` and
    ``T = L * ln(f2 / f1)`` so the sweep completes an exact integer number of
    cycles, enabling clean harmonic phase alignment.

    Returns ``(x, meta)`` where ``meta`` contains ``L, T, f1, f2, fs, peak_amp``
    along with fade lengths and sample count.
    """
    if fs <= 0:
        raise ValueError("fs must be positive")
    if f1 <= 0.0 or f2 <= f1 or f2 >= 0.5 * fs:
        raise ValueError(f"Invalid sweep band: f1={f1}, f2={f2}, fs={fs}")
    if nominal_duration <= 0.0:
        raise ValueError("nominal_duration must be positive")
    if not (0.0 < peak_amp <= 1.0):
        raise ValueError("peak_amp must be in (0, 1]")

    ln_ratio = math.log(f2 / f1)
    cycles_int = max(1, round(f1 * nominal_duration / ln_ratio))
    L = cycles_int / f1
    T = L * ln_ratio
    n_samples = int(round(T * fs))

    t = np.arange(n_samples, dtype=np.float64) / float(fs)
    phase = 2.0 * np.pi * f1 * L * np.expm1(t / L)
    x_unwin = peak_amp * np.sin(phase)

    t_in = min(max(0.010, 2.0 / f1), 0.25 * T)
    t_out = min(0.005, 0.10 * T)
    n_in = int(round(t_in * fs))
    n_out = int(round(t_out * fs))
    x = x_unwin * _half_hann_fade(n_samples, n_in, n_out)

    meta: dict[str, Any] = {
        "L": float(L),
        "T": float(T),
        "f1": float(f1),
        "f2": float(f2),
        "fs": int(fs),
        "peak_amp": float(peak_amp),
        "n_samples": int(n_samples),
        "n_fade_in": int(n_in),
        "n_fade_out": int(n_out),
    }
    return x, meta


# ---------------------------------------------------------------------------
# 2. Farina Inverse Filter, Deconvolution & Harmonic/THD Estimation
# ---------------------------------------------------------------------------


def build_farina_inverse(
    x_unwin: ArrayLike | None,
    meta: dict[str, Any],
) -> Float64Array:
    """Build the time-domain Farina inverse filter with ``-6.02 dB/oct`` decay.

    Uses the exact discrete-convolution gain calibration
    ``4 * f2 / (A0^2 * L * fs^2) * exp(-n / (L * fs)) * x_unwin[N - 1 - n]``
    so loopback deconvolution yields a 0 dB (unit peak) impulse response.

    If ``x_unwin`` is ``None``, the unwindowed sweep is re-synthesized from
    ``meta``.
    """
    fs = float(meta["fs"])
    L = float(meta["L"])
    f2 = float(meta["f2"])
    peak_amp = float(meta["peak_amp"])

    if x_unwin is None:
        x_arr = _synthesize_unwindowed_ess(meta)
    else:
        x_arr = _as_f64_1d(x_unwin, "x_unwin")

    n_x = x_arr.size
    n = np.arange(n_x, dtype=np.float64)
    # Time-domain -6.02 dB/oct envelope matching forward sweep's -3.01 dB/oct spectrum
    envelope = np.exp(-n / (L * fs))
    # Discrete-time normalization (1/fs^2 so linear convolution peaks at 1.0)
    scale = (4.0 * f2) / (peak_amp * peak_amp * L * fs * fs)
    return scale * envelope * x_arr[::-1]


def deconvolve_ess(
    y: ArrayLike,
    inv: ArrayLike,
) -> tuple[Float64Array, int]:
    """Deconvolve recorded sweep ``y`` with inverse filter ``inv``.

    Zero-pads both signals to ``nextpow2(len(y) + len(inv) - 1)`` for exact
    linear convolution via ``rfft``. Returns ``(ir, peak_idx)``.
    """
    y_arr = _as_f64_1d(y, "y")
    inv_arr = _as_f64_1d(inv, "inv")
    n_lin = y_arr.size + inv_arr.size - 1
    if n_lin <= 0:
        raise ValueError("Input arrays must be non-empty")
    nfft = _next_pow2(n_lin)
    ir_full = np.fft.irfft(
        np.fft.rfft(y_arr, n=nfft) * np.fft.rfft(inv_arr, n=nfft),
        n=nfft,
    )
    ir = np.ascontiguousarray(ir_full[:n_lin])
    peak_idx = int(np.argmax(np.abs(ir)))
    return ir, peak_idx


def estimate_harmonics_thd(
    ir: ArrayLike,
    meta: dict[str, Any],
    n_harmonics: int = 3,
) -> dict[str, Any]:
    """Separate Farina harmonic impulse responses and estimate THD.

    Harmonic ``k`` arrives at lag ``-L * ln(k)`` seconds before the linear
    impulse peak ``h_1``. Computes band-averaged harmonic ratios relative to
    ``h_1`` over an overlap-free frequency band where each harmonic ``k``
    maps excitation frequency ``f`` to output frequency ``k * f``.
    """
    if n_harmonics < 2:
        raise ValueError("n_harmonics must be >= 2")
    ir_arr = _as_f64_1d(ir, "ir")
    fs = float(meta["fs"])
    L = float(meta["L"])
    f1 = float(meta["f1"])
    f2 = float(meta["f2"])

    peak_idx = int(np.argmax(np.abs(ir_arr)))
    centers: dict[int, int] = {
        k: peak_idx - int(round(L * math.log(k) * fs)) for k in range(1, n_harmonics + 1)
    }

    # Build non-overlapping windows around each harmonic IR
    harmonics: dict[int, Float64Array] = {}
    for k in range(1, n_harmonics + 1):
        c = centers[k]
        if k == 1:
            half_left = min(
                int(round(0.35 * L * math.log(2.0) * fs)),
                int(round(0.05 * fs)),
                c,
            )
            half_right = min(int(round(0.5 * fs)), ir_arr.size - 1 - c)
        else:
            gap_right = centers[k - 1] - c
            if k < n_harmonics:
                gap_left = c - centers[k + 1]
            else:
                gap_left = gap_right
            half_right = max(1, min(int(round(0.45 * gap_right)), int(round(0.25 * fs))))
            half_left = max(1, min(int(round(0.45 * gap_left)), int(round(0.25 * fs))))

        lo = max(0, c - half_left)
        hi = min(ir_arr.size, c + half_right + 1)
        seg = np.zeros(hi - lo, dtype=np.float64)
        if hi > lo:
            seg = ir_arr[lo:hi].copy()
            # Mild Tukey taper on edges only to suppress window truncation leakage
            taper = signal.windows.tukey(seg.size, alpha=0.1)
            seg *= taper
        harmonics[k] = seg

    # Common FFT size for harmonic ratio comparison
    max_len = max(h.size for h in harmonics.values())
    nfft = _next_pow2(max(max_len, 8192))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)

    h1_mag = np.abs(np.fft.rfft(harmonics[1], n=nfft))
    f_exc_lo = max(2.0 * f1, 50.0)
    f_exc_hi = min(f2 / (n_harmonics * 1.15), 2000.0)
    if f_exc_hi <= f_exc_lo:
        f_exc_lo = max(f1 * 1.2, freqs[1])
        f_exc_hi = max(f_exc_lo * 1.5, f2 / (n_harmonics * 1.1))

    exc_mask = (freqs >= f_exc_lo) & (freqs <= f_exc_hi)
    f_exc = freqs[exc_mask]
    h1_ref_at_exc = np.maximum(h1_mag[exc_mask], EPS)
    h1_rms = float(np.sqrt(np.mean(h1_ref_at_exc**2)))

    harmonic_ratios: dict[int, float] = {}
    harmonic_levels_db: dict[int, float] = {}
    harmonic_spectra_db: dict[int, Float64Array] = {}
    thd_sq_spec = np.zeros_like(f_exc)

    for k in range(2, n_harmonics + 1):
        hk_mag = np.abs(np.fft.rfft(harmonics[k], n=nfft))
        # In Farina ESS, harmonic k of excitation frequency f appears at k * f
        hk_at_kf = np.interp(k * f_exc, freqs, hk_mag)
        hk_rms = float(np.sqrt(np.mean(hk_at_kf**2)))
        ratio = hk_rms / max(h1_rms, EPS)
        harmonic_ratios[k] = ratio
        harmonic_levels_db[k] = 20.0 * math.log10(max(ratio, EPS))
        spec_ratio = hk_at_kf / h1_ref_at_exc
        harmonic_spectra_db[k] = 20.0 * np.log10(np.maximum(spec_ratio, EPS))
        thd_sq_spec += spec_ratio**2

    thd_ratio = float(math.sqrt(sum(r * r for r in harmonic_ratios.values())))
    thd_db = 20.0 * math.log10(max(thd_ratio, EPS))

    return {
        "peak_idx": peak_idx,
        "harmonics": harmonics,
        "harmonic_indices": centers,
        "harmonic_lags_s": {k: -L * math.log(k) for k in range(1, n_harmonics + 1)},
        "harmonic_ratios": harmonic_ratios,
        "harmonic_levels_db": harmonic_levels_db,
        "thd_ratio": thd_ratio,
        "thd_percent": 100.0 * thd_ratio,
        "thd_db": thd_db,
        "freqs_hz": f_exc,
        "thd_spectrum": np.sqrt(thd_sq_spec),
        "harmonic_spectra_db": harmonic_spectra_db,
    }


# ---------------------------------------------------------------------------
# 3. Dual Acoustic Timing Chirps & Clock-Drift Correction
# ---------------------------------------------------------------------------


def _generate_timing_chirp(
    fs: int,
    duration_s: float = 0.015,
    f1: float = 5000.0,
    f2: float = 18000.0,
    peak_amp: float = 0.707,
) -> tuple[Float64Array, float, float]:
    """Generate a tapered logarithmic timing chirp (default 15 ms, 5-18 kHz)."""
    f2_eff = min(f2, 0.45 * fs)
    f1_eff = min(f1, 0.28 * f2_eff)
    n = max(16, int(round(duration_s * fs)))
    t = np.arange(n, dtype=np.float64) / float(fs)
    T = float(n) / float(fs)
    L = T / math.log(f2_eff / f1_eff)
    phase = 2.0 * np.pi * f1_eff * L * np.expm1(t / L)
    n_fade = max(4, int(round(0.0015 * fs)))
    chirp = peak_amp * np.sin(phase) * _half_hann_fade(n, n_fade, n_fade)
    return chirp, f1_eff, f2_eff


def frame_with_timing_chirps(
    ess: ArrayLike,
    fs: int,
    guard_s: float = 0.3,
    tail_s: float = 1.5,
) -> tuple[Float64Array, dict[str, Any]]:
    """Frame an ESS between dual timing chirps for async clock-drift recovery.

    Layout: ``[pre-chirp] + [guard_s] + [ESS] + [tail_s] + [post-chirp]``.
    """
    ess_arr = _as_f64_1d(ess, "ess")
    if fs <= 0:
        raise ValueError("fs must be positive")
    if guard_s < 0.0 or tail_s < 0.0:
        raise ValueError("guard_s and tail_s must be non-negative")

    chirp, c_f1, c_f2 = _generate_timing_chirp(fs=fs)
    n_guard = int(round(guard_s * fs))
    n_tail = int(round(tail_s * fs))

    tx = np.concatenate(
        [
            chirp,
            np.zeros(n_guard, dtype=np.float64),
            ess_arr,
            np.zeros(n_tail, dtype=np.float64),
            chirp,
        ]
    )
    ess_start = chirp.size + n_guard
    post_start = ess_start + ess_arr.size + n_tail

    tx_meta: dict[str, Any] = {
        "fs": int(fs),
        "chirp": chirp,
        "chirp_len": int(chirp.size),
        "chirp_f1": float(c_f1),
        "chirp_f2": float(c_f2),
        "chirp_duration_s": float(chirp.size / fs),
        "pre_start": 0,
        "ess_start": int(ess_start),
        "ess_len": int(ess_arr.size),
        "post_start": int(post_start),
        "delta_n_tx": int(post_start),
        "guard_s": float(guard_s),
        "tail_s": float(tail_s),
        "total_len": int(tx.size),
    }
    return tx, tx_meta


def estimate_and_correct_drift(
    y: ArrayLike,
    tx_meta: dict[str, Any],
    fs: int,
) -> tuple[Float64Array, dict[str, Any]]:
    """Estimate clock drift from dual timing chirps and resample ``y`` in float64.

    Locates pre- and post-chirps via matched-filter cross-correlation with
    3-point parabolic sub-sample refinement, computes
    ``rho = (n2 - n1) / delta_n_tx``, and resamples using a Blackman-Harris
    windowed-sinc interpolator aligned so the pre-chirp starts at index ``0``.
    """
    y_arr = _as_f64_1d(y, "y")
    chirp = _as_f64_1d(tx_meta["chirp"], "chirp")
    delta_n_tx = int(tx_meta["delta_n_tx"])
    chirp_len = chirp.size

    if y_arr.size < delta_n_tx + chirp_len // 2:
        raise ValueError("Recording y is too short to contain both timing chirps")

    # Cross-correlation via FFT: corr[k] = sum_m y[k + m] * chirp[m]
    nfft = _next_pow2(y_arr.size + chirp_len - 1)
    corr_full = np.fft.irfft(
        np.fft.rfft(y_arr, n=nfft) * np.conj(np.fft.rfft(chirp, n=nfft)),
        n=nfft,
    )
    corr = corr_full[: max(1, y_arr.size - chirp_len + 1)]

    # Locate pre-chirp in the leading region leaving room for post-chirp
    pre_max = max(1, corr.size - int(delta_n_tx * 0.99))
    n1_int = int(np.argmax(corr[:pre_max]))
    n1 = _sinc_parabolic_peak(corr, n1_int)

    # Locate post-chirp within ±0.5% of delta_n_tx around n1 + delta_n_tx
    margin = max(int(round(0.005 * delta_n_tx)), int(round(0.01 * fs)))
    p_lo = max(0, n1_int + delta_n_tx - margin)
    p_hi = min(corr.size, n1_int + delta_n_tx + margin + 1)
    if p_hi <= p_lo:
        raise ValueError("Post-chirp search window is empty")
    n2_rel = int(np.argmax(corr[p_lo:p_hi]))
    n2_int = p_lo + n2_rel
    n2 = _sinc_parabolic_peak(corr, n2_int)

    # Measure peak heights via analytic envelope to avoid carrier-phase scalloping
    env_half = 32
    pre_win = corr[max(0, n1_int - env_half) : min(corr.size, n1_int + env_half + 1)]
    post_win = corr[max(0, n2_int - env_half) : min(corr.size, n2_int + env_half + 1)]
    pre_peak = float(np.max(np.abs(signal.hilbert(pre_win)))) if pre_win.size >= 8 else float(abs(corr[n1_int]))
    post_peak = float(np.max(np.abs(signal.hilbert(post_win)))) if post_win.size >= 8 else float(abs(corr[n2_int]))

    rho = (n2 - n1) / float(delta_n_tx)
    drift_ppm = (rho - 1.0) * 1e6
    post_peak_drop_db = 20.0 * math.log10(max(abs(pre_peak), EPS) / max(abs(post_peak), EPS))

    # Remove half-chirp stretch bias from pre-chirp start position n1
    # (both n1 and n2 shift by ~0.5 * chirp_len * (rho - 1), so n2 - n1 is unbiased)
    n1_start = n1 - 0.5 * float(chirp_len) * (rho - 1.0)

    # Resample onto nominal transmit sample grid starting at exact pre-chirp start
    total_len = int(tx_meta.get("total_len", delta_n_tx + chirp_len))
    max_out_from_y = max(total_len, int(math.floor((y_arr.size - 1 - n1_start) / rho)) + 1)
    n_out = min(total_len, max_out_from_y) if y_arr.size <= int(total_len * rho) + chirp_len else max_out_from_y
    n_out = max(1, n_out)
    positions = n1_start + np.arange(n_out, dtype=np.float64) * rho
    y_corr = _sinc_resample(y_arr, positions, sinc_len=128, oversampling=256, f_cutoff=0.95)

    info: dict[str, Any] = {
        "rho": float(rho),
        "drift_ppm": float(drift_ppm),
        "n1": float(n1_start),
        "n2": float(n2 - 0.5 * float(chirp_len) * (rho - 1.0)),
        "pre_peak": float(pre_peak),
        "post_peak": float(post_peak),
        "post_peak_drop_db": float(post_peak_drop_db),
        "fs": int(fs),
        "aligned": True,
    }
    return y_corr, info


# ---------------------------------------------------------------------------
# 4. Lucky MMM (Coherence-Gated + Winsorized Sigma-Clipped Stacking)
# ---------------------------------------------------------------------------


def _frame_1d(x: Float64Array, nfft: int, hop: int) -> Float64Array:
    """Slice a 1D signal into overlapping frames of shape ``(n_frames, nfft)``."""
    if x.size < nfft:
        padded = np.zeros((1, nfft), dtype=np.float64)
        padded[0, : x.size] = x
        return padded
    n_frames = 1 + (x.size - nfft) // hop
    idx = np.arange(nfft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    return x[idx]


def lucky_mmm_spectrum(
    mic_frames: ArrayLike,
    ref_frames: ArrayLike | None = None,
    fs: int = 48000,
    nfft: int = 4096,
    sigma: float = 2.5,
) -> dict[str, Any]:
    """Aggregate MMM frames using coherence gating and Winsorized sigma clipping.

    Accepts either 2D frame arrays ``(n_frames, frame_len)`` or 1D continuous
    streams (framed automatically with ``nfft`` and 75% overlap). Rejects
    transient noise bursts (such as ``+20 dB`` impulses) while keeping clean
    linear power stacking unbiased.
    """
    mic_arr = np.asarray(mic_frames, dtype=np.float64)
    hop = max(1, nfft // 4)
    if mic_arr.ndim == 1:
        frames_y = _frame_1d(mic_arr, nfft, hop)
    elif mic_arr.ndim == 2:
        frames_y = mic_arr
    else:
        raise ValueError(f"mic_frames must be 1D or 2D, got shape {mic_arr.shape}")

    n_frames, frame_len = frames_y.shape
    if n_frames == 0:
        raise ValueError("mic_frames must contain at least one frame")
    eff_nfft = max(nfft, frame_len)

    win = signal.windows.hann(frame_len, sym=False)
    win_energy = float(np.sum(win * win))
    Y = np.fft.rfft(frames_y * win[None, :], n=eff_nfft, axis=1)
    Py = (np.abs(Y) ** 2) / max(win_energy, EPS)
    freqs = np.fft.rfftfreq(eff_nfft, d=1.0 / float(fs))

    has_ref = ref_frames is not None
    Px: Float64Array | None = None
    X: Complex128Array | None = None
    if has_ref:
        ref_arr = np.asarray(ref_frames, dtype=np.float64)
        if ref_arr.ndim == 1:
            frames_x = _frame_1d(ref_arr, frame_len, hop)
        elif ref_arr.ndim == 2:
            frames_x = ref_arr
        else:
            raise ValueError(f"ref_frames must be 1D or 2D, got shape {ref_arr.shape}")
        n_common = min(n_frames, frames_x.shape[0])
        frames_y = frames_y[:n_common]
        frames_x = frames_x[:n_common]
        Y = Y[:n_common]
        Py = Py[:n_common]
        X = np.fft.rfft(frames_x * win[None, :], n=eff_nfft, axis=1)
        Px = (np.abs(X) ** 2) / max(win_energy, EPS)
        n_frames = n_common

    # Statistic used for outlier rejection: normalized ratio if ref provided
    if Px is not None:
        stat_power = Py / (Px + EPS)
    else:
        stat_power = Py

    # Stage A: Frame-level quarantine via broadband energy excess (> +6 dB over median)
    frame_energy_db = 10.0 * np.log10(np.maximum(np.mean(stat_power, axis=1), EPS))
    med_e = float(np.median(frame_energy_db))
    mad_e = max(1.4826 * float(np.median(np.abs(frame_energy_db - med_e))), 0.5)
    frame_thresh_db = max(6.0, sigma * mad_e)
    frame_keep = frame_energy_db <= (med_e + frame_thresh_db)
    if not np.any(frame_keep):
        frame_keep[:] = True

    # Stage B: Per-bin iterative Winsorized sigma clipping on log-power
    # Detect outliers robustly with median + MAD, then exclude masked outliers
    # so the resulting linear power mean stays free of burst bias.
    sub_mask = frame_keep.copy()
    sub_log = 10.0 * np.log10(np.maximum(stat_power[sub_mask], EPS))
    valid_bin = np.ones_like(sub_log, dtype=bool)
    for _ in range(2):
        med_b = np.nanmedian(np.where(valid_bin, sub_log, np.nan), axis=0)
        mad_b = 1.4826 * np.nanmedian(
            np.where(valid_bin, np.abs(sub_log - med_b[None, :]), np.nan), axis=0
        )
        mad_b = np.maximum(np.nan_to_num(mad_b, nan=0.5), 0.5)
        upper = med_b[None, :] + sigma * mad_b[None, :]
        lower = med_b[None, :] - max(sigma * 1.5, 4.0) * mad_b[None, :]
        valid_bin = (sub_log <= upper) & (sub_log >= lower)

    # Also build full-size mask & compute clipped linear power mean
    py_sub = Py[sub_mask]
    count_bin = np.sum(valid_bin, axis=0)
    sum_py = np.sum(np.where(valid_bin, py_sub, 0.0), axis=0)
    fallback_py = np.median(py_sub, axis=0)
    psd = np.where(count_bin > 0, sum_py / np.maximum(count_bin, 1), fallback_py)
    mag_db = 10.0 * np.log10(np.maximum(psd, EPS))

    coherence: Float64Array | None = None
    tf_mag_db: Float64Array | None = None
    if X is not None and Px is not None:
        x_sub = X[sub_mask]
        y_sub = Y[sub_mask]
        px_sub = Px[sub_mask]
        g_xy = np.sum(np.where(valid_bin, y_sub * np.conj(x_sub), 0.0 + 0.0j), axis=0)
        g_xx = np.sum(np.where(valid_bin, px_sub * win_energy, 0.0), axis=0)
        g_yy = np.sum(np.where(valid_bin, py_sub * win_energy, 0.0), axis=0)
        coherence = np.clip((np.abs(g_xy) ** 2) / np.maximum(g_xx * g_yy, EPS), 0.0, 1.0)
        tf_pow = np.sum(np.where(valid_bin, py_sub, 0.0), axis=0) / np.maximum(
            np.sum(np.where(valid_bin, px_sub, 0.0), axis=0), EPS
        )
        tf_mag_db = 10.0 * np.log10(np.maximum(tf_pow, EPS))

    # Per-band spread/convergence indicator for radial capture ring
    bands = {
        "20-100Hz": (20.0, 100.0),
        "100-500Hz": (100.0, 500.0),
        "500-20000Hz": (500.0, 20000.0),
    }
    band_snr_db: dict[str, float] = {}
    for name, (flo, fhi) in bands.items():
        bmask = (freqs >= flo) & (freqs <= fhi)
        if np.any(bmask):
            b_vals = sub_log[:, bmask]
            b_std = float(np.median(np.std(b_vals, axis=0)))
            n_eff = max(1.0, float(np.median(count_bin[bmask])))
            # Gain in stability relative to frame spread
            band_snr_db[name] = float(max(0.0, 20.0 * math.log10(math.sqrt(n_eff)) + 15.0 - b_std))
        else:
            band_snr_db[name] = 0.0

    quarantined = np.flatnonzero(~frame_keep).astype(np.int64)
    return {
        "freqs": freqs,
        "psd": psd,
        "mag_db": mag_db,
        "coherence": coherence,
        "tf_mag_db": tf_mag_db,
        "n_frames_total": int(n_frames),
        "n_frames_kept": int(np.sum(frame_keep)),
        "quarantined_indices": quarantined,
        "frame_mask": frame_keep,
        "valid_bin_fraction": float(np.mean(valid_bin)),
        "band_snr_db": band_snr_db,
    }


# ---------------------------------------------------------------------------
# 5. 5-Stage Corrupted-Capture Rejection
# ---------------------------------------------------------------------------


def check_capture_quality(
    y: ArrayLike,
    ess: ArrayLike,
    fs: int,
    drift_ppm: float = 0.0,
) -> dict[str, Any]:
    """Run the 5-stage corrupted-capture rejection checks from Spec 0001 §2.4.

    Stages:
    1. ``hard_clip``: ``max(|y|) >= 0.999`` or ``>= 3`` consecutive rail samples
       (``|y| >= 0.998``).
    2. ``transient_burst``: 20 ms frame RMS spike ``> +12 dB`` over median
       active RMS or pre-sweep/burst excess kurtosis ``> 10``.
    3. ``dropout``: ``>= 24`` consecutive near-zero samples (``< 1e-4``) inside
       the active sweep body (excluding fades).
    4. ``low_snr``: broadband SNR ``< 25 dB`` (warning if ``< 35 dB``).
    5. ``excessive_drift``: ``|drift_ppm| > 1500 ppm``.
    """
    y_arr = _as_f64_1d(y, "y")
    ess_arr = _as_f64_1d(ess, "ess")
    if fs <= 0:
        raise ValueError("fs must be positive")
    if y_arr.size == 0 or ess_arr.size == 0:
        raise ValueError("y and ess must be non-empty")

    # Locate active sweep region via FFT cross-correlation
    nfft = _next_pow2(y_arr.size + ess_arr.size - 1)
    xcorr = np.fft.irfft(
        np.fft.rfft(y_arr, n=nfft) * np.conj(np.fft.rfft(ess_arr, n=nfft)),
        n=nfft,
    )
    max_start = max(1, y_arr.size - ess_arr.size + 1)
    ess_start = int(np.argmax(np.abs(xcorr[:max_start])))
    ess_end = min(y_arr.size, ess_start + ess_arr.size)
    y_active = y_arr[ess_start:ess_end]

    stages: dict[str, dict[str, Any]] = {}
    rejected: list[str] = []
    warnings_list: list[str] = []

    # Stage 1: Hard rail clipping
    peak_abs = float(np.max(np.abs(y_arr)))
    rail = np.abs(y_arr) >= 0.998
    max_consec_rail = 0
    if np.any(rail):
        # Vectorized run-length check
        padded = np.concatenate(([False], rail, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)
        max_consec_rail = int(np.max(ends - starts))
    clip_pass = (peak_abs < 0.999) and (max_consec_rail < 3)
    stages["hard_clip"] = {
        "passed": clip_pass,
        "metric": peak_abs,
        "max_consecutive_rail": max_consec_rail,
        "threshold": 0.999,
        "reason": "" if clip_pass else f"Clipped (peak={peak_abs:.4f}, consec={max_consec_rail})",
    }
    if not clip_pass:
        rejected.append("hard_clip")

    # Stage 2: Pre-deconv transient burst (20 ms frame RMS spike & kurtosis)
    win_len = max(16, int(round(0.020 * fs)))
    hop_len = max(8, win_len // 2)
    frames = _frame_1d(y_active, win_len, hop_len)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    active_floor = max(float(np.median(frame_rms)), EPS)
    # Trim edges slightly so fade-in/out don't skew median
    if frame_rms.size > 6:
        inner_rms = frame_rms[2:-2]
        med_rms = max(float(np.median(inner_rms)), EPS)
        max_spike_db = 20.0 * math.log10(max(float(np.max(inner_rms)) / med_rms, EPS))
        inner_frames = frames[2:-2]
    else:
        med_rms = active_floor
        max_spike_db = 20.0 * math.log10(max(float(np.max(frame_rms)) / med_rms, EPS))
        inner_frames = frames

    # Excess kurtosis per frame (robust against quiet frames)
    max_kurt = float(np.max(stats.kurtosis(inner_frames, axis=1, fisher=True, bias=False)))
    # Also check pre-sweep region if present
    pre_kurt = -3.0
    if ess_start >= win_len * 2:
        pre_frames = _frame_1d(y_arr[:ess_start], win_len, hop_len)
        pre_rms = np.sqrt(np.mean(pre_frames * pre_frames, axis=1))
        pre_spike_db = 20.0 * math.log10(max(float(np.max(pre_rms)) / med_rms, EPS))
        max_spike_db = max(max_spike_db, pre_spike_db)
        pre_active = pre_frames[pre_rms > 1e-6]
        if pre_active.size > 0:
            pre_kurt = float(np.max(stats.kurtosis(pre_active, axis=1, fisher=True, bias=False)))

    burst_pass = (max_spike_db <= 12.0) and (max_kurt <= 10.0) and (pre_kurt <= 10.0)
    stages["transient_burst"] = {
        "passed": burst_pass,
        "metric": float(max_spike_db),
        "max_kurtosis": float(max(max_kurt, pre_kurt)),
        "threshold": 12.0,
        "reason": ""
        if burst_pass
        else f"Transient burst (spike={max_spike_db:.1f} dB, kurt={max(max_kurt, pre_kurt):.1f})",
    }
    if not burst_pass:
        rejected.append("transient_burst")

    # Stage 3: Buffer xrun / dropout inside active sweep body (trim 2% fades)
    trim = min(int(0.05 * fs), y_active.size // 10)
    body = y_active[trim : y_active.size - trim] if y_active.size > 2 * trim + 64 else y_active
    near_zero = np.abs(body) < 1e-4
    max_zero_run = 0
    if np.any(near_zero):
        padded = np.concatenate(([False], near_zero, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)
        max_zero_run = int(np.max(ends - starts))
    dropout_thresh = max(24, int(round(0.0005 * fs)))
    dropout_pass = max_zero_run < dropout_thresh
    stages["dropout"] = {
        "passed": dropout_pass,
        "metric": float(max_zero_run),
        "threshold": float(dropout_thresh),
        "reason": "" if dropout_pass else f"Dropout gap of {max_zero_run} samples",
    }
    if not dropout_pass:
        rejected.append("dropout")

    # Stage 4: Broadband SNR floor (pre-deconv domain)
    sig_power = float(np.mean(y_active * y_active))
    noise_power: float | None = None

    # Prefer quiet lead/tail outside the active sweep when available
    quiet_segments: list[Float64Array] = []
    if ess_start >= int(0.1 * fs):
        quiet_segments.append(y_arr[:ess_start])
    if y_arr.size - ess_end >= int(0.3 * fs):
        # Use second half of tail to avoid room decay
        tail_seg = y_arr[ess_end + (y_arr.size - ess_end) // 2 :]
        if tail_seg.size >= win_len:
            quiet_segments.append(tail_seg)

    if quiet_segments:
        q_cat = np.concatenate(quiet_segments)
        q_frames = _frame_1d(q_cat, win_len, hop_len)
        q_pow = np.mean(q_frames * q_frames, axis=1)
        noise_power = float(np.percentile(q_pow, 25))
    else:
        # Exact Parseval-scaled matched-filter residual when no quiet tail exists
        denom = float(np.dot(ess_arr, ess_arr))
        if denom > EPS and y_active.size == ess_arr.size:
            alpha = float(np.dot(y_active, ess_arr)) / denom
            resid = y_active - alpha * ess_arr
            noise_power = float(np.mean(resid * resid))
        else:
            noise_power = float(np.percentile(frame_rms**2, 5)) * 0.01

    if noise_power is None or noise_power <= EPS:
        snr_db = 120.0
    else:
        snr_lin = max(sig_power / noise_power - 1.0, EPS) if noise_power < sig_power else sig_power / noise_power
        snr_db = float(min(120.0, 10.0 * math.log10(max(snr_lin, EPS))))

    snr_pass = snr_db >= 25.0
    if snr_pass and snr_db < 35.0:
        warnings_list.append("moderate_snr")
    stages["low_snr"] = {
        "passed": snr_pass,
        "metric": snr_db,
        "threshold": 25.0,
        "reason": "" if snr_pass else f"Low SNR ({snr_db:.1f} dB < 25 dB)",
    }
    if not snr_pass:
        rejected.append("low_snr")

    # Stage 5: Excessive clock drift / movement glitch
    drift_pass = abs(float(drift_ppm)) <= 1500.0
    stages["excessive_drift"] = {
        "passed": drift_pass,
        "metric": float(drift_ppm),
        "threshold": 1500.0,
        "reason": "" if drift_pass else f"Excessive clock drift ({drift_ppm:.1f} ppm)",
    }
    if not drift_pass:
        rejected.append("excessive_drift")

    return {
        "ok": len(rejected) == 0,
        "rejected_stages": rejected,
        "warnings": warnings_list,
        "stages": stages,
        "snr_db": snr_db,
        "peak_abs": peak_abs,
        "drift_ppm": float(drift_ppm),
    }


# ---------------------------------------------------------------------------
# 6. MESM Staggered Multi-Channel Sweeps (Majdak et al., JAES 2007)
# ---------------------------------------------------------------------------


def generate_mesm_staggered(
    ess: ArrayLike,
    meta: dict[str, Any],
    n_channels: int = 2,
    ir_len_s: float = 0.4,
) -> tuple[Float64Array, NDArray[np.int64]]:
    """Generate staggered multi-channel MESM sweeps for 1-pass capture.

    Returns ``(tx_matrix, offsets_samples)`` where ``tx_matrix`` has shape
    ``(n_channels, total_len)`` and channel ``k`` starts at
    ``offsets_samples[k] = k * ceil(ir_len_s * fs)``.
    """
    if n_channels < 1:
        raise ValueError("n_channels must be >= 1")
    if ir_len_s <= 0.0:
        raise ValueError("ir_len_s must be positive")
    ess_arr = _as_f64_1d(ess, "ess")
    fs = float(meta["fs"])
    L = float(meta["L"])

    tau1 = int(math.ceil(ir_len_s * fs))
    offsets = np.arange(n_channels, dtype=np.int64) * tau1

    # Check Majdak et al. harmonic-overlap constraint
    max_h2_span = L * math.log(2.0) * fs
    if n_channels > 1 and offsets[-1] >= max_h2_span:
        warnings.warn(
            f"MESM span {offsets[-1] / fs:.3f} s >= L*ln(2)={L * math.log(2.0):.3f} s; "
            "2nd harmonic may overlap adjacent channel IRs.",
            RuntimeWarning,
            stacklevel=2,
        )

    total_len = ess_arr.size + int(offsets[-1]) + tau1
    tx_matrix = np.zeros((n_channels, total_len), dtype=np.float64)
    for k, off in enumerate(offsets):
        tx_matrix[k, off : off + ess_arr.size] = ess_arr
    return tx_matrix, offsets


def deconvolve_mesm(
    y: ArrayLike,
    inv: ArrayLike,
    offsets_samples: ArrayLike,
) -> Float64Array:
    """Deconvolve a single-pass MESM recording into per-channel IRs.

    Returns a 2D ``float64`` array of shape ``(n_channels, slice_len)``.
    """
    y_arr = _as_f64_1d(y, "y")
    inv_arr = _as_f64_1d(inv, "inv")
    offsets = np.asarray(offsets_samples, dtype=np.int64)
    if offsets.ndim != 1 or offsets.size == 0:
        raise ValueError("offsets_samples must be a non-empty 1D array")

    ir_full, _ = deconvolve_ess(y_arr, inv_arr)
    base = inv_arr.size - 1
    n_ch = offsets.size

    if n_ch >= 2:
        slice_len = int(offsets[1] - offsets[0])
    else:
        slice_len = max(1, ir_full.size - base)

    irs = np.zeros((n_ch, slice_len), dtype=np.float64)
    for k, off in enumerate(offsets):
        start = base + int(off)
        end = start + slice_len
        if start >= ir_full.size or end <= 0:
            continue
        src_lo = max(0, start)
        src_hi = min(ir_full.size, end)
        dst_lo = src_lo - start
        dst_hi = dst_lo + (src_hi - src_lo)
        irs[k, dst_lo:dst_hi] = ir_full[src_lo:src_hi]
    return irs


# ---------------------------------------------------------------------------
# 7. Zero-Hardware BSR Rattle Detector & Lag-Offset Ranging
# ---------------------------------------------------------------------------


def _tracking_hpf_residual(
    y: Float64Array,
    f1: float,
    L: float,
    T: float,
    fs: float,
    order_cutoff: float = 10.0,
) -> Float64Array:
    """Strip fundamental + 2nd–9th harmonics using a tracking STFT HPF at ``10*f(t)``."""
    nperseg = 1024
    noverlap = 768
    freqs, times, Zxx = signal.stft(
        y,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )
    # Instantaneous sweep frequency at each STFT frame center
    t_clamped = np.clip(times, 0.0, T)
    f_exc = f1 * np.exp(t_clamped / L)
    f_hp = np.minimum(order_cutoff * f_exc, 0.45 * fs)

    # Smooth 6th-order high-pass gain per time-frequency cell
    f_safe = np.maximum(freqs[:, None], 1e-6)
    ratio = f_hp[None, :] / f_safe
    hpf_gain = 1.0 / np.sqrt(1.0 + np.power(np.clip(ratio, 0.0, 1e6), 12))
    # Suppress DC explicitly
    hpf_gain[0, :] = 0.0

    _, residual = signal.istft(
        Zxx * hpf_gain,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=True,
    )
    if residual.size >= y.size:
        return np.ascontiguousarray(residual[: y.size])
    return np.pad(residual, (0, y.size - residual.size), mode="constant")


def _estimate_burst_fundamental(
    seg: Float64Array,
    fs: float,
    f_approx: float,
) -> tuple[float, float]:
    """Estimate excitation fundamental frequency from a rattle residual burst.

    Searches normalized autocorrelation strictly in ``[0.45 * f_approx, 1.25 * f_approx]``
    to prevent octave confusion, with parabolic peak refinement.
    """
    n = seg.size
    if n < 32 or f_approx <= 1.0:
        return f_approx, 0.0

    f_lo = max(15.0, 0.45 * f_approx)
    f_hi = min(0.2 * fs, 1.25 * f_approx)
    lag_min = max(1, int(math.floor(fs / f_hi)))
    lag_max = min(n - 2, int(math.ceil(fs / f_lo)))
    if lag_max <= lag_min + 2:
        return f_approx, 0.0

    # Autocorrelation of the residual waveform via FFT
    nfft = _next_pow2(2 * n)
    S = np.fft.rfft(seg - np.mean(seg), n=nfft)
    ac = np.fft.irfft(S * np.conj(S), n=nfft)[:n]
    # Unbiased normalization by overlap length
    denom = np.maximum(np.arange(n, 0, -1, dtype=np.float64), 1.0)
    ac_unb = ac / denom
    ac0 = float(ac_unb[0])
    if ac0 <= EPS:
        return f_approx, 0.0
    ac_norm = ac_unb / ac0

    # Also compute envelope autocorrelation in case burst is pulse-train modulated
    env = np.abs(signal.hilbert(seg))
    env -= np.mean(env)
    Se = np.fft.rfft(env, n=nfft)
    ace = np.fft.irfft(Se * np.conj(Se), n=nfft)[:n] / denom
    ace_norm = ace / max(float(ace[0]), EPS)

    combined = np.maximum(ac_norm, 0.9 * ace_norm)
    sub = combined[lag_min : lag_max + 1]
    rel_idx = int(np.argmax(sub))
    lag_idx = lag_min + rel_idx
    conf = float(sub[rel_idx])
    lag_ref = _parabolic_peak(combined, lag_idx)
    if lag_ref <= 0.0:
        return f_approx, 0.0
    return float(fs / lag_ref), conf


def detect_bsr_rattle(
    y: ArrayLike,
    ir: ArrayLike,
    meta: dict[str, Any],
    fs: int = 48000,
) -> dict[str, Any]:
    """Detect BSR buzz & rattle and estimate acoustic lag-offset path length.

    Implements Klippel/Seidel-lineage detection:
    1. Time-varying tracking HPF at ``10 * f(t)`` strips fundamental & 2nd–9th THD.
    2. Sliding window checks Crest Factor ``> 12 dB`` and Excess Kurtosis ``> 6``.
    3. Recovers excitation frequency ``f_exc`` and lag offset
       ``delta_tau = t_burst - L * ln(f_exc / f1)`` separating speaker defects
       (``~0 ms``) from sympathetic room rattles (``> 0 ms``, ``d = c * delta_tau``).
    """
    y_arr = _as_f64_1d(y, "y")
    ir_arr = _as_f64_1d(ir, "ir")
    f1 = float(meta["f1"])
    L = float(meta["L"])
    T = float(meta["T"])
    n_x = int(meta.get("n_samples", round(T * fs)))

    # Estimate global propagation delay from deconvolved IR peak
    peak_idx = int(np.argmax(np.abs(ir_arr)))
    t_global_offset = max(0.0, float(peak_idx - (n_x - 1)) / float(fs))

    residual = _tracking_hpf_residual(y_arr, f1=f1, L=L, T=T, fs=float(fs), order_cutoff=10.0)

    # Sliding window Crest Factor and Excess Kurtosis on residual
    win_len = max(256, int(round(0.060 * fs)))
    hop_len = max(64, int(round(0.005 * fs)))
    if residual.size < win_len:
        return {
            "detected": False,
            "events": [],
            "residual": residual,
            "crest_db_max": 0.0,
            "kurtosis_max": 0.0,
            "f_exc_hz": None,
            "lag_s": None,
            "extra_path_m": None,
            "source_type": None,
        }

    frames = _frame_1d(residual, win_len, hop_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peaks = np.max(np.abs(frames), axis=1)
    crest_db = 20.0 * np.log10(np.maximum(peaks, EPS) / np.maximum(rms, EPS))
    kurt = stats.kurtosis(frames, axis=1, fisher=True, bias=False)
    kurt = np.nan_to_num(kurt, nan=0.0, posinf=0.0, neginf=0.0)

    # Exclude silent / numerical-floor frames and the very end where f_hp -> Nyquist
    t_centers = (np.arange(frames.shape[0]) * hop_len + 0.5 * win_len) / float(fs) - t_global_offset
    valid_time = (t_centers >= 0.02) & (t_centers <= T * 0.96)
    noise_floor_rms = max(float(np.median(rms[valid_time])) if np.any(valid_time) else 0.0, 1e-5)
    energy_ok = rms > (5.0 * noise_floor_rms)
    flagged = valid_time & energy_ok & (crest_db > 12.0) & (kurt > 6.0)

    crest_max = float(np.max(crest_db[valid_time & energy_ok])) if np.any(valid_time & energy_ok) else 0.0
    kurt_max = float(np.max(kurt[valid_time & energy_ok])) if np.any(valid_time & energy_ok) else 0.0

    # Group contiguous flagged windows into discrete rattle events
    events: list[dict[str, Any]] = []
    if np.any(flagged):
        padded = np.concatenate(([False], flagged, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)

        for s, e in zip(starts, ends):
            score = crest_db[s:e] * np.maximum(kurt[s:e], 1.0)
            best = s + int(np.argmax(score))
            w_lo = max(0, s * hop_len)
            w_hi = min(residual.size, (e - 1) * hop_len + win_len)
            seg_full = residual[w_lo:w_hi]

            # Energy-weighted centroid of the burst envelope in the residual
            sq = seg_full * seg_full
            sq_sum = float(np.sum(sq))
            if sq_sum <= EPS:
                continue
            local_t = np.arange(seg_full.size, dtype=np.float64) / float(fs)
            t_burst_s = float(w_lo / float(fs) + np.sum(local_t * sq) / sq_sum) - t_global_offset
            t_burst_clamped = float(np.clip(t_burst_s, 0.0, T))
            f_at_burst = f1 * math.exp(t_burst_clamped / L)

            # Focus autocorrelation around burst energy peak (±40 ms)
            half_ac = min(seg_full.size, int(round(0.045 * fs)))
            c_idx = int(np.argmax(sq))
            a_lo = max(0, c_idx - half_ac)
            a_hi = min(seg_full.size, c_idx + half_ac)
            f_est, conf = _estimate_burst_fundamental(seg_full[a_lo:a_hi], fs=float(fs), f_approx=f_at_burst)

            if conf >= 0.35:
                f_exc_hz = f_est
                t_exc = L * math.log(max(f_exc_hz, f1) / f1)
                lag_s = max(0.0, t_burst_s - t_exc)
            else:
                f_exc_hz = f_at_burst
                lag_s = 0.0

            extra_path_m = SPEED_OF_SOUND_M_S * lag_s
            source_type = "speaker_defect" if lag_s < 0.002 else "room_rattle"

            events.append(
                {
                    "f_exc_hz": float(f_exc_hz),
                    "t_burst_s": float(t_burst_s),
                    "crest_db": float(crest_db[best]),
                    "kurtosis": float(kurt[best]),
                    "lag_s": float(lag_s),
                    "lag_ms": float(lag_s * 1000.0),
                    "extra_path_m": float(extra_path_m),
                    "ac_confidence": float(conf),
                    "source_type": source_type,
                }
            )

        events.sort(key=lambda ev: ev["crest_db"] * ev["kurtosis"], reverse=True)

    primary = events[0] if events else None
    return {
        "detected": len(events) > 0,
        "events": events,
        "residual": residual,
        "crest_db_max": crest_max,
        "kurtosis_max": kurt_max,
        "f_exc_hz": primary["f_exc_hz"] if primary else None,
        "lag_s": primary["lag_s"] if primary else None,
        "extra_path_m": primary["extra_path_m"] if primary else None,
        "source_type": primary["source_type"] if primary else None,
    }


# ---------------------------------------------------------------------------
# 8. Hearing-Aid Howling / Feedback Safety Interlock (< 30 ms)
# ---------------------------------------------------------------------------


class HowlingInterlock:
    """Real-time narrowband feedback detector (van Waterschoot & Moonen 2011).

    Evaluates ``PAPR + PHPR + IMSD`` on consecutive short frames (default 256
    samples @ 48 kHz = 5.33 ms) and latches ``tripped = True`` within
    ``< 30 ms`` upon detecting exponential narrowband buildup.
    """

    def __init__(
        self,
        fs: int = 48000,
        frame_len: int = 256,
        n_history: int = 4,
        papr_db: float = 12.0,
        phpr_db: float = 12.0,
        imsd_max_db: float = 4.0,
        min_slope_db: float = 0.4,
        min_peak_db: float = -60.0,
    ) -> None:
        if fs <= 0 or frame_len < 32 or n_history < 3:
            raise ValueError("Invalid HowlingInterlock parameters")
        self.fs = int(fs)
        self.frame_len = int(frame_len)
        self.nfft = max(512, _next_pow2(2 * self.frame_len))
        self.n_history = int(n_history)
        self.papr_db = float(papr_db)
        self.phpr_db = float(phpr_db)
        self.imsd_max_db = float(imsd_max_db)
        self.min_slope_db = float(min_slope_db)
        self.min_peak_db = float(min_peak_db)

        self._window = signal.windows.hann(self.frame_len, sym=False)
        self._win_norm = max(float(np.sum(self._window)), EPS)
        self._freqs = np.fft.rfftfreq(self.nfft, d=1.0 / float(self.fs))
        self._history: list[Float64Array] = []
        self.tripped: bool = False
        self.trip_sample: int | None = None
        self.trip_time_ms: float | None = None
        self.trip_freq_hz: float | None = None
        self.samples_processed: int = 0
        self.last_metrics: dict[str, float] = {}

    def reset(self) -> None:
        """Clear history and reset latched mute state."""
        self._history.clear()
        self.tripped = False
        self.trip_sample = None
        self.trip_time_ms = None
        self.trip_freq_hz = None
        self.samples_processed = 0
        self.last_metrics = {}

    def process_frame(self, frame: ArrayLike) -> bool:
        """Process one audio frame and return ``True`` if interlock has tripped."""
        x = _as_f64_1d(frame, "frame")
        if x.size != self.frame_len:
            if x.size < self.frame_len:
                buf = np.zeros(self.frame_len, dtype=np.float64)
                buf[: x.size] = x
                x = buf
            else:
                x = x[: self.frame_len]

        self.samples_processed += self.frame_len
        if self.tripped:
            return True

        spec = np.fft.rfft(x * self._window, n=self.nfft)
        mag = np.abs(spec) * (2.0 / self._win_norm)
        power = mag * mag
        mag_db = 20.0 * np.log10(np.maximum(mag, EPS))

        self._history.append(mag_db)
        if len(self._history) > self.n_history:
            self._history.pop(0)

        # Ignore DC and lowest bin to prevent DC offset false trips
        search_power = power.copy()
        search_power[:2] = 0.0
        k_peak = int(np.argmax(search_power))
        p_peak = float(power[k_peak])
        peak_db = float(mag_db[k_peak])

        mean_pow = max(float(np.mean(power[1:])), EPS)
        papr = 10.0 * math.log10(max(p_peak / mean_pow, EPS))

        # PHPR against 2nd and 3rd harmonic bins (±1 bin neighborhood)
        phpr_vals: list[float] = []
        for h in (2, 3):
            kh = h * k_peak
            if kh < power.size:
                lo = max(0, kh - 1)
                hi = min(power.size, kh + 2)
                p_harm = max(float(np.max(power[lo:hi])), EPS)
                phpr_vals.append(10.0 * math.log10(max(p_peak / p_harm, EPS)))
        phpr = min(phpr_vals) if phpr_vals else 60.0

        # IMSD over tracked history at peak bin
        mean_slope = 0.0
        imsd = 999.0
        if len(self._history) >= self.n_history:
            vals = np.array([h[k_peak] for h in self._history], dtype=np.float64)
            slopes = np.diff(vals)
            mean_slope = float(np.mean(slopes))
            imsd = float(np.sqrt(np.mean((slopes - mean_slope) ** 2)))

        self.last_metrics = {
            "papr_db": float(papr),
            "phpr_db": float(phpr),
            "imsd_db": float(imsd),
            "mean_slope_db": float(mean_slope),
            "peak_freq_hz": float(self._freqs[k_peak]),
            "peak_db": float(peak_db),
        }

        if (
            len(self._history) >= self.n_history
            and peak_db >= self.min_peak_db
            and papr >= self.papr_db
            and phpr >= self.phpr_db
            and mean_slope >= self.min_slope_db
            and imsd <= self.imsd_max_db
        ):
            self.tripped = True
            self.trip_sample = self.samples_processed
            self.trip_time_ms = 1000.0 * float(self.samples_processed) / float(self.fs)
            self.trip_freq_hz = float(self._freqs[k_peak])
        return self.tripped


# ---------------------------------------------------------------------------
# 9. Exact 6-Step Lundeby (1995) Truncation & ISO 3382-1 Metrics
# ---------------------------------------------------------------------------


def _fit_line(t: Float64Array, y: Float64Array) -> tuple[float, float]:
    """Least-squares linear fit returning ``(slope, intercept)``."""
    t_mean = float(np.mean(t))
    y_mean = float(np.mean(y))
    dt = t - t_mean
    denom = float(np.dot(dt, dt))
    if denom <= EPS:
        return 0.0, y_mean
    slope = float(np.dot(dt, y - y_mean)) / denom
    intercept = y_mean - slope * t_mean
    return slope, intercept


def _bin_energy(e: Float64Array, bin_len: int, fs: float) -> tuple[Float64Array, Float64Array]:
    """Average squared IR energy into non-overlapping bins of ``bin_len`` samples."""
    n_bins = max(1, e.size // bin_len)
    trimmed = e[: n_bins * bin_len].reshape(n_bins, bin_len)
    p_b = np.mean(trimmed, axis=1)
    t_b = (np.arange(n_bins, dtype=np.float64) + 0.5) * float(bin_len) / fs
    return t_b, p_b


def lundeby_iso3382(
    ir: ArrayLike,
    fs: int = 48000,
) -> dict[str, Any]:
    """Compute ISO 3382-1 acoustic metrics with exact Lundeby (1995) truncation.

    Uses the exact discrete Schroeder tail correction
    ``C_disc = fs * 10^(L_fit(tc)/10) * T_late / (6 * ln(10))``.

    Returns ``EDT, T20, T30, C50, C80, D50, Ts_ms, tc_s`` plus diagnostics.
    """
    ir_arr = _as_f64_1d(ir, "ir")
    if fs <= 0:
        raise ValueError("fs must be positive")
    if ir_arr.size < 16:
        raise ValueError("ir is too short for Lundeby ISO 3382-1 analysis")

    fs_f = float(fs)
    peak_idx = int(np.argmax(np.abs(ir_arr)))
    h = ir_arr[peak_idx:]
    n = h.size
    duration_s = float(n) / fs_f
    e = h * h

    # Step 1: Initial energy binning (10-50 ms intervals)
    bin_len = max(1, min(int(round(0.030 * fs_f)), max(1, n // 20)))
    t_b, p_b = _bin_energy(e, bin_len, fs_f)
    L_b = 10.0 * np.log10(np.maximum(p_b, EPS))
    L_peak = float(np.max(L_b))

    # Step 2: Estimate initial noise floor from tail 10%
    n_tail_bins = max(2, int(math.ceil(0.10 * t_b.size)))
    noise_e = float(np.mean(p_b[-n_tail_bins:]))
    L_noise = 10.0 * math.log10(max(noise_e, EPS))

    # Step 3: Initial regression slope between peak and (L_noise + 10 dB)
    fit_mask = (L_b >= L_noise + 10.0) & (L_b <= L_peak - 2.0)
    if np.sum(fit_mask) < 3:
        fit_mask = L_b >= L_noise + 5.0
    if np.sum(fit_mask) < 3:
        slope = -60.0 / max(duration_s * 0.5, 0.05)
        intercept = L_peak
    else:
        slope, intercept = _fit_line(t_b[fit_mask], L_b[fit_mask])
        if slope >= -1e-3:
            slope = -60.0 / max(duration_s * 0.5, 0.05)
            intercept = L_peak

    T_late = min(max(-60.0 / slope, 0.02), duration_s * 5.0)
    # Step 4: Preliminary crosspoint t_c
    t_c = float(np.clip((L_noise - intercept) / slope, bin_len / fs_f, duration_s))

    # Step 5: Re-bin to ~5 intervals per 10 dB of decay
    bin_len_new = max(1, min(int(round((T_late / 30.0) * fs_f)), max(1, n // 20)))
    if bin_len_new != bin_len:
        t_b, p_b = _bin_energy(e, bin_len_new, fs_f)
        L_b = 10.0 * np.log10(np.maximum(p_b, EPS))
        L_peak = float(np.max(L_b))

    # Step 6: Iterate up to 6 times to converge crosspoint & late decay slope
    for _ in range(6):
        t_c_prev = t_c
        # Safety margin of 0.1 * T_late after crosspoint for noise estimation
        noise_start_t = min(t_c + 0.10 * T_late, 0.90 * duration_s)
        noise_mask = t_b >= noise_start_t
        if np.sum(noise_mask) < 2:
            noise_mask = np.zeros(t_b.size, dtype=bool)
            noise_mask[-max(2, t_b.size // 10) :] = True
        noise_e = float(np.mean(p_b[noise_mask]))
        L_noise = 10.0 * math.log10(max(noise_e, EPS))

        # Fit 15-25 dB range sitting 5-10 dB above noise floor
        lo_db = L_noise + 7.0
        hi_db = min(L_noise + 27.0, L_peak - 2.0)
        if hi_db - lo_db < 6.0:
            lo_db = L_noise + 5.0
            hi_db = L_peak
        reg_mask = (t_b <= t_c) & (L_b >= lo_db) & (L_b <= hi_db)
        if np.sum(reg_mask) < 3:
            reg_mask = (t_b <= t_c) & (L_b >= L_noise + 5.0)
        if np.sum(reg_mask) >= 3:
            s_new, b_new = _fit_line(t_b[reg_mask], L_b[reg_mask])
            if s_new < -1e-3:
                slope, intercept = s_new, b_new
                T_late = min(max(-60.0 / slope, 0.02), duration_s * 5.0)

        t_c = float(np.clip((L_noise - intercept) / slope, bin_len_new / fs_f, duration_s))
        if abs(t_c - t_c_prev) < 0.001:
            break

    # Exact discrete Schroeder tail correction (note: 6*ln(10), NOT 60*ln(10))
    n_c = int(np.clip(round(t_c * fs_f), 1, n))
    t_c = float(n_c) / fs_f
    L_fit_tc = intercept + slope * t_c
    c_disc = (fs_f * (10.0 ** (L_fit_tc / 10.0)) * T_late) / (6.0 * math.log(10.0))
    if not math.isfinite(c_disc) or c_disc < 0.0:
        c_disc = 0.0

    edc = c_disc + np.cumsum(e[:n_c][::-1])[::-1]
    edc0 = max(float(edc[0]), EPS)
    edc_db = 10.0 * np.log10(np.maximum(edc, EPS) / edc0)
    t_vec = np.arange(n_c, dtype=np.float64) / fs_f

    # Estimate dynamic range / SNR of the IR
    if noise_e <= EPS:
        snr_db = 120.0
    else:
        snr_db = float(min(120.0, L_peak - L_noise))

    def _fit_rt(top_db: float, bot_db: float, min_snr: float) -> float:
        if snr_db < min_snr:
            return float("nan")
        mask = (edc_db <= top_db) & (edc_db >= bot_db)
        if np.sum(mask) < 3:
            return float("nan")
        s, _ = _fit_line(t_vec[mask], edc_db[mask])
        if s >= -1e-6:
            return float("nan")
        return float(-60.0 / s)

    edt = _fit_rt(0.0, -10.0, min_snr=15.0)
    t20 = _fit_rt(-5.0, -25.0, min_snr=35.0)
    t30 = _fit_rt(-5.0, -35.0, min_snr=45.0)

    # Clarity (C50, C80), Definition (D50), Centre Time (Ts_ms)
    n50 = int(round(0.050 * fs_f))
    n80 = int(round(0.080 * fs_f))
    e_total = max(float(edc[0]), EPS)
    e_50 = float(np.sum(e[: min(n50, n_c)]))
    e_80 = float(np.sum(e[: min(n80, n_c)]))
    c50 = 10.0 * math.log10(max(e_50, EPS) / max(e_total - e_50, EPS))
    c80 = 10.0 * math.log10(max(e_80, EPS) / max(e_total - e_80, EPS))
    d50 = float(np.clip(e_50 / e_total, 0.0, 1.0))

    tau_tail = T_late / (6.0 * math.log(10.0))
    first_moment = float(np.sum(t_vec * e[:n_c])) + c_disc * (t_c + tau_tail)
    ts_ms = 1000.0 * first_moment / e_total

    return {
        "EDT": edt,
        "T20": t20,
        "T30": t30,
        "C50": float(c50),
        "C80": float(c80),
        "D50": d50,
        "Ts_ms": float(ts_ms),
        "tc_s": float(t_c),
        "T_late": float(T_late),
        "snr_db": snr_db,
        "C_disc": float(c_disc),
        "L_noise_db": float(L_noise),
        "peak_idx": peak_idx,
        "edc_db": edc_db,
    }


# ---------------------------------------------------------------------------
# 10. Dual-Channel LTW H1 Transfer Function with GCC-PHAT Alignment
# ---------------------------------------------------------------------------


def music_ltw_transfer_function(
    ref: ArrayLike,
    mic: ArrayLike,
    fs: int = 48000,
    ppo: int = 12,
    min_coherence: float = 0.75,
) -> dict[str, Any]:
    """Compute dual-channel ``H1 = Gxy / Gxx`` with GCC-PHAT delay alignment.

    Aggregates cross- and auto-spectra into ``1/ppo``-octave log-spaced bands
    and marks frequency buckets meeting ``coherence >= min_coherence``.
    """
    ref_arr = _as_f64_1d(ref, "ref")
    mic_arr = _as_f64_1d(mic, "mic")
    n_common = min(ref_arr.size, mic_arr.size)
    if n_common < 256:
        raise ValueError("ref and mic must have at least 256 samples")
    if ppo <= 0:
        raise ValueError("ppo must be positive")
    ref_arr = ref_arr[:n_common]
    mic_arr = mic_arr[:n_common]

    # Step 1: GCC-PHAT delay estimation (mic relative to ref)
    gcc_len = min(n_common, 4 * int(fs))
    nfft_gcc = _next_pow2(2 * gcc_len)
    R = np.fft.rfft(mic_arr[:gcc_len], n=nfft_gcc) * np.conj(
        np.fft.rfft(ref_arr[:gcc_len], n=nfft_gcc)
    )
    R_phat = R / np.maximum(np.abs(R), 1e-12)
    cc = np.fft.irfft(R_phat, n=nfft_gcc)
    max_lag = min(gcc_len // 2, int(round(0.5 * fs)))
    pos_cc = cc[: max_lag + 1]
    neg_cc = cc[nfft_gcc - max_lag :]
    cc_centered = np.concatenate([neg_cc, pos_cc])
    delay_samples = int(np.argmax(cc_centered)) - max_lag

    if delay_samples > 0 and delay_samples < n_common - 128:
        ref_a = ref_arr[: n_common - delay_samples]
        mic_a = mic_arr[delay_samples:]
    elif delay_samples < 0 and (-delay_samples) < n_common - 128:
        shift = -delay_samples
        ref_a = ref_arr[shift:]
        mic_a = mic_arr[: n_common - shift]
    else:
        delay_samples = 0
        ref_a = ref_arr
        mic_a = mic_arr

    # Step 2: Welch/STFT cross-spectral H1 with 75% overlap
    nfft = min(8192, max(512, 1 << int(math.floor(math.log2(max(ref_a.size / 4.0, 512.0))))))
    nfft = min(nfft, _next_pow2(ref_a.size))
    if ref_a.size < nfft:
        nfft = ref_a.size
    hop = max(1, nfft // 4)
    win = signal.windows.hann(nfft, sym=False)
    win_energy = max(float(np.sum(win * win)), EPS)

    frames_x = _frame_1d(ref_a, nfft, hop) * win[None, :]
    frames_y = _frame_1d(mic_a, nfft, hop) * win[None, :]
    X = np.fft.rfft(frames_x, n=nfft, axis=1)
    Y = np.fft.rfft(frames_y, n=nfft, axis=1)

    Gxx = np.mean((X * np.conj(X)).real, axis=0) / win_energy
    Gyy = np.mean((Y * np.conj(Y)).real, axis=0) / win_energy
    Gxy = np.mean(Y * np.conj(X), axis=0) / win_energy

    freqs_lin = np.fft.rfftfreq(nfft, d=1.0 / float(fs))
    H1_lin = Gxy / np.maximum(Gxx, EPS)
    coh_lin = np.clip((np.abs(Gxy) ** 2) / np.maximum(Gxx * Gyy, EPS), 0.0, 1.0)

    # Step 3: 1/ppo-octave frequency bucket aggregation + coherence gating
    f_min = max(20.0, float(freqs_lin[1]) if freqs_lin.size > 1 else 20.0)
    f_max = min(20000.0, 0.45 * float(fs))
    n_bands = int(math.floor(ppo * math.log2(f_max / f_min))) + 1
    f_centers = f_min * (2.0 ** (np.arange(n_bands, dtype=np.float64) / float(ppo)))
    half_bw = 2.0 ** (0.5 / float(ppo))

    H1_band = np.zeros(n_bands, dtype=np.complex128)
    coh_band = np.zeros(n_bands, dtype=np.float64)
    for i, fc in enumerate(f_centers):
        bmask = (freqs_lin >= fc / half_bw) & (freqs_lin <= fc * half_bw)
        if not np.any(bmask):
            nearest = int(np.argmin(np.abs(freqs_lin - fc)))
            H1_band[i] = H1_lin[nearest]
            coh_band[i] = coh_lin[nearest]
        else:
            H1_band[i] = np.mean(Gxy[bmask]) / max(float(np.mean(Gxx[bmask])), EPS)
            coh_band[i] = float(np.mean(coh_lin[bmask]))

    valid = coh_band >= float(min_coherence)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(H1_band), EPS))
    phase_rad = np.angle(H1_band)

    return {
        "delay_samples": int(delay_samples),
        "delay_ms": 1000.0 * float(delay_samples) / float(fs),
        "freqs": f_centers,
        "H1": H1_band,
        "mag_db": mag_db,
        "phase_rad": phase_rad,
        "coherence": coh_band,
        "valid": valid,
        "freqs_lin": freqs_lin,
        "H1_lin": H1_lin,
        "coherence_lin": coh_lin,
    }


# ---------------------------------------------------------------------------
# 11. 2-Mic DMA Virtual Figure-of-8 & ISO 3382-1 J_LF (LF80)
# ---------------------------------------------------------------------------


def dma_virtual_fig8_lf80(
    m1: ArrayLike,
    m2: ArrayLike,
    fs: int = 48000,
    d_m: float = 0.038,
    wng_lambda: float = 2.5e-4,
) -> dict[str, Any]:
    """Synthesize a WNG-regularized virtual Fig-8 from a 2-mic DMA and compute ``J_LF``.

    Assumes two omnidirectional microphones separated by ``d_m`` (default 38 mm)
    along the lateral axis, so broadside arrivals (direct sound) cancel in the
    differential channel while lateral arrivals (``5–80 ms``) are preserved
    with unit gain across ``125–1000 Hz`` octaves.
    """
    m1_arr = _as_f64_1d(m1, "m1")
    m2_arr = _as_f64_1d(m2, "m2")
    n = min(m1_arr.size, m2_arr.size)
    if n < 32:
        raise ValueError("m1 and m2 must have at least 32 samples")
    if d_m <= 0.0:
        raise ValueError("d_m must be positive")
    m1_arr = m1_arr[:n]
    m2_arr = m2_arr[:n]

    fs_f = float(fs)
    tau_d = float(d_m) / SPEED_OF_SOUND_M_S

    # Pad to avoid circular wrap from the differential EQ filter
    pad = max(256, int(round(0.02 * fs_f)))
    nfft = _next_pow2(n + pad)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs_f)
    omega = 2.0 * np.pi * freqs

    M1 = np.fft.rfft(m1_arr, n=nfft)
    M2 = np.fft.rfft(m2_arr, n=nfft)

    # Virtual omni (sum) and WNG-regularized dipole (virtual Fig-8)
    O = 0.5 * (M1 + M2)
    D = M1 - M2
    H_d = 1j * 2.0 * np.sin(0.5 * omega * tau_d)
    E_reg = np.conj(H_d) / (np.abs(H_d) ** 2 + float(wng_lambda))
    F8 = D * E_reg
    F8[0] = 0.0

    omni = np.ascontiguousarray(np.fft.irfft(O, n=nfft)[:n])
    fig8 = np.ascontiguousarray(np.fft.irfft(F8, n=nfft)[:n])

    peak_idx = int(np.argmax(np.abs(omni)))
    n5 = int(round(0.005 * fs_f))
    n80 = int(round(0.080 * fs_f))

    def _compute_lf(o_sig: Float64Array, f_sig: Float64Array, n_pre: int = 0) -> float:
        o_lo = max(0, peak_idx - n_pre)
        o_seg = o_sig[o_lo : min(o_sig.size, peak_idx + n80)]
        f_lo = peak_idx + n5
        f_hi = min(f_sig.size, peak_idx + n80)
        if f_hi <= f_lo or o_seg.size == 0:
            return 0.0
        f_seg = f_sig[f_lo:f_hi]
        e_omni = float(np.sum(o_seg * o_seg))
        e_fig8 = float(np.sum(f_seg * f_seg))
        if e_omni <= EPS:
            return 0.0
        return float(e_fig8 / e_omni)

    # ISO 3382-1: J_LF evaluated across 125, 250, 500, 1000 Hz octave bands.
    # Because sosfiltfilt is zero-phase, include symmetric direct-sound
    # pre-ringing (~3/fc) in omni so direct energy is not half-truncated.
    nyq = 0.5 * fs_f
    oct_centers = (125, 250, 500, 1000)
    j_lf_octaves: dict[int, float] = {}
    sqrt2 = math.sqrt(2.0)
    for fc in oct_centers:
        flo = fc / sqrt2
        fhi = min(fc * sqrt2, 0.95 * nyq)
        if flo >= fhi:
            continue
        sos = signal.butter(4, [flo / nyq, fhi / nyq], btype="bandpass", output="sos")
        if omni.size > 30:
            o_bp = signal.sosfiltfilt(sos, omni)
            f_bp = signal.sosfiltfilt(sos, fig8)
            n_pre = int(round((3.0 / float(fc)) * fs_f))
        else:
            o_bp = signal.sosfilt(sos, omni)
            f_bp = signal.sosfilt(sos, fig8)
            n_pre = 0
        j_lf_octaves[fc] = _compute_lf(o_bp, f_bp, n_pre=n_pre)

    # Broadband covering the four octave bands (88.4 - 1414 Hz)
    flo_bb = 125.0 / sqrt2
    fhi_bb = min(1000.0 * sqrt2, 0.95 * nyq)
    sos_bb = signal.butter(4, [flo_bb / nyq, fhi_bb / nyq], btype="bandpass", output="sos")
    if omni.size > 30:
        o_bb = signal.sosfiltfilt(sos_bb, omni)
        f_bb = signal.sosfiltfilt(sos_bb, fig8)
        n_pre_bb = int(round((3.0 / 125.0) * fs_f))
    else:
        o_bb = signal.sosfilt(sos_bb, omni)
        f_bb = signal.sosfilt(sos_bb, fig8)
        n_pre_bb = 0
    j_lf_broadband = _compute_lf(o_bb, f_bb, n_pre=n_pre_bb)

    j_lf = float(np.mean(list(j_lf_octaves.values()))) if j_lf_octaves else j_lf_broadband

    return {
        "fig8": fig8,
        "omni": omni,
        "J_LF": j_lf,
        "J_LF_broadband": j_lf_broadband,
        "J_LF_octaves": j_lf_octaves,
        "peak_idx": peak_idx,
        "wng_lambda": float(wng_lambda),
    }
