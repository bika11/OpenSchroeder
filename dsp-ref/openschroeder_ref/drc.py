# SPDX-License-Identifier: MIT OR Apache-2.0
"""Float64 reference perceptual DRC solver and psychoacoustic utilities.

Clean-room reference implementation of OpenSchroeder Spec 0003:
- Spatial RMS averaging & Room Knowledge convergence metric
- Constant-Q Tukey Frequency-Dependent Windowing (FDW)
- Real-cepstrum minimum-phase / excess-phase split & 3-signal NMP null mask
- Glasberg-Moore ERB-rate (Cam) & RoEx asymmetric excitation pattern
- Fazenda (2015) modal-decay audibility limit
- Excursion-aware Shannon water-filling boost budget (c_i ~ 1/f^4)
- Headroom-preserving Brent 1D asymmetric target auto-anchoring
- Exact RBJ biquad coefficients & cancellation-safe magnitude response
- Greedy + bounded nonlinear least-squares PEQ fitting
- Wrap-free circular cosine APF2 crossover phase alignment
- Kirkeby mixed-phase FIR synthesis with backward-masking pre-ringing gate
- SOCP minimax (L_inf) multi-seat FIR solver via CVXPY + CLARABEL
- ISO 226:2023 equal-loudness delta curve
- Envelope-normalized Chebyshev virtual bass synthesis (LR4 split)
- Exact one-sided ABX binomial p-value
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cvxpy as cp
import numpy as np
from scipy.optimize import least_squares, minimize, minimize_scalar
from scipy.signal import butter, sosfilt
from scipy.stats import binomtest


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _to_f64_1d(arr: Any, name: str = "array") -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values")
    return out


# ---------------------------------------------------------------------------
# 1. Spatial RMS averaging & Room Knowledge %
# ---------------------------------------------------------------------------


def spatial_rms_average(
    mags_list: Sequence[np.ndarray] | np.ndarray,
    weights: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """Coherence/trust-weighted RMS (power) average of linear magnitude spectra.

    |H_rms(f)| = sqrt(sum_m w_tilde_m(f) * |H_m(f)|^2)
    """
    mags = np.asarray(mags_list, dtype=np.float64)
    if mags.ndim != 2 or mags.shape[0] == 0:
        raise ValueError(f"mags_list must have shape (M, F) with M >= 1, got {mags.shape}")
    if not np.all(np.isfinite(mags)):
        raise ValueError("mags_list contains non-finite values")

    n_mics, n_bins = mags.shape
    if weights is None:
        w = np.full((n_mics, n_bins), 1.0 / n_mics, dtype=np.float64)
    else:
        w_raw = np.asarray(weights, dtype=np.float64)
        if w_raw.ndim == 1:
            if w_raw.shape[0] != n_mics:
                raise ValueError(f"1D weights length {w_raw.shape[0]} != {n_mics}")
            w_raw = np.broadcast_to(w_raw[:, None], (n_mics, n_bins)).copy()
        elif w_raw.ndim == 2:
            if w_raw.shape != (n_mics, n_bins):
                raise ValueError(f"2D weights shape {w_raw.shape} != {(n_mics, n_bins)}")
            w_raw = w_raw.copy()
        else:
            raise ValueError(f"weights must be 1D or 2D, got shape {w_raw.shape}")
        w_raw = np.maximum(w_raw, 0.0)
        denom = np.sum(w_raw, axis=0, keepdims=True)
        uniform = np.full((n_mics, n_bins), 1.0 / n_mics, dtype=np.float64)
        w = np.where(denom > 0.0, w_raw / np.where(denom > 0.0, denom, 1.0), uniform)

    power = np.sum(w * (mags * mags), axis=0)
    return np.sqrt(np.maximum(power, 0.0))


def _third_octave_band_db(mags_lin: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Aggregate linear magnitude spectrum into ISO 1/3-octave RMS dB bands."""
    f_min = max(float(freqs.min()), 20.0)
    f_max = min(float(freqs.max()), 20000.0)
    k_lo = int(np.floor(3.0 * np.log2(f_min / 1000.0)))
    k_hi = int(np.ceil(3.0 * np.log2(f_max / 1000.0)))
    edge_factor = 2.0 ** (1.0 / 6.0)
    vals: list[float] = []
    for k in range(k_lo, k_hi + 1):
        fc = 1000.0 * (2.0 ** (k / 3.0))
        mask = (freqs >= fc / edge_factor) & (freqs < fc * edge_factor)
        if np.any(mask):
            p = float(np.mean(mags_lin[mask] ** 2))
            vals.append(10.0 * np.log10(max(p, 1e-24)))
    if not vals:
        p = float(np.mean(mags_lin**2))
        return np.array([10.0 * np.log10(max(p, 1e-24))], dtype=np.float64)
    return np.asarray(vals, dtype=np.float64)


def room_knowledge_pct(
    running_history: Sequence[np.ndarray] | np.ndarray,
    freqs: np.ndarray | None = None,
    target_delta_db: float = 0.3,
) -> float:
    """Convert marginal 1/3-octave RMS dB change between latest captures to [0, 100]%.

    Maps delta_db == 0.0 -> 100.0% and delta_db == target_delta_db (0.3 dB) -> 90.0%,
    strictly >= 90.0% once the marginal change converges below 0.3 dB.
    """
    hist = np.asarray(running_history, dtype=np.float64)
    if hist.ndim == 1:
        # Scalar deltas history fallback is not meaningful; treat as < 2 captures.
        return 0.0
    if hist.shape[0] < 2:
        return 0.0
    if not np.all(np.isfinite(hist)):
        raise ValueError("running_history contains non-finite values")
    if target_delta_db <= 0.0:
        raise ValueError("target_delta_db must be positive")

    prev = np.maximum(hist[-2], 1e-12)
    curr = np.maximum(hist[-1], 1e-12)

    if freqs is not None:
        f = _to_f64_1d(freqs, "freqs")
        if f.shape[0] != hist.shape[1]:
            raise ValueError("freqs length must match running_history feature axis")
        prev_db = _third_octave_band_db(prev, f)
        curr_db = _third_octave_band_db(curr, f)
    else:
        prev_db = 20.0 * np.log10(prev)
        curr_db = 20.0 * np.log10(curr)

    delta_db = float(np.sqrt(np.mean((curr_db - prev_db) ** 2)))
    pct = 100.0 * (0.9 ** (delta_db / target_delta_db))
    return float(np.clip(pct, 0.0, 100.0))


# ---------------------------------------------------------------------------
# 2. Constant-Q Tukey Frequency-Dependent Windowing (FDW)
# ---------------------------------------------------------------------------


def fdw_response(
    ir: np.ndarray,
    peak_idx: int,
    fs: float,
    freqs: np.ndarray,
    n_cycles: float = 15.0,
    alpha: float = 0.25,
) -> np.ndarray:
    """Evaluate constant-Q symmetric Tukey FDW DTFT directly on log-freq grid.

    Window center weight w[peak_idx] == 1.0 (no sum normalization needed).
    Phase is referenced to peak_idx so a pure impulse at peak_idx yields 1+0j.
    """
    h = _to_f64_1d(ir, "ir")
    f = _to_f64_1d(freqs, "freqs")
    if fs <= 0.0:
        raise ValueError("fs must be positive")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    if n_cycles <= 0.0:
        raise ValueError("n_cycles must be positive")

    n_len = h.shape[0]
    p0 = int(np.clip(peak_idx, 0, n_len - 1))
    t_min = 0.001
    t_max = n_len / fs
    out = np.empty(f.shape[0], dtype=np.complex128)
    two_pi_over_fs = 2.0 * np.pi / fs

    for k, fk in enumerate(f):
        fk_safe = max(float(fk), 1.0)
        t_w = float(np.clip(n_cycles / fk_safe, t_min, t_max))
        half_w = max(0.5 * t_w * fs, 1.0)
        lo = max(0, int(np.floor(p0 - half_w)))
        hi = min(n_len, int(np.ceil(p0 + half_w)) + 1)
        idx = np.arange(lo, hi, dtype=np.float64)
        dn = idx - float(p0)
        u = np.abs(dn) / half_w

        if alpha <= 0.0:
            w = (u <= 1.0).astype(np.float64)
        else:
            flat_end = 1.0 - alpha
            w = np.zeros_like(u)
            w[u <= flat_end] = 1.0
            taper_mask = (u > flat_end) & (u <= 1.0)
            if np.any(taper_mask):
                w[taper_mask] = 0.5 * (
                    1.0 + np.cos(np.pi * (u[taper_mask] - flat_end) / alpha)
                )

        # Ensure exact unity at direct peak
        if lo <= p0 < hi:
            w[p0 - lo] = 1.0

        phase = -two_pi_over_fs * float(fk) * dn
        out[k] = np.sum(h[lo:hi] * w * np.exp(1j * phase))

    return out


# ---------------------------------------------------------------------------
# 3. Real-cepstrum MP/EP split & 3-signal NMP null mask
# ---------------------------------------------------------------------------


def cepstrum_min_phase_split(
    ir: np.ndarray,
    n_fft: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split impulse response into (H_min, H_ex) via zero-padded real cepstrum.

    Returns full-spectrum complex128 arrays of length n_fft.
    When n_fft is None, pads to nextpow2(max(4 * len(ir), 65536)).
    """
    h = _to_f64_1d(ir, "ir")
    n_len = h.shape[0]
    if n_fft is None:
        n_fft_eff = _next_pow2(max(4 * n_len, 65536))
    else:
        n_fft_eff = _next_pow2(max(int(n_fft), n_len))

    h_spec = np.fft.fft(h, n=n_fft_eff)
    mag = np.abs(h_spec)
    peak = max(float(np.max(mag)), 1e-30)
    # Tight floor preserves deep non-minimum-phase zero magnitudes (< 1e-4 dB round-trip)
    floor = 1e-10 * peak
    mag_safe = np.maximum(mag, floor)

    cep = np.fft.ifft(np.log(mag_safe)).real
    w_c = np.zeros(n_fft_eff, dtype=np.float64)
    w_c[0] = 1.0
    w_c[1 : n_fft_eff // 2] = 2.0
    if n_fft_eff % 2 == 0:
        w_c[n_fft_eff // 2] = 1.0

    h_min = np.exp(np.fft.fft(w_c * cep))
    h_ex = h_spec / np.where(np.abs(h_min) > 1e-30, h_min, 1e-30)
    return h_min, h_ex


def _log_freq_smooth(freqs: np.ndarray, vals: np.ndarray, width_oct: float = 1.0) -> np.ndarray:
    """Gaussian-weighted smoothing in log2-frequency domain."""
    log_f = np.log2(np.maximum(freqs, 1.0))
    sigma = width_oct / 2.3548200450309493  # FWHM = width_oct
    diff = log_f[:, None] - log_f[None, :]
    if freqs.shape[0] <= 2048:
        w = np.exp(-0.5 * (diff / sigma) ** 2)
        w_sum = np.sum(w, axis=1)
        return (w @ vals) / np.maximum(w_sum, 1e-30)

    # Chunked fallback for very large linear FFT grids
    out = np.empty_like(vals)
    # Sample onto 48 PPO log grid for O(N) smoothing, then interpolate back
    grid_log_f = np.linspace(log_f.min(), log_f.max(), 512)
    grid_vals = np.interp(grid_log_f, log_f, vals)
    gd = grid_log_f[:, None] - grid_log_f[None, :]
    gw = np.exp(-0.5 * (gd / sigma) ** 2)
    gw_smooth = (gw @ grid_vals) / np.maximum(np.sum(gw, axis=1), 1e-30)
    out[:] = np.interp(log_f, grid_log_f, gw_smooth)
    return out


def nmp_null_mask(
    freqs: np.ndarray,
    h_complex: np.ndarray,
    h_min: np.ndarray,
    spatial_std_db: np.ndarray | None = None,
) -> np.ndarray:
    """Compute 3-signal boost-inhibition mask M_boost(f) in [0, 1].

    Combines:
      1. Excess group delay + 1/6-oct excess-phase slope with DecayCore sigmoid gate
      2. Spatial variance penalty (sigma_dB > 4.0 dB)
      3. Narrow deep notch penalty (dip > 6 dB below 1-oct envelope, Q > 3)
    """
    f = _to_f64_1d(freqs, "freqs")
    hc = np.asarray(h_complex, dtype=np.complex128)
    hm = np.asarray(h_min, dtype=np.complex128)
    if hc.shape != f.shape or hm.shape != f.shape:
        raise ValueError("freqs, h_complex, and h_min must have identical 1D shape")
    if f.shape[0] < 3:
        return np.ones_like(f, dtype=np.float64)

    f_safe = np.maximum(f, 1.0)
    omega = 2.0 * np.pi * f
    h_ex = hc / np.where(np.abs(hm) > 1e-30, hm, 1e-30)
    phi_ex = np.unwrap(np.angle(h_ex))

    # Strip bulk linear TOA delay using robust median slope
    dphi = np.gradient(phi_ex, omega)
    tau_bulk = float(np.median(dphi))
    phi_ex_det = phi_ex - tau_bulk * omega
    tau_ex = -np.gradient(phi_ex_det, omega)

    # Signal 1a: Excess group delay vs half-cycle threshold with DecayCore sigmoid
    # Normalize ratio relative to threshold theta(f) = 0.5 / f
    gd_cycles = np.abs(tau_ex) * f_safe
    gd_margin = (gd_cycles - 0.5) * 4.0
    c_gd = 1.0 / (1.0 + np.exp(np.clip(1.5 * gd_margin, -60.0, 60.0)))

    # Signal 1b: 1/6-octave excess phase excursion > 90 deg (pi/2 rad)
    half_band = 2.0 ** (1.0 / 12.0)
    phi_lo = np.interp(f_safe / half_band, f_safe, phi_ex_det)
    phi_hi = np.interp(f_safe * half_band, f_safe, phi_ex_det)
    dphi_sixth = np.abs(phi_hi - phi_lo)
    dphi_margin = (dphi_sixth / (0.5 * np.pi) - 1.0) * 4.0
    c_dphi = 1.0 / (1.0 + np.exp(np.clip(1.5 * dphi_margin, -60.0, 60.0)))

    # Signal 2: Spatial variance (> 4.0 dB)
    if spatial_std_db is not None:
        sstd = _to_f64_1d(spatial_std_db, "spatial_std_db")
        if sstd.shape != f.shape:
            raise ValueError("spatial_std_db must match freqs shape")
        c_spatial = 1.0 / (1.0 + np.exp(np.clip(1.5 * (sstd - 4.0), -60.0, 60.0)))
    else:
        c_spatial = np.ones_like(f, dtype=np.float64)

    # Signal 3: Narrow deep notch (> 6 dB below 1-oct envelope with Q > 3)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(hc), 1e-12))
    env_db = _log_freq_smooth(f_safe, mag_db, width_oct=1.0)
    dip_db = np.maximum(env_db - mag_db, 0.0)

    # Estimate local Q from curvature in log2-freq space (Q > 3 implies sharp dip)
    log_f = np.log2(f_safe)
    # Use a 1/6-oct wide local second-difference proxy for notch sharpness
    d_lo = np.interp(log_f - 1.0 / 6.0, log_f, mag_db)
    d_hi = np.interp(log_f + 1.0 / 6.0, log_f, mag_db)
    sharp_db = np.maximum(0.5 * (d_lo + d_hi) - mag_db, 0.0)
    is_narrow = np.clip((sharp_db - 2.0) / 3.0, 0.0, 1.0)
    notch_sig = 1.0 / (1.0 + np.exp(np.clip(1.5 * (dip_db - 6.0), -60.0, 60.0)))
    c_notch = 1.0 - is_narrow * (1.0 - notch_sig)

    mask = c_gd * c_dphi * c_spatial * c_notch
    return np.clip(mask, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 4. Glasberg-Moore ERB-rate (Cam), RoEx excitation, Fazenda decay limit
# ---------------------------------------------------------------------------


def erb_cam(f: float | np.ndarray) -> float | np.ndarray:
    """Glasberg & Moore (1990) ERB-rate scale in Cam."""
    f_arr = np.maximum(np.asarray(f, dtype=np.float64), 0.0)
    cam = 21.4 * np.log10(0.00437 * f_arr + 1.0)
    if np.ndim(f) == 0:
        return float(cam)
    return cam


def _cam_to_hz(cam: np.ndarray) -> np.ndarray:
    return (10.0 ** (cam / 21.4) - 1.0) / 0.00437


def roex_excitation_pattern(
    freqs: np.ndarray,
    power: np.ndarray,
    level_db: float = 60.0,
    cam_step: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute asymmetric Glasberg-Moore RoEx auditory excitation on uniform Cam grid.

    Returns (cam_grid, excitation_power). Each filter row is normalized to unit sum
    so a flat power spectrum maps to a flat excitation pattern.
    """
    f = _to_f64_1d(freqs, "freqs")
    p = _to_f64_1d(power, "power")
    if f.shape != p.shape or f.shape[0] < 2:
        raise ValueError("freqs and power must be matching 1D arrays with len >= 2")
    p_pos = np.maximum(p, 0.0)

    cam_lo = float(erb_cam(max(float(f.min()), 20.0)))
    cam_hi = float(erb_cam(float(f.max())))
    n_steps = max(2, int(np.floor((cam_hi - cam_lo) / cam_step)) + 1)
    cam_grid = np.linspace(cam_lo, cam_hi, n_steps, dtype=np.float64)
    fc = _cam_to_hz(cam_grid)

    erb_hz = 24.7 * (4.37 * (fc / 1000.0) + 1.0)
    p_base = 4.0 * fc / erb_hz
    # Upward spread of masking: shallower lower slope at higher listening levels
    slope_scale = float(np.clip(1.0 - 0.35 * (level_db - 51.0) / 51.0, 0.3, 1.5))
    p_lower = p_base * slope_scale
    p_upper = p_base

    # Compute filter matrix W[k, i]
    g = (f[None, :] - fc[:, None]) / fc[:, None]
    abs_g = np.abs(g)
    p_mat = np.where(g < 0.0, p_lower[:, None], p_upper[:, None])
    pg = p_mat * abs_g
    w = np.where(abs_g <= 4.0, (1.0 + pg) * np.exp(-np.minimum(pg, 80.0)), 0.0)

    row_sum = np.sum(w, axis=1, keepdims=True)
    # Fallback to nearest bin if grid point falls in a sparse frequency gap
    empty = (row_sum[:, 0] <= 1e-30)
    if np.any(empty):
        for idx in np.flatnonzero(empty):
            nearest = int(np.argmin(np.abs(f - fc[idx])))
            w[idx, nearest] = 1.0
        row_sum = np.sum(w, axis=1, keepdims=True)

    w /= row_sum
    excitation = w @ p_pos
    return cam_grid, excitation


def fazenda_decay_limit(f: float | np.ndarray) -> float | np.ndarray:
    """Fazenda (JASA 2015) modal-decay audibility threshold (s).

    Interpolates log-linearly through 0.51 s @ 63 Hz -> 0.12 s @ 250 Hz.
    """
    f_arr = np.maximum(np.asarray(f, dtype=np.float64), 1.0)
    exponent = np.log(0.12 / 0.51) / np.log(250.0 / 63.0)
    limit = 0.51 * (f_arr / 63.0) ** exponent
    if np.ndim(f) == 0:
        return float(limit)
    return limit


# ---------------------------------------------------------------------------
# 5. Excursion-aware Shannon water-filling boost budget
# ---------------------------------------------------------------------------


def water_filling_boost_budget(
    freqs: np.ndarray,
    h_mag: np.ndarray,
    f_speaker_hz: float = 45.0,
    p_budget: float = 1.0,
) -> np.ndarray:
    """Excursion-aware Shannon water-filling per-bin boost power allocation.

    P_i* = max(0, mu * w_i / c_i - eta_i / |H_i|^2),  with c_i = 1 + (f_s / f_i)^4.
    Deep nulls (|H_i| -> 0) and sub-resonance bins (f_i << f_speaker_hz) drop to 0.
    """
    f = _to_f64_1d(freqs, "freqs")
    hm = np.maximum(_to_f64_1d(h_mag, "h_mag"), 1e-12)
    if f.shape != hm.shape:
        raise ValueError("freqs and h_mag must have identical shape")
    if p_budget <= 0.0:
        return np.zeros_like(f, dtype=np.float64)

    f_safe = np.maximum(f, 1.0)
    cost = 1.0 + (max(float(f_speaker_hz), 1.0) / f_safe) ** 4
    inv_cost = 1.0 / cost
    # Scale-invariant noise/null penalty term
    h_pow = hm * hm
    eta = float(np.median(h_pow))
    threshold = eta / np.maximum(h_pow, 1e-24)

    # Bisection for water level mu such that sum(max(0, mu*inv_cost - threshold)) == p_budget
    mu_lo = 0.0
    mu_hi = max(1.0, float(np.max((threshold + p_budget) / np.maximum(inv_cost, 1e-30))))
    for _ in range(120):
        mu_mid = 0.5 * (mu_lo + mu_hi)
        p_sum = float(np.sum(np.maximum(0.0, mu_mid * inv_cost - threshold)))
        if p_sum < p_budget:
            mu_lo = mu_mid
        else:
            mu_hi = mu_mid
        if abs(p_sum - p_budget) <= 1e-12 * p_budget:
            break

    mu_star = 0.5 * (mu_lo + mu_hi)
    alloc = np.maximum(0.0, mu_star * inv_cost - threshold)
    total = float(np.sum(alloc))
    if total > 0.0:
        alloc *= p_budget / total
    return alloc


# ---------------------------------------------------------------------------
# 6. Headroom-preserving Brent 1D target curve auto-anchoring
# ---------------------------------------------------------------------------


def anchor_target_curve(
    freqs: np.ndarray,
    mag_db: np.ndarray,
    target_shape_db: np.ndarray,
    weights: np.ndarray | None = None,
    lambda_boost: float = 4.0,
    lambda_cut: float = 1.0,
) -> tuple[float, np.ndarray, float]:
    """Solve 1D convex offset c* via Brent's method minimizing asymmetric EQ cost.

    Returns (offset_db, target_anchored_db, preamp_db).
    """
    f = _to_f64_1d(freqs, "freqs")
    m = _to_f64_1d(mag_db, "mag_db")
    t = _to_f64_1d(target_shape_db, "target_shape_db")
    if not (f.shape == m.shape == t.shape):
        raise ValueError("freqs, mag_db, and target_shape_db must have identical shape")

    if weights is None:
        w = np.ones_like(f, dtype=np.float64)
    else:
        w = np.maximum(_to_f64_1d(weights, "weights"), 0.0)
        if w.shape != f.shape:
            raise ValueError("weights must match freqs shape")
    w_sum = max(float(np.sum(w)), 1e-30)
    w = w / w_sum

    base_diff = t - m

    def loss(c: float) -> float:
        r = base_diff + c  # > 0 requires boost, < 0 requires cut
        asym = np.where(r > 0.0, lambda_boost, lambda_cut)
        cost = float(np.sum(w * asym * (r * r)))
        max_boost = max(0.0, float(np.max(r)))
        return cost + 0.05 * (max_boost * max_boost)

    c_center = float(np.median(m - t))
    res = minimize_scalar(loss, bracket=(c_center - 20.0, c_center, c_center + 20.0), method="brent")
    c_star = float(res.x)
    anchored = t + c_star
    max_eq_db = max(0.0, float(np.max(anchored - m)))
    preamp_db = -max_eq_db - 0.5
    return c_star, anchored, preamp_db


# ---------------------------------------------------------------------------
# 7. Exact RBJ biquad design & cancellation-safe magnitude response
# ---------------------------------------------------------------------------


def rbj_biquad_coeffs(
    kind: str,
    f0: float,
    gain_db: float,
    q: float,
    fs: float,
) -> tuple[float, float, float, float, float, float]:
    """Compute normalized float64 RBJ biquad coefficients (b0, b1, b2, 1.0, a1, a2).

    Supported kinds: 'pk', 'lsc', 'hsc', 'apf1', 'apf2'.
    """
    k = kind.lower().strip()
    if fs <= 0.0:
        raise ValueError("fs must be positive")
    if not (0.0 < f0 < 0.5 * fs):
        raise ValueError(f"f0={f0} must be in (0, fs/2={0.5 * fs})")
    if q <= 0.0 and k != "apf1":
        raise ValueError(f"q={q} must be positive")

    w0 = 2.0 * np.pi * f0 / fs
    cos_w0 = float(np.cos(w0))
    sin_w0 = float(np.sin(w0))
    amp = 10.0 ** (gain_db / 40.0)

    if k == "pk":
        alpha = sin_w0 / (2.0 * q)
        b0 = 1.0 + alpha * amp
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * amp
        a0 = 1.0 + alpha / amp
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / amp
    elif k == "lsc":
        alpha = sin_w0 / (2.0 * q)
        two_sqrt_a_alpha = 2.0 * np.sqrt(amp) * alpha
        b0 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = 2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cos_w0)
        b2 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = -2.0 * ((amp - 1.0) + (amp + 1.0) * cos_w0)
        a2 = (amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    elif k == "hsc":
        alpha = sin_w0 / (2.0 * q)
        two_sqrt_a_alpha = 2.0 * np.sqrt(amp) * alpha
        b0 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cos_w0)
        b2 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = 2.0 * ((amp - 1.0) - (amp + 1.0) * cos_w0)
        a2 = (amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    elif k == "apf2":
        alpha = sin_w0 / (2.0 * q)
        b0 = 1.0 - alpha
        b1 = -2.0 * cos_w0
        b2 = 1.0 + alpha
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif k == "apf1":
        t = float(np.tan(np.pi * f0 / fs))
        a = (t - 1.0) / (t + 1.0)
        b0, b1, b2 = a, 1.0, 0.0
        a0, a1, a2 = 1.0, a, 0.0
    else:
        raise ValueError(f"Unknown biquad kind: {kind!r}")

    return (b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0)


def biquad_mag_db(
    b0: float,
    b1: float,
    b2: float,
    a1: float,
    a2: float,
    freqs: np.ndarray,
    fs: float,
) -> np.ndarray:
    """Cancellation-safe biquad magnitude response in dB using u = sin^2(pi*f/fs)."""
    f = np.asarray(freqs, dtype=np.float64)
    if fs <= 0.0:
        raise ValueError("fs must be positive")
    u = np.sin(np.pi * f / fs) ** 2
    num_dc = 0.5 * (b0 + b1 + b2)
    den_dc = 0.5 * (1.0 + a1 + a2)
    num = num_dc * num_dc - u * (b0 * b1 + 4.0 * b0 * b2 + b1 * b2) + 4.0 * b0 * b2 * (u * u)
    den = den_dc * den_dc - u * (a1 + 4.0 * a2 + a1 * a2) + 4.0 * a2 * (u * u)
    num = np.maximum(num, 1e-30)
    den = np.maximum(den, 1e-30)
    return 10.0 * np.log10(num / den)


def _biquad_phase_rad(
    b0: float,
    b1: float,
    b2: float,
    a1: float,
    a2: float,
    freqs: np.ndarray,
    fs: float,
) -> np.ndarray:
    z1 = np.exp(-1j * 2.0 * np.pi * freqs / fs)
    z2 = z1 * z1
    h = (b0 + b1 * z1 + b2 * z2) / (1.0 + a1 * z1 + a2 * z2)
    return np.angle(h)


# ---------------------------------------------------------------------------
# 8. Parametric EQ (IIR Biquad) Fitting
# ---------------------------------------------------------------------------


def _eval_peq_stack_db(params: np.ndarray, freqs: np.ndarray, fs: float) -> np.ndarray:
    n_bands = params.shape[0] // 3
    total = np.zeros_like(freqs, dtype=np.float64)
    for i in range(n_bands):
        f0 = float(np.exp(params[3 * i]))
        g = float(params[3 * i + 1])
        q = float(np.exp(params[3 * i + 2]))
        b0, b1, b2, _a0, a1, a2 = rbj_biquad_coeffs("pk", f0, g, q, fs)
        total += biquad_mag_db(b0, b1, b2, a1, a2, freqs, fs)
    return total


def fit_peq_biquads(
    freqs: np.ndarray,
    mag_db: np.ndarray,
    target_db: np.ndarray,
    boost_limit_db: np.ndarray | float,
    max_bands: int = 10,
    fs: float = 48000.0,
) -> list[dict[str, Any]]:
    """Fit peaking biquads via greedy peak-picking + bounded joint Huber least-squares.

    Optimizes in (log f_i, gain_db_i, log Q_i) space while respecting per-bin
    boost_limit_db (e.g. 0 dB inside flagged NMP nulls).
    """
    f = _to_f64_1d(freqs, "freqs")
    m = _to_f64_1d(mag_db, "mag_db")
    t = _to_f64_1d(target_db, "target_db")
    if not (f.shape == m.shape == t.shape):
        raise ValueError("freqs, mag_db, and target_db must have identical shape")

    if np.ndim(boost_limit_db) == 0:
        blim = np.full_like(f, float(boost_limit_db), dtype=np.float64)
    else:
        blim = _to_f64_1d(boost_limit_db, "boost_limit_db")
        if blim.shape != f.shape:
            raise ValueError("boost_limit_db must be scalar or match freqs shape")
    blim = np.maximum(blim, 0.0)

    f_lo = max(20.0, float(f.min()))
    f_hi = min(20000.0, 0.45 * fs, float(f.max()))
    active = (f >= f_lo) & (f <= f_hi)
    if not np.any(active) or max_bands <= 0:
        return []

    cur_eq = np.zeros_like(f, dtype=np.float64)
    seeds: list[tuple[float, float, float]] = []

    for _ in range(max_bands):
        err = t - (m + cur_eq)
        # Desired gain clamped by remaining boost headroom
        rem_boost = np.maximum(blim - cur_eq, 0.0)
        desired = np.where(err > 0.0, np.minimum(err, rem_boost), err)
        desired_masked = np.where(active, desired, 0.0)

        idx = int(np.argmax(np.abs(desired_masked)))
        peak_g = float(desired_masked[idx])
        if abs(peak_g) < 0.25:
            break

        f0 = float(np.clip(f[idx], f_lo, f_hi))
        gain_init = float(np.clip(peak_g, -18.0, min(12.0, float(blim[idx]))))
        if abs(gain_init) < 0.1:
            # Skip zero-headroom null bins
            active[idx] = False
            if not np.any(active):
                break
            continue

        # Rough Q estimate from local half-height crossing
        half = 0.5 * abs(peak_g)
        sign = 1.0 if peak_g > 0.0 else -1.0
        lo_i = idx
        while lo_i > 0 and (sign * desired[lo_i] > half):
            lo_i -= 1
        hi_i = idx
        while hi_i < f.shape[0] - 1 and (sign * desired[hi_i] > half):
            hi_i += 1
        bw = max(float(f[hi_i] - f[lo_i]), f0 / 12.0)
        q_max = 6.0 if f0 > 300.0 else 12.0
        q_init = float(np.clip(f0 / bw, 0.5, q_max))

        b0, b1, b2, _a0, a1, a2 = rbj_biquad_coeffs("pk", f0, gain_init, q_init, fs)
        cur_eq += biquad_mag_db(b0, b1, b2, a1, a2, f, fs)
        seeds.append((f0, gain_init, q_init))

    if not seeds:
        return []

    x0_list: list[float] = []
    lb_list: list[float] = []
    ub_list: list[float] = []
    for f0, g0, q0 in seeds:
        q_hi = 6.0 if f0 > 300.0 else 12.0
        x0_list.extend([np.log(f0), g0, np.log(q0)])
        lb_list.extend([np.log(f_lo), -18.0, np.log(0.35)])
        ub_list.extend([np.log(f_hi), 12.0, np.log(q_hi)])

    x0 = np.asarray(x0_list, dtype=np.float64)
    lb = np.asarray(lb_list, dtype=np.float64)
    ub = np.asarray(ub_list, dtype=np.float64)

    def residuals(x: np.ndarray) -> np.ndarray:
        eq = _eval_peq_stack_db(x, f, fs)
        track = (m + eq) - t
        # Strong asymmetric penalty if combined EQ curve exceeds per-bin boost_limit_db
        excess = np.maximum(eq - blim, 0.0)
        return np.concatenate([track, 10.0 * excess])

    res = least_squares(
        residuals,
        x0,
        bounds=(lb, ub),
        loss="huber",
        f_scale=1.5,
        max_nfev=200,
    )
    x_opt = res.x

    bands: list[dict[str, Any]] = []
    for i in range(len(seeds)):
        f0 = float(np.exp(x_opt[3 * i]))
        g = float(x_opt[3 * i + 1])
        q = float(np.exp(x_opt[3 * i + 2]))
        if abs(g) < 0.1:
            continue
        coeffs = rbj_biquad_coeffs("pk", f0, g, q, fs)
        bands.append(
            {
                "kind": "pk",
                "f0": f0,
                "gain_db": g,
                "q": q,
                "coeffs": [float(c) for c in coeffs],
            }
        )
    return bands


# ---------------------------------------------------------------------------
# 9. Wrap-free circular cosine APF2 crossover optimizer
# ---------------------------------------------------------------------------


def optimize_apf_crossover(
    freqs: np.ndarray,
    phi_mb: np.ndarray,
    phi_sub: np.ndarray,
    fc_hz: float = 80.0,
    fs: float = 48000.0,
) -> dict[str, Any]:
    """Optimize 2nd-order all-pass filter + polarity via wrap-free circular cosine loss.

    Evaluates mean cos(delta_phi) across [0.5 * fc_hz, 2.0 * fc_hz].
    Tests applying APF2 on both sub and main to handle arbitrary lead/lag signs.
    """
    f = _to_f64_1d(freqs, "freqs")
    pm = _to_f64_1d(phi_mb, "phi_mb")
    ps = _to_f64_1d(phi_sub, "phi_sub")
    if not (f.shape == pm.shape == ps.shape):
        raise ValueError("freqs, phi_mb, and phi_sub must have identical shape")

    band = (f >= 0.5 * fc_hz) & (f <= 2.0 * fc_hz)
    if np.sum(band) < 3:
        band = np.ones_like(f, dtype=bool)
    fb = f[band]
    pmb = pm[band]
    psb = ps[band]

    f_lo = max(10.0, 0.25 * fc_hz)
    f_hi = min(0.45 * fs, 4.0 * fc_hz)

    best_score = -2.0
    best_cfg: tuple[str, int, float, float] = ("sub", 1, fc_hz, 0.707)

    # Coarse grid search over target, polarity, f0, Q
    f_grid = np.geomspace(f_lo, f_hi, 17)
    q_grid = np.geomspace(0.35, 3.5, 9)
    for polarity in (1, -1):
        pol_shift = 0.0 if polarity == 1 else np.pi
        for target in ("sub", "main"):
            for f0 in f_grid:
                for q in q_grid:
                    b0, b1, b2, _a0, a1, a2 = rbj_biquad_coeffs("apf2", float(f0), 0.0, float(q), fs)
                    phi_apf = _biquad_phase_rad(b0, b1, b2, a1, a2, fb, fs)
                    if target == "sub":
                        delta = pmb - (psb + pol_shift + phi_apf)
                    else:
                        delta = (pmb + phi_apf) - (psb + pol_shift)
                    coh = float(np.mean(np.cos(delta)))
                    if coh > best_score:
                        best_score = coh
                        best_cfg = (target, polarity, float(f0), float(q))

    # Local Nelder-Mead polish in (log f0, log Q)
    target, polarity, f0_seed, q_seed = best_cfg
    pol_shift = 0.0 if polarity == 1 else np.pi

    def obj(x: np.ndarray) -> float:
        f0 = float(np.clip(np.exp(x[0]), f_lo, f_hi))
        q = float(np.clip(np.exp(x[1]), 0.3, 5.0))
        b0, b1, b2, _a0, a1, a2 = rbj_biquad_coeffs("apf2", f0, 0.0, q, fs)
        phi_apf = _biquad_phase_rad(b0, b1, b2, a1, a2, fb, fs)
        if target == "sub":
            delta = pmb - (psb + pol_shift + phi_apf)
        else:
            delta = (pmb + phi_apf) - (psb + pol_shift)
        return 1.0 - float(np.mean(np.cos(delta)))

    res = minimize(
        obj,
        np.array([np.log(f0_seed), np.log(q_seed)], dtype=np.float64),
        method="Nelder-Mead",
        options={"maxiter": 120, "xatol": 1e-3, "fatol": 1e-5},
    )
    f0_opt = float(np.clip(np.exp(res.x[0]), f_lo, f_hi))
    q_opt = float(np.clip(np.exp(res.x[1]), 0.3, 5.0))
    coh_opt = 1.0 - float(res.fun)
    coeffs = rbj_biquad_coeffs("apf2", f0_opt, 0.0, q_opt, fs)

    return {
        "target": target,
        "polarity": polarity,
        "f0_hz": f0_opt,
        "q": q_opt,
        "coherence": coh_opt,
        "coeffs": [float(c) for c in coeffs],
    }


# ---------------------------------------------------------------------------
# 10. Mixed-phase Kirkeby FIR synthesis with backward-masking pre-ringing gate
# ---------------------------------------------------------------------------


def synthesize_mixed_phase_fir(
    ir: np.ndarray,
    target_db: np.ndarray,
    freqs: np.ndarray,
    fs: float = 48000.0,
    n_taps: int = 16384,
    peak_ms: float = 30.0,
    max_boost_db: float = 3.0,
    f_ep_max_hz: float = 1500.0,
) -> np.ndarray:
    """Synthesize mixed-phase DRC FIR with Kirkeby regularization & pre-ringing gate.

    Enforces pre-peak energy earlier than (peak_ms - 3 ms) <= -30 dB relative to peak
    and normalizes peak frequency-response magnitude <= 1.0 (0 dB).
    """
    h = _to_f64_1d(ir, "ir")
    t_db = _to_f64_1d(target_db, "target_db")
    f = _to_f64_1d(freqs, "freqs")
    if t_db.shape != f.shape:
        raise ValueError("target_db and freqs must have identical shape")
    if n_taps < 64:
        raise ValueError("n_taps must be >= 64")

    n_fft = _next_pow2(max(4 * h.shape[0], 2 * n_taps))
    h_min, h_ex = cepstrum_min_phase_split(h, n_fft=n_fft)
    f_bins = np.abs(np.fft.fftfreq(n_fft, d=1.0 / fs))

    # Log-frequency interpolation of target curve
    log_f_in = np.log10(np.maximum(f, 1.0))
    log_f_bins = np.log10(np.maximum(f_bins, 1.0))
    t_bins_db = np.interp(log_f_bins, log_f_in, t_db, left=float(t_db[0]), right=float(t_db[-1]))
    t_lin = 10.0 ** (t_bins_db / 20.0)

    # Minimum-phase Kirkeby inverse magnitude with boost limit
    mag_h = np.abs(h_min)
    med_mag = max(float(np.median(mag_h[f_bins >= 200.0])), 1e-12)
    reg = (0.05 * med_mag) ** 2
    c_min_mag = t_lin * mag_h / (mag_h * mag_h + reg)
    max_gain = float(np.median(t_lin / np.maximum(mag_h, 1e-12))) * (10.0 ** (max_boost_db / 20.0))
    c_min_mag = np.clip(c_min_mag, 1e-6 * max(max_gain, 1.0), max(max_gain, 1e-6))

    # Convert inverse magnitude back to exact minimum-phase
    cep_c = np.fft.ifft(np.log(c_min_mag)).real
    w_c = np.zeros(n_fft, dtype=np.float64)
    w_c[0] = 1.0
    w_c[1 : n_fft // 2] = 2.0
    w_c[n_fft // 2] = 1.0
    c_min = np.exp(np.fft.fft(w_c * cep_c))

    # Smoothly low-pass gated excess-phase inverse
    h_ex_inv = np.conj(h_ex) / (np.abs(h_ex) ** 2 + 0.05)
    f_lo = 0.65 * f_ep_max_hz
    f_hi = 1.35 * f_ep_max_hz
    ep_gate = np.where(
        f_bins <= f_lo,
        1.0,
        np.where(
            f_bins >= f_hi,
            0.0,
            0.5 * (1.0 + np.cos(np.pi * (f_bins - f_lo) / max(f_hi - f_lo, 1.0))),
        ),
    )
    c_ex = np.exp(1j * ep_gate * np.angle(h_ex_inv))

    c_time = np.fft.ifft(c_min * c_ex).real

    # Place main peak at peak_ms (never blindly at n_taps/2)
    n_p = int(np.clip(round(peak_ms * 1e-3 * fs), 0, n_taps - 1))
    raw_peak = int(np.argmax(np.abs(c_time)))
    shift = n_p - raw_peak
    fir = np.roll(c_time, shift)[:n_taps].copy()

    # Smooth Blackman-Harris tail fade on final 5% of taps
    fade_len = max(16, int(0.05 * n_taps))
    t_fade = np.linspace(0.0, np.pi, fade_len, dtype=np.float64)
    tail_win = 0.5 * (1.0 + np.cos(t_fade))
    fir[-fade_len:] *= tail_win

    # Backward-masking pre-ringing gate: <= -30 dB outside 3 ms before main peak
    peak_amp = max(float(np.max(np.abs(fir))), 1e-30)
    guard_samples = int(round(0.003 * fs))
    pre_end = max(0, n_p - guard_samples)
    if pre_end > 0:
        cap = peak_amp * (10.0 ** (-30.5 / 20.0))  # 0.5 dB margin inside -30 dB gate
        pre_abs = np.abs(fir[:pre_end])
        over = pre_abs > cap
        if np.any(over):
            # Smooth attenuation envelope across pre-peak region
            ratio = np.where(over, cap / np.maximum(pre_abs, 1e-30), 1.0)
            fir[:pre_end] *= ratio

    # Normalize so max |C(e^{jw})| <= 1.0 (0 dB headroom ceiling)
    n_check = _next_pow2(max(2 * n_taps, 8192))
    max_spec = float(np.max(np.abs(np.fft.rfft(fir, n=n_check))))
    if max_spec > 1.0:
        fir /= max_spec
    return fir


# ---------------------------------------------------------------------------
# 11. SOCP Minimax (L_inf) Multi-Seat FIR Solver via CVXPY + CLARABEL
# ---------------------------------------------------------------------------


def solve_minimax_fir_clarabel(
    h_seats: np.ndarray,
    target_lin: np.ndarray,
    n_taps: int = 128,
    max_boost_db: float = 3.0,
) -> np.ndarray:
    """Solve convex minimax (L_inf) multi-seat FIR design as an SOCP via CLARABEL.

    h_seats: shape (S, F) or (F,) complex room responses on uniform omega in [0, pi].
    target_lin: shape (F,) real positive target magnitude (or complex target).
    Enforces hard filter gain ceiling |C(e^{jw})| <= 10^(max_boost_db/20) and
    pre-ringing tap cap on early pre-peak taps.
    """
    hs = np.asarray(h_seats, dtype=np.complex128)
    if hs.ndim == 1:
        hs = hs[None, :]
    if hs.ndim != 2 or hs.shape[0] == 0:
        raise ValueError(f"h_seats must have shape (S, F) or (F,), got {hs.shape}")
    n_seats, n_freqs = hs.shape

    tgt = np.asarray(target_lin)
    if tgt.shape != (n_freqs,):
        raise ValueError(f"target_lin shape {tgt.shape} != ({n_freqs},)")

    omegas = np.linspace(0.0, np.pi, n_freqs, dtype=np.float64)
    n_idx = np.arange(n_taps, dtype=np.float64)
    dft = np.exp(-1j * omegas[:, None] * n_idx[None, :])
    f_re = dft.real
    f_im = dft.imag

    peak_idx = max(1, n_taps // 4)
    if np.iscomplexobj(tgt):
        t_complex = tgt.astype(np.complex128)
    else:
        t_complex = tgt.astype(np.float64) * np.exp(-1j * omegas * float(peak_idx))

    max_gain = 10.0 ** (max_boost_db / 20.0)
    w = cp.Variable(n_taps)
    t_err = cp.Variable(nonneg=True)

    constraints: list[Any] = []
    for s in range(n_seats):
        h_re = hs[s].real[:, None]
        h_im = hs[s].imag[:, None]
        a_re = h_re * f_re - h_im * f_im
        a_im = h_re * f_im + h_im * f_re
        err_re = a_re @ w - t_complex.real
        err_im = a_im @ w - t_complex.imag
        constraints.append(cp.norm(cp.vstack([err_re, err_im]), axis=0) <= t_err)

    # Hard frequency-domain headroom / boost ceiling
    c_re = f_re @ w
    c_im = f_im @ w
    constraints.append(cp.norm(cp.vstack([c_re, c_im]), axis=0) <= max_gain)

    # Pre-ringing bound on early taps well ahead of causal peak_idx
    pre_end = max(1, peak_idx // 2)
    pre_cap = max_gain * (10.0 ** (-30.0 / 20.0))
    constraints.append(cp.abs(w[:pre_end]) <= pre_cap)

    prob = cp.Problem(cp.Minimize(t_err + 1e-6 * cp.sum_squares(w)), constraints)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or w.value is None:
        raise RuntimeError(f"CLARABEL minimax FIR solve failed with status={prob.status}")
    return np.asarray(w.value, dtype=np.float64)


# ---------------------------------------------------------------------------
# 12. ISO 226:2023 Equal-Loudness-Level Contour Delta
# ---------------------------------------------------------------------------

_ISO226_2023_FREQS = np.array(
    [
        20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0,
        200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0,
        1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0,
        10000.0, 12500.0,
    ],
    dtype=np.float64,
)

_ISO226_2023_ALPHA = np.array(
    [
        0.635, 0.602, 0.569, 0.537, 0.509, 0.482, 0.456, 0.433, 0.412, 0.391,
        0.373, 0.357, 0.343, 0.330, 0.320, 0.311, 0.303, 0.250, 0.246,
        0.244, 0.243, 0.243, 0.243, 0.242, 0.242, 0.245, 0.254, 0.271, 0.301,
    ],
    dtype=np.float64,
)

_ISO226_2023_LU = np.array(
    [
        -31.6, -27.2, -23.0, -19.1, -15.9, -13.0, -10.3, -8.1, -6.2, -4.5,
        -3.1, -2.0, -1.1, -0.4, 0.0, 0.3, 0.5, 0.0, -2.7,
        -4.1, -1.0, 1.7, 2.5, 1.2, -2.1, -7.1, -11.2, -10.7, -3.1,
    ],
    dtype=np.float64,
)

_ISO226_2023_TF = np.array(
    [
        78.5, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9,
        14.4, 11.4, 8.6, 6.2, 4.4, 3.0, 2.2, 2.4, 3.5,
        1.7, -1.3, -4.2, -6.0, -5.4, -1.5, 6.0, 12.6, 13.9, 12.3,
    ],
    dtype=np.float64,
)


def _iso226_spl_at_phon(phon: float) -> np.ndarray:
    ln = float(np.clip(phon, 10.0, 90.0))
    a_f = (
        4.47e-3 * (10.0 ** (0.025 * ln) - 1.15)
        + (0.4 * 10.0 ** ((_ISO226_2023_TF + _ISO226_2023_LU) / 10.0 - 9.0))
        ** _ISO226_2023_ALPHA
    )
    a_f = np.maximum(a_f, 1e-30)
    return (10.0 / _ISO226_2023_ALPHA) * np.log10(a_f) - _ISO226_2023_LU + 94.0


def iso226_2023_loudness_delta(
    freqs: np.ndarray,
    play_phon: float,
    ref_phon: float = 80.0,
) -> np.ndarray:
    """Compute relative EQ delta (dB) between play_phon and ref_phon normalized at 1 kHz."""
    f = _to_f64_1d(freqs, "freqs")
    spl_play = _iso226_spl_at_phon(play_phon)
    spl_ref = _iso226_spl_at_phon(ref_phon)
    idx_1k = int(np.argmin(np.abs(_ISO226_2023_FREQS - 1000.0)))
    delta_table = (spl_play - spl_play[idx_1k]) - (spl_ref - spl_ref[idx_1k])
    log_ft = np.log10(_ISO226_2023_FREQS)
    log_f = np.log10(np.clip(f, _ISO226_2023_FREQS[0], _ISO226_2023_FREQS[-1]))
    return np.interp(log_f, log_ft, delta_table)


# ---------------------------------------------------------------------------
# 13. Envelope-Normalized Chebyshev Virtual Bass Synthesis
# ---------------------------------------------------------------------------


def virtual_bass_chebyshev(
    x: np.ndarray,
    fs: float = 48000.0,
    fc_hz: float = 60.0,
    mix_gain: float = 0.5,
) -> np.ndarray:
    """LR4 HPF + envelope-normalized Chebyshev T2/T3 harmonic virtual bass synthesis."""
    sig = _to_f64_1d(x, "x")
    if sig.shape[0] == 0:
        return sig.copy()
    if not (0.0 < fc_hz < 0.2 * fs):
        raise ValueError(f"fc_hz={fc_hz} must be in (0, 0.2*fs)")

    # Linkwitz-Riley 4th-order = cascade of two 2nd-order Butterworth filters
    sos_lp2 = butter(2, fc_hz, btype="lowpass", fs=fs, output="sos")
    sos_hp2 = butter(2, fc_hz, btype="highpass", fs=fs, output="sos")
    x_low = sosfilt(sos_lp2, sosfilt(sos_lp2, sig))
    x_high = sosfilt(sos_hp2, sosfilt(sos_hp2, sig))

    # Peak envelope follower (2 ms attack, 40 ms release)
    alpha_att = float(np.exp(-1.0 / max(0.002 * fs, 1.0)))
    alpha_rel = float(np.exp(-1.0 / max(0.040 * fs, 1.0)))
    env = np.empty_like(x_low)
    e = 0.0
    for i, val in enumerate(np.abs(x_low)):
        if val > e:
            e = alpha_att * e + (1.0 - alpha_att) * val
        else:
            e = alpha_rel * e + (1.0 - alpha_rel) * val
        env[i] = e

    env_safe = np.maximum(env, 1e-6)
    u = np.clip(x_low / env_safe, -1.0, 1.0)
    # T2(u) = 2u^2 - 1 (2nd harmonic), T3(u) = 4u^3 - 3u (3rd harmonic)
    harm = (0.6 * (2.0 * u * u - 1.0) + 0.4 * (4.0 * u * u * u - 3.0 * u)) * env

    # Band-pass harmonics into audible upper bass [fc_hz, min(4*fc_hz, 0.4*fs)]
    hi_cut = min(4.0 * fc_hz, 0.4 * fs)
    sos_bp = butter(2, [fc_hz, hi_cut], btype="bandpass", fs=fs, output="sos")
    harm_bp = sosfilt(sos_bp, harm)

    return x_high + mix_gain * harm_bp


# ---------------------------------------------------------------------------
# 14. Exact One-Sided ABX Binomial p-value
# ---------------------------------------------------------------------------


def abx_binomial_p(k: int, n: int) -> float:
    """Exact one-sided binomial p-value P(X >= k) for X ~ Binomial(n, 0.5)."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not (0 <= k <= n):
        raise ValueError(f"k={k} must be in [0, n={n}]")
    return float(binomtest(k, n, p=0.5, alternative="greater").pvalue)
