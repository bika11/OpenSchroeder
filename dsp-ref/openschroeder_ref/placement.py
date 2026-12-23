"""Float64 reference placement coaching, dual-band room simulator, and treatment calculators.

Clean-room implementation (MIT OR Apache-2.0) of OpenSchroeder Spec 0002:
- Shoebox dual-band room simulator (damped eigenmodes, exact 6-wall SBIR, Schroeder, cabin gain)
- Allen & Berkley (1979) 3D specular ISM + 1st-reflection wall mirror points
- ITU-R BS.1116 / GRADE diagnostic rubric with Barron & Lee (1988) baseline & Lokki BDR check
- FISTA L1 sparse spike deconvolution ("Acoustic X-Ray")
- Sequential Ensemble Kalman Filter (EnKF) for wall absorption & air sound speed calibration
- 7-term asymmetric placement cost & pure-NumPy Cholesky Matern-5/2 Residual GP + EP-NEI BO
- Reciprocity multi-sub crawl subset selector minimizing Mean Spatial Variance (MSV)
- Physical treatment calculators: Miki (1990) + TMM, Helmholtz slat (Ingard),
  limp-mass membrane trap, Schroeder QRD diffuser, coiled-space metamaterial tile.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.signal import find_peaks, hilbert
from scipy.special import erf

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]

WALL_NAMES: tuple[str, ...] = ("x0", "x1", "y0", "y1", "z0", "z1")
_WALL_KEY_ALIASES: dict[str, str] = {
    "x0": "x0",
    "left": "x0",
    "x1": "x1",
    "right": "x1",
    "y0": "y0",
    "front": "y0",
    "y1": "y1",
    "rear": "y1",
    "back": "y1",
    "z0": "z0",
    "floor": "z0",
    "z1": "z1",
    "ceiling": "z1",
    "ceil": "z1",
}

_PRESETS: dict[str, dict[str, float]] = {
    "pure_analog": {
        "gamma_peak": 1.0,
        "gamma_dip": 1.2,
        "w_bass": 1.0,
        "w_null": 1.2,
        "w_decay": 1.5,
        "w_sym": 1.2,
        "w_etc": 1.0,
        "w_phantom": 1.5,
        "w_msv": 0.4,
    },
    "hybrid": {
        "gamma_peak": 0.5,
        "gamma_dip": 2.5,
        "w_bass": 1.0,
        "w_null": 2.5,
        "w_decay": 1.8,
        "w_sym": 1.6,
        "w_etc": 1.6,
        "w_phantom": 1.2,
        "w_msv": 0.6,
    },
    "soundstage": {
        "gamma_peak": 0.8,
        "gamma_dip": 1.5,
        "w_bass": 0.8,
        "w_null": 1.2,
        "w_decay": 1.3,
        "w_sym": 2.5,
        "w_etc": 2.2,
        "w_phantom": 2.4,
        "w_msv": 0.3,
    },
    "home_theater": {
        "gamma_peak": 0.6,
        "gamma_dip": 2.2,
        "w_bass": 1.0,
        "w_null": 2.4,
        "w_decay": 1.2,
        "w_sym": 0.8,
        "w_etc": 1.0,
        "w_phantom": 0.6,
        "w_msv": 2.6,
    },
}

_PRESET_ALIASES: dict[str, str] = {
    "analog": "pure_analog",
    "pure_analog": "pure_analog",
    "hybrid": "hybrid",
    "soundstage": "soundstage",
    "holography": "soundstage",
    "home_theater": "home_theater",
    "theater": "home_theater",
    "multi_seat": "home_theater",
}


def _as_point3(p: ArrayLike) -> FloatArray:
    arr = np.asarray(p, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"Expected 3D coordinate of shape (3,), got {arr.shape}")
    return arr


def _normalize_alphas(alphas: float | Sequence[float] | Mapping[str, float] | FloatArray) -> FloatArray:
    if isinstance(alphas, (int, float, np.floating, np.integer)):
        out = np.full(6, float(alphas), dtype=np.float64)
    elif isinstance(alphas, Mapping):
        out = np.empty(6, dtype=np.float64)
        filled: set[str] = set()
        for k, v in alphas.items():
            canonical = _WALL_KEY_ALIASES.get(k.lower())
            if canonical is None:
                raise ValueError(f"Unknown wall key '{k}'; expected one of {WALL_NAMES}")
            idx = WALL_NAMES.index(canonical)
            out[idx] = float(v)
            filled.add(canonical)
        if len(filled) != 6:
            missing = [w for w in WALL_NAMES if w not in filled]
            raise ValueError(f"Missing wall absorption keys: {missing}")
    else:
        out = np.asarray(alphas, dtype=np.float64)
        if out.shape != (6,):
            raise ValueError(f"Expected scalar, 6-element sequence, or wall mapping; got shape {out.shape}")
    if np.any((out < 0.0) | (out >= 1.0)):
        raise ValueError("Wall absorption coefficients must lie in [0.0, 1.0).")
    return out


def _line_plane_hit(p1: FloatArray, p2: FloatArray, axis: int, plane_val: float) -> FloatArray:
    denom = p2[axis] - p1[axis]
    if abs(denom) < 1e-15:
        hit = 0.5 * (p1 + p2)
        hit[axis] = plane_val
        return hit
    t = (plane_val - p1[axis]) / denom
    hit = p1 + t * (p2 - p1)
    hit[axis] = plane_val
    return hit


@dataclass(frozen=True)
class SbirNotch:
    """Single-boundary Speaker Boundary Interference Response (SBIR) cancellation."""

    wall: str
    direct_dist_m: float
    reflection_dist_m: float
    path_diff_m: float
    delay_ms: float
    f_null_hz: float
    mirror_point: FloatArray


@dataclass(frozen=True)
class Eigenmode:
    """Single shoebox acoustic eigenmode."""

    nx: int
    ny: int
    nz: int
    freq_hz: float
    kind: str  # "dc", "axial", "tangential", "oblique"


class ShoeboxRoom:
    """Rectangular shoebox room supporting low-band modal and exact SBIR modeling.

    Wall absorption order for 6-element ``alphas`` is ``[x0, x1, y0, y1, z0, z1]``
    (equivalently left, right, front, rear, floor, ceiling).
    """

    def __init__(
        self,
        lx: float,
        ly: float,
        lz: float,
        alphas: float | Sequence[float] | Mapping[str, float] | FloatArray = 0.15,
        c: float = 343.0,
    ) -> None:
        if lx <= 0.0 or ly <= 0.0 or lz <= 0.0:
            raise ValueError("Room dimensions (lx, ly, lz) must be strictly positive.")
        if c <= 0.0:
            raise ValueError("Speed of sound c must be strictly positive.")
        self.lx = float(lx)
        self.ly = float(ly)
        self.lz = float(lz)
        self.dims = np.array([self.lx, self.ly, self.lz], dtype=np.float64)
        self.alphas = _normalize_alphas(alphas)
        self.c = float(c)

    @property
    def volume(self) -> float:
        return self.lx * self.ly * self.lz

    @property
    def surface_area(self) -> float:
        return 2.0 * (self.lx * self.ly + self.lx * self.lz + self.ly * self.lz)

    @property
    def mean_alpha(self) -> float:
        areas = np.array(
            [
                self.ly * self.lz,
                self.ly * self.lz,
                self.lx * self.lz,
                self.lx * self.lz,
                self.lx * self.ly,
                self.lx * self.ly,
            ],
            dtype=np.float64,
        )
        return float(np.dot(areas, self.alphas) / self.surface_area)

    @property
    def f1_hz(self) -> float:
        """Lowest axial room mode frequency c / (2 * max_dim)."""
        return self.c / (2.0 * float(np.max(self.dims)))

    def sabine_rt60(self) -> float:
        alpha_bar = max(self.mean_alpha, 1e-6)
        return float(0.1611 * self.volume / (self.surface_area * alpha_bar))

    def schroeder_freq(self, rt60: float = 0.4) -> float:
        """Schroeder crossover frequency f_S = 2000 * sqrt(RT60 / V) in Hz."""
        if rt60 <= 0.0:
            raise ValueError("rt60 must be strictly positive.")
        return float(2000.0 * math.sqrt(rt60 / self.volume))

    def eigenmodes(self, f_max: float = 350.0, include_dc: bool = False) -> list[Eigenmode]:
        """Enumerate rigid-wall shoebox eigenmodes up to ``f_max`` Hz."""
        nx_max = int(math.floor(2.0 * f_max * self.lx / self.c))
        ny_max = int(math.floor(2.0 * f_max * self.ly / self.c))
        nz_max = int(math.floor(2.0 * f_max * self.lz / self.c))
        modes: list[Eigenmode] = []
        for nx in range(nx_max + 1):
            kx = nx / self.lx
            for ny in range(ny_max + 1):
                ky = ny / self.ly
                for nz in range(nz_max + 1):
                    if not include_dc and nx == 0 and ny == 0 and nz == 0:
                        continue
                    kz = nz / self.lz
                    f_n = 0.5 * self.c * math.sqrt(kx * kx + ky * ky + kz * kz)
                    if f_n > f_max:
                        continue
                    nonzero = (nx > 0) + (ny > 0) + (nz > 0)
                    kind = ("dc", "axial", "tangential", "oblique")[nonzero]
                    modes.append(Eigenmode(nx=nx, ny=ny, nz=nz, freq_hz=f_n, kind=kind))
        modes.sort(key=lambda m: m.freq_hz)
        return modes

    def _modal_arrays(self, f_max: float) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        nx_max = int(math.floor(2.0 * f_max * self.lx / self.c))
        ny_max = int(math.floor(2.0 * f_max * self.ly / self.c))
        nz_max = int(math.floor(2.0 * f_max * self.lz / self.c))
        nxs = np.arange(nx_max + 1, dtype=np.int64)
        nys = np.arange(ny_max + 1, dtype=np.int64)
        nzs = np.arange(nz_max + 1, dtype=np.int64)
        gx, gy, gz = np.meshgrid(nxs, nys, nzs, indexing="ij")
        fx = gx / self.lx
        fy = gy / self.ly
        fz = gz / self.lz
        freqs_n = 0.5 * self.c * np.sqrt(fx * fx + fy * fy + fz * fz)
        mask = (freqs_n > 0.0) & (freqs_n <= f_max)
        return (
            gx[mask].astype(np.float64),
            gy[mask].astype(np.float64),
            gz[mask].astype(np.float64),
            freqs_n[mask],
            (
                np.where(gx[mask] == 0, 1.0, 2.0)
                * np.where(gy[mask] == 0, 1.0, 2.0)
                * np.where(gz[mask] == 0, 1.0, 2.0)
            ),
        )

    def modal_response(
        self,
        src: ArrayLike,
        mic: ArrayLike,
        freqs: ArrayLike,
        damping: float | None = 0.02,
        f_max: float = 350.0,
    ) -> ComplexArray:
        """Damped eigenmode transfer function (constant volume-acceleration monopole).

        Uses:
            H(w) = (c^2 / V) * sum_n [ eps_n * psi_n(src) * psi_n(mic)
                                       / (w_n^2 - w^2 + 2j * delta_n * w) ]

        When ``damping`` is a float (default ``0.02``), uses constant modal damping ratio
        ``delta_n = damping * w_n``. When ``damping is None``, computes per-mode decay
        constants ``delta_n`` from the 6 wall absorption coefficients via Kuttruff's
        modal perturbation formula.
        """
        s = _as_point3(src)
        r = _as_point3(mic)
        f = np.asarray(freqs, dtype=np.float64)
        if f.ndim != 1:
            raise ValueError("freqs must be a 1D array.")
        omega = 2.0 * np.pi * f

        cutoff = max(float(f_max), float(np.max(f))) if f.size > 0 else float(f_max)
        nx, ny, nz, f_n, eps_n = self._modal_arrays(cutoff)
        omega_n = 2.0 * np.pi * f_n

        psi_s = (
            np.cos(np.pi * nx * s[0] / self.lx)
            * np.cos(np.pi * ny * s[1] / self.ly)
            * np.cos(np.pi * nz * s[2] / self.lz)
        )
        psi_r = (
            np.cos(np.pi * nx * r[0] / self.lx)
            * np.cos(np.pi * ny * r[1] / self.ly)
            * np.cos(np.pi * nz * r[2] / self.lz)
        )
        num = (self.c * self.c / self.volume) * eps_n * psi_s * psi_r

        if damping is not None:
            zeta = float(damping)
            if zeta < 0.0:
                raise ValueError("damping must be non-negative.")
            delta_n = zeta * omega_n
        else:
            ex = np.where(nx == 0.0, 1.0, 2.0)
            ey = np.where(ny == 0.0, 1.0, 2.0)
            ez = np.where(nz == 0.0, 1.0, 2.0)
            ax = self.alphas[0] + self.alphas[1]
            ay = self.alphas[2] + self.alphas[3]
            az = self.alphas[4] + self.alphas[5]
            delta_n = (self.c / 16.0) * (ex * ax / self.lx + ey * ay / self.ly + ez * az / self.lz)
            delta_n = np.maximum(delta_n, 1e-3 * omega_n)

        # Evaluate in chunks to stay memory-bounded for large frequency vectors.
        out = np.zeros(f.shape, dtype=np.complex128)
        w2 = omega * omega
        wn2 = omega_n * omega_n
        chunk = 256
        for start in range(0, f.size, chunk):
            end = min(start + chunk, f.size)
            denom = wn2[:, None] - w2[None, start:end] + 2j * delta_n[:, None] * omega[None, start:end]
            out[start:end] = np.sum(num[:, None] / denom, axis=0)
        return out

    def sbir_notches(self, src: ArrayLike, mic: ArrayLike) -> list[SbirNotch]:
        """Exact 3D 6-boundary SBIR path differences, null frequencies, and mirror points."""
        s = _as_point3(src)
        r = _as_point3(mic)
        d0 = float(np.linalg.norm(r - s))
        notches: list[SbirNotch] = []
        planes = [
            ("x0", 0, 0.0),
            ("x1", 0, self.lx),
            ("y0", 1, 0.0),
            ("y1", 1, self.ly),
            ("z0", 2, 0.0),
            ("z1", 2, self.lz),
        ]
        for wall, axis, val in planes:
            img = s.copy()
            img[axis] = 2.0 * val - s[axis]
            dw = float(np.linalg.norm(r - img))
            delta_r = max(dw - d0, 0.0)
            delay_ms = 1000.0 * delta_r / self.c
            f_null = self.c / (2.0 * delta_r) if delta_r > 1e-12 else float("inf")
            mirror = _line_plane_hit(img, r, axis, val)
            notches.append(
                SbirNotch(
                    wall=wall,
                    direct_dist_m=d0,
                    reflection_dist_m=dw,
                    path_diff_m=delta_r,
                    delay_ms=delay_ms,
                    f_null_hz=f_null,
                    mirror_point=mirror,
                )
            )
        return notches

    def cabin_pressure_zone(self, freqs: ArrayLike, f_leak: float = 18.0) -> FloatArray:
        """Leaky pressure-zone cabin gain in dB (+12.04 dB/oct below f1, capped at f_leak).

        Uses the maximally flat 2nd-order magnitude transfer ratio:
            |H(f)|^2 = (f1^4 + f^4) / (f_leak^4 + f^4)
        yielding 0 dB above f1 = c / (2 * max_dim), exact +12.0412 dB/oct slope for
        f_leak << f << f1, and a smooth cap at 40 * log10(f1 / f_leak) dB below f_leak.
        """
        f = np.asarray(freqs, dtype=np.float64)
        if np.any(f < 0.0):
            raise ValueError("freqs must be non-negative.")
        if f_leak <= 0.0:
            raise ValueError("f_leak must be strictly positive.")
        f1 = self.f1_hz
        mag_sq = (f1**4 + f**4) / (f_leak**4 + f**4)
        return 10.0 * np.log10(np.maximum(mag_sq, 1e-30))


@dataclass(frozen=True)
class Reflection:
    """Single specular ISM arrival."""

    order: int
    delay_s: float
    delay_ms: float
    distance_m: float
    amplitude: float
    level_db_rel: float
    image_pos: FloatArray
    wall_hits: tuple[int, int, int, int, int, int]
    mirror_point: FloatArray | None = None
    wall: str | None = None


@dataclass(frozen=True)
class IsmResult:
    """Output of the 3D specular Image Source Method."""

    ir: FloatArray
    fs: int
    direct_delay_s: float
    itdg_ms: float
    reflections: list[Reflection]
    first_reflections: dict[str, Reflection]


def _add_fractional_impulse(
    ir: FloatArray, delay_samples: float, amplitude: float, half_width: int = 16
) -> None:
    n = ir.size
    center = int(math.floor(delay_samples))
    i0 = max(0, center - half_width)
    i1 = min(n, center + half_width + 2)
    if i0 >= i1:
        return
    idx = np.arange(i0, i1, dtype=np.float64)
    x = idx - delay_samples
    win = 0.5 * (1.0 + np.cos(np.pi * np.clip(x / (half_width + 1.0), -1.0, 1.0)))
    ir[i0:i1] += amplitude * np.sinc(x) * win


def ism_early_reflections(
    room: ShoeboxRoom,
    src: ArrayLike,
    mic: ArrayLike,
    max_order: int = 2,
    fs: int = 48000,
    ir_len_s: float = 0.15,
) -> IsmResult:
    """Allen & Berkley (1979) 3D shoebox specular ISM with exact 1st-reflection mirrors."""
    if max_order < 0:
        raise ValueError("max_order must be non-negative.")
    if fs <= 0 or ir_len_s <= 0.0:
        raise ValueError("fs and ir_len_s must be strictly positive.")

    s = _as_point3(src)
    r = _as_point3(mic)
    refl_coef = np.sqrt(1.0 - room.alphas)
    n_samples = int(round(ir_len_s * fs))
    ir = np.zeros(n_samples, dtype=np.float64)

    d_direct = max(float(np.linalg.norm(r - s)), 1e-6)
    amp_direct = 1.0 / (4.0 * np.pi * d_direct)
    t_direct = d_direct / room.c

    reflections: list[Reflection] = []
    first_reflections: dict[str, Reflection] = {}

    for mx in range(-max_order, max_order + 1):
        for px in (0, 1):
            nx0, nx1 = _axis_bounces(mx, px)
            ox = nx0 + nx1
            if ox > max_order:
                continue
            ix = (1 - 2 * px) * s[0] + 2.0 * mx * room.lx

            for my in range(-max_order, max_order + 1):
                for py in (0, 1):
                    ny0, ny1 = _axis_bounces(my, py)
                    oy = ny0 + ny1
                    if ox + oy > max_order:
                        continue
                    iy = (1 - 2 * py) * s[1] + 2.0 * my * room.ly

                    for mz in range(-max_order, max_order + 1):
                        for pz in (0, 1):
                            nz0, nz1 = _axis_bounces(mz, pz)
                            oz = nz0 + nz1
                            order = ox + oy + oz
                            if order > max_order:
                                continue
                            iz = (1 - 2 * pz) * s[2] + 2.0 * mz * room.lz

                            img = np.array([ix, iy, iz], dtype=np.float64)
                            dist = max(float(np.linalg.norm(r - img)), 1e-6)
                            delay_s = dist / room.c
                            if delay_s >= ir_len_s:
                                continue

                            hits = (nx0, nx1, ny0, ny1, nz0, nz1)
                            atten = float(np.prod(refl_coef ** np.asarray(hits, dtype=np.float64)))
                            amp = atten / (4.0 * np.pi * dist)
                            level_rel = 20.0 * math.log10(max(amp / amp_direct, 1e-12))

                            mirror: FloatArray | None = None
                            wall_name: str | None = None
                            if order == 1:
                                hit_idx = hits.index(1)
                                wall_name = WALL_NAMES[hit_idx]
                                axis = hit_idx // 2
                                plane_val = 0.0 if (hit_idx % 2 == 0) else float(room.dims[axis])
                                mirror = _line_plane_hit(img, r, axis, plane_val)

                            refl = Reflection(
                                order=order,
                                delay_s=delay_s,
                                delay_ms=1000.0 * (delay_s - t_direct),
                                distance_m=dist,
                                amplitude=amp,
                                level_db_rel=level_rel,
                                image_pos=img,
                                wall_hits=hits,
                                mirror_point=mirror,
                                wall=wall_name,
                            )
                            reflections.append(refl)
                            if wall_name is not None:
                                first_reflections[wall_name] = refl
                            _add_fractional_impulse(ir, delay_s * fs, amp)

    reflections.sort(key=lambda item: item.delay_s)
    early_non_direct = [item.delay_ms for item in reflections if item.order >= 1 and item.delay_ms > 0.0]
    itdg_ms = float(min(early_non_direct)) if early_non_direct else float("inf")

    return IsmResult(
        ir=ir,
        fs=int(fs),
        direct_delay_s=t_direct,
        itdg_ms=itdg_ms,
        reflections=reflections,
        first_reflections=first_reflections,
    )


def _axis_bounces(m: int, p: int) -> tuple[int, int]:
    """Exact bounce counts (n_0, n_L) along one axis for Allen & Berkley index (m, p)."""
    if p == 0:
        b = abs(m)
        return b, b
    if m > 0:
        return m - 1, m
    return 1 - m, -m


@dataclass(frozen=True)
class FlaggedReflection:
    """Early reflection exceeding ITU-R BS.1116 / GRADE threshold."""

    delay_ms: float
    path_diff_cm: float
    level_db_rel: float
    severity: str  # "warning" (> -10 dB) or "critical_bs1116" (> -15 dB)


@dataclass(frozen=True)
class GradeReport:
    """GRADE-style room diagnostic summary with Barron & Lee baseline and Lokki BDR check."""

    direct_index: int
    t_m_target_s: float
    rt60_est_s: float
    c50_db: float
    c80_db: float
    c80_barron_db: float
    ts_ms: float
    flagged_reflections: list[FlaggedReflection]
    bs1116_15db_reflections: list[FlaggedReflection]
    overdamped_warning: bool
    warnings: list[str]


def _estimate_rt60_schroeder(ir_tail: FloatArray, fs: int) -> float | None:
    if ir_tail.size < int(0.08 * fs):
        return None
    energy = ir_tail * ir_tail
    edc = np.cumsum(energy[::-1])[::-1]
    e0 = edc[0]
    if e0 <= 1e-24:
        return None
    edc_db = 10.0 * np.log10(np.maximum(edc / e0, 1e-12))
    mask = (edc_db <= -5.0) & (edc_db >= -25.0)
    if np.count_nonzero(mask) < max(16, int(0.01 * fs)):
        return None
    t = np.arange(ir_tail.size, dtype=np.float64) / float(fs)
    slope, _ = np.polyfit(t[mask], edc_db[mask], 1)
    if slope >= -1.0:
        return None
    rt60 = -60.0 / slope
    return float(np.clip(rt60, 0.05, 5.0))


def analyze_grade(
    ir: ArrayLike,
    fs: int,
    volume_m3: float,
    c: float = 343.0,
    source_distance_m: float = 2.5,
    rt60_est: float | None = None,
    j_lf: float | None = None,
) -> GradeReport:
    """Analyze an impulse response with ITU-R BS.1116, Barron & Lee (1988), and Lokki BDR rules."""
    h = np.asarray(ir, dtype=np.float64)
    if h.ndim != 1 or h.size == 0:
        raise ValueError("ir must be a non-empty 1D array.")
    if fs <= 0 or volume_m3 <= 0.0 or source_distance_m <= 0.0:
        raise ValueError("fs, volume_m3, and source_distance_m must be strictly positive.")

    idx0 = int(np.argmax(np.abs(h)))
    h_post = h[idx0:]
    env = np.abs(hilbert(h_post))
    env_ref = float(np.max(env[: max(1, int(0.002 * fs))]))
    if env_ref <= 1e-20:
        env_ref = float(np.max(env)) + 1e-20
    etc_db = 20.0 * np.log10(np.maximum(env / env_ref, 1e-12))

    # Flag early reflections inside 1–15 ms after direct arrival.
    win_start = max(1, int(round(0.001 * fs)))
    win_end = min(h_post.size, int(round(0.015 * fs)) + 1)
    flagged_10: list[FlaggedReflection] = []
    flagged_15: list[FlaggedReflection] = []
    min_dist_samp = max(1, int(round(0.0005 * fs)))

    if win_end > win_start + 2:
        segment = etc_db[win_start:win_end]
        peaks, _ = find_peaks(segment, height=-15.0, distance=min_dist_samp, prominence=2.0)
        for p in peaks:
            samp = win_start + int(p)
            lvl = float(etc_db[samp])
            dt_ms = 1000.0 * samp / float(fs)
            dd_cm = c * (dt_ms * 0.001) * 100.0
            if lvl > -10.0:
                item = FlaggedReflection(
                    delay_ms=dt_ms,
                    path_diff_cm=dd_cm,
                    level_db_rel=lvl,
                    severity="warning",
                )
                flagged_10.append(item)
                flagged_15.append(item)
            elif lvl > -15.0:
                flagged_15.append(
                    FlaggedReflection(
                        delay_ms=dt_ms,
                        path_diff_cm=dd_cm,
                        level_db_rel=lvl,
                        severity="critical_bs1116",
                    )
                )

    # ISO 3382-1 energy ratios (C50, C80, Ts).
    energy = h_post * h_post
    e_total = float(np.sum(energy)) + 1e-30
    n50 = min(h_post.size, int(round(0.050 * fs)))
    n80 = min(h_post.size, int(round(0.080 * fs)))
    e_50 = float(np.sum(energy[:n50]))
    e_late50 = float(np.sum(energy[n50:]))
    e_80 = float(np.sum(energy[:n80]))
    e_late80 = float(np.sum(energy[n80:]))

    c50_db = float(10.0 * np.log10(max(e_50, 1e-30) / max(e_late50, 1e-30)))
    c80_db = float(10.0 * np.log10(max(e_80, 1e-30) / max(e_late80, 1e-30)))
    t_s = np.arange(h_post.size, dtype=np.float64) / float(fs)
    ts_ms = float(1000.0 * np.sum(t_s * energy) / e_total)

    # ITU-R BS.1116 reverberation target.
    t_m_target = float(0.25 * (volume_m3 / 100.0) ** (1.0 / 3.0))

    # Barron & Lee (1988) Revised Theory baseline for C80.
    rt60 = float(rt60_est) if rt60_est is not None else (_estimate_rt60_schroeder(h_post, fs) or t_m_target)
    rt60 = max(rt60, 0.05)
    d_barron = 100.0 / (source_distance_m * source_distance_m)
    att = math.exp(-0.04 * source_distance_m / rt60)
    rev_scale = (31200.0 * rt60 / volume_m3) * att
    e_barron = rev_scale * (1.0 - math.exp(-1.11 / rt60))
    l_barron = rev_scale * math.exp(-1.11 / rt60)
    c80_barron = float(10.0 * np.log10(max(d_barron + e_barron, 1e-30) / max(l_barron, 1e-30)))

    # Lokki BDR anti-overdamping rule.
    overdamped = (ts_ms < 6.0) or (c80_db > 22.0) or (j_lf is not None and j_lf < 0.08)
    warnings: list[str] = []
    if flagged_10:
        warnings.append(
            f"{len(flagged_10)} early reflection(s) > -10 dB within 15 ms (worst at "
            f"{max(flagged_10, key=lambda x: x.level_db_rel).delay_ms:.2f} ms)."
        )
    if overdamped:
        reasons: list[str] = []
        if ts_ms < 6.0:
            reasons.append(f"Ts={ts_ms:.1f} ms < 6 ms")
        if c80_db > 22.0:
            reasons.append(f"C80={c80_db:.1f} dB > +22 dB")
        if j_lf is not None and j_lf < 0.08:
            reasons.append(f"J_LF={j_lf:.3f} < 0.08")
        warnings.append(f"Lokki BDR anti-overdamping warning: {', '.join(reasons)}.")

    return GradeReport(
        direct_index=idx0,
        t_m_target_s=t_m_target,
        rt60_est_s=rt60,
        c50_db=c50_db,
        c80_db=c80_db,
        c80_barron_db=c80_barron,
        ts_ms=ts_ms,
        flagged_reflections=flagged_10,
        bs1116_15db_reflections=flagged_15,
        overdamped_warning=overdamped,
        warnings=warnings,
    )


def sparse_spike_fista(
    ir: ArrayLike,
    wavelet: ArrayLike,
    lam: float = 0.05,
    n_iter: int = 300,
) -> FloatArray:
    """FISTA L1 sparse spike deconvolution: min_r 0.5 * ||w * r - h||_2^2 + lam * ||r||_1."""
    h = np.asarray(ir, dtype=np.float64)
    w = np.asarray(wavelet, dtype=np.float64)
    if h.ndim != 1 or w.ndim != 1 or h.size == 0 or w.size == 0:
        raise ValueError("ir and wavelet must be non-empty 1D arrays.")
    if lam < 0.0 or n_iter <= 0:
        raise ValueError("lam must be non-negative and n_iter must be positive.")

    n = h.size
    m = w.size
    # Exact upper bound on the spectral norm squared ||A||_2^2 of causal convolution.
    n_fft = 1 << int(math.ceil(math.log2(max(2048, n + m))))
    lipschitz = float(np.max(np.abs(np.fft.rfft(w, n=n_fft)) ** 2))
    lipschitz = max(lipschitz, 1e-12)
    step = 1.0 / lipschitz
    thresh = float(lam) * step

    def forward_conv(x: FloatArray) -> FloatArray:
        return np.convolve(x, w, mode="full")[:n]

    def adjoint_conv(y: FloatArray) -> FloatArray:
        y_pad = np.pad(y, (0, m - 1))
        return np.correlate(y_pad, w, mode="valid")

    r = np.zeros(n, dtype=np.float64)
    z = np.zeros(n, dtype=np.float64)
    t = 1.0

    for _ in range(n_iter):
        resid = forward_conv(z) - h
        grad = adjoint_conv(resid)
        v = z - step * grad
        r_new = np.sign(v) * np.maximum(np.abs(v) - thresh, 0.0)

        diff = r_new - r
        # Adaptive gradient restart (O'Donoghue & Candes 2015) speeds convergence on spikes.
        if float(np.dot(z - r_new, diff)) > 0.0:
            t = 1.0
            z = r_new.copy()
        else:
            t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            z = r_new + ((t - 1.0) / t_new) * diff
            t = t_new
        r = r_new

    return r


def enkf_predict_mag_db(
    ensemble_params: ArrayLike,
    freqs: ArrayLike,
    src: ArrayLike,
    mic: ArrayLike,
    room_dims: Sequence[float] | FloatArray,
    f_max: float = 350.0,
) -> FloatArray:
    """Evaluate modal magnitude (dB) for each EnKF ensemble member.

    Each row of ``ensemble_params`` is ``[alpha_x0, alpha_x1, alpha_y0, alpha_y1,
    alpha_z0, alpha_z1, c_air]``.
    """
    ens = np.asarray(ensemble_params, dtype=np.float64)
    f = np.asarray(freqs, dtype=np.float64)
    lx, ly, lz = (float(room_dims[0]), float(room_dims[1]), float(room_dims[2]))
    preds = np.empty((ens.shape[0], f.size), dtype=np.float64)
    for i in range(ens.shape[0]):
        alphas = np.clip(ens[i, :6], 0.02, 0.95)
        c_air = float(np.clip(ens[i, 6], 315.0, 370.0))
        room = ShoeboxRoom(lx, ly, lz, alphas=alphas, c=c_air)
        h = room.modal_response(src, mic, f, damping=None, f_max=f_max)
        preds[i] = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
    return preds


def modal_enkf_update(
    ensemble_params: ArrayLike,
    obs_mag_db: ArrayLike,
    freqs: ArrayLike,
    src: ArrayLike,
    mic: ArrayLike,
    room_dims: Sequence[float] | FloatArray,
    obs_std_db: float = 1.5,
    rng: np.random.Generator | None = None,
) -> FloatArray:
    """Sequential Ensemble Kalman Filter update over 6 wall absorptions and c_air.

    Parameters
    ----------
    ensemble_params : array-like, shape (N_e, 7)
        Columns are ``[alpha_x0, alpha_x1, alpha_y0, alpha_y1, alpha_z0, alpha_z1, c_air]``.
    obs_mag_db : array-like, shape (M,)
        Measured low-frequency magnitude response in dB.
    freqs : array-like, shape (M,)
        Frequency grid corresponding to ``obs_mag_db``.
    src, mic : array-like, shape (3,)
        Source and microphone 3D coordinates (m).
    room_dims : sequence of 3 floats
        Room dimensions ``(lx, ly, lz)`` in meters.
    obs_std_db : float
        Measurement noise standard deviation in dB.
    rng : numpy.random.Generator, optional
        Random generator for observation perturbations (deterministic seed 0 if omitted).
    """
    ens = np.asarray(ensemble_params, dtype=np.float64).copy()
    if ens.ndim != 2 or ens.shape[1] != 7:
        raise ValueError(f"ensemble_params must have shape (N_e, 7), got {ens.shape}")
    n_e, d = ens.shape
    if n_e < 4:
        raise ValueError("Need at least 4 ensemble members for EnKF.")
    y_obs = np.asarray(obs_mag_db, dtype=np.float64)
    f = np.asarray(freqs, dtype=np.float64)
    if y_obs.shape != f.shape:
        raise ValueError("obs_mag_db and freqs must have matching 1D shapes.")
    if obs_std_db <= 0.0:
        raise ValueError("obs_std_db must be strictly positive.")

    y_pred = enkf_predict_mag_db(ens, f, src, mic, room_dims)  # (N_e, M)
    x_mat = ens.T  # (D, N_e)
    y_mat = y_pred.T  # (M, N_e)

    x_mean = np.mean(x_mat, axis=1, keepdims=True)
    y_mean = np.mean(y_mat, axis=1, keepdims=True)
    a_x = x_mat - x_mean
    a_y = y_mat - y_mean

    inv_df = 1.0 / float(n_e - 1)
    p_xy = inv_df * (a_x @ a_y.T)  # (D, M)
    s_cov = inv_df * (a_y @ a_y.T) + (obs_std_db * obs_std_db) * np.eye(f.size, dtype=np.float64)
    # Solve S K^T = P_xy^T -> K = (solve(S, P_xy^T))^T using Cholesky with jitter fallback.
    try:
        chol = np.linalg.cholesky(s_cov)
        kt = np.linalg.solve(chol.T, np.linalg.solve(chol, p_xy.T))
    except np.linalg.LinAlgError:
        s_cov = s_cov + 1e-6 * np.eye(f.size, dtype=np.float64)
        kt = np.linalg.solve(s_cov, p_xy.T)
    kalman_gain = kt.T  # (D, M)

    gen = np.random.default_rng(0) if rng is None else rng
    eps = gen.normal(0.0, obs_std_db, size=(f.size, n_e))
    eps -= np.mean(eps, axis=1, keepdims=True)  # zero-mean keeps mean update exact

    d_mat = y_obs[:, None] + eps
    x_upd = x_mat + kalman_gain @ (d_mat - y_mat)

    out = x_upd.T
    out[:, :6] = np.clip(out[:, :6], 0.02, 0.95)
    out[:, 6] = np.clip(out[:, 6], 315.0, 370.0)
    return out


def placement_cost(
    mag_db: ArrayLike,
    freqs: ArrayLike,
    target_db: ArrayLike | float,
    sym_err_db: float = 0.0,
    etc_penalty: float = 0.0,
    preset: str = "hybrid",
    decay_penalty: float = 0.0,
    phantom_penalty: float = 0.0,
    msv_penalty: float = 0.0,
) -> float:
    """7-term asymmetric placement cost favoring cuttable peaks over un-EQable nulls."""
    key = _PRESET_ALIASES.get(preset.lower())
    if key is None:
        raise ValueError(f"Unknown preset '{preset}'; choose from {sorted(_PRESETS)}")
    w = _PRESETS[key]

    m = np.asarray(mag_db, dtype=np.float64)
    f = np.asarray(freqs, dtype=np.float64)
    tgt = np.broadcast_to(np.asarray(target_db, dtype=np.float64), m.shape)
    if m.shape != f.shape:
        raise ValueError("mag_db and freqs must have the same shape.")

    err = m - tgt
    bass_mask = (f >= 25.0) & (f <= 300.0)
    if not np.any(bass_mask):
        bass_mask = np.ones_like(f, dtype=bool)
    e_bass = err[bass_mask]
    weighted_e = np.where(e_bass >= 0.0, w["gamma_peak"] * e_bass, w["gamma_dip"] * e_bass)
    j_bass = float(np.sqrt(np.mean(weighted_e * weighted_e)))

    null_mask = (f >= 30.0) & (f <= 250.0)
    if not np.any(null_mask):
        null_mask = np.ones_like(f, dtype=bool)
    dip_excess = np.maximum(0.0, -err[null_mask] - 6.0)
    j_null = float(np.sqrt(np.mean(dip_excess * dip_excess)))

    cost = (
        w["w_bass"] * j_bass
        + w["w_null"] * j_null
        + w["w_decay"] * float(decay_penalty)
        + w["w_sym"] * float(sym_err_db)
        + w["w_etc"] * float(etc_penalty)
        + w["w_phantom"] * float(phantom_penalty)
        + w["w_msv"] * float(msv_penalty)
    )
    return float(cost)


def _std_norm_cdf(z: FloatArray) -> FloatArray:
    return 0.5 * (1.0 + erf(z / math.sqrt(2.0)))


def _std_norm_pdf(z: FloatArray) -> FloatArray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


class ResidualGpBo:
    """Pure-NumPy Cholesky Matern-5/2 Residual GP with Effort-Penalized Noisy EI.

    Models ``J_real(x) = J_sim(x) + delta(x)`` where ``delta ~ GP(0, k_Matern52)``.
    Enforces an 8 cm minimum step floor to prevent tape-measure jitter from corrupting
    local gradient estimates.
    """

    def __init__(
        self,
        bounds: ArrayLike,
        sim_fn: Callable[[FloatArray], float],
        lengthscale: float | Sequence[float] | FloatArray = 0.40,
        signal_std: float = 3.0,
        noise_std: float = 0.25,
        min_step_m: float = 0.08,
        effort_lambda: float = 0.20,
    ) -> None:
        b = np.asarray(bounds, dtype=np.float64)
        if b.ndim != 2 or b.shape[1] != 2 or np.any(b[:, 1] <= b[:, 0]):
            raise ValueError("bounds must have shape (D, 2) with high > low.")
        self.bounds = b
        self.dim = b.shape[0]
        self.sim_fn = sim_fn
        ls = np.broadcast_to(np.asarray(lengthscale, dtype=np.float64), (self.dim,)).copy()
        self.lengthscale = np.clip(ls, 0.15, 0.75)
        self.signal_var = float(signal_std) ** 2
        self.noise_var = max(float(noise_std) ** 2, 1e-8)
        self.min_step_m = float(min_step_m)
        self.effort_lambda = float(effort_lambda)

        self.X: list[FloatArray] = []
        self.y_real: list[float] = []
        self.y_sim: list[float] = []
        self._chol: FloatArray | None = None
        self._alpha: FloatArray | None = None
        self._X_arr: FloatArray = np.empty((0, self.dim), dtype=np.float64)

    def _matern52(self, x1: FloatArray, x2: FloatArray, lengthscale: FloatArray | None = None) -> FloatArray:
        ls = self.lengthscale if lengthscale is None else lengthscale
        diff = (x1[:, None, :] - x2[None, :, :]) / ls[None, None, :]
        r = np.sqrt(np.maximum(np.sum(diff * diff, axis=2), 0.0))
        sr5 = math.sqrt(5.0) * r
        return self.signal_var * (1.0 + sr5 + (5.0 / 3.0) * r * r) * np.exp(-sr5)

    def _factorize(self, x_arr: FloatArray, resid: FloatArray, ls: FloatArray) -> tuple[FloatArray, FloatArray, float]:
        n = x_arr.shape[0]
        k = self._matern52(x_arr, x_arr, ls) + self.noise_var * np.eye(n, dtype=np.float64)
        jitter = 1e-10
        for _ in range(6):
            try:
                chol = np.linalg.cholesky(k + jitter * np.eye(n, dtype=np.float64))
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        else:
            chol = np.linalg.cholesky(k + 1e-3 * np.eye(n, dtype=np.float64))
        tmp = np.linalg.solve(chol, resid)
        alpha = np.linalg.solve(chol.T, tmp)
        log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
        lml = -0.5 * float(np.dot(resid, alpha)) - 0.5 * log_det - 0.5 * n * math.log(2.0 * math.pi)
        return chol, alpha, lml

    def _fit_gp(self) -> None:
        self._X_arr = np.asarray(self.X, dtype=np.float64)
        resid = np.asarray(self.y_real, dtype=np.float64) - np.asarray(self.y_sim, dtype=np.float64)
        # Update signal variance smoothly from observed residual scale.
        if resid.size >= 3:
            emp_var = float(np.var(resid))
            self.signal_var = float(np.clip(max(emp_var, 0.25), 0.25, 100.0))
        # Optimize scalar lengthscale inside [0.15, 0.75] m via grid search on LML.
        if resid.size >= 4:
            best_lml = -float("inf")
            best_ls = self.lengthscale
            for l_val in (0.15, 0.25, 0.35, 0.50, 0.65, 0.75):
                cand_ls = np.full(self.dim, l_val, dtype=np.float64)
                _, _, lml = self._factorize(self._X_arr, resid, cand_ls)
                if lml > best_lml:
                    best_lml = lml
                    best_ls = cand_ls
            self.lengthscale = best_ls
        chol, alpha, _ = self._factorize(self._X_arr, resid, self.lengthscale)
        self._chol = chol
        self._alpha = alpha

    def observe(self, x: ArrayLike, y_real: float, y_sim: float | None = None) -> None:
        pt = np.asarray(x, dtype=np.float64)
        if pt.shape != (self.dim,):
            raise ValueError(f"Expected point of shape ({self.dim},), got {pt.shape}")
        sim_val = float(self.sim_fn(pt)) if y_sim is None else float(y_sim)
        self.X.append(pt.copy())
        self.y_real.append(float(y_real))
        self.y_sim.append(sim_val)
        self._fit_gp()

    def predict(self, candidates: ArrayLike) -> tuple[FloatArray, FloatArray]:
        cands = np.atleast_2d(np.asarray(candidates, dtype=np.float64))
        sim_vals = np.array([float(self.sim_fn(cands[i])) for i in range(cands.shape[0])], dtype=np.float64)
        if self._chol is None or self._alpha is None:
            std = np.full(cands.shape[0], math.sqrt(self.signal_var), dtype=np.float64)
            return sim_vals, std

        k_star = self._matern52(self._X_arr, cands)  # (N, M)
        mu = sim_vals + k_star.T @ self._alpha
        v = np.linalg.solve(self._chol, k_star)
        var = np.maximum(self.signal_var - np.sum(v * v, axis=0), 1e-12)
        return mu, np.sqrt(var)

    def expected_improvement(
        self, candidates: ArrayLike, x_current: ArrayLike | None = None
    ) -> tuple[FloatArray, FloatArray]:
        """Return (EI, effort_penalized_EI) for minimizing J_real(x)."""
        cands = np.atleast_2d(np.asarray(candidates, dtype=np.float64))
        mu, std = self.predict(cands)
        if not self.X:
            return np.zeros(cands.shape[0], dtype=np.float64), np.zeros(cands.shape[0], dtype=np.float64)

        mu_obs, _ = self.predict(self._X_arr)
        f_best = float(np.min(mu_obs))
        imp = f_best - mu
        z = imp / std
        ei = np.maximum(imp * _std_norm_cdf(z) + std * _std_norm_pdf(z), 0.0)

        curr = self._X_arr[-1] if x_current is None else np.asarray(x_current, dtype=np.float64)
        dist = np.linalg.norm(cands - curr[None, :], axis=1)
        ep_ei = ei / (1.0 + self.effort_lambda * dist)
        return ei, ep_ei

    def _default_candidates(self, n_grid: int, rng: np.random.Generator | None) -> FloatArray:
        if self.dim == 1:
            return np.linspace(self.bounds[0, 0], self.bounds[0, 1], n_grid, dtype=np.float64)[:, None]
        if self.dim == 2:
            side = int(math.ceil(math.sqrt(n_grid)))
            g0 = np.linspace(self.bounds[0, 0], self.bounds[0, 1], side, dtype=np.float64)
            g1 = np.linspace(self.bounds[1, 0], self.bounds[1, 1], side, dtype=np.float64)
            aa, bb = np.meshgrid(g0, g1, indexing="ij")
            return np.column_stack([aa.ravel(), bb.ravel()])
        gen = np.random.default_rng(42) if rng is None else rng
        return gen.uniform(self.bounds[:, 0], self.bounds[:, 1], size=(n_grid, self.dim))

    def suggest(
        self,
        candidates: ArrayLike | None = None,
        n_grid: int = 900,
        rng: np.random.Generator | None = None,
    ) -> tuple[FloatArray, float]:
        """Propose next move enforcing ``min_step_m`` floor; returns ``(x_next, max_ei)``."""
        cands = (
            self._default_candidates(n_grid, rng)
            if candidates is None
            else np.atleast_2d(np.asarray(candidates, dtype=np.float64))
        )
        if not self.X:
            sim_vals = np.array([float(self.sim_fn(cands[i])) for i in range(cands.shape[0])], dtype=np.float64)
            idx = int(np.argmin(sim_vals))
            return cands[idx].copy(), float("inf")

        dists_to_seen = np.linalg.norm(cands[:, None, :] - self._X_arr[None, :, :], axis=2)
        valid = np.all(dists_to_seen >= self.min_step_m, axis=1)
        if not np.any(valid):
            raise RuntimeError("No candidate satisfies the minimum step floor constraint.")
        valid_cands = cands[valid]
        ei, ep_ei = self.expected_improvement(valid_cands)
        idx = int(np.argmax(ep_ei))
        return valid_cands[idx].copy(), float(ei[idx])

    def best(self) -> tuple[FloatArray, float]:
        if not self.X:
            raise RuntimeError("No observations recorded yet.")
        idx = int(np.argmin(self.y_real))
        return self.X[idx].copy(), float(self.y_real[idx])


@dataclass(frozen=True)
class SubCrawlResult:
    """Optimal multi-subwoofer subset selected via acoustic reciprocity."""

    indices: tuple[int, ...]
    gains_db: FloatArray
    delays_ms: FloatArray
    polarities: FloatArray
    msv: float
    combined_tf: ComplexArray
    n_subsets_evaluated: int


def _sub_msv_objective(combined: ComplexArray, multi_seat: bool) -> float:
    mag_db = 20.0 * np.log10(np.maximum(np.abs(combined), 1e-12))
    # Remove overall reference level so gain scaling alone cannot game variance.
    mag_centered = mag_db - float(np.mean(mag_db))
    if multi_seat:
        spatial_var = float(np.mean(np.var(mag_db, axis=0)))
        freq_var = float(np.var(np.mean(mag_centered, axis=0)))
        return spatial_var + 0.5 * freq_var
    return float(np.var(mag_centered))


def reciprocity_sub_crawl_select(
    tfs_complex: ArrayLike,
    freqs: ArrayLike,
    n_subs: int = 2,
    band_hz: tuple[float, float] = (20.0, 150.0),
    max_delay_ms: float = 15.0,
    gain_bounds_db: tuple[float, float] = (-6.0, 6.0),
) -> SubCrawlResult:
    """Evaluate every C(M, K) multi-sub subset with gain/delay/polarity search to minimize MSV.

    Accepts ``tfs_complex`` of shape ``(M, F)`` (single listening spot) or ``(M, S, F)``
    (``M`` candidate floor positions, ``S`` listener seats, ``F`` frequencies).
    """
    tfs = np.asarray(tfs_complex, dtype=np.complex128)
    f = np.asarray(freqs, dtype=np.float64)
    if tfs.ndim == 2:
        multi_seat = False
        m_spots, n_freq = tfs.shape
        tfs_3d = tfs[:, None, :]
    elif tfs.ndim == 3:
        multi_seat = True
        m_spots, _, n_freq = tfs.shape
        tfs_3d = tfs
    else:
        raise ValueError(f"tfs_complex must be 2D (M, F) or 3D (M, S, F), got shape {tfs.shape}")
    if f.shape != (n_freq,):
        raise ValueError("freqs length must match last dimension of tfs_complex.")
    if n_subs < 1 or n_subs > m_spots:
        raise ValueError(f"n_subs must be in [1, {m_spots}], got {n_subs}.")

    mask = (f >= band_hz[0]) & (f <= band_hz[1])
    if not np.any(mask):
        mask = np.ones_like(f, dtype=bool)
    f_band = f[mask]
    tfs_band = tfs_3d[:, :, mask]  # (M, S, Fb)
    omega = 2.0 * np.pi * f_band

    def combine(indices: tuple[int, ...], gains_db: FloatArray, delays_ms: FloatArray, polarities: FloatArray) -> ComplexArray:
        out = np.zeros_like(tfs_band[0])
        for k, idx in enumerate(indices):
            g = 10.0 ** (gains_db[k] / 20.0)
            phase = np.exp(-1j * omega * (delays_ms[k] * 0.001))
            out = out + (polarities[k] * g) * (tfs_band[idx] * phase[None, :])
        return out

    def combine_full(indices: tuple[int, ...], gains_db: FloatArray, delays_ms: FloatArray, polarities: FloatArray) -> ComplexArray:
        omega_full = 2.0 * np.pi * f
        out = np.zeros_like(tfs_3d[0])
        for k, idx in enumerate(indices):
            g = 10.0 ** (gains_db[k] / 20.0)
            phase = np.exp(-1j * omega_full * (delays_ms[k] * 0.001))
            out = out + (polarities[k] * g) * (tfs_3d[idx] * phase[None, :])
        return out

    delay_grid = np.linspace(0.0, max_delay_ms, 16, dtype=np.float64)
    gain_grid = np.linspace(gain_bounds_db[0], gain_bounds_db[1], 7, dtype=np.float64)

    best_result: SubCrawlResult | None = None
    n_evaluated = 0

    for combo in combinations(range(m_spots), n_subs):
        n_evaluated += 1
        gains = np.zeros(n_subs, dtype=np.float64)
        delays = np.zeros(n_subs, dtype=np.float64)
        pols = np.ones(n_subs, dtype=np.float64)

        if n_subs == 1:
            comb = combine(combo, gains, delays, pols)
            score = _sub_msv_objective(comb, multi_seat)
        else:
            # Sequential greedy grid warm-start for each non-reference sub.
            for k in range(1, n_subs):
                base_comb = combine(combo[:k], gains[:k], delays[:k], pols[:k])
                sub_k = tfs_band[combo[k]]
                best_k = (float("inf"), 0.0, 0.0, 1.0)
                for p_val in (1.0, -1.0):
                    for d_ms in delay_grid:
                        ph = np.exp(-1j * omega * (d_ms * 0.001))
                        shifted = (p_val * sub_k) * ph[None, :]
                        for g_db in gain_grid:
                            g_lin = 10.0 ** (g_db / 20.0)
                            val = _sub_msv_objective(base_comb + g_lin * shifted, multi_seat)
                            if val < best_k[0]:
                                best_k = (val, g_db, d_ms, p_val)
                _, gains[k], delays[k], pols[k] = best_k

            # Bounded continuous refinement holding polarities fixed.
            x0 = np.concatenate([gains[1:], delays[1:]])
            bounds = [gain_bounds_db] * (n_subs - 1) + [(0.0, max_delay_ms)] * (n_subs - 1)

            def obj(x: FloatArray) -> float:
                g_cur = np.concatenate([[0.0], x[: n_subs - 1]])
                d_cur = np.concatenate([[0.0], x[n_subs - 1 :]])
                return _sub_msv_objective(combine(combo, g_cur, d_cur, pols), multi_seat)

            res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds)
            gains[1:] = res.x[: n_subs - 1]
            delays[1:] = res.x[n_subs - 1 :]
            score = float(res.fun)

        if best_result is None or score < best_result.msv:
            full = combine_full(combo, gains, delays, pols)
            if not multi_seat:
                full = full[0]
            best_result = SubCrawlResult(
                indices=combo,
                gains_db=gains.copy(),
                delays_ms=delays.copy(),
                polarities=pols.copy(),
                msv=score,
                combined_tf=full,
                n_subsets_evaluated=n_evaluated,
            )

    assert best_result is not None
    return SubCrawlResult(
        indices=best_result.indices,
        gains_db=best_result.gains_db,
        delays_ms=best_result.delays_ms,
        polarities=best_result.polarities,
        msv=best_result.msv,
        combined_tf=best_result.combined_tf,
        n_subsets_evaluated=n_evaluated,
    )


def miki_surface_impedance(
    freqs: ArrayLike,
    thickness_m: float,
    flow_resistivity: float = 16000.0,
    air_gap_m: float = 0.0,
    rho0: float = 1.21,
    c: float = 343.0,
) -> tuple[ComplexArray, ComplexArray, FloatArray]:
    """Miki (1990) porous absorber + rigid-backed air-gap 2x2 TMM.

    Returns ``(Z_s, R, alpha)`` for normal incidence using the ``e^{+j*w*t}`` convention.
    """
    f = np.asarray(freqs, dtype=np.float64)
    if np.any(f <= 0.0):
        raise ValueError("freqs must be strictly positive for Miki (1990).")
    if thickness_m < 0.0 or air_gap_m < 0.0 or flow_resistivity <= 0.0:
        raise ValueError("thickness_m, air_gap_m >= 0 and flow_resistivity > 0 required.")

    z0 = rho0 * c
    k0 = 2.0 * np.pi * f / c
    x = 1000.0 * f / flow_resistivity

    # Miki (1990) Eqs. (7)-(8) converted to SI flow resistivity (Pa*s/m^2).
    z_c = z0 * (1.0 + 5.50 * (x ** -0.632) - 1j * 8.43 * (x ** -0.632))
    k_c = k0 * (1.0 + 7.81 * (x ** -0.618) - 1j * 11.41 * (x ** -0.618))

    kd_p = k_c * thickness_m
    c_p = np.cos(kd_p)
    s_p = np.sin(kd_p)
    t11 = c_p
    t12 = 1j * z_c * s_p
    t21 = (1j / z_c) * s_p
    t22 = c_p

    if air_gap_m > 0.0:
        kd_a = k0 * air_gap_m
        c_a = np.cos(kd_a)
        s_a = np.sin(kd_a)
        a11 = c_a
        a21 = (1j / z0) * s_a
        tot11 = t11 * a11 + t12 * a21
        tot21 = t21 * a11 + t22 * a21
    else:
        tot11 = t11
        tot21 = t21

    z_s = tot11 / tot21
    refl = (z_s - z0) / (z_s + z0)
    alpha = np.clip(1.0 - np.abs(refl) ** 2, 0.0, 1.0)
    return z_s, refl, alpha


def miki_porous_absorber(
    freqs: ArrayLike,
    thickness_m: float,
    flow_resistivity: float = 16000.0,
    air_gap_m: float = 0.0,
) -> FloatArray:
    """Normal-incidence absorption coefficient alpha(f) via Miki (1990) + 2x2 TMM."""
    _, _, alpha = miki_surface_impedance(
        freqs=freqs,
        thickness_m=thickness_m,
        flow_resistivity=flow_resistivity,
        air_gap_m=air_gap_m,
    )
    return alpha


def helmholtz_slat_freq(
    slot_w_m: float,
    slat_b_m: float,
    panel_t_m: float,
    cavity_d_m: float,
    c: float = 343.0,
) -> float:
    """Helmholtz slat resonator tuning frequency (Hz) with Ingard/Rschevkin slit end correction."""
    if slot_w_m <= 0.0 or slat_b_m < 0.0 or panel_t_m <= 0.0 or cavity_d_m <= 0.0 or c <= 0.0:
        raise ValueError("All geometric dimensions and c must be positive (slat_b_m >= 0).")
    pitch = slot_w_m + slat_b_m
    open_ratio = slot_w_m / pitch
    if open_ratio >= 1.0:
        raise ValueError("slot_w_m must be smaller than pitch (slat_b_m > 0).")
    # Two-sided Ingard/Rschevkin end correction for periodic slit arrays.
    end_corr = -(2.0 * slot_w_m / math.pi) * math.log(math.sin(0.5 * math.pi * open_ratio))
    t_eff = panel_t_m + end_corr
    return float((c / (2.0 * math.pi)) * math.sqrt(open_ratio / (cavity_d_m * t_eff)))


def membrane_trap_freq(mass_kg_m2: float, cavity_d_m: float) -> float:
    """Limp-mass membrane / diaphragmatic absorber resonant frequency (~60 / sqrt(m * d))."""
    if mass_kg_m2 <= 0.0 or cavity_d_m <= 0.0:
        raise ValueError("mass_kg_m2 and cavity_d_m must be strictly positive.")
    return float(60.0 / math.sqrt(mass_kg_m2 * cavity_d_m))


@dataclass(frozen=True)
class QrdDiffuserSpec:
    """Schroeder Quadratic Residue Diffuser (QRD) geometry and effective bandwidth."""

    prime_n: int
    f_design_hz: float
    sequence: NDArray[np.int64]
    well_depths_m: FloatArray
    max_depth_m: float
    well_width_m: float
    total_width_m: float
    f_low_hz: float
    f_high_hz: float
    f_plate_hz: float


def _is_odd_prime(n: int) -> bool:
    if n < 3 or n % 2 == 0:
        return False
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def qrd_diffuser(
    prime_n: int = 7,
    f_design: float = 1000.0,
    c: float = 343.0,
) -> QrdDiffuserSpec:
    """Compute Schroeder QRD sequence, well depths, width, and operating bandwidth."""
    if not _is_odd_prime(prime_n):
        raise ValueError(f"prime_n must be an odd prime >= 3, got {prime_n}.")
    if f_design <= 0.0 or c <= 0.0:
        raise ValueError("f_design and c must be strictly positive.")

    n = np.arange(prime_n, dtype=np.int64)
    seq = (n * n) % prime_n
    depths = seq.astype(np.float64) * (c / (2.0 * prime_n * f_design))
    f_plate = float(prime_n * f_design)
    well_width = float(c / (2.0 * f_plate))
    return QrdDiffuserSpec(
        prime_n=prime_n,
        f_design_hz=float(f_design),
        sequence=seq,
        well_depths_m=depths,
        max_depth_m=float(np.max(depths)),
        well_width_m=well_width,
        total_width_m=float(prime_n * well_width),
        f_low_hz=float(0.5 * f_design),
        f_high_hz=f_plate,
        f_plate_hz=f_plate,
    )


@dataclass(frozen=True)
class CoiledMetamaterialSpec:
    """Subwavelength coiled-space quarter-wave acoustic metamaterial resonator spec."""

    target_hz: float
    wavelength_m: float
    effective_length_m: float
    target_surface_resistance_rayl: float
    target_imag_impedance_rayl: float
    critical_coupling_hint: str


def coiled_metamaterial_length(
    target_hz: float,
    c: float = 343.0,
    rho0: float = 1.21,
) -> CoiledMetamaterialSpec:
    """Quarter-wave effective coiled length and critical-coupling target (Li & Assouar 2016)."""
    if target_hz <= 0.0 or c <= 0.0 or rho0 <= 0.0:
        raise ValueError("target_hz, c, and rho0 must be strictly positive.")
    wavelength = float(c / target_hz)
    l_eff = float(0.25 * wavelength)
    z0 = float(rho0 * c)
    hint = (
        f"Tune perforated neck/slit damping so surface impedance hits critical coupling "
        f"Re(Z_s) = {z0:.1f} Pa*s/m (rho0*c0) and Im(Z_s) = 0 at {target_hz:.1f} Hz."
    )
    return CoiledMetamaterialSpec(
        target_hz=float(target_hz),
        wavelength_m=wavelength,
        effective_length_m=l_eff,
        target_surface_resistance_rayl=z0,
        target_imag_impedance_rayl=0.0,
        critical_coupling_hint=hint,
    )
