# Spec 0002: Loudspeaker Placement Coach & Dual-Band Room Simulator

- **Status:** Draft
- **Date:** 2026-12-23
- **Related ADR(s):** [ADR-0001](../adr/0001-recursive-improvement-and-docs-os.md), [ADR-0002](../adr/0002-tech-stack-and-scope-focus.md), [ADR-0003](../adr/0003-rea-clean-room-teardown-policy.md)

## 1. Goal & Scope

Guide a user physically to optimal speaker/subwoofer placement and first-reflection treatment **in 4–6 moves** before applying any digital EQ — using GRADE-style plain-English diagnostics, classic audiophile setup workflows (Sumiko, WASP, 83% Rule, Reciprocity Sub Crawl), and a calibrated dual-band room simulator. Out of scope: ARCore mesh capture UI (Phase 4) and vintage amp diagnostics.

## 2. Mathematical / Algorithmic Specification

### 2.1 Dual-Band Room Simulator (`dsp-core::room_sim`)
Split at Schroeder frequency $f_S \approx 2000\sqrt{RT_{60}/V}$:
- **Low Band (`20–350 Hz`):**
  - Shoebox rooms: damped eigenmode expansion or complex-reflection ISM (order $N \le 8\text{–}12$) plus exact 3D **6-boundary SBIR** path-difference calculator ($f_{\text{null}} = c / (4d)$ for normal wall bounce, or $c / (2\Delta r)$ exact).
  - Irregular / L-shaped rooms: coarse 2D/2.5D Helmholtz FEM ($\Delta x \approx 17\text{ cm}$ at 250 Hz); precompute lowest ~60–100 eigenmodes once per room edit (~100 ms), `< 0.05 ms` per candidate query.
- **Mid/High Band (`350 Hz–20 kHz`):** 3D specular ISM (order 1–3) outputting ETC spikes, ITDG, incidence angles, and 1st-reflection mirror coordinates weighted by directivity $D(\theta,\phi,f)$ (parametric default or Spinorama CEA-2034).

### 2.2 GRADE-Style Diagnostic Rubrics & Sparse Spike De-Smearing
- **Early reflections (ITU-R BS.1116, `1–8 kHz`):** Flag any ETC spike within **`15 ms`** exceeding **`-10 dB`** (critical: `-15 dB`) relative to direct sound; convert $\Delta t \to \Delta d = c\Delta t$ (cm) to suggest surface (desk/floor/side wall).
- **Reverberation target:** $T_m = 0.25(V / 100\text{ m}^3)^{1/3}\text{ s}$ across midband (`200 Hz–4 kHz`).
- **SBIR / Deep null alert:** Flag notches **`> 10 dB`** (`60–300 Hz`) as non-EQable boundary cancellations requiring physical movement.
- **Optional Sparse Spike De-Smearing ("Acoustic X-Ray"):** Use windowed direct sound ($0$–$3\text{ ms}$) as wavelet $w(t)$ and solve $\min_r \frac{1}{2}\|w*r - h\|_2^2 + \lambda\|r\|_1$ (FISTA) on first `30 ms` to separate overlapping specular reflections.

### 2.3 Hybrid Calibrated Digital Twin (Kennedy–O'Hagan + Modal EnKF)
1. **Sequential Modal EnKF (optional online calibrator, `20–250 Hz`):** $N_e = 64$ ensemble over `18–30` physical unknowns (6 wall admittances/phases, $c_{\text{air}}(T,\text{RH})$, effective dim offsets) updating in **`< 100 ms`/sweep** with calibrated posterior uncertainty bands (no adjoint coding required).
2. **In-situ parameter fit:** Bounded L-BFGS / Nelder-Mead fits effective dims $L^{\text{eff}}$ (±10% of tape measure), wall absorptions $\alpha_i \in [0.02, 0.95]$, and modal damping $\zeta$ against measured `25–250 Hz` magnitude and `0–25 ms` ETC peaks.
3. **Residual GP:**
   $$J_{\text{real}}(\mathbf{x}) = J_{\text{sim,cal}}(\mathbf{x}; \hat{\boldsymbol{\phi}}) + \delta(\mathbf{x}), \qquad \delta \sim \mathcal{GP}(0, k_{\text{Matérn-5/2}})$$
   ARD lengthscale $\ell \in [0.15\text{ m}, 0.75\text{ m}]$, observation noise $\sigma_n^2$ from sweep SNR.

### 2.3b Wavefront Diagnostics, Virtual BRIR & Spaciousness Rules
- **Acoustic Zernike / Spherical-Harmonic Breakdown & Strehl Ratio (Adaptive Optics):** Expand complex listening-sphere pressure up to order $N \approx \lfloor kR \rfloor$ into *Piston / Tip-Tilt / Defocus / Scatter*; report **Acoustic Strehl Ratio** $S(\omega) \approx \exp(-\sigma_\phi^2(\omega))$ as the sweet-spot coherence score. Include **OCT Space-Time B-Scan** multi-point echogram.
- **Virtual BRIR Spatial Evaluator (`libmysofa` / `sofar`):** Convolve room reflectors with diffuse-field SOFA HRTF (or use optional in-ear binaural mics) to compute **`IACC_E3` (ASW)** and **`IACC_L3` (LEV)** without a dummy head.
- **Olive–Toole Spaciousness Guardrails:** Flag early reflections **`< 5 ms`** or **`> 3 dB` L/R asymmetry** as **Red** (image pull/comb filtering); label symmetric **`6–20 ms`** lateral reflections as the **Green spaciousness sweet spot** (do not mindlessly over-damp).
- **Barron Baseline, Lokki BDR & Cabin Pressure Zone** (see [06-bioacoustics-halls-arrays-haptics.md](../research/06-bioacoustics-halls-arrays-haptics.md)):
  - Compare measured $C_{80}, G_{\text{rel}}$ against Barron & Lee (1988) geometric predictions; warn on over-damped rooms ($T_S < 6\text{ ms}$, $C_{80} > +22\text{ dB}$, $J_{LF} < 0.08$).
  - Auto-switch tiny rooms/cars ($L_{\max} < 3.5\text{ m}$) below $f_1 = c/(2L_{\max})$ to the leaky **`+12.04 dB/oct` pressure-zone transfer function** capped by $f_{\text{leak}}$.
  - **Owl–Pinna Elevation Classifier:** Asymmetric dual-mic ITD×ILD tags Ceiling/Floor/Side bounces without ARCore; LCMV beamforming isolates single-wall absorption when a 4+ mic array is present.

### 2.3c Topology Optimization & Custom Physical Treatment CAD/STL Generator
- **Analytic-Gradient Placement & L1-Sparse Topology ("Where Do 2 Bass Traps Do the Most Good?"):** Closed-form modal/ISM gradients optimize `(L, R, Sub, Seat)` in `< 200 ms`; boundary absorption sensitivity $\partial\mathcal{L}/\partial\gamma(\mathbf{x})$ paints a 3D wall heatmap pinpointing minimal panel coordinates.
- **Measured-Mode → Physical Blueprints:** Generate exact woodworking cut-lists, OpenSCAD scripts, and FDM 3D-printable STLs tuned to stubborn measured modes (e.g. `54 Hz`, `78 Hz`):
  1. **Porous + air-gap panel** (Miki 1990 + rigid-backed TMM).
  2. **Helmholtz slat resonator** (Ingard end-correction formula).
  3. **Limp-mass MLV / plywood membrane trap** ($f_0 \approx 60/\sqrt{md}$).
  4. **QRD / 2D Skyline diffuser** (Schroeder prime sequence $s_n = n^2 \bmod N$).
  5. **Coiled-space subwavelength metamaterial bass tile** (Li & Assouar *APL* 2016, critically coupled $\text{Re}(Z_s)=\rho_0 c_0, \text{Im}(Z_s)=0$).

### 2.4 4–6 Move PI-BO & Coaching State Machines
- **Multi-objective cost:** $J(\mathbf{x}) = w_1 J_{\text{bass}} + w_2 J_{\text{null}} + w_3 J_{\text{decay}} + w_4 J_{\text{sym}} + w_5 J_{\text{ETC}} + w_6 J_{\text{phantom}} + w_7 J_{\text{MSV}}$ (see [03-placement-physics-and-coaching.md](../research/03-placement-physics-and-coaching.md) for full equations and 4 Pareto presets).
- **Staged search:** (1) Macro `(d_front, w_sep)` seeded by Cardas / 83% Rule inside WASP Zone of Neutrality → (2) Asymmetric partner trim `(Δx_R, Δy_R)` (±15 cm) → (3) Toe-in (`0°/15°/30°` spline/1D GP) & rake.
- **Acquisition:** Pure-Rust Cholesky ($N \le 20$) maximizing Effort-Penalized Noisy EI:
  $$\mathbf{x}_{k+1} = \arg\max_{\|\mathbf{x}-\mathbf{x}_i\| \ge 8\text{ cm}} \frac{\text{EI}(\mathbf{x}; \mathcal{D}_k)}{1 + \lambda_{\text{effort}}\|\mathbf{x}-\mathbf{x}_k\|_2}$$
- **Early stop:** Exploitation verification when $\max \text{EI} < 0.3\text{ dB}$.
- **Reciprocity Sub Crawl:** Capture $M = 6\text{–}12$ floor spots once with sub at MLP; evaluate all $\binom{M}{K}$ multi-sub subsets with optimal gain/delay/polarity in milliseconds.

## 3. Numerical Precision & Real-Time Budget

- All simulation, calibration, Cholesky GP, and metric math in **`f64`**.
- Target latency: **`< 5 ms`** per candidate layout evaluation; **`< 1 ms`** per GP update ($N \le 20$).
- Runs off the audio callback thread; live placement radar updates smoothly via ring-buffer frames.

## 4. Safety & Validity Guardrails

- **ToF Move Verification:** Compare direct arrival $t_0$ and 1st-order ETC delays post-move against requested move vector (**`±3 cm`** tolerance); flag unmoved speaker or bumped mic.
- **Uncalibrated Mic Support:** Automatically warn below `45 Hz` if no `.cal` file is loaded (differential metrics $J_{\text{sym}}, J_{\text{ETC}}, J_{\text{phantom}}, J_{\text{decay}}$ remain valid).
- **8 cm minimum step floor** prevents human tape-measure jitter (±1–2 cm) from corrupting GP gradients.

## 5. Golden Fixture & Verification Plan

- Reference lab: `dsp-ref/placement_lab/` using `pyroomacoustics` + `scipy` + NumPy GP → `tests/fixtures/placement/`.
- Verify `room_sim` modal peaks match `pyroomacoustics` / analytical shoebox eigenmodes within **`±0.5 Hz`** and **`±0.5 dB`**.
- Verify PI-BO on synthetic perturbed rooms (wall shift +8%, unmodeled absorption) finds within **`1.0 dB`** of true global optimum in **≤ 6 moves**.
- Verify sparse spike solver recovers injected 3-reflection synthetic IR delays within **`±0.15 ms`**.
- Verify Helmholtz/Miki/QRD/coiled-metamaterial calculators match published reference curves within **`±1 Hz`** peak tuning and **`±0.03`** absorption coefficient $\alpha$.
