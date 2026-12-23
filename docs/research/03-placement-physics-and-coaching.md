# Loudspeaker & Subwoofer Placement Physics & Coaching Blueprint

> Date: 2026-12-23 · Covers algorithmizing classic audiophile methods, dual-band room simulation, hybrid calibrated digital twins, and a 4–6 move Physics-Informed Bayesian Optimizer (PI-BO).

---

## 1. Algorithmizing Legendary Manual Audiophile Setup Methods

| Method | Manual Ritual | Acoustic Physics Minimized | Audio Tuner Live Mic-Guided Algorithm |
| :--- | :--- | :--- | :--- |
| **Sumiko Master Set** *(John Hunter / Stirling Trayle)* | Flat to wall → isolate anchor speaker, step out for **"Bass Lock"** → add partner to lock center vocal → toe-in ("gate closing") → rear spike rake. | 1. SBIR nulls ($c/4d$), modal nulls & uneven modal decay.<br>2. L/R arrival asymmetry ($\Delta t_{LR} < 50\ \mu\text{s}$ / $1.7\text{ cm}$).<br>3. Side-wall ETC spikes via directivity.<br>4. Vertical crossover lobe alignment. | **4-Stage Interactive Coach:** (1) Continuous L-only `30–250 Hz` Bass Lock score (null depth + variance + decay uniformity); (2) Alternating L/R/L+R chirps for $\Delta t_{LR}$ & phantom coherence (*"pull R forward 2.5 cm"*); (3) Live ETC side-wall spike + HF tilt toe-in gauge; (4) `1.5–4 kHz` crossover notch monitor for rake. |
| **WASP** *(Dave Wilson)* | Walk outward from walls speaking until voice stops sounding chesty (**inner edge**) and before echo smears (**outer edge**) → **Zone of Neutrality**. | Boundary-loading boost ($+6/+12/+18\text{ dB}$ in `80–400 Hz`) + upper-bass SBIR vs. mid-room nulls & flutter. | **Automated Reciprocal WASP Mapper:** Plot `SPL(80–250) / SPL(300–800)` + SBIR notch depth + $C_{50}$ vs. wall distance → draws the **Zone of Neutrality** box as hard bounds for the optimizer. |
| **Cardas Golden Ratio / Rule of Thirds** | $d_{\text{side}} = 0.276 W$, $d_{\text{front}} = 0.447 W$; or $L/3$ from walls. | Irrational boundary staggering prevents SBIR/axial harmonics from stacking; $L/3$ avoids $n=2$ null & nulls $n=3$ peak. | **Zero-Measurement Warm-Start Prior:** Seeds Move 1 automatically inside furniture/walkway keep-out polygons. |
| **Jim Smith (*83% Rule*) & L.O.T.S.** | Speaker spacing $= 0.83 \times$ listener distance; tape tracks at $W/4, W/3$, march forward until soundstage snaps. | Narrows stereo triangle from $60^\circ \to \sim 45^\circ$, reducing ~1.8–2 kHz interaural crosstalk dip & increasing side-wall clearance. | **Coupled Stereo Parameterization:** Collapses noisy 6-DOF search into `(d_front, w_sep)` (seeded at `0.83`) + asymmetric trim `(Δx_R, Δy_R)` + final toe-in `θ`. |
| **Subwoofer Crawl & Welti/Harman Multi-Sub** | Put sub at chair, crawl perimeter; place 2–4 subs to minimize Mean Spatial Variance (MSV). | **Acoustic Reciprocity:** $H(\mathbf{r}_{\text{sub}} \to \mathbf{r}_{\text{mlp}}) \equiv H(\mathbf{r}_{\text{mlp}} \to \mathbf{r}_{\text{sub}})$ below $f_S$. | **Reciprocity Crawl & Combinatorial $\binom{M}{K}$ Solver:** Measure $M=6\text{–}12$ floor spots (2 s each) once; instantaneously evaluate **every** 1–4 sub subset with optimal gain/delay/polarity before lifting a single sub. |

---

## 2. Dual-Band Room Simulator (`dsp-core::room_sim`)

### Open-Source Ecosystem References
- **Python Lab (`dsp-ref/`):** [`LCAV/pyroomacoustics`](https://github.com/LCAV/pyroomacoustics) (MIT, shoebox & polygonal ISM + ray tracing), `ehabets/RIR-Generator` (Allen & Berkley 1979 canonical blueprint), `python-acoustics` ($T_{60}$, $T_{30}$, EDT).
- **Wave / Irregular-Room Validation:** `nmwcurate/pffdtd`, `Ciwiruk/rust_wave_simulation_2d` (fast 2D modal visualizer reference), `Building-acoustics-TU-Eindhoven/edg-acoustics`, `ucl-bug/jwave`, `bempp/bempp-cl`.
- **UI Reference:** `sylvain-wq/Subwoofers-and-room-interaction-calculator` (irregular/L-shaped/pitched rooms).

### Recommended Fast Architecture (`< 5 ms` per candidate layout)
Split at the Schroeder frequency $f_S \approx 2000\sqrt{RT_{60}/V}$:
1. **Low-Frequency Band (`20–350 Hz`):**
   - *Rectangular rooms:* Analytical damped eigenmode expansion or complex-reflection ISM (order $N \le 8\text{–}12$) plus exact 3D **6-boundary SBIR** path-difference calculator (highlighting *which exact wall* creates each dip).
   - *Irregular / L-shaped rooms:* Coarse 2D/2.5D Helmholtz FEM mesh ($\Delta x \approx c / (8 f_{\max}) \approx 17\text{ cm}$ at 250 Hz, ~1k–10k nodes). Precompute the lowest ~60–100 eigenmodes $(\omega_k, \psi_k)$ **once** on room edit (~100 ms); evaluating any candidate placement takes `< 0.05 ms`.
2. **Mid/High-Frequency Band (`350 Hz–20 kHz`):**
   - Fast 3D specular ISM (order 1–3) computing ETC spikes, ITDG, incidence angles, and exact **1st-reflection mirror points** on walls/floor/ceiling, weighted by off-axis directivity $D(\theta,\phi,f)$ (parametric default or Spinorama CEA-2034 data).

---

## 3. Hybrid Calibrated Digital Twin (Kennedy–O'Hagan)

Real rooms deviate from ideal shoeboxes by 10–25% in modal frequencies (flexing drywall, open doorways, heavy sofas). Fix this in two coupled layers:

1. **Layer 1 — In-Situ Parameter Fit (updated after every move):**
   Fit $\boldsymbol{\phi} = [L_x^{\text{eff}}, L_y^{\text{eff}}, L_z^{\text{eff}}, \alpha_{\text{front}}, \alpha_{\text{rear}}, \alpha_{\text{left}}, \alpha_{\text{right}}, \alpha_{\text{floor}}, \alpha_{\text{ceil}}, \zeta_{\text{modal}}]$ via bounded L-BFGS / Nelder-Mead against measured `25–250 Hz` magnitude and `0–25 ms` ETC peaks ($L^{\text{eff}}$ bounded within ±10% of tape measurements; $\alpha_i \in [0.02, 0.95]$ regularized toward surface tags like concrete/drywall/open doorway).
2. **Layer 2 — Physics-Informed Residual Gaussian Process:**
   $$J_{\text{real}}(\mathbf{x}) = J_{\text{sim,cal}}(\mathbf{x}; \hat{\boldsymbol{\phi}}) + \delta(\mathbf{x}), \qquad \delta(\mathbf{x}) \sim \mathcal{GP}\!\big(0,\, k_{\text{Matérn-5/2}}(\mathbf{x}, \mathbf{x}')\big)$$
   Because $J_{\text{sim,cal}}$ already captures sharp modal/SBIR ridges, the GP only learns smooth unmodeled discrepancy — converging in **4–6 physical moves** instead of 40.

---

## 4. The 4–6 Move Physics-Informed Bayesian Optimizer (PI-BO)

### Staged Dimensionality Reduction
1. **Stage 1 — Macro Stereo Placement (`2D`, 4–5 moves):** Optimize `(d_front, w_sep)` inside feasible floorplan $\Omega$ (minus keep-out zones, optionally intersected with WASP Zone of Neutrality). Toe-in held constant (bass below 300 Hz is omnidirectional).
2. **Stage 2 — Asymmetric Room Trim (`1D/2D`, 0–2 micro-moves):** Anchor one speaker; adjust partner `(Δx_R, Δy_R)` within ±15 cm if L/R asymmetry exceeds threshold.
3. **Stage 3 — Toe-In & Rake (`1D` zero-lifting rotations):** Test 3 toe-in angles (e.g., `0°`, `15°`, `30°`), fit cubic spline/1D GP over `J_ETC + J_phantom + J_HF_tilt`, prescribe final angle (*"18° — barely seeing inner cabinet wall"*).

### Acquisition & Pure-Rust Implementation
- **Move 0:** Baseline measure → calibrate twin → global search on $J_{\text{sim,cal}}$ proposes Move 1.
- **Moves 2–5:** Pure-Rust Cholesky Matérn-5/2 Residual GP (microseconds for $N \le 20$ points; zero heavy ML deps!) with ARD lengthscale $\ell \in [0.15\text{ m}, 0.75\text{ m}]$ and **Effort-Penalized Noisy Expected Improvement**:
  $$\mathbf{x}_{k+1} = \arg\max_{\mathbf{x} \in \Omega_{\text{min-step}}} \frac{\text{EI}(\mathbf{x};\, \mathcal{D}_k)}{1 + \lambda_{\text{effort}}\,\|\mathbf{x} - \mathbf{x}_k\|_2}, \qquad \|\mathbf{x} - \mathbf{x}_i\| \ge 8\text{ cm}$$
- **Early Stop:** Exploitation verification when $\max \text{EI} < 0.3\text{ dB}$ expected perceptual gain.
- **ToF Move Sanity Check:** Cross-check direct arrival $t_0$ and 1st-order ETC delays after each move to verify the speaker actually moved by the requested delta (±3 cm tolerance) and flag accidental mic bumps.

---

## 5. Multi-Objective Acoustic Cost Function & User Presets

$$J(\mathbf{x}) = w_1 J_{\text{bass}} + w_2 J_{\text{null}} + w_3 J_{\text{decay}} + w_4 J_{\text{sym}} + w_5 J_{\text{ETC}} + w_6 J_{\text{phantom}} \;(+ w_7 J_{\text{MSV}})$$

- **$J_{\text{bass}}$ (`25–300 Hz`, 1/12-oct):** Asymmetric RMSE vs. tilt $T(f)$ ($\gamma_{\text{dip}} \gg \gamma_{\text{peak}}$ in DSP-assisted mode because peaks cut cleanly while dips don't).
- **$J_{\text{null}}$ (`30–250 Hz`):** Quadratic barrier for deep un-EQable dips $> 6\text{ dB}$ below target.
- **$J_{\text{decay}}$ (`30–200 Hz`, Sumiko "Bass Lock"):** Variance of 1/3-oct $\text{EDT}_b$ + penalty above `0.45 s` modal ringing tail.
- **$J_{\text{sym}}$ (`100 Hz–6 kHz`):** L/R arrival delta $|\Delta t_{LR}|^2$, magnitude RMSE, and `1–20 ms` ETC envelope mismatch.
- **$J_{\text{ETC}}$ (`1–20 ms` Haas window):** Spikes exceeding `-15 dB` mask + Initial Time Delay Gap penalty below `12 ms`.
- **$J_{\text{phantom}}$ (`250 Hz–4 kHz`):** L+R coherent summation efficiency $S_{\text{coh}}(f) = 20\log_{10}\frac{|H_L+H_R|}{|H_L|+|H_R|}$.
- **$J_{\text{MSV}}$ (`20–150 Hz`):** Seat-to-seat spatial variance for multi-seat / multi-sub setups.

| Preset | Weight Focus | Best For |
| :--- | :--- | :--- |
| **Pure Analog (No DSP)** | Balanced $\gamma_{\text{peak}} \approx \gamma_{\text{dip}}$, high $J_{\text{decay}}, J_{\text{phantom}}$ | Direct passive/vintage amps with no EQ in chain |
| **Placement + Room EQ Hybrid** | Very high $J_{\text{null}}, J_{\text{decay}}, J_{\text{ETC}}, J_{\text{sym}}$; low $\gamma_{\text{peak}}$ | PipeWire / CamillaDSP / EqAPO setups |
| **Soundstage & Holography** | Highest $J_{\text{sym}}, J_{\text{phantom}}, J_{\text{ETC}}$ | Critical stereo imaging (Sumiko/LOTS style) |
| **Multi-Seat Home Theater** | Highest $J_{\text{MSV}}, J_{\text{null}}$ | Multi-subwoofer placement & MSO co-optimization |
