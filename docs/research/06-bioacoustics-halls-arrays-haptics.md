# Cross-Industry Frontier Vol. III: Bioacoustics, Concert Halls, Cabins, Mic Arrays & Tactile Haptics

> Date: 2026-12-23 · Expands OpenSchroeder's innovation catalog to **18+ industries/disciplines** (alongside [02-cross-industry-breakthroughs.md](02-cross-industry-breakthroughs.md) and [05-cross-industry-frontier-vol2.md](05-cross-industry-frontier-vol2.md)). Strictly clean-room (`MIT OR Apache-2.0`) per [ADR-0003](../adr/0003-rea-clean-room-teardown-policy.md) and [ADR-0004](../adr/0004-project-identity-license-and-ecosystem.md).

---

## 1. Bioacoustics & Biomimetic Echolocation

- **Bat CF-FM / SCAT Model** (Saillant, Simmons et al., *JASA* 1993; Peremans & Hallam, *JASA* 1998; Schnitzler & Kalko, *BioScience* 2001):
  - Two overlapping micro-reflections separated by $\Delta\tau$ create periodic spectral notches $\Delta f_{\text{notch}} = 1/\Delta\tau$. Inverting notch spacing resolves glints down to **`0.05 ms` (`~1.7 cm`)** when $\Delta A \le 6\text{ dB}$ ($\ge 4\text{ dB}$ notch depth).
  - Adaptive pulse shortening trims radar chirp length to match measured room ITDG/$RT_{60}$ so early glints stay clutter-free.
- **Dolphin Broadband Transients & Mommertz Impedance Extraction** (Au & Pawloski 1992; DeLong et al. 2006/2007; Mommertz, *Applied Acoustics* 1995):
  - Subtract direct sound $h_{\text{dir}}(t)$ (`0–2.5 ms`), Tukey-gate 1st-order reflections, compute complex reflection factor $R(\theta,\omega)$ and normalized surface impedance $\zeta = \frac{1+R}{1-R}\cos\theta$ to classify hard glass/concrete vs. flexing drywall vs. porous absorber — **auto-seeding `Modal EnKF` wall admittance priors on Sweep #1!**
- **Barn Owl Jeffress ITD + Pinna Elevation Cues** (Jeffress 1948; Peña & Konishi, *Science* 2001; Fischer & Peña, *Nat. Neurosci.* 2011; Baumgartner et al., *JASA* 2014; Blauert 1969):
  - Asymmetric dual-mic localizer fuses ITD azimuth × high-freq ILD elevation multiplicatively to tag bounces as Ceiling / Floor / Left / Right without ARCore.
  - **1-Mic Pinna Positive-Spectral-Gradient Guard:** $G(z) = \max(0, \partial E/\partial z)$ across `4–12 kHz` + Blauert `4/8 kHz` bands prevents narrow high-$Q$ DRC notches from dragging phantom center vocal height up or down!
- **CASA Modulation-Domain Stream Segregation** (Atlas & Shamma 2003; Hu & Wang 2010; Paliwal et al. 2010):
  - 2D Acoustic–Modulation STFT $\mathcal{Y}(\eta, k, m)$ separates stationary room noise (HVAC, fridge `50/60/100/120 Hz` piled at $f_m \approx 0\text{ Hz}$) from dynamic music/speech ($f_m \in [1, 16]\text{ Hz}$) with zero musical noise — dramatically improving `30–250 Hz` mode accuracy in noisy homes.

---

## 2. Concert-Hall & Ultra-Small Cabin Acoustics

### A. ISO 3382-1 Metrics, Barron Baseline & Exact Lundeby (1995) Truncation
- **Domestic Hi-Fi Metric Targets:**
  - $C_{50}$ (`+6 to +14 dB` healthy; `< +3 dB` muddy) · $C_{80}$ (`> +22 dB` flags dead box) · $D_{50}$ (`≥ 0.80` dialogue clarity)
  - $T_S$ Centre Time (boundary-free: `15–40 ms` lively Hi-Fi, `< 6 ms` dead, `> 55 ms` muddy)
  - Beranek Bass Ratio $BR = (T_{30}(125)+T_{30}(250))/(T_{30}(500)+T_{30}(1000))$ (`1.00–1.35` healthy; `> 1.50` modal boom)
  - $G_{\text{rel}} = 10\log_{10}(E_{\text{tot}}/E_{\text{dir},0\text{–}3\text{ms}})$ · virtual $J_{LF}$ (`0.15–0.30` symmetric)
- **Barron & Lee (1988) Revised Theory** gives geometric expected $(d, e, l)$ energy densities for scanned volume $V$ and distance $r$ to separate normal room size physics from abnormal flutter/over-damping.
- **Exact Schroeder Backward Integration + Lundeby (1995) Discrete Tail Correction:**
  $$C_{\text{disc}} = \frac{f_s \cdot 10^{L_{\text{fit}}(t_c)/10} \cdot T_{\text{late}}}{6\ln(10)}$$
  *(Guardrail: denominator is `6 * ln(10) ≈ 13.8155`, NOT `60 * ln(10)` — avoids a classic 10× error!)* Require `SNR ≥ 35 dB` for $T_{20}$ and `≥ 45 dB` for $T_{30}$.
- **Tapio Lokki's Binaural Dynamic Responsiveness (BDR, Aalto Univ.):** Lateral arrivals (`±45°` to `±90°`) receive `+1 to +5 dB` HRTF gain at `1–4 kHz`, amplifying *forte* instrument harmonics for punch and envelopment. **Anti-overdamping rule:** warn if excessive absorption pushes $T_S < 6\text{ ms}$, $C_{80} > +22\text{ dB}$, or $J_{LF} < 0.08$.

### B. Car Audio & Tiny-Cabin Acoustics
- **Pressure-Zone Cabin Gain below $f_1 = c / (2L_{\max})$:** Enclosure behaves as an adiabatic pressure vessel yielding **`+12.04 dB/oct` (`+40 dB/dec`)** below $f_1$ (cars `54–68 Hz`, tiny desks/offices `~71 Hz`), capped by leakage/panel-compliance corner $f_{\text{leak}}$ (`10–30 Hz`). Sealed woofer `-12 dB/oct` roll-off pairs naturally with cabin gain!
- **Decoupled All-Pass Crossover & Door Cavity Phase Solver:** Never corrupt broadband front-stage stereo delay to fix a `60–100 Hz` sub/midbass null. Optimize 1st/2nd-order RBJ All-Pass Filters $(f_0, Q, p \in \{\pm 1\})$ via **wrap-free circular cosine coherence**:
  $$\min_{f_0, Q, p} \sum_{f \in [0.5 f_c, 2 f_c]} w(f)\Big(1 - \cos\big(\phi_{\text{MB}} - \phi_{\text{sub}} - \varphi_{\text{APF}} - \pi\mathbf{1}_{p=-1}\big)\Big)$$
- **3 Universal Seat-Weighting Regimes:** `Sweet Spot (1-Seat)` · `Front Pair (2-Seat: APF + intensity trading, damped broadband delay)` · `Whole Room / Cabin (4+ Seats: Fink MIMO < 300 Hz + smooth common-mode tone > 300 Hz)`.

---

## 3. Microphone Array DSP & Tactile Sub-Bass / Haptics

### A. Microphone Array Tiers & Permissive References
Permissive refs: `pyroomacoustics` (MIT), `spaudiopy` (MIT), `acoular` (BSD-3), `ODAS` (MIT), `faer`/`nalgebra`.
- **Pre-Sweep DL-MVDR (4–7 ch USB arrays like ReSpeaker / MiniDSP UMA-8):** Estimate noise covariance $\mathbf{R}_{nn}(\omega)$ during pre-sweep silence (diagonally loaded) to null directional HVAC/traffic **without canceling coherent room reflections**.
- **LCMV Single-Reflection Isolation:** Null direct sound + competing paths to measure one wall's empirical absorption spectrum $\alpha_{\text{wall}}(f)$.
- **SRP-PHAT:** Reverberation-immune wideband 3D localization for arbitrary/ad-hoc multi-phone geometries.
- **Ambisonic B-Format (`ACN/SN3D`) $O(N)$ Pseudo-Intensity & SIRR Diffuseness $\psi(f,k)$:** Instantaneous 3D direction $\mathbf{I}_{\text{DOA}}[n] = W[n][X,Y,Z]^T[n]$ maps every reflection onto the 3D mesh; $\psi \to 0$ (specular) vs. $\psi \to 1$ (diffuse tail) empirically discovers true mixing time $t_{\text{mix}}$!
- **2-Mic DMA Virtual Fig-8 / Cardioid (`d = 35–40 mm`, coincident cal):** WNG-regularized subtraction yields direct ISO 3382-1 $J_{LF}$ (`5–80 ms`) across `125–1000 Hz`.

### B. Virtual Bass Synthesis & Tactile Shaker Sync (`10–60 Hz`)
- **Missing-Fundamental Virtual Bass (MaxxBass US5930373 expired; public lit):** For small bookshelf speakers rolling off at $f_c \ge 50\text{ Hz}$, split via LR4 HPF (protects woofer excursion!) + synthesize controlled 2nd–4th harmonics via **Envelope-Normalized Chebyshev NLD** (real-time, 1:1 dynamic linearity) or **ISO 226:2023 Phase-Vocoder VBS** (audiophile zero-IMD).
- **Android `CLOCK_BOOTTIME` Bass Shaker / Tactile Sync (Merchel & Altinsoy):** Lock `AAudioStream_getTimestamp(CLOCK_BOOTTIME)` with `SensorManager` (`HIGH_SAMPLING_RATE_SENSORS`, `400 Hz`) on the couch cushion: two-pass ESS (sub via mic, shaker via accel) aligns tactile lead to **PSS `~5–7 ms`**, notches sofa resonance peaks (`28–45 Hz`), and applies protective `15 Hz` HPF / `45 Hz` LPF.
