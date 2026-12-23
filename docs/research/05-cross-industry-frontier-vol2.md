# Cross-Industry Breakthroughs Vol. II (8 Additional Fields → 14 Industries Total)

> Date: 2026-12-23 · Continues [02-cross-industry-breakthroughs.md](02-cross-industry-breakthroughs.md) (Seismology, Sonar/Ultrasound, Robotics SLAM, Astrophotography, Aerospace Control, Game/Medical UX). All formulas verified cleanly per [ADR-0003](../adr/0003-rea-clean-room-teardown-policy.md).

---

## 1. Adaptive Optics & Optical Coherence Tomography (OCT)
- **Sources:** Betlehem & Abhayapala (*JASA* 2005), Poletti (*JAES* 2005), Dokmanić et al. (*PNAS* 2013).
- **Transferable Physics:**
  - **Shack-Hartmann → Spherical-Harmonic / Zernike Wavefront Breakdown:** Expand complex pressure over a listening sphere of radius $R$ up to order $N \approx \lfloor kR \rfloor$ ($P = \sum \beta_n^m j_n(kr) Y_n^m$). Maps aberrations cleanly: *Piston* = global EQ, *Tip/Tilt* = L/R delay/toe-in skew, *Defocus* = listening distance, *Astigmatism/Coma* = asymmetric side-wall reflections.
  - **Acoustic Strehl Ratio:** $S(\omega) \approx \exp(-\sigma_\phi^2(\omega))$ — single physically grounded **Sweet-Spot Wavefront Coherence Score**.
  - **SS-OCT → Space-Time Acoustic B-Scan:** Multi-point ESS captures produce a 2D Space-Time echogram where specular reflections trace crisp hyperbolas mapping directly to wall distance & angle.

## 2. Acoustical Metamaterials & Custom Physical Treatment Generator
- **Sources & Clean-Room Repos:** Miki (*JASJ* 1990), Ingard (1953), Schroeder (1979), Li & Assouar (*APL* 2016 — coiled coplanar absorber $\sim \lambda/223$), Jiménez et al. (*Sci. Rep.* 2017 — rainbow-trapping panels); `jakep72/acoustipy`, `Toktom/PyAbsorp`, `rinaldipp/tmm`, `kerneljake/baddude` (clean-room math only from GPLv3 `vyhyb/acoucalc`).
- **Exact Design Equations:**
  - **Porous + Air-Gap (Miki 1990 + TMM):** $Z_c = \rho_0 c_0[1 + 5.50(f/\sigma)^{-0.632} - j8.43(f/\sigma)^{-0.632}]$, $k = \frac{\omega}{c_0}[1 + 7.81(f/\sigma)^{-0.618} - j11.41(f/\sigma)^{-0.618}]$, $Z_s = -jZ_c\cot(kd)$.
  - **Helmholtz Slat Trap (Ingard):** $f_r = \frac{c_0}{2\pi}\sqrt{\frac{w}{(w+b)\,d\,(t - \frac{2w}{\pi}\ln\sin(\frac{\pi w}{2(w+b)}))}}$.
  - **Limp-Mass Membrane Trap (MLV):** $f_0 \approx 60/\sqrt{m\cdot d}$ (rigid plywood ×1.25–1.34; porous fill lowers 5–15%).
  - **QRD / 2D Skyline Diffuser:** Prime $N$, $s_n = n^2 \bmod N$ (or $m^2+n^2 \bmod N$), well depth $d_n = s_n c_0 / (2 N f_0)$.
  - **3D-Printable Coiled-Space Metamaterial Tile (Li & Assouar 2016):** Thermoviscous narrow-channel effective fluid $(\tilde{\rho}, \tilde{K})$ critically coupled so $\text{Re}(Z_s)=\rho_0 c_0, \text{Im}(Z_s)=0$ right on the user's exact **54 Hz / 78 Hz** room modes!
- **Feature:** **"Measured-Mode → Cut-List / OpenSCAD / 3D-Printable STL Generator"** outputting exact woodworking BOMs and FDM-printable coiled bass tiles tuned to the user's measured peaks.

## 3. Time-Reversal Acoustics (Mathias Fink / Institut Langevin)
- **Sources:** Tanter, Thomas & Fink (*JASA* 2000), Yon, Tanter & Fink (*JASA* 2003 I & II), Montaldo et al. (*JASA* 2004), Miyoshi & Kaneda (MINT, 1988), Kirkeby & Nelson (1998).
- **Key Insight:** Regularized spatio-temporal inverse filtering
  $$\mathbf{E}_{\text{IF}}(\omega) = \big(\mathbf{H}^\dagger \mathbf{H} + \beta(\omega)\mathbf{I}\big)^{-1}\mathbf{H}^\dagger e^{-j\omega\tau_0}\mathbf{S}(\omega)$$
  is a **continuous dial** driven by spatial coherence: $\beta\to\infty$ yields unconditionally stable **Time-Reversal** (zero blowup), while $\beta\to 0$ yields exact **MIMO Inverse Dereverberation** ("Mini-ART" active bass cancellation across L/R/Subs below $f_S$).

## 4. Differentiable Wave Physics & Topology Optimization
- **Sources & Repos:** `ucl-bug/jwave` (LGPLv3 reference), Zhi et al. (*WASPAA* 2023 — Differentiable ISM), `maswang32/hearinganythinganywhere` (DiffRIR, *CVPR* 2024), `sh-lee97/dart` (Differentiable ART), Dühring, Jensen & Sigmund (*JSV* 2008 — Helmholtz topology optimization).
- **Features:**
  - **Analytic-Gradient Placement:** Closed-form gradients of rectangular modal + smooth ISM loss optimize `(L, R, Sub, Seat)` jointly in `< 200 ms` inside keep-out polygons.
  - **L1-Sparse Acoustic Topology Optimizer ("Where Do 2 Bass Traps Do the Most Good?"):** Boundary absorption sensitivity $\partial\mathcal{L}/\partial\gamma(\mathbf{x})$ paints a 3D wall heatmap pinpointing minimal panel locations, feeding directly into the Physical Treatment CAD/STL Generator.

## 5. Auditory Neuroscience, Psychoacoustics & Hearing Aid DSP
- **Standards & Permissive Repos:** **ISO 532-2** (Glasberg & Moore 1990 ERB/Cam + RoEx), **ISO 226:2023**, **ISO 3382-1** (`IACC`), **Fazenda et al.** (*JASA* 2015), **Olive & Toole** (*JAES* 1989), **Craven** (*AES* 2004); `pyfar/pyfar` (MIT), `pyfar/sofar` (MIT), `Eomys/MoSQITo` (Apache-2.0), `hoene/libmysofa` (BSD-3). *(Clean-room only: `amtoolbox` GPLv3, `openMHA` AGPLv3.)*
- **Features:**
  - **Cochlear Excitation-Pattern Loss (Cam/RoEx):** Evaluate DRC error after asymmetric RoEx auditory filtering on a `0.25 Cam` grid (3–4× peak vs. dip penalty) instead of raw dB RMSE.
  - **Fazenda Modal-Decay Stop Criterion:** Per-mode decay threshold drops from **`0.51 s @ 63 Hz → 0.12 s @ 250 Hz`** — stop EQing once decay is perceptually inaudible.
  - **Psychoacoustic Backward-Masking Pre-Ringing Curve:** `-20 dB @ -1 ms`, `-40 dB @ -3 ms`, **`≤ -60 dB` beyond `-10 ms`** (enforced directly in `Clarabel.rs` SOCP).
  - **Virtual BRIR Spatial Evaluator:** Convolve room reflectors with diffuse-field SOFA HRTF to compute **`IACC_E3` (ASW)** and **`IACC_L3` (LEV)** without a dummy head; classify symmetric `6–20 ms` reflections as **spaciousness sweet spot** (red flag only `< 5 ms` or `> 3 dB` L/R asym).
  - **ISO 226:2023 SPL-Calibrated Dynamic Loudness:** One-time mic SPL calibration unlocks real-time $\Delta G_{\text{loud}}(f; L_{\text{play}})$ keeping late-night quiet listening warm & balanced.
  - **Hearing-Aid `PAPR + PHPR + IMSD` Howling Safety Interlock:** `< 30 ms` auto-mute protecting tweeters & ears during live sweeps.

## 6. Mastering Engineering Science
- **Standards & Crates:** **ITU-R BS.1770-5 / EBU R128**, **EBU Tech 3342 (`LRA`)**, **ITU-R BS.1534 (`MUSHRA`)**; `sdroege/ebur128` (MIT) & `ebur128-stream` (MIT/Apache-2.0).
- **Features:**
  - **Transient Punch Guard (TPI):** Convolve a standardized transient probe (kick/snare/guitar) through DRC vs. bypass; flag if **`ΔCrestFactor` or `ΔPSR` drops `> 0.5 dB`**.
  - **Scientific Blind ABX Tester (`±0.1 LUFS`):** Exact binomial $p$-value **plus Wald's SPRT** (early stopping without peeking bias) so users prove whether any move or filter genuinely sounds better.

## 7. 5G/6G Wireless Telecoms & Information Theory
- **Sources:** Majdak, Balazs & Laback (*JAES* 2007 — **MESM**), Antweiler et al. (*ICASSP* — **Perfect Sweeps**), `rwth-ita/ITA-Toolbox` (BSD reference), Peel/Hochwald/Swindlehurst (*IEEE TCOM* 2005 — **MMSE/RCI Precoding**).
- **Features:**
  - **MESM 1-Pass Multi-Channel Sweep:** Stagger L, R, and Subs so linear IRs and Farina $H_2/H_3$ never overlap — captures all channels simultaneously with zero thermal/drift skew between channels.
  - **Cyclic Perfect Sweep (`341 ms` @ 48 kHz):** Continuous **3 Hz** L+R+Sub transfer-function updates while sliding speakers live.
  - **Shannon Excursion-Aware Water-Filling:** $P_i^* = (\mu w_i / c_i - \eta_i / |H_i|^2)_+$ with **$c_i \propto 1/f_i^4$** below speaker $f_s$ — deep nulls naturally get zero boost without fragile notch heuristics.
  - **MMSE Regularized MIMO Precoding:** Diagonal $\boldsymbol{\Gamma}(\omega)$ shields small bookshelf woofers below 60 Hz while subs absorb cancellation effort.

## 8. Meteorology Data Assimilation, Operations Research & Automotive NVH
- **Meteorology — Modal EnKF (`nansencenter/DAPPER`, MIT):** Run a lightweight $N_e = 64$ Ensemble Kalman Filter over just `18–30` physical unknowns (6 wall admittances/phases, $c_{\text{air}}(T,\text{RH})$, effective dim offsets) in `20–250 Hz` (`< 100 ms`/sweep) — sequential self-calibrating digital twin with true uncertainty bands.
- **Operations Research — Pareto Frontier Preference Scrubber (`anyoptimization/pymoo` Apache-2.0, `andresliszt/moo-rs` / `moors`, `s-simoncelli/nsga-rs`, `Clarabel.rs`):** Precompute ~21 Pareto-optimal filters balancing *Flatness ↔ Headroom/Dynamics ↔ Wide Sofa Uniformity ↔ Pre-Ringing*; auto-highlight the **Pareto Knee** and crossfade clicklessly (`< 20 ms`, LUFS-matched) as the user scrubs one intuitive slider.
- **Automotive NVH — Zero-Hardware BSR Rattle Detector + Lag-Offset Ranging (`Klippel & Seidel`, *AES 2003*; `ladisk/pyFBS`, MIT):**
  - Tracking HPF at $10\cdot f(t)$ on every normal ESS sweep flags impulsive bursts ($\text{CF} > 12\text{ dB}$, excess kurtosis $\kappa > 6$).
  - **Farina Lag-Offset Ranging:** Speaker rub-and-buzz deconvolves to $\Delta\tau_{\text{rattle}} \approx 0\text{ ms}$; sympathetic room rattles (window glass, cabinet door) add positive acoustic flight lag $\Delta\tau_{\text{rattle}} > 0$ defining a spatial ellipsoid (*"Rattle at 68 Hz, +18 ms → check windows/cabinets ~3 m away!"*). Multi-mic captures triangulate the object directly on the room map.
  - **Optional Android MEMS Accelerometer (`100–400 Hz`) ODS / Operational TPA:** Rest phone against suspect window/cabinet to verify accel-to-mic coherence $\gamma^2_{a,p}(f)$!
