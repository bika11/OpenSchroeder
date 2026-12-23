# Research Teardown: REA, Open-Source DRC Repos & Commercial Systems

> Date: 2026-12-23 · Methodology: Clean-room analysis ([ADR-0003](../adr/0003-rea-clean-room-teardown-policy.md)) · Scope: Loudspeaker placement, room measurement, and DRC solver.

---

## 1. REA (`github.com/morluto/rea`) & Clean-Room Hygiene

**REA (Reverse Engineer Anything)** is an MIT-licensed local CLI and MCP server (`rea-agents`) exposing 170+ static inspection tools over native binaries (Ghidra/Hopper/Rizin), Go/Rust/.NET metadata, JS/Web/HAR, and Android APKs/firmware (JADX/Binwalk).

Its two highest-value practices for Audio Tuner are:
1. **"Mine-then-Build" / "Spec is the App":** Separate teardown analysis from implementation via independent specs in `docs/specs/`.
2. **Strict Epistemic Labeling:** Every finding is tagged **`Observed`** (direct evidence), **`Inferred`** (unverified hypothesis), or **`Unknown`** (honest blind spot).

> **Licensing Boundary:** `drc-fir` (GPLv2), `camilladsp` (GPLv3), `osm` (GPLv3), and `autoeq`/`sotf` (GPLv3) are copyleft. We extract only published math, architecture ideas, and safety guardrails — implementing from scratch in Rust.

---

## 2. Open-Source DRC & Measurement Repo Teardowns

### 2.1 `pierreaubert/sotf` & `pierreaubert/autoeq` (RoomEQ)
- **License / Stack:** GPLv3 · Pure Rust Cargo workspace (`autoeq-optim`, `autoeq-iir`, `roomeq-engine`, `math-audio`, `sotf-engine`, `sotf-plugins`).
- **Solves Best:** End-to-end automated Rust optimization of IIR/FIR/hybrid/warped-IIR room & speaker EQ driven by **Spinorama (CEA-2034)** data.
- **Core Math (`Observed`):** Global metaheuristics (Adaptive DE, PSO, CMA-ES, RGA, TLBO, Firefly) paired with local constrained solvers (**COBYLA, BOBYQA, ISRES**). Cost functions include `speaker-flat`, `speaker-score` (Harman/Olive Preference Score: `NBD_ON`, `NBD_PIR`, `SM_PIR`, `LFX`), `drivers-flat`, and `multi-sub-flat` (weighted/minimax/spatial-variance). Supports cascaded biquads, ZDF SVF, mixed/hybrid phase, and Bark/ERB **frequency-warped IIR**.
- **Guardrails:** Measurement-grid validation, phase-confidence safety gates blocking inversion of deep nulls, automated sub/main polarity + delay + all-pass search.
- **Gaps to Beat:** Heavy offline compute; lacks interactive guided placement, real-time capture UX, and low-friction progressive coaching.

### 2.2 `HEnquist/camilladsp`
- **License / Stack:** GPLv3 · Rust (`realfft`, `rustfft`, `rubato`, `tungstenite`).
- **Solves Best:** Bulletproof cross-platform real-time DSP execution (biquads, partitioned FIR, multi-channel routing, clock-drift-free async playback).
- **Core Math (`Observed`):** Fixed `chunksize` thread-decoupled pipeline (`capture → processing → playback + WebSocket control`). Uses **`f64` biquads** (prevents low-frequency precision loss at 20–40 Hz) and uniform **partitioned FFT convolution** (`ceil(N_taps / chunksize)` segments via `realfft` + AVX/FMA/NEON). Handles unsynchronized clocks via **`rubato` `AsyncSinc`/`AsyncPoly`** driven by a **PI controller** tracking buffer occupancy (`enable_rate_adjust`).
- **Gaps to Beat:** Uniform partitioning trades latency directly for CPU (**non-uniform Gardner partitioning** beats it for 65k-tap filters). Runtime-only — zero measurement or filter synthesis.

### 2.3 `drc-fir` (Denis Sbragion)
- **License / Stack:** GPLv2 · C/C++ CLI.
- **Solves Best:** Foundational mathematical blueprint for **psychoacoustically safe mixed-phase FIR room correction**.
- **Core Math (`Observed`):** Deterministic two-letter pipeline: `BC → MC → HD → MP → EP → PE → PT → MS → TC`. **Homomorphic deconvolution (`HD`)** splits RIR via complex cepstrum ($\hat{h}[n]=\mathcal{F}^{-1}\{\log\mathcal{F}\{h[n]\}\}$) into minimum-phase (MP) and excess-phase (EP). Applies **sliding low-pass / frequency-dependent windowing** (`SLPreFilt`), **pre-echo truncation**, **peak/dip limiting (`PE`)**, and **psychoacoustic target shaping (`PT`)**.
- **Gaps to Beat:** Single-point RIR only (fragile to head shifts); 100+ arcane text config knobs; no GUI or multi-sub optimization.

### 2.4 `VilhoValittu/DecayCore` *(fka CamillaFIR)*
- **License / Stack:** Rust DSP backend (`decaycore-dsp`) + Web UI.
- **Solves Best:** Time-domain-first automated FIR generation controlling **modal decay/ringing** with a group-delay confidence gate.
- **Core Math (`Observed`):**
  1. **TOF Stripping:** Fits linear propagation phase slope $a$ via regression over **1–10 kHz** and subtracts ($\phi_c = \phi_m - af$).
  2. **Group-Delay-Deviation Confidence Gate:** Computes $\Delta GD(f) = |GD(f) - GD_s(f)|$ against per-octave threshold $\theta(f)$ and damps inversion authority via smooth sigmoid:
     $$C(f) = \frac{1}{1 + \exp\big(1.5(\Delta GD(f) - \theta(f))\big)}$$
  3. **Tikhonov Regularized Inversion** + **Temporal Decay Control (TDC)** (20–300 Hz modal decay control, ~5 dB boost cap on low-confidence nulls).
  4. Topologies: Min-Phase, Linear-Phase, **Bounded Phase**, and **Split/Mixed Phase**.
- **Gaps to Beat:** Single/stereo only; no multi-sub/all-pass co-optimization or integrated capture/placement coach.

### 2.5 `andyc64/mso` (Multi-Sub Optimizer)
- **License / Stack:** C++ (Windows).
- **Solves Best:** Joint **multi-subwoofer + multi-seat spatial variance** minimization via delays, gains, **all-pass filters (APFs)**, and shared/per-sub PEQs.
- **Core Math (`Observed`):** **JADE** (Adaptive Differential Evolution with external archive) minimizing composite MLP target error + **Seat-to-Seat Variation (STSV)** in 3 physically optimal stages:
  1. *Stage 1 (SPL/Headroom):* Lock PEQs flat; optimize **delays + 1st/2nd-order APFs** to bring subs acoustically in phase.
  2. *Stage 2 (STSV):* Minimize seat-to-seat variance using per-sub output filters (exploiting wave interference to fill spatial nulls).
  3. *Stage 3 (Shared Input):* Shape summed response to the final house curve with shared PEQs/shelves.
- **Gaps to Beat:** Windows-only GUI; tedious manual REW export/import; bass-only (`< 200–300 Hz`).

### 2.6 `psmokotnin/osm` (Open Sound Meter) & `SubAlign`
- **License / Stack:** GPLv3 · C++ / Qt / QML.
- **Solves Best:** Real-time cross-platform **dual-FFT transfer function** ($H(f)$, phase, IR, **coherence** $\gamma_{xy}^2(f)$) + geometric subwoofer alignment (`SubAlign`, Merlijn van Veen method).
- **Core Math (`Observed`):** Overlapping windowed Welch cross/auto spectra: $H(f) = P_{xy}/P_{xx}$, $\gamma_{xy}^2(f) = |P_{xy}|^2 / (P_{xx} P_{yy})$ with **coherence gating** (e.g., $\gamma^2 < 0.97$ flags reflection/noise corruption). Uses LTW/PPO smoothing and cross-correlation Delay Finder.
- **Gaps to Beat:** Visualization/measurement only — zero filter synthesis or EQ optimization; `SubAlign` assumes free-field geometry.

### 2.7 `BRNKR/audyssey_one` / A1 Evo (OCA)
- **Solves Best:** Automated AVR calibration orchestrating REW's HTTP API to optimize crossovers, polarity, and multi-point vector-averaged targets.
- **Core Math (`Observed`):** Cross-correlation-aligned **complex vector averaging** across seats + exhaustive candidate **crossover & `0°/180°` polarity search** minimizing crossover cancellation dips.
- **Gaps to Beat:** Brittle coupling to REW's external HTTP API and proprietary `.ady` schemas; low-res AVR FIR budgets.

### 2.8 `LukasB97/ORCA` (Open Room Correction Algorithm)
- **Solves Best:** Simple, transparent **coarse-to-fine multi-pass GraphicEQ** optimization from multi-point REW exports.
- **Core Math (`Observed`):** Normalizes all sweeps in midband **`100 Hz–10 kHz`**; bends target automatically to track natural **LF roll-off** (prevents futile excursion-killing bass boosts); iteratively tightens smoothing in bass while keeping HF smooth.
- **Gaps to Beat:** Magnitude-only GraphicEQ; ignores phase, decay/ringing, and crossover alignment.

---

## 3. Commercial Systems Teardowns (Patents, AES Papers & Whitepapers)

### 3.1 Dirac Live + Bass Control (DLBC) + Active Room Treatment (ART)
- **Sources:** US Patents `8,213,637` & `9,781,510`; Brännmark, Sternad & Johansson IEEE/AES papers.
- **Core Mechanics (`Observed`):**
  - *Dirac Live:* Multi-point Wiener/LQG MMSE SIMO control with effort penalty $\rho$. **Structural factorization** $R(q) = F_c(q) F_a(q^{-1})$ ensures the non-causal conjugated all-pass factor $F_a(q^{-1})$ inverts *only* **common** excess-phase zeros shared across all seats (e.g. speaker crossover delay) — never position-dependent room reflection zeros.
  - *DLBC:* **Genetic optimization** over per-channel gain, delay, and low-order all-pass filters across the crossover band (20–120 Hz).
  - *ART (20–150 Hz MIMO):* Cross-filter matrix below $F_{\text{siso}}$ (default **150 Hz**) turning bass-capable speakers/subs into **active support absorbers** (default support ceiling **−18 dB**, range −24 to −1 dB).
- **UX Lesson:** Visual 9/13/17-point listening volume presets (warns points must be **≥ 30 cm apart** to avoid dry over-correction) + simple tilt/shelf handles.

### 3.2 Lyngdorf RoomPerfect
- **Sources:** US Patent `8,094,826 B2` (Pedersen); AES 32nd Conf. (2007).
- **Core Mechanics (`Observed`):** One MLP **Focus** measurement + $N$ **randomly scattered 3D Global** measurements yield the **Global Power Average** $|H_{\text{global}}(\omega)|^2 = \frac{1}{N}\sum |H_i(\omega)|^2$. Derives an automatic frequency-dependent **upper gain ceiling** from $1/|H_{\text{global}}(\omega)|$ so localized dips are **never boosted**. Cepstral minimum-phase EQ preserves excess phase and native speaker voicing.
- **Room Knowledge % (`Observed`):** Asymptotically tracks marginal change/variance convergence as each random measurement is added (gamified target **≥ 90%**, typically 4–8 captures).

### 3.3 Trinnov Optimizer + WaveForming
- **Sources:** Laborie, Bruno, Montoya (AES 5717, 6375); Trinnov whitepapers.
- **Core Mechanics (`Observed`):** Constant-Q **frequency-dependent time window** ($t_{\text{win}}(f) = \alpha/f$) separates **Direct + Early Reflections** (amplitude + phase correction) from **Late Diffuse Energy** (magnitude-only smoothing). Tetrahedral 4-capsule mic locates speakers in 3D ($\pm 2^\circ$, $< 1\text{ cm}$) for HOA/VBAP remapping. **WaveForming (MSMC, < 100 Hz)** turns front subs into planar wavefront emitters and rear subs into active rear-wall absorbers.

### 3.4 Sonarworks SoundID Reference
- **Core Mechanics (`Observed`):** Alternating brief L/R locator chirps compute live 3D mic position via **ToF / TDOA trilateration** relative to the stereo baseline; aggregates 37 center-weighted points. Offers 3 phase modes: **Zero Latency**, **Mixed Phase** (min-phase bass + linear-phase mids/highs), **Linear Phase**.
- **UX Lesson:** The **"Acoustic Bullseye"** — moving the handheld mic until the live dot enters the green ring turns tedious multi-point capture into an effortless game.

### 3.5 Sonos Trueplay & Apple HomePod
- **Sources:** Sonos Tech Blog & Patent `US9794720B1`; Apple HomePod acoustic architecture disclosures.
- **Core Mechanics (`Observed`):** Trueplay plays periodic **~330 ms chirps**, frames recordings continuously, gates out transients/handling noise, and **requires IMU/accelerometer motion** so novices cannot accidentally sample a single static null. HomePod pairs an internal low-frequency mic with a 6-mic external array to measure boundary loading and triggers recalibration automatically when moved.

### 3.6 Genelec GLM + GRADE Report
- **Sources:** Genelec GRADE documentation; **ITU-R BS.1116-3** & **EBU Tech 3276**.
- **Exact Quantitative Thresholds (`Observed`):**
  - **Operational Room Response:** ±3 dB strict / ±5 dB operational; flags **deep LF notches > 10 dB** as un-EQable SBIR/boundary problems requiring physical repositioning.
  - **Early Reflections (ETC, 1–8 kHz):** Any reflection within **15 ms** must be **≤ −10 dB** relative to direct sound (−15 dB critical). Converts delay directly to extra path length $\Delta d = c\Delta t$ (e.g., 0.5 ms ≈ 17 cm → desk bounce; 3–8 ms → side wall/ceiling).
  - **Reverberation Time Target:** Volume-scaled $T_m = 0.25 (V / 100\text{ m}^3)^{1/3}\text{ s}$ (midband 200 Hz–4 kHz).

---

## 4. Synthesis: How Audio Tuner Beats Any Single Tool

| Capability | Best Prior Art | Audio Tuner Clean-Room Upgrade |
| :--- | :--- | :--- |
| **Measurement & Placement** | `osm` ($\gamma^2$ dual-FFT) + Genelec GRADE + Sonarworks bullseye | Single engine combining **Farina ESS + dual-FFT $\gamma^2$ + "Lucky MMM"** feeding a **4–6 move Physics-Informed Placement Coach** and plain-English GRADE report *before* any EQ. |
| **Speaker Voicing & Null Safety** | Lyngdorf RoomPerfect ($|H_{\text{global}}|^2$ + Room Knowledge %) + `DecayCore` ($\Delta GD$ sigmoid) | Fuse **Global power ceiling + Room Knowledge % + $\Delta GD$ sigmoid + spatial variance + excess-phase $R(f)$ gate** so local nulls are never boosted and native speaker voicing survives. |
| **Phase & Multi-Seat DRC** | `drc-fir` (MP/EP + FDW + pre-echo) + Dirac structural factorization + `autoeq` (Spinorama) | Asymmetric-peak **mixed-phase FIR** with hard pre-ringing truncation, Spinorama-aware hybrid targets above $f_S$, and Phase 2/3 **`Clarabel.rs` minimax SOCP** solver. |
| **Multi-Sub & Crossovers** | `mso` (3-stage SPL/APF → STSV → shared) + `A1 Evo` (polarity/xover search) | Built-in **reciprocity sub-crawl** + combinatorial $\binom{M}{K}$ multi-sub placement & delay/polarity/APF solver. |
| **Real-Time Playback / Export** | `camilladsp` (`realfft`, `f64` biquads, `rubato` PI) | **Non-uniform partitioned convolution** + click-free reload + direct push to PipeWire, CamillaDSP WS, EqAPO, Wavelet, Poweramp, WiiM, Roon. |
