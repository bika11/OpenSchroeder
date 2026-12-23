# Spec 0003: Spatial Fusion & Null-Safe DRC Solver (IIR PEQ + Mixed-Phase FIR)

- **Status:** Draft
- **Date:** 2026-12-23
- **Related ADR(s):** [ADR-0001](../adr/0001-recursive-improvement-and-docs-os.md), [ADR-0002](../adr/0002-tech-stack-and-scope-focus.md), [ADR-0003](../adr/0003-rea-clean-room-teardown-policy.md)

## 1. Goal & Scope

Fuse multi-position/multi-mic measurements safely, prevent boosting non-minimum-phase acoustic nulls or over-correcting above the Schroeder frequency, and synthesize optimal **IIR Parametric EQ** biquads, **Mixed-Phase FIR** impulse responses, and (Phase 2/3) **`Clarabel.rs` Minimax SOCP** multi-seat filters.

## 2. Mathematical / Algorithmic Specification

### 2.1 Spatial Averaging & Excess-Phase Fusion
- **Default magnitude average:** Coherence/SNR-weighted **RMS (power) average**: $|H_{\text{rms}}(f)| = \sqrt{\sum_m \tilde{w}_m(f)|H_m(f)|^2}$, with $w_m(f) = \gamma_m^2(f)\cdot\text{trust}_m(f)$.
- **Do NOT** compute complex vector average full-band across spaced mics (comb-filters above ~570 Hz at 30 cm spacing); restrict vector averaging to identical-spot SNR stacking or deep sub-bass (`< 80 Hz`).
- **Global-Bounded Null Protection (RoomPerfect lineage) & Room Knowledge %:** Compute $|H_{\text{global}}|^2$ across scattered captures; cap boost ceilings by $1/|H_{\text{global}}|$ and track marginal 1/3-oct RMS change until `< 0.3 dB` (`≥ 90%`).
- **Spatially coherent excess phase:** After removing TOA, compute circular mean $\bar{\phi}_{\text{ex}}(f) = \arg(\sum \tilde{w}_m e^{j\phi_{\text{ex},m}})$ and resultant length $R(f) = |\sum \tilde{w}_m e^{j\phi_{\text{ex},m}}|$. Smoothly fade excess-phase correction to `0` whenever $R(f) < 0.7$.
- Align uncalibrated multi-mic gain offsets using median delta across `300–3000 Hz`.

### 2.2 Frequency-Dependent Windowing (FDW)
Constant-cycles window $T_w(f) = \mathrm{clamp}(N_c / f, T_{\min}, T_{\max})$ around direct peak $n_0$ (default $N_c = 15$ cycles, $T_{\min} = 1.0\text{ ms}$, Tukey $\alpha = 0.25$ or Hann $\alpha = 1.0$; asymmetric optional $N_{\text{pre}} \approx 2\text{–}3$, $N_{\text{post}} \approx 10\text{–}15$). Evaluate directly on 48 PPO log grid (`20 Hz–20 kHz`) where $w_{f_k}[0] = 1$ (no sum normalization needed).

### 2.3 Real-Cepstrum MP/EP Split & 3-Signal NMP Null Detector
1. Zero-pad IR to $N_{\text{fft}} = \mathrm{nextpow2}(\max(4N, 65536))$ (prevent cepstral aliasing; prefer `8×` near $|z|=1$).
2. Clamp floor $|H|_{\text{safe}} = \max(|H|, 10^{-6}\max|H|)$, compute $c[n] = \mathrm{IFFT}(\ln|H|_{\text{safe}})$, apply causal folding window $w_c[n]$ (`1` at `0, N/2`; `2` on `(0, N/2)`; `0` on `(N/2, N)`), reconstruct $H_{\min} = \exp(\mathrm{FFT}(w_c c))$.
3. Extract excess phase with TOA $\tau_0$ stripped: $H_{\text{ex}} = (H/H_{\min})e^{+j2\pi f\tau_0}$.
4. **Boost-inhibition mask $M_{\text{boost}}(f) \in [0, 1]$** combines:
   - *Excess group delay + `DecayCore` sigmoid gate:* flag if $|\tau_{\text{ex}}(f)| > 0.5/f$ or $\Delta\phi_{\text{ex}} > 90^\circ$ within `1/6 oct`; scale by $C(f) = 1 / (1 + \exp(1.5(\Delta GD - \theta(f))))$.
   - *Spatial variance:* flag if $\sigma_{\text{dB}}(f) > 4.0\text{ dB}$ while below target (or `RMS - dB_avg > 2.5 dB`).
   - *Narrow deep notch:* dip `> 6 dB` below 1-octave envelope with `Q > 3`.
5. Per-bin boost limit: $G_{\max,\text{boost}}(f) = G_{\text{base}}(f)\cdot M_{\text{boost}}(f)$ (default `+3 dB` below $f_S$, `+1.5 dB` above $f_S$, `0 dB` in flagged NMP nulls).

### 2.4 Headroom-Preserving Target Auto-Anchoring
Solve 1D convex offset $c^*$ via Brent's method (`< 0.1 ms`) with asymmetric penalty $\lambda_{\text{boost}}/\lambda_{\text{cut}} \approx 4.0$ plus headroom barrier. Set `preamp_dB = -max(0, max EQ_dB) - 0.5 dB`. Support Spinorama-aware hybrid targets above $f_S$ when a speaker model is selected, and ORCA-style adaptive LF roll-off tracking.

### 2.5 Parametric EQ (IIR Biquad) Fitting
- Exact RBJ Audio EQ Cookbook formulas evaluated in **`f64`** via cancellation-safe $u = \sin^2(\pi f/f_s)$ identity.
- Optimize in **log-frequency / log-Q space** $(\ln f_i, G_i, \ln Q_i)$ with Huber loss ($\delta = 1.5\text{ dB}$) and asymmetric null mask.
- **Default (unlimited bands — PipeWire/CamillaDSP/EqAPO):** Greedy peak-pick + joint SLSQP / bounded LM (`5–30 ms`), $N \le 20\text{–}30$, $Q \le 6$ above $f_S$.
- **Constrained hardware (e.g. 10-band WiiM/miniDSP):** L-SHADE Differential Evolution (seeded with Greedy+SLSQP, fixed RNG seed) + grid-snap polish pass.

### 2.6 Mixed-Phase FIR Synthesis & Phase 2/3 `Clarabel.rs` Minimax Upgrade
1. Kirkeby-regularized minimum-phase inverse $C_{\min}(f)$ honoring $G_{\max,\text{boost}}(f)$ and subsonic protection below speaker $-6\text{ dB}$ roll-off.
2. Excess-phase inverse $c_{\text{ex}}[n] = h_{\text{ex,win}}[-n]$ gated by $R(f)$ and low-passed above $f_{\text{ep,max}}$ (default `1–2 kHz`).
3. **Asymmetric peak placement:** Put main peak at $n_p \approx 25\text{–}50\text{ ms}$ (or `0` for zero-latency min-phase) — never blindly at $N_{\text{taps}}/2$.
4. **Pre-ringing gate:** Cap pre-peak energy arriving earlier than $n_p - 3\text{ ms}$ below **`-30 dB`** (re-verify magnitude within `±0.3 dB` afterward).
5. Gentle Blackman-Harris tail fade + unity/preamp normalization.
6. **Default tap lengths:**

| Sample Rate | Low-Latency | Balanced | Full-Res DRC (Default) |
| :--- | :--- | :--- | :--- |
| **44.1 kHz** | `16,384` (372 ms) | `32,768` (743 ms) | **`65,536`** (1.49 s, 0.67 Hz) |
| **48 kHz** | `16,384` (341 ms) | `32,768` (683 ms) | **`65,536`** (1.37 s, 0.73 Hz) |
| **96 kHz** | `32,768` (341 ms) | `65,536` (683 ms) | **`131,072`** (1.37 s, 0.73 Hz) |

- **Phase 2/3 Upgrade — `Clarabel.rs` Minimax SOCP, Water-Filling & Fink MIMO Continuum:**
  - **Excursion-Aware Shannon Water-Filling:** Pre-compute per-bin boost budget $P_i^* = (\mu w_i / c_i - \eta_i/|H_i|^2)_+$ with **$c_i \propto 1/f_i^4$** below speaker resonance $f_s$ so deep unrecoverable nulls naturally drop to `0 dB` boost without fragile notch heuristics.
  - **Perceptual Cochlear Excitation-Pattern Loss (ISO 532-2):** Evaluate fitting error on a uniform `0.25 Cam` grid after asymmetric **Glasberg-Moore RoEx** auditory filtering (3–4× peak vs. dip penalty).
  - **Fazenda (*JASA* 2015) Modal-Decay Stop Threshold:** Stop aggressive bass EQ once a mode's decay falls below Fazenda's music audibility curve (**`0.51 s @ 63 Hz → 0.12 s @ 250 Hz`**).
  - **Tightened Backward-Masking Pre-Ringing Envelope (Craven 2004):** Enforce $|w[n]| \le \alpha[n]$ inside `Clarabel.rs` (`-20 dB @ -1 ms`, `-40 dB @ -3 ms`, **`≤ -60 dB` beyond `-10 ms`**) rather than only a flat `-30 dB` cap.
  - **Fink Time-Reversal ↔ MMSE Regularized MIMO Continuum:** $\mathbf{W}_{\text{MMSE}}(\omega) = (\mathbf{H}^H\mathbf{W}_s\mathbf{H} + \boldsymbol{\Gamma}(\omega))^{-1}\mathbf{H}^H\mathbf{W}_s$ using diagonal $\boldsymbol{\Gamma}(\omega)$ to protect small main woofers below 60 Hz while subs damp room modes (`20–150 Hz` "Mini-ART").
- **Pareto Frontier Preference Scrubber (`Clarabel.rs` $\epsilon$-constraint + `moors`/`nsga_rs` NSGA-II):**
  Precompute ~21 Pareto-optimal solutions balancing *Flatness ↔ Headroom/Dynamics ↔ Wide Sofa Uniformity ↔ Pre-Ringing*; auto-select the **Pareto Knee** default and crossfade clicklessly (`< 20 ms`, LUFS-matched) as the user scrubs one slider.
- **Mastering Punch Guard, Dynamic Loudness & Blind ABX (`sdroege/ebur128`, MIT):**
  - **Transient Punch Guard (TPI):** Convolve standardized transient probe through DRC vs. bypass; warn if **`ΔCrestFactor` or `ΔPSR` drops `> 0.5 dB`**.
  - **ISO 226:2023 Real-Time Dynamic Loudness:** One-time mic SPL calibration drives smooth $\Delta G_{\text{loud}}(f; L_{\text{play}})$ during quiet late-night listening.
  - **Built-in `±0.1 LUFS` Blind ABX Tester:** Exact binomial $p$-value + **Wald's SPRT** early stopping without peeking bias.
- **Additional Frontier Modules** (see [06-bioacoustics-halls-arrays-haptics.md](../research/06-bioacoustics-halls-arrays-haptics.md)):
  - **Wrap-Free All-Pass Crossover & Door Cavity Phase Solver:** 1st/2nd-order RBJ APFs optimized via circular cosine loss across $[0.5 f_c, 2 f_c]$ without shifting broadband stereo imaging delays; **3 Seat-Weighting Regimes** (`1-Seat`, `2-Seat Front Pair`, `Whole Room / Cabin`).
  - **Pinna Elevation DRC Guard (Baumgartner 2014):** Bounds positive spectral gradient $|\Delta G_{\text{DRC}}(z)|$ above `4 kHz` so sharp EQ notches never shift phantom vocal height.
  - **Virtual Bass Synthesis (`virtual_bass.rs`):** Optional LR4 excursion HPF + Envelope-Normalized Chebyshev NLD (RT) / ISO 226 Phase-Vocoder VBS for small bookshelf speakers ($f_c \ge 50\text{ Hz}$).
  - **Android `CLOCK_BOOTTIME` Tactile Shaker Sync (`tactile_sync.rs`):** Locks `AAudio` + `400 Hz` IMU to align couch bass shakers to PSS `~5–7 ms` with `15 Hz` HPF / `45 Hz` LPF and resonance notch PEQ.

## 3. Numerical Precision & Real-Time Budget

- All biquad design, cepstrum, FDW, and solver math in **`f64`**. Export `.wav` FIR as 32-bit float (or 24-bit PCM); execute long FIRs via non-uniform partitioned FFT convolution outside UI thread.

## 4. Safety & Validity Guardrails

- Guarantee zero `NaN`/`Inf`, stable poles inside unit circle, mandatory preamp headroom offset, and zero unguarded boosts inside NMP nulls or below speaker roll-off.

## 5. Golden Fixture & Verification Plan

- Reference model: `dsp-ref/drc_solver.py` → fixtures in `tests/fixtures/drc/`.
- **Cepstral MP round-trip:** Synthetic mixed-phase RIR with zero at $z = 1.05 e^{\pm j\omega_0}$; verify $|H_{\min}| = |H|$ within **`< 1e-4 dB`**, NMP detector flags $\omega_0$, and PEQ/FIR boosts **`≤ 0.5 dB`** at $\omega_0$.
- **Pre-ringing gate:** Verify zero pre-echo **`> -30 dB`** earlier than $n_p - 3\text{ ms}$ (and **`≤ -60 dB`** beyond `n_p - 10 ms` in `Clarabel.rs` mode) with $\max|C(e^{j\omega})| \le 1.0$.
- **Biquad stability test:** Verify exported RBJ biquads match analytical magnitude within **`±0.02 dB`** at `20 Hz` / `96 kHz`.
- **Transient Punch & ABX test:** Verify TPI flags a deliberately ringing test filter (`ΔPSR > 0.5 dB`), and `ebur128` ABX loudness matching holds within **`±0.1 LUFS`**.
