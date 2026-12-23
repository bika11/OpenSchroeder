# Spec 0001: Acoustic Measurement, Async Sync & "Lucky MMM" Capture

- **Status:** Draft
- **Date:** 2026-12-23
- **Related ADR(s):** [ADR-0001](../adr/0001-recursive-improvement-and-docs-os.md), [ADR-0002](../adr/0002-tech-stack-and-scope-focus.md), [ADR-0003](../adr/0003-rea-clean-room-teardown-policy.md)

## 1. Goal & Scope

Provide accurate, drift-compensated impulse response (IR) measurement and transient-proof Moving Microphone Method (MMM) capture across calibrated USB mics and everyday uncalibrated phone/laptop mics. Out of scope: electrical amp loopback diagnostics (deferred).

## 2. Mathematical / Algorithmic Specification

### 2.1 Novak-Synchronized Farina Exponential Sine Sweep (ESS)
Given start/stop frequencies $f_1, f_2$ [Hz] (overscanned outside analysis band, e.g. `10 Hz` to `0.96 * fs/2`), nominal duration $\tilde{T}$, sample rate $f_s$, peak amplitude $A_0 \le 0.707$ (`-3 dBFS`):
$$L = \frac{1}{f_1}\mathrm{round}\!\left(\frac{f_1 \tilde{T}}{\ln(f_2/f_1)}\right), \qquad T = L\ln\!\left(\frac{f_2}{f_1}\right)$$
$$x[n] = A_0 w_{\text{fade}}[n] \sin\!\Big(2\pi f_1 L(e^{t/L} - 1)\Big), \qquad t = n / f_s$$
- Half-Hann fades: $t_{\text{in}} \approx \max(10\text{ ms}, 2/f_1)$, $t_{\text{out}} \approx 5\text{ ms}$.
- Forward sweep has $|X(f)| \propto f^{-1/2}$ (`-3.01 dB/oct`). Exact inverse filter requires $|\tilde{X}(f)| \propto f^{+1/2}$ (`+3.01 dB/oct`), achieved in time domain by multiplying the time-reversed sweep by a **`-6.02 dB/oct`** decaying envelope $e^{-n/(L f_s)}$:
  $$z[n] = \frac{4 f_2}{A_0^2 L f_s^2}\,e^{-n/(L f_s)}\,x_{\text{unwin}}[N_x - 1 - n]$$
  *(Note: discrete convolution sums without `dt = 1/fs`, requiring `fs^2` in the denominator for `0.00 dB` loopback unity gain.)*
- Also support analytical frequency-domain inverse $\tilde{X}(f)$ (Novak 2015) and Kirkeby regularized inverse $X^*(f)/(|X(f)|^2 + \beta(f))$.
- **Harmonic Separation & Zero-Padding:** $k$-th harmonic IR arrives at $-L\ln(k)$ before $h_1$. Prevent 2nd-harmonic overlap with $T > \frac{T_{\text{tail},2}}{\ln 2}\ln(f_2/f_1)$ (default sweep **`5.5 s`**, high-SNR **`10.9 s`**). Post-tail silence $\ge \max(1.5\text{ s}, 1.5\cdot RT_{60} + t_{\text{io}})$. Zero-pad both $y$ and $z$ to `nextpow2(Ny + Nx - 1)` (or `nextpow2(Ny + ceil(L*fs*ln(Kmax)))`, $K_{\max}\ge 5$, for analytical $\tilde{X}$).

### 2.2 Asynchronous Clock-Drift Estimation & `rubato` Resampling
- **Primary (Dual Acoustic Timing Chirps):** Transmit `[pre-chirp] + [0.3 s guard] + [ESS] + [1.5 s tail] + [post-chirp]` with exact known transmit spacing $\Delta N_{\text{tx}}$. Chirp: `10–20 ms` log sweep `5–18 kHz`.
- Locate peaks via matched filter / GCC-PHAT + 3-point parabolic (or 16× local sinc) sub-sample refinement:
  $$\hat{\rho} = \frac{f_{s,\text{rx}}}{f_{s,\text{tx}}} = \frac{\hat{n}_2 - \hat{n}_1}{\Delta N_{\text{tx}}}, \qquad \text{ppm} = (\hat{\rho}-1)\times 10^6$$
- **Fallback (Gamper's Method):** When chirps are absent, fit linear slope of cross-correlation lag vs. time across repeated sweeps/sub-blocks, or golden-section maximize deconvolved IR kurtosis over $\rho$.
- **Resampling (`rubato`):** Use windowed-sinc `SincFixedIn::<f64>` / `Async::<f64>` (**never** `FftFixedIn`), `resample_ratio = 1.0 / rho_hat`, `sinc_len = 256`, `f_cutoff = 0.95`, `oversampling_factor = 256`, `Cubic`, `BlackmanHarris2`. Always subtract `resampler.output_delay()` when setting `t = 0` and zero-pad input by `output_delay` leading/trailing samples.

### 2.3 "Lucky MMM" (Transient-Proof Moving Microphone Method)
- Process pink noise (or periodic 330 ms chirps) in overlapping STFT frames (`4096` samples @ `48 kHz`, 75% overlap).
- Gate each frame by **coherence $\gamma^2(f)$** and **spectral flux** — quarantine transient bursts automatically with a non-blocking UI notice (*"Ignored noise burst at 0:07"*).
- Aggregate valid frames using per-bin **Winsorized Sigma Clipping** (or Huber M-estimator) instead of arithmetic mean.
- Drive a Face-ID-style **radial capture ring** showing per-band SNR convergence (`20–100`, `100–500`, `500–20 kHz`) and optional IMU motion verification (preventing static single-null sampling).

### 2.4 5-Stage Corrupted-Capture Rejection
1. **Hard clipping:** Reject if $\max|y[n]| \ge 0.999$ or $\ge 3$ consecutive rail samples.
2. **Pre-deconv transient burst:** 20 ms STFT check for out-of-band energy $> 1.25 f(t_i)$ (excluding harmonic ridges), RMS spike $> +12\text{ dB}$, or high pre-sweep kurtosis.
3. **Buffer xrun / dropout:** Detect analytic phase/envelope discontinuities or broadband streaks between $h_2$ and $h_1$.
4. **SNR & Lundeby (1995) floor:** Reject broadband `SNR < 25 dB` (warn `< 35 dB`); mask bins where `SNR(f) < 15 dB`.
5. **Movement / clock glitch:** Reject `|drift| > 1500 ppm` or post-chirp correlation peak drop `> 6 dB` vs. pre-chirp.

### 2.5 Simultaneous Multi-Channel Sounding (MESM & Cyclic Perfect Sweep)
- **Reference Mode — MESM (Majdak et al., *JAES* 2007):** Play $K$ speakers/subs in a single staggered pass $x_{\text{MESM}}(t) = \sum_{k=1}^K x(t - t_k)$ where intra-group spacing satisfies $\tau_1 \ge T_{\text{IR}}$ and $(K-1)\tau_1 < L\ln 2 - T_{\text{HIR},2}$. Cuts multi-channel capture time 2–4× with zero inter-channel thermal/drift skew and intact Farina $H_2/H_3$ separation.
- **Live Placement Radar — Cyclic Perfect Sweep (CAZAC / Zadoff-Chu):** Periodic real-valued Perfect Sweep (`16,384` samples @ `48 kHz` ≈ `341 ms`) circularly shifted by $\Delta \ge L_{\text{IR}}$ gives **3 Hz** zero-crosstalk simultaneous L+R+Sub transfer-function updates while sliding speakers live. *(Reserve MESM for final DRC & rattle checks since periodic sweeps fold THD into the linear floor.)*

### 2.6 Zero-Hardware NVH BSR Rattle Detector & Lag-Offset Ranging
Runs automatically on every Farina ESS capture (Klippel & Seidel *AES* 2003 lineage):
- Apply time-varying tracking high-pass filter $f_{\text{HP}}(t) = 10\cdot f(t)$ (strips fundamental + normal 2nd–9th order THD) to yield residual $r(t)$.
- Flag impulsive buzz/rattle burst at excitation frequency $f_{\text{exc}} = f(t^*)$ whenever sliding **Crest Factor `> 12 dB`** and **Excess Kurtosis `> 6`**.
- **Farina Lag-Offset Ranging:** Speaker rub-and-buzz deconvolves to $\Delta\tau_{\text{rattle}} \approx 0\text{ ms}$; sympathetic room rattles (window glass, cabinet doors) add positive acoustic flight lag $\Delta\tau_{\text{rattle}} > 0$ defining a spatial ellipsoid ($\Delta d = c\Delta\tau_{\text{rattle}}$). Multi-mic captures triangulate the rattling object on the room map.
- **Optional Android MEMS Verification:** Rest phone (`100–400 Hz` accelerometer) on a suspect window/cabinet during `f_exc` playback to confirm accel-to-mic coherence $\gamma^2_{a,p}(f)$ (Operational TPA / ODS).

### 2.7 Exact Lundeby (1995), Bioacoustics & Mic Array Capture
See [06-bioacoustics-halls-arrays-haptics.md](../research/06-bioacoustics-halls-arrays-haptics.md) for full equations:
- **Exact Schroeder Backward Integration + Lundeby (1995) Truncation:** 6-step iterative crosspoint $t_c$ with exact discrete tail correction $C_{\text{disc}} = \frac{f_s \cdot 10^{L_{\text{fit}}(t_c)/10} \cdot T_{\text{late}}}{6\ln(10)}$ (avoiding the common `60*ln(10)` 10× typo). Outputs ISO 3382-1 metrics (`EDT, T20 [≥35 dB SNR], T30 [≥45 dB SNR], C50, C80, D50, Ts, BR, G_rel`).
- **CASA Modulation-Domain HVAC/Fridge Gate:** 2D Acoustic–Modulation STFT $\mathcal{Y}(\eta, k, m)$ strips stationary `f_m ≈ 0 Hz` compressor/fan noise from `Lucky MMM` and `music_tf`.
- **Dolphin–Bat Glint & Wall-Material Classifier:** SCAT notch inversion (`Δτ = 1/Δf_notch`, down to `0.05 ms`) + Mommertz reflection impedance $R(\theta,\omega), \zeta$ seeding `Modal EnKF` wall priors on Sweep #1.
- **Array DSP (when 2+ mics exist):** Pre-sweep DL-MVDR HVAC nulling, Ambisonic B-format (`ACN/SN3D`) $O(N)$ Pseudo-Intensity 3D rays & SIRR diffuseness $\psi(f,k)$, and 2-Mic DMA virtual Fig-8 (`d = 35–40 mm`, coincident cal) for direct ISO 3382-1 `LF80`.

## 3. Numerical Precision & Real-Time Budget

- Sweep synthesis, deconvolution, drift estimation, and `rubato` resampling run in **`f64`** off the audio callback thread.
- Real-time audio callback: `0` allocations, `0` locks, `0` file/network I/O, `0` logging (lock-free `ringbuf` only).

## 4. Safety & Validity Guardrails

- Browser `getUserMedia`: pass `echoCancellation: false, noiseSuppression: false, autoGainControl: false` and inspect `track.getSettings()`.
- Android capture: request `MediaRecorder.AudioSource.UNPROCESSED` (API 24+, fallback `VOICE_RECOGNITION`, never `MIC`).
- Guard outputs against `NaN`/`Inf` and cap test sweep level (`≤ -3 dBFS` default with gentle ramp-in).
- **Hearing-Aid Howling / Feedback Safety Interlock (van Waterschoot & Moonen, *Proc. IEEE* 2011):** Continuously evaluate `PAPR + PHPR + IMSD` on live mic input during sweeps/MMM; auto-mute output within **`< 30 ms`** if exponential narrowband feedback buildup is detected.

## 5. Golden Fixture & Verification Plan

- Reference model: `dsp-ref/measurement.py` → fixtures in `tests/fixtures/measurement/`.
- **ESS loopback + `+50 ppm` drift identity:** Magnitude within **`±0.05 dB`**, phase within **`±1°`** (`20 Hz–20 kHz`), drift recovered within **`±0.5 ppm`**.
- **Harmonic separation:** Inject $y = x + 0.05 x^2 + 0.02 x^3$; verify $h_2, h_3$ land at $-L\ln 2, -L\ln 3$ with zero leakage into $h_1[n\ge 0]$ and THD accurate within **`±0.2 dB`**.
- **Lucky MMM transient test:** Inject a `+20 dB` 50 ms impulse burst; verify stacked magnitude stays within **`±0.3 dB`** of clean reference.
- **MESM separation test:** 2-channel staggered ESS yields zero crosstalk leakage into linear IRs (`< -70 dB` floor) and intact $H_2/H_3$.
- **BSR rattle ranging test:** Inject synthetic `68 Hz`-triggered harmonic burst at `+18 ms` lag; verify detector flags `68 Hz ± 2 Hz` and estimates extra path length within **`±0.25 m`**.
- **Howling interlock test:** Inject synthetic exponential narrowband feedback tone; verify auto-mute triggers in **`< 30 ms`**.
