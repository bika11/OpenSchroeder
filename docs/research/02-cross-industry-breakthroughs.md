# Cross-Industry Breakthroughs for Room Acoustics & DRC

> Date: 2026-12-23 · Brainstorming synthesis pulling proven algorithms, physics, and UX paradigms from six industries outside traditional Hi-Fi audio.

---

## 1. Seismology & Geophysics

- **Techniques & Repos (`Observed`):**
  - **Sparse Spike Deconvolution ($\ell_1$ / Basis Pursuit Denoising):** [`PyLops/pylops`](https://github.com/PyLops/pylops) + `PyProximal`, [`rgcostafs/PySSD`](https://github.com/rgcostafs/PySSD), [`drrelyea/spgl1`](https://github.com/drrelyea/spgl1).
  - **Reverse-Time Migration (RTM) & Full-Waveform Inversion (FWI):** [`devitocodes/devito`](https://github.com/devitocodes/devito), [`DIG-Kaust/devito-fwi`](https://github.com/DIG-Kaust/devito-fwi).
  - **Blind Multichannel Cross-Relation Deconvolution** (Xu et al., *IEEE TSP* 1995: $y_i * h_j = y_j * h_i$) & **Marchenko Redatuming** (Wapenaar et al.).
- **Audio Mapping:** Standard audio ETC plots smear overlapping early reflections because loudspeakers are band-limited and non-minimum-phase. Using the direct-sound window ($0$–$3\text{ ms}$) as the empirical speaker "wavelet" $w(t)$ and solving $\min_r \frac{1}{2}\|w * r - h\|_2^2 + \lambda\|r\|_1$ strips away speaker ringing to reveal crisp, signed reflector spikes. Below $f_S$ (~200–300 Hz), FWI can invert 4–6 mic captures into per-wall effective absorption/impedance.
- **Concrete Prototype — Sparse Reflection De-Smearing ("Acoustic X-Ray"):** Run FISTA/SPGL1 on the first $30\text{ ms}$ of a Farina RIR to classify the top 5 specular bounces (SBIR vs. side-wall vs. floor) with exact cm path-length deltas.

---

## 2. Radar, Sonar & Medical Ultrasound

- **Techniques & Papers (`Observed`):**
  - **Synthetic Aperture Sound-Field Scanning** (single moving mic + 6DoF pose): Verburg & Fernández-Grande (*JASA* 2018, 2025), Katzberg et al. (*JASA* 2017); Android **ARCore 6DoF VIO** eliminates pure-IMU drift to cm-level accuracy.
  - **Doppler-Tolerant Waveforms:** **Hyperbolic Frequency Modulation (HFM)** chirps — velocity shifts only arrival delay, preserving matched-filter peak SNR (unlike log/linear sweeps that smear under hand motion).
  - **Ultrasound Non-Linear Beamforming:** **Delay-Multiply-and-Sum (DMAS)** (Matrone et al., *IEEE TMI* 2015) + **Coherence Factor (CF / GCF)** suppresses diffuse reverberant clutter.
- **Audio Mapping:** Below ~1 kHz ($\lambda \ge 34\text{ cm}$), cm-accurate ARCore pose beats $\lambda/10$ spatial Nyquist! One moving phone/USB mic becomes a virtual 30–100-element beamforming array.
- **Concrete Prototype — Single-Mic Acoustic Camera:** Sweep a slow 1 m figure-8 on Android while playing short HFM chirps; log `(timestamp, audio_frame, ARCore_pose)` and run plane-wave compressive sensing + CF-DMAS below 800 Hz to map standing waves and reflection directions.

---

## 3. Robotics SLAM & Active Exploration

- **Techniques & Repos (`Observed`):**
  - **EchoSLAM / ELF-SLAM & Echo Room Shape:** Dokmanić et al. (*PNAS* 2013 — *"Can you hear the shape of a room?"*), Krekovic et al. (echoic loop closure).
  - **Helmholtz-Constrained Gaussian Processes (GPs):** [`d-caviedes/acoustic_gps`](https://github.com/d-caviedes/acoustic_gps) (Caviedes-Nozal et al., *JASA* 2021), [`IoSR-Surrey/sfr3`](https://github.com/IoSR-Surrey/sfr3) (Ueno et al., *IWAENC* 2018).
  - **Active Sensor Placement via Mutual Information:** Koyama et al. (*IEEE TSP* 2022; *JASA* 2026).
- **Audio Mapping:** Instead of forcing users to measure 9–17 arbitrary fixed grid spots, fit a Helmholtz-kernel GP to complex transfer functions $H(\mathbf{x}, f)$ after each capture and pick the next spot maximizing Mutual Information:
  $$\mathbf{x}_{k+1} = \arg\max_{\mathbf{x}} I(H_{\text{zone}};\, H(\mathbf{x}))$$
- **Concrete Prototype — Uncertainty-Driven "Active Room Mapper":** After every sweep, update the GP posterior in `< 50 ms`, display *"Modal map 84% confident — move mic to pulsing dot (40 cm left, 15 cm higher)"*, and stop automatically once variance settles (often 4–5 smart points instead of 9–17).

---

## 4. Astrophotography & Computational Photography

- **Techniques & Repos (`Observed`):**
  - **Acoustic Lucky Imaging (ALI):** Biesheuvel et al. (*J. Sound & Vibration* 2023) ranks short time windows by coherence and stacks only undistorted frames.
  - **Outlier-Rejected Frame Stacking:** **Siril** uses **Winsorized Sigma Clipping** and **Generalized ESD** tests to erase transient satellites/airplanes without skewing noise floors.
  - **Guided Spatial Capture UX:** **Apple Face ID / RoomPlan** radial completeness rings.
- **Audio Mapping:** Living rooms have refrigerators, barking dogs, HVAC, and traffic. Treating an MMM scan (hundreds of short overlapping STFT frames) as an astro stack quarantines transient bursts automatically — no restarting measurements!
- **Concrete Prototype — "Lucky MMM" + Radial Coverage Ring:**
  1. Overlapping `4096`-sample STFT frames @ 48 kHz (75% overlap).
  2. Live **Coherence ($\gamma^2$) + Spectral Flux gate** flashes amber & quarantines transient bursts (*"Ignored noise burst at 0:07"*).
  3. Final per-bin **Winsorized Sigma Clipping** stack.
  4. **Face-ID-style capture ring** filling per-band SNR convergence segments (20–100, 100–500, 500–20 kHz) and auto-completing when variance stabilizes.

---

## 5. Aerospace Control Theory & Convex Optimization

- **Techniques & Repos (`Observed`):**
  - **Convex FIR Design via SOCP/SDP:** Wu, Boyd & Vandenberghe (1996/1998); pure-Rust conic solver **[`oxfordcontrol/Clarabel.rs`](https://github.com/oxfordcontrol/Clarabel.rs)** (plus [`osqp/osqp-rust`](https://github.com/osqp/osqp-rust), [`cvxpy/cvxpy`](https://github.com/cvxpy/cvxpy) for Python lab).
  - **Robust Multi-Point & MIMO Control ($H_\infty$ / Minimax):** Brännmark & Ahlén (*IEEE TSP* 2009; *TASLP* 2013); **MINT** exact multi-speaker inversion (Miyoshi & Kaneda 1988).
- **Audio Mapping:** Standard $L_2$ EQ chases single-point nulls and hurts off-axis seats. Formulating DRC as a **Second-Order Cone Program (SOCP)** solves all constraints *globally and deterministically*:
  - **Minimax ($L_\infty$) across seats:** Minimize worst-case psychoacoustically weighted error across the entire sofa.
  - **Hard headroom constraint:** $|W(e^{j\omega})| \le G_{\max}(\omega)$ (explicit amp/excursion protection).
  - **Hard pre-ringing mask:** Bound acausal taps $|w[n]| \le \alpha[n]$ ($n < n_0$) below backward temporal masking thresholds.
  - **2×2 MIMO bass co-control (< 150 Hz):** L and R speakers collaborate to damp shared room modes with far less boost than independent L/R EQ.
- **Concrete Prototype — `Clarabel.rs` Constrained Minimax DRC Solver:** Prototype in `cvxpy + CLARABEL` (`dsp-ref/`), then embed natively in Rust `dsp-core`.

---

## 6. Game Engines, Architectural Lighting & Medical Imaging UX

- **Techniques & Repos (`Observed`):**
  - **Wave/Ray Surface Heatmaps:** Microsoft Project Acoustics, Valve Steam Audio, Treble Surface Receivers.
  - **Neural Sound-Field Extrapolation:** [`francesclluis/sound-field-neural-network`](https://github.com/francesclluis/sound-field-neural-network), [`facebookresearch/SceneAcousticEstimation`](https://github.com/facebookresearch/SceneAcousticEstimation), [`facebookresearch/AcousticRooms`](https://github.com/facebookresearch/AcousticRooms).
  - **Medical MRI Scrubber & AirTag Precision Finding:** Interactive frequency/time slice scrubbing; live directional "Hotter/Colder" target lock.
- **Concrete Prototypes:**
  - **Interactive "Modal Scrubber":** Drag a single `20–250 Hz` slider to watch real GP-reconstructed pressure hotspots breathe across a 2D floorplan — instantly explaining why moving the sofa 30 cm fixes a 54 Hz null.
  - **AirTag-Style Placement Radar:** Live 0–100 fitness dial with visual + audible/haptic lock tone while sliding a speaker.
  - **LUFS-Matched A/B Wiper:** ITU-R BS.1770 loudness-matched instant toggle + visual split-slider + simulated off-axis Seat 2 preview.

---

## Top 3 Highest-Leverage Prototypes (Impact / Effort Ratio)

1. **"Lucky MMM" + Coherence-Gated Coverage Ring** *(Astrophotography + Face ID UX)* — Zero exotic hardware, immediately beats REW/Dirac in real noisy living rooms.
2. **`Clarabel.rs` Constrained Minimax Multi-Seat DRC** *(Aerospace Convex Control)* — Pure-Rust SOCP with mathematical headroom, pre-ringing, and worst-case seat guarantees.
3. **Sparse Spike "Acoustic X-Ray" + Active GP Next-Best-Measurement** *(Geophysics + Robotics)* — Turns 4–5 smart captures into both a reflector/SBIR map and a continuous 2D modal heatmap.
