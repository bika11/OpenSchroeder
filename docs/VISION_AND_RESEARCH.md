# Vision & Ecosystem Research Synthesis

> Compiled on 2026-12-23 from 5 parallel research tracks covering open-source & commercial room correction, single/multi-mic spatial acoustics, the Luxman L-3 vintage amplifier & diagnostics, cross-platform audio stacks, and self-improving engineering systems.

---

## 1. The Dream-Big Vision

Most audio tools force users to stitch together 4–6 clunky programs (REW → AutoEq/MSO/rePhase → CamillaDSP/Equalizer APO), treat DSP as a hammer for physical room problems, and ignore vintage analog gear. Our vision unifies **four pillars** into one **"Wizard-to-Workbench"** tool running across **Linux, Windows, and Android**:

1. **Physical-First Placement & Treatment Coach:** Fix speaker distance, toe-in, SBIR boundary nulls, and first-reflection points *before* applying a single dB of EQ.
2. **Single-Mic to Multi-Mic Spatial Acoustics:** Deliver genuine value immediately with an everyday smartphone mic, scale up to calibrated USB mics (UMIK-1/2, UMM-6), and unlock ad-hoc multi-phone 3D reflection mapping.
3. **Smart Room Correction & Universal DSP Deploy:** Generate safe, psychoacoustic-aware IIR/FIR filters and push them directly to PipeWire, CamillaDSP, EasyEffects, Equalizer APO, Wavelet, Poweramp, WiiM, miniDSP, or Roon — with loudness-matched blind A/B verification.
4. **Vintage Hi-Fi Amp & Speaker Diagnostic Workbench:** Use the same mic (and optional protected loopback bench) to triage, tune, and verify restoration progress on classic gear — starting with the **Luxman L-3**.

---

## 2. Ecosystem & Inspiration Map

### A. Open-Source DSP, Measurement & Room Correction

| Project | Location | Stack | Notable Capabilities & Takeaway |
| :--- | :--- | :--- | :--- |
| **CamillaDSP** | `https://github.com/HEnquist/camilladsp` | Rust | Cross-platform real-time IIR + partitioned FIR DSP daemon with live WebSocket API (`CamillaGUI`). Ideal Linux/RPi/headless backend. |
| **PipeWire `filter-chain`** | `https://pipewire.org` | C | Native Linux desktop convolver and biquad parametric EQ (reads Equalizer APO `.txt` directly). |
| **EasyEffects** | `https://github.com/wwmm/easyeffects` | C++ / GTK4 | Linux PipeWire GUI importing Equalizer APO `.txt` presets and `.wav` FIR impulse responses. |
| **Equalizer APO** | `https://sourceforge.net/projects/equalizerapo/` | C++ | De facto Windows system-wide IIR + FIR engine; `.txt` format is the universal PEQ lingua franca. |
| **JamesDSP** | `https://github.com/Audio4Linux/JamesDSPManager` | C++ / Qt | Android + Linux DSP engine supporting AutoEq, FIR convolver, `.vdc` biquads, and programmable EEL2 scripts. |
| **REW (Room EQ Wizard)** | `https://www.roomeqwizard.com` | Java (freeware) | Industry workhorse: Farina sweeps, RTA/MMM, waterfalls, RT60, excess phase, FDW, stepped-sine THD, impedance, local REST API. |
| **Open Sound Meter (OSM)** | `https://github.com/psmokotnin/osm` | C++ / Qt / QML | Open-source Smaart alternative: live dual-FFT transfer function, magnitude, phase, coherence. Companion: `https://github.com/psmokotnin/SubAlign`. |
| **AutoEq** | `https://github.com/jaakkopasanen/AutoEq` | Python | Huge headphone/IEM DB + SLSQP PEQ/FIR optimizer matching Harman/custom target curves. |
| **Impulcifer** | `https://github.com/jaakkopasanen/Impulcifer` | Python | Binaural Room Impulse Response (BRIR) virtualization of speaker rooms over headphones. |
| **DRC (Denis Sbragion)** | `https://drc-fir.sourceforge.net` | C++ | Pioneering FIR room correction: sliding FDW, homomorphic minimum/excess-phase separation, pre-echo truncation. |
| **DecayCore** *(fka CamillaFIR)* | `https://github.com/VilhoValittu/DecayCore` | Rust / Web UI | Modern local web-controlled phase-aware FIR room correction generator for CamillaDSP, Equalizer APO, and Roon. |
| **rePhase** | `https://rephase.org` | C++ (freeware) | Manual/imported linear-phase FIR & crossover phase linearization designer. |
| **Multi-Sub Optimizer (MSO)** | `https://github.com/andyc64/mso` | C++ (Windows) | Gold standard DIY multi-sub + mains optimizer (gains, delays, all-pass, PEQ across multiple seats). |
| **A1 Evo / Audyssey One** | `https://github.com/BRNKR/audyssey_one` | JS / Python / REW API | Automated AVR calibration using REW's API for superior phase/crossover alignment and target curves. |
| **ORCA** | `https://github.com/LukasB97/ORCA` | Python | Open Room Correction Algorithm: multi-position REW exports → level-aligned, null-safe GraphicEQ filters. |
| **PORC** | `https://github.com/greenm01/porc` | Python | Warped/parallel second-order fixed-pole filter correction (high bass resolution, low latency). |
| **roomfix** | `https://github.com/Akeksi/roomfix` | Python | Automated measurement, EQ, time alignment, and active crossovers for CamillaDSP / Equalizer APO. |
| **Spinorama & SotF** | `https://github.com/pierreaubert/spinorama` & `https://github.com/pierreaubert/sotf` | Python / Rust | CEA-2034 anechoic speaker DB + Olive Preference Score; pure-Rust desktop audio/RoomEQ suite (`pierreaubert/autoeq`). |
| **pyfar / pyrato / sofar** | `https://github.com/pyfar` | Python | Academic-grade acoustics & DSP framework: sweeps, deconvolution, IR start detection, $T_{60}$, EDC, SOFA HRTFs. |
| **PyRoomAcoustics** | `https://github.com/LCAV/pyroomacoustics` | Python / C++ | Fast 2D/3D Image Source Model (ISM) + ray-tracing, RIR simulation, DOA/SRP-PHAT, echo room-shape inference. |
| **Cavern (QuickEQ)** | `https://github.com/VoidXH/Cavern` | C# | Open-source spatial audio engine with built-in multi-point QuickEQ calibration and CamillaDSP/EQ APO export. |
| **ASH-Toolset** | `https://github.com/ShanonPearce/ASH-Toolset` | Python | Desktop app built on `pyfar` + `sounddevice` (useful reference architecture for Python lab stage). |

### B. Commercial & Pro Gold Standards (What Makes Them "Magical")

| Product | The Magic Worth Emulating |
| :--- | :--- |
| **Dirac Live + DLBC + ART** | Mixed-phase correction; co-optimized multi-sub bass control; **Active Room Treatment (ART)** uses a MIMO matrix so speakers/subs play anti-phase support signals to kill modal ringing (20–150 Hz). |
| **Trinnov Optimizer + WaveForming** | 4-capsule 3D tetrahedral mic locates speakers in 3D space for remapping and early-reflection deconvolution; **WaveForming** turns rear subs into active planar bass absorbers. |
| **Lyngdorf RoomPerfect** | Intimidation-free UX: one "Focus" measurement + scattered room captures until "Room Knowledge" hits 90%+, statistically separating constant speaker voicing from position-dependent room errors. |
| **Genelec GLM + GRADE Report** | Hardware-resident DSP + human-readable diagnostic report grading early reflections, bass decay, stereo symmetry, and concrete physical treatment/placement actions. |
| **Neumann MA 1** | Guided wizard aligning magnitude and linear phase down to low frequencies. |
| **Sonarworks SoundID Reference** | Approachable UX with live acoustic beep mic-triangulation, huge headphone DB, and translation presets. |
| **Audyssey MultEQ-X** | Per-channel correction frequency curtains, custom tilt curves, calibrated mic support. |
| **WiiM RoomFit & HouseCurve** | Phone-friendly simplicity: mobile mic or USB-C UMIK-1, sensible bass-focused defaults, instant Harman/B&K/Flat presets. |
| **Acourate / Audiolense** | Surgical audiophile FIR workstations for FDW, time-aligned active crossovers, and step-response optimization. |

### C. Major Gaps in Existing Tools
1. **The "REW Cliff":** Steep jargon barrier and 1990s UI overwhelm newcomers.
2. **Toolchain Fragmentation:** Juggling 4–6 separate tools with brittle file exports, sample-rate mismatches, and broken timing references.
3. **Ignoring Physical Fixes First:** Almost no open-source tool coaches speaker/sub placement or identifies exact wall bounce locations before applying EQ.
4. **The Over-Correction Trap:** Naive AutoEQ boosts deep acoustic nulls (killing headroom) or flattens curves above the Schroeder frequency (ruining speaker timbre).
5. **No Unified Validation / Hardware Health Loop:** Existing tools rarely catch clipping mics, wrong 0° vs. 90° `.cal` files, forgotten active EQ, or underlying amplifier/driver faults.

---

## 3. Acoustic Science & Core Guardrails

- **Farina ESS + Jean-Luc Ohl MMM Hybrid:**
  - *Exponential Sine Sweep (ESS)* (Angelo Farina, AES 2000) yields a high-SNR Room Impulse Response (RIR) **and** separates harmonic distortion ($H_2, H_3, H_4\dots$) as pre-arrival impulses before $t=0$. Required for phase, time alignment, waterfalls, early reflections, and driver rattle checks.
  - *Moving Microphone Method (MMM)* waves the mic slowly in a figure-8 cloud around the head zone over pink noise for 20–30 s — matches human spatial hearing, eliminates single-point comb filtering, and is immune to clock drift.
  - **Best synthesis:** ESS at key points for time/phase/decay/distortion; MMM or multi-point spatial averaging for tonal EQ target fitting.
- **Schroeder Frequency:** $f_s \approx 2000\sqrt{RT_{60}/V}$ (typically 150–300 Hz domestically). Below $f_s$, room modes dominate (cut peaks aggressively). Above $f_s$, ears separate direct sound from early reflections — blindly flattening raw in-room curves degrades timbre.
- **FDW & Psychoacoustic Smoothing:** Frequency Dependent Windowing keeps long cycle windows in bass (modal resolution) and tight windows in mids/treble (direct sound focus). Psychoacoustic smoothing weights audible peaks more than narrow dips.
- **Minimum-Phase vs. Excess-Phase Separation:** Cutting minimum-phase peaks fixes both magnitude *and* ringing. Deep non-minimum-phase boundary nulls **must not be boosted** — solve them with physical placement or multi-sub phase optimization.
- **Target Curves (Toole / Olive / Harman / B&K):** Neutral anechoic speakers naturally measure with a gentle downward in-room slope (~0.6–1.0 dB/octave) plus optional modest bass shelf (+2 to +6 dB below ~100 Hz).
- **Spinorama-Aware Hybrid Correction (The Holy Grail):** When the user selects a known speaker from Spinorama.org, correct *anechoic speaker flaws* above $f_s$ and *measured modal errors* below $f_s$. For unknown speakers, fall back to Lyngdorf-style spatial-variance separation.
- **IIR vs. FIR vs. Hybrid:** IIR biquads give zero-latency modal peak cuts and universal hardware compatibility (WiiM, miniDSP, PipeWire, Equalizer APO). Mixed-phase FIR adds phase linearization and driver alignment at the cost of latency, tap count, and pre-ringing care.

---

## 4. Single-Mic, Multi-Mic & Spatial Possibilities

### A. Mic-Invariant Measurements (Accurate Even on Uncalibrated Phones!)
Always disable OS voice DSP: Android `MediaRecorder.AudioSource.UNPROCESSED` (API 24+, fallback `VOICE_RECOGNITION`, never `MIC`) and inspect `AudioManager.getMicrophones()`. Browser `getUserMedia` must set `echoCancellation/noiseSuppression/autoGainControl: false`.

| Measurement | Why Static Mic Response $M(f)$ Cancels / Doesn't Matter | Actionable Hi-Fi Value |
| :--- | :--- | :--- |
| **IR Timing & TOA** | Depends on arrival peak/envelope, not flatness | Sub-ms L/R distance & subwoofer delay alignment |
| **Early Reflections & ETC** | Relative dB vs. direct sound in narrow time windows | Exact reflection delay ($\Delta t \rightarrow$ bounce path length) |
| **RT60 (T20/T30) & EDT** | Relative decay slope (dB/s) inside each octave band | Lively vs. dead room & bass overhang diagnosis |
| **L/R Symmetry ($H_L / H_R$)** | $M(f)$ cancels completely in ratio | Asymmetrical wall loading, toe-in mismatch, image pull |
| **SBIR Null & Mode Frequencies** | Narrowband notches/peaks stand out vs. smooth roll-off | Exact standing-wave Hz & boundary distance (cm) |
| **Polarity & Relative Phase** | Unmistakable in step/impulse polarity | Inverted speaker wiring & crossover/sub cancellations |
| **Harmonic Distortion / Rattles** | Farina ESS separates $H_2, H_3, H_4$ ahead of $H_1$ | Driver rub-and-buzz, buzzing shelves, vibrating decor |

### B. Creative Self-Calibration & Wireless Sync
- **Nearfield / Farfield Differential Isolation:** Dividing farfield by nearfield ($H_{\text{far}}/H_{\text{near}}$) cancels both mic and speaker curves in bass/mid-bass, isolating the pure room response.
- **Spinorama-Anchored Phone Calibration:** Compare a gated 1 m phone sweep to published Klippel NFS on-axis data to estimate $\hat{M}(f)$.
- **Borrow-a-UMIK Transfer Calibration:** One side-by-side sweep saves a permanent `.cal` file for any phone; optionally support community profiles keyed by `Build.MODEL` / `MicrophoneInfo`.
- **Wireless Phone Mic + Clock-Drift Sync:** Solve asynchronous oscillator skew (10–100 ppm) with start/end acoustic sync chirps + `rubato` resampling (see REW timing reference, `https://github.com/Shreyas-patil07/Sync-in-it`), Gamper's algorithm (`https://github.com/microsoft/Asynchronous_impulse_response_measurement`), or blind coherence SRO (`https://github.com/Dhwaani/CoherenceSquared`).
- **Live Acoustic Mic Triangulation (Sonarworks-style):** Alternating brief L/R localization chirps guide the user visually through a multi-point capture cloud.

### C. Guided Placement, Digital Twin & Ad-Hoc Multi-Phone Arrays
- **Live SBIR Coach:** Detects deep notches ($f_{\text{null}} = c / (4 d_{\text{wall}})$) and distinguishes movable speaker SBIR from room-locked modes, showing a live "Smoothness Score" while moving speakers (*"pull forward >120 cm or move <40 cm from front wall"*).
- **Automated Toe-In & Distance Optimizer:** Minimizes arrival delta $|\tau_L - \tau_R|$, L/R spectral mismatch, ETC asymmetry, and IACC error.
- **Reflection Ellipsoid → AR "Acoustic X-Ray":** With just 1 mic, each ETC spike at delay $\Delta t$ defines a 3D ellipsoid (foci = speaker & mic). Intersecting it with an ARCore Depth/Scene Semantics room mesh (or simple L×W×H box) highlights exact wall panel & rug coordinates directly on the phone camera feed.
- **Hybrid Acoustic Digital Twin:** Scan room via ARCore (or IMU + chirp fallback like `https://github.com/ERC-BPGC/echoslam_acoustics` / `https://github.com/aditano/pocket-slam`), run modal solver below $f_s$ and ISM (`pyroomacoustics`) above $f_s$, calibrate wall absorption against one real sweep, then virtually drag speakers/subs/panels before lifting heavy gear.
- **Ad-Hoc Multi-Phone Arrays:**
  - **2–4 phones** → **Spatial Decomposition Method (SDM)** (`https://github.com/facebookresearch/BinauralSDM`, `https://github.com/VictorSimonsson/simpleSDM`) for 3D reflection ray heatmaps showing *which wall/window* fired each echo.
  - **2 phones (~17 cm apart)** → Direct **binaural IACC** soundstage focus vs. Apparent Source Width measurement.
  - **Echo Geometry Reconstruction:** Dokmanić et al. (*PNAS* 2013, implemented in `pyroomacoustics`) reconstructs convex room geometry from echoes alone.
  - **Experimental single-phone multi-mic:** Probe `setChannelIndexMask(0xF)` + tap test for phones whose HAL exposes unmixed raw MEMS capsules.

---

## 5. Vintage Hi-Fi & Luxman L-3 Diagnostic Workbench

Full hardware specifics and alignment targets live in [docs/hardware/luxman-l3-profile.md](hardware/luxman-l3-profile.md). Inspired by **QuantAsylum QA403**, **REW**, **Multitone Loopback Analyzer (pkane)**, **ARTA**, and **Klippel/NTi PureSound**:

1. **Zero-Risk "5-Minute Amp & Speaker Health Check" (Acoustic-Only):**
   - **Hum Detective:** Auto-classifies 50/60 Hz (+ odd harmonics → ground loop / transformer pickup) vs. 100/120 Hz (2× mains → rectifier ripple / aging PSU filter caps) vs. broadband hiss/crackle (failing small-signal transistors).
   - **Volume Pot Tracking & DeoxIT Assistant:** Live L/R gain delta needle + crackle burst counter across the volume sweep (7–9 o'clock classic wear zone).
   - **Controls & Filter Sanity Check:** Toggle Luxman L-3 Subsonic (25 Hz, -6 dB/oct), High-Cut (7 kHz, -6 dB/oct), Loudness, and independent L/R NF Bass/Treble while watching live delta curves.
   - **Speaker Health:** Polarity chirp, **Rub-and-Buzz** tracking high-pass filter (H5–H20+ harmonics + crest factor), and nearfield L/R tweeter overlay to catch dried ferrofluid or drifted crossover caps.
2. **Protected Electrical Bench Mode (Optional Dummy Load + Attenuator Box):**
   - Stepped-sine THD & THD+N vs. frequency/power (low-level THD reveals Class-AB under-bias crossover distortion), 32-tone Multitone IMD, stereo crosstalk, **damping factor** ($Z_{\text{out}} = R_{\text{load}}(V_{\text{oc}} - V_{\text{load}})/V_{\text{load}}$, compare against L-3's ≥ 65 spec), and Phono **RIAA curve verification** (via hardware or software Inverse RIAA).
   - Enforced safety interlocks: preflight checklist, -30 dBFS soft-start pilot tone, instant auto-mute on clip/DC spike.
3. **Before/After Servicing Fingerprints & Maintenance Journal:**
   - Timestamped equipment snapshots (*Pre-Recap* → *Post-DeoxIT* → *Post-PB-1197 Recap & 50 mA Bias*) with exact Delta/Diff views and exportable HTML/PDF restoration certificates.

---

## 6. Phased "Dream Big" Roadmap

| Phase | Milestone | Hardware Needed |
| :--- | :--- | :--- |
| **Phase 0 — Lab & Foundations** | Docs/self-improvement OS (done), pick project name & stack, build Python `pyfar`/`scipy` reference DSP + committed golden fixtures (sweeps, IRs, hum FFTs). | None |
| **Phase 1 — Instant Day-1 Utility** | Wireless/local mic capture (with Android `UNPROCESSED` + browser DSP-off checks), chirp sync, mic-invariant **GRADE-style Health Report**, **5-Min Vintage Amp Triage (Luxman L-3 profile)**, **Live SBIR / Toe-In Coach**, MMM mode. | Any phone/laptop mic |
| **Phase 2 — Room Correction & Deploy** | `.cal` mic support (UMIK-1/2), self-calibration hacks, Schroeder/null-safe IIR PEQ solver, one-click export/push to CamillaDSP, PipeWire, Equalizer APO, EasyEffects, Wavelet, Poweramp, WiiM, miniDSP, Roon + loudness-matched blind A/B player. | USB mic or self-calibrated phone |
| **Phase 3 — Bench & Advanced DSP** | Protected Electrical Bench Mode (THD/Multitone/IMD/DF/RIAA + Before/After Restoration PDF), Spinorama-aware hybrid correction, mixed-phase FIR generation. | Optional dummy load + clamp box |
| **Phase 4 — Moonshot / Sci-Fi** | ARCore "Acoustic X-Ray" first-reflection panel overlay, calibrated Digital Twin simulator, ad-hoc multi-phone SDM 3D ray mapping, multi-sub MSO solver, experimental MIMO active bass decay control. | Android AR / 2–4 phones / multi-sub |
