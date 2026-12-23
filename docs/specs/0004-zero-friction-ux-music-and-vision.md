# Spec 0004: Zero-Friction UX, Live Music Tuning & Offline "Snap Your Gear" Vision

- **Status:** Draft
- **Date:** 2026-12-23
- **Related ADR(s):** [ADR-0001](../adr/0001-recursive-improvement-and-docs-os.md), [ADR-0002](../adr/0002-tech-stack-and-scope-focus.md), [ADR-0004](../adr/0004-project-identity-license-and-ecosystem.md)

## 1. Goal & Scope

Take a complete beginner from cold app launch to dramatically better, LUFS-verified sound in **`< 180 seconds`** with **zero audio jargon**, while scaling seamlessly into *Guided Tune* and *Pro Lab* modes. Combines live music-program tuning, pleasant "Velvet Scan" physics sweeps, bundled musical listening checks, Bradley-Terry blind taste personalization, and privacy-first offline camera gear coaching.

## 2. Mathematical / Algorithmic Specification

### 2.1 Dual-Channel Transfer Function on ANY Song (`dsp-core::measurement::music_tf`)
- **Logarithmic / Multi-Time-Window (LTW/MTW)** bank across `24–48 PPO` (`20 Hz–20 kHz`), $T_w(f_k) = \mathrm{clamp}(N_c / f_k,\, 8\text{ ms},\, 1.0\text{ s})$.
- **Continuous GCC-PHAT delay tracking** on rolling 1 s buffer aligning reference $x[n]$ and mic $y[n]$ (plus async clock-drift ratio $\hat{\rho}$ for wireless phone mics).
- **Unbiased estimator + frequency-bucket coherence gating:**
  $$H_1(f_k) = \frac{G_{xy}(f_k)}{G_{xx}(f_k)}, \qquad \gamma_{xy}^2(f_k) = \frac{|G_{xy}(f_k)|^2}{G_{xx}(f_k)G_{yy}(f_k)}$$
  Accumulate frame $i$ into bin $f_k$ only if reference power is within `35 dB` of broadband RMS **and** $\gamma^2 \ge 0.75$ (magnitude) / `0.90` (phase). Weight by $\text{SNR} = \gamma^2/(1-\gamma^2)$ with Winsorized/Huber rejection.
- **Reference taps:** In-app player (100% universal), Linux PipeWire `.monitor`, Windows WASAPI loopback, Android API 29+ `AudioPlaybackCaptureConfiguration` (`USAGE_MEDIA`). Automatically fall back to Hybrid Velvet Scan when no electrical tap exists (vinyl/CD/DRM apps).
- **Stereo caveat:** Correlated L+R music measures accurate summed tonal balance & live placement smoothness, but cannot isolate L vs. R arrival times or single-speaker ETC spikes.

### 2.2 Hybrid "Velvet Scan" & 4 Bundled Musical Test Stems
- **Velvet Scan (~15–20 s):** `8 s` warm brown-tilted "Ocean Rain" pink noise (Lucky MMM cloud) + two soft-ramped (`-12 dBFS` → ~72 dB SPL) `3.5 s` Novak ESS sweeps (L then R) framed by gentle marimba cues.
- **4 Original Royalty-Free Stems (`15 s` each):**
  1. *The Walking Bass* (`41–165 Hz` 12-note upright bass staircase — exposes booming modes & vanished SBIR notes).
  2. *The Center Singer* (dry centered vocal — phantom focus Dot + wall chestiness ratio).
  3. *The Crisp Claps* (spaced claps/rimshots — audible flutter/coffee-table bounce).
  4. *The 3D Stage Arc* (LEDR-inspired vertical *Up* & rainbow *Over* pinna-cue shaker test — no mic required).

### 2.3 "Tune to Your Taste" Blind A/B Wizard (`dsp-core::preference::pbo`)
- 3D orthogonal target space $\boldsymbol{\theta} = (\theta_{\text{bass}} \in [-2, +7]\text{ dB @ 105 Hz},\; \theta_{\text{tilt}} \in [-1.4, -0.2]\text{ dB/oct},\; \theta_{\text{voice}} \in [-2, +2.5]\text{ dB @ 2.8 kHz})$, clamped by speaker `LFX`.
- **Bradley-Terry Preferential Bayesian Optimization (PBO):** $P(\boldsymbol{\theta}_A \succ \boldsymbol{\theta}_B) = \sigma((u(\boldsymbol{\theta}_A) - u(\boldsymbol{\theta}_B))/\tau)$, reusing `placement::bayes_opt` pure-Rust Cholesky GP centered on Harman/Olive prior (`+3.5 dB`, `-0.8 dB/oct`, `0 dB`).
- Equal-power `50 ms` crossfade, **`±0.2 LUFS` analytical K-weighted loudness matching**, `[Option A] / [Sound the Same] / [Option B]`. Converges in **6–8 taps (~40 s)**.

### 2.4 Offline-First 3-Tier "Snap Your Gear" Vision Architecture
- **Tier 0 (Always built-in, 0 camera):** Compressed `spinorama_index.json.zst` (~1 MB) fuzzy search + port/sub-plate visual guides.
- **Tier 1 (Default camera — 100% on-device):** Rust `ort` (or Android ML Kit) running INT8 **PP-OCRv4/v5** (~8 MB) + tiny knob/toggle detector (~4 MB). Reads speaker badges → links Spinorama CEA-2034 (`LFX`, `ERDI`, rear-port warning); locates sub/amp panel dials (`CROSSOVER`, `PHASE`, `GAIN`, `BASS`, `TREBLE`) and draws annotated arrows directly on the user's photo (*including Pure Analog zero-DSP knob nudges!*).
- **Tier 2 (Strictly opt-in, disabled by default):** Local LAN Ollama/`llama.cpp` VLM (`Qwen2.5-VL-3B`/`SmolVLM`) or BYOK cloud key for holistic room acoustic-trap detection (bare glass windows, coffee tables, speaker cubbies, corner loading).

### 2.5 3-Layer Progressive Disclosure & Jargon Dictionary
1. **Magic Mode (Default):** `0–100` Sound Score + 4 bars (*Bass / Vocals / Balance / Clarity*), Face-ID ring, **at most 1 physical quick win**, PBO taste check, LUFS-matched Before/After toggle. **Zero Hz/dB axes or jargon tokens.**
2. **Guided Tune:** Smooth 3-zone curve, 2D placement map, Bass/Tilt/Clarity handles, 1-click export cards.
3. **Pro Lab Mode:** Full `Spec 0001–0003` workbench (raw/FDW, phase, $\gamma^2$, ETC, Sparse Spike X-Ray, Strehl/Zernike, NMP mask, RBJ table, FIR/Clarabel controls, Spinorama overlay).

## 3. Numerical Precision & Real-Time Budget

- Dual-FFT LTW, PBO GP, and K-weighted LUFS math in **`f64`**; click-free `50 ms` crossfade in real-time callback (`0` allocs/locks/logs).
- Tier 1 OCR runs asynchronously off UI/audio threads (`< 1.5 s` per snapped photo on mid-range mobile CPU/NPU).

## 4. Safety & Validity Guardrails

- Zero mandatory cloud APIs or photo uploads. Explicit privacy warning if user enables Tier 2 BYOK cloud VLM.
- Mandatory LUFS loudness matching (`±0.2 LUFS`) on all A/B taste comparisons so volume never biases user choice.
- Mandatory pre-check for active OS enhancements (Windows Audio Enhancements, browser AEC/AGC, Android `UNPROCESSED`).

## 5. Golden Fixture & Verification Plan

- **Music TF fixture (`dsp-ref/music_tf.py`):** Convolve dynamic music + `-20 dB` noise + `+15 dB` clap bursts through synthetic RIR; coherence-gated LTW $H_1(f)$ must match true RIR within **`±1.0 dB`** across all excited bands (`SNR ≥ 15 dB`).
- **PBO convergence fixture:** 100 simulated noisy Bradley-Terry listeners must converge within **`±0.8 dB`** RMSE in **`≤ 8` comparisons**, every pair matched within **`±0.2 LUFS`**.
- **Offline OCR smoke tests:** Golden speaker badge, sub backplate, and amp front-panel photos verified `100%` offline.
- **3-Minute Magic DOM Lint:** Automated CI test checks Magic Mode screens render **`0` banned jargon tokens** (`Schroeder`, `SBIR`, `minimum-phase`, `FDW`, `cepstrum`, `NMP`, `ETC`) and complete walkthrough in **`< 180 s`**.
