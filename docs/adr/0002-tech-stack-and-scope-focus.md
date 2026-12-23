# ADR-0002: Tech Stack & Phase 0–2 Scope Focus

- **Status:** Accepted
- **Date:** 2026-12-23
- **Decision Makers:** User, Agy

## Context

The project encompasses four major pillars (guided loudspeaker placement, room measurement, digital room correction, and vintage Hi-Fi amplifier diagnostics). Building everything at once dilutes focus, and we need a cross-platform architecture (Linux, Windows, Android) with real-time audio safety, permissive licensing, and fast mathematical iteration.

## Options Considered

1. **Python `dsp-ref/` lab → Pure-Rust core + local `axum` Web/PWA → Tauri v2** (MIT/Apache-2.0 friendly, zero GC pauses, native mobile/desktop/headless RPi story).
2. **Rust core + Flutter (`flutter_rust_bridge`)** (strong 120 fps mobile UI, but dual Dart/Rust stack and weaker headless RPi/web sharing).
3. **C++ / Qt 6 QML** (copyleft licensing traps across JUCE/KFR/FFTW/QtCharts and heavier Android NDK builds).

## Decision

1. **Approved Phase 0–2 Scope Focus:** Focus first on **Loudspeaker Placement, Room Measurement, and DRC Solver**. Defer specific vintage hardware workbench features (including the Luxman L-3 dossier at [docs/hardware/luxman-l3-profile.md](../hardware/luxman-l3-profile.md)) to a later phase, preserving all research and profiles untouched.
2. **Approved Tech Stack (Option 1):**
   - **Math & Golden Lab (`dsp-ref/`):** Python (`pyfar`, `pyrato`, `scipy`, `numpy`, `pyroomacoustics`, `cvxpy`) to validate algorithms and emit committed golden test fixtures (`tests/fixtures/`).
   - **Core Engine (`dsp-core`, pure Rust, zero UI/IO deps):** `realfft`, `rustfft`, `rubato`, `biquad`, `ringbuf`, lightweight pure-Rust Cholesky GP for placement optimization, and `clarabel` (SOCP convex solver) for Phase 2/3 minimax multi-seat DRC.
   - **Audio I/O & Targets (`io-and-targets`, Rust):** `cpal`, `oboe-rs`, `pipewire-rs`, plus exporters/pushers (PipeWire, CamillaDSP WS, EasyEffects, Equalizer APO, Wavelet, Poweramp, WiiM HTTP, miniDSP, Roon).
   - **UI Rollout:** Phase 1 embeds an `axum` local HTTP/WebSocket PWA for instant LAN phone/desktop/RPi remote control; Phase 2 wraps the same UI + Rust core in **Tauri v2** for native Linux, Windows, and Android binaries (unlocking USB-C OTG UMIK-1 capture via `cpal`/`oboe`).

## Evidence / Math / Benchmarks

- `HEnquist/camilladsp`, `pierreaubert/autoeq`, `pierreaubert/sotf`, and `VilhoValittu/DecayCore` demonstrate that Rust handles real-time audio, FFT convolution, resampling, and RoomEQ optimization reliably across platforms.
- `oxfordcontrol/Clarabel.rs` provides a pure-Rust conic solver suitable for minimax multi-seat FIR design with hard headroom and pre-ringing constraints.

## Consequences

- **Positive:** Single core language across Linux/Windows/Android/RPi; clean permissive licensing path; rapid math prototyping in Python before porting to Rust.
- **Negative / Risks:** Initial Python-to-Rust parity work (mitigated by perceptual-tolerance golden fixture tests); WebView canvas performance needs care for 60–120 fps waterfalls.
