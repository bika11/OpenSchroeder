# Spec: <Module / Feature Name>

- **Status:** Draft | Approved | Implemented | Deprecated
- **Date:** YYYY-MM-DD
- **Related ADR(s):** *(e.g. ADR-0001)*

## 1. Goal & Scope

What problem does this module solve? What is explicitly *out of scope*?

## 2. Mathematical / Algorithmic Specification

- Continuous-time transfer function $H(s)$ or signal model
- Discretization method (e.g., bilinear transform with pre-warping, windowing, FFT frame size/hop)
- Difference equations, state ordering, or data flow
- Edge cases (silence, DC, Nyquist, clipping, uncalibrated mic, clock drift)

## 3. Numerical Precision & Real-Time Budget

- Internal accumulator/state precision (e.g., `f64` states, `f32` I/O boundaries)
- Real-time thread rules (allocations: `0`, locks: `0`, I/O: `0`)
- Latency & CPU target (e.g., `< 20%` of callback deadline at 48 kHz / 128 samples = `< 0.53 ms`)

## 4. Safety & Validity Guardrails

- Numerical guards (NaN/Inf/denormal handling, max boost/attenuation limits)
- Acoustic guards (Schroeder cutoff, null protection, OS voice-DSP check)
- Electrical safety guards (if applicable: dummy load, attenuator, soft-start, auto-mute)

## 5. Golden Fixture & Verification Plan

- Reference model path (e.g., `dsp-ref/<module>.py`)
- Committed fixtures in `tests/fixtures/` (impulses, ESS sweeps, tones, edge-case buffers)
- Acceptance tolerances (perceptual/signal metrics: SNR dB, magnitude dB, phase deg, cents error)
- Block-size invariance & continuity test criteria
