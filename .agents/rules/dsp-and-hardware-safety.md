---
description: Mandatory real-time DSP safety, acoustic measurement validity, and vintage amplifier electrical safety invariants.
---

# DSP & Hardware Safety Rule

## Real-Time Audio Safety
- **Zero blocking on the audio callback:** No heap allocations, no mutexes/locks, no file/network I/O, and no logging on real-time audio threads. Pass PCM via lock-free ring buffers.
- **Numerical safety:** Guard against `NaN`, `Inf`, and denormals; bound filter outputs and verify stability before applying coefficients live.

## Acoustic Measurement Validity
- **Disable OS voice DSP:** On browsers (`getUserMedia`) disable `echoCancellation`, `noiseSuppression`, and `autoGainControl`; on Android request `UNPROCESSED` (fallback `VOICE_RECOGNITION`, never `MIC`).
- **Handle async clock drift:** For wireless/unsynchronized mics, use acoustic timing chirps + resampling before impulse deconvolution, or drift-immune RTA/MMM averaging.
- **Protect headroom & speaker voicing:** Never blindly boost deep non-minimum-phase acoustic nulls. Above the Schroeder frequency, avoid flattening raw in-room curves without anechoic/directivity awareness.

## Vintage Amplifier Electrical Safety
- **No direct speaker-out to soundcard:** Electrical tests on speaker terminals MUST require a resistive dummy load (≥ 2× amp rated power), a voltage divider/clamp protection interface with DC blocking, and a chassis/BTL ground check (use isolation/differential inputs if floating or bridged).
- **Post-service power-up:** Always remind users to power up repaired vintage amps (like the Luxman L-3) on a **Dim Bulb Tester (DBT)** with no speakers attached first.
- **Software interlocks:** Electrical Bench Mode must include a preflight checklist, soft-start pilot tone (-30 dBFS), and instant auto-mute on clipping or DC spikes.
