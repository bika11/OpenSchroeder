# Spec 0007: Virtual Acoustic Testbench & Headless PipeWire CI Rig

- **Status:** Draft
- **Date:** 2026-12-23
- **Related ADR(s):** [ADR-0001](../adr/0001-recursive-improvement-and-docs-os.md), [ADR-0002](../adr/0002-tech-stack-and-scope-focus.md), [ADR-0004](../adr/0004-project-identity-license-and-ecosystem.md)

## 1. Goal & Scope

Test **OpenSchroeder end-to-end on a developer laptop or headless CI runner** — real capture state machines, async clock drift, speaker distortion/rattles, ambient noise bursts, live speaker movement, howling interlock, DRC playback, PipeWire audio threads, and Web/PWA UI — **before** asking a human to plug in a physical microphone.

## 2. Two-Layer Architecture

### Layer A — In-Process `VirtualAudioBackend` (`crates/virtual-rig`)
Implements the same `io_and_targets::AudioBackend` trait used by `CpalBackend` / `PipeWireBackend` / `OboeBackend`, wrapping a shared deterministic **`AcousticPlant` (`f64`)**:
1. Optional closed-loop DRC convolver (post-EQ verification).
2. Virtual speaker: FIR coloration + memoryless Hammerstein $y = x + a_2 x^2 + a_3 x^3$ (`a2=0.05, a3=0.02`) + resonant BSR rattle burst (`10·f_exc` at $\Delta\tau = 0\text{ ms}$ or $+18\text{ ms}$).
3. Virtual room RIR (shoebox modal + ISM) with **50 ms equal-power crossfade** on `move_speaker(ch, pose)`.
4. Streaming async clock drift via `rubato::SincFixedIn::<f64>` (`+47 ppm` default, **never** linear interpolation) + optional xrun/dropout injector.
5. Seeded HVAC/pink ambient noise + injectable `50 ms, +20 dB` "barking dog" transient + configurable `feedback_gain` howling path.
6. Virtual microphone (flat UMIK-1 or uncalibrated phone roll-off) + ADC noise floor + hard rail clipping (`|y| ≥ 1.0`).

Two clock modes:
- **Accelerated Deterministic Mode** (~500–1000× RT) for fast, flake-free `cargo test`.
- **Paced Real-Time Mode** (`256` frames @ `48 kHz`, lock-free `ringbuf`) for `axum` WebSockets & Playwright E2E.

### Layer B — Isolated Headless PipeWire Loopback Sandbox
`scripts/pw_virtual_rig.sh` + `tests/pw-ci/pipewire-ci.conf` launches a **private** `dbus-run-session` PipeWire instance (`PIPEWIRE_RUNTIME_DIR=$(mktemp -d)`, `PIPEWIRE_CORE=openschroeder-ci`) locked to `48000 Hz / 256 quantum`, never touching the developer's desktop PipeWire session.
- Creates `VirtualDAC_Speakers` (`Audio/Sink`) and `VirtualADC_Mic` (`Audio/Source`) bridged via `libpipewire-module-filter-chain` convolver (zero-code smoke test) or full `vroomd` Room-in-the-Loop bridge.

## 3. Numerical Precision & Real-Time Budget

- `AcousticPlant` physics run in **`f64`**; audio callback boundary uses `f32` lock-free ring buffers.
- Production audio callbacks tested with **`assert_no_alloc`** (zero heap allocations, locks, I/O, or logging on RT threads).

## 4. Safety & Validity Guardrails

- Private PipeWire sandbox MUST use an isolated temporary `XDG_RUNTIME_DIR` and clean up child PIDs via shell `trap`.
- Test suite MUST verify the `< 30 ms` howling safety mute, `NaN`/`Inf` immunity, and hard clipping rejection.

## 5. Golden Fixture & Regression Gates

Runs against the **Tier-1 Synthetic 24-Room `.orab` Corpus** (`tests/fixtures/` + `tests/baselines/tier1_golden.json`):
- ESS loopback + `+47 ppm` drift: `±0.05 dB`, `±1°`, `±0.5 ppm`, THD `±0.2 dB`.
- Lucky MMM + `+20 dB` dog bark: `±0.3 dB` vs. clean ref.
- MESM crosstalk `< -70 dB`; BSR rattle `68 ± 2 Hz`, lag path `±0.25 m`.
- Howling interlock triggers `< 30 ms`.
- PI-BO converges within `≤ 1.0 dB` of optimum in `4–6` moves.
- Cross-stack parity: Rust `dsp-core` vs. Python `dsp-ref` within tight numerical bounds.
- Headless UI check: Magic Mode renders `0` banned jargon tokens and completes virtual API round-trip cleanly.
