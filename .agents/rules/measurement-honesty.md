---
description: Mandatory measurement honesty, explicit data provenance, and zero fabricated/pre-loaded demo data across all UI, API, and DSP outputs.
---

# Measurement Honesty & Provenance Rule

## Zero Fabricated or Pre-Loaded Demo Data
- **Never pre-load simulated data on startup:** The app must boot into a clean `"Not measured yet"` state. Simulated demo runs may only start when the user explicitly clicks a clearly labeled **Demo** button and must display a prominent `SIMULATED DEMO DATA` banner.
- **No silent fallbacks to modeled numbers:** Never fill unmeasured acoustics (`RT60`, `C50`/`C80`, BSR rattle, clock drift, NMP nulls, speaker moves, or subwoofer tips) with assumed textbook constants masquerading as real measurements.

## Explicit Provenance Labels
Every displayed number, curve, or recommendation must be clearly distinguished as one of:
- **`measured`:** Directly captured from real microphone audio (e.g., `measured_phone_mic`, `measured_laptop_sweep`).
- **`predicted`:** Mathematically projected from a measured baseline plus proposed EQ (`mag_db + eq_db`) — never labeled as the achieved room result until verified by a second mic pass.
- **`model_from_user_dims`:** Calculated from room/speaker geometry explicitly measured and saved by the user (`geometry_measured == true`).
- **`unmeasured`:** Return `None` / empty list in APIs and show `"Not measured yet"` plus concrete user steps to obtain the real measurement.
- **`simulated_demo`:** Synthetic virtual testbench output only, flagged with `is_simulated: true`.

## Gear & Post-EQ Verification
- **Respect real speaker limits:** Never generate subwoofer crossover/gain advice when `speaker_type != "subwoofer"`, and never try to boost sub-bass below a speaker's physical floor (e.g., `260 Hz` for laptop speakers).
- **Verify After EQ with a real pass:** Always offer a real post-EQ second measurement keeping the active filter enabled, and display `Before (Measured)` vs `After (Predicted)` vs `After (Verified Live)` separately.
- **Reject implausible sync locks:** On live hardware sweeps, reject implausible clock-drift estimates (`|drift_ppm| > 500` or weak chirp peaks) instead of resampling with bogus drift.
