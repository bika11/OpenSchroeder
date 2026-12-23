# Promoted Solutions Knowledge Base

Stores permanent, searchable write-ups of bugs, gotchas, and fixes promoted from [LEARNINGS.md](../../LEARNINGS.md) (at **Occurrence 2** or **`high` severity**).

Organize by category subdirectory as entries accumulate:

- `dsp-math/` — windowing, deconvolution, smoothing, phase, numerical precision
- `rt-safety/` — callback allocations, lock contention, xruns, denormals
- `hardware-safety/` — dummy loads, grounding, BTL traps, soundcard protection
- `acoustics/` — mic calibration, OS voice DSP quirks, clock drift, SBIR detection
- `build/` — Linux/Windows/Android packaging, NDK, Tauri/Cargo/Python issues
- `testing/` — golden fixtures, perceptual tolerances, hardware mocking
- `workflow/` — multi-agent coordination, tooling, release steps

> Remember: if a solution can be enforced mechanically by a test, linter, or script, **write the check** instead of relying on prose here.
