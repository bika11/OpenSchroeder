# Spec 0006: Open Ecosystem — `.orab` Bundle, Benchmarks & Interop Traits

- **Status:** Draft
- **Date:** 2026-12-23
- **Related ADR(s):** [ADR-0001](../adr/0001-recursive-improvement-and-docs-os.md), [ADR-0002](../adr/0002-tech-stack-and-scope-focus.md), [ADR-0004](../adr/0004-project-identity-license-and-ecosystem.md)

## 1. Goal & Scope

Make **OpenSchroeder** the undisputed community and academic standard by defining: (1) an open, self-describing **`.orab` (Open Room Acoustics Bundle)** format wrapping international standards, (2) a reproducible **3-tier public benchmark suite** ("ImageNet for Room Acoustics"), and (3) clean **Rust extension traits + `PyO3` Python & `wasm32` WebAssembly bindings**.

## 2. Canonical Specifications

### 2.1 Open Room Acoustics Bundle (`.orab` — Standard ZIP)
Media type: `application/vnd.openschroeder.roombundle+zip`. Wraps open standards so every component opens independently in `pyfar`, `sofar`, Blender, REW, or Audacity:

```text
room_session.orab (standard ZIP)
├── manifest.json                 # SemVer schema, UUID, SHA-256 checksums, license
├── environment.json              # Temp (°C), RH (%), pressure (hPa), derived c0 (m/s), noise floor
├── geometry/
│   ├── room.glb                  # Standard glTF 2.0 3D mesh (meters, handedness/up-axis tagged)
│   └── materials.json            # Surface ID -> octave/1/3-oct α(f), scattering s(f)
├── setup/
│   ├── speakers.json             # 3D poses, toe-in, brand/model, Spinorama CTA-2034 URI/ID
│   └── microphones/              # Verbatim .cal files (0°/90°) + mic_metadata.json (drift ppm, SPL offset)
├── measurements/
│   ├── rir_spatial.sofa          # AES69-2022 SOFA 2.1 SingleRoomSRIR / MultiSpeakerBRIR
│   ├── lucky_mmm_frames.json     # Optional per-frame Lucky MMM quality/rejection log
│   └── fallback_wav/             # Optional 32-bit float WAV/FLAC mirrors for REW / CamillaDSP
├── solutions/
│   ├── placement_trace.json      # Move history, GP/EnKF state, GRADE/Strehl/MSV before & after
│   └── drc_correction.json       # Canonical PEQ biquads, preamp dB, delay, polarity, FIR refs
└── provenance/
    └── audit_log.json            # OpenSchroeder version, git SHA, solver params, deterministic RNG seed
```

### 2.2 3-Tier Public Room Acoustics Benchmark Suite
1. **Tier 1 — Synthetic Ground-Truth (CI-Deterministic, 24 rooms):** Canonical shoeboxes, cubic worst-case, narrow hallway, L-shaped open-plan, bay-window rooms with Spinorama CTA-2034 directivity & 6-boundary SBIR.
2. **Tier 2 — Curated Open Academic RIR Datasets (Automated fetch adapters):**
   - `MeshRIR` (dense 2D/3D grid → spatial generalization test)
   - `dEchorate` (movable panels + ground-truth echo timings → SBIR/reflection & calibration test)
   - `Arni` (130k+ RIRs across panel states → absorption & decay estimation test)
   - `BUT ReverbDB` & `OpenAIR` (real-world diversity & robustness)
3. **Tier 3 — Crowdsourced Real Living-Room Corpus ("Spinorama for Rooms"):** Opt-in anonymized `.orab` bundles (`CC0-1.0` / `CC-BY-4.0`) hosted versioned on Zenodo/HuggingFace with permanent DOIs.

**Standardized `benchmark_scorecard.json` Metrics:**
1. **MSV (Mean Spatial Variance, 20–200 Hz)** across held-out validation seats.
2. **Perceptual ERB/Cam Spectral Error** (split `< f_S` modal vs. `> f_S` broadband).
3. **PRER (Pre-Ringing Energy Ratio)** & backward-masking margin (`-50 ms` to `-0.5 ms`).
4. **Headroom Loss & Peak Boost** (global preamp dB, max narrowband boost, NMP null-boost penalty).
5. **Time-Domain / GRADE Score** (ISO 3382 $T_{20}/T_{30}$, EDT, $C_{50}/C_{80}$, Fazenda decay margin, early-reflection margin).
6. **Subjective Validation Gate:** Built-in ITU-R BS.1770 LUFS-matched **ABX / MUSHRA** protocol (`ebur128`, exact binomial $p$ + Wald SPRT).

### 2.3 Clean `dsp-core` Extensibility Traits & Cross-Language Bindings
`crates/dsp-core` stays **100% pure Rust, WASM-clean** (no UI, audio hardware, `pyo3`, or `wasm-bindgen` deps). Five narrow, `Send + Sync`-safe traits define all pluggable boundaries:
1. `MeasurementEngine` (`CaptureFrames -> MeasurementResult`)
2. `RoomModel` (`(RoomGeometry, AcousticMaterials, SpeakerPoses, MicGrid) -> PredictedTFs`)
3. `PlacementOptimizer` (`(RoomModel, MoveConstraints, History) -> NextMoveProposal`)
4. `DrcSolver` (`(SpatialMeasurementSet, TargetCurve, SolverConstraints) -> CanonicalCorrection`)
5. `ExportTarget` (`(&CanonicalCorrection, &TargetConfig) -> ExportArtifact`)

- **`crates/dsp-py` (`PyO3` + `maturin` + zero-copy `rust-numpy`):** Prebuilt wheels (`pip install openschroeder`) + `from_pyfar()` / `to_pyfar()` / `from_sofa()` helpers.
- **`crates/dsp-wasm` (`wasm-bindgen` + `simd128`):** Pre-allocated linear-memory pointers powering zero-GC `AudioWorklet` real-time LUFS-matched A/B demos directly in the browser.
- **External Research Plugin Escape Hatch:** `dsp-cli` invokes external MATLAB/Julia/Python solvers via JSON-RPC / WASI so academic prototypes compete on the official benchmark without writing Rust.

## 3. Numerical Precision & Real-Time Budget

- JSON schemas strictly validate units (meters, Hz, dB, ms, °C, hPa) and SHA-256 checksums.
- WASM `AudioWorklet` DSP ring buffers run zero-allocation inside pre-allocated linear memory.

## 4. Safety & Validity Guardrails

- Reject malformed `.orab` archives, path-traversal ZIP entries (`../`), mismatched SHA-256 hashes, or invalid SOFA dimensions.
- Strip PII / GPS / raw camera photos by default when exporting anonymized Tier-3 benchmark submissions.

## 5. Golden Fixture & Verification Plan

- Round-trip test: serialize `MeasurementResult + RoomMesh + CanonicalCorrection` → `.orab` → reload in Rust **and** `pyfar`/`sofar` Python → verify SHA-256 integrity, unit metadata, and IR SNR `> 120 dB`.
- Cross-target parity test: verify identical `DrcSolver` scorecard outputs across native Rust CLI, `dsp-py` wheel, and `dsp-wasm` build within `±1e-6 dB`.
- Benchmark determinism: re-running Tier 1 with fixed RNG seed reproduces identical `benchmark_scorecard.json`.
