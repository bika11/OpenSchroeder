# OpenSchroeder — Architecture & Cross-Platform Stack

> Status: **Approved Architecture — Pre-Implementation** ([ADR-0002](adr/0002-tech-stack-and-scope-focus.md), [ADR-0003](adr/0003-rea-clean-room-teardown-policy.md), [ADR-0004](adr/0004-project-identity-license-and-ecosystem.md)). License: **`MIT OR Apache-2.0`**.

---

## 1. Core Design: Pure Rust Engine + Open Standards + Decoupled Targets

```text
┌──────────────────────────┐    ┌────────────────────────────────┐    ┌───────────────────────────┐
│  Capture & Sensing       │    │  crates/dsp-core (Pure Rust)   │    │  Export, Push & Audition  │
│  USB Mic / Phone / ARCore│ ─► │  measurement · room_mesh · drc │ ─► │  PipeWire · CamillaDSP ·  │
│  Music Loopback / Camera │    │  placement · preference · ux   │    │  EqAPO · Wavelet · WiiM   │
└──────────────────────────┘    └────────────────────────────────┘    └───────────────────────────┘
```

### Canonical Cargo Workspace Layout ([Spec 0006](specs/0006-open-ecosystem-orab-and-benchmarks.md))

```text
openschroeder/
├── dsp-ref/                        # Python math lab (pyfar, pyrato, MoSQITo, scipy, pyroomacoustics, cvxpy, pymoo)
├── tests/fixtures/                 # Deterministic golden fixtures (sweeps, RIRs, ARCore frames, OCR images)
├── crates/
│   ├── dsp-core/                   # Pure Rust, WASM-clean math & 5 traits (MeasurementEngine, RoomModel,
│   │                               #   PlacementOptimizer, DrcSolver, ExportTarget)
│   ├── bundle-io/                  # .orab ZIP + AES69 SOFA 2.1 + glTF 2.0 + Spinorama + SHA-256 validation
│   ├── io-and-targets/             # cpal / oboe-rs / pipewire-rs + loopback taps + universal target exporters
│   ├── dsp-py/                     # Thin PyO3 + maturin + zero-copy rust-numpy wheel
│   ├── dsp-wasm/                   # Thin wasm-bindgen + simd128 AudioWorklet browser demo
│   ├── dsp-cli/                    # Headless CLI, benchmark runner & JSON-RPC/WASI plugin host
│   └── app-server/                 # Embedded axum PWA (Phase 1) + Tauri v2 shell (Phase 3)
└── plugins/
    └── tauri-plugin-room-scanner/  # Android ARCore RAW_DEPTH_ONLY + LiteRT seg + zero-copy JNI + Corner-Tap
```

### Core `dsp-core` Module Map
- **`measurement/`** — Novak ESS, dual-chirp drift sync (`rubato`), **MESM** & **Cyclic Perfect Sweep**, 5-stage rejection, **Lucky MMM**, **BSR Rattle Lag Ranging**, howling interlock, LTW **Any-Song Music TF** ([Spec 0001](specs/0001-measurement-and-lucky-capture.md), [Spec 0004](specs/0004-zero-friction-ux-music-and-vision.md)).
- **`room_mesh/`** — `5 cm` sparse TSDF → Manhattan/Atlanta RANSAC → 2.5D cell-complex watertight closure (`clipper2`/`i_triangle`) → `parry3d` BVH + `spade` 15 cm FEM + inverse chirp speaker trilateration ([Spec 0005](specs/0005-android-3d-room-scanner.md)).
- **`placement/`** — Dual-band room sim, GRADE + Strehl/Zernike + Virtual BRIR (`IACC`), **Modal EnKF** + Kennedy–O'Hagan Residual GP, 4–6 Move PI-BO, Reciprocity Sub Crawl, L1 topology heatmap, physical treatment CAD/STL generator ([Spec 0002](specs/0002-placement-coach-and-room-sim.md)).
- **`drc/`** — Spatial fusion, RoomPerfect Global bound + Room Knowledge %, FDW, cepstral MP/EP split, 3-signal NMP mask, **RoEx excitation loss**, **Fazenda decay stop**, **water-filling headroom**, RBJ PEQ, mixed-phase FIR, **`Clarabel.rs` minimax SOCP**, **Fink Time-Reversal ↔ MMSE MIMO**, **Pareto Scrubber**, **Transient Punch Guard**, **ISO 226:2023 Dynamic Loudness** ([Spec 0003](specs/0003-drc-solver-and-spatial-fusion.md)).
- **`preference/` & `ux/`** — Bradley-Terry PBO Taste Wizard, `0–100` Sound Score + Jargon Translation Dictionary, Pure Analog knob solver, `ebur128` `±0.1 LUFS` ABX + Wald SPRT ([Spec 0004](specs/0004-zero-friction-ux-music-and-vision.md)).
- **`convolver/`** — Real-time `f64` biquads + non-uniform partitioned FFT convolution (`realfft`/`rustfft`, lock-free `ringbuf`).

### Universal Clean-Room Boundary ([ADR-0003](adr/0003-rea-clean-room-teardown-policy.md), [ADR-0004](adr/0004-project-identity-license-and-ecosystem.md))
Zero GPLv2/GPLv3/AGPL/FRAND dependencies inside `OpenSchroeder`. Prior-art repos are studied strictly via REA clean-room specs.

---

## 2. Universal Output Targets

| Platform / Target | Format / Protocol | Notes |
| :--- | :--- | :--- |
| **Linux — PipeWire / EasyEffects** | Equalizer APO `.txt` + `.wav` FIR | Direct native import |
| **Linux / RPi / Windows — CamillaDSP** | YAML + `.wav` FIR + **WebSocket API** | Live push & A/B toggle (moOde, Volumio FusionDSP) |
| **Windows — Equalizer APO** | Included `.txt` | Hot-reloads on save |
| **Android — Wavelet / JamesDSP / Poweramp / UAPP** | `GraphicEQ`, `.vdc`/`.wav`, `.json`, table | System-wide or bit-perfect USB DAC |
| **In-App Audition Player** | Real-time `dsp-core` bypass | `±0.1 LUFS` blind ABX + Pareto crossfade |
| **WiiM / miniDSP / Roon / Daphile** | HTTP PEQ API / biquad `.txt` / `.wav` zip | Daphile BruteFIR is FIR-only |

---

## 3. Deferred Phase 5 Extension — Vintage Hi-Fi Diagnostics

Amplifier loopback/acoustic servicing (e.g., **Luxman L-3** Pre-DAC vs. Tape Monitor hardware A/B bypass, Hum Detective, DeoxIT pot-tracking assistant, protected electrical bench mode) stays preserved in [docs/hardware/luxman-l3-profile.md](hardware/luxman-l3-profile.md) and resumes after core placement, measurement, and DRC ship.
