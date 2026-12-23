# OpenSchroeder

> **Open-source (`MIT OR Apache-2.0`) room measurement, 3D Android room scanning, guided loudspeaker placement, and perceptual digital room correction (DRC)** — built to be the free, vendor-neutral golden standard across **Linux, Windows, and Android**.

*(Currently in brainstorming, research, and mathematical specification phase — no application source code yet.)*

## What Makes OpenSchroeder Different

- **3-Minute Magic → Pro Lab:** Snap a photo of your gear (100% offline OCR), play *any* song you love or run the gentle 15-second Velvet Scan, pick your taste via blind A/B taps, and hear the LUFS-matched difference — zero jargon unless you toggle Pro Lab.
- **No-LiDAR Android 3D Room Scanner:** Walk around with a standard Android phone (`RAW_DEPTH_ONLY` + on-device LiteRT indoor materials + pure-Rust watertight polygon mesh + chirp speaker pinning) to get live AR reflection targets, bass heatmaps, and ghost speaker footprints.
- **14-Industry Breakthrough Science:** Astrophotography *Lucky MMM*, Seismology *Sparse Spike X-Ray*, Automotive NVH *BSR Rattle Ranging*, Aerospace *`Clarabel.rs` Minimax SOCP* & *Pareto Scrubber*, 5G *MESM & Water-Filling*, Robotics *Helmholtz-GP*, Meteorology *Modal EnKF*, Adaptive Optics *Strehl/Zernike*, Psychoacoustics *RoEx + Fazenda + ISO 226:2023*, and **custom 3D-printable coiled-metamaterial / Helmholtz / QRD generators**.
- **Open Ecosystem Standard:** Self-describing **`.orab`** bundles (AES69 SOFA 2.1 + glTF 2.0 + Spinorama), public 3-tier benchmark suite, `PyO3` Python wheel, and WASM `AudioWorklet` demos.

## Start Here

- **[Master Roadmap (Phases 0–5)](docs/exec-plans/active/2026-12-23-placement-drc-roadmap.md)**
- **[Architecture & Workspace](docs/ARCHITECTURE.md)**
- **Research Library (18+ Industries + Teardowns):** [01 Teardowns](docs/research/01-oss-and-commercial-teardown.md) · [02 Cross-Ind. I](docs/research/02-cross-industry-breakthroughs.md) · [03 Placement](docs/research/03-placement-physics-and-coaching.md) · [04 Android 3D](docs/research/04-android-3d-room-scanner.md) · [05 Cross-Ind. II](docs/research/05-cross-industry-frontier-vol2.md) · [06 Bio/Halls/Arrays/Haptics](docs/research/06-bioacoustics-halls-arrays-haptics.md)
- **Mathematical Specs:** [0001 Measurement & BSR](docs/specs/0001-measurement-and-lucky-capture.md) · [0002 Placement & Treatments](docs/specs/0002-placement-coach-and-room-sim.md) · [0003 Perceptual DRC & Pareto](docs/specs/0003-drc-solver-and-spatial-fusion.md) · [0004 Magic UX, Music & Vision](docs/specs/0004-zero-friction-ux-music-and-vision.md) · [0005 Android 3D Scanner](docs/specs/0005-android-3d-room-scanner.md) · [0006 `.orab` & Benchmarks](docs/specs/0006-open-ecosystem-orab-and-benchmarks.md) · [0007 Virtual Testbench](docs/specs/0007-virtual-acoustic-testbench.md)
- **ADRs:** [0001 Docs OS](docs/adr/0001-recursive-improvement-and-docs-os.md) · [0002 Tech Stack](docs/adr/0002-tech-stack-and-scope-focus.md) · [0003 REA Clean-Room](docs/adr/0003-rea-clean-room-teardown-policy.md) · [0004 Name & License](docs/adr/0004-project-identity-license-and-ecosystem.md)
- **Agent Harness:** [AGENTS.md](AGENTS.md) · [LEARNINGS.md](LEARNINGS.md) · [Deferred Luxman L-3 Profile](docs/hardware/luxman-l3-profile.md)

## Verify Docs & Harness

```bash
python3 scripts/check_harness.py
```
