# OpenSchroeder

> **Open-source (`MIT OR Apache-2.0`) room measurement, 3D Android room scanning, guided loudspeaker placement, and perceptual digital room correction (DRC)** — built to be the free, vendor-neutral golden standard across **Linux, Windows, and Android**.

## Quickstart (Try It Immediately — No Mic Needed!)

```bash
# 1. Run a full simulated living-room session (ESS + drift + barking dog + PI-BO + DRC + Sound Score)
cargo run --release -p openschroeder-cli -- virtual-demo

# 2. Run the 24-room Tier-1 synthetic benchmark scorecard
cargo run --release -p openschroeder-cli -- bench --suite tier1

# 3. Verify the Python-generated golden .orab bundle in Rust (SHA-256 + path safety)
cargo run --release -p openschroeder-cli -- bundle-verify tests/fixtures/sample_room.orab

# 4. Launch the interactive 3-Mode PWA (Magic Mode -> Guided Tune -> Pro Lab)
cargo run --release -p openschroeder-server -- --audio-backend virtual --port 8765
# Open http://127.0.0.1:8765 in your browser!
```

### Run All Verification Suites
```bash
python3 scripts/check_harness.py
cd dsp-ref && .venv/bin/pytest -v && cd ..
cargo test --workspace --release
bash scripts/pw_virtual_rig.sh
```

## What Makes OpenSchroeder Different

- **3-Minute Magic → Pro Lab:** Zero-jargon `0–100` Room Sound Score, Face-ID *Lucky MMM* capture ring (proven immune to barking dogs!), *#1 Free Physical Upgrade*, blind A/B taste wizard, and 1-click export to PipeWire, CamillaDSP, EasyEffects, Equalizer APO, Wavelet, Poweramp, miniDSP, and WiiM.
- **No-LiDAR Android 3D Room Scanner (Spec 0005):** ARCore `RAW_DEPTH_ONLY` + on-device LiteRT indoor material priors + pure-Rust watertight polygon closure + chirp speaker pinning.
- **18+ Industry Breakthrough Science:** Astrophotography *Lucky MMM*, Seismology *Sparse Spike X-Ray*, Automotive NVH *BSR Rattle Ranging*, Aerospace *`Clarabel.rs` Minimax SOCP* & *Pareto Scrubber*, 5G *MESM & Water-Filling*, Robotics *Helmholtz-GP*, Meteorology *Modal EnKF*, Adaptive Optics *Strehl/Zernike*, Bioacoustics *Bat/Dolphin/Owl/CASA*, Concert-Hall *Lundeby/Barron/Lokki*, Cabin *Pressure-Zone & APF*, Psychoacoustics *RoEx + Fazenda + ISO 226:2023*, **watertight QRD/Helmholtz/metamaterial CAD & STL generators**, and tactile haptics sync.
- **Open Ecosystem Standard:** Self-describing **`.orab`** bundles (AES69 SOFA 2.1 + glTF 2.0 + Spinorama), 24-room Tier-1 benchmark suite, and clean-room `MIT OR Apache-2.0` licensing.

## Documentation Map

- **[Master Roadmap (Phases 0–5)](docs/exec-plans/active/2026-12-23-placement-drc-roadmap.md)** · **[Architecture & Workspace](docs/ARCHITECTURE.md)**
- **Research Library (18+ Industries + Teardowns):** [01 Teardowns](docs/research/01-oss-and-commercial-teardown.md) · [02 Cross-Ind. I](docs/research/02-cross-industry-breakthroughs.md) · [03 Placement](docs/research/03-placement-physics-and-coaching.md) · [04 Android 3D](docs/research/04-android-3d-room-scanner.md) · [05 Cross-Ind. II](docs/research/05-cross-industry-frontier-vol2.md) · [06 Bio/Halls/Arrays/Haptics](docs/research/06-bioacoustics-halls-arrays-haptics.md)
- **Mathematical Specs:** [0001 Measurement & BSR](docs/specs/0001-measurement-and-lucky-capture.md) · [0002 Placement & Treatments](docs/specs/0002-placement-coach-and-room-sim.md) · [0003 Perceptual DRC & Pareto](docs/specs/0003-drc-solver-and-spatial-fusion.md) · [0004 Magic UX, Music & Vision](docs/specs/0004-zero-friction-ux-music-and-vision.md) · [0005 Android 3D Scanner](docs/specs/0005-android-3d-room-scanner.md) · [0006 `.orab` & Benchmarks](docs/specs/0006-open-ecosystem-orab-and-benchmarks.md) · [0007 Virtual Testbench](docs/specs/0007-virtual-acoustic-testbench.md)
- **ADRs:** [0001 Docs OS](docs/adr/0001-recursive-improvement-and-docs-os.md) · [0002 Tech Stack](docs/adr/0002-tech-stack-and-scope-focus.md) · [0003 REA Clean-Room](docs/adr/0003-rea-clean-room-teardown-policy.md) · [0004 Name & License](docs/adr/0004-project-identity-license-and-ecosystem.md)
- **Agent Harness:** [AGENTS.md](AGENTS.md) · [LEARNINGS.md](LEARNINGS.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [Deferred Luxman L-3 Profile](docs/hardware/luxman-l3-profile.md)
