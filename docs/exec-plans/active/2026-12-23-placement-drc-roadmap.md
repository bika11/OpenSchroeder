# OpenSchroeder Master Roadmap (Phases 0–5)

- **Status:** Phases 0–2 + Virtual Rig + Local PWA **IMPLEMENTED & VERIFIED** · Phases 3b–5 Planned
- **Date:** 2026-12-23
- **Governing ADRs:** [ADR-0001](../../adr/0001-recursive-improvement-and-docs-os.md), [ADR-0002](../../adr/0002-tech-stack-and-scope-focus.md), [ADR-0003](../../adr/0003-rea-clean-room-teardown-policy.md), [ADR-0004](../../adr/0004-project-identity-license-and-ecosystem.md)

> Goal: Ship **every breakthrough** documented across our 7 specs as the open-source (`MIT OR Apache-2.0`) golden standard in room acoustics.

## Phase 0 — Math Lab, `.orab` Schema & Golden Fixtures (`dsp-ref/`)
- [x] Select `OpenSchroeder` name (collision-verified), add `LICENSE-MIT`, official `LICENSE-APACHE`, `CITATION.cff`, `CONTRIBUTING.md`, CI workflow, and publish `https://github.com/bika11/OpenSchroeder`.
- [x] Stand up `dsp-ref/` (`numpy`, `scipy`, `soundfile`, `pyroomacoustics`, `pyfar`, `sofar`, `cvxpy`, `clarabel`, `pytest`).
- [x] Implement `float64` reference models & 43/43 passing pytest tests (`measurement.py`, `placement.py`, `drc.py`, `orab.py`).
- [x] Generate & commit deterministic golden fixtures (`tests/fixtures/` + `tests/baselines/tier1_golden.json`, 24 Tier-1 rooms, `sample_room.orab`).

## Phase 1 — Pure-Rust Core, Virtual Rig, CLI & `axum` PWA
- [x] Bootstrap Cargo workspace (`dsp-core`, `bundle-io`, `virtual-rig`, `io-and-targets`, `dsp-cli`, `app-server`).
- [x] Ship Novak ESS, dual-chirp drift sync (`rubato`), **MESM**, 5-stage rejection, **Lucky MMM**, **BSR Rattle Lag Ranging**, `< 30 ms` howling interlock, exact Lundeby (1995) ISO 3382-1, LTW `music_tf`, and 2-mic DMA `LF80` ([Spec 0001](../../specs/0001-measurement-and-lucky-capture.md)).
- [x] Ship Dual-Band Room Sim + cabin pressure zone, **GRADE + Barron + Lokki + Strehl**, **FISTA Sparse Spike**, **Modal EnKF**, **4–6 Move Residual GP PI-BO**, **Reciprocity Sub Crawl**, and Miki/Helmholtz/MLV/QRD/Coiled-Metamaterial calculators + watertight **ASCII STL & OpenSCAD** exporters ([Spec 0002](../../specs/0002-placement-coach-and-room-sim.md)).
- [x] Ship `virtual-rig` (`AcousticPlant` + `rubato` drift + barking dog + BSR rattle + 24 Tier-1 rooms) + isolated headless **PipeWire sandbox** (`scripts/pw_virtual_rig.sh`) ([Spec 0007](../../specs/0007-virtual-acoustic-testbench.md)).
- [x] Ship embedded **`axum` HTTP/WebSocket PWA** (`Magic Mode` [0 jargon!], `Guided Tune`, `Pro Lab`) with Face-ID capture ring, Bass Modal Scrubber, Pareto Scrubber, Taste Wizard, and STL/SCAD downloads.

## Phase 2 — Perceptual DRC Solver, Pareto Scrubber & Universal Deploy
- [x] Spatial fusion, RoomPerfect Global bound + **Room Knowledge %**, FDW, cepstral MP/EP split, 3-signal NMP null detector, **Fazenda decay stop**, **RoEx cochlear excitation loss**, and **Shannon excursion water-filling** ([Spec 0003](../../specs/0003-drc-solver-and-spatial-fusion.md)).
- [x] RBJ biquad optimizer + wrap-free **All-Pass crossover solver**, 6-stage mixed-phase FIR, **`Clarabel.rs` minimax SOCP**, **Pareto Knee Scrubber**, **Transient Punch Guard**, **Virtual Bass Chebyshev NLD**, **ISO 226:2023 Dynamic Loudness**, and **Bradley-Terry PBO + `ebur128` ABX/Wald SPRT**.
- [x] Ship 8 universal exporters (EqAPO, PipeWire, EasyEffects, CamillaDSP YAML, Wavelet, Poweramp, miniDSP, WiiM) + `.orab` SHA-256 reader/writer verified cross-language with Python!
- [ ] Live hardware UMIK-1 / real-room measurement validation & feedback-loop tuning.

## Phase 3 — Native Tauri v2, Android 3D Room Scanner & Offline Vision
- [ ] Wrap shared `web/` UI + Rust core in **Tauri v2** (Linux, Windows, Android + USB-C OTG UMIK-1).
- [ ] Ship **Android 3D Room Scanner** (`plugins/tauri-plugin-room-scanner/`): ARCore `RAW_DEPTH_ONLY`, `1–2 Hz` LiteRT indoor material priors, Corner-Tap fallback, and live AR Ghost Speaker Footprints ([Spec 0005](../../specs/0005-android-3d-room-scanner.md)).
- [ ] Ship live system loopback taps (PipeWire `.monitor`, WASAPI, Android `AudioPlaybackCapture`), 4 bundled musical stems, and Tier 0/1 offline **"Snap Your Gear"** OCR/dial coaching ([Spec 0004](../../specs/0004-zero-friction-ux-music-and-vision.md)).

## Phase 4 — Advanced Treatments, MIMO Bass & Acoustic Camera
- [ ] Full 2.5D Helmholtz FEM for arbitrary L-shaped rooms + L1-sparse topology wall heatmap + coiled metamaterial STL mesh generator.
- [ ] Fink Time-Reversal ↔ MMSE MIMO bass co-control (`20–150 Hz`) + Active Helmholtz-GP Next-Best-Measurement.
- [ ] HFM Synthetic-Aperture Single-Mic Acoustic Camera + Android `CLOCK_BOOTTIME` bass-shaker accelerometer sync & BSR ODS.

## Phase 5 — Ecosystem Standardization, `PyO3`/WASM & Deferred Hardware Lab
- [ ] Ship `dsp-py` (`PyO3`/`maturin` PyPI wheel) + `dsp-wasm` (`AudioWorklet` browser playground) + JOSS paper & Zenodo DOI benchmark leaderboard (`MeshRIR`, `dEchorate`, `Arni`, community `.orab` corpus).
- [ ] *(Deferred)* Vintage Hi-Fi diagnostic workbench (resuming [luxman-l3-profile.md](../../hardware/luxman-l3-profile.md)).
