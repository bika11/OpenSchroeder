# OpenSchroeder Master Roadmap (Phases 0–5)

- **Status:** Planning / Brainstorming (no application code written yet)
- **Date:** 2026-12-23
- **Governing ADRs:** [ADR-0001](../../adr/0001-recursive-improvement-and-docs-os.md), [ADR-0002](../../adr/0002-tech-stack-and-scope-focus.md), [ADR-0003](../../adr/0003-rea-clean-room-teardown-policy.md), [ADR-0004](../../adr/0004-project-identity-license-and-ecosystem.md)

> Goal: Ship **every breakthrough** documented across our 6 specs as the open-source (`MIT OR Apache-2.0`) golden standard in room acoustics.

## Phase 0 — Math Lab, `.orab` Schema & Golden Fixtures (`dsp-ref/`)
- [ ] Reserve `OpenSchroeder` org / `crates.io` / `PyPI` names; add `LICENSE-MIT`, `LICENSE-APACHE`, `CITATION.cff`, and DCO config.
- [ ] Stand up `dsp-ref/` (`pyfar`, `pyrato`, `MoSQITo`, `scipy`, `pyroomacoustics`, `cvxpy`, `pymoo`, `Open3D`).
- [ ] Implement reference models & commit golden fixtures (`tests/fixtures/`) for Specs `0001`–`0006`.
- [ ] Finalize v0.1 `.orab` JSON Schema + Tier-1 synthetic 24-room benchmark suite ([Spec 0006](../../specs/0006-open-ecosystem-orab-and-benchmarks.md)).

## Phase 1 — Pure-Rust Core, Lucky Capture & Placement Coach (`axum` PWA)
- [ ] Bootstrap Cargo workspace (`dsp-core`, `bundle-io`, `io-and-targets`, `dsp-cli`, `app-server`).
- [ ] Ship Novak ESS, dual-chirp drift sync (`rubato`), **MESM** 1-pass multi-ch sweep, **Cyclic Perfect Sweep** (3 Hz live radar), 5-stage rejection, **Lucky MMM**, **BSR Rattle Lag Ranging**, and `< 30 ms` howling interlock ([Spec 0001](../../specs/0001-measurement-and-lucky-capture.md)).
- [ ] Ship Dual-Band Room Sim, **GRADE + Strehl/Zernike + Virtual BRIR (`IACC`)**, **Modal EnKF** + Kennedy–O'Hagan Residual GP, **4–6 Move PI-BO Coach** (Sumiko/WASP/83% Rule/Reciprocity Sub Crawl) ([Spec 0002](../../specs/0002-placement-coach-and-room-sim.md)).
- [ ] Embed `axum` PWA with Face-ID capture ring, AirTag placement radar, and interactive **Modal Scrubber**.

## Phase 2 — Perceptual DRC Solver, Pareto Scrubber & Universal Deploy
- [ ] Spatial fusion, RoomPerfect Global bound + **Room Knowledge %**, FDW, cepstral MP/EP split, 3-signal NMP null detector, **Fazenda decay stop**, **RoEx cochlear excitation loss**, and **Shannon excursion water-filling** ([Spec 0003](../../specs/0003-drc-solver-and-spatial-fusion.md)).
- [ ] RBJ biquad optimizer (Greedy+SLSQP + L-SHADE DE), 6-stage asymmetric-peak mixed-phase FIR, **`Clarabel.rs` minimax SOCP** (hard headroom + backward-masking pre-ringing curve), **Pareto Frontier Preference Scrubber**, and **Transient Punch Guard**.
- [ ] Exporters/pushers (PipeWire, CamillaDSP WS, EasyEffects, EqAPO, Wavelet, Poweramp, WiiM HTTP, miniDSP, Roon) + **ISO 226:2023 Dynamic Loudness** + **`±0.1 LUFS` Blind ABX (binomial + Wald SPRT)**.

## Phase 3 — Native Tauri v2, Android 3D Room Scanner & 3-Minute Magic UX
- [ ] Wrap shared UI + Rust core in **Tauri v2** (Linux, Windows, Android + USB-C OTG UMIK-1).
- [ ] Ship **Android 3D Room Scanner** (`plugins/tauri-plugin-room-scanner/`): ARCore `RAW_DEPTH_ONLY`, `1–2 Hz` LiteRT indoor material priors, pure-Rust watertight polygon closure, Corner-Tap fallback, inverse chirp speaker pinning, Three.js Dollhouse, and **AR Ghost Speaker Footprints** ([Spec 0005](../../specs/0005-android-3d-room-scanner.md)).
- [ ] Ship **3-Minute Magic UX**: live dual-FFT **Any-Song Music Tuning**, **Hybrid Velvet Scan**, 4 bundled musical stems (*Walking Bass, Center Singer, Crisp Claps, 3D Stage Arc*), **Bradley-Terry PBO Taste Wizard**, and offline Tier 0/1 **"Snap Your Gear"** OCR/dial coaching (+ opt-in Tier 2 VLM) ([Spec 0004](../../specs/0004-zero-friction-ux-music-and-vision.md)).

## Phase 4 — Custom Metamaterial Treatments, MIMO Bass & Acoustic Camera
- [ ] **Analytic-Gradient Placement & L1-Sparse Topology Heatmap** (*"Where do 2 bass traps do the most good?"*).
- [ ] **Measured-Mode → Cut-List / OpenSCAD / 3D-Printable Coiled Metamaterial STL Generator** (Miki TMM, Ingard Helmholtz, MLV membrane, QRD/Skyline, Li–Assouar coiled tile).
- [ ] **Fink Time-Reversal ↔ MMSE MIMO Bass Co-Control** (`20–150 Hz` active room cancellation) + **Active Helmholtz-GP Next-Best-Measurement**.
- [ ] **Sparse Spike "Acoustic X-Ray"** + **HFM Synthetic-Aperture Single-Mic Acoustic Camera** (ARCore 6DoF + CF-DMAS) + Android MEMS accelerometer BSR ODS.

## Phase 5 — Ecosystem Standardization, `PyO3`/WASM & Deferred Hardware Lab
- [ ] Ship `dsp-py` (`PyO3`/`maturin` PyPI wheel) + `dsp-wasm` (`AudioWorklet` browser playground) + JSON-RPC/WASI external research plugin API + JOSS paper & Zenodo DOI benchmark leaderboard (`MeshRIR`, `dEchorate`, `Arni`, community `.orab` corpus).
- [ ] *(Deferred)* Vintage Hi-Fi diagnostic workbench (resuming [luxman-l3-profile.md](../../hardware/luxman-l3-profile.md)).
