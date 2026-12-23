# ADR-0004: Project Identity (`OpenSchroeder`), Dual Licensing & Golden-Standard Ecosystem

- **Status:** Accepted
- **Date:** 2026-12-23
- **Decision Makers:** User (delegated naming; mandated "free for everyone"), Agy

## Context

The project needs an iconic, legally clean, globally collision-free open-source name, a permissive license ensuring it remains **free for everyone** (hobbyists, universities, DIY audio builders, and commercial hardware integrators), and a community governance model capable of scaling into the reference standard in room acoustics.

## Options Considered (13-Name Registry & Trademark Collision Audit)

| Candidate | Collision Findings | Verdict |
| :--- | :--- | :--- |
| **`OpenSchroeder`** | **ZERO** exact hits on GitHub, crates.io, PyPI, audio software, or trademarks. | **Selected** |
| `ModalAtlas` | Zero hits across all registries and audio trademarks. | Runner-up #2 |
| `OndaField` | Zero software/audio hits (minor unrelated sporting goods). | Runner-up #3 |
| `AcoustiTwin` | Zero hits; slightly enterprise/IoT tone. | Runner-up #4 |
| `EchoAtlas` | Echocardiography VLM foundation model. | Eliminated |
| `Schroeder` (bare) | Frank Schröder tonearms; Schroeder Amplification / Hifi. | Eliminated |
| `ClearField` | Vintage Clearfield loudspeakers; Clearfield, Inc. (NASDAQ: CLFD). | Eliminated |
| `EigenRoom` | EIGENROOM control engineering lab; ASR literature term. | Eliminated |
| `OndaLab` | `SanCamilloIRCCS-OndaLab` GitHub org; French ultrasonic cleaner. | Eliminated |
| `RoomAtlas` | `roomatlas.app` meeting-room SaaS; game texture packer. | Eliminated |
| `WaveAtlas` | `WaveAtlas` Audio Browser; `rohitmahesh1/WaveAtlas`. | Eliminated |
| `Sonofield` | `sonofield.com` musician ear-trainer app. | Eliminated |
| `OpenField` | `openfield-audio.com` DSP plugin developer. | Eliminated |
| `Cymatic` | Cymatic Audio trademark (Riedel Communications). | Eliminated |

*(Also rejected fresh candidates with collisions: `EigenField`, `IsoField`, `Antinode`, `RoomField`, `ModeField`.)*

## Decision

1. **Official Project Name:** **`OpenSchroeder`** — honoring Manfred Schroeder (father of modern room acoustics: Schroeder frequency $f_s$, Schroeder backward integration for $T_{60}$/EDT, Quadratic Residue Diffusers), joining the `OpenCV` / `Open3D` / `OpenFOAM` / `OpenAIR` scientific lineage.
   - Workspace/crate prefix: `openschroeder-*` · PyPI: `openschroeder` · CLI: `openschroeder` (alias `oschr`) · Room bundle extension: **`.orab`** (Open Room Acoustics Bundle).
   - *Action item before Phase 1 release:* Reserve GitHub org, `crates.io` placeholder crates, and `PyPI` package name.
2. **Free-for-Everyone Licensing:**
   - **Source code:** Dual-licensed **`MIT OR Apache-2.0`** (standard Rust ecosystem license; explicit patent grant + maximum academic/DIY/vendor freedom).
   - **Specs, schemas & docs:** **`Apache-2.0` / `CC-BY-4.0`**.
   - **Public benchmark corpus:** **`CC0-1.0` / `CC-BY-4.0`**.
3. **Governance & Academic Citability:**
   - **DCO (`Signed-off-by`)** — explicitly *no corporate CLA* (protects community against proprietary relicensing).
   - Public RFC process (`docs/rfcs/`) for breaking `.orab`, trait, or benchmark changes.
   - `CITATION.cff` + automated **Zenodo DOI** per release + **JOSS** paper target at v1.0.
   - Staged governance: Founder + RFCs (`v0.x`) → 3–5 seat TSC (`v1.0+`) → NumFOCUS / SPI fiscal sponsorship.
4. **Verified Dependency Clean-Room Guardlist (extends [ADR-0003](0003-rea-clean-room-teardown-policy.md)):**
   - **DO NOT depend on (copyleft/FRAND):** `drc-fir` (GPLv2), `camilladsp` (GPLv3), `osm` (GPLv3), `autoeq`/`sotf` (GPLv3), `math-fem` / `math_audio_fem` (GPLv3), `vyhyb/acoucalc` (GPLv3), `amtoolbox` (GPLv3), `PolyFit`/`ManhattanModeler` (GPLv3), `openMHA` (AGPLv3), `PEAQ` / `PQevalAudio` (FRAND).
   - **Approved permissive ecosystem:** `nalgebra`, `parry3d`, `spade`, `clipper2`, `i_triangle`, `faer`/`sprs`, `clarabel` (Apache-2.0), `moors`/`nsga_rs`, `ebur128`/`ebur128-stream` (MIT), `libmysofa` (BSD-3), `pyfar`/`sofar` (MIT), `MoSQITo` (Apache-2.0), `pymoo` (Apache-2.0), `Open3D` (MIT), `pyFBS` (MIT), `DAPPER` (MIT), `RTAB-Map` (BSD-3 reference).

## Consequences

- **Positive:** Unassailable legal/SEO identity; free for everyone forever; frictionless academic citations and hardware-vendor interoperability; zero copyleft contamination.
- **Negative / Risks:** "Schroeder" takes a second to spell for casual consumers — mitigated by approachable UI branding, short CLI alias `oschr`, and crystal-clear Magic Mode onboarding.
