# ADR-0003: REA Clean-Room Teardown & Licensing Policy

- **Status:** Accepted
- **Date:** 2026-12-23
- **Decision Makers:** User, Agy

## Context

Many best-in-class open-source audio and room-correction tools carry **copyleft licenses**: `drc-fir` (GPLv2), `HEnquist/camilladsp` (GPLv3), `psmokotnin/osm` (GPLv3), and `pierreaubert/autoeq` / `sotf` (GPLv3). Meanwhile, commercial tools (Dirac Live, Lyngdorf RoomPerfect, Trinnov, Sonarworks, Sonos Trueplay, Genelec GLM) publish patents, AES papers, and whitepapers rather than source code. We want to learn from every best-in-class design without hallucinating internals or contaminating our codebase with copyleft code.

## Options Considered

1. **Direct code porting / vendoring** from GPLv2/GPLv3 repos — forces copyleft onto Audio Tuner and blocks flexible future licensing.
2. **Ad-hoc skimming** without provenance — causes agents to invent undocumented equations or blur patent/paper claims with verified code behavior.
3. **REA (`github.com/morluto/rea`) "Mine-then-Build" clean-room policy** — strict epistemic labeling + independent spec synthesis before coding.

## Decision

Adopt **Option 3**, formalized in [.agents/skills/rea-teardown/SKILL.md](../../.agents/skills/rea-teardown/SKILL.md):

1. **Epistemic Discipline (`Observed | Inferred | Unknown`):** Every teardown note must tag claims as:
   - **Observed:** Direct, unmediated evidence (exact source line, AES/IEEE paper equation, patent claim, or measured output).
   - **Inferred:** Plausible deduction linking observations — explicitly marked unverified.
   - **Unknown:** Explicit blind spot (never guessed over).
2. **Clean-Room Specification Boundary:** Extract *only* published acoustic math, architectural patterns, objective functions, and guardrail ideas into independent specs (`docs/specs/`). Do **not** copy code from GPLv2/GPLv3 repositories into Audio Tuner. Implement from scratch in Python (`dsp-ref/`) and Rust (`dsp-core`) from our own specs.
3. **Optional Static Inspection Tooling:** If interoperability with closed calibration file formats, USB mic HID protocols, or AVR schemas is ever required, run `npx rea-agents` (`morluto/rea`) locally inside an isolated container to maintain clean-room separation.

## Consequences

- **Positive:** Zero copyleft license contamination; higher-quality specs with explicit citations and honest unknowns; reproducible reverse-engineering workflow across agents.
- **Negative / Risks:** Reimplementing well-known DSP building blocks from math takes slightly more initial engineering effort, mitigated by `pyfar`/`scipy` reference validation and golden fixtures.
