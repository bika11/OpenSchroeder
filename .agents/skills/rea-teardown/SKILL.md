---
name: rea-teardown
description: >-
  Performs clean-room reverse-engineering teardowns of open-source audio repos,
  published papers, patents, or closed calibration formats using the REA
  (morluto/rea) "Mine-then-Build" methodology with Observed/Inferred/Unknown
  provenance. Use when researching prior art or drafting a new docs/specs/ file.
---

# REA Clean-Room Teardown

Analyze best-in-class tools systematically without hallucinating internals or contaminating Audio Tuner's licensing ([ADR-0003](../../../docs/adr/0003-rea-clean-room-teardown-policy.md)).

## Epistemic Labels (Mandatory)

Tag every nontrivial claim inside teardown notes:
- **Observed:** Direct evidence — exact repo file/symbol, AES/IEEE equation, patent text, or reproducible tool output.
- **Inferred:** Deduction connecting observed facts; explicitly unverified.
- **Unknown:** Missing/unobservable detail. Never guess over an unknown.

## 4-Phase Teardown Procedure

1. **Phase 1 — Pipeline Reconnaissance:**
   - Map signal/data flow, threading model, crate/module boundaries, and input/output formats.
   - Record the target's **license** immediately (flag GPLv2 / GPLv3 / AGPLv3 as strict clean-room).
2. **Phase 2 — Math & Cost-Function Slicing:**
   - Extract exact transfer functions, windowing rules, objective/loss functions, optimizer family, and parameter bounds.
   - Cite papers, patents, or equations rather than copying source implementations.
3. **Phase 3 — Guardrail & Edge-Case Tracing:**
   - Identify how the system prevents damage or bad results: null-boost caps, phase/coherence confidence gates, pre-echo clamps, RT-safety rules, clipping/drift guards.
   - List known limitations Audio Tuner should improve upon.
4. **Phase 4 — Clean-Room Spec Synthesis:**
   - Write an independent mathematical spec under `docs/specs/NNNN-title.md` using [0000-template.md](../../../docs/specs/0000-template.md).
   - Never copy code snippets from copyleft repos into `dsp-ref/` or `dsp-core/`.

## Closed Binary / Protocol Interop (When Needed)

For closed calibration files, USB mic HID quirks, or proprietary AVR schemas, run `morluto/rea` (`npx rea-agents setup`) **locally in an isolated container** separated from the implementation repo, extract only behavioral specs with `Observed | Inferred | Unknown` tags, and reimplement cleanly from scratch.

## Verification

After adding a teardown doc or spec, link it cleanly and run:

```bash
python3 scripts/check_harness.py
```
