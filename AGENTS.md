# OpenSchroeder — Agent Operating System

Cross-platform (**Linux, Windows, Android**) open-source (`MIT OR Apache-2.0`) Hi-Fi room measurement, guided loudspeaker placement, 3D room scanning, and perceptual digital room correction (DRC) platform.

## Documentation Map

- Vision & ecosystem overview: [docs/VISION_AND_RESEARCH.md](docs/VISION_AND_RESEARCH.md)
- Architecture & workspace layout: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Research & teardowns: [01-teardown](docs/research/01-oss-and-commercial-teardown.md), [02-cross-ind-v1](docs/research/02-cross-industry-breakthroughs.md), [03-placement](docs/research/03-placement-physics-and-coaching.md), [04-android-3d](docs/research/04-android-3d-room-scanner.md), [05-cross-ind-v2](docs/research/05-cross-industry-frontier-vol2.md), [06-bio-halls-arrays](docs/research/06-bioacoustics-halls-arrays-haptics.md)
- ADRs: [docs/adr/](docs/adr/) ([0001](docs/adr/0001-recursive-improvement-and-docs-os.md), [0002](docs/adr/0002-tech-stack-and-scope-focus.md), [0003](docs/adr/0003-rea-clean-room-teardown-policy.md), [0004](docs/adr/0004-project-identity-license-and-ecosystem.md))
- Specs: [docs/specs/](docs/specs/) ([0001](docs/specs/0001-measurement-and-lucky-capture.md), [0002](docs/specs/0002-placement-coach-and-room-sim.md), [0003](docs/specs/0003-drc-solver-and-spatial-fusion.md), [0004](docs/specs/0004-zero-friction-ux-music-and-vision.md), [0005](docs/specs/0005-android-3d-room-scanner.md), [0006](docs/specs/0006-open-ecosystem-orab-and-benchmarks.md), [0007](docs/specs/0007-virtual-acoustic-testbench.md))
- Roadmap & plans: [roadmap](docs/exec-plans/active/2026-12-23-placement-drc-roadmap.md), [completed](docs/exec-plans/completed/)
- Solutions, runbooks & deferred gear: [docs/solutions/](docs/solutions/), [docs/runbooks/](docs/runbooks/), [luxman-l3](docs/hardware/luxman-l3-profile.md)
- Raw mistake/friction inbox: [LEARNINGS.md](LEARNINGS.md)

## Rules & Skills

- Rules: [.agents/rules/](.agents/rules/) ([recursive-improvement](.agents/rules/recursive-improvement.md), [documentation-first](.agents/rules/documentation-first.md), [dsp-and-hardware-safety](.agents/rules/dsp-and-hardware-safety.md), [measurement-honesty](.agents/rules/measurement-honesty.md))
- Skills: [.agents/skills/](.agents/skills/) (symlinked into `.claude/skills`, `.cursor/skills`): [compound-reflect](.agents/skills/compound-reflect/SKILL.md), [create-rule-or-skill](.agents/skills/create-rule-or-skill/SKILL.md), [doc-garden](.agents/skills/doc-garden/SKILL.md), [rea-teardown](.agents/skills/rea-teardown/SKILL.md)

## Core Invariants

1. **Documentation-first:** Record decisions in `docs/adr/` and write a spec in `docs/specs/` before implementing DSP or major features.
2. **Clean-room & license hygiene:** Never copy or depend on GPLv2/GPLv3/AGPL/FRAND repos (`drc-fir`, `camilladsp`, `osm`, `autoeq`/`sotf`, `math-fem`, `acoucalc`, `amtoolbox`, `openMHA`, `PolyFit`, `PEAQ`); stay `MIT OR Apache-2.0` clean ([ADR-0003](docs/adr/0003-rea-clean-room-teardown-policy.md), [ADR-0004](docs/adr/0004-project-identity-license-and-ecosystem.md)).
3. **Recursive improvement:** Capture external signals in [LEARNINGS.md](LEARNINGS.md); promote via **Rule of 2/3 + Critical Severity Bypass** down `test/linter/script → skill → rule → AGENTS.md`.
4. **Context hygiene:** `AGENTS.md` ≤ 120 lines (hard fail > 150), rules ≤ 60 lines, `SKILL.md` ≤ 300 lines, `LEARNINGS.md` ≤ 30 active items.
5. **DSP & electrical safety:** Zero alloc/lock/log on RT audio callbacks; howling interlock `< 30 ms`; never wire amp speaker-out straight to soundcard.
6. **Multi-agent hygiene:** Run `git init` before claiming; use `agent-board status`/`claim`/`done` around edits.

## Verification

```bash
python3 scripts/check_harness.py
```
