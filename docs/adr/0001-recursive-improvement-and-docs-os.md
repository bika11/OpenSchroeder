# ADR-0001: Recursive Self-Improvement & Documentation-First OS

- **Status:** Accepted
- **Date:** 2026-12-23
- **Decision Makers:** User, Agy (bootstrap)

## Context

This brand-new Hi-Fi audio measurement, room correction, and vintage amplifier diagnostic project will span multiple domains (DSP math, real-time audio, cross-platform Linux/Windows/Android UI, and electrical hardware safety) and multiple AI coding agents (Antigravity, Claude Code, Cursor, Codex). Without explicit structure, agents bloat context windows with auto-generated file dumps, repeat solved mistakes, and mix unverified DSP math directly into production code.

## Options Considered

1. **Single large `AGENTS.md` prompt file:** Easy initially, but empirically degrades task success and inflates token cost once bloated (ETH Zurich 2026 finding: redundant/bloated context files hurt success by ~3% and raise cost by 20–23%).
2. **No structured learnings loop:** Mistakes stay trapped in chat transcripts and recur across sessions/agents.
3. **Lean routing map + `.agents/` progressive disclosure + Capture→Promote→Prune + deterministic CI check:** Keeps always-on context tiny while turning repeated issues and critical bugs into mechanical checks, skills, or scoped rules.

## Decision

Adopt **Option 3**:
- Root `AGENTS.md` (≤ 120 lines target, 150 hard fail) symlinked as `CLAUDE.md`.
- Canonical rules (≤ 60 lines each) in `.agents/rules/` and on-demand skills (≤ 300 lines each) in `.agents/skills/`, symlinked into `.claude/skills` and `.cursor/skills`.
- Ephemeral `LEARNINGS.md` inbox (≤ 30 active entries) driven by **external signals only**, promoted via **Rule of 2/3 + Critical Severity Bypass** down the hierarchy: `test/linter/script → .agents/skills/ → .agents/rules/ → AGENTS.md`.
- Mechanical enforcement via `scripts/check_harness.py` (stdlib-only Python).
- Documentation-first DSP pipeline: `Spec (docs/specs/) → Float64 Reference Model → Golden Fixtures → RT Implementation → Benchmark`.

## Consequences

- **Positive:** Single source of truth across agent harnesses; bounded context budget; mistakes compound into permanent checks/skills; every major choice and DSP spec is inspectable in git.
- **Negative / Risks:** Small upfront discipline per PR/task (running `compound-reflect` and `check_harness.py`). Mitigated by keeping templates short and automating checks.
