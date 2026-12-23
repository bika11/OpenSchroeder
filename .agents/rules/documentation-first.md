---
description: Enforces documentation-first engineering with ADRs, specs, execution plans, and hardware dossiers.
---

# Documentation-First Rule

1. **Architectural decisions → ADR:** Record non-obvious technical, stack, or DSP trade-offs in `docs/adr/NNNN-title.md` using [0000-template.md](../../docs/adr/0000-template.md). Mark superseded ADRs rather than rewriting history.
2. **DSP & feature work → Spec first:** Write or update a spec in `docs/specs/` (from [0000-template.md](../../docs/specs/0000-template.md)) before implementing algorithms, defining math, precision, budgets, safety limits, and golden fixture tolerances.
3. **Multi-step work → Exec plan:** Track ongoing multi-step changes in `docs/exec-plans/active/` and move them to `docs/exec-plans/completed/` when finished.
4. **Hardware truths → Living dossier:** Keep real gear specs, quirks, servicing baselines, and before/after measurements inside `docs/hardware/` (starting with [luxman-l3-profile.md](../../docs/hardware/luxman-l3-profile.md)).
5. **Link, don't duplicate:** Reference canonical docs by relative path instead of copy-pasting content across files.
