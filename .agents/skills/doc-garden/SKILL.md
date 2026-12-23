---
name: doc-garden
description: >-
  Audits and prunes repository documentation, rules, skills, and LEARNINGS.md to
  prevent context bloat, dead links, and stale plans. Use periodically or when
  check_harness.py reports warnings or approaching budgets.
---

# Doc Garden

Keep the documentation and agent harness lean, accurate, and fast to read.

## Steps

1. **Run the deterministic audit:**
   ```bash
   python3 scripts/check_harness.py
   ```
   Fix every `[FAIL]` and inspect every `[WARN]`.
2. **Triage [LEARNINGS.md](../../../LEARNINGS.md):**
   - Promote any entry with `occurrences >= 2` or `high`/`critical` severity using [create-rule-or-skill](../create-rule-or-skill/SKILL.md).
   - Remove entries already solved structurally in code/tests.
   - Keep active count well below 30.
3. **Check execution plans & docs:**
   - Move finished plans from `docs/exec-plans/active/` to `docs/exec-plans/completed/`.
   - Mark replaced ADRs as `Superseded by ADR-NNNN` in `docs/adr/`.
   - Verify hardware dossiers (`docs/hardware/`) reflect current measurements and parts.
4. **Trim context bloat:**
   - Shorten verbose prose in `AGENTS.md` (target ≤ 120 lines) and `.agents/rules/*.md` (≤ 60 lines each).
   - Push bulky reference tables out of `SKILL.md` into `references/` subdirectories inside that skill.
5. **Re-run verification:**
   ```bash
   python3 scripts/check_harness.py
   ```
   Confirm exit code `0` with zero failures.
