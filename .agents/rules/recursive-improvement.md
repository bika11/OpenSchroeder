---
description: Enforces the Capture -> Promote -> Prune recursive self-improvement loop across all tasks.
---

# Recursive Improvement Rule

1. **Capture external signals only:** When a test fails, a user corrects behavior, a measurement contradicts expectations, or a workflow repeats, log a concise entry in [LEARNINGS.md](../../LEARNINGS.md). Do not record speculative self-critique without an external trigger.
2. **Apply the Rule of 2/3 + Critical Severity Bypass:**
   - Occurrence 1 (low/medium): keep in `LEARNINGS.md`.
   - Occurrence 2 or `high` severity: document in `docs/solutions/`.
   - Occurrence 3 or `critical` severity: promote immediately using [create-rule-or-skill](../skills/create-rule-or-skill/SKILL.md).
3. **Prefer the lowest deterministic layer:**
   `test / linter / script` → `.agents/skills/` → `.agents/rules/` → `AGENTS.md`.
4. **No double-bookkeeping:** Once a mistake is caught mechanically by a test, linter, or script, delete the prose rule and remove the resolved item from `LEARNINGS.md`.
5. **Respect budgets & verify:** After any harness change (rules, skills, `AGENTS.md`, `LEARNINGS.md`), run `python3 scripts/check_harness.py`.
