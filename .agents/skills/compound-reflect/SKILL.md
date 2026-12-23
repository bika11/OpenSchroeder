---
name: compound-reflect
description: >-
  Runs an end-of-task reflection to capture external-signal learnings in
  LEARNINGS.md, promote recurring patterns or critical bugs into deterministic
  checks, skills, or rules, and verify harness health. Use at the end of any
  feature, bug fix, failed investigation, or repeated workflow.
---

# Compound Reflect

Turn completed work into permanent project leverage (Plan → Work → Review → **Compound**).

## Steps

1. **Gather external signals** from the completed task:
   - Failing tests, compiler/lint errors, or unexpected benchmark regressions
   - User corrections or preferences stated during the session
   - Acoustic/electrical measurement anomalies or hardware surprises
   - Any manual procedure repeated more than once
2. **Update [LEARNINGS.md](../../../LEARNINGS.md):**
   - If the issue already exists, increment `occurrences` and append the new signal.
   - Otherwise, add a new `### L-YYYYMMDD-NN` entry using the template at the top of `LEARNINGS.md`.
   - Skip pure speculation; log only concrete, reproducible signals.
3. **Check promotion gates:**
   - `occurrences == 1` and `low`/`medium`: leave in `LEARNINGS.md`.
   - `occurrences == 2` or `high` severity: write a concise, tagged solution doc in `docs/solutions/<category>/<slug>.md`.
   - `occurrences >= 3` **or** `critical` severity (RT safety, NaN/Inf, hardware/electrical safety, silent DSP precision loss): activate [create-rule-or-skill](../create-rule-or-skill/SKILL.md) immediately.
4. **Sync living docs:**
   - If an architectural choice was made, add/update an ADR in `docs/adr/`.
   - If a DSP algorithm or interface changed, update its spec in `docs/specs/`.
   - If a multi-step exec plan finished, move it from `docs/exec-plans/active/` to `docs/exec-plans/completed/`.
5. **Verify the harness:**
   ```bash
   python3 scripts/check_harness.py
   ```
   Fix any reported failures or budget warnings before finishing.
