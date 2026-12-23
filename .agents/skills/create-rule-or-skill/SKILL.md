---
name: create-rule-or-skill
description: >-
  Promotes a recurring mistake, friction point, or repeated task into the lowest
  deterministic enforcement layer (test/linter/script, skill, rule, or AGENTS.md)
  and prunes obsolete prose. Use when a learning hits the Rule of 2/3, a critical
  safety issue occurs, or the user asks to systematize a repeated workflow.
---

# Create Rule or Skill

Always solve recurring problems at the **lowest, most deterministic layer** that works.

## Decision Tree (Top = Best)

1. **Can code catch or execute it reliably?** (syntax, line budget, RT allocation check, NaN fuzz test, DSP fixture tolerance, doc link check, formatting)
   - **Action:** Write a test, linter rule, or script under `scripts/` (or inside a skill's `scripts/` dir). Wire it into verification commands. **Do not add a prose rule for it.**
2. **Is it a repeatable multi-step workflow or runbook?** (e.g., adding a DSP module, calibrating a mic, running a Luxman L-3 bench check)
   - **Action:** Create `.agents/skills/<hyphenated-name>/SKILL.md` with YAML frontmatter (`name` matching folder, third-person `description`). Keep `SKILL.md` ≤ 300 lines; put bulky details in `references/` and helpers in `scripts/`.
3. **Is it a scoped judgment invariant that code cannot check?** (e.g., safety guidance, documentation workflow, DSP design trade-off)
   - **Action:** Add 1–3 crisp lines to the relevant `.agents/rules/<topic>.md` (keep every rule file ≤ 60 lines).
4. **Does it affect >80% of all tasks globally and cannot be automated?**
   - **Action:** Add a single concise bullet to root `AGENTS.md` (keep `AGENTS.md` ≤ 120 lines).

## Execution Steps

1. Draft and add the chosen fix at the lowest applicable layer above.
2. Check for duplication: delete or tighten any older prose rule superseded by your new check/skill.
3. Update the triggering entry in [LEARNINGS.md](../../../LEARNINGS.md) as `promoted:<path>` — or remove it once mechanically enforced by a test/script.
4. Run verification:
   ```bash
   python3 scripts/check_harness.py
   ```
   Confirm exit code `0` and no budget warnings or broken links.
