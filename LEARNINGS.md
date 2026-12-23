# Learnings Inbox

Ephemeral inbox capturing **mistakes, friction, measurement surprises, and repeated tasks** so this project compounds over time instead of repeating errors.

## Lifecycle: Capture → Promote → Prune

1. **Capture (External Signals Only):** Log an entry when triggered by a concrete external signal — failing test, user correction, profiler regression, unexpected acoustic/electrical measurement, or repeated manual workflow.
2. **Promote (Rule of 2/3 + Critical Severity Bypass):**
   - **Occurrence 1 (low/medium):** Keep in `LEARNINGS.md` only. Do not bloat `AGENTS.md`.
   - **Occurrence 2 or `high` severity:** Promote to a searchable doc under `docs/solutions/<category>/<slug>.md`.
   - **Occurrence 3 ("Rule of 3") or `critical` severity (RT safety, NaN blowup, electrical/hardware damage risk, silent DSP precision loss):** Mandatory promotion to the lowest deterministic layer:
     1. Automated test, linter, or script in `scripts/` (preferred — 0 token cost).
     2. On-demand playbook in `.agents/skills/<name>/SKILL.md`.
     3. Scoped rule in `.agents/rules/<topic>.md`.
     4. Single line in `AGENTS.md` (last resort).
3. **Prune:** Remove entries once promoted and fixed structurally (or archived). Hard cap: **≤ 30 active entries**.

## Entry Template

```markdown
### L-YYYYMMDD-NN — Short descriptive title
- **date:** YYYY-MM-DD
- **category:** dsp-math | rt-safety | hardware-safety | acoustics | build | testing | workflow
- **severity:** low | medium | high | critical
- **occurrences:** 1
- **external_signal:** Failing test / user correction / profiler output / measurement anomaly
- **root_cause:** Why it happened
- **proposed_fix:** Lowest deterministic layer (script/test/skill/rule)
- **status:** open | promoted:<path>
```

## Active Learnings

### L-20261223-01 — agent-board claim before git init orphans `no-git` entry
- **date:** 2026-12-23
- **category:** workflow
- **severity:** low
- **occurrences:** 1
- **external_signal:** `agent-board status` still showed an active `no-git` claim after running `git init` and `agent-board done agy` (output showed `HEAD\nno-git`).
- **root_cause:** Branch label changed between `agent-board claim` (`no-git`) and `agent-board done` (`HEAD`) because `git init` ran in between.
- **proposed_fix:** Always run `git init` (or confirm an existing git repo) before calling `agent-board claim`.
- **status:** open

### L-20261223-02 — Discrete Farina time-domain inverse filter needs extra `1/fs` factor
- **date:** 2026-12-23
- **category:** dsp-math
- **severity:** high
- **occurrences:** 1
- **external_signal:** ESS loopback unit test in `dsp-ref/tests/test_measurement.py` failed amplitude calibration until denominator used `fs^2` instead of `fs`.
- **root_cause:** Continuous-time Farina formula integrates over `dt = 1/fs`; discrete convolution sums samples without multiplying by `dt`, so the discrete inverse requires `4*f2 / (A0^2 * L * fs^2)`.
- **proposed_fix:** Record exact discrete factor in `docs/specs/0001-measurement-and-lucky-capture.md` and guard both Python and Rust with the `0.00 ± 0.05 dB` loopback identity test.
- **status:** open
