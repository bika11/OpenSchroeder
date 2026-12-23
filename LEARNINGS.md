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

### L-20261223-03 — Isolated PipeWire CI configs need `context.objects` + `libpipewire-module-access`
- **date:** 2026-12-23
- **category:** testing
- **severity:** medium
- **occurrences:** 2
- **external_signal:** First `mod.loopback` failed with `Host is down`; second run created nodes cleanly but `pw-cli`/`pw-dump` timed out until `libpipewire-module-access` was added.
- **root_cause:** `libpipewire-module-loopback` dials `pipewire-0` before daemon init completes; omitting `libpipewire-module-access` prevents native clients from receiving graph visibility permissions.
- **proposed_fix:** Define virtual sinks/sources via `context.objects` + `support.null-audio-sink`, load `libpipewire-module-access`, and pass `-r "$SOCK"` to `pw-cli`/`pw-metadata`. Verified passing in `scripts/pw_virtual_rig.sh`.
- **status:** promoted:tests/pw-ci/pipewire-ci.conf

### L-20261223-04 — `DualBandRoomModel` must cap eigenmode expansion cutoff near `f_S`
- **date:** 2026-12-23
- **category:** rt-safety
- **severity:** critical
- **occurrences:** 1
- **external_signal:** `openschroeder-cli` reported hang/OOM risk when calling `DualBandRoomModel::predict_mag_db` with a wideband `20..16000 Hz` grid.
- **root_cause:** `modal_response` set `cutoff = f_max.max(f_grid_max)`, expanding ~46M eigenmodes instead of capping at the modal band ceiling (`~1.5 * f_S` / `450 Hz`).
- **proposed_fix:** Fix `DualBandRoomModel::predict_mag_db` and clamp `modal_response` cutoff inside `crates/dsp-core/src/placement/room_sim.rs`, guarded by a wideband unit test.
- **status:** open

### L-20261223-05 — Axum 2 MiB default body limit rejects 4 s browser PCM uploads with HTTP 413
- **date:** 2026-12-23
- **category:** testing
- **severity:** high
- **occurrences:** 1
- **external_signal:** Pixel 8a Chrome had `RECORD_AUDIO` granted and recorded 4 s cleanly, yet `POST /api/live/analyze-pcm` failed with `HTTP 413 Failed to buffer the request body: length limit exceeded` (~2.35 MB JSON for 192,000 samples at 48 kHz); a single catch block masked it as a microphone permission error.
- **root_cause:** Axum applies a default `2 MiB` `DefaultBodyLimit` on JSON extractors, while the original unit test only sent 16,384 samples directly to the handler (bypassing the router layer).
- **proposed_fix:** Add `.layer(DefaultBodyLimit::max(24 * 1024 * 1024))` on `/api/live/analyze-pcm`, split mic vs upload `try/catch` in `web/app.js`, and guard with a real 192,000-sample HTTP router regression test.
- **status:** promoted:crates/app-server/src/main.rs

### L-20261223-06 — `estimate_and_correct_drift` panicked when `pre_max` left less room than `margin`
- **date:** 2026-12-23
- **category:** dsp-math
- **severity:** high
- **occurrences:** 2
- **external_signal:** Live `POST /api/live/capture-sweep` panicked at `drift.rs:279` (`post-chirp search window is empty`) when run right after `probe_stop` on laptop hardware.
- **root_cause:** `pre_max` subtracted `0.99 * delta_n_tx`, which allowed `n1_int` to land closer to the end than `delta_n_tx - margin`, making `p_hi <= p_lo`.
- **proposed_fix:** Compute `margin` first, set `min_post_room = delta_n_tx.saturating_sub(margin).saturating_add(1)`, clamp `pre_max`, return an unaligned `DriftInfo` gracefully if `p_hi <= p_lo`, and guard with `test_drift_does_not_panic_on_late_peak_or_short_tail`.
- **status:** promoted:crates/dsp-core/src/measurement/drift.rs

### L-20261223-07 — Pre-loaded demo room and unlabeled modeled/predicted numbers mislead users
- **date:** 2026-12-23
- **category:** workflow
- **severity:** critical
- **occurrences:** 1
- **external_signal:** User called out that displayed data felt fabricated; audit found `app.js` silently auto-ran `/api/virtual/scan` on boot, `analyze-pcm` filled assumed room defaults/subwoofer tips, `After` score was math-predicted instead of re-measured, and live sweep accepted bogus `4929.7 ppm` drift.
- **root_cause:** Missing provenance contract (`measured` vs `predicted` vs `unmeasured` vs `simulated_demo`), eager demo boot, and missing speaker-type/geometry gating.
- **proposed_fix:** Promote `.agents/rules/measurement-honesty.md`, boot clean without demo data, gate geometry/subwoofer tips on explicit user input, make unmeasured fields `Option<...>`, reject `|drift_ppm| > 500`, add real post-EQ verify pass, and guard with honesty unit tests.
- **status:** promoted:.agents/rules/measurement-honesty.md
