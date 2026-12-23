# Contributing to OpenSchroeder

Thank you for helping build a free, vendor-neutral golden standard in room acoustics!

## Licensing & DCO
- **Code:** Dual-licensed **`MIT OR Apache-2.0`**.
- **Specs & Docs:** **`Apache-2.0` / `CC-BY-4.0`**.
- **Developer Certificate of Origin (DCO):** Sign off every commit with `git commit -s` (`Signed-off-by:`). There is no corporate CLA.
- **Clean-Room Rule ([ADR-0003](docs/adr/0003-rea-clean-room-teardown-policy.md), [ADR-0004](docs/adr/0004-project-identity-license-and-ecosystem.md)):** Never copy or depend on GPLv2/GPLv3/AGPL/FRAND repos (`drc-fir`, `camilladsp`, `osm`, `autoeq`/`sotf`, `math-fem`, `acoucalc`, `amtoolbox`, `openMHA`, `PolyFit`, `PEAQ`).

## Documentation-First Workflow
1. Record non-obvious technical decisions in `docs/adr/`.
2. Write or update a mathematical spec in `docs/specs/` before implementing DSP algorithms.
3. Validate reference math in `dsp-ref/` (Python) and commit golden fixtures before porting to `crates/dsp-core` (Rust).
4. Log recurring bugs or friction in `LEARNINGS.md` and run `python3 scripts/check_harness.py`.

## Verification Commands
```bash
python3 scripts/check_harness.py
# Once dsp-ref/ is present:
cd dsp-ref && uv run pytest -v
# Once Cargo.toml is present:
cargo test --workspace
```
