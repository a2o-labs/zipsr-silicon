# Contributing to ZipSR-Silicon

Thank you for your interest in contributing.

## Development Setup

Pure-CPU development requires zero external EDA tools (`numpy>=1.24` only at runtime):

```bash
python -m pip install -e ".[dev]"
```

Run pure-CPU verification and governance gates:

```bash
pytest tests/cpu/ -v
ruff check src tests scripts
ruff format --check src tests scripts
mypy src/zipsr_silicon
python3 -B scripts/a2o_checkpatch.py --strict
python3 -B scripts/check_github_actions_pins.py .github/workflows/*.yml
python3 -B scripts/check_version_sync.py
```

If optional EDA tools (`verilator`, `yosys`, `sby`, `z3`, `z3-solver`) are installed on `PATH`, run hardware verification:

```bash
zipsr-silicon-verify --all
```

## Coding & Governance Standards

- Keep core runtime dependencies minimal (`numpy>=1.24` only; `z3-solver` stays optional under `[eda]`, and no external EDA binaries are required to install or test the package).
- Preserve `docs/PUBLIC_ABI.json` exports and keep all 9 `rtl/*.sv`, `formal/*`, and `tb/*` assets packaged cleanly inside wheels and sdists.
- Maintain strict 0-DSP / `0-$mul/$div/$mod` cleanliness across all packaged SystemVerilog modules and preserve IEEE-754 special-value and unbiased BF16 stochastic rounding contracts.
- Never fabricate physical PnR Fmax, silicon area (`mm²`), or power (`mW`) figures without an actual open-PDK place-and-route flow.
- Keep all GitHub Actions `uses:` pinned to full 40-character lowercase commit SHAs and pass `scripts/a2o_checkpatch.py --strict` with `total=0`.
- Sign off every commit under the Developer Certificate of Origin (`DCO`) using `git commit -s` (`Signed-off-by:`).
- License all contributions under Apache-2.0, with standard Apache-2.0 headers on all `src/zipsr_silicon/**/*.py` modules and `SPDX-License-Identifier: Apache-2.0` on all SystemVerilog, TLA+, and C++ sources.
