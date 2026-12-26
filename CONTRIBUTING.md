# Contributing to ZipSR-Silicon

Thank you for your interest in contributing.

## Development Setup

Pure-CPU development requires zero third-party runtime dependencies and zero external EDA tools (`dependencies = []`, Python `>=3.10` stdlib only):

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

If optional EDA tools (`verilator`, `yosys`, `sby`, `z3`, `tlc`) are installed on `PATH`, run hardware verification:

```bash
python -m pip install -e ".[formal,dev]"
zipsr-silicon-verify --all
pytest tests/eda/ -v -m eda
```

## Coding & Governance Standards

- Keep core runtime dependencies empty (`dependencies = []` pure Python stdlib; `z3-solver>=4.12` stays optional under `[formal]`).
- Preserve `docs/PUBLIC_ABI.json` exports and keep all 9 `rtl/*.sv`, 7 `formal/*`, and `py.typed` packaged inside wheels, while keeping `tb/*.cpp` strictly in the source repository and sdist (zero `.cpp` in wheels).
- Maintain zero-waiver `verilator --lint-only -Wall` cleanliness (`0` warnings, zero `lint_off` pragmas) and strict 0-DSP / `0-$mul/$div/$mod` synthesis across all 9 SystemVerilog modules.
- Never fabricate physical PnR Fmax, silicon area (`mm²`), or power (`mW`) figures without an actual open-PDK place-and-route flow.
- Keep all GitHub Actions `uses:` pinned to full 40-character lowercase commit SHAs and pass `scripts/a2o_checkpatch.py --strict` with `total=0`.
- Sign off every commit under the Developer Certificate of Origin (`DCO`) using `git commit -s` (`Signed-off-by:`).
- License all contributions under Apache-2.0 (`Copyright 2026 A2O Labs`), with standard Apache-2.0 headers on all Python modules and `SPDX-License-Identifier: Apache-2.0` on all SystemVerilog, TLA+, C++, and shell sources.
