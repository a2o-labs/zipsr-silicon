# AI Assistance Policy

This repository welcomes carefully reviewed engineering contributions, including patches drafted with AI assistance, subject to the following rules:

1. **Human accountability**: The submitting author is responsible for every line of Python, SystemVerilog, TLA+, C++, formal proof assertions, license compatibility, numerical correctness, and security implications.
2. **Clean-room provenance**: Never copy copyleft code (e.g., GPL/AGPL/LGPL) or proprietary PDK/IP files into this Apache-2.0 repository. Implement interoperability from public specifications and API semantics only.
3. **Disclosure**: Note material AI assistance in the pull request description so reviewers know where to focus verification.
4. **Verification**: All PRs must pass pure-CPU unit and contract tests (`pytest tests/cpu/`), linting and formatting (`ruff check`, `ruff format --check`), static type checking (`mypy src/zipsr_silicon`), strict architecture hygiene (`python3 -B scripts/a2o_checkpatch.py --strict`), version sync (`python3 -B scripts/check_version_sync.py`), and SHA-pinning validation (`python3 -B scripts/check_github_actions_pins.py .github/workflows/*.yml`). Hardware synthesis, formal, or simulation claims must include exact tool versions (`verilator`, `yosys`, `sby`, `z3`) and reproducible commands (`zipsr-silicon-sim`, `zipsr-silicon-verify`) and must never fabricate physical PnR Fmax, area (`mm²`), or power (`mW`).
