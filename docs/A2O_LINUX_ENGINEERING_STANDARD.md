# A2O Labs Linux Engineering Standard & `a2o-checkpatch` Specification (v1.0)

This standard defines repository architecture, code-size and complexity budgets, staging quarantine rules, public ABI stability guarantees, coverage/mutation-equivalence testing gates, and the `a2o-checkpatch` static gate for A2O Labs open-source repositories (including `zipsr-adamw`, `zipsr-mlx`, `numdiff-kit`, and `PhysBarrier-WM`).

All external reference benchmarks and Linux kernel anchors below were verified directly against public primary repositories on `2026-12-26`.

---

## 1. Engineering Precedents & Empirical Baseline

### 1.1 Linux Kernel Anchors (`torvalds/linux` `master`)

| Document / Tool | Lines | Principle Mapped to A2O Labs |
| :--- | :---: | :--- |
| [`Documentation/process/coding-style.rst`](https://github.com/torvalds/linux/blob/master/Documentation/process/coding-style.rst) | `1,294` | **Nesting depth `<= 3`**; short single-responsibility functions (`24–48` lines, `5–10` locals); early-return guards instead of deep nesting; comments explain **WHAT / WHY**, not HOW. |
| [`Documentation/process/stable-api-nonsense.rst`](https://github.com/torvalds/linux/blob/master/Documentation/process/stable-api-nonsense.rst) | `204` | **Never break userspace** (`PUBLIC_ABI` and serialized checkpoint/wire formats remain compatible); **never freeze internal APIs** — update all in-repo call sites atomically instead of keeping forwarding shims. |
| [`Documentation/process/submitting-patches.rst`](https://github.com/torvalds/linux/blob/master/Documentation/process/submitting-patches.rst) | `947` | **One logical change per commit**; keep every commit independently buildable and `git bisect`-clean; require DCO `Signed-off-by:` and `Fixes: <12-hex> ("summary")` for bug fixes. |
| [`Documentation/dev-tools/kunit/style.rst`](https://github.com/torvalds/linux/blob/master/Documentation/dev-tools/kunit/style.rst) & [`kselftest.rst`](https://github.com/torvalds/linux/blob/master/Documentation/dev-tools/kselftest.rst) | `214` / `510` | Organize tests by **subsystem and behavior** (`<subsystem>_test`); never name test files after release versions, milestones, or patch rounds. |
| [`Documentation/process/2.Process.rst`](https://github.com/torvalds/linux/blob/master/Documentation/process/2.Process.rst) | `494` | **`drivers/staging/` quarantine discipline**: isolate unverified or immature code with explicit exit criteria and sunset dates; remove expired items rather than polluting core maintenance. |
| [`scripts/checkpatch.pl`](https://github.com/torvalds/linux/blob/master/scripts/checkpatch.pl) | `8,019` | `224` unique rules (`53` `ERROR`, `159` `WARN`, `26` `CHK`); supports repo config, `--strict`, `--ignore`, and clear exit codes (`0` clean, `1` violation, `2` fatal/invocation error). |

### 1.2 Compact High-Signal Python / ML System Benchmarks

| Repository (License · Stars) | Core Package Layout | Public ABI & Internal Boundary Practice | Quarantine / Companion Strategy | Tests (Fossil-Version Ratio) |
| :--- | :--- | :--- | :--- | :---: |
| [`tinygrad/tinygrad`](https://github.com/tinygrad/tinygrad) (`MIT` · `34,315`) | `tinygrad/` (`222` `.py`) | CI enforces `MAX_LINE_COUNT=26500 python sz.py` using Python `tokenize` logical LOC and `tokens/line` density | Experimental scripts live in `extra/` (`471` files), excluded from core budget | `237` (`0 / 237` · `0.00%`) |
| [`ml-explore/mlx`](https://github.com/ml-explore/mlx) (`MIT` · `29,631`) | `python/mlx/` (`32` `.py`) | Thin Python API shell; core tensor/runtime free of high-level model code | Companion repos: `mlx-lm`, `mlx-examples`, `mlx-swift`, `mlx-c`, `mlx-onnx` | `36` (`0 / 36` · `0.00%`) |
| [`pytorch/ao`](https://github.com/pytorch/ao) (`BSD-3-Clause` · `3,054`) | `torchao/` (`374` `.py`) | Clear graduation boundary between stable and prototype domains | `torchao/prototype/` (`234` `.py`, mirrored by `test/prototype/`) | `145` (`0 / 145` · `0.00%`) |
| [`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention) (`MIT` · `6,179`) | `fla/` (`688` `.py`) | Only documented entrypoints and checkpoint formats are frozen; internal helpers migrate atomically | Package split `fla-core` vs full package; deprecated code locked in `legacy/` | `176` (`0 / 176` · `0.00%`) |
| [`triton-lang/triton`](https://github.com/triton-lang/triton) (`MIT` · `20,820`) | `python/triton/` (`119` `.py`) | Top-level `__init__.py` explicitly freezes `__all__` | Experiments live in `python/triton/experimental/`; backends under `third_party/` | `123` (`0 / 123` · `0.00%`) |

Across all five reference repositories (`717` test files combined), **fossil version/patch-named test files account for `0.00%` (`0 / 717`)**.

---

## 2. Canonical Directory Tree, Quantitative Budgets & Quarantine Policy

### 2.1 Single Canonical Subsystem Tree

Each A2O Labs Python repository maintains **at most one** authoritative directory per subsystem (for example, never simultaneously keeping `core/kernels/`, `kernels/`, and `runtime/kernels/`):

```text
src/<pkg>/
├── __init__.py          # Single PUBLIC_ABI export surface (explicit __all__, lazy imports)
├── core/                # [Layer 0] Pure algorithms, state schema, invariants, primitives
├── kernels/             # [Layer 1] Single canonical device kernels tree (Triton/Metal/CUDA/CPU)
├── runtime/             # [Layer 2] Builder, presets, DMA/streams, monitor, EMA orchestration
├── sync/                # [Layer 2] Single canonical delta codec / wire protocol / ring guards
├── distributed/         # [Layer 2] Distributed sharding, controllers, async DCP, paging base
├── losses/              # [Layer 2] Zero-extra-dep PyTorch loss modules exported in __all__
├── integrations/        # [Layer 3] Optional third-party framework adapters (lazy imports)
├── cli/                 # [Layer 3] Thin CLI argument parsing and dispatch
└── staging/             # [Quarantine] Experimental / silicon-pending features (one-way isolated)
```

**Unidirectional Dependency DAG**:

- `Layer 0` (`core`) ← `Layer 1` (`kernels`) ← `Layer 2` (`runtime`, `sync`, `distributed`, `losses`) ← `Layer 3` (`integrations`, `cli`, `testing`) ← `__init__.py`.
- `if TYPE_CHECKING:` type-only imports are exempt from DAG edge checks.
- **No production layer (Layers 0–3) may contain a static AST import pointing into `staging/`.**
- **Temporary compatibility exception (`v0.3.0` sunset)**: top-level `<pkg>/__init__.py`'s `_COMPAT_EXPORTS` string table may lazily resolve deprecated compatibility aliases into `.staging.*` with a `FutureWarning` until `v0.3.0`, after which those aliases are removed.

### 2.2 Quantitative Size & Complexity Budgets

Logical LOC is measured with Python `tokenize`, counting distinct lines containing at least one non-docstring `NAME`, `NUMBER`, `OP`, or `STRING` token. Density is `meaningful_tokens / logical_lines` (preventing line-stuffing bypasses).

| Metric | Soft Limit (`WARN`) | Hard Limit (`ERROR`) | Notes |
| :--- | :---: | :---: | :--- |
| **`core/` file size** | `<= 400` Logical LOC | `<= 600` Logical LOC | Split by orthogonal responsibility if exceeded. |
| **Non-core `.py` file size** | `<= 600` Logical LOC | `<= 800` Logical LOC | Applies to `kernels/`, `runtime/`, `sync/`, `distributed/`, `losses/`, `integrations/`, `cli/`. |
| **Logical token density** | `<= 12.0` tokens/line | `<= 14.0` tokens/line | Prevents compressing multiple statements onto one line to evade LOC limits. |
| **Physical line width** | `<= 100` chars | `<= 120` chars | Enforced automatically by `ruff format` (`100` cols). |
| **Function length** | `<= 60` Logical LOC | `<= 100` Logical LOC | `@triton.jit` / `@triton.autotune` kernels relaxed to `150` / `240`. |
| **Control-flow nesting depth** | `<= 3` | `<= 3` | Flat `elif` chains count at the same level; top-level early-return guards do not add depth; `@triton.jit` relaxed to `<= 4`. |
| **Function local variables** | `<= 10` | `<= 15` | `@triton.jit` fused kernels exempt from local-variable cap. |
| **`if/elif` dispatch chain** | `<= 4` branches | — | Chains of `>= 5` branches on the same discriminant trigger `A2O-W04` (prefer table/dispatch map). |
| **Internal forwarding shims** | `0` | `0` | Modules with `< 60` logical LOC, `0` classes, and no defs outside `__getattr__`/`__dir__` are forbidden outside top-level `__init__.py` and `<= 40`-line namespace package `__init__.py` files. |
| **Core `src/` total budget** | `<= 25,000` LOC (mid-size) | `<= 35,000` LOC (`<= 60–64` files) | Breaches trigger companion-package extraction review. |

### 2.3 `staging/` Quarantine Admission & Sunset Policy

1. **Admission**: Features lacking target-silicon validation (`SM89`/`SM90`/`SM100`/`gfx942`/`M-series`), experimental offloading/storage drivers, or APIs still undergoing breaking iteration live under `src/<pkg>/staging/<feature>/`.
2. **Required Manifest**: Every `src/<pkg>/staging/<feature>/` directory must contain `STAGING_MANIFEST.md` with YAML frontmatter fields:
   - `owner`: responsible maintainer/role
   - `entered_on`: `YYYY-MM-DD`
   - `sunset_date`: `YYYY-MM-DD` (default `entered_on + 90` days; expired manifests fail `A2O-E08`)
   - `silicon_exit_criteria`: explicit hardware + metric gate required for promotion
   - `promotion_target`: destination path under the canonical tree
3. **Expiry Resolution**: Either **promote** (criteria met, tests migrated out of `tests/staging/`, manifest removed) or **purge** (atomic removal of both `src/<pkg>/staging/<feature>/` and `tests/staging/<feature>/`).

### 2.4 Public ABI Freeze & Commit Discipline

- **Frozen userspace**: Only (1) `PUBLIC_ABI` (`__init__.py` `__all__`, public signatures/defaults, documented external integration paths, plugin protocols, and console script contracts) and (2) persisted `state_dict` / checkpoint schema & binary wire formats are permanently frozen.
- **Unfrozen internals**: Internal module paths and private helpers are updated atomically across all in-repo call sites in a single change without leaving forwarding stubs.
- **DCO & atomicity**: Every commit contains one logical change, passes tests independently for `git bisect`, carries `Signed-off-by:` (`git commit -s`), and uses `Fixes: <12-char-sha> ("summary")` for bug fixes.

---

## 3. Single Repo vs Optional Extra vs Companion Repository Criteria

Use these six dimensions to place new features (hitting any split redline moves the code to a companion repository):

| Dimension | Core (`src/<pkg>/`) | Optional Extra (`pyproject.toml`) | Companion Repository |
| :--- | :--- | :--- | :--- |
| **Runtime dependency closure** | Core runtime only (`torch` + optional `triton`) | Heavy third-party stacks kept lazily imported | Completely different or mutually exclusive runtime (e.g., zero-PyTorch `zipsr-mlx`) |
| **Hardware / CI matrix** | Runs on standard CPU + GPU CI per PR | Mocked/contract-tested on CPU, GPU nightly | Requires distinct OS/hardware runner (macOS Metal, browser E2E, robotics simulator) |
| **Change cadence & ABI coupling** | Released in lockstep with core/schema | Tracks external framework drift (`<= 400` LOC/adapter) | Independent release cadence, user base, or orthogonal CLI/tooling |
| **Core LOC budget impact** | Core stays `<= 35,000` LOC | Glue stays `< 15%` of core | Single orthogonal feature `> 2,500` LOC with zero reverse deps from `core/` |
| **License & compliance** | Same license (`Apache-2.0` / `MIT`) | Compatible permissive license | Different license family or restricted harness/data |
| **User mental model** | Available on `pip install <pkg>` | Explicit `pip install <pkg>[extra]` | Separate package name (`zipsr-mlx`, `numdiff-kit`, etc.) |

---

## 4. Test Organization & 4-Gate Equivalence Methodology

### 4.1 Domain-Mirrored Test Tree

```text
tests/
├── conftest.py                 # Pure-stdlib repo_root(), REPO_ROOT, SRC_ROOT helpers
├── cpu/
│   ├── cli/                    # CLI argument parsing and smoke contracts
│   ├── contracts/              # Frozen PUBLIC_ABI, lazy-import, checkpatch, golden checkpoints
│   ├── core/                   # Math equations, rounding bounds, state-machine invariants
│   ├── distributed/            # FSDP2/DTensor/DCP sharding and paging invariants
│   ├── kernels/                # Kernel parity, edge shapes, offline compile checks
│   ├── muon/                   # Orthogonalization and auxiliary state contracts
│   └── sync/                   # Delta codec roundtrips, rollback algebra, layout guards
├── gpu/                        # Domain-mirrored real CUDA/ROCm tests
└── staging/                    # 1:1 mirror of src/<pkg>/staging/
```

Test filenames must describe the **subsystem or invariant**, never release versions, milestones, RC rounds, patch numbers, or wave labels (enforced by `A2O-E05`).

### 4.2 Four-Gate Fossil Test Consolidation Proof

1. **Gate 1 — Pre-Refactor Dual-Dimension Coverage Baseline**: Freeze line + branch coverage with per-test contexts (`pytest tests/cpu --cov=src/<pkg> --cov-branch --cov-context=test --cov-report=json:cov_before.json`).
2. **Gate 2 — Invariant Traceability Matrix**: Map every retired test function to its destination domain test function (or `REDUNDANT_DUPLICATE` only when input equivalence class and assertion strength are both preserved or strengthened). `contracts/` ABI and golden checkpoint tests are append-only.
3. **Gate 3 — Non-Regression Differential Coverage**: Require `LineCov_after >= LineCov_before`, `BranchCov_after >= BranchCov_before`, and zero uncovered regression on retained code lines `L_kept` (preventing denominator-shrink illusions).
4. **Gate 4 — Targeted Mutation Equivalence**: On high-risk modules (`core/` rounding/updates, `sync/` codecs/checksums, fail-closed layout guards, and `PUBLIC_ABI` validation), require killed mutants `M_after ⊇ M_before` and `>= 95.0%` kill rate on safety/fail-closed guards.

---

## 5. `a2o-checkpatch` Static Gate Reference

### 5.1 CLI, Ratchet Baseline & Exit Codes

`scripts/a2o_checkpatch.py` uses **100% Python standard library** (`ast`, `tokenize`, `re`, `tomllib`, `json`, `pathlib`, `argparse`, `datetime`, `sys`).

- `--config .a2o-checkpatch.toml`: package root, layer DAG mapping, `public_abi_snapshot`, `generated_allowlist`, and thresholds.
- `--write-baseline`: record current legacy findings in `.a2o-checkpatch-baseline.json` (monotonic ratchet for existing repositories).
- `--ratchet`: fail (exit `1`) on any **new** violation or any **inflated/stale** baseline entry.
- `--strict`: promote all unexempted `WARN` findings to exit `1` (recommended for new repositories and post-refactor baselines).
- Exit codes: `0` clean / ratchet intact; `1` unexempted violation / ratchet drift / strict warning; `2` fatal fail-closed error (missing or corrupt config/baseline/`PUBLIC_ABI.json`, `SyntaxError`, bare/unknown/expired ignore tag, or forbidden inline ignore on `A2O-E01..E05`).

### 5.2 Rule Catalog (`12` Static Rules + `2` Process Checks)

| Rule ID | Severity | Engine | Definition | Exemption Policy |
| :--- | :---: | :---: | :--- | :--- |
| **`A2O-E01`** | `ERROR` | AST + JSON | Verify top-level `__all__`, public signatures/defaults, plugin API exports, schema v2 constants, and external PR locks against `docs/PUBLIC_ABI.json`. | No inline ignore; update snapshot explicitly only in authorized ABI PRs. |
| **`A2O-E02`** | `ERROR` | AST graph | Enforce unidirectional layer DAG (`src_layer >= tgt_layer`) and forbid static module-level import cycles. | No inline ignore; `if TYPE_CHECKING:` blocks automatically allowed. |
| **`A2O-E03`** | `ERROR` | AST graph | Forbid production Layers 0–3 from importing `staging/`. | No inline ignore; top-level `__init__.py` `_COMPAT_EXPORTS` string table may lazily resolve `.staging.*` until `v0.3.0`. |
| **`A2O-E04`** | `ERROR` | AST + Token | Forbid internal forwarding shims (`logical_loc < 60`, `0` classes, no defs outside `__getattr__`/`__dir__`). | No inline ignore; top-level `__init__.py` and `<= 40`-line namespace `__init__.py` exempt. |
| **`A2O-E05`** | `ERROR` | Path regex | Forbid fossil test filenames under `tests/`. | No inline ignore (ratchet-only during migration). |
| **`A2O-E06`** | `ERROR` | Directory | Single canonical subsystem tree: at most `1` `kernels/` dir and `1` dir across `{sync, delta}` under `src/`. | `tests/` and `staging/<feat>/` excluded. |
| **`A2O-E07`** | `ERROR` | `tokenize` | Hard Logical LOC (`core <= 600`, non-core `<= 800`) and density (`<= 14.0` tokens/line). | Only files containing `# a2o-checkpatch: generated` and listed in `generated_allowlist`. |
| **`A2O-E08`** | `ERROR` | FS + YAML | Every `staging/<feat>/` requires `STAGING_MANIFEST.md` with all 5 required fields and `sunset_date >= today`. | Explicit maintainer extension only (`<= +45` days). |
| **`A2O-W01`** | `WARN` | `tokenize` | Soft Logical LOC (`core > 400`, non-core `> 600`). | Structured ignore tag with `reason` and `expires`. |
| **`A2O-W02`** | `WARN` | AST | Control-flow nesting depth `> 3` (`> 4` for `@triton.jit`/`@triton.autotune`); flat `elif` and top-level guard early-returns excluded. | Structured ignore tag with `reason` and `expires`. |
| **`A2O-W03`** | `WARN` / `ERROR` | AST + Token | Function length `> 60` (`WARN`) / `> 100` (`ERROR`), locals `> 10` (`WARN`) / `> 15` (`ERROR`); `@triton.jit` relaxed to `150`/`240` and unlimited locals. | Structured ignore tag with `reason` and `expires`. |
| **`A2O-W04`** | `WARN` | AST | Consecutive `if/elif` chain `>= 5` branches on the same discriminant variable. | Structured ignore tag with `reason` and `expires`. |
| **`A2O-C01`** | `CHECK` | Git hook | Commit hygiene: DCO `Signed-off-by:`, `<= 72`-char subject, `Fixes: <12-hex>` for bug fixes. | Process check (not run by static script). |
| **`A2O-C02`** | `CHECK` | AST + `mypy` | Public symbol annotations/docstrings and `mypy` strictness. | Process check (`mypy` runs in CI). |

### 5.3 Structured Ignore-Tag Grammar

Allowed exemptions (`A2O-W01..W04`, `A2O-E06..E08` where noted) must use:

```python
# a2o-checkpatch: ignore=<RULE_ID> reason="<concrete technical reason>" expires=YYYY-MM-DD
```

Bare ignores, missing `reason`/`expires`, unknown rule IDs, inline ignores targeting `A2O-E01..E05`, and expired tags (`expires < today`) are hard fail-closed errors (exit `2`).

---

## 6. Public Primary References (`2026-12-26`)

- Linux kernel: [`coding-style.rst`](https://github.com/torvalds/linux/blob/master/Documentation/process/coding-style.rst), [`stable-api-nonsense.rst`](https://github.com/torvalds/linux/blob/master/Documentation/process/stable-api-nonsense.rst), [`submitting-patches.rst`](https://github.com/torvalds/linux/blob/master/Documentation/process/submitting-patches.rst), [`2.Process.rst`](https://github.com/torvalds/linux/blob/master/Documentation/process/2.Process.rst), [`kunit/style.rst`](https://github.com/torvalds/linux/blob/master/Documentation/dev-tools/kunit/style.rst), [`kselftest.rst`](https://github.com/torvalds/linux/blob/master/Documentation/dev-tools/kselftest.rst), [`scripts/checkpatch.pl`](https://github.com/torvalds/linux/blob/master/scripts/checkpatch.pl).
- Python / ML reference repositories: [`tinygrad/tinygrad`](https://github.com/tinygrad/tinygrad), [`ml-explore/mlx`](https://github.com/ml-explore/mlx), [`pytorch/ao`](https://github.com/pytorch/ao), [`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention), [`triton-lang/triton`](https://github.com/triton-lang/triton).
