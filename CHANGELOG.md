# Changelog

All notable changes to `zipsr-silicon` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-27

### Added
- **0-DSP SystemVerilog RTL (`src/zipsr_silicon/rtl/`, 9 modules, Apache-2.0)**:
  - `word392_packer.sv`, `word392_unpacker.sv`: exact 392-bit (49 B / 16 params) masterless wide-word streaming packer/unpacker with 8-beat atomic block-128 dual FP32 scale framing (`23.4375%` SRAM saving vs 512-bit padding).
  - `bf16_sr_unit.sv`: combinational IEEE-754-safe BF16 stochastic rounding (`rem16 > rand16`) preserving `±0`, `±Inf`, signaling/quiet `±NaN`, and nonzero subnormals without flushing to zero.
  - `dyn4_sr_divfree.sv`: division-free shift-add 4-bit preconditioner-space stochastic rounding comparator (`0` `$mul`/`$div`/`$mod`, `0` DSP).
  - `prng_arx_zero_mult.sv`, `prng_wang_hash32.sv`: counter-based shift-add hash PRNGs avoiding 15-bit adjacent-lane LFSR aliasing.
  - `zipsr_sr_top.sv`: integrated streaming BF16 SR + PRNG + 392-bit packer pipeline.
  - `nearsram_checkerboard_ctrl.sv`: 2D 16x16 (256-bank) XOR-skewed checkerboard `1R1W` BRAM bank mapper and conflict telemetry controller.
  - `nearsram_zipsr_hardip_top.sv`: structural Near-SRAM Optimizer Hard-IP top-level wrapper (Verilator `-Wall` lint-clean and Yosys `0-DSP` verified).
- **Formal Verification & C++ Testbench Assets (`src/zipsr_silicon/formal/`, `src/zipsr_silicon/tb/`)**:
  - SymbiYosys proofs (`bf16_sr_formal.sby`, `packer_formal.sby`, `miter_replay.sby`), TLA+ specification (`ZipSRSilicon.tla`), Z3 SMT proof suite (`zipsr_silicon.eda.z3_proofs`), and Verilator C++ testbenches (`tb_zipsr_silicon.cpp`, `tb_nearsram_checkerboard.cpp`).
- **Pure Python/NumPy Reference & Architecture Models (zero mandatory EDA dependencies)**:
  - `zipsr_silicon.core`: bit-exact golden references (`word392`, `bf16_sr`, `dyn4_sr`, `prng`).
  - `zipsr_silicon.models`: cycle-accurate 16x16 checkerboard `1R1W` BRAM simulator (with positive and negative controls), on-chip SRAM capacity model (`3.0625 B/p` streaming vs `5.0625 B/p` resident-BF16-grad worst-case), and LPDDR5X vs HBM3/HBM3E Roofline + Amdahl boundary model.
  - `zipsr_silicon.eda`: `importlib.resources` asset locator and optional EDA runner (`verilator`, `yosys`, `sby`, `z3`, `tlc`) with graceful JSON skip when tools are absent.
- **Dual Console Entrypoints**:
  - `zipsr-silicon-sim`: pure Python/NumPy simulator (`--selftest`, `word392`, `bf16-sr`, `dyn4-sr`, `prng`, `checkerboard`, `sram-capacity`, `roofline`).
  - `zipsr-silicon-verify`: optional EDA/formal verifier (`--probe`, `--lint`, `--yosys`, `--sby`, `--z3`, `--tlc`, `--all`).
- **Engineering Governance**:
  - Frozen `docs/PUBLIC_ABI.json`, `scripts/a2o_checkpatch.py --strict` (`total=0`), `scripts/check_github_actions_pins.py`, `scripts/check_version_sync.py`, and 6 strictly 40-hex SHA-pinned GitHub Actions workflows.
