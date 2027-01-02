# Changelog

All notable changes to `zipsr-silicon` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2027-01-02

> **Status: `READY_PENDING_SILICON`** — Pure-stdlib selftest, ABI contract, and cleanroom RTL/formal packaging are verified locally; full `yosys`/`verilator` toolchain synthesis and simulation sign-off on Open-PDK targets is deferred to the `v0.3.5` cycle.

### Added & Changed
- **0-DSP Muon & 3D/TDM RTL expansion (`14` packaged `.sv` modules, `34` public exports):** added `UE8M0`/INT8-RTN/`CWD` RTL, golden reference, SBY/Z3 proofs, mutant checks, Open-PDK scaffold, and `ppa_report.v1` parser (preserving `docs/PUBLIC_ABI.json` export contract and `baseline_commit` anchor).
- **Brand, social preview & CI hardening:** migrated metadata/URLs to `ZipSR/zipsr-silicon`, refreshed evergreen social preview OG header and clean hero/banner SVGs (`v0.2.0`), added `dependabot.yml`, and pinned `ref: ${{ inputs.tag_name || github.ref }}` on both `actions/checkout` steps in `.github/workflows/release.yml` for deterministic `workflow_dispatch` tag rebuilds.
- **Verification:** `scripts/check_version_sync.py` (`ok: true`), `scripts/a2o_checkpatch.py --strict` (`total=0`), and `python -m zipsr_silicon --selftest` (`ok: true`, `14` RTL modules, `34` exports, `1,024` packed-word vectors `mismatches=0`).

## [0.1.0] - 2026-12-27

### Added
- **0-DSP SystemVerilog RTL (`src/zipsr_silicon/rtl/`, 9 modules, Apache-2.0, zero-waiver `-Wall` lint-clean)**:
  - `word392_packer.sv`, `word392_unpacker.sv`: exact 392-bit (49 B / 16 params) masterless wide-word streaming packer/unpacker with full ready/valid backpressure (`out_ready`), aligned `out_beat_idx`/`out_scale_byte`, shared `pack_nibbles64` datapath, and in-place scale passthrough + 8-beat atomic block-128 commit (`23.4375%` SRAM saving vs 512-bit padding).
  - `bf16_sr_unit.sv`: combinational IEEE-754-safe BF16 stochastic rounding (`rem16 > rand16`) preserving `±0`, `±Inf`, signaling/quiet `±NaN`, subnormals without silent flush, and IEEE overflow from max normal to `±Inf`.
  - `dyn4_sr_divfree.sv`: division-free shift-add 4-bit preconditioner-space stochastic rounding comparator (`0` `$mul`/`$div`/`$mod`, `0` DSP).
  - `prng_arx_zero_mult.sv`, `prng_wang_hash32.sv`: counter-based shift-add hash PRNGs avoiding 15-bit adjacent-lane LFSR aliasing, with asymmetric golden-ratio addition chain in `prng_wang_hash32.sv` eliminating diagonal and transpose collisions.
  - `zipsr_sr_top.sv`: integrated streaming BF16 SR + PRNG + 392-bit packer slice exposing high 16-bit `rand16_aux_out` (`hash32[31:16]`) as an independent PRNG domain for `dyn4_sr_divfree`.
  - `nearsram_checkerboard_ctrl.sv`: 2D 16x16 (256-bank) XOR-skewed checkerboard `1R1W` BRAM bank mapper with `tile4x4_unaligned` 4-word alignment guard and conflict telemetry.
  - `nearsram_zipsr_hardip_top.sv`: dual-mode (Mode 0 in-place scale passthrough + Mode 1 8-beat block-128 FIFO scale reassembly/override) Near-SRAM Optimizer Hard-IP slice with full end-to-end `bram_rd_ready` backpressure and 1-cycle aligned SR metadata registers.
- **Formal Verification & Source/Sdist Testbench Assets (`src/zipsr_silicon/formal/`, `tb/`, `scripts/`)**:
  - SymbiYosys proofs (`bf16_sr_formal.sby`, `packer_formal.sby` depth 20 across all 8 beats, `miter_replay.sby`), TLA+ specification (`ZipSRSilicon.tla`) + portable `scripts/check_tla.sh`, Z3 SMT proof suite (`zipsr_silicon.eda.z3_proofs` incl. diagonal/transpose asymmetry), `scripts/run_rtl_formal_mutants.py` (`12` exact-label RTL/SBY/Z3/Yosys mutants + `10` TLA+ mutants = `22/22`), and 3 Verilator C++ testbenches (`tb_zipsr_silicon.cpp`, `tb_nearsram_checkerboard.cpp`, `tb_nearsram_hardip_top.cpp` in source repo and sdist only, excluded from wheels).
- **Zero-Dependency Pure Python Stdlib Reference & Simulators (`dependencies = []`)**:
  - `zipsr_silicon.core`: `word392.py`, `bf16_sr.py`, `dyn4_sr.py`, `prng.py`, `golden_ref.py`.
  - `zipsr_silicon.sim`: `checkerboard_bram.py`, `sram_capacity.py` (apples-to-apples `5.2245x` / `4.5714x` / `3.1605x` resident multipliers + separate `3.4462x` external traffic compression, binary `sram_mib`), `roofline.py` (byte-conserving `LPDDR5X-8533` vs `HBM3`/`HBM3E` Roofline with on-chip AdamW baseline parity and 3 explicit ZipSR regimes).
  - `zipsr_silicon.eda`: `importlib.resources` read-only asset locator and optional EDA runner (`verilator`, `yosys` with `$_SDFF` + `-noiopad`, `sby`, `z3`, `tlc`) with graceful JSON skip.
- **Dual Console Entrypoints + Module Execution**:
  - `python -m zipsr_silicon --selftest` / `zipsr-silicon-sim` and `zipsr-silicon-verify`.
- **Engineering Governance**:
  - Frozen `docs/PUBLIC_ABI.json`, `scripts/a2o_checkpatch.py --strict` (`total=0`), `scripts/check_github_actions_pins.py`, `scripts/check_version_sync.py`, separated `tests/cpu/` vs `tests/eda/`, and 6 strictly 40-hex SHA-pinned GitHub Actions workflows (including Ubuntu `yosys + verilator + z3` CI job).
