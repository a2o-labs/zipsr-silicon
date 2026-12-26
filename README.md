<p align="center">
  <img alt="ZipSR-Silicon — Near-SRAM 0-DSP Optimizer Hard-IP" src="https://raw.githubusercontent.com/a2o-labs/zipsr-silicon/main/assets/banner.svg" width="780">
</p>

<p align="center">
  <a href="https://pypi.org/project/zipsr-silicon/"><img alt="PyPI" src="https://img.shields.io/pypi/v/zipsr-silicon?color=2b6cb0"></a>
  <a href="https://github.com/a2o-labs/zipsr-silicon/actions/workflows/ci-cpu.yml"><img alt="CI" src="https://github.com/a2o-labs/zipsr-silicon/actions/workflows/ci-cpu.yml/badge.svg"></a>
  <a href="https://github.com/a2o-labs/zipsr-silicon/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg"></a>
  <a href="https://arxiv.org/abs/2612.32866"><img alt="arXiv:2612.32866" src="https://img.shields.io/badge/arXiv-2612.32866-b31b1b.svg"></a>
</p>

# ZipSR-Silicon

**Near-SRAM / Memory-Controller Optimizer Hard-IP** — `0-DSP` SystemVerilog RTL (`9` modules), SymbiYosys / Z3 / TLA+ formal specifications, pure-stdlib bit-exact `392`-bit golden reference, `2D 16x16` XOR-checkerboard `1R1W` BRAM conflict simulator, and byte-conserving LPDDR5X vs HBM3/HBM3E Roofline + Amdahl boundary model.

- **License**: Apache-2.0 (`SPDX-License-Identifier: Apache-2.0`)
- **Zero third-party runtime dependencies**: `pip install zipsr-silicon` installs pure Python `>=3.10` stdlib only (`dependencies = []`; zero `numpy`, zero external EDA tools required). All `9` `.sv` RTL modules and `7` formal `.sv`/`.sby`/`.tla` proofs are packaged as read-only wheel data via `importlib.resources`; Verilator C++ testbenches live in top-level `tb/` (source repo & sdist only).
- **Optional formal extra**: `pip install "zipsr-silicon[formal]"` adds `z3-solver>=4.12` for Python SMT proofs.
- **Companion packages**: [`zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw) (CUDA/ROCm Triton) · [`zipsr-mlx`](https://github.com/a2o-labs/zipsr-mlx) (Apple Silicon MLX Metal 3.1) · Paper [`arXiv:2612.32866`](https://arxiv.org/abs/2612.32866).

<p align="center">
  <img alt="ZipSR-Silicon v0.1.0 Architecture and 392-bit SRAM Packing Blueprint" src="https://raw.githubusercontent.com/a2o-labs/zipsr-silicon/main/assets/hero-mechanism.svg" width="840">
</p>

---

## Honest Architectural Positioning & Scientific Boundaries

`zipsr-silicon` adheres strictly to quantitative Amdahl, byte-conservation, and physical-verification boundaries:

1. **Explicitly NOT an "HBM-free datacenter large-batch full-training chip"**:
   - In datacenter large-batch pretraining on HBM3 / HBM3E (`T_tok >= 262,144`, `d_model >= 2048`), baseline mixed-precision AdamW (`28.0 B/p` per-step external traffic) accounts for at most **`0.302%`** of total step time (`0.076%` on HBM3 SXM and `0.072%` on HBM3E at `1M` tokens, `d = 4096`), capping the theoretical Amdahl speedup ceiling at **`<= 1.003x`**.
   - Any narrative claiming optimizer compression eliminates HBM for large-batch datacenter pretraining is mathematically refuted by Amdahl's Law and explicitly rejected here.

2. **Validated Sweet Spot — Independent Near-SRAM / Memory-Controller Optimizer Hard-IP**:
   - Designed to sit adjacent to on-chip SRAM banks or inside an LPDDR5X memory controller, executing masterless BF16 + 4-bit (`NF4` + `Dyn4`) stochastic-rounded updates with **`0` DSPs**, **`0` `$mul/$div/$mod` cells**, and **`0.0%` systolic MAC array contention**.
   - On **LPDDR5X-8533 edge/workstation fine-tuning, on-device continual adaptation, and small-batch on-policy RLVR** (`T_tok <= 2,048`, `d_model <= 2,048`), baseline AdamW optimizer traffic consumes up to **`71.144%`** of total step time. Under strict byte conservation across three explicit memory regimes:
     - **Unfused full-resident (`5.0625 B/p`, state + BF16 grad in SRAM)**: **`3.2578x`** (`38M`, `256 MiB`, `512 tok`), **`1.9932x`** (`38M`, `256 MiB`, `1,024 tok`), **`3.4297x`** (`201M`, `2048 MiB`, `512 tok`), and **`2.0202x`** streaming fallback when `5.0625 B/p` exceeds `85%` of `1024 MiB` (`201M`, `512 tok`).
     - **Unfused with DRAM-streamed BF16 gradient (`3.0625 B/p` SRAM + `2.0 B/p` ext grad)**: **`2.9466x`** (`201M`, `1024 MiB`, `512 tok`) and **`1.9826x`** (`201M`, `1024 MiB`, `1,024 tok`).
     - **Layer-fused `micro_batches=1` (`3.0625 B/p` SRAM, transient gradient consumed on-the-fly)**: **`3.4475x`** (`201M`, `1024 MiB`, `512 tok`) and **`2.1395x`** (`201M`, `1024 MiB`, `1,024 tok`).
     - **Both-fit-SRAM control (`38M`, `1024 MiB`, `512 tok`)**: baseline AdamW uses on-chip SRAM bandwidth (`16.0 B/p`), yielding an honest **`1.0204x`** speedup (no false DRAM penalty).
   - **Apples-to-apples capacity vs. external traffic (never conflated)**:
     - Resident on-chip SRAM trainable parameter capacity multiplier: **`5.2245x`** (`16.0 -> 3.0625 B/p` layer-fused), **`4.5714x`** (`14.0 -> 3.0625 B/p` resident-state-only), and **`3.1605x`** (`16.0 -> 5.0625 B/p` honest worst-case with resident BF16 gradients).
     - External off-chip per-step optimizer traffic compression (streaming fallback): **`3.4462x`** (`28.0 -> 8.125 B/p`).

3. **Zero Fabricated Silicon PPA or Post-PnR Fmax**:
   - The `1.0 GHz` clock used in bandwidth tables (`256 banks x 49 B @ 1.0 GHz = 12,544.0 GB/s` read, `25,088.0 GB/s` `1R1W` total) is strictly a **normalized architectural reference rate (`GB/s per GHz`)**, **NOT** a physical post-PnR signed-off Fmax claim.
   - No Vivado post-route Fmax, ASIC silicon area (`mm²`), or power (`mW`) figures are claimed anywhere in this repository because no standard-cell PDK (`sky130` / `asap7`) place-and-route flow has been executed. Only directly observed Yosys `0.62` cell / Xilinx (`-noiopad`) LUT / ECP5 LUT4 / FF (including `$_SDFF*`) / `0`-DSP synthesis counts are reported.

4. **Verification & Synthesis Scope Transparency**:
   - **Synthesis scope**: `nearsram_zipsr_hardip_top.sv` synthesizes the `16`-lane XOR-checkerboard `1R1W` address/conflict controller plus a **single-channel `0`-DSP quantization/unpack/pack/8-beat-staging-FIFO slice** (excluding the external `49.0 MiB` 256-bank SRAM macro and host FP32 momentum EMA/rsqrt arithmetic).
   - **Zero-waiver RTL lint**: all `9/9` SystemVerilog modules pass `verilator --lint-only -Wall` with **`0` warnings and `0` `lint_off` pragmas**.
   - **Cycle-accurate Verilator verification**: all `3` top-level C++ testbenches (`tb/tb_zipsr_silicon.cpp`, `tb/tb_nearsram_checkerboard.cpp`, `tb/tb_nearsram_hardip_top.cpp`) verify bit-exact Python-vs-RTL parity across all leaf datapaths, `16,384` checkerboard positive + negative cycles, dual lossless top-level scale modes (`recompute_scale_mode=0` passthrough & `recompute_scale_mode=1` 8-beat staging FIFO preserve/override) under random `bram_wr_ready` backpressure stalls, and `prng_wang_hash32` diagonal/transpose asymmetry (`64/64` unique diagonal, `0` transpose collisions).
   - **Formal & mutation verification**: `3/3` SymbiYosys proofs (`bf16_sr_formal.sby` unbounded `prove`, `packer_formal.sby` `depth 20` on `abc bmc3` + `aigsmt z3` checking all `8` beats `0..7` of `out_word392[391:0]`, and `miter_replay.sby` stateless combinational replay equivalence on `zipsr_sr_top`), `4/4` Z3 SMT proofs (`unbiasedness_and_neg_ge`, `special_values`, `lfsr_alias_rejection`, `wang_asymmetry`), `2` TLA+ safe proofs, and **`22/22` (`12` RTL/SBY/Z3/Yosys + `10` TLA+) unshadowed negative-control mutants** with exact matched assertion/invariant labels.
   - Physical open-PDK place-and-route and full multi-channel SRAM macro integration remain open future milestones.

---

## Installation & Quickstart

```bash
# Pure Python stdlib install (zero third-party runtime packages, zero EDA required)
pip install zipsr-silicon

# Optional: include Python Z3 bindings for SMT proofs
pip install "zipsr-silicon[formal]"
```

### Pure-CPU Simulation CLI (`python -I -B -m zipsr_silicon` / `zipsr-silicon-sim`)

```bash
# Isolated zero-dependency self-test
python -I -B -m zipsr_silicon --selftest

# Complete pure-CPU golden reference + architecture model self-test
zipsr-silicon-sim --selftest

# Individual golden reference & hardware architecture subcommands
zipsr-silicon-sim word392
zipsr-silicon-sim bf16-sr
zipsr-silicon-sim dyn4-sr
zipsr-silicon-sim prng --steps 1024 --lanes 32
zipsr-silicon-sim checkerboard
zipsr-silicon-sim sram-capacity
zipsr-silicon-sim roofline
```

### Optional EDA / Formal Verification CLI (`zipsr-silicon-verify`)

```bash
# Probe installed optional EDA tools (verilator, yosys, sby, z3, tlc) and packaged assets
zipsr-silicon-verify --probe

# Run available EDA / formal checks (gracefully skips missing tools with structured JSON)
zipsr-silicon-verify --all
```

---

## Key Verified Architectural Results

### 1. Exact `392`-Bit Wide-Word Geometry & Apples-to-Apples On-Chip SRAM Capacity

Each `392`-bit (`49 B`) masterless wide word carries **16 parameters per beat** (`32 B` BF16 weights + `8 B` `m4` nibbles + `8 B` `v4` nibbles + `1 B` amortized dual FP32 block-128 scale; `8` beats = `392 B` per block-128; `64` beats = `3,136 B` vs `4,096 B` for a `32x32` tile = **`23.4375%`** SRAM saved vs `512`-bit power-of-two padding).

| Baseline Resident Optimizer State | Baseline (`B/p`) | ZipSR Layer-Fused (`3.0625 B/p`) | ZipSR 512b Padded (`4.0 B/p`) | Honest Worst-Case: Resident BF16 Grad (`5.0625 B/p`) | Layer-Fused SRAM Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed-Precision AdamW Resident (`W+master+m+v`) | `14.0` | **`4.5714x`** | `3.5x` | `2.7654x` | `78.125%` |
| Standard Mixed-Precision AdamW (`+BF16 g`) | `16.0` | **`5.2245x`** | `4.0x` | **`3.1605x`** | `80.8594%` |
| Mixed-Precision AdamW (`+FP32 g`) | `18.0` | `5.8776x` | `4.5x` | `3.5556x` | `82.9861%` |
| Bucketed Distributed AdamW | `20.0` | `6.5306x` | `5.0x` | `3.9506x` | `84.6875%` |
| Unfused Double-Buffered Grad/Bucket | `24.0` | `7.8367x` | `6.0x` | `4.7407x` | `87.2396%` |

- **External per-step traffic compression** (reported separately from resident SRAM capacity): **`3.4462x`** (`28.0 -> 8.125 B/p` off-chip read+write).
- An external `256`-bank (`16x16`) x `4,096`-word x `392`-bit macro occupies **`49.0 MiB`** and stores `16.7772M` trainable parameters (equivalent to `256.0 MiB` under `16.0 B/p` AdamW).

### 2. 2D `16x16` XOR-Checkerboard `1R1W` BRAM Mapping (Positive + Negative Controls)

Each lane maps `(r, c)` with four 2-input XOR gates (zero multipliers):
- `bank_y = r[3:0]`
- `bank_x = { (r[1:0] ^ c[3:2]), (c[1:0] ^ r[3:2]) }`
- `color  = r[0] ^ c[0]` (`128` White + `128` Black strictly disjoint banks)
- `TILE_4X4` dual-issue requires `4`-word alignment (`base_row[1:0] == 0 && base_col[1:0] == 0`), enforced explicitly by `tile4x4_unaligned` in `nearsram_checkerboard_ctrl.sv` (single read+write stream controller).

| Control Group | Pattern / Configuration | Result |
| --- | --- | --- |
| Positive (`10,240` cycles each) | `ROW`, `COL_TRANSPOSE`, `TILE_4X4` (16-wide, aligned, XOR skew ON) | **`0` bank conflicts, `0` channel conflicts** |
| Positive (`10,249` cycles, `L=9`) | `STREAM_392B_RMW` (`163,840` words / `2.62M` params, `1R1W`) | **`0` conflicts, `0` 392-bit mismatches** |
| Positive (`10,240` cycles) | Concurrent GEMM (White) + Optimizer `1R1W` RMW (Black) | **`0` dual-read port conflicts** |
| Negative Control 1 | `COL_TRANSPOSE` with XOR skew disabled (`bank_x = c`) | **`0.9375`** channel conflict rate (`100%` cycles) |
| Negative Control 2 | `TILE_4X4` with XOR skew disabled | **`0.75`** channel conflict rate |
| Negative Control 3 | Single-port `1RW` BRAM under `L=128` pipelined RMW | **`6,144`** port conflicts (`0.6` conflict cycle rate) |
| Negative Control 4 | Concurrent GEMM + Optimizer without White/Black partition | **`32,768`** dual-read port conflicts (`1.0` cycle rate) |

### 3. Byte-Conserving LPDDR5X-8533 vs HBM3/HBM3E Roofline (`eta_compute=0.5`, `eta_bw=0.8`)

Model parameter counts follow the Transformer trunk formula `12 * L * d_model^2` (excluding vocabulary embeddings); non-recomputed activation traffic (`8 * L * T_tok * d_model`) is matched consistently with non-recomputed `6 * N * T_tok` FLOPs. On-chip SRAM sizes are binary `MiB` (`85%` usable budget).

| Hardware Tier | Model (`Params`) | `T_tok` | Fit (`AdamW / 3.06 / 5.06`) | Baseline `opt` Share | Unfused Resident (`5.0625 B/p`) | Unfused DRAM-Grad (`2 B/p` ext) | Layer-Fused `mb=1` (`3.0625 B/p`) |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: |
| LPDDR5X-8533 128b (`256 MiB`) | `d=512` (`37.75M`) | `512` | `No / Yes / Yes` | `69.599%` | **`3.2578x`** | `3.2578x` | `3.2578x` |
| LPDDR5X-8533 128b (`256 MiB`) | `d=512` (`37.75M`) | `1,024` | `No / Yes / Yes` | `50.04%` | **`1.9932x`** | `1.9932x` | `1.9932x` |
| LPDDR5X-8533 256b (`1024 MiB` Chiplet) | `d=512` (`37.75M`) | `512` | `Yes / Yes / Yes` | `2.468%` | **`1.0204x`** | `1.0204x` | `1.0204x` |
| LPDDR5X-8533 256b (`1024 MiB` Chiplet) | `d=1024` (`201.33M`) | `512` | `No / Yes / No` | `71.144%` | **`2.0202x`** | **`2.9466x`** | **`3.4475x`** |
| LPDDR5X-8533 256b (`1024 MiB` Chiplet) | `d=1024` (`201.33M`) | `1,024` | `No / Yes / No` | `53.373%` | **`1.6099x`** | **`1.9826x`** | **`2.1395x`** |
| LPDDR5X-8533 512b (`2048 MiB` Unified) | `d=1024` (`201.33M`) | `512` | `No / Yes / Yes` | `71.144%` | **`3.4297x`** | `3.4297x` | `3.4297x` |
| LPDDR5X-8533 256b (`1024 MiB` Chiplet) | `d=2048` (`1,207.96M`) | `1,024` | `No / No / No` | `55.212%` | **`1.6445x`** | `1.6445x` | `1.6445x` |
| HBM3E (`1024 MiB` SRAM) | `d=1024` (`201.33M`) | `1,024` | `No / Yes / No` | `40.711%` | `1.4064x` | `1.6078x` | `1.6178x` |
| HBM3 SXM (`512 MiB` SRAM) | `d=4096` (`6,442.45M`) | `262,144` | `No / No / No` | **`0.302%`** | `1.0022x` | `1.0022x` | `1.0022x` |
| HBM3E (`1024 MiB` SRAM) | `d=4096` (`6,442.45M`) | `1,048,576` | `No / No / No` | **`0.072%`** | `1.0005x` | `1.0005x` | `1.0005x` |

### 4. Yosys `0.62` Synthesis Audit (`9/9` Modules, `-noiopad`, `$_SDFF*` Counted, `0` `$mul/$div/$mod`, `0` DSP)

| SystemVerilog Module | Generic Cells (FF) | Xilinx `-noiopad` LUT / FF / DSP | ECP5 LUT4 / FF / DSP | `$mul`/`$div`/`$mod` |
| --- | ---: | ---: | ---: | ---: |
| `word392_packer` | `1,201` (`532`) | `210 / 532 / 0` | `387 / 532 / 0` | `0` |
| `word392_unpacker` | `554` (`520`) | `14 / 520 / 0` | `39 / 520 / 0` | `0` |
| `bf16_sr_unit` | `238` (`0`) | `48 / 0 / 0` | `59 / 0 / 0` | `0` |
| `dyn4_sr_divfree` | `1,158` (`153`) | `312 / 153 / 0` | `281 / 153 / 0` | `0` |
| `prng_arx_zero_mult` | `3,452` (`0`) | `1,151 / 0 / 0` | `1,707 / 0 / 0` | `0` |
| `prng_wang_hash32` | `3,780` (`0`) | `1,213 / 0 / 0` | `2,391 / 0 / 0` | `0` |
| `zipsr_sr_top` | `4,892` (`532`) | `1,424 / 532 / 0` | `2,072 / 532 / 0` | `0` |
| `nearsram_checkerboard_ctrl` | `4,403` (`68`) | `1,379 / 68 / 0` | `293 / 68 / 0` | `0` |
| `nearsram_zipsr_hardip_top` | `17,564` (`4,546`) | `4,733 / 4,546 / 0` | `5,180 / 4,458 / 0` | `0` |

> Synthesis scope of `nearsram_zipsr_hardip_top`: `16`-lane checkerboard address/conflict controller + single-channel `0`-DSP quantization/unpack/pack/8-beat-staging-FIFO slice (`8 x 392b = 3,136` FIFO payload bits plus aligned control/metadata registers). Excludes the external `49.0 MiB` 256-bank SRAM macro and host FP32 momentum arithmetic.

---

## Package Layout

```text
zipsr-silicon/
├── src/zipsr_silicon/
│   ├── __init__.py      # Frozen lazy public API (docs/PUBLIC_ABI.json)
│   ├── __main__.py      # python -I -B -m zipsr_silicon --selftest
│   ├── py.typed
│   ├── core/            # Layer 0: pure-stdlib word392, bf16_sr, dyn4_sr, prng, golden_ref
│   ├── sim/             # Layer 1: pure-stdlib checkerboard BRAM, sram_capacity, roofline
│   ├── eda/             # Layer 2: importlib.resources asset locator & optional EDA/Z3 runner
│   ├── cli/             # Layer 3: zipsr-silicon-sim & zipsr-silicon-verify
│   ├── rtl/             # 9 synthesizable 0-DSP SystemVerilog modules (Apache-2.0, zero lint_off)
│   └── formal/          # 3 SymbiYosys proofs (.sby/.sv) + ZipSRSilicon.tla
├── tb/                  # 3 Verilator C++ testbenches (source repo & sdist only; excluded from wheel)
├── scripts/             # check_tla.sh, run_rtl_formal_mutants.py, governance & ABI scripts
└── tests/
    ├── cpu/             # Pure-stdlib CPU tests (zero numpy, zero EDA)
    └── eda/             # Optional @pytest.mark.eda hardware verification tests
```

## License & Citation

Licensed under the [Apache License, Version 2.0](LICENSE). See [CITATION.cff](CITATION.cff) for BibTeX/CFF citation details.
