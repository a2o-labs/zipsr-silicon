# ZipSR-Silicon

**Near-SRAM / Memory-Controller Optimizer Hard-IP** — `0-DSP` SystemVerilog RTL (`9` modules), SymbiYosys / Z3 / TLA+ formal specifications, bit-exact `392`-bit golden reference, `2D 16x16` XOR-checkerboard `1R1W` BRAM conflict simulator, and LPDDR5X vs HBM3/HBM3E Roofline + Amdahl boundary model.

- **License**: Apache-2.0 (`SPDX-License-Identifier: Apache-2.0`)
- **Zero mandatory EDA runtime dependencies**: `pip install zipsr-silicon` installs pure Python + `numpy>=1.24` only (all 9 `.sv` RTL modules, formal `.sv`/`.sby`/`.tla` proofs, and C++ testbenches are bundled as read-only package data via `importlib.resources`).
- **Companion packages**: [`zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw) (CUDA/ROCm Triton) · [`zipsr-mlx`](https://github.com/a2o-labs/zipsr-mlx) (Apple Silicon MLX Metal 3.1) · Paper [`arXiv:2612.32866`](https://arxiv.org/abs/2612.32866).

---

## Honest Architectural Positioning & Scientific Boundaries

`zipsr-silicon` adheres strictly to quantitative Amdahl and physical-verification boundaries:

1. **Explicitly NOT an "HBM-free datacenter large-batch full-training chip"**:
   - In datacenter large-batch pretraining on HBM3 / HBM3E (`T_tok >= 262,144`, `d_model >= 2048`), baseline mixed-precision AdamW (`28.0 B/p` per-step external traffic) accounts for at most **`0.302%`** of total step time (`<= 0.076%` at `1M` tokens, `d = 4096`), capping the theoretical Amdahl speedup ceiling at **`<= 1.003x`**.
   - Any narrative claiming optimizer compression eliminates HBM for large-batch datacenter pretraining is mathematically refuted by Amdahl's Law and explicitly rejected here.

2. **Validated Sweet Spot — Independent Near-SRAM / Memory-Controller Optimizer Hard-IP**:
   - Designed to sit adjacent to on-chip SRAM banks or inside an LPDDR5X memory controller, executing masterless BF16 + 4-bit (`NF4` + `Dyn4`) stochastic-rounded updates with **`0` DSPs**, **`0` `$mul/$div/$mod` cells**, and **`0.0%` systolic MAC array contention**.
   - On **LPDDR5X edge/workstation fine-tuning, on-device continual adaptation, and small-batch on-policy RLVR** (`T_tok <= 2,048`, `d_model <= 2,048`), baseline AdamW optimizer traffic consumes **`33.369%–71.942%`** of total step time. Near-SRAM Hard-IP delivers **`1.99x–3.4475x`** end-to-end step speedup (`1.9932x–2.1395x` on `1,024`-token SRAM-resident unlock cases; up to `3.4475x` at `512` tokens), cuts external streaming optimizer traffic by **`3.4462x`** (`28.0 -> 8.125 B/p`, or **`0.0 B/p`** external when SRAM-resident), and multiplies on-chip SRAM trainable parameter capacity by **`5.2245x`** vs `16.0 B/p` (`9.1429x` vs `28.0 B/p`; honest worst-case **`3.1605x`** at `5.0625 B/p` when BF16 gradients remain SRAM-resident).

3. **Zero Fabricated Silicon PPA or Post-PnR Fmax**:
   - The `1.0 GHz` clock used in bandwidth tables (`256 banks x 49 B @ 1.0 GHz = 12,544.0 GB/s` read, `25,088.0 GB/s` `1R1W` total) is strictly a **normalized architectural reference rate (`GB/s per GHz`)**, **NOT** a physical post-PnR signed-off Fmax claim.
   - No Vivado post-route Fmax, ASIC silicon area (`mm²`), or power (`mW`) figures are claimed anywhere in this repository because no standard-cell PDK (`sky130` / `asap7`) place-and-route flow has been executed. Only directly observed Yosys `0.62` cell / Xilinx LUT / ECP5 LUT4 / FF / `0`-DSP synthesis counts are reported.

4. **Verification Scope Transparency**:
   - The 7 core datapath SystemVerilog modules (`word392_packer`, `word392_unpacker`, `bf16_sr_unit`, `dyn4_sr_divfree`, `prng_arx_zero_mult`, `prng_wang_hash32`, `zipsr_sr_top`) and `nearsram_checkerboard_ctrl` are cycle-accurately verified in Verilator `5.048`, with SymbiYosys/Z3/TLA+ formal proofs covering BF16 SR unbiasedness, special values, 392-bit framing, replay determinism, and LFSR shift-1 alias rejection.
   - `nearsram_zipsr_hardip_top.sv` is a structural integration wrapper verified with Verilator `--lint-only -Wall` (`0` warnings) and Yosys `0.62` `0-DSP` synthesis across all 4 flows; full multi-block top-level SystemVerilog integration testbenching and physical open-PDK place-and-route remain open future milestones.

---

## Installation & Quickstart

```bash
# Pure Python/NumPy install (zero external EDA tools required)
pip install zipsr-silicon

# Optional: include Python Z3 bindings for SMT proofs
pip install "zipsr-silicon[eda]"
```

### Pure-CPU Simulation CLI (`zipsr-silicon-sim`, zero EDA required)

```bash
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

### 1. Exact `392`-Bit Wide-Word Geometry & On-Chip SRAM Capacity Multiplier

Each `392`-bit (`49 B`) masterless wide word carries **16 parameters per beat** (`32 B` BF16 weights + `8 B` `m4` nibbles + `8 B` `v4` nibbles + `1 B` amortized dual FP32 block-128 scale; `8` beats = `392 B` per block-128; `64` beats = `3,136 B` vs `4,096 B` for a `32x32` tile = **`23.4375%`** SRAM saved vs `512`-bit power-of-two padding).

| Baseline Optimizer State | Baseline (`B/p`) | ZipSR Streaming Grad (`3.0625 B/p`) | ZipSR 512b Padded (`4.0 B/p`) | Honest Worst-Case: Resident BF16 Grad (`5.0625 B/p`) | Streaming SRAM Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed-Precision AdamW Resident (`W+master+m+v`) | `14.0` | `4.5714x` | `3.5x` | `2.7654x` | `78.125%` |
| Standard Mixed-Precision AdamW (`+BF16 g`) | `16.0` | **`5.2245x`** | `4.0x` | **`3.1605x`** | `80.8594%` |
| Mixed-Precision AdamW (`+FP32 g`) | `18.0` | `5.8776x` | `4.5x` | `3.5556x` | `82.9861%` |
| Bucketed Distributed AdamW | `20.0` | `6.5306x` | `5.0x` | `3.9506x` | `84.6875%` |
| Unfused Double-Buffered Grad/Bucket | `24.0` | `7.8367x` | `6.0x` | `4.7407x` | `87.2396%` |
| Traditional High-Overhead State | `28.0` | **`9.1429x`** | `7.0x` | `5.5309x` | `89.0625%` |

A single `256`-bank (`16x16`) x `4,096`-word x `392`-bit macro occupies **`49.0 MiB`** and stores `16.7772M` trainable parameters (equivalent to `256.0 MiB` under `16.0 B/p` AdamW).

### 2. 2D `16x16` XOR-Checkerboard `1R1W` BRAM Mapping (Positive + Negative Controls)

Each lane maps `(r, c)` with four 2-input XOR gates (zero multipliers):
- `bank_y = r[3:0]`
- `bank_x = { (r[1:0] ^ c[3:2]), (c[1:0] ^ r[3:2]) }`
- `color  = r[0] ^ c[0]` (`128` White + `128` Black strictly disjoint banks)

| Control Group | Pattern / Configuration | Result |
| --- | --- | --- |
| Positive (`10,240` cycles each) | `ROW`, `COL_TRANSPOSE`, `TILE_4X4` (16-wide, XOR skew ON) | **`0` bank conflicts, `0` channel conflicts** |
| Positive (`10,249` cycles, `L=9`) | `STREAM_392B_RMW` (`163,840` words / `2.62M` params, `1R1W`) | **`0` conflicts, `0` 392-bit mismatches** |
| Positive (`10,240` cycles) | Concurrent GEMM (White) + Optimizer `1R1W` RMW (Black) | **`0` dual-read port conflicts** |
| Negative Control 1 | `COL_TRANSPOSE` with XOR skew disabled (`bank_x = c`) | **`0.9375`** channel conflict rate (`100%` cycles) |
| Negative Control 2 | `TILE_4X4` with XOR skew disabled | **`0.75`** channel conflict rate |
| Negative Control 3 | Single-port `1RW` BRAM under `L=128` pipelined RMW | **`6,144`** port conflicts (`0.6` conflict cycle rate) |
| Negative Control 4 | Concurrent GEMM + Optimizer without White/Black partition | **`32,768`** dual-read port conflicts (`1.0` cycle rate) |

### 3. LPDDR5X vs HBM3/HBM3E Roofline & Amdahl Boundary (`eta_compute=0.5`, `eta_bw=0.8`)

| Regime | Hardware Tier | Model (`Params`) | `AdamW / ZipSR` SRAM Fit (85%) | Baseline `opt` Share | Amdahl Ceiling | Near-SRAM Hard-IP Speedup |
| --- | --- | --- | :---: | ---: | ---: | ---: |
| Small-Batch (`1,024` tok) | LPDDR5X-8533 128b (`256 MB` SRAM) | `d=512` (`37.75M`) | `No / Yes` | `50.04%` | `2.0016x` | **`1.9932x`** (`0 B/p` ext) |
| Small-Batch (`1,024` tok) | LPDDR5X-8533 256b (`1 GB` SRAM) | `d=1024` (`201.33M`) | `No / Yes` | `53.373%` | `2.1447x` | **`2.1395x`** (`0 B/p` ext) |
| Small-Batch (`1,024` tok) | LPDDR5X-8533 256b (`1 GB` SRAM) | `d=2048` (`1,207.96M`) | `No / No` (stream) | `55.212%` | `2.2327x` | **`1.6445x`** (`8.125 B/p` ext) |
| Small-Batch (`1,024` tok) | HBM3E (`1 GB` SRAM) | `d=1024` (`201.33M`) | `No / Yes` | `40.711%` | `1.6866x` | **`1.6178x`** |
| Pretraining (`1,048,576` tok) | HBM3 SXM | `d=4096` (`6,442.45M`) | `No / No` | **`0.076%`** | `1.0008x` | `1.0005x` (Amdahl ceiling) |
| Pretraining (`1,048,576` tok) | HBM3E | `d=4096` (`6,442.45M`) | `No / No` | **`0.072%`** | `1.0007x` | `1.0005x` (Amdahl ceiling) |

### 4. Yosys `0.62` Synthesis Audit (`9/9` Modules, `0` `$mul/$div/$mod`, `0` DSP)

| SystemVerilog Module | Generic Cells | Xilinx LUT / FF / DSP | ECP5 LUT4 / FF / DSP | `$mul`/`$div`/`$mod` |
| --- | ---: | ---: | ---: | ---: |
| `word392_packer` | `900` | `165 / 532 / 0` | `350 / 532 / 0` | `0` |
| `word392_unpacker` | `539` | `12 / 509 / 0` | `14 / 509 / 0` | `0` |
| `bf16_sr_unit` | `238` | `48 / 0 / 0` | `59 / 0 / 0` | `0` |
| `dyn4_sr_divfree` | `1,158` | `312 / 153 / 0` | `281 / 153 / 0` | `0` |
| `prng_arx_zero_mult` | `3,452` | `1,151 / 0 / 0` | `1,707 / 0 / 0` | `0` |
| `prng_wang_hash32` | `4,993` | `1,730 / 0 / 0` | `2,864 / 0 / 0` | `0` |
| `zipsr_sr_top` | `4,590` | `1,351 / 532 / 0` | `1,953 / 532 / 0` | `0` |
| `nearsram_checkerboard_ctrl` | `4,397` | `1,386 / 68 / 0` | `289 / 68 / 0` | `0` |
| `nearsram_zipsr_hardip_top` | `10,692` | `2,973 / 1,262 / 0` | `2,259 / 1,173 / 0` | `0` |

---

## Package Layout

```text
src/zipsr_silicon/
├── __init__.py          # Frozen lazy public API (docs/PUBLIC_ABI.json)
├── py.typed
├── core/                # Layer 0: word392, bf16_sr, dyn4_sr, prng (pure Python/NumPy)
├── models/              # Layer 1: checkerboard BRAM, sram_capacity, roofline
├── eda/                 # Layer 2: importlib.resources asset locator & optional EDA/Z3 runner
├── cli/                 # Layer 3: zipsr-silicon-sim & zipsr-silicon-verify
├── rtl/                 # 9 synthesizable 0-DSP SystemVerilog modules (Apache-2.0)
├── formal/              # 3 SymbiYosys harnesses/proofs + ZipSRSilicon.tla
└── tb/                  # 2 Verilator C++ testbenches
```

## License & Citation

Licensed under the [Apache License, Version 2.0](LICENSE). See [CITATION.cff](CITATION.cff) for BibTeX/CFF citation details.
