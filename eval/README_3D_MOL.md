# 3D Memory-on-Logic (`MoL`) Evaluation Harness

## Purpose & Architecture

`eval/nearsram_3d_mol_harness.sv` is an original `Apache-2.0` evaluation wrapper that instantiates the unmodified `nearsram_zipsr_hardip_top` core on the **Logic Tier** and connects its SRAM-facing wide-word (`392`-bit read / `392`-bit write) and bank-coordinate buses (`1,040` total pins) to `NUM_SRAM_BANKS_INST = 4` abstract `128`-bit macro slots (`eval_sram_macro_stub`) on the **SRAM Tier** (upper bits `[511:392]` tied low).

- **Default in-repo mode (`SIM_BEHAVIORAL`)**: `eval_sram_macro_stub` compiles as a small synthesizable register array so `verilator --lint-only -Wall` and native `yosys` `read_verilog -sv` pass cleanly with zero `$mul`, `$div`, `$mod`, `$pow`, or `DSP` cells.
- **External 3D PnR binding mode (`-DSYNTH_MACRO_BLACKBOX`)**: User-side scripts inside an external container (e.g., `shiyunqi/open3dbench:eval`) may map `eval_sram_macro_stub` onto container-local `fakeram45_*` LEF/LIB macros across the hybrid-bond terminal layer (`LAYER hbt`: `WIDTH 0.8 um`, `PITCH 1.6 um`, `SPACING 0.88 um`, `RESISTANCE 0.5 ohm`).

## License Boundary (Zero External Source Imported)

Because upstream `lamda-bbo/Open3DBench` does not provide a root `LICENSE` file, **zero** `.tcl`, `.lef`, `.lib`, netlist, or script files from `Open3DBench` are copied into or redistributed by this repository. All files under `eval/` are authored from scratch under `Apache-2.0`.

## Strict Reporting Guardrails (`KS-PERM-SILICON-RTL-OVERCLAIM`)

When running comparative 2D `NanGate45` vs. 3D `NanGate45_3D` academic experiments externally:

- **Allowed metrics** (must always carry `pdk_kind = "predictive_academic_45nm_3d"` and log hashes):
  1. Relative 2D vs. 3D total wirelength ratio (`WL_3D / WL_2D`) on the identical netlist;
  2. Global/detailed routing overflow tracks and DRC violation counts;
  3. Utilized `LAYER hbt` hybrid-bond terminal count and occupancy ratio;
  4. Whether the 2D peripheral pin-limit wall (`PPL-0024`) is relieved by face-to-face vertical interconnect.
- **Strictly forbidden claims**:
  - Do **not** extrapolate or report `NanGate45_3D` / `fakeram45` results as commercial 3D foundry sign-off `GHz`, `mW`, or `mm²`.
  - Do **not** compare academic synthetic 3D metrics against proprietary commercial packaging nodes.
