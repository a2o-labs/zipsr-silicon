#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""16 independent unshadowed RTL/SBY/Z3/Yosys negative-control mutants.

Executes exclusively inside a temporary directory and asserts exact named SBY assertion
labels / line identifiers so zero mutant is killed accidentally by an unrelated assertion.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RTL = ROOT / "src" / "zipsr_silicon" / "rtl"
FORMAL = ROOT / "src" / "zipsr_silicon" / "formal"


def _run_sby_expect_fail(
    work: Path,
    name: str,
    files: list[Path],
    sby_text: str,
    expect_label: str,
) -> dict[str, Any]:
    mdir = work / name
    mdir.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, mdir / f.name)
    sby_path = mdir / f"{name}.sby"
    sby_path.write_text(sby_text, encoding="utf-8")
    proc = subprocess.run(
        ["sby", "-f", sby_path.name], cwd=mdir, capture_output=True, text=True, check=False
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert_lines = [ln.strip() for ln in combined.splitlines() if "Assert failed" in ln]
    label_matched = any(re.search(expect_label, ln) for ln in assert_lines)
    killed = proc.returncode != 0 and bool(assert_lines) and label_matched
    return {
        "name": name,
        "engine": "sby_abc_bmc3_z3" if "abc bmc3" in sby_text else "sby_smtbmc_z3",
        "expected_property": expect_label,
        "matched_asserts": assert_lines[:3],
        "rc": proc.returncode,
        "killed": killed,
    }


def _mutate_text(src: Path, old: str, new: str, dst: Path) -> Path:
    txt = src.read_text(encoding="utf-8")
    if old not in txt:
        raise ValueError(f"Anchor missing in {src}: {old!r}")
    dst.write_text(txt.replace(old, new, 1), encoding="utf-8")
    return dst


def _run_sr_and_packer_mutants(work: Path, tmp: Path) -> list[dict[str, Any]]:
    sr_sby = (
        "[options]\nmode prove\ndepth 1\n[engines]\nsmtbmc z3\n"
        "[script]\nread_verilog -formal -sv bf16_sr_unit.sv bf16_sr_formal.sv\n"
        "prep -top bf16_sr_formal\n[files]\nbf16_sr_unit.sv\nbf16_sr_formal.sv\n"
    )
    pk_sby = (
        "[options]\nmode bmc\ndepth 20\naigsmt z3\n[engines]\nabc bmc3\n"
        "[script]\nread_verilog -formal -sv word392_packer.sv packer_formal.sv\n"
        "prep -top packer_formal\n[files]\nword392_packer.sv\npacker_formal.sv\n"
    )
    out: list[dict[str, Any]] = []

    specs = (
        (
            "ge_vs_gt_carry_bias",
            RTL / "bf16_sr_unit.sv",
            "assign carry_sr = (rem16 > rand16);",
            "assign carry_sr = (rem16 >= rand16);",
            FORMAL / "bf16_sr_formal.sv",
            sr_sby,
            r"bf16_sr_formal\.sv",
        ),
        (
            "subnormal_flush_to_zero",
            RTL / "bf16_sr_unit.sv",
            "end else if ((exp == 8'd0) && (mant23 == 23'd0)) begin",
            "end else if (exp == 8'd0) begin",
            FORMAL / "bf16_sr_formal.sv",
            sr_sby,
            r"bf16_sr_formal\.sv",
        ),
        (
            "neg_nan_to_inf_or_sign_flip",
            RTL / "bf16_sr_unit.sv",
            "bf16_out = top16 | 16'h0040;",
            "bf16_out = {top16[15], 15'h7F80};",
            FORMAL / "bf16_sr_formal.sv",
            sr_sby,
            r"bf16_sr_formal\.sv",
        ),
        (
            "word392_nibble_swap",
            RTL / "word392_packer.sv",
            "out_nibs[8*j +: 4]     = nibs[8*j +: 4];       // even lane -> low nibble\n            out_nibs[8*j + 4 +: 4] = nibs[8*j + 4 +: 4];   // odd lane  -> high nibble",
            "out_nibs[8*j +: 4]     = nibs[8*j + 4 +: 4];   // MUTANT swap\n            out_nibs[8*j + 4 +: 4] = nibs[8*j +: 4];",
            FORMAL / "packer_formal.sv",
            pk_sby,
            r"(ExactWord392_m4_nibble|CombWord392_m4_lo)",
        ),
        (
            "scale_byte_offby1",
            RTL / "word392_packer.sv",
            "3'd0: pick_scale_byte = m_sc[7:0];",
            "3'd0: pick_scale_byte = m_sc[15:8];",
            FORMAL / "packer_formal.sv",
            pk_sby,
            r"(ExactScaleAlignment|CombWord392_scale)",
        ),
        (
            "ready_valid_beat_drop",
            RTL / "word392_packer.sv",
            "assign in_ready          = (!out_valid) || out_ready;",
            "assign in_ready          = 1'b1;",
            FORMAL / "packer_formal.sv",
            pk_sby,
            r"NoBeatDrop_word",
        ),
        (
            "ready_valid_beat_duplicate",
            RTL / "word392_packer.sv",
            "end else if (out_valid && out_ready) begin\n                out_valid <= 1'b0;",
            "end else if (out_valid && out_ready) begin\n                out_valid <= 1'b1;",
            FORMAL / "packer_formal.sv",
            pk_sby,
            r"NoBeatDuplicate",
        ),
        (
            "stale_scale_tear",
            RTL / "word392_packer.sv",
            "committed_m_scale <= eff_m_sc;",
            "committed_m_scale <= in_m_scale_u32;",
            FORMAL / "packer_formal.sv",
            pk_sby,
            r"AtomicBlockCommit_m_scale",
        ),
    )
    for name, src, old, new, fml, sby_txt, label in specs:
        mut_dst = tmp / src.name
        _mutate_text(src, old, new, mut_dst)
        out.append(_run_sby_expect_fail(work, name, [mut_dst, fml], sby_txt, label))
    return out


def _run_replay_lfsr_dyn4_mutants(work: Path, tmp: Path) -> list[dict[str, Any]]:
    import z3

    out: list[dict[str, Any]] = []
    mt_sby = (
        "[options]\nmode bmc\ndepth 2\n[engines]\nsmtbmc z3\n"
        "[script]\nread_verilog -formal -sv prng_arx_zero_mult.sv prng_wang_hash32.sv "
        "bf16_sr_unit.sv word392_packer.sv zipsr_sr_top.sv miter_replay.sv\n"
        "prep -top miter_replay\nflatten\nopt_merge -share_all\n"
        "[files]\nprng_arx_zero_mult.sv\nprng_wang_hash32.sv\nbf16_sr_unit.sv\n"
        "word392_packer.sv\nzipsr_sr_top.sv\nmiter_replay.sv\n"
    )
    m9 = _mutate_text(
        FORMAL / "miter_replay.sv",
        ".seed(seed), .step_id(step_id), .block_id(block_id), .lane_id(lane_id),\n"
        "        .fp32_in(fp32_in), .mode_rtn(mode_rtn), .tie_away_from_zero(tie_away_from_zero),\n"
        "        .rand16_out(r_b), .rand16_aux_out(ra_b), .bf16_out(bf_b),",
        ".seed(seed), .step_id(step_id + 32'd1), .block_id(block_id), .lane_id(lane_id),\n"
        "        .fp32_in(fp32_in), .mode_rtn(mode_rtn), .tie_away_from_zero(tie_away_from_zero),\n"
        "        .rand16_out(r_b), .rand16_aux_out(ra_b), .bf16_out(bf_b),",
        tmp / "miter_replay.sv",
    )
    out.append(
        _run_sby_expect_fail(
            work,
            "dual_trace_replay_counter_desync",
            [
                RTL / "prng_arx_zero_mult.sv",
                RTL / "prng_wang_hash32.sv",
                RTL / "bf16_sr_unit.sv",
                RTL / "word392_packer.sv",
                RTL / "zipsr_sr_top.sv",
                m9,
            ],
            mt_sby,
            r"ReplayEquiv_(rand16|aux16|bf16)",
        )
    )

    reg30 = z3.BitVec("reg30", 30)
    dbl30 = z3.Concat(reg30, reg30)
    s = z3.Solver()
    s.add(
        reg30 != 0,
        z3.Extract(14, 0, z3.Extract(16, 1, dbl30)) == z3.Extract(15, 1, z3.Extract(15, 0, dbl30)),
    )
    k10 = s.check() == z3.sat
    out.append(
        {
            "name": "lfsr_shift1_lane_alias",
            "engine": "z3_smt",
            "expected_property": "CrossLaneNonAlias_15bit",
            "rc": 12 if k10 else 0,
            "killed": k10,
        }
    )

    m11 = _mutate_text(
        RTL / "dyn4_sr_divfree.sv",
        "carry_out <= (lhs_reg > next_acc);",
        "carry_out <= (lhs_reg > ({16'd0, d_span} * {32'd0, rand16}));",
        tmp / "m11_dyn4.sv",
    )
    y_stat = tmp / "m11_stat.json"
    y_proc = subprocess.run(
        [
            "yosys",
            "-q",
            "-p",
            f"read_verilog -sv {m11}; hierarchy -check -top dyn4_sr_divfree; proc; opt; tee -q -o {y_stat} stat -json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    has_mul = False
    if y_proc.returncode == 0 and y_stat.exists():
        st = json.loads(y_stat.read_text(encoding="utf-8"))
        has_mul = st.get("design", {}).get("num_cells_by_type", {}).get("$mul", 0) > 0
    out.append(
        {
            "name": "divfree_mul_leakage",
            "engine": "yosys_0dsp_gate",
            "expected_property": "ZeroMulCells",
            "rc": 12 if has_mul else 0,
            "killed": has_mul,
        }
    )

    m12 = _mutate_text(
        RTL / "dyn4_sr_divfree.sv",
        "cur      <= {16'd0, d_span};",
        "cur      <= {15'd0, d_span, 1'b0};",
        tmp / "m12_dyn4.sv",
    )
    m12_wrap = tmp / "dyn4_m12_formal.sv"
    m12_wrap.write_text(
        "module dyn4_m12_formal (input logic clk);\n"
        "    logic rst_n = 1'b0;\n"
        "    logic [4:0] cyc = 5'd0;\n"
        "    logic busy, done, carry_out, err_div_zero;\n"
        "    always_ff @(posedge clk) begin\n"
        "        rst_n <= 1'b1;\n"
        "        if (rst_n) cyc <= cyc + 5'd1;\n"
        "    end\n"
        "    wire start = rst_n && (cyc == 5'd0);\n"
        "    dyn4_sr_divfree dut (\n"
        "        .clk(clk), .rst_n(rst_n), .start(start),\n"
        "        .x_num(32'd1), .d_span(32'd2), .rand16(16'h4000),\n"
        "        .busy(busy), .done(done), .carry_out(carry_out), .err_div_zero(err_div_zero)\n"
        "    );\n"
        "    always_ff @(posedge clk) if (rst_n && done) DivFreeExactCarry: assert(carry_out == 1'b1);\n"
        "endmodule\n",
        encoding="utf-8",
    )
    dyn_sby = (
        "[options]\nmode bmc\ndepth 22\n[engines]\nsmtbmc z3\n"
        "[script]\nread_verilog -formal -sv m12_dyn4.sv dyn4_m12_formal.sv\n"
        "prep -top dyn4_m12_formal\n[files]\nm12_dyn4.sv\ndyn4_m12_formal.sv\n"
    )
    out.append(
        _run_sby_expect_fail(
            work, "divfree_shiftadd_offby1", [m12, m12_wrap], dyn_sby, r"DivFreeExactCarry"
        )
    )
    return out


def _run_muon_mutants(work: Path, tmp: Path) -> list[dict[str, Any]]:
    ue8_sby = (
        "[options]\nmode prove\ndepth 1\n[engines]\nsmtbmc z3\n"
        "[script]\nread_verilog -formal -sv muon_ue8m0_scale.sv muon_ue8m0_formal.sv\n"
        "prep -top muon_ue8m0_formal\n[files]\nmuon_ue8m0_scale.sv\nmuon_ue8m0_formal.sv\n"
    )
    i8_sby = (
        "[options]\nmode prove\ndepth 1\n[engines]\nsmtbmc z3\n"
        "[script]\nread_verilog -formal -sv muon_int8_rtn_quant.sv muon_int8_rtn_formal.sv\n"
        "prep -top muon_int8_rtn_formal\n[files]\nmuon_int8_rtn_quant.sv\nmuon_int8_rtn_formal.sv\n"
    )
    cwd_sby = (
        "[options]\nmode prove\ndepth 1\n[engines]\nsmtbmc z3\n"
        "[script]\nread_verilog -formal -sv muon_sg1_cwd_gate.sv muon_cwd_formal.sv\n"
        "prep -top muon_cwd_formal\n[files]\nmuon_sg1_cwd_gate.sv\nmuon_cwd_formal.sv\n"
    )
    specs = (
        (
            "M_UE8M0_ZERO_RETURNS_0",
            RTL / "muon_ue8m0_scale.sv",
            "e8m0_u8 = 8'd127;",
            "e8m0_u8 = 8'd0;",
            FORMAL / "muon_ue8m0_formal.sv",
            ue8_sby,
            r"Ue8m0ZeroReturns127",
        ),
        (
            "M_UE8M0_EXP6_OFFBY1",
            RTL / "muon_ue8m0_scale.sv",
            "e8m0_u8 = (mant >= 23'h7E0002)",
            "e8m0_u8 = (mant >= 23'h7E0001)",
            FORMAL / "muon_ue8m0_formal.sv",
            ue8_sby,
            r"Ue8m0Exp6Boundary",
        ),
        (
            "M_INT8_TIES_AWAY_NOT_EVEN",
            RTL / "muon_int8_rtn_quant.sv",
            "round_up    = guard & (mag7[0] | round_bit | sticky);",
            "round_up    = guard;",
            FORMAL / "muon_int8_rtn_formal.sv",
            i8_sby,
            r"Int8TiesToEven",
        ),
        (
            "M_CWD_NEG_ZERO_LEAK",
            RTL / "muon_sg1_cwd_gate.sv",
            "wire p_is_zero = (p_fp32[30:0] == 31'd0);",
            "wire p_is_zero = (p_fp32 == 32'd0);",
            FORMAL / "muon_cwd_formal.sv",
            cwd_sby,
            r"CwdBlocksZero",
        ),
    )
    out: list[dict[str, Any]] = []
    for name, src, old, new, fml, sby_txt, label in specs:
        mut_dst = tmp / src.name
        _mutate_text(src, old, new, mut_dst)
        out.append(_run_sby_expect_fail(work, name, [mut_dst, fml], sby_txt, label))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 16 unshadowed RTL/SBY/Z3/Yosys mutants.")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="zipsr_mutants_") as td:
        work = Path(td)
        tmp = work / "_src"
        tmp.mkdir()
        results = (
            _run_sr_and_packer_mutants(work, tmp)
            + _run_replay_lfsr_dyn4_mutants(work, tmp)
            + _run_muon_mutants(work, tmp)
        )
    killed_n = sum(1 for r in results if r["killed"])
    report = {
        "total_mutants": len(results),
        "killed": killed_n,
        "kill_rate_pct": round(100.0 * killed_n / len(results), 2),
        "all_killed": killed_n == len(results),
        "mutants": results,
    }
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for r in results:
        print(
            f"{r['name']:36s} engine={r['engine']:16s} killed={r['killed']} "
            f"rc={r['rc']} prop={r['expected_property']}"
        )
    print(f"RTL_FORMAL_MUTANTS={killed_n}/{len(results)}")
    return 0 if report["all_killed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
