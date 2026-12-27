# Copyright 2026 A2O Labs
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Optional Z3 SMT formal proofs for BF16 SR unbiasedness, specials, and PRNG asymmetry."""

from __future__ import annotations

import time
from typing import Any

from zipsr_silicon.core.prng import verify_wang_asymmetry, wang_hash32_sr_u16
from zipsr_silicon.eda.z3_muon_proofs import (
    prove_muon_int8_rtn_full_2p40,
    prove_muon_sg1_cwd_full_2p64,
    prove_muon_ue8m0_full_2p32,
)


def _import_z3() -> Any | None:
    try:
        import z3
    except ImportError:
        return None
    return z3


def _bf16_sr_z3(z3: Any, fp32: Any, r16: Any, use_ge_bug: bool = False) -> Any:
    sign16 = z3.Concat(z3.Extract(31, 31, fp32), z3.BitVecVal(0, 15))
    exp = z3.Extract(30, 23, fp32)
    mant23 = z3.Extract(22, 0, fp32)
    top16 = z3.Extract(31, 16, fp32)
    rem16 = z3.Extract(15, 0, fp32)
    carry_bit = z3.UGE(rem16, r16) if use_ge_bug else z3.UGT(rem16, r16)
    carry = z3.If(carry_bit, z3.BitVecVal(1, 16), z3.BitVecVal(0, 16))
    mag = z3.Concat(z3.BitVecVal(0, 1), z3.Extract(30, 16, fp32)) + carry
    clamped = z3.If(z3.UGT(mag, z3.BitVecVal(0x7F80, 16)), z3.BitVecVal(0x7F80, 16), mag)
    return z3.If(
        exp == z3.BitVecVal(0xFF, 8),
        z3.If(mant23 != z3.BitVecVal(0, 23), top16 | z3.BitVecVal(0x0040, 16), top16),
        z3.If(
            z3.And(exp == z3.BitVecVal(0, 8), mant23 == z3.BitVecVal(0, 23)),
            sign16,
            sign16 | clamped,
        ),
    )


def _check_unsat(z3: Any, *constraints: Any) -> bool:
    solver = z3.Solver()
    for expr in constraints:
        solver.add(expr)
    return bool(solver.check() == z3.unsat)


def _prove_finite_and_subnormal(z3: Any) -> tuple[bool, bool]:
    fp32 = z3.BitVec("fp32", 32)
    r16 = z3.BitVec("r16", 16)
    exp = z3.Extract(30, 23, fp32)
    top_mag = z3.Extract(30, 16, fp32)
    rem16 = z3.Extract(15, 0, fp32)
    got = _bf16_sr_z3(z3, fp32, r16, use_ge_bug=False)
    finite_ok = _check_unsat(
        z3,
        z3.And(z3.ULT(exp, z3.BitVecVal(0xFF, 8)), z3.ULT(top_mag, z3.BitVecVal(0x7F7F, 15))),
        z3.Or(
            z3.Extract(15, 15, got) != z3.Extract(31, 31, fp32),
            z3.Extract(14, 0, got)
            != top_mag + z3.If(z3.UGT(rem16, r16), z3.BitVecVal(1, 15), z3.BitVecVal(0, 15)),
        ),
    )
    out_sub = _bf16_sr_z3(z3, fp32, z3.BitVecVal(0, 16), use_ge_bug=False)
    sub_ok = _check_unsat(
        z3,
        exp == z3.BitVecVal(0, 8),
        z3.Extract(22, 0, fp32) != z3.BitVecVal(0, 23),
        z3.Extract(14, 0, out_sub) == z3.BitVecVal(0, 15),
    )
    return finite_ok, sub_ok


def _prove_ge_bug_counterexample(z3: Any) -> tuple[bool, dict[str, Any]]:
    fp32 = z3.BitVec("fp32", 32)
    r16 = z3.BitVec("r16", 16)
    out_bug = _bf16_sr_z3(z3, fp32, r16, use_ge_bug=True)
    out_ok = _bf16_sr_z3(z3, fp32, r16, use_ge_bug=False)
    solver = z3.Solver()
    solver.add(fp32 == z3.BitVecVal(0x3F80_0000, 32), r16 == z3.BitVecVal(0, 16), out_bug != out_ok)
    is_sat = bool(solver.check() == z3.sat)
    if not is_sat:
        return False, {}
    m = solver.model()
    good_val = z3.simplify(z3.substitute(out_ok, (fp32, m[fp32]), (r16, m[r16]))).as_long()
    bug_val = z3.simplify(z3.substitute(out_bug, (fp32, m[fp32]), (r16, m[r16]))).as_long()
    return True, {
        "fp32_hex": hex(m[fp32].as_long()),
        "rand16_hex": hex(m[r16].as_long()),
        "good_bf16_hex": hex(good_val),
        "bug_ge_bf16_hex": hex(bug_val),
        "bias_at_exact_1_0_ulps": 1 / 65536.0,
    }


def _prove_inductive_sums(z3: Any) -> tuple[bool, bool, bool]:
    rem = z3.BitVec("rem", 17)
    r = z3.BitVec("r", 17)
    step_ok = _check_unsat(
        z3,
        z3.And(z3.ULT(rem, z3.BitVecVal(65535, 17)), z3.ULT(r, z3.BitVecVal(65536, 17))),
        z3.Not((z3.UGT(rem + 1, r) != z3.UGT(rem, r)) == (r == rem)),
    )
    base_ok = _check_unsat(z3, z3.UGT(z3.BitVecVal(0, 16), z3.BitVec("r16", 16)))
    crit_vals = (0, 1, 0x4000, 0x7FFF, 0x8000, 0xFFFE, 0xFFFF)
    crit_ok = all(sum(1 for rv in range(65536) if v > rv) == v for v in crit_vals)
    return step_ok, base_ok, crit_ok


def prove_unbiasedness_and_neg_ge(z3: Any) -> dict[str, Any]:
    """Prove zero-bias finite BF16 SR (rem > r) and counterexample for rem >= r."""
    t0 = time.perf_counter()
    finite_ok, sub_ok = _prove_finite_and_subnormal(z3)
    step_ok, base_ok, crit_ok = _prove_inductive_sums(z3)
    neg_sat, witness = _prove_ge_bug_counterexample(z3)
    return {
        "ok": finite_ok and step_ok and base_ok and crit_ok and sub_ok and neg_sat,
        "finite_struct_unsat": finite_ok,
        "inductive_sum_step_unsat": step_ok,
        "base_rem0_unsat": base_ok,
        "critical_full_65536_sums_ok": crit_ok,
        "subnormal_nonzero_carry_unsat": sub_ok,
        "neg_ge_bug_sat": neg_sat,
        "neg_ge_witness": witness,
        "runtime_s": round(time.perf_counter() - t0, 4),
    }


def prove_special_values(z3: Any) -> dict[str, Any]:
    """Exhaustively prove IEEE-754 special preservation over all 2^48 (fp32, rand16) pairs."""
    t0 = time.perf_counter()
    fp32 = z3.BitVec("fp32", 32)
    out = _bf16_sr_z3(z3, fp32, z3.BitVec("r16", 16), use_ge_bug=False)
    exp = z3.Extract(30, 23, fp32)
    mant = z3.Extract(22, 0, fp32)
    sgn = z3.Extract(31, 31, fp32)
    checks = {
        "pos_zero_exact": z3.And(fp32 == 0x00000000, out != 0x0000),
        "neg_zero_exact": z3.And(fp32 == 0x80000000, out != 0x8000),
        "pos_inf_exact": z3.And(fp32 == 0x7F800000, out != 0x7F80),
        "neg_inf_exact": z3.And(fp32 == 0xFF800000, out != 0xFF80),
        "neg_nan_preserved_never_inf": z3.And(
            sgn == 1,
            exp == 0xFF,
            mant != 0,
            z3.Or(
                z3.Extract(15, 15, out) != 1,
                z3.Extract(14, 7, out) != 0xFF,
                z3.Extract(6, 6, out) != 1,
                out == 0xFF80,
            ),
        ),
        "neg_snan_to_0xffc0": z3.And(fp32 == 0xFF800001, out != 0xFFC0),
        "pos_nan_preserved_never_inf": z3.And(
            sgn == 0,
            exp == 0xFF,
            mant != 0,
            z3.Or(
                z3.Extract(15, 15, out) != 0,
                z3.Extract(14, 7, out) != 0xFF,
                z3.Extract(6, 6, out) != 1,
                out == 0x7F80,
            ),
        ),
    }
    res = {name: _check_unsat(z3, cond) for name, cond in checks.items()}
    return {
        "ok": all(res.values()),
        "checks": res,
        "all_unsat": all(res.values()),
        "runtime_s": round(time.perf_counter() - t0, 4),
    }


def _prove_lfsr_width(z3: Any, bits: int) -> bool:
    reg = z3.BitVec(f"reg{bits}", bits)
    dbl = z3.Concat(reg, reg)
    lane0 = z3.Extract(15, 0, dbl)
    lane1 = z3.Extract(16, 1, dbl)
    return _check_unsat(z3, z3.Extract(14, 0, lane1) != z3.Extract(15, 1, lane0))


def _find_lfsr30_joint_witness(z3: Any) -> tuple[bool, int]:
    reg30 = z3.BitVec("reg30_w", 30)
    dbl30 = z3.Concat(reg30, reg30)
    solver = z3.Solver()
    solver.add(
        z3.ULT(z3.Extract(15, 0, dbl30), z3.BitVecVal(6554, 16)),
        z3.ULT(z3.Extract(16, 1, dbl30), z3.BitVecVal(6554, 16)),
        reg30 != 0,
    )
    wit_sat = bool(solver.check() == z3.sat)
    return wit_sat, (solver.model()[reg30].as_long() if wit_sat else 0)


def _wang32_z3(z3: Any, x: Any) -> Any:
    v = (x ^ z3.BitVecVal(61, 32)) ^ z3.LShR(x, 16)
    v = v + (v << 3)
    v = v ^ z3.LShR(v, 4)
    v = v * z3.BitVecVal(0x27D4EB2D, 32)
    return v ^ z3.LShR(v, 15)


def _wang_hash32_z3(z3: Any, seed: Any, step: Any, lane: Any) -> Any:
    step_mix = _wang32_z3(z3, step + seed + z3.BitVecVal(0x9E3779B9, 32))
    return _wang32_z3(z3, (lane ^ z3.BitVecVal(0xA5A5A5A5, 32)) + step_mix)


def _prove_wang_diag_and_transpose(z3: Any) -> tuple[bool, bool]:
    seed_bad = z3.BitVecVal(0x42424242, 32)
    k = z3.BitVec("k", 32)
    s_diag = z3.Solver()
    s_diag.add(
        k == z3.BitVecVal(1, 32),
        _wang_hash32_z3(z3, seed_bad, k, k)
        != _wang_hash32_z3(z3, seed_bad, z3.BitVecVal(0, 32), z3.BitVecVal(0, 32)),
    )
    s_tr = z3.Solver()
    s_tr.add(
        _wang_hash32_z3(z3, seed_bad, z3.BitVecVal(1, 32), z3.BitVecVal(2, 32))
        != _wang_hash32_z3(z3, seed_bad, z3.BitVecVal(2, 32), z3.BitVecVal(1, 32))
    )
    return bool(s_diag.check() == z3.sat), bool(s_tr.check() == z3.sat)


def prove_wang_asymmetry_z3(z3: Any) -> dict[str, Any]:
    """Prove asymmetric `prng_wang_hash32` breaks seed=0x42424242 diagonal & transpose collapse."""
    t0 = time.perf_counter()
    diag_not_const, transpose_asym = _prove_wang_diag_and_transpose(z3)
    emp = verify_wang_asymmetry(seed=0x42424242, n=64)
    return {
        "ok": diag_not_const and transpose_asym and emp["all_pass"],
        "diagonal_non_constant_sat": diag_not_const,
        "transpose_asymmetric_sat": transpose_asym,
        "empirical_64x64": emp,
        "runtime_s": round(time.perf_counter() - t0, 4),
    }


def prove_lfsr_shift1_alias_rejection(z3: Any) -> dict[str, Any]:
    """Prove 30/32-bit shift-1 LFSR 15-bit aliasing vs asymmetric `wang_hash32` non-aliasing."""
    t0 = time.perf_counter()
    a30 = _prove_lfsr_width(z3, 30)
    a32 = _prove_lfsr_width(z3, 32)
    wit_sat, rv = _find_lfsr30_joint_witness(z3)
    w0 = wang_hash32_sr_u16(0x1ACEB00C, 0, 0)
    w1 = wang_hash32_sr_u16(0x1ACEB00C, 0, 1)
    wang_ok = (w1 & 0x7FFF) != ((w0 >> 1) & 0x7FFF)
    return {
        "ok": a30 and a32 and wit_sat and wang_ok,
        "lfsr30_15bit_overlap_always_valid": a30,
        "lfsr32_15bit_overlap_always_valid": a32,
        "joint_drop_witness_sat": wit_sat,
        "joint_drop_witness": {
            "reg30_hex": hex(rv),
            "lane0": rv & 0xFFFF,
            "lane1": (rv >> 1) & 0xFFFF,
        },
        "wang_hash32_lane0_lane1_not_aliased": wang_ok,
        "wang_sample": {"lane0": w0, "lane1": w1},
        "runtime_s": round(time.perf_counter() - t0, 4),
    }


def run_all_z3_proofs() -> dict[str, Any]:
    """Run all Z3 proofs when `z3-solver` is installed, or return a clean skip report."""
    z3 = _import_z3()
    if z3 is None:
        return {
            "tool": "z3-solver",
            "status": "skipped",
            "ok": True,
            "reason": "z3-solver Python package not installed; install zipsr-silicon[formal]",
        }
    unbiased = prove_unbiasedness_and_neg_ge(z3)
    specials = prove_special_values(z3)
    lfsr = prove_lfsr_shift1_alias_rejection(z3)
    wang_asym = prove_wang_asymmetry_z3(z3)
    muon_ue8m0 = prove_muon_ue8m0_full_2p32(z3)
    muon_int8 = prove_muon_int8_rtn_full_2p40(z3)
    muon_cwd = prove_muon_sg1_cwd_full_2p64(z3)
    all_pass = bool(
        unbiased["ok"]
        and specials["ok"]
        and lfsr["ok"]
        and wang_asym["ok"]
        and muon_ue8m0["ok"]
        and muon_int8["ok"]
        and muon_cwd["ok"]
    )
    return {
        "tool": "z3-solver",
        "status": "passed" if all_pass else "failed",
        "ok": all_pass,
        "z3_version": z3.get_version_string(),
        "unbiasedness_and_neg_ge": unbiased,
        "special_values": specials,
        "lfsr_alias_rejection": lfsr,
        "wang_asymmetry": wang_asym,
        "muon_ue8m0": muon_ue8m0,
        "muon_int8_rtn": muon_int8,
        "muon_sg1_cwd": muon_cwd,
        "all_pass": all_pass,
    }
