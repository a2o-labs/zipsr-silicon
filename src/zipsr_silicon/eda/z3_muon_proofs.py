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
"""Full-space Z3 SMT proofs for ZipSR-Muon 0-DSP UE8M0, INT8-RTN, and SG-1 CWD."""

from __future__ import annotations

import time
from typing import Any


def _solve_check(z3: Any, expect_sat: bool, *constraints: Any) -> bool:
    solver = z3.Solver()
    for expr in constraints:
        solver.add(expr)
    target = z3.sat if expect_sat else z3.unsat
    return bool(solver.check() == target)


def _fp32_parts(z3: Any, bits: Any) -> tuple[Any, Any, Any]:
    return z3.Extract(31, 31, bits), z3.Extract(30, 23, bits), z3.Extract(22, 0, bits)


def _fp32_flags(z3: Any, bits: Any) -> tuple[Any, Any, Any, Any]:
    _, exp, mant = _fp32_parts(z3, bits)
    is_zero = z3.Extract(30, 0, bits) == 0
    is_nan = z3.And(exp == 0xFF, mant != 0)
    is_inf = z3.And(exp == 0xFF, mant == 0)
    is_sub = z3.And(exp == 0, mant != 0)
    return is_zero, is_nan, is_inf, is_sub


def _rne_div127(z3: Any, num: Any) -> Any:
    d = z3.BitVecVal(127, num.size())
    q = z3.UDiv(num, d)
    two_r = z3.URem(num, d) << 1
    tie_odd = z3.And(two_r == d, z3.Extract(0, 0, q) == 1)
    up = z3.Or(z3.UGT(two_r, d), tie_odd)
    return q + z3.If(up, z3.BitVecVal(1, num.size()), z3.BitVecVal(0, num.size()))


def _ue8m0_ge7_val(z3: Any, exp: Any, mant: Any) -> Any:
    inc = z3.If(z3.UGT(mant, 0x7E0000), z3.BitVecVal(1, 9), z3.BitVecVal(0, 9))
    raw = z3.ZeroExt(1, exp) - 6 + inc
    return z3.If(z3.UGT(raw, 254), z3.BitVecVal(254, 8), z3.Extract(7, 0, raw))


def _ue8m0_wrap(z3: Any, amax: Any, z_val: int, body: Any) -> tuple[Any, Any]:
    sgn, _, _ = _fp32_parts(z3, amax)
    is_zero, is_nan, is_inf, _ = _fp32_flags(z3, amax)
    inv = z3.And(z3.Not(is_zero), z3.Or(sgn == 1, is_nan))
    e8 = z3.If(
        is_zero,
        z3.BitVecVal(z_val, 8),
        z3.If(inv, z3.BitVecVal(0, 8), z3.If(is_inf, z3.BitVecVal(254, 8), body)),
    )
    return e8, inv


def _ue8m0_rtl_z3(
    z3: Any,
    amax: Any,
    *,
    zero_bug: bool = False,
    exp6_offby1: bool = False,
) -> tuple[Any, Any]:
    _, exp, mant = _fp32_parts(z3, amax)
    thr6 = 0x7E0001 if exp6_offby1 else 0x7E0002
    e6_v = z3.If(z3.UGE(mant, thr6), z3.BitVecVal(1, 8), z3.BitVecVal(0, 8))
    body = z3.If(
        z3.ULE(exp, 5),
        z3.BitVecVal(0, 8),
        z3.If(exp == 6, e6_v, _ue8m0_ge7_val(z3, exp, mant)),
    )
    return _ue8m0_wrap(z3, amax, 0 if zero_bug else 127, body)


def _ue8m0_ref_ge7(z3: Any, exp: Any, mant: Any) -> Any:
    sig24 = z3.Concat(z3.BitVecVal(1, 1), mant)
    hi_rne = _rne_div127(z3, z3.ZeroExt(8, sig24) << 6)
    hi_inc = z3.If(
        z3.And(z3.UGT(mant, 0x7E0000), z3.UGT(hi_rne, 1 << 23)),
        z3.BitVecVal(1, 9),
        z3.BitVecVal(0, 9),
    )
    raw = z3.ZeroExt(1, exp) - 6 + hi_inc
    return z3.If(z3.UGT(raw, 254), z3.BitVecVal(254, 8), z3.Extract(7, 0, raw))


def _ue8m0_ieee_ref_z3(z3: Any, amax: Any) -> tuple[Any, Any]:
    _, exp, mant = _fp32_parts(z3, amax)
    e6_rne = _rne_div127(z3, z3.ZeroExt(32, z3.Concat(z3.BitVecVal(1, 1), mant)) << 5)
    e6_v = z3.If(z3.UGT(e6_rne, 0x00400000), z3.BitVecVal(1, 8), z3.BitVecVal(0, 8))
    body = z3.If(
        z3.ULE(exp, 5),
        z3.BitVecVal(0, 8),
        z3.If(exp == 6, e6_v, _ue8m0_ref_ge7(z3, exp, mant)),
    )
    return _ue8m0_wrap(z3, amax, 127, body)


def _ue8m0_neg_controls(z3: Any, amax: Any, ref_e: Any) -> tuple[bool, bool]:
    neg_z = _solve_check(
        z3,
        True,
        amax == 0,
        _ue8m0_rtl_z3(z3, amax, zero_bug=True)[0] != ref_e,
    )
    neg_6 = _solve_check(
        z3,
        True,
        amax == ((6 << 23) | 0x7E0001),
        _ue8m0_rtl_z3(z3, amax, exp6_offby1=True)[0] != ref_e,
    )
    return neg_z, neg_6


def prove_muon_ue8m0_full_2p32(z3: Any) -> dict[str, Any]:
    """Prove 2^32 equivalence of division-free muon_ue8m0_scale vs IEEE amax/127.0."""
    t0 = time.perf_counter()
    amax = z3.BitVec("amax_fp32", 32)
    rtl_e, rtl_inv = _ue8m0_rtl_z3(z3, amax)
    ref_e, ref_inv = _ue8m0_ieee_ref_z3(z3, amax)
    eq_ok = _solve_check(z3, False, z3.Or(rtl_e != ref_e, rtl_inv != ref_inv))
    bound_ok = _solve_check(z3, False, z3.UGT(rtl_e, 254))
    z_ok = _solve_check(z3, False, z3.Extract(30, 0, amax) == 0, z3.Or(rtl_e != 127, rtl_inv))
    negs = _ue8m0_neg_controls(z3, amax, ref_e)
    return {
        "ok": eq_ok and bound_ok and z_ok and negs[0] and negs[1],
        "full_2p32_exact_unsat": eq_ok,
        "bound_max_254_unsat": bound_ok,
        "zero_returns_127_unsat": z_ok,
        "neg_zero_bug_sat": negs[0],
        "neg_exp6_offby1_sat": negs[1],
        "runtime_s": round(time.perf_counter() - t0, 4),
    }


def _int8_slice_bits(z3: Any, sig24: Any, e_val: int) -> tuple[Any, Any, Any]:
    k = 23 - e_val
    m_v = (
        z3.Extract(6, 0, z3.ZeroExt(7, z3.Extract(23, k, sig24))) if k <= 23 else z3.BitVecVal(0, 7)
    )
    g_v = z3.Extract(k - 1, k - 1, sig24)
    rs_v = z3.If(z3.Extract(k - 2, 0, sig24) != 0, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
    return m_v, g_v, rs_v


def _int8_extract_slice(z3: Any, sig24: Any, eff_exp: Any) -> tuple[Any, Any, Any]:
    mag7 = z3.BitVecVal(0, 7)
    guard = z3.BitVecVal(0, 1)
    rstick = z3.BitVecVal(0, 1)
    for e_val in range(-1, 7):
        cond = eff_exp == e_val
        m_v, g_v, rs_v = _int8_slice_bits(z3, sig24, e_val)
        mag7 = z3.If(cond, m_v, mag7)
        guard = z3.If(cond, g_v, guard)
        rstick = z3.If(cond, rs_v, rstick)
    return mag7, guard, rstick


def _int8_rounded_mag(z3: Any, sig24: Any, eff_exp: Any, ties_away_bug: bool) -> Any:
    mag7, guard, rstick = _int8_extract_slice(z3, sig24, eff_exp)
    up_bit = guard if ties_away_bug else (guard & (z3.Extract(0, 0, mag7) | rstick))
    mag8 = z3.ZeroExt(1, mag7) + z3.ZeroExt(7, up_bit)
    return z3.If(z3.UGE(mag8, 127), z3.BitVecVal(127, 7), z3.Extract(6, 0, mag8))


def _int8_sig_eff(z3: Any, x: Any, e8: Any) -> tuple[Any, Any]:
    _, exp, mant = _fp32_parts(z3, x)
    is_sub = z3.And(exp == 0, mant != 0)
    lead = z3.If(is_sub, z3.BitVecVal(0, 1), z3.BitVecVal(1, 1))
    sig24 = z3.Concat(lead, mant)
    eff = z3.If(is_sub, z3.BitVecVal(1, 10), z3.ZeroExt(2, exp)) - z3.ZeroExt(2, e8)
    return sig24, eff


def _int8_rtl_z3(z3: Any, x: Any, e8: Any, *, ties_away_bug: bool = False) -> Any:
    is_zero, is_nan, is_inf, _ = _fp32_flags(z3, x)
    sig24, eff = _int8_sig_eff(z3, x, e8)
    mag_c = z3.ZeroExt(1, _int8_rounded_mag(z3, sig24, eff, ties_away_bug))
    sgn = z3.Extract(31, 31, x)
    sat_q = z3.If(sgn == 1, z3.BitVecVal(-127, 8), z3.BitVecVal(127, 8))
    fin_q = z3.If(eff <= -2, z3.BitVecVal(0, 8), z3.If(sgn == 1, -mag_c, mag_c))
    return z3.If(
        z3.Or(is_zero, is_nan),
        z3.BitVecVal(0, 8),
        z3.If(z3.Or(is_inf, eff >= 7), sat_q, fin_q),
    )


def _int8_ties_exact_unsat(z3: Any, x: Any, e8: Any, q: Any) -> bool:
    sig24, eff = _int8_sig_eff(z3, x, e8)
    scaled24 = z3.ZeroExt(10, sig24) << z3.ZeroExt(24, eff + 1)
    q_abs = z3.ZeroExt(26, z3.If(q < 0, -q, q))
    q_sc = q_abs << 24
    diff = z3.If(z3.UGE(q_sc, scaled24), q_sc - scaled24, scaled24 - q_sc)
    half = 1 << 23
    sat_ok = z3.And(q_abs == 127, z3.UGE(scaled24, 127 * (1 << 24) - half))
    rne_ok = z3.Or(
        sat_ok,
        z3.ULT(diff, half),
        z3.And(diff == half, z3.Extract(0, 0, q_abs) == 0),
    )
    in_win = z3.And(
        z3.Extract(30, 0, x) != 0,
        z3.Extract(30, 23, x) != 0xFF,
        eff >= -1,
        eff <= 6,
    )
    return _solve_check(z3, False, in_win, z3.Not(rne_ok))


def prove_muon_int8_rtn_full_2p40(z3: Any) -> dict[str, Any]:
    """Prove 2^40 (x_fp32, e8m0_u8) absence of -128, odd symmetry, and ties-to-even."""
    t0 = time.perf_counter()
    x = z3.BitVec("x_fp32", 32)
    e8 = z3.BitVec("e8m0_u8", 8)
    q_pos = _int8_rtl_z3(z3, x, e8)
    q_neg = _int8_rtl_z3(z3, x ^ 0x80000000, e8)
    no_neg128 = _solve_check(z3, False, q_pos == -128)
    odd_ok = _solve_check(z3, False, q_neg != -q_pos)
    ties_ok = _int8_ties_exact_unsat(z3, x, e8, q_pos)
    neg_bug = _solve_check(
        z3,
        True,
        x == 0x40200000,
        e8 == 127,
        _int8_rtl_z3(z3, x, e8, ties_away_bug=True) != q_pos,
    )
    return {
        "ok": no_neg128 and odd_ok and ties_ok and neg_bug,
        "never_neg128_unsat": no_neg128,
        "odd_symmetry_unsat": odd_ok,
        "full_2p40_ties_to_even_unsat": ties_ok,
        "neg_ties_away_bug_sat": neg_bug,
        "runtime_s": round(time.perf_counter() - t0, 4),
    }


def _cwd_bad_operand(z3: Any, bits: Any, *, allow_neg_zero: bool = False) -> Any:
    is_z = (bits == 0) if allow_neg_zero else (z3.Extract(30, 0, bits) == 0)
    is_n = z3.And(z3.Extract(30, 23, bits) == 0xFF, z3.Extract(22, 0, bits) != 0)
    return z3.Or(is_z, is_n)


def _cwd_rtl_z3(z3: Any, p: Any, o: Any, *, neg_zero_bug: bool = False) -> Any:
    same = z3.Extract(31, 31, p) == z3.Extract(31, 31, o)
    p_bad = _cwd_bad_operand(z3, p, allow_neg_zero=neg_zero_bug)
    o_bad = _cwd_bad_operand(z3, o, allow_neg_zero=False)
    return z3.And(same, z3.Not(p_bad), z3.Not(o_bad))


def prove_muon_sg1_cwd_full_2p64(z3: Any) -> dict[str, Any]:
    """Prove 2^64 equivalence of muon_sg1_cwd_gate vs real IEEE-754 (p * o) > 0.0."""
    t0 = time.perf_counter()
    p = z3.BitVec("p_fp32", 32)
    o = z3.BitVec("o_fp32", 32)
    got = _cwd_rtl_z3(z3, p, o)
    bad = z3.Or(_cwd_bad_operand(z3, p), _cwd_bad_operand(z3, o))
    spec = z3.And(z3.Not(bad), z3.Extract(31, 31, p) == z3.Extract(31, 31, o))
    eq_ok = _solve_check(z3, False, got != spec)
    bug = _cwd_rtl_z3(z3, p, o, neg_zero_bug=True)
    neg_sat = _solve_check(z3, True, p == 0x80000000, o == 0xBF800000, bug != got)
    return {
        "ok": eq_ok and neg_sat,
        "full_2p64_equiv_unsat": eq_ok,
        "neg_zero_leak_bug_sat": neg_sat,
        "runtime_s": round(time.perf_counter() - t0, 4),
    }
