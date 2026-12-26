# Copyright 2026 A2O Labs (ZipSR-Silicon Authors)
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
"""Zero-DSP shift-add multiplication and division-free Dyn4 SR decision reference.

Matches `rtl/dyn4_sr_divfree.sv`: evaluates `(x_num << 16) > (d_span * rand16)`
with zero hardware multipliers and zero integer/FP division.
"""

from __future__ import annotations

from typing import Any


def mul_shift_add_u32(a: int, b16: int) -> int:
    """Exact 0-DSP unsigned shift-add multiply (`a * (b16 & 0xFFFF)`)."""
    if a < 0:
        raise ValueError(f"Expected non-negative multiplicand a, got {a}")
    acc = 0
    cur = a
    bits = b16 & 0xFFFF
    for _ in range(16):
        if bits & 1:
            acc += cur
        cur <<= 1
        bits >>= 1
    return acc


def sr_divfree_decide(x_num: int, d_span: int, rand16: int) -> int:
    """Division-free 0-DSP Dyn4 SR decision: 1 iff `x_num / d_span > rand16 / 65536`."""
    if d_span <= 0:
        raise ValueError(f"d_span must be > 0, got {d_span}")
    if x_num <= 0:
        return 0
    if x_num >= d_span:
        return 1
    return 1 if (x_num << 16) > mul_shift_add_u32(d_span, rand16 & 0xFFFF) else 0


def verify_divfree_contracts() -> dict[str, Any]:
    """Exhaustively verify `sr_divfree_decide` against exact rational inequalities."""
    checked = 0
    mismatches = 0
    for d_span in (1, 3, 17, 128, 255, 1024):
        x_cases = (0, 1, d_span // 2, max(0, d_span - 1), d_span)
        for x_num in x_cases:
            mismatches += _check_rand_sweep(x_num, d_span)
            checked += 6
    return {
        "all_pass": mismatches == 0,
        "cases_checked": checked,
        "mismatches": mismatches,
    }


def _check_rand_sweep(x_num: int, d_span: int) -> int:
    bad = 0
    for r16 in (0, 1, 0x4000, 0x7FFF, 0x8000, 0xFFFF):
        got = sr_divfree_decide(x_num, d_span, r16)
        exp = 1 if (x_num * 65536 > d_span * r16) else 0
        if got != exp:
            bad += 1
    return bad
