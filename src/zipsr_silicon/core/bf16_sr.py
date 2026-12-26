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
"""Zero-DSP integer/shift-only FP32 -> BF16 stochastic rounding and RTN reference.

Matches `rtl/bf16_sr_unit.sv` bit-for-bit across normals, subnormals, signed zeros,
infinities, quiet NaNs, and signaling NaNs (never maps `-NaN` to `-Inf`).
Max finite normal BF16 (`0x7F7F` / `0xFF7F`) carrying `+1` overflows to `±Inf`
(`0x7F80` / `0xFF80`) per IEEE-754 rounding rules.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from typing import Any


def f32_to_u32(x: float) -> int:
    """Convert Python float to IEEE-754 binary32 unsigned integer."""
    return int(struct.unpack("<I", struct.pack("<f", x))[0])


def u32_to_f32(u: int) -> float:
    """Convert IEEE-754 binary32 unsigned integer to Python float."""
    return float(struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0])


def bf16_u16_to_f32(h: int) -> float:
    """Convert raw BF16 uint16 bit pattern to Python float."""
    return u32_to_f32((h & 0xFFFF) << 16)


def fp32_to_bf16_sr_u16(u32: int, rand16: int) -> int:
    """Zero-DSP FP32 -> BF16 stochastic rounding preserving sign, subnormals, Inf, and NaN."""
    u = u32 & 0xFFFFFFFF
    sign16 = (u >> 16) & 0x8000
    exp = (u >> 23) & 0xFF
    mant23 = u & 0x7FFFFF
    top16 = (u >> 16) & 0xFFFF
    if exp == 0xFF:
        return (top16 | 0x0040) if mant23 != 0 else top16
    if exp == 0 and mant23 == 0:
        return sign16
    carry = 1 if (u & 0xFFFF) > (rand16 & 0xFFFF) else 0
    mag16 = min(0x7F80, (top16 & 0x7FFF) + carry)
    return sign16 | mag16


def fp32_to_bf16_rtn_u16(u32: int, *, tie_mode: str = "ties_to_even") -> int:
    """Deterministic FP32 -> BF16 round-to-nearest with explicit tie-breaking mode."""
    u = u32 & 0xFFFFFFFF
    sign16 = (u >> 16) & 0x8000
    exp = (u >> 23) & 0xFF
    mant23 = u & 0x7FFFFF
    top16 = (u >> 16) & 0xFFFF
    if exp == 0xFF:
        return (top16 | 0x0040) if mant23 != 0 else top16
    if exp == 0 and mant23 == 0:
        return sign16
    carry = _rtn_carry(u & 0xFFFF, top16, tie_mode)
    return sign16 | min(0x7F80, (top16 & 0x7FFF) + carry)


def _rtn_carry(rem16: int, top16: int, tie_mode: str) -> int:
    if rem16 > 0x8000:
        return 1
    if rem16 < 0x8000:
        return 0
    if tie_mode == "ties_to_even":
        return top16 & 1
    if tie_mode == "ties_away_from_zero":
        return 1
    raise ValueError(f"Unsupported tie_mode={tie_mode!r}")


def fp32_to_bf16_sr_batch(fp32_u32: Sequence[int], rand16: Sequence[int]) -> list[int]:
    """Pure-stdlib batch bit-exact wrapper over `fp32_to_bf16_sr_u16`."""
    if len(fp32_u32) != len(rand16):
        raise ValueError(f"Length mismatch: {len(fp32_u32)} vs {len(rand16)}")
    return [fp32_to_bf16_sr_u16(u, r) for u, r in zip(fp32_u32, rand16, strict=True)]


def verify_bf16_sr_contracts() -> dict[str, Any]:
    """Verify exact special-value handling, subnormal preservation, overflow, and RTN tie modes."""
    neg_nan = fp32_to_bf16_sr_u16(0xFFC01234, 0xFFFF)
    neg_snan = fp32_to_bf16_sr_u16(0xFF800001, 0x0000)
    checks = {
        "neg_nan_preserved": (neg_nan & 0x8000) == 0x8000 and neg_nan != 0xFF80,
        "neg_snan_quiet": neg_snan == 0xFFC0,
        "pos_inf_exact": fp32_to_bf16_sr_u16(0x7F800000, 0x0000) == 0x7F80,
        "neg_inf_exact": fp32_to_bf16_sr_u16(0xFF800000, 0xFFFF) == 0xFF80,
        "pos_zero_exact": fp32_to_bf16_sr_u16(0x00000000, 0x0000) == 0x0000,
        "neg_zero_exact": fp32_to_bf16_sr_u16(0x80000000, 0x0000) == 0x8000,
        "max_normal_overflow_pos_inf": fp32_to_bf16_sr_u16(0x7F7FFFFF, 0x0000) == 0x7F80,
        "max_normal_overflow_neg_inf": fp32_to_bf16_sr_u16(0xFF7FFFFF, 0x0000) == 0xFF80,
        "subnormal_neg_carry": fp32_to_bf16_sr_u16(0x80004000, 0x0000) == 0x8001,
        "subnormal_neg_hold": fp32_to_bf16_sr_u16(0x80004000, 0x4000) == 0x8000,
        "subnormal_pos_carry": fp32_to_bf16_sr_u16(0x00008000, 0x7FFF) == 0x0001,
        "subnormal_pos_hold": fp32_to_bf16_sr_u16(0x00008000, 0x8000) == 0x0000,
        "rtn_ties_to_even": fp32_to_bf16_rtn_u16(0x3F808000, tie_mode="ties_to_even") == 0x3F80,
        "rtn_ties_away": fp32_to_bf16_rtn_u16(0x3F808000, tie_mode="ties_away_from_zero") == 0x3F81,
        "rtn_ties_to_even_odd": fp32_to_bf16_rtn_u16(0x3F818000, tie_mode="ties_to_even") == 0x3F82,
    }
    return {
        "all_pass": all(checks.values()),
        "neg_nan_u16": f"0x{neg_nan:04x}",
        "neg_snan_u16": f"0x{neg_snan:04x}",
        "checks": checks,
    }
