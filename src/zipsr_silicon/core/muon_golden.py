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
"""Pure-stdlib golden reference for ZipSR-Muon 0-DSP UE8M0, INT8-RTN, and SG-1 CWD."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence


def _u32_to_f32(bits: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0])


def _f32_to_u32(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", val))[0])


def muon_decode_e8m0_f32(e8m0_u8: int) -> float:
    """Decode unsigned E8M0 exponent byte (`2^(byte - 127)`) to binary32 scale."""
    return math.ldexp(1.0, (int(e8m0_u8) & 0xFF) - 127)


def muon_ue8m0_scale_golden(amax_u32: int) -> tuple[int, bool]:
    """Golden IEEE-754 RCEIL UE8M0 encoder matching `amax / 127.0` (`0 -> 127`)."""
    u = int(amax_u32) & 0xFFFFFFFF
    if (u & 0x7FFFFFFF) == 0:
        return 127, False
    sgn = (u >> 31) & 1
    exp = (u >> 23) & 0xFF
    mant = u & 0x7FFFFF
    if sgn == 1 or (exp == 0xFF and mant != 0):
        return 0, True
    if exp == 0xFF:
        return 254, False
    raw_u = _f32_to_u32(_u32_to_f32(u) / 127.0)
    raw_exp = (raw_u >> 23) & 0xFF
    raw_mant = raw_u & 0x7FFFFF
    if raw_exp == 0:
        return (1 if raw_u > 0x00400000 else 0), False
    e8 = raw_exp + (1 if raw_mant != 0 else 0)
    return min(max(e8, 0), 254), False


def muon_int8_rtn_quant_golden(x_u32: int, e8m0_u8: int) -> int:
    """Golden symmetric INT8 IEEE-754 ties-to-even quantizer (strictly `[-127, 127]`)."""
    u = int(x_u32) & 0xFFFFFFFF
    if (u & 0x7FFFFFFF) == 0:
        return 0
    sgn = (u >> 31) & 1
    exp = (u >> 23) & 0xFF
    mant = u & 0x7FFFFF
    if exp == 0xFF:
        if mant != 0:
            return 0
        return -127 if sgn else 127
    scaled = math.ldexp(_u32_to_f32(u), 127 - (int(e8m0_u8) & 0xFF))
    if scaled >= 127.0:
        return 127
    if scaled <= -127.0:
        return -127
    return max(-127, min(127, int(round(scaled))))


def muon_sg1_cwd_gate_golden(p_u32: int, o_u32: int) -> bool:
    """Golden SG-1 CWD gate strictly matching IEEE-754 `(p_f32 * o_f32) > 0.0`."""
    pu = int(p_u32) & 0xFFFFFFFF
    ou = int(o_u32) & 0xFFFFFFFF
    p_zero = (pu & 0x7FFFFFFF) == 0
    o_zero = (ou & 0x7FFFFFFF) == 0
    p_nan = ((pu >> 23) & 0xFF) == 0xFF and (pu & 0x7FFFFF) != 0
    o_nan = ((ou >> 23) & 0xFF) == 0xFF and (ou & 0x7FFFFF) != 0
    same_sgn = ((pu ^ ou) >> 31) == 0
    return same_sgn and not p_zero and not o_zero and not p_nan and not o_nan


def _track_amax_u32(block_u32: Sequence[int]) -> int:
    max_mag = 0
    for word in block_u32:
        u = int(word) & 0xFFFFFFFF
        if ((u >> 23) & 0xFF) == 0xFF and (u & 0x7FFFFF) != 0:
            return 0x7FC00000
        mag = u & 0x7FFFFFFF
        if mag > max_mag:
            max_mag = mag
    return max_mag


def muon_quantize_block128_golden(block_u32: Sequence[int]) -> tuple[int, bool, list[int]]:
    """Quantize a 128-element FP32 block to `(e8m0_u8, err_invalid_amax, q_int8_list)`."""
    if len(block_u32) != 128:
        raise ValueError(f"Expected 128 elements, got {len(block_u32)}")
    amax_u32 = _track_amax_u32(block_u32)
    e8m0, err = muon_ue8m0_scale_golden(amax_u32)
    q_list = [muon_int8_rtn_quant_golden(word, e8m0) for word in block_u32]
    return e8m0, err, q_list
