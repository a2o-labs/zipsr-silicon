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
"""Pure-stdlib counter-hashed 0-DSP PRNGs and lane-correlated LFSR negative control.

Matches `rtl/prng_arx_zero_mult.sv` and `rtl/prng_wang_hash32.sv` bit-for-bit.
Public-domain hash constant provenance:
  - `lowbias32`: Chris Wellons (2018), public-domain / CC0 32-bit integer hash.
  - `wang32`: Thomas Wang (2007), public-domain 32-bit integer mix (`0x27D4EB2D`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from zipsr_silicon.core.bf16_sr import bf16_u16_to_f32, fp32_to_bf16_sr_u16, u32_to_f32

_MASK_32: int = 0xFFFFFFFF
_GOLDEN_RATIO_32: int = 0x9E3779B9


def _rotl32(v: int, k: int) -> int:
    val = v & _MASK_32
    return ((val << k) | (val >> (32 - k))) & _MASK_32


def lowbias32(x: int) -> int:
    """Public-domain Chris Wellons `lowbias32` (2018) 32-bit bijective integer hash."""
    v = x & _MASK_32
    v ^= v >> 16
    v = (v * 0x7FEB352D) & _MASK_32
    v ^= v >> 15
    v = (v * 0x846CA68B) & _MASK_32
    v ^= v >> 16
    return v


def lowbias32_sr_u16(seed: int, step: int, lane: int) -> int:
    """Counter-hashed independent per-lane 16-bit SR random value via `lowbias32`."""
    key = (seed ^ lowbias32(lane + 0xA5A5A5A5) ^ ((step * _GOLDEN_RATIO_32) & _MASK_32)) & _MASK_32
    return lowbias32(key) & 0xFFFF


def arx_zero_mult_hash32(seed: int, step: int, lane: int) -> int:
    """Pure add-rotate-xor (0-DSP, 0-mul, 0-div) hash matching `prng_arx_zero_mult.sv`."""
    a = (seed + (step * _GOLDEN_RATIO_32) + ((lane + 1) << 16) + lane) & _MASK_32
    b = (0x243F6A88 ^ ((lane << 13) | (lane << 5) | lane)) & _MASK_32
    for r1, r2 in ((7, 13), (11, 17), (19, 9)):
        a = (a + b) & _MASK_32
        b = _rotl32(b ^ a, r1)
        a = (a + _rotl32(a ^ b, r2)) & _MASK_32
    return (a ^ b) & _MASK_32


def _wang32_core(x: int) -> int:
    """Public-domain Thomas Wang (2007) 32-bit integer hash core."""
    v = ((x & _MASK_32) ^ 61) ^ ((x & _MASK_32) >> 16)
    v = (v + (v << 3)) & _MASK_32
    v = v ^ (v >> 4)
    v = (v * 0x27D4EB2D) & _MASK_32
    return (v ^ (v >> 15)) & _MASK_32


def wang_hash32(seed: int, step: int, lane: int) -> int:
    """Zero-DSP, zero-rotate asymmetric counter-hash matching `prng_wang_hash32.sv`."""
    step_mix = _wang32_core((step + seed + _GOLDEN_RATIO_32) & _MASK_32)
    return _wang32_core((((lane & _MASK_32) ^ 0xA5A5A5A5) + step_mix) & _MASK_32)


def wang_hash32_sr_u16(seed: int, step: int, lane: int) -> int:
    """16-bit SR random slice from asymmetric `wang_hash32`."""
    return wang_hash32(seed, step, lane) & 0xFFFF


def verify_wang_asymmetry(seed: int = 0x42424242, n: int = 64) -> dict[str, Any]:
    """Verify `wang_hash32` avoids diagonal collapse (step == lane) and transpose collisions."""
    diag = {wang_hash32(seed, i, i) for i in range(n)}
    transpose_hits = 0
    total_pairs = 0
    for s in range(min(n, 32)):
        for ln in range(s + 1, min(n, 32)):
            total_pairs += 1
            if wang_hash32(seed, s, ln) == wang_hash32(seed, ln, s):
                transpose_hits += 1
    ok = len(diag) == n and transpose_hits == 0
    return {
        "seed_hex": hex(seed),
        "diagonal_checked": n,
        "diagonal_unique": len(diag),
        "transpose_pairs_checked": total_pairs,
        "transpose_collisions": transpose_hits,
        "all_pass": ok,
    }


class LaneCorrelatedLFSR:
    """30/32-bit shift-1 lane-correlated LFSR negative control."""

    def __init__(self, width: int = 30, seed: int = 0x1ACEB00C, lane_shift: int = 1) -> None:
        if width not in (30, 32):
            raise ValueError(f"Expected LFSR width 30 or 32, got {width}")
        if lane_shift <= 0:
            raise ValueError(f"Expected lane_shift > 0, got {lane_shift}")
        self.width = width
        self.mask = (1 << width) - 1
        self.state = (seed & self.mask) or 1
        self.lane_shift = lane_shift
        self.taps = (29, 28, 25, 23) if width == 30 else (31, 21, 1, 0)

    def step(self) -> int:
        """Advance the LFSR state by one cycle and return the new register value."""
        fb = 0
        for t in self.taps:
            fb ^= (self.state >> t) & 1
        self.state = ((self.state << 1) | fb) & self.mask
        return self.state

    def next_row_u16(self, n_lanes: int = 32) -> list[int]:
        """Return one row of `n_lanes` 16-bit slices derived from the stepped register."""
        s = self.step()
        doubled = s | (s << self.width)
        return [
            (doubled >> ((lane * self.lane_shift) % self.width)) & 0xFFFF for lane in range(n_lanes)
        ]


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n == 0:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx2 = sum((x - mx) * (x - mx) for x in xs)
    dy2 = sum((y - my) * (y - my) for y in ys)
    denom = math.sqrt(dx2 * dy2)
    return 0.0 if denom == 0.0 else num / denom


def _compute_stream_corrs(rows: Sequence[Sequence[int]]) -> tuple[list[float], list[float]]:
    n_lanes = len(rows[0])
    cols = [[float(row[j]) for row in rows] for j in range(min(9, n_lanes))]
    adj = [_pearson(cols[idx], cols[idx + 1]) for idx in range(min(8, n_lanes - 1))]
    lag1 = [_pearson(cols[idx][:-1], cols[idx][1:]) for idx in range(min(8, n_lanes))]
    return adj, lag1


def _drop_metrics(rows: Sequence[Sequence[int]]) -> tuple[float, float]:
    n_steps = len(rows)
    n_lanes = len(rows[0])
    drops = sum(1 for row in rows for v in row if v < 6554)
    joint = sum(
        1 for row in rows for j in range(n_lanes - 1) if row[j] < 6554 and row[j + 1] < 6554
    )
    return drops / (n_steps * n_lanes), joint / (n_steps * (n_lanes - 1))


def _eval_prng_stream(name: str, rows_u16: Sequence[Sequence[int]]) -> dict[str, Any]:
    sr_sum = sum(
        bf16_u16_to_f32(fp32_to_bf16_sr_u16(0x3F808000, r)) for row in rows_u16 for r in row
    )
    n_total = len(rows_u16) * len(rows_u16[0])
    emp_drop, emp_joint = _drop_metrics(rows_u16)
    adj_corrs, lag1_corrs = _compute_stream_corrs(rows_u16)
    return {
        "generator": name,
        "n_steps": len(rows_u16),
        "n_lanes": len(rows_u16[0]),
        "tie_abs_bias": round(abs((sr_sum / n_total) - u32_to_f32(0x3F808000)), 8),
        "drop_rate_p01": round(emp_drop, 6),
        "adj_joint_drop_p01": round(emp_joint, 6),
        "adj_joint_drop_spike_vs_001": round(emp_joint / 0.01, 3),
        "adj_lane_corr_mean": round(sum(adj_corrs) / len(adj_corrs), 6),
        "adj_lane_corr_max_abs": round(max(abs(c) for c in adj_corrs), 6),
        "lag1_autocorr_mean": round(sum(lag1_corrs) / len(lag1_corrs), 6),
        "lag1_autocorr_max_abs": round(max(abs(c) for c in lag1_corrs), 6),
    }


def compare_prng_vs_lfsr(
    n_steps: int = 1024,
    n_lanes: int = 32,
    seed: int = 0x1ACEB00C,
) -> list[dict[str, Any]]:
    """Quantitatively compare counter-hashed PRNGs vs 30/32-bit lane-correlated LFSRs."""
    lb_rows = [[lowbias32_sr_u16(seed, t, lane) for lane in range(n_lanes)] for t in range(n_steps)]
    arx_rows = [
        [arx_zero_mult_hash32(seed, t, lane) & 0xFFFF for lane in range(n_lanes)]
        for t in range(n_steps)
    ]
    wang_rows = [
        [wang_hash32_sr_u16(seed, t, lane) for lane in range(n_lanes)] for t in range(n_steps)
    ]
    l30 = LaneCorrelatedLFSR(width=30, seed=seed, lane_shift=1)
    l32 = LaneCorrelatedLFSR(width=32, seed=seed, lane_shift=1)
    return [
        _eval_prng_stream("lowbias32", lb_rows),
        _eval_prng_stream("arx_zero_mult", arx_rows),
        _eval_prng_stream("wang_hash32", wang_rows),
        _eval_prng_stream("lfsr30_shift1", [l30.next_row_u16(n_lanes) for _ in range(n_steps)]),
        _eval_prng_stream("lfsr32_shift1", [l32.next_row_u16(n_lanes) for _ in range(n_steps)]),
    ]
