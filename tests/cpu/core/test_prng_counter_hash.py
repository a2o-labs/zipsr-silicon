# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Tests for asymmetric counter-based shift-add PRNGs vs shift-1 LFSR aliasing."""

from __future__ import annotations

from zipsr_silicon.core.golden_ref import run_golden_self_check
from zipsr_silicon.core.prng import (
    LaneCorrelatedLFSR,
    arx_zero_mult_hash32,
    compare_prng_vs_lfsr,
    lowbias32,
    lowbias32_sr_u16,
    verify_wang_asymmetry,
    wang_hash32,
    wang_hash32_sr_u16,
)


def test_counter_hashes_deterministic_and_asymmetric() -> None:
    assert lowbias32(0) == lowbias32(0)
    assert arx_zero_mult_hash32(0x1ACEB00C, 0, 0) == arx_zero_mult_hash32(0x1ACEB00C, 0, 0)
    assert wang_hash32(0x1ACEB00C, 0, 0) == wang_hash32(0x1ACEB00C, 0, 0)
    assert lowbias32_sr_u16(42, 1, 0) != lowbias32_sr_u16(42, 1, 1)
    w0 = wang_hash32_sr_u16(0x1ACEB00C, 0, 0)
    w1 = wang_hash32_sr_u16(0x1ACEB00C, 0, 1)
    assert (w1 & 0x7FFF) != ((w0 >> 1) & 0x7FFF)

    # Guard against diagonal (step == lane) collapse at seed=0x42424242 & transpose symmetry
    asym = verify_wang_asymmetry(seed=0x42424242, n=64)
    assert asym["all_pass"] is True
    assert asym["diagonal_unique"] == 64
    assert asym["transpose_collisions"] == 0


def test_lfsr_shift1_aliasing_vs_counter_prngs_and_golden_self_check() -> None:
    lfsr = LaneCorrelatedLFSR(width=30, seed=0x1ACEB00C, lane_shift=1)
    lanes = lfsr.next_row_u16(4)
    assert (lanes[1] & 0x7FFF) == ((lanes[0] >> 1) & 0x7FFF)

    rows = compare_prng_vs_lfsr(n_steps=512, n_lanes=16)
    by_name = {r["generator"]: r for r in rows}
    assert by_name["lfsr30_shift1"]["adj_joint_drop_spike_vs_001"] > 3.0
    assert by_name["lfsr32_shift1"]["adj_joint_drop_spike_vs_001"] > 3.0
    assert 0.5 < by_name["arx_zero_mult"]["adj_joint_drop_spike_vs_001"] < 1.5
    assert 0.5 < by_name["wang_hash32"]["adj_joint_drop_spike_vs_001"] < 1.5

    assert run_golden_self_check(n_vectors=256, prng_steps=128)["ok"] is True
