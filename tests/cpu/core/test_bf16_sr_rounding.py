# Copyright 2026 A2O Labs (ZipSR-Silicon Authors)
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Tests for IEEE-754-safe BF16 stochastic rounding and RTN golden reference."""

from __future__ import annotations

import numpy as np

from zipsr_silicon.core.bf16_sr import (
    bf16_u16_to_f32,
    f32_to_u32,
    fp32_to_bf16_rtn_u16,
    fp32_to_bf16_sr_numpy,
    fp32_to_bf16_sr_u16,
    u32_to_f32,
    verify_bf16_sr_contracts,
)


def test_bf16_sr_special_values_exhaustive_extremes() -> None:
    for r16 in (0, 1, 0x7FFF, 0x8000, 0xFFFF):
        assert fp32_to_bf16_sr_u16(0x00000000, r16) == 0x0000
        assert fp32_to_bf16_sr_u16(0x80000000, r16) == 0x8000
        assert fp32_to_bf16_sr_u16(0x7F800000, r16) == 0x7F80
        assert fp32_to_bf16_sr_u16(0xFF800000, r16) == 0xFF80
        # Signaling -NaN must become quiet -NaN (0xFFC0), never -Inf (0xFF80)
        assert fp32_to_bf16_sr_u16(0xFF800001, r16) == 0xFFC0
        assert fp32_to_bf16_sr_u16(0x7F800001, r16) == 0x7FC0


def test_bf16_sr_subnormal_non_flush_and_exact_unbiasedness() -> None:
    assert fp32_to_bf16_sr_u16(0x00000001, 0) == 0x0001
    assert fp32_to_bf16_sr_u16(0x80000001, 0) == 0x8001
    assert fp32_to_bf16_sr_u16(0x00000001, 1) == 0x0000
    # Strict `rem16 > r16`: exact 1.0 (rem16=0) NEVER rounds up even at r16=0
    assert fp32_to_bf16_sr_u16(0x3F800000, 0) == 0x3F80


def test_bf16_rtn_and_numpy_vector_parity() -> None:
    assert fp32_to_bf16_rtn_u16(0x3F808000, tie_mode="ties_to_even") == 0x3F80
    assert fp32_to_bf16_rtn_u16(0x3F808000, tie_mode="ties_away_from_zero") == 0x3F81
    assert fp32_to_bf16_rtn_u16(0x3F818000, tie_mode="ties_to_even") == 0x3F82
    assert bf16_u16_to_f32(0x3F80) == 1.0
    assert f32_to_u32(u32_to_f32(0x3F800000)) == 0x3F800000

    vals = np.array(
        [0x00000000, 0x80000000, 0x00000001, 0x3F800000, 0x3F808000, 0x7F800000, 0xFF800001],
        dtype=np.uint32,
    )
    rands = np.array([0, 0, 0, 0, 0x7FFF, 0xFFFF, 0x1234], dtype=np.uint16)
    vec = fp32_to_bf16_sr_numpy(vals, rands)
    expected = np.array(
        [fp32_to_bf16_sr_u16(int(v), int(r)) for v, r in zip(vals, rands, strict=True)],
        dtype=np.uint16,
    )
    np.testing.assert_array_equal(vec, expected)

    summary = verify_bf16_sr_contracts()
    assert summary["all_pass"] is True
