# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Tests for IEEE-754-safe BF16 stochastic rounding and RTN golden reference (pure stdlib)."""

from __future__ import annotations

from zipsr_silicon.core.bf16_sr import (
    bf16_u16_to_f32,
    f32_to_u32,
    fp32_to_bf16_rtn_u16,
    fp32_to_bf16_sr_batch,
    fp32_to_bf16_sr_u16,
    u32_to_f32,
    verify_bf16_sr_contracts,
)


def test_bf16_sr_special_values_and_max_normal_overflow() -> None:
    for r16 in (0, 1, 0x7FFF, 0x8000, 0xFFFF):
        assert fp32_to_bf16_sr_u16(0x00000000, r16) == 0x0000
        assert fp32_to_bf16_sr_u16(0x80000000, r16) == 0x8000
        assert fp32_to_bf16_sr_u16(0x7F800000, r16) == 0x7F80
        assert fp32_to_bf16_sr_u16(0xFF800000, r16) == 0xFF80
        assert fp32_to_bf16_sr_u16(0xFF800001, r16) == 0xFFC0
        assert fp32_to_bf16_sr_u16(0x7F800001, r16) == 0x7FC0
    # Max finite normal carry overflows cleanly to +/-Inf (never wraps into NaN)
    assert fp32_to_bf16_sr_u16(0x7F7FFFFF, 0x0000) == 0x7F80
    assert fp32_to_bf16_sr_u16(0xFF7FFFFF, 0x0000) == 0xFF80


def test_bf16_sr_subnormal_non_flush_and_exact_unbiasedness() -> None:
    assert fp32_to_bf16_sr_u16(0x00000001, 0) == 0x0001
    assert fp32_to_bf16_sr_u16(0x80000001, 0) == 0x8001
    assert fp32_to_bf16_sr_u16(0x00000001, 1) == 0x0000
    assert fp32_to_bf16_sr_u16(0x3F800000, 0) == 0x3F80


def test_bf16_rtn_and_batch_parity() -> None:
    assert fp32_to_bf16_rtn_u16(0x3F808000, tie_mode="ties_to_even") == 0x3F80
    assert fp32_to_bf16_rtn_u16(0x3F808000, tie_mode="ties_away_from_zero") == 0x3F81
    assert fp32_to_bf16_rtn_u16(0x3F818000, tie_mode="ties_to_even") == 0x3F82
    assert bf16_u16_to_f32(0x3F80) == 1.0
    assert f32_to_u32(u32_to_f32(0x3F800000)) == 0x3F800000

    vals = [0x00000000, 0x80000000, 0x00000001, 0x3F800000, 0x3F808000, 0x7F800000, 0xFF800001]
    rands = [0, 0, 0, 0, 0x7FFF, 0xFFFF, 0x1234]
    batch = fp32_to_bf16_sr_batch(vals, rands)
    expected = [fp32_to_bf16_sr_u16(v, r) for v, r in zip(vals, rands, strict=True)]
    assert batch == expected
    assert verify_bf16_sr_contracts()["all_pass"] is True
