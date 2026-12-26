# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Tests for division-free shift-add Dyn4 stochastic rounding comparator."""

from __future__ import annotations

import pytest

from zipsr_silicon.core.dyn4_sr import (
    mul_shift_add_u32,
    sr_divfree_decide,
    verify_divfree_contracts,
)


def test_mul_shift_add_matches_exact_u32_mul() -> None:
    pairs = (
        (0, 0),
        (1, 1),
        (0xFFFF, 0xFFFF),
        (0x12345678, 0x9ABC),
        (0xFFFFFFFF, 0xFFFF),
        (0x27D4EB2D, 0xB00C),
    )
    for a, b16 in pairs:
        assert mul_shift_add_u32(a, b16) == a * (b16 & 0xFFFF)


def test_divfree_sr_contract_and_zero_span_guard() -> None:
    assert sr_divfree_decide(0, 100, 0) == 0
    assert sr_divfree_decide(100, 100, 0xFFFF) == 1
    with pytest.raises(ValueError, match="d_span must be > 0"):
        sr_divfree_decide(1, 0, 0)
    summary = verify_divfree_contracts()
    assert summary["all_pass"] is True
    assert summary["mismatches"] == 0
    assert summary["cases_checked"] == 180
