# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Tests for 16x16 XOR-skewed checkerboard 1R1W BRAM positive and negative controls."""

from __future__ import annotations

import pytest

from zipsr_silicon.sim.checkerboard_bram import (
    map_bank_xor_checkerboard,
    run_checkerboard_suite,
    sim_access_pattern,
    verify_bijection_16x16,
)


def test_xor_checkerboard_bijection_and_color_balance() -> None:
    proof = verify_bijection_16x16()
    assert proof["bijection_pass"] is True
    assert proof["unique_physical_banks"] == 256
    assert proof["white_banks"] == 128
    assert proof["black_banks"] == 128
    assert proof["disjoint_white_black"] is True
    assert proof["all_16_rows_conflict_free"] is True
    assert proof["all_16_cols_conflict_free"] is True
    assert proof["all_16_tiles_4x4_conflict_free"] is True
    assert map_bank_xor_checkerboard(0, 0) == (0, 0, 0)
    assert map_bank_xor_checkerboard(0, 1) == (0, 1, 1)


def test_checkerboard_unknown_mode_raises() -> None:
    with pytest.raises(ValueError, match="Unknown access mode"):
        sim_access_pattern("INVALID_MODE", n_cycles=4)


def test_checkerboard_positive_and_negative_controls() -> None:
    report = run_checkerboard_suite(n_cycles=1024, n_rmw_blocks=128, neg_cycles=512)
    assert report["all_pass"] is True
    assert report["positive_all_zero_conflicts"] is True
    assert report["negative_controls_fired"] is True
    assert "stream_boundary_note" in report["architecture"]

    neg = report["negative_controls"]
    assert pytest.approx(neg["col_transpose_unskewed"]["channel_conflict_rate"], abs=1e-6) == 0.9375
    assert pytest.approx(neg["tile_4x4_unskewed"]["channel_conflict_rate"], abs=1e-6) == 0.75
    assert (
        pytest.approx(neg["stream_392b_rmw_samebank_lat128_1rw"]["conflict_cycle_rate"], abs=1e-6)
        == 0.6
    )
    assert (
        pytest.approx(neg["concurrent_dual_issue_no_checkerboard"]["conflict_cycle_rate"], abs=1e-6)
        == 1.0
    )
