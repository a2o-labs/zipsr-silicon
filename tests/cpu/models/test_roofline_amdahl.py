# Copyright 2026 A2O Labs (ZipSR-Silicon Authors)
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Tests for LPDDR5X vs HBM3/HBM3E Roofline cycle model and Amdahl boundary."""

from __future__ import annotations

import pytest

from zipsr_silicon.models.roofline import (
    HARDWARE_TIERS,
    MODEL_WIDTHS,
    build_roofline_report,
    simulate_step_roofline,
)


def test_roofline_amdahl_boundary_and_lpddr5x_sweet_spot() -> None:
    report = build_roofline_report()
    assert report["full_grid_count"] == 180
    verdict = report["amdahl_boundary_verdict"]

    # Datacenter large-batch HBM3/HBM3E Amdahl rejection
    assert verdict["hbm_pretrain_max_opt_frac_pct"] <= 0.305
    assert pytest.approx(verdict["hbm_pretrain_max_opt_frac_pct"], abs=1e-3) == 0.302
    assert verdict["hbm_pretrain_max_amdahl_ceiling_x"] <= 1.0031

    # LPDDR5X small-batch validated Near-SRAM Hard-IP regime
    assert pytest.approx(verdict["lpddr5x_small_batch_opt_frac_min_pct"], abs=1e-3) == 33.369
    assert pytest.approx(verdict["lpddr5x_small_batch_opt_frac_max_pct"], abs=1e-3) == 71.942
    assert pytest.approx(verdict["lpddr5x_small_batch_max_speedup_x"], abs=1e-4) == 3.4475
    assert len(verdict["sram_resident_unlock_cases_at_1024tok"]) >= 3


def test_single_roofline_point_sram_unlock() -> None:
    row = simulate_step_roofline(HARDWARE_TIERS[0], MODEL_WIDTHS[0], tokens_per_step=1024)
    assert row["adamw_fits_sram_85pct"] is False
    assert row["zipsr_fits_sram_85pct"] is True
    assert row["ext_opt_traffic_reduction_x"] == "INF_ONCHIP_0BP"
    assert pytest.approx(row["speedup_nearsram_eff_x"], abs=1e-4) == 1.9932
