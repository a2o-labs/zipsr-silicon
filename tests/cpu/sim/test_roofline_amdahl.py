# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Tests for byte-conserving LPDDR5X-8533 vs HBM3/HBM3E Roofline and Amdahl boundary."""

from __future__ import annotations

import pytest

from zipsr_silicon.sim.roofline import (
    HARDWARE_TIERS,
    MODEL_WIDTHS,
    build_roofline_report,
    simulate_step_roofline,
)


def _find_tier(name: str):
    return next(t for t in HARDWARE_TIERS if t.name == name)


def _find_model(name: str):
    return next(m for m in MODEL_WIDTHS if m.name == name)


def test_roofline_byte_conservation_and_baseline_sram_parity() -> None:
    report = build_roofline_report()
    assert report["full_grid_count"] == 180
    assert "reference_clock_disclaimer" in report["constants"]

    # 1) When baseline AdamW (16.0 B/p) fits in SRAM, it must NOT be penalized with 28 B/p DRAM
    r_38m_1024 = simulate_step_roofline(
        _find_tier("lpddr5x_256b_chiplet_sram"), _find_model("width_512_38M"), 512
    )
    assert r_38m_1024["adamw_fits_sram_85pct"] is True
    assert r_38m_1024["zipsr_5p0625_fits_sram_85pct"] is True
    assert pytest.approx(r_38m_1024["speedup_unfused_resident_5p0625bp_x"], abs=1e-4) == 1.0204
    assert pytest.approx(r_38m_1024["speedup_unfused_dram_grad_2bp_x"], abs=1e-4) == 1.0204

    # 2) 201M @ 1024 MiB chiplet (T=512, T=1024): 3 explicit byte-conserving columns
    r_201m_512 = simulate_step_roofline(
        _find_tier("lpddr5x_256b_chiplet_sram"), _find_model("width_1024_201M"), 512
    )
    assert r_201m_512["adamw_fits_sram_85pct"] is False
    assert r_201m_512["zipsr_3p0625_fits_sram_85pct"] is True
    assert r_201m_512["zipsr_5p0625_fits_sram_85pct"] is False
    assert pytest.approx(r_201m_512["speedup_unfused_dram_grad_2bp_x"], abs=1e-4) == 2.9466
    assert pytest.approx(r_201m_512["speedup_unfused_resident_5p0625bp_x"], abs=1e-4) == 2.0202
    assert pytest.approx(r_201m_512["speedup_layer_fused_mb1_3p0625bp_x"], abs=1e-4) == 3.4475

    r_201m_1024 = simulate_step_roofline(
        _find_tier("lpddr5x_256b_chiplet_sram"), _find_model("width_1024_201M"), 1024
    )
    assert pytest.approx(r_201m_1024["speedup_unfused_dram_grad_2bp_x"], abs=1e-4) == 1.9826

    # 3) True full-model 5.0625 B/p SRAM-resident points (no gradient spill)
    r_38m_256 = simulate_step_roofline(
        _find_tier("lpddr5x_128b_edge"), _find_model("width_512_38M"), 512
    )
    assert r_38m_256["zipsr_5p0625_fits_sram_85pct"] is True
    assert pytest.approx(r_38m_256["speedup_unfused_resident_5p0625bp_x"], abs=1e-4) == 3.2578

    r_201m_2048 = simulate_step_roofline(
        _find_tier("lpddr5x_512b_unified"), _find_model("width_1024_201M"), 512
    )
    assert r_201m_2048["zipsr_5p0625_fits_sram_85pct"] is True
    assert pytest.approx(r_201m_2048["speedup_unfused_resident_5p0625bp_x"], abs=1e-4) == 3.4297


def test_roofline_amdahl_hbm_red_zone_and_conservation_invariants() -> None:
    report = build_roofline_report()
    verdict = report["amdahl_boundary_verdict"]
    assert pytest.approx(verdict["hbm_pretrain_max_opt_frac_pct"], abs=1e-3) == 0.302
    assert verdict["hbm_pretrain_max_amdahl_ceiling_x"] <= 1.0031

    # Byte-conservation monotonicity and exact on-chip AdamW baseline check across all 180 rows
    hw_by_name = {hw.name: hw for hw in HARDWARE_TIERS}
    mod_by_name = {m.name: m for m in MODEL_WIDTHS}
    for row in report["full_grid"]:
        assert "onchip_sram_mib" in row
        assert (
            row["speedup_unfused_resident_5p0625bp_x"]
            <= row["speedup_unfused_dram_grad_2bp_x"] + 1e-4
        )
        assert (
            row["speedup_unfused_dram_grad_2bp_x"]
            <= row["speedup_layer_fused_mb1_3p0625bp_x"] + 1e-4
        )
        if row["adamw_fits_sram_85pct"]:
            hw = hw_by_name[row["hardware"]]
            n_p = mod_by_name[row["model"]].n_params
            exp_ms = round((n_p * 16.0) / (hw.nearsram_bw_gbps * 1e9 * 0.90) * 1e3, 4)
            assert pytest.approx(row["t_opt_adamw_ms"], abs=1e-4) == exp_ms
