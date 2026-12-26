# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Tests for apples-to-apples on-chip SRAM capacity vs external traffic compression."""

from __future__ import annotations

import json

import pytest

from zipsr_silicon.sim.sram_capacity import build_sram_capacity_report


def test_sram_capacity_resident_multipliers_and_separate_traffic_ratio() -> None:
    report = build_sram_capacity_report()
    geom = report["word_geometry"]
    assert geom["word_bits"] == 392
    assert geom["bytes_per_word"] == 49
    assert pytest.approx(geom["zipsr_resident_bpp"], abs=1e-9) == 3.0625
    assert pytest.approx(geom["zipsr_with_bf16_grad_bpp"], abs=1e-9) == 5.0625
    assert pytest.approx(geom["sram_saving_vs_512_pct"], abs=1e-9) == 23.4375

    # Apples-to-apples resident capacity multipliers (zero traffic/resident conflation)
    res = report["resident_capacity_multipliers"]
    assert pytest.approx(res["layer_fused_3p0625_vs_adamw_16bp"], abs=1e-4) == 5.2245
    assert pytest.approx(res["resident_only_3p0625_vs_adamw_14bp"], abs=1e-4) == 4.5714
    assert pytest.approx(res["resident_bf16_grad_5p0625_vs_adamw_16bp"], abs=1e-4) == 3.1605
    conflated_ratio = f"{28.0 / 3.0625:.4f}"
    assert conflated_ratio not in json.dumps(report)

    # Separate per-step external optimizer bandwidth traffic compression
    ext = report["external_optimizer_traffic_compression"]
    assert ext["adamw_step_traffic_bpp"] == 28.0
    assert ext["zipsr_stream_step_traffic_bpp"] == 8.125
    assert pytest.approx(ext["compression_ratio_x"], abs=1e-4) == 3.4462

    # Binary MiB keys enforced across all tiers
    for row in report["sram_capacity_scenarios"]:
        assert "sram_mib" in row
        assert "sram_mb" not in row

    assert report["mac_dsp_contention"]["systolic_mac_contention_pct"] == 0.0
    assert report["mac_dsp_contention"]["optimizer_dsp_units_required"] == 0
    macro = report["example_256bank_macro"]
    assert macro["banks"] == 256
    assert pytest.approx(macro["macro_mib"], abs=1e-4) == 49.0
    assert pytest.approx(macro["equiv_adamw_16bp_mib"], abs=1e-4) == 256.0
