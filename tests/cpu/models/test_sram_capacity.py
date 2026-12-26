# Copyright 2026 A2O Labs (ZipSR-Silicon Authors)
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Tests for on-chip SRAM trainable parameter capacity model."""

from __future__ import annotations

import pytest

from zipsr_silicon.models.sram_capacity import build_sram_capacity_report


def test_sram_capacity_multipliers_and_honest_worstcase() -> None:
    report = build_sram_capacity_report()
    geom = report["word_geometry"]
    assert geom["word_bits"] == 392
    assert geom["bytes_per_word"] == 49
    assert pytest.approx(geom["zipsr_resident_bpp"], abs=1e-9) == 3.0625
    assert pytest.approx(geom["zipsr_with_bf16_grad_bpp"], abs=1e-9) == 5.0625
    assert pytest.approx(geom["sram_saving_vs_512_pct"], abs=1e-9) == 23.4375

    assert pytest.approx(report["headline_multiplier_vs_16bp"], abs=1e-4) == 5.2245
    assert pytest.approx(report["headline_multiplier_vs_28bp"], abs=1e-4) == 9.1429
    assert (
        pytest.approx(report["honest_worstcase_with_resident_bf16_grad_vs_16bp"], abs=1e-4)
        == 3.1605
    )
    assert report["mac_dsp_contention"]["systolic_mac_contention_pct"] == 0.0
    assert report["mac_dsp_contention"]["optimizer_dsp_units_required"] == 0

    macro = report["example_256bank_macro"]
    assert macro["banks"] == 256
    assert pytest.approx(macro["macro_mib"], abs=1e-4) == 49.0
    assert pytest.approx(macro["equiv_adamw_16bp_mib"], abs=1e-4) == 256.0
