# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Optional external EDA/formal verification tests (marked `@pytest.mark.eda`)."""

from __future__ import annotations

import shutil

import pytest

from zipsr_silicon.eda.runner import run_sby_formal, run_verilator_lint, run_yosys_audit
from zipsr_silicon.eda.z3_proofs import _import_z3, run_all_z3_proofs


@pytest.mark.eda
def test_verilator_zero_waiver_lint_all_modules() -> None:
    if shutil.which("verilator") is None:
        pytest.skip("verilator not found on PATH")
    res = run_verilator_lint()
    assert res["status"] == "passed", res
    assert res["ok"] is True
    assert res["modules_checked"] == 14


@pytest.mark.eda
def test_yosys_zero_dsp_all_modules() -> None:
    if shutil.which("yosys") is None:
        pytest.skip("yosys not found on PATH")
    res = run_yosys_audit()
    assert res["status"] == "passed", res
    assert res["ok"] is True
    assert res["zero_mul_div_mod_pass"] is True
    assert res["zero_dsp_pass"] is True
    assert res["module_count"] == 14


@pytest.mark.eda
def test_sby_formal_proofs() -> None:
    if shutil.which("sby") is None or shutil.which("yosys") is None or shutil.which("z3") is None:
        pytest.skip("sby/yosys/z3 not found on PATH")
    res = run_sby_formal()
    assert res["status"] == "passed", res
    assert res["ok"] is True
    assert res["proofs_checked"] == 7


@pytest.mark.eda
def test_z3_formal_proofs() -> None:
    if _import_z3() is None:
        pytest.skip("z3-solver not installed")
    res = run_all_z3_proofs()
    assert res["status"] == "passed", res
    assert res["ok"] is True
    assert res["wang_asymmetry"]["ok"] is True
    assert res["muon_ue8m0"]["ok"] is True
    assert res["muon_int8_rtn"]["ok"] is True
    assert res["muon_sg1_cwd"]["ok"] is True
