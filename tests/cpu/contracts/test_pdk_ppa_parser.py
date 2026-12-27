# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Contracts for Open-PDK config scaffold and fail-closed `ppa_report.v1` parser."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PARSER = ROOT / "pdk" / "parse_ppa_metrics.py"


def _base_meta() -> dict[str, object]:
    return {
        "repo_commit": "ce86c05c9e94",
        "design_top": "nearsram_zipsr_tdm2d_wrap",
        "flow_tool": "orfs-container",
        "pdk_name": "sky130hd",
        "pdk_kind": "foundry_130nm",
        "corner": "tt_025C_1v80",
        "pin_count_total": 796,
        "pin_limited": False,
        "post_synth_mul_cells": 0,
        "post_synth_div_cells": 0,
        "post_synth_dsp_cells": 0,
        "clock_period_ns": 10.0,
        "raw_log_sha256": "a" * 64,
    }


def test_pdk_scaffold_files_exist_and_valid_json() -> None:
    for name in ("nearsram_hardip_raw", "nearsram_tdm2d_wrap", "muon_0dsp_slice_top"):
        cfg_path = ROOT / "pdk" / "librelane" / f"{name}.json"
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert data["PDK"] == "sky130A"
        assert data["VERILOG_FILES"]
        assert (ROOT / "pdk" / "orfs" / "sky130hd" / name / "config.mk").is_file()
        assert (ROOT / "pdk" / "orfs" / "sky130hd" / name / "constraint.sdc").is_file()
    for name in ("nearsram_tdm2d_wrap", "muon_0dsp_slice_top"):
        cfg_mk = ROOT / "pdk" / "orfs" / "asap7" / name / "config.mk"
        assert "predictive_academic_7nm" in cfg_mk.read_text(encoding="utf-8")
        assert (ROOT / "pdk" / "orfs" / "asap7" / name / "constraint.sdc").is_file()


def test_ppa_parser_defaults_unrun_fields_null_and_rejects_bad_inputs(tmp_path: Path) -> None:
    meta_file = tmp_path / "meta.json"
    meta_file.write_text(json.dumps(_base_meta()), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-B", str(PARSER), "--input", str(meta_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["schema_version"] == "zipsr.silicon.ppa_report.v1"
    assert report["post_route_wns_ns"] is None
    assert report["achieved_fmax_mhz"] is None
    assert report["stdcell_area_um2"] is None
    assert report["total_power_mw"] is None
    assert report["power_vcd_backed"] is False
    assert report["drc_violations"] is None
    assert report["lvs_pass"] is None

    # Missing required key MUST fail closed
    bad_missing = _base_meta()
    bad_missing.pop("corner")
    meta_file.write_text(json.dumps(bad_missing), encoding="utf-8")
    p_miss = subprocess.run(
        [sys.executable, "-B", str(PARSER), "--input", str(meta_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_miss.returncode != 0

    # Mismatched pdk_name vs pdk_kind MUST fail closed
    bad_pdk = _base_meta()
    bad_pdk["pdk_name"] = "asap7"
    meta_file.write_text(json.dumps(bad_pdk), encoding="utf-8")
    p_pdk = subprocess.run(
        [sys.executable, "-B", str(PARSER), "--input", str(meta_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_pdk.returncode != 0


def test_ppa_parser_librelane_and_orfs_formats(tmp_path: Path) -> None:
    meta_file = tmp_path / "meta.json"
    raw_file = tmp_path / "raw.json"
    log_file = tmp_path / "run.log"
    log_file.write_text("synth ok\n", encoding="utf-8")
    meta_file.write_text(json.dumps(_base_meta()), encoding="utf-8")
    raw_file.write_text(
        json.dumps(
            {
                "timing__setup__ws": 2.0,
                "design__instance__area__stdcell": 12345.0,
                "magic__drc_error__count": 0,
                "design__lvs_error__count": 0,
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(PARSER),
            "--input",
            str(meta_file),
            "--raw-metrics",
            str(raw_file),
            "--format",
            "librelane",
            "--raw-log",
            str(log_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    rep = json.loads(proc.stdout)
    assert rep["post_route_wns_ns"] == 2.0
    assert rep["achieved_fmax_mhz"] == 125.0
    assert rep["drc_violations"] == 0
    assert rep["lvs_pass"] is True
    assert len(rep["raw_log_sha256"]) == 64
