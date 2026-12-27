#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Deterministic Open-PDK PnR report parser emitting `zipsr.silicon.ppa_report.v1`.

Enforces fail-closed schema validation:
  - Missing required metadata keys exit non-zero.
  - Strictly enforces `pdk_name` <-> `pdk_kind` pairing (`sky130A`/`sky130hd` are
    `foundry_130nm`; `asap7` is `predictive_academic_7nm`).
  - Unrun physical PPA metrics remain strictly `null` (never fabricated or estimated).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "zipsr.silicon.ppa_report.v1"
SCOPE_DISCLAIMER = (
    "Single-channel 0-DSP optimizer logic slice only; excludes external "
    "49.0 MiB 256-bank SRAM macro and host FP32 EMA/rsqrt arithmetic."
)

PDK_KIND_MAP: dict[str, str] = {
    "sky130A": "foundry_130nm",
    "sky130hd": "foundry_130nm",
    "asap7": "predictive_academic_7nm",
}

REQUIRED_INPUT_KEYS: tuple[str, ...] = (
    "repo_commit",
    "design_top",
    "flow_tool",
    "pdk_name",
    "pdk_kind",
    "corner",
    "pin_count_total",
    "pin_limited",
    "post_synth_mul_cells",
    "post_synth_div_cells",
    "post_synth_dsp_cells",
    "clock_period_ns",
    "raw_log_sha256",
)

OUTPUT_NULLABLE_KEYS: tuple[str, ...] = (
    "post_route_wns_ns",
    "post_route_tns_ns",
    "achieved_fmax_mhz",
    "stdcell_area_um2",
    "die_area_um2",
    "core_utilization_pct",
    "total_wirelength_um",
    "routing_overflow_tracks",
    "total_power_mw",
    "drc_violations",
    "lvs_pass",
)

_HEX12_RE = re.compile(r"^[0-9a-f]{12,40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_librelane_metrics(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "post_route_wns_ns": raw.get("timing__setup__ws"),
        "post_route_tns_ns": raw.get("timing__setup__tns"),
        "stdcell_area_um2": raw.get("design__instance__area__stdcell"),
        "die_area_um2": raw.get("design__die__area"),
        "core_utilization_pct": raw.get("design__instance__utilization"),
        "total_wirelength_um": raw.get("route__wirelength"),
        "routing_overflow_tracks": raw.get("route__drc_errors__iter:0"),
        "total_power_mw": raw.get("power__total"),
        "drc_violations": raw.get("magic__drc_error__count"),
        "lvs_pass": (
            raw.get("design__lvs_error__count") == 0 if "design__lvs_error__count" in raw else None
        ),
    }


def _extract_orfs_metrics(raw: dict[str, Any]) -> dict[str, Any]:
    wns = raw.get("finish__timing__setup__ws")
    period_ps = raw.get("constraints__clocks__details")
    del period_ps
    return {
        "post_route_wns_ns": wns,
        "post_route_tns_ns": raw.get("finish__timing__setup__tns"),
        "stdcell_area_um2": raw.get("finish__design__instance__area"),
        "die_area_um2": raw.get("finish__design__die__area"),
        "core_utilization_pct": raw.get("finish__design__instance__utilization"),
        "total_wirelength_um": raw.get("detailedroute__route__wirelength"),
        "routing_overflow_tracks": raw.get("globalroute__route__drc_errors"),
        "total_power_mw": raw.get("finish__power__total"),
        "drc_violations": raw.get("detailedroute__route__drc_errors"),
        "lvs_pass": None,
    }


def _validate_required_fields(data: dict[str, Any], enforce_zero_dsp: bool) -> None:
    missing = [k for k in REQUIRED_INPUT_KEYS if k not in data]
    if missing:
        raise ValueError(f"Missing required ppa_report.v1 key(s): {', '.join(missing)}")
    pdk_name = str(data["pdk_name"])
    pdk_kind = str(data["pdk_kind"])
    expected_kind = PDK_KIND_MAP.get(pdk_name)
    if expected_kind is None:
        raise ValueError(f"Unsupported pdk_name={pdk_name!r}; allowed={sorted(PDK_KIND_MAP)}")
    if pdk_kind != expected_kind:
        raise ValueError(
            f"pdk_kind mismatch for {pdk_name!r}: got {pdk_kind!r}, expected {expected_kind!r}"
        )
    if not _HEX12_RE.match(str(data["repo_commit"])):
        raise ValueError(f"Invalid repo_commit hex: {data['repo_commit']!r}")
    if not _HEX64_RE.match(str(data["raw_log_sha256"])):
        raise ValueError(f"Invalid raw_log_sha256 (need 64-hex): {data['raw_log_sha256']!r}")
    if enforce_zero_dsp:
        for key in ("post_synth_mul_cells", "post_synth_div_cells", "post_synth_dsp_cells"):
            if int(data[key]) != 0:
                raise ValueError(f"Zero-DSP violation: {key}={data[key]}")


def build_ppa_report(
    meta: dict[str, Any],
    *,
    raw_metrics: dict[str, Any] | None = None,
    source_format: str = "generic",
    enforce_zero_dsp: bool = True,
) -> dict[str, Any]:
    """Build and strictly validate a `zipsr.silicon.ppa_report.v1` JSON object."""
    _validate_required_fields(meta, enforce_zero_dsp=enforce_zero_dsp)
    extracted: dict[str, Any] = {}
    if raw_metrics is not None:
        if source_format == "librelane":
            extracted = _extract_librelane_metrics(raw_metrics)
        elif source_format == "orfs":
            extracted = _extract_orfs_metrics(raw_metrics)
        else:
            extracted = {k: raw_metrics.get(k) for k in OUTPUT_NULLABLE_KEYS}

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "repo_commit": str(meta["repo_commit"]),
        "design_top": str(meta["design_top"]),
        "flow_tool": str(meta["flow_tool"]),
        "pdk_name": str(meta["pdk_name"]),
        "pdk_kind": str(meta["pdk_kind"]),
        "corner": str(meta["corner"]),
        "scope_disclaimer": str(meta.get("scope_disclaimer", SCOPE_DISCLAIMER)),
        "pin_count_total": int(meta["pin_count_total"]),
        "pin_limited": bool(meta["pin_limited"]),
        "post_synth_mul_cells": int(meta["post_synth_mul_cells"]),
        "post_synth_div_cells": int(meta["post_synth_div_cells"]),
        "post_synth_dsp_cells": int(meta["post_synth_dsp_cells"]),
        "clock_period_ns": float(meta["clock_period_ns"]),
    }
    for key in OUTPUT_NULLABLE_KEYS:
        val = extracted.get(key) if raw_metrics is not None else meta.get(key)
        report[key] = val
    report["power_vcd_backed"] = bool(meta.get("power_vcd_backed", False))
    report["raw_log_sha256"] = str(meta["raw_log_sha256"])

    wns_ns = report["post_route_wns_ns"]
    if report["achieved_fmax_mhz"] is None and isinstance(wns_ns, (int, float)):
        eff_period = float(report["clock_period_ns"]) - float(wns_ns)
        if eff_period > 0.0:
            report["achieved_fmax_mhz"] = round(1000.0 / eff_period, 3)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate/parse Open-PDK metrics into zipsr.silicon.ppa_report.v1 JSON."
    )
    parser.add_argument("--input", type=Path, required=True, help="Metadata JSON file.")
    parser.add_argument("--raw-metrics", type=Path, default=None, help="Tool metrics JSON file.")
    parser.add_argument(
        "--format",
        choices=("generic", "librelane", "orfs"),
        default="generic",
        help="Input format for --raw-metrics.",
    )
    parser.add_argument("--raw-log", type=Path, default=None, help="Raw log file to SHA256-hash.")
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSON path.")
    parser.add_argument(
        "--allow-nonzero-dsp",
        action="store_true",
        help="Disable zero-DSP cell enforcement (negative testing only).",
    )
    args = parser.parse_args(argv)

    try:
        meta = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("Metadata JSON root must be an object.")
        if args.raw_log is not None:
            meta["raw_log_sha256"] = _sha256_file(args.raw_log)
        raw_metrics = None
        if args.raw_metrics is not None:
            loaded = json.loads(args.raw_metrics.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("Raw metrics JSON root must be an object.")
            raw_metrics = loaded
        report = build_ppa_report(
            meta,
            raw_metrics=raw_metrics,
            source_format=args.format,
            enforce_zero_dsp=not args.allow_nonzero_dsp,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    text = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
