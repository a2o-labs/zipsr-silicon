# Copyright 2026 A2O Labs
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Read-only packaged RTL/formal asset locator and optional external EDA runner."""

from __future__ import annotations

import importlib.resources as ir
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from zipsr_silicon.eda import z3_proofs
from zipsr_silicon.eda.z3_proofs import run_all_z3_proofs

RTL_MODULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("word392_packer", ("word392_packer.sv",)),
    ("word392_unpacker", ("word392_unpacker.sv",)),
    ("bf16_sr_unit", ("bf16_sr_unit.sv",)),
    ("dyn4_sr_divfree", ("dyn4_sr_divfree.sv",)),
    ("prng_arx_zero_mult", ("prng_arx_zero_mult.sv",)),
    ("prng_wang_hash32", ("prng_wang_hash32.sv",)),
    (
        "zipsr_sr_top",
        (
            "zipsr_sr_top.sv",
            "prng_arx_zero_mult.sv",
            "prng_wang_hash32.sv",
            "bf16_sr_unit.sv",
            "word392_packer.sv",
        ),
    ),
    ("nearsram_checkerboard_ctrl", ("nearsram_checkerboard_ctrl.sv",)),
    (
        "nearsram_zipsr_hardip_top",
        (
            "nearsram_zipsr_hardip_top.sv",
            "nearsram_checkerboard_ctrl.sv",
            "zipsr_sr_top.sv",
            "prng_arx_zero_mult.sv",
            "prng_wang_hash32.sv",
            "bf16_sr_unit.sv",
            "word392_packer.sv",
            "word392_unpacker.sv",
            "dyn4_sr_divfree.sv",
        ),
    ),
    (
        "nearsram_zipsr_tdm2d_wrap",
        (
            "nearsram_zipsr_tdm2d_wrap.sv",
            "nearsram_zipsr_hardip_top.sv",
            "nearsram_checkerboard_ctrl.sv",
            "zipsr_sr_top.sv",
            "prng_arx_zero_mult.sv",
            "prng_wang_hash32.sv",
            "bf16_sr_unit.sv",
            "word392_packer.sv",
            "word392_unpacker.sv",
            "dyn4_sr_divfree.sv",
        ),
    ),
    ("muon_ue8m0_scale", ("muon_ue8m0_scale.sv",)),
    ("muon_int8_rtn_quant", ("muon_int8_rtn_quant.sv",)),
    ("muon_sg1_cwd_gate", ("muon_sg1_cwd_gate.sv",)),
    (
        "muon_0dsp_slice_top",
        (
            "muon_0dsp_slice_top.sv",
            "muon_ue8m0_scale.sv",
            "muon_int8_rtn_quant.sv",
            "muon_sg1_cwd_gate.sv",
            "bf16_sr_unit.sv",
            "prng_arx_zero_mult.sv",
        ),
    ),
)

SBY_PROOFS: tuple[str, ...] = (
    "bf16_sr_formal.sby",
    "packer_formal.sby",
    "miter_replay.sby",
    "tdm2d_equiv_formal.sby",
    "muon_ue8m0_formal.sby",
    "muon_int8_rtn_formal.sby",
    "muon_cwd_formal.sby",
)

BAD_GENERIC_CELLS: tuple[str, ...] = ("$mul", "$div", "$mod", "$pow", "$divfloor", "$modfloor")
DSP_SUBSTRS: tuple[str, ...] = ("DSP48", "MULT18X18", "MULT9X9", "SB_MAC16", "DSP_", "MAC_")
_FF_SUBSTRS: tuple[str, ...] = (
    "$DFF",
    "$SDFF",
    "$_DFF",
    "$_SDFF",
    "FDRE",
    "FDSE",
    "FDCE",
    "FDPE",
    "TRELLIS_FF",
    "SB_DFF",
)


def _list_dir_resources(subpkg: str) -> list[str]:
    root = ir.files("zipsr_silicon").joinpath(subpkg)
    if not root.is_dir():
        return []
    return sorted(entry.name for entry in root.iterdir() if entry.is_file())


def list_packaged_assets() -> dict[str, list[str]]:
    """List wheel-packaged RTL and formal files via `importlib.resources` (zero `.cpp`)."""
    return {
        "rtl": _list_dir_resources("rtl"),
        "formal": _list_dir_resources("formal"),
    }


def _stage_subdir(subpkg: str, dest: Path) -> Path:
    out_dir = dest / subpkg
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = ir.files("zipsr_silicon").joinpath(subpkg)
    for entry in src_dir.iterdir():
        if entry.is_file():
            (out_dir / entry.name).write_bytes(entry.read_bytes())
    return out_dir


def _probe_version(binary: str, flag: str) -> str | None:
    path = shutil.which(binary)
    if path is None:
        return None
    proc = subprocess.run([path, flag], capture_output=True, text=True, check=False)
    text = (proc.stdout or proc.stderr).strip()
    return text.splitlines()[0] if text else path


def _probe_z3_python() -> str | None:
    z3 = z3_proofs._import_z3()
    return None if z3 is None else str(z3.get_version_string())


def _probe_tlc_path() -> str | None:
    return shutil.which("tlc") or shutil.which("tlasany") or os.environ.get("TLA2TOOLS_JAR")


def detect_eda_tools() -> dict[str, Any]:
    """Detect optional external EDA/formal binaries and Python `z3-solver`."""
    z3_py = _probe_z3_python()
    tools: dict[str, dict[str, Any]] = {
        "verilator": {
            "path": shutil.which("verilator"),
            "version": _probe_version("verilator", "--version"),
        },
        "yosys": {
            "path": shutil.which("yosys"),
            "version": _probe_version("yosys", "-V"),
        },
        "sby": {
            "path": shutil.which("sby"),
            "version": _probe_version("sby", "--version"),
        },
        "z3_cli": {
            "path": shutil.which("z3"),
            "version": _probe_version("z3", "--version"),
        },
        "z3_python": {
            "available": z3_py is not None,
            "version": z3_py,
        },
        "tlc": {
            "path": _probe_tlc_path(),
            "version": _probe_version("tlc", "-h") if shutil.which("tlc") else None,
        },
    }
    available = [
        name
        for name, info in tools.items()
        if info.get("path") is not None or info.get("available") is True
    ]
    return {"tools": tools, "available": available, "any_available": len(available) > 0}


def _skip_result(tool: str, reason: str) -> dict[str, Any]:
    return {"tool": tool, "status": "skipped", "ok": True, "reason": reason}


def _lint_one_module(
    verilator: str, rtl_dir: Path, top: str, files: tuple[str, ...]
) -> dict[str, Any]:
    cmd = [verilator, "--lint-only", "-Wall", "--top-module", top]
    cmd.extend(str(rtl_dir / fname) for fname in files)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return {
        "module": top,
        "returncode": proc.returncode,
        "ok": proc.returncode == 0,
        "stderr": proc.stderr.strip(),
    }


def run_verilator_lint() -> dict[str, Any]:
    """Run zero-waiver `verilator --lint-only -Wall` on all 14 packaged RTL targets."""
    verilator = shutil.which("verilator")
    if verilator is None:
        return _skip_result("verilator", "verilator not found on PATH")
    with tempfile.TemporaryDirectory(prefix="zipsr_lint_") as tmp:
        rtl_dir = _stage_subdir("rtl", Path(tmp))
        results = [_lint_one_module(verilator, rtl_dir, top, files) for top, files in RTL_MODULES]
    all_ok = all(r["ok"] for r in results)
    return {
        "tool": "verilator",
        "version": _probe_version("verilator", "--version"),
        "status": "passed" if all_ok else "failed",
        "ok": all_ok,
        "modules_checked": len(results),
        "results": results,
    }


def _summarize_yosys_cells(stat_data: dict[str, Any], top: str) -> dict[str, Any]:
    design = stat_data.get("design", {})
    cells = design.get("num_cells_by_type", {})
    bad_generic = {k: v for k, v in cells.items() if k in BAD_GENERIC_CELLS}
    dsp_cells = {k: v for k, v in cells.items() if any(s in k.upper() for s in DSP_SUBSTRS)}
    ff_cnt = sum(v for k, v in cells.items() if any(t in k.upper() for t in _FF_SUBSTRS))
    lut_cnt = sum(v for k, v in cells.items() if "LUT" in k.upper())
    return {
        "module": top,
        "num_cells": int(design.get("num_cells", 0)),
        "lut_cells": int(lut_cnt),
        "ff_cells": int(ff_cnt),
        "bad_generic_cells": bad_generic,
        "dsp_cells": dsp_cells,
    }


def _run_yosys_flow(yosys: str, script: str, json_out: Path, top: str) -> dict[str, Any]:
    cmd = [yosys, "-q", "-p", f"{script}; tee -q -o {json_out} stat -json"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"yosys failed for {top} (rc={proc.returncode}): {proc.stderr.strip()}")
    return _summarize_yosys_cells(json.loads(json_out.read_text(encoding="utf-8")), top)


def _audit_yosys_module(
    yosys: str,
    rtl_dir: Path,
    work_dir: Path,
    top: str,
    files: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    read_cmd = "read_verilog -sv " + " ".join(str(rtl_dir / f) for f in files)
    flows = (
        ("pre_techmap_rtl", f"{read_cmd}; hierarchy -check -top {top}; proc; opt"),
        ("generic_synth", f"{read_cmd}; hierarchy -check -top {top}; synth -top {top}"),
        (
            "synth_xilinx",
            f"{read_cmd}; hierarchy -check -top {top}; synth_xilinx -noiopad -top {top}",
        ),
        ("synth_ecp5", f"{read_cmd}; hierarchy -check -top {top}; synth_ecp5 -top {top}"),
    )
    return {
        key: _run_yosys_flow(yosys, script, work_dir / f"{top}_{key}.json", top)
        for key, script in flows
    }


def _collect_yosys_flows(yosys: str, root: Path) -> dict[str, list[dict[str, Any]]]:
    rtl_dir = _stage_subdir("rtl", root)
    work_dir = root / "work"
    work_dir.mkdir()
    out: dict[str, list[dict[str, Any]]] = {
        "pre_techmap_rtl": [],
        "generic_synth": [],
        "synth_xilinx": [],
        "synth_ecp5": [],
    }
    for top, files in RTL_MODULES:
        for key, summary in _audit_yosys_module(yosys, rtl_dir, work_dir, top, files).items():
            out[key].append(summary)
    return out


def run_yosys_audit() -> dict[str, Any]:
    """Run Yosys 0-DSP / 0-`$mul/$div/$mod` audit across all 14 packaged RTL modules."""
    yosys = shutil.which("yosys")
    if yosys is None:
        return _skip_result("yosys", "yosys not found on PATH")
    with tempfile.TemporaryDirectory(prefix="zipsr_yosys_") as tmp:
        flows_out = _collect_yosys_flows(yosys, Path(tmp))
    zero_mul = all(
        not r["bad_generic_cells"]
        for key in ("pre_techmap_rtl", "generic_synth")
        for r in flows_out[key]
    )
    zero_dsp = all(
        not r["dsp_cells"] and not r["bad_generic_cells"]
        for key in ("synth_xilinx", "synth_ecp5")
        for r in flows_out[key]
    )
    all_ok = zero_mul and zero_dsp
    return {
        "tool": "yosys",
        "version": _probe_version("yosys", "-V"),
        "status": "passed" if all_ok else "failed",
        "ok": all_ok,
        "physical_pnr_ppa_status": "NOT_CLAIMED (cell/LUT/FF/0-DSP counts only; no PDK/PnR)",
        "synthesis_scope": (
            "16-lane checkerboard controller + single-channel 0-DSP quantization/pack slice "
            "(excludes external 49.0 MiB SRAM macro and host momentum arithmetic)."
        ),
        "module_count": len(RTL_MODULES),
        "zero_mul_div_mod_pass": zero_mul,
        "zero_dsp_pass": zero_dsp,
        **flows_out,
    }


def run_sby_formal() -> dict[str, Any]:
    """Run SymbiYosys formal proofs across all 7 packaged `.sby` specifications."""
    sby = shutil.which("sby")
    if sby is None or shutil.which("yosys") is None or shutil.which("z3") is None:
        return _skip_result("sby", "requires sby, yosys, and z3 binaries on PATH")
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="zipsr_sby_") as tmp:
        root = Path(tmp)
        _stage_subdir("rtl", root)
        formal_dir = _stage_subdir("formal", root)
        for sby_file in SBY_PROOFS:
            proc = subprocess.run(
                [sby, "-f", sby_file],
                cwd=formal_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            results.append(
                {
                    "proof": sby_file,
                    "returncode": proc.returncode,
                    "ok": proc.returncode == 0,
                }
            )
    all_ok = all(r["ok"] for r in results)
    return {
        "tool": "sby",
        "status": "passed" if all_ok else "failed",
        "ok": all_ok,
        "proofs_checked": len(results),
        "results": results,
    }


def run_tlc_syntax_check() -> dict[str, Any]:
    """Check `ZipSRSilicon.tla` syntax with `tlasany` (PATH) or `TLA2TOOLS_JAR` in a temp dir."""
    sany = shutil.which("tlasany") or shutil.which("sany")
    jar = os.environ.get("TLA2TOOLS_JAR")
    java = shutil.which("java")
    if sany is not None:
        cmd = [sany, "ZipSRSilicon.tla"]
    elif jar and Path(jar).is_file() and java is not None:
        cmd = [java, "-cp", jar, "tla2sany.SANY", "ZipSRSilicon.tla"]
    else:
        return _skip_result("tlc", "TLA+ tlasany/TLA2TOOLS_JAR not found")
    with tempfile.TemporaryDirectory(prefix="zipsr_tla_") as tmp:
        formal_dir = _stage_subdir("formal", Path(tmp))
        proc = subprocess.run(cmd, cwd=formal_dir, capture_output=True, text=True, check=False)
    ok = proc.returncode == 0
    return {
        "tool": "tlc",
        "status": "passed" if ok else "failed",
        "ok": ok,
        "returncode": proc.returncode,
    }


def run_eda_suite(
    checks: tuple[str, ...] = ("lint", "yosys", "sby", "z3", "tlc"),
) -> dict[str, Any]:
    """Run selected optional EDA/formal verification steps with graceful skip on missing tools."""
    dispatch = {
        "lint": run_verilator_lint,
        "yosys": run_yosys_audit,
        "sby": run_sby_formal,
        "z3": run_all_z3_proofs,
        "tlc": run_tlc_syntax_check,
    }
    results: dict[str, Any] = {}
    for name in checks:
        fn = dispatch.get(name)
        if fn is None:
            raise ValueError(f"Unknown EDA check: {name!r}")
        results[name] = fn()
    skipped = [k for k, v in results.items() if v.get("status") == "skipped"]
    failed = [k for k, v in results.items() if not v.get("ok", False)]
    return {
        "probe": detect_eda_tools(),
        "assets": list_packaged_assets(),
        "results": results,
        "skipped": skipped,
        "failed": failed,
        "ok": len(failed) == 0,
    }
