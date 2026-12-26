# Copyright 2026 A2O Labs (ZipSR-Silicon Authors)
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Governance, PUBLIC_ABI, checkpatch, workflow SHA-pin, version sync, and hygiene contracts."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import zipsr_silicon

ROOT = Path(__file__).resolve().parents[3]


def test_public_abi_matches_top_level_exports() -> None:
    abi = json.loads((ROOT / "docs" / "PUBLIC_ABI.json").read_text(encoding="utf-8"))
    assert sorted(zipsr_silicon.__all__) == abi["top_level_all"]
    assert dir(zipsr_silicon) == sorted(zipsr_silicon.__all__)
    for sym in abi["top_level_all"]:
        assert hasattr(zipsr_silicon, sym), f"Missing public symbol {sym}"


def test_a2o_checkpatch_strict_zero_findings() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / "a2o_checkpatch.py"), "--strict"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"checkpatch failed:\n{proc.stdout}\n{proc.stderr}"


def test_github_actions_pins_and_version_sync() -> None:
    workflows = sorted(str(p) for p in (ROOT / ".github" / "workflows").glob("*.yml"))
    assert len(workflows) == 6
    p_pins = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / "check_github_actions_pins.py"), *workflows],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_pins.returncode == 0, p_pins.stdout + p_pins.stderr

    p_ver = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / "check_version_sync.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ver.returncode == 0, p_ver.stdout + p_ver.stderr
    assert json.loads(p_ver.stdout)["ok"] is True


def test_apache_headers_and_zero_internal_codenames() -> None:
    src_root = ROOT / "src" / "zipsr_silicon"
    for p in sorted(src_root.rglob("*.py")):
        assert "Apache License, Version 2.0" in p.read_text(encoding="utf-8")[:600], str(p)
    for ext in ("*.sv", "*.tla", "*.cpp"):
        for p in sorted(src_root.rglob(ext)):
            assert "SPDX-License-Identifier: Apache-2.0" in p.read_text(encoding="utf-8")[:300], (
                str(p)
            )

    # Scan docs and sources for banned internal lab codenames
    ban_pat = re.compile(
        r"\b(job[\s_-]?e|rsiloop|scratchpad|loop-exec|deputy-global|globaldesk|helios)\b",
        re.IGNORECASE,
    )
    hits: list[str] = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.name in ("a2o_checkpatch.py", "A2O_LINUX_ENGINEERING_STANDARD.md"):
            continue
        if any(part.startswith(".git") or part == "__pycache__" for part in p.parts):
            continue
        if p == Path(__file__).resolve():
            continue
        if p.suffix in (
            ".py",
            ".sv",
            ".sby",
            ".tla",
            ".cpp",
            ".md",
            ".yml",
            ".yaml",
            ".toml",
            ".cff",
            ".txt",
            ".json",
        ):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if ban_pat.search(txt):
                hits.append(str(p.relative_to(ROOT)))
    assert not hits, f"Internal codename leakage found in: {hits}"
