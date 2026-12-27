# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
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
    assert len(workflows) == 7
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


def test_apache_headers_zero_lint_waivers_and_zero_forbidden_strings() -> None:
    src_root = ROOT / "src" / "zipsr_silicon"
    for p in sorted(src_root.rglob("*.py")):
        head = p.read_text(encoding="utf-8")[:600]
        assert "Apache License, Version 2.0" in head, str(p)
        assert "Copyright 2026 A2O Labs" in head, str(p)
    for ext in ("*.sv", "*.tla"):
        for p in sorted(src_root.rglob(ext)):
            head = p.read_text(encoding="utf-8")[:300]
            assert "SPDX-License-Identifier: Apache-2.0" in head, str(p)
            assert "Copyright 2026 A2O Labs" in head, str(p)
    for p in sorted((src_root / "rtl").glob("*.sv")):
        assert "lint_off" not in p.read_text(encoding="utf-8"), str(p)
    for p in sorted((ROOT / "tb").glob("*.cpp")):
        head = p.read_text(encoding="utf-8")[:300]
        assert "SPDX-License-Identifier: Apache-2.0" in head, str(p)
        assert "Copyright 2026 A2O Labs" in head, str(p)
    for p in sorted((ROOT / "eval").glob("*.sv")):
        head = p.read_text(encoding="utf-8")[:300]
        assert "SPDX-License-Identifier: Apache-2.0" in head, str(p)
        assert "Copyright 2026 A2O Labs" in head, str(p)
        assert "lint_off" not in p.read_text(encoding="utf-8"), str(p)

    # Full forbidden-term hygiene scan across ALL tracked repo files (including .github/)
    ban_terms = (
        r"job[\s_-]?e\b",
        r"stage[\s_-]?1p5",
        r"stage[\s_-]?1\.5",
        r"stage[\s_-]?0\b",
        r"stage[\s_-]?1\b",
        "rsi" + "loop",
        "loop-" + "exec",
        "global" + "desk",
        "deputy-" + "global",
        r"\bru" + r"ling\b",
        "kill-" + "gate",
        r"usd\s*0\." + "00",
        "budget_" + "usd",
        "scratch" + "pad",
        r"zipsr-adamw\s+" + "authors",
        "<nix" + "pkgs>",
        "/" + "home/",
        "/" + "nix/" + "store",
    )
    ban_pat = re.compile("(" + "|".join(ban_terms) + ")", re.IGNORECASE)
    skip_dirs = {
        ".git",
        "__pycache__",
        "venv",
        "dist",
        "build",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".eggs",
    }
    hits: list[str] = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p == Path(__file__).resolve():
            continue
        if p.name in ("a2o_checkpatch.py", "A2O_LINUX_ENGINEERING_STANDARD.md"):
            continue
        rel_parts = p.relative_to(ROOT).parts
        if any(
            part.startswith(".venv") or part in skip_dirs or part.endswith(".egg-info")
            for part in rel_parts
        ):
            continue
        if p.suffix in (
            ".py",
            ".sv",
            ".sby",
            ".tla",
            ".cpp",
            ".sh",
            ".md",
            ".yml",
            ".yaml",
            ".toml",
            ".cff",
            ".txt",
            ".json",
            ".svg",
        ):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = ban_pat.search(txt)
            if m is not None:
                hits.append(f"{p.relative_to(ROOT)}:{m.group(0)}")
    assert not hits, f"Forbidden string leakage found: {hits}"
