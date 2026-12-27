# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Tests for pure-stdlib CLI entrypoints, packaged asset manifest, and graceful-skip EDA runner."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from zipsr_silicon.cli import sim as sim_cli
from zipsr_silicon.cli import verify as verify_cli
from zipsr_silicon.eda import runner as eda_runner
from zipsr_silicon.eda import z3_proofs as eda_z3


def test_packaged_assets_complete_and_zero_cpp_in_package() -> None:
    assets = eda_runner.list_packaged_assets()
    assert set(assets.keys()) == {"rtl", "formal"}
    assert len(assets["rtl"]) == 14
    assert len(assets["formal"]) == 15
    assert "nearsram_zipsr_hardip_top.sv" in assets["rtl"]
    assert "ZipSRSilicon.tla" in assets["formal"]
    assert all(not f.endswith(".cpp") for vals in assets.values() for f in vals)


@pytest.mark.parametrize(
    "argv",
    [
        ["--selftest"],
        ["word392"],
        ["bf16-sr"],
        ["dyn4-sr"],
        ["prng", "--steps", "128", "--lanes", "8"],
        ["checkerboard", "--cycles", "64", "--rmw-blocks", "16", "--neg-cycles", "32"],
        ["sram-capacity"],
        ["roofline"],
    ],
)
def test_sim_cli_subcommands_pure_cpu(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = sim_cli.main(argv)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, dict)


def test_python_module_selftest_entrypoint() -> None:
    src_dir = Path(__file__).resolve().parents[3] / "src"
    env = {**os.environ, "PYTHONPATH": str(src_dir)}
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "zipsr_silicon", "--selftest"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["ok"] is True


def test_verify_cli_graceful_skip_when_eda_absent(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(eda_z3, "_import_z3", lambda: None)
    monkeypatch.delenv("TLA2TOOLS_JAR", raising=False)

    rc_probe = verify_cli.main(["--probe"])
    assert rc_probe == 0
    probe_out = json.loads(capsys.readouterr().out)
    assert probe_out["ok"] is True
    assert probe_out["probe"]["available"] == []

    rc_all = verify_cli.main(["--all"])
    assert rc_all == 0
    all_out = json.loads(capsys.readouterr().out)
    assert all_out["ok"] is True
    assert set(all_out["skipped"]) == {"lint", "yosys", "sby", "z3", "tlc"}

    rc_strict = verify_cli.main(["--all", "--strict-missing"])
    assert rc_strict == 2
    capsys.readouterr()
