# Copyright 2026 A2O Labs (ZipSR-Silicon Authors)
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
"""Optional EDA / formal verification CLI wrapper with graceful skip on missing tools."""

from __future__ import annotations

import argparse
import json

from zipsr_silicon.eda.runner import detect_eda_tools, list_packaged_assets, run_eda_suite


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zipsr-silicon-verify",
        description="Optional EDA / formal verifier for packaged ZipSR-Silicon RTL assets.",
    )
    parser.add_argument("--probe", action="store_true", help="Probe available external EDA tools.")
    parser.add_argument(
        "--lint", action="store_true", help="Run Verilator -Wall lint on 9 RTL modules."
    )
    parser.add_argument("--yosys", action="store_true", help="Run Yosys 0-DSP synthesis audit.")
    parser.add_argument("--sby", action="store_true", help="Run SymbiYosys formal proofs.")
    parser.add_argument("--z3", action="store_true", help="Run Z3 SMT proofs.")
    parser.add_argument("--tlc", action="store_true", help="Run TLA+ syntax check.")
    parser.add_argument("--all", action="store_true", help="Run all optional EDA/formal checks.")
    parser.add_argument(
        "--strict-missing",
        action="store_true",
        help="Return non-zero exit code if any requested EDA tool is absent.",
    )
    return parser


def _selected_checks(args: argparse.Namespace) -> list[str]:
    if args.all:
        return ["lint", "yosys", "sby", "z3", "tlc"]
    names = ("lint", "yosys", "sby", "z3", "tlc")
    return [name for name in names if getattr(args, name)]


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``zipsr-silicon-verify``."""
    args = _build_parser().parse_args(argv)
    checks = _selected_checks(args)
    if args.probe or not checks:
        payload = {
            "mode": "probe",
            "ok": True,
            "probe": detect_eda_tools(),
            "assets": list_packaged_assets(),
        }
        print(json.dumps(payload, indent=2))
        return 0
    report = run_eda_suite(tuple(checks))
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        return 1
    if args.strict_missing and report["skipped"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
