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
"""Pure Python stdlib CLI simulator for ZipSR-Silicon (zero third-party or EDA dependencies)."""

from __future__ import annotations

import argparse
import dataclasses
import json
from typing import Any

from zipsr_silicon.core.bf16_sr import verify_bf16_sr_contracts
from zipsr_silicon.core.dyn4_sr import verify_divfree_contracts
from zipsr_silicon.core.golden_ref import run_golden_self_check
from zipsr_silicon.core.prng import compare_prng_vs_lfsr, verify_wang_asymmetry
from zipsr_silicon.core.word392 import verify_roundtrip_vectors
from zipsr_silicon.eda.runner import list_packaged_assets
from zipsr_silicon.sim.checkerboard_bram import run_checkerboard_suite
from zipsr_silicon.sim.roofline import build_roofline_report
from zipsr_silicon.sim.sram_capacity import build_sram_capacity_report


def _cmd_word392(_args: argparse.Namespace) -> dict[str, Any]:
    stats = verify_roundtrip_vectors(n_vectors=2048)
    data = dataclasses.asdict(stats)
    data["all_pass"] = stats.mismatches == 0 and stats.max_abs_dw == 0
    return data


def _cmd_bf16_sr(_args: argparse.Namespace) -> dict[str, Any]:
    return verify_bf16_sr_contracts()


def _cmd_dyn4_sr(_args: argparse.Namespace) -> dict[str, Any]:
    return verify_divfree_contracts()


def _cmd_prng(args: argparse.Namespace) -> dict[str, Any]:
    rows = compare_prng_vs_lfsr(n_steps=args.steps, n_lanes=args.lanes)
    asym = verify_wang_asymmetry()
    by_name = {r["generator"]: r for r in rows}
    spike_ok = by_name["lfsr30_shift1"]["adj_joint_drop_spike_vs_001"] > 3.0
    return {
        "all_pass": spike_ok and asym["all_pass"],
        "lfsr_has_severe_adjacent_spike": spike_ok,
        "wang_asymmetry": asym,
        "generators": rows,
    }


def _cmd_checkerboard(args: argparse.Namespace) -> dict[str, Any]:
    return run_checkerboard_suite(
        n_cycles=args.cycles,
        n_rmw_blocks=args.rmw_blocks,
        neg_cycles=args.neg_cycles,
    )


def _cmd_sram_capacity(_args: argparse.Namespace) -> dict[str, Any]:
    return build_sram_capacity_report()


def _cmd_roofline(_args: argparse.Namespace) -> dict[str, Any]:
    return build_roofline_report()


def _cmd_selftest(_args: argparse.Namespace) -> dict[str, Any]:
    core_data = run_golden_self_check(n_vectors=1024, prng_steps=512)
    cb = run_checkerboard_suite(n_cycles=1024, n_rmw_blocks=128, neg_cycles=256)
    sram = build_sram_capacity_report()
    assets = list_packaged_assets()
    ok = bool(core_data["ok"] and cb["all_pass"] and len(assets["rtl"]) == 14)
    return {
        "ok": ok,
        "core": core_data,
        "checkerboard": {
            "all_pass": cb["all_pass"],
            "positive_all_zero_conflicts": cb["positive_all_zero_conflicts"],
            "negative_controls_fired": cb["negative_controls_fired"],
        },
        "sram_capacity": {
            **sram["resident_capacity_multipliers"],
            "external_traffic_compression_x": sram["external_optimizer_traffic_compression"][
                "compression_ratio_x"
            ],
            "sram_saving_vs_512_pct": sram["word_geometry"]["sram_saving_vs_512_pct"],
        },
        "roofline": build_roofline_report()["amdahl_boundary_verdict"],
        "packaged_assets": {k: len(v) for k, v in assets.items()},
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zipsr-silicon-sim",
        description="Pure Python stdlib ZipSR-Silicon hardware reference & architecture simulator.",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run the complete pure-CPU golden reference and architecture model self-test.",
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("selftest", help="Run the full pure-CPU self-test.")
    sub.add_parser("word392", help="Verify bit-exact 392-bit wide-word packing and unpacking.")
    sub.add_parser("bf16-sr", help="Verify BF16 stochastic rounding IEEE-754 and unbiasedness.")
    sub.add_parser("dyn4-sr", help="Verify division-free Dyn4 SR shift-add comparator.")
    p_prng = sub.add_parser("prng", help="Compare counter-hash PRNGs against shift-1 LFSR.")
    p_prng.add_argument("--steps", type=int, default=1024)
    p_prng.add_argument("--lanes", type=int, default=32)
    p_cb = sub.add_parser("checkerboard", help="Run 16x16 XOR checkerboard 1R1W BRAM simulator.")
    p_cb.add_argument("--cycles", type=int, default=10240)
    p_cb.add_argument("--rmw-blocks", type=int, default=1280)
    p_cb.add_argument("--neg-cycles", type=int, default=2048)
    sub.add_parser("sram-capacity", help="Compute on-chip SRAM trainable parameter multipliers.")
    sub.add_parser("roofline", help="Compute LPDDR5X vs HBM3/HBM3E Roofline and Amdahl boundary.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `zipsr-silicon-sim`."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    cmd = "selftest" if (args.selftest or args.command is None) else str(args.command)
    dispatch = {
        "selftest": _cmd_selftest,
        "word392": _cmd_word392,
        "bf16-sr": _cmd_bf16_sr,
        "dyn4-sr": _cmd_dyn4_sr,
        "prng": _cmd_prng,
        "checkerboard": _cmd_checkerboard,
        "sram-capacity": _cmd_sram_capacity,
        "roofline": _cmd_roofline,
    }
    report = dispatch[cmd](args)
    print(json.dumps(report, indent=2))
    if "ok" in report:
        return 0 if report["ok"] else 1
    if "all_pass" in report:
        return 0 if report["all_pass"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
