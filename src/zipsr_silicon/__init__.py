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
"""ZipSR-Silicon: Near-SRAM Optimizer Hard-IP RTL, formal specs, and analytical simulators."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .core.bf16_sr import bf16_u16_to_f32 as bf16_u16_to_f32
    from .core.bf16_sr import fp32_to_bf16_rtn_u16 as fp32_to_bf16_rtn_u16
    from .core.bf16_sr import fp32_to_bf16_sr_u16 as fp32_to_bf16_sr_u16
    from .core.dyn4_sr import mul_shift_add_u32 as mul_shift_add_u32
    from .core.dyn4_sr import sr_divfree_decide as sr_divfree_decide
    from .core.golden_ref import run_golden_self_check as run_golden_self_check
    from .core.prng import arx_zero_mult_hash32 as arx_zero_mult_hash32
    from .core.prng import compare_prng_vs_lfsr as compare_prng_vs_lfsr
    from .core.prng import lowbias32 as lowbias32
    from .core.prng import verify_wang_asymmetry as verify_wang_asymmetry
    from .core.prng import wang_hash32 as wang_hash32
    from .core.word392 import PARAMS_PER_WORD as PARAMS_PER_WORD
    from .core.word392 import SRAM_SAVING_FRAC as SRAM_SAVING_FRAC
    from .core.word392 import WORD_BITS as WORD_BITS
    from .core.word392 import WORD_BYTES as WORD_BYTES
    from .core.word392 import WORDS_PER_BLOCK128 as WORDS_PER_BLOCK128
    from .core.word392 import pack_block128_words as pack_block128_words
    from .core.word392 import pack_word392 as pack_word392
    from .core.word392 import unpack_block128_words as unpack_block128_words
    from .core.word392 import unpack_word392 as unpack_word392
    from .eda.runner import detect_eda_tools as detect_eda_tools
    from .eda.runner import list_packaged_assets as list_packaged_assets
    from .eda.runner import run_eda_suite as run_eda_suite
    from .sim.checkerboard_bram import map_bank_xor_checkerboard as map_bank_xor_checkerboard
    from .sim.checkerboard_bram import run_checkerboard_suite as run_checkerboard_suite
    from .sim.checkerboard_bram import verify_bijection_16x16 as verify_bijection_16x16
    from .sim.roofline import HARDWARE_TIERS as HARDWARE_TIERS
    from .sim.roofline import MODEL_WIDTHS as MODEL_WIDTHS
    from .sim.roofline import HardwareTier as HardwareTier
    from .sim.roofline import ModelConfig as ModelConfig
    from .sim.roofline import build_roofline_report as build_roofline_report
    from .sim.roofline import simulate_step_roofline as simulate_step_roofline
    from .sim.sram_capacity import build_sram_capacity_report as build_sram_capacity_report

__version__ = "0.1.0"

_PUBLIC_EXPORTS: dict[str, tuple[str, str]] = {
    "HARDWARE_TIERS": (".sim.roofline", "HARDWARE_TIERS"),
    "HardwareTier": (".sim.roofline", "HardwareTier"),
    "MODEL_WIDTHS": (".sim.roofline", "MODEL_WIDTHS"),
    "ModelConfig": (".sim.roofline", "ModelConfig"),
    "PARAMS_PER_WORD": (".core.word392", "PARAMS_PER_WORD"),
    "SRAM_SAVING_FRAC": (".core.word392", "SRAM_SAVING_FRAC"),
    "WORD_BITS": (".core.word392", "WORD_BITS"),
    "WORD_BYTES": (".core.word392", "WORD_BYTES"),
    "WORDS_PER_BLOCK128": (".core.word392", "WORDS_PER_BLOCK128"),
    "arx_zero_mult_hash32": (".core.prng", "arx_zero_mult_hash32"),
    "bf16_u16_to_f32": (".core.bf16_sr", "bf16_u16_to_f32"),
    "build_roofline_report": (".sim.roofline", "build_roofline_report"),
    "build_sram_capacity_report": (".sim.sram_capacity", "build_sram_capacity_report"),
    "compare_prng_vs_lfsr": (".core.prng", "compare_prng_vs_lfsr"),
    "detect_eda_tools": (".eda.runner", "detect_eda_tools"),
    "fp32_to_bf16_rtn_u16": (".core.bf16_sr", "fp32_to_bf16_rtn_u16"),
    "fp32_to_bf16_sr_u16": (".core.bf16_sr", "fp32_to_bf16_sr_u16"),
    "list_packaged_assets": (".eda.runner", "list_packaged_assets"),
    "lowbias32": (".core.prng", "lowbias32"),
    "map_bank_xor_checkerboard": (".sim.checkerboard_bram", "map_bank_xor_checkerboard"),
    "mul_shift_add_u32": (".core.dyn4_sr", "mul_shift_add_u32"),
    "pack_block128_words": (".core.word392", "pack_block128_words"),
    "pack_word392": (".core.word392", "pack_word392"),
    "run_checkerboard_suite": (".sim.checkerboard_bram", "run_checkerboard_suite"),
    "run_eda_suite": (".eda.runner", "run_eda_suite"),
    "run_golden_self_check": (".core.golden_ref", "run_golden_self_check"),
    "simulate_step_roofline": (".sim.roofline", "simulate_step_roofline"),
    "sr_divfree_decide": (".core.dyn4_sr", "sr_divfree_decide"),
    "unpack_block128_words": (".core.word392", "unpack_block128_words"),
    "unpack_word392": (".core.word392", "unpack_word392"),
    "verify_bijection_16x16": (".sim.checkerboard_bram", "verify_bijection_16x16"),
    "verify_wang_asymmetry": (".core.prng", "verify_wang_asymmetry"),
    "wang_hash32": (".core.prng", "wang_hash32"),
}

__all__ = sorted(["__version__", *_PUBLIC_EXPORTS.keys()])


def __getattr__(name: str) -> Any:
    spec = _PUBLIC_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    val = getattr(importlib.import_module(mod_name, __name__), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(__all__)
