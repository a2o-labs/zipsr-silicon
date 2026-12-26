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
"""On-chip SRAM trainable parameter capacity model for Near-SRAM ZipSR Hard-IP.

Separates apples-to-apples on-chip RESIDENT state capacity multipliers
(5.2245x vs 16.0 B/p, 4.5714x vs 14.0 B/p, 3.1605x with resident BF16 grads)
from external off-chip optimizer BANDWIDTH TRAFFIC compression (3.4462x: 28.0 -> 8.125 B/p).
"""

from __future__ import annotations

from typing import Any

from zipsr_silicon.core.word392 import (
    PADDED_WORD_BITS,
    PARAMS_PER_WORD,
    SRAM_SAVING_FRAC,
    WORD_BITS,
    WORD_BYTES,
    WORDS_PER_BLOCK128,
)

ZIPSR_RESIDENT_BPP = WORD_BYTES / PARAMS_PER_WORD  # 3.0625 B/p
ZIPSR_PADDED512_BPP = (PADDED_WORD_BITS // 8) / PARAMS_PER_WORD  # 4.0000 B/p
ZIPSR_WITH_BF16_GRAD_BPP = ZIPSR_RESIDENT_BPP + 2.0  # 5.0625 B/p (resident BF16 grad worst-case)
ZIPSR_WITH_FP32_GRAD_BPP = ZIPSR_RESIDENT_BPP + 4.0  # 7.0625 B/p (resident FP32 grad worst-case)
ADAMW_EXT_TRAFFIC_BPP = 28.0
ZIPSR_STREAM_EXT_TRAFFIC_BPP = 2.0 + 2.0 * ZIPSR_RESIDENT_BPP  # 8.125 B/p

_RESIDENT_BASELINES: tuple[tuple[str, str, float], ...] = (
    (
        "mixed_adamw_resident_only_14bp",
        "Mixed-Precision AdamW Resident State Only (BF16 W + FP32 master + FP32 m + FP32 v)",
        14.0,
    ),
    (
        "mixed_adamw_std_16bp",
        "Standard Mixed-Precision AdamW (BF16 W + BF16 g + FP32 master + FP32 m + FP32 v)",
        16.0,
    ),
    (
        "mixed_adamw_fp32grad_18bp",
        "Mixed-Precision AdamW + FP32 Grad (BF16 W + FP32 g + FP32 master + FP32 m + FP32 v)",
        18.0,
    ),
    (
        "zero_bucketed_20bp",
        "Bucketed Distributed AdamW (16 B/p + 4 B/p comm/bucket/padding overhead)",
        20.0,
    ),
    (
        "high_overhead_24bp",
        "Unfused Optimizer + Double-Buffered Grad/Bucket (24 B/p)",
        24.0,
    ),
)

_SRAM_TIERS_MIB: tuple[tuple[str, int], ...] = (
    ("edge_npu_64mib", 64),
    ("accel_die_256mib", 256),
    ("chiplet_3d_sram_1024mib", 1024),
    ("wafer_sram_4096mib", 4096),
)


def _build_word_geometry() -> dict[str, Any]:
    return {
        "word_bits": WORD_BITS,
        "padded_word_bits": PADDED_WORD_BITS,
        "bytes_per_word": WORD_BYTES,
        "params_per_word": PARAMS_PER_WORD,
        "beats_per_block128": WORDS_PER_BLOCK128,
        "bytes_per_block128": WORD_BYTES * WORDS_PER_BLOCK128,
        "tile_32x32_bytes_392": 64 * WORD_BYTES,
        "tile_32x32_bytes_512": 64 * (PADDED_WORD_BITS // 8),
        "sram_saving_vs_512_pct": SRAM_SAVING_FRAC * 100.0,
        "zipsr_resident_bpp": ZIPSR_RESIDENT_BPP,
        "zipsr_padded512_bpp": ZIPSR_PADDED512_BPP,
        "zipsr_with_bf16_grad_bpp": ZIPSR_WITH_BF16_GRAD_BPP,
        "zipsr_with_fp32_grad_bpp": ZIPSR_WITH_FP32_GRAD_BPP,
    }


def _build_multiplier_table() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, label, bpp in _RESIDENT_BASELINES:
        rows.append(
            {
                "baseline": name,
                "label": label,
                "baseline_bpp": bpp,
                "zipsr_streaming_grad_3p0625_multiplier": round(bpp / ZIPSR_RESIDENT_BPP, 4),
                "zipsr_padded512_4p0_multiplier": round(bpp / ZIPSR_PADDED512_BPP, 4),
                "zipsr_resident_bf16_grad_5p0625_multiplier": round(
                    bpp / ZIPSR_WITH_BF16_GRAD_BPP, 4
                ),
                "sram_reduction_pct_streaming_grad": round(
                    (1.0 - ZIPSR_RESIDENT_BPP / bpp) * 100.0, 4
                ),
            }
        )
    return rows


def _build_capacity_scenarios() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for tier_name, mib in _SRAM_TIERS_MIB:
        total_bytes = mib * 1024 * 1024
        usable_85 = int(total_bytes * 0.85)
        rows.append(
            {
                "tier": tier_name,
                "sram_mib": mib,
                "sram_bytes": total_bytes,
                "raw_params_M_adamw_14bp": round((total_bytes / 14.0) / 1e6, 3),
                "raw_params_M_adamw_16bp": round((total_bytes / 16.0) / 1e6, 3),
                "raw_params_M_adamw_20bp": round((total_bytes / 20.0) / 1e6, 3),
                "raw_params_M_zipsr_3p0625bp": round((total_bytes / ZIPSR_RESIDENT_BPP) / 1e6, 3),
                "raw_params_M_zipsr_with_bf16g_5p0625bp": round(
                    (total_bytes / ZIPSR_WITH_BF16_GRAD_BPP) / 1e6, 3
                ),
                "usable85_params_M_adamw_16bp": round((usable_85 / 16.0) / 1e6, 3),
                "usable85_params_M_zipsr_3p0625bp": round(
                    (usable_85 / ZIPSR_RESIDENT_BPP) / 1e6, 3
                ),
                "usable85_params_M_zipsr_with_bf16g_5p0625bp": round(
                    (usable_85 / ZIPSR_WITH_BF16_GRAD_BPP) / 1e6, 3
                ),
                "word392_count_fit_100pct": total_bytes // WORD_BYTES,
                "block128_count_fit_100pct": total_bytes // (WORD_BYTES * WORDS_PER_BLOCK128),
            }
        )
    return rows


def _build_macro_summary(banks: int = 256, depth_words: int = 4096) -> dict[str, Any]:
    macro_bytes = banks * depth_words * WORD_BYTES
    macro_params = banks * depth_words * PARAMS_PER_WORD
    return {
        "banks": banks,
        "bank_width_bits": WORD_BITS,
        "bank_depth_words": depth_words,
        "macro_bytes": macro_bytes,
        "macro_mib": round(macro_bytes / (1024 * 1024), 4),
        "macro_trainable_params": macro_params,
        "macro_trainable_params_M": round(macro_params / 1e6, 4),
        "equiv_adamw_16bp_mib": round((macro_params * 16.0) / (1024 * 1024), 4),
        "note": "External 256-bank SRAM macro sizing example; not synthesized inside nearsram_zipsr_hardip_top.",
    }


def build_sram_capacity_report() -> dict[str, Any]:
    """Compute apples-to-apples SRAM capacity multipliers and separate external traffic ratio."""
    return {
        "positioning": (
            "Near-SRAM Optimizer Hard-IP (independent near-memory / memory-controller IP; "
            "NOT an HBM-free datacenter full-training chip)"
        ),
        "word_geometry": _build_word_geometry(),
        "mac_dsp_contention": {
            "optimizer_dsp_units_required": 0,
            "optimizer_mul_div_mod_cells": 0,
            "systolic_mac_contention_pct": 0.0,
            "synthesis_scope": (
                "16-lane checkerboard controller + single-channel 0-DSP quantization/pack slice "
                "(excludes external 49.0 MiB SRAM macro and host FP32 momentum EMA/rsqrt arithmetic)."
            ),
        },
        "resident_capacity_multipliers": {
            "layer_fused_3p0625_vs_adamw_16bp": round(16.0 / ZIPSR_RESIDENT_BPP, 4),
            "resident_only_3p0625_vs_adamw_14bp": round(14.0 / ZIPSR_RESIDENT_BPP, 4),
            "resident_bf16_grad_5p0625_vs_adamw_16bp": round(16.0 / ZIPSR_WITH_BF16_GRAD_BPP, 4),
        },
        "external_optimizer_traffic_compression": {
            "adamw_step_traffic_bpp": ADAMW_EXT_TRAFFIC_BPP,
            "zipsr_stream_step_traffic_bpp": ZIPSR_STREAM_EXT_TRAFFIC_BPP,
            "compression_ratio_x": round(ADAMW_EXT_TRAFFIC_BPP / ZIPSR_STREAM_EXT_TRAFFIC_BPP, 4),
            "note": "Per-step off-chip DRAM read+write bandwidth ratio (distinct from resident SRAM capacity).",
        },
        "headline_multiplier_vs_16bp": round(16.0 / ZIPSR_RESIDENT_BPP, 4),
        "headline_multiplier_vs_14bp": round(14.0 / ZIPSR_RESIDENT_BPP, 4),
        "honest_worstcase_with_resident_bf16_grad_vs_16bp": round(
            16.0 / ZIPSR_WITH_BF16_GRAD_BPP, 4
        ),
        "multiplier_table": _build_multiplier_table(),
        "sram_capacity_scenarios": _build_capacity_scenarios(),
        "example_256bank_macro": _build_macro_summary(),
    }
