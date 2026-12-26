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
"""LPDDR5X-8533 vs HBM3/HBM3E byte-conserving Roofline cycle model and Amdahl boundary.

Key byte-conservation invariants:
  1. When baseline mixed-precision AdamW (16.0 B/p) fits inside 85% usable on-chip SRAM,
     baseline optimizer traffic executes on local 1R1W SRAM (`eff_bw_sram`) rather than
     incurring a spurious 28.0 B/p external DRAM penalty.
  2. Three explicit, byte-conserving ZipSR execution regimes are reported on every grid point:
     - `unfused_resident_5p0625bp`: full-model BF16 gradients (2.0 B/p) must fit alongside
       3.0625 B/p state (total 5.0625 B/p <= 85% SRAM); otherwise falls back to 8.125 B/p stream.
     - `unfused_dram_grad_2bp`: 3.0625 B/p state stays in SRAM; if 5.0625 B/p overflows SRAM,
       unfused optimizer reads the 2.0 B/p BF16 gradient written during backward from DRAM.
     - `layer_fused_mb1_3p0625bp`: explicitly scoped to `micro_batches == 1` layer-by-layer
       backward fusion (single-layer grad consumed immediately in the 15% scratch headroom,
       deducting on-chip weight external reads during fwd/bwd when weights fit in SRAM).
  3. Non-recomputed activation traffic (`8 * L * T_tok * d_model`) matches non-recomputed
     Transformer trunk FLOPs (`6 * N * T_tok + 12 * L * T_tok * S * d_model`), where
     `N = 12 * L * d_model^2` represents Transformer trunk parameters excluding vocabulary embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

ADAMW_OPT_TRAFFIC_BPP = 28.0
ZIPSR_RESIDENT_BPP = 3.0625
ZIPSR_RESIDENT_WITH_BF16_GRAD_BPP = 5.0625
ZIPSR_STREAM_OPT_TRAFFIC_BPP = 2.0 + 2.0 * ZIPSR_RESIDENT_BPP  # 8.125 B/p
ADAMW_RESIDENT_BPP = 16.0


@dataclass(frozen=True)
class HardwareTier:
    """First-order hardware bandwidth, compute, and binary MiB on-chip SRAM tier."""

    name: str
    memory_tech: str
    bw_ext_gbps: float
    compute_bf16_tflops: float
    onchip_sram_mib: int
    nearsram_bw_gbps: float
    eta_compute: float = 0.50
    eta_bw: float = 0.80


@dataclass(frozen=True)
class ModelConfig:
    """Transformer trunk width/depth configuration (`12 * L * d_model^2`, excluding vocab embeddings)."""

    name: str
    d_model: int
    n_layers: int
    seq_len: int

    @property
    def n_params(self) -> int:
        return 12 * self.n_layers * self.d_model * self.d_model


HARDWARE_TIERS: tuple[HardwareTier, ...] = (
    HardwareTier(
        name="lpddr5x_128b_edge",
        memory_tech="LPDDR5X-8533 (128-bit)",
        bw_ext_gbps=136.5,
        compute_bf16_tflops=64.0,
        onchip_sram_mib=256,
        nearsram_bw_gbps=3136.0,
    ),
    HardwareTier(
        name="lpddr5x_256b_chiplet_sram",
        memory_tech="LPDDR5X-8533 (256-bit) + 1024 MiB Near-SRAM/3D-SRAM Chiplet",
        bw_ext_gbps=273.0,
        compute_bf16_tflops=128.0,
        onchip_sram_mib=1024,
        nearsram_bw_gbps=12544.0,
    ),
    HardwareTier(
        name="lpddr5x_512b_unified",
        memory_tech="LPDDR5X-8533 (512-bit) + 2048 MiB Near-SRAM/3D-SRAM",
        bw_ext_gbps=546.0,
        compute_bf16_tflops=256.0,
        onchip_sram_mib=2048,
        nearsram_bw_gbps=12544.0,
    ),
    HardwareTier(
        name="gddr6_256b_desktop",
        memory_tech="GDDR6 (256-bit, desktop class)",
        bw_ext_gbps=624.0,
        compute_bf16_tflops=150.0,
        onchip_sram_mib=256,
        nearsram_bw_gbps=12544.0,
    ),
    HardwareTier(
        name="hbm3_sxm_datacenter",
        memory_tech="HBM3 (datacenter SXM class)",
        bw_ext_gbps=3350.0,
        compute_bf16_tflops=989.0,
        onchip_sram_mib=512,
        nearsram_bw_gbps=12544.0,
    ),
    HardwareTier(
        name="hbm3e_datacenter",
        memory_tech="HBM3E (datacenter class)",
        bw_ext_gbps=8000.0,
        compute_bf16_tflops=2250.0,
        onchip_sram_mib=1024,
        nearsram_bw_gbps=12544.0,
    ),
)

MODEL_WIDTHS: tuple[ModelConfig, ...] = (
    ModelConfig(name="width_512_38M", d_model=512, n_layers=12, seq_len=1024),
    ModelConfig(name="width_1024_201M", d_model=1024, n_layers=16, seq_len=1024),
    ModelConfig(name="width_2048_1.2B", d_model=2048, n_layers=24, seq_len=2048),
    ModelConfig(name="width_4096_6.4B", d_model=4096, n_layers=32, seq_len=2048),
    ModelConfig(name="width_8192_32.2B", d_model=8192, n_layers=40, seq_len=4096),
)

_TOKEN_REGIMES: tuple[tuple[str, int], ...] = (
    ("edge_rlvr_512tok", 512),
    ("small_batch_1024tok", 1024),
    ("rlvr_micro_2048tok", 2048),
    ("sft_mid_16384tok", 16384),
    ("pretrain_262ktok", 262144),
    ("pretrain_1Mtok", 1048576),
)


@dataclass(frozen=True)
class _StepTiming:
    t_fb_unfused_s: float
    t_fb_layer_fused_s: float
    fwd_bwd_bound: str
    t_opt_adamw_s: float
    t_opt_stream_s: float
    t_opt_unfused_res5_s: float
    t_opt_unfused_dram_g_s: float
    t_opt_layer_fused_s: float
    adamw_fits_sram: bool
    zipsr_3p0625_fits_sram: bool
    zipsr_5p0625_fits_sram: bool
    crossover_tokens_10pct: int


def _compute_fwd_bwd_times(
    hw: HardwareTier,
    model: ModelConfig,
    tokens_per_step: int,
    micro_batches: int,
) -> tuple[float, float, str, float, float]:
    n_p = model.n_params
    s = min(model.seq_len, tokens_per_step)
    eff_flops = hw.compute_bf16_tflops * 1e12 * hw.eta_compute
    eff_bw_ext = hw.bw_ext_gbps * 1e9 * hw.eta_bw
    flops = (
        6.0 * n_p * tokens_per_step + 12.0 * model.n_layers * tokens_per_step * s * model.d_model
    )
    bytes_act = 8.0 * model.n_layers * tokens_per_step * model.d_model
    t_comp = flops / eff_flops
    t_mem_ext = (6.0 * n_p * micro_batches + bytes_act) / eff_bw_ext
    t_mem_sram_w = max(
        bytes_act / eff_bw_ext, (6.0 * n_p * micro_batches) / (hw.nearsram_bw_gbps * 1e9 * 0.90)
    )
    bound = "compute" if t_comp >= t_mem_ext else "memory"
    return max(t_comp, t_mem_ext), max(t_comp, t_mem_sram_w), bound, eff_flops, eff_bw_ext


def _sram_fit_flags(hw: HardwareTier, n_p: int) -> tuple[bool, bool, bool]:
    usable = hw.onchip_sram_mib * 1024 * 1024 * 0.85
    return (
        (n_p * ADAMW_RESIDENT_BPP) <= usable,
        (n_p * ZIPSR_RESIDENT_BPP) <= usable,
        (n_p * ZIPSR_RESIDENT_WITH_BF16_GRAD_BPP) <= usable,
    )


def _compute_opt_times(
    hw: HardwareTier,
    n_p: int,
    eff_bw_ext: float,
    micro_batches: int,
) -> tuple[float, float, float, float, float, bool, bool, bool]:
    eff_bw_sram = hw.nearsram_bw_gbps * 1e9 * 0.90
    adamw_fits, z3_fits, z5_fits = _sram_fit_flags(hw, n_p)
    t_adamw = (
        (n_p * ADAMW_RESIDENT_BPP) / eff_bw_sram
        if adamw_fits
        else (n_p * ADAMW_OPT_TRAFFIC_BPP) / eff_bw_ext
    )
    t_local = (n_p * ZIPSR_RESIDENT_BPP) / eff_bw_sram
    t_stream = max((n_p * ZIPSR_STREAM_OPT_TRAFFIC_BPP) / eff_bw_ext, t_local)
    t_dram_g = (
        t_local if z5_fits else (max((n_p * 2.0) / eff_bw_ext, t_local) if z3_fits else t_stream)
    )
    return (
        t_adamw,
        t_stream,
        t_local if z5_fits else t_stream,
        t_dram_g,
        t_local if (z3_fits and micro_batches == 1) else t_stream,
        adamw_fits,
        z3_fits,
        z5_fits,
    )


def _compute_step_timing(
    hw: HardwareTier,
    model: ModelConfig,
    tokens_per_step: int,
    micro_batches: int,
) -> _StepTiming:
    t_fb_u, t_fb_lf, bound, eff_flops, eff_bw_ext = _compute_fwd_bwd_times(
        hw, model, tokens_per_step, micro_batches
    )
    opt = _compute_opt_times(hw, model.n_params, eff_bw_ext, micro_batches)
    use_sram_w = opt[6] and micro_batches == 1
    return _StepTiming(
        t_fb_unfused_s=t_fb_u,
        t_fb_layer_fused_s=t_fb_lf if use_sram_w else t_fb_u,
        fwd_bwd_bound=bound,
        t_opt_adamw_s=opt[0],
        t_opt_stream_s=opt[1],
        t_opt_unfused_res5_s=opt[2],
        t_opt_unfused_dram_g_s=opt[3],
        t_opt_layer_fused_s=opt[4],
        adamw_fits_sram=opt[5],
        zipsr_3p0625_fits_sram=opt[6],
        zipsr_5p0625_fits_sram=opt[7],
        crossover_tokens_10pct=int(round(42.0 * (eff_flops / eff_bw_ext))),
    )


def simulate_step_roofline(
    hw: HardwareTier,
    model: ModelConfig,
    tokens_per_step: int,
    micro_batches: int = 1,
) -> dict[str, Any]:
    """Run byte-conserving analytical Roofline model across all 3 ZipSR regimes."""
    st = _compute_step_timing(hw, model, tokens_per_step, micro_batches)
    t_step_adamw = st.t_fb_unfused_s + st.t_opt_adamw_s
    opt_frac = st.t_opt_adamw_s / t_step_adamw
    return {
        "hardware": hw.name,
        "memory_tech": hw.memory_tech,
        "onchip_sram_mib": hw.onchip_sram_mib,
        "model": model.name,
        "d_model": model.d_model,
        "n_layers": model.n_layers,
        "n_params_M": round(model.n_params / 1e6, 2),
        "tokens_per_step": tokens_per_step,
        "micro_batches": micro_batches,
        "fwd_bwd_bound": st.fwd_bwd_bound,
        "adamw_fits_sram_85pct": st.adamw_fits_sram,
        "zipsr_3p0625_fits_sram_85pct": st.zipsr_3p0625_fits_sram,
        "zipsr_5p0625_fits_sram_85pct": st.zipsr_5p0625_fits_sram,
        "t_fwd_bwd_ms": round(st.t_fb_unfused_s * 1e3, 4),
        "t_opt_adamw_ms": round(st.t_opt_adamw_s * 1e3, 4),
        "t_opt_zipsr_stream_ms": round(st.t_opt_stream_s * 1e3, 4),
        "opt_frac_baseline_pct": round(opt_frac * 100.0, 3),
        "amdahl_ceiling_x": round(1.0 / (1.0 - opt_frac), 4),
        "speedup_zipsr_stream_x": round(t_step_adamw / (st.t_fb_unfused_s + st.t_opt_stream_s), 4),
        "speedup_unfused_resident_5p0625bp_x": round(
            t_step_adamw / (st.t_fb_unfused_s + st.t_opt_unfused_res5_s), 4
        ),
        "speedup_unfused_dram_grad_2bp_x": round(
            t_step_adamw / (st.t_fb_unfused_s + st.t_opt_unfused_dram_g_s), 4
        ),
        "speedup_layer_fused_mb1_3p0625bp_x": round(
            t_step_adamw / (st.t_fb_layer_fused_s + st.t_opt_layer_fused_s), 4
        ),
        "crossover_tokens_opt10pct": st.crossover_tokens_10pct,
    }


def _tier_crossovers() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for hw in HARDWARE_TIERS:
        mb_eff = (hw.compute_bf16_tflops * 1e12 * hw.eta_compute) / (
            hw.bw_ext_gbps * 1e9 * hw.eta_bw
        )
        rows.append(
            {
                "hardware": hw.name,
                "memory_tech": hw.memory_tech,
                "onchip_sram_mib": hw.onchip_sram_mib,
                "bw_ext_gbps": hw.bw_ext_gbps,
                "compute_bf16_tflops": hw.compute_bf16_tflops,
                "eff_machine_balance_flop_per_byte": round(mb_eff, 2),
                "crossover_tokens_opt_ge_10pct": int(round(42.0 * mb_eff)),
                "crossover_tokens_opt_ge_25pct": int(round(14.0 * mb_eff)),
            }
        )
    return rows


def _pick_row(grid: list[dict[str, Any]], hw: str, model: str, tok: int) -> dict[str, Any]:
    for r in grid:
        if r["hardware"] == hw and r["model"] == model and r["tokens_per_step"] == tok:
            return r
    raise KeyError(f"Missing grid row ({hw}, {model}, {tok})")


def _build_amdahl_verdict(full_grid: list[dict[str, Any]]) -> dict[str, Any]:
    hbm_rows = [
        r
        for r in full_grid
        if r["hardware"] in ("hbm3_sxm_datacenter", "hbm3e_datacenter")
        and r["tokens_per_step"] >= 262144
        and r["d_model"] >= 2048
    ]
    hbm_max_opt = max(r["opt_frac_baseline_pct"] for r in hbm_rows)
    hbm_max_amdahl = max(r["amdahl_ceiling_x"] for r in hbm_rows)
    r_201m_512 = _pick_row(full_grid, "lpddr5x_256b_chiplet_sram", "width_1024_201M", 512)
    r_38m_256 = _pick_row(full_grid, "lpddr5x_128b_edge", "width_512_38M", 512)
    r_201m_2048 = _pick_row(full_grid, "lpddr5x_512b_unified", "width_1024_201M", 512)
    r_38m_1024 = _pick_row(full_grid, "lpddr5x_256b_chiplet_sram", "width_512_38M", 512)
    return {
        "datacenter_hbm_pretrain_invalid_claim": (
            "REJECT 'HBM-free datacenter full training chip': at T_tok >= 262k on "
            f"HBM3/HBM3E (d >= 2048), optimizer step is at most {hbm_max_opt}% of step time "
            f"(Amdahl ceiling <= {hbm_max_amdahl}x)."
        ),
        "hbm_pretrain_max_opt_frac_pct": hbm_max_opt,
        "hbm_pretrain_max_amdahl_ceiling_x": hbm_max_amdahl,
        "key_validated_lpddr5x_points": {
            "edge_256mib_38M_t512_full_resident_5p0625bp": {
                "opt_frac_baseline_pct": r_38m_256["opt_frac_baseline_pct"],
                "speedup_unfused_resident_5p0625bp_x": r_38m_256[
                    "speedup_unfused_resident_5p0625bp_x"
                ],
            },
            "chiplet_1024mib_201M_t512": {
                "opt_frac_baseline_pct": r_201m_512["opt_frac_baseline_pct"],
                "speedup_unfused_resident_5p0625bp_x": r_201m_512[
                    "speedup_unfused_resident_5p0625bp_x"
                ],
                "speedup_unfused_dram_grad_2bp_x": r_201m_512["speedup_unfused_dram_grad_2bp_x"],
                "speedup_layer_fused_mb1_3p0625bp_x": r_201m_512[
                    "speedup_layer_fused_mb1_3p0625bp_x"
                ],
            },
            "unified_2048mib_201M_t512_full_resident_5p0625bp": {
                "opt_frac_baseline_pct": r_201m_2048["opt_frac_baseline_pct"],
                "speedup_unfused_resident_5p0625bp_x": r_201m_2048[
                    "speedup_unfused_resident_5p0625bp_x"
                ],
            },
            "chiplet_1024mib_38M_t512_both_fit_sram": {
                "opt_frac_baseline_pct": r_38m_1024["opt_frac_baseline_pct"],
                "speedup_unfused_resident_5p0625bp_x": r_38m_1024[
                    "speedup_unfused_resident_5p0625bp_x"
                ],
            },
        },
    }


def _sweep_full_grid() -> list[dict[str, Any]]:
    grid: list[dict[str, Any]] = []
    for hw in HARDWARE_TIERS:
        for model in MODEL_WIDTHS:
            for regime_name, t_tok in _TOKEN_REGIMES:
                row = simulate_step_roofline(hw, model, t_tok)
                row["regime"] = regime_name
                grid.append(row)
    return grid


def build_roofline_report() -> dict[str, Any]:
    """Sweep all 6 hardware tiers x 5 model widths x 6 token regimes (180 grid points)."""
    full_grid = _sweep_full_grid()
    small_tiers = (
        "lpddr5x_128b_edge",
        "lpddr5x_256b_chiplet_sram",
        "lpddr5x_512b_unified",
        "hbm3_sxm_datacenter",
        "hbm3e_datacenter",
    )
    pretrain_tiers = ("lpddr5x_256b_chiplet_sram", "hbm3_sxm_datacenter", "hbm3e_datacenter")
    width_small = [
        r for r in full_grid if r["hardware"] in small_tiers and r["tokens_per_step"] == 1024
    ]
    width_pretrain = [
        r
        for r in full_grid
        if r["hardware"] in pretrain_tiers
        and r["tokens_per_step"] == 1048576
        and r["d_model"] in (2048, 4096, 8192)
    ]
    return {
        "constants": {
            "adamw_opt_traffic_bpp": ADAMW_OPT_TRAFFIC_BPP,
            "zipsr_stream_opt_traffic_bpp": ZIPSR_STREAM_OPT_TRAFFIC_BPP,
            "zipsr_stream_ext_traffic_reduction_x": round(
                ADAMW_OPT_TRAFFIC_BPP / ZIPSR_STREAM_OPT_TRAFFIC_BPP, 4
            ),
            "zipsr_resident_bpp": ZIPSR_RESIDENT_BPP,
            "zipsr_resident_with_bf16_grad_bpp": ZIPSR_RESIDENT_WITH_BF16_GRAD_BPP,
            "adamw_resident_bpp": ADAMW_RESIDENT_BPP,
            "eta_compute_default": 0.50,
            "eta_bw_default": 0.80,
            "param_count_note": "ModelConfig.n_params = 12 * L * d_model^2 (Transformer trunk only, excluding vocabulary embeddings).",
            "activation_model_note": "Non-recomputed activation traffic (8 * L * T_tok * d_model) matched with non-recomputed 6 * N * T_tok FLOPs.",
            "reference_clock_disclaimer": (
                "1.0 GHz is a normalized architectural reference rate (GB/s per GHz), "
                "NOT a physical post-PnR signed-off Fmax claim."
            ),
        },
        "amdahl_boundary_verdict": _build_amdahl_verdict(full_grid),
        "tier_amdahl_crossovers": _tier_crossovers(),
        "width_sweep_small_batch_1024tok": width_small,
        "width_sweep_datacenter_pretrain_1Mtok": width_pretrain,
        "full_grid_count": len(full_grid),
        "full_grid": full_grid,
    }
