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
"""LPDDR5X vs HBM3/HBM3E analytical Roofline cycle model and Amdahl boundary analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

ADAMW_OPT_TRAFFIC_BPP = 28.0
ZIPSR_RESIDENT_BPP = 3.0625
ZIPSR_STREAM_OPT_TRAFFIC_BPP = 2.0 + 2.0 * ZIPSR_RESIDENT_BPP  # 8.125 B/p
ADAMW_RESIDENT_BPP = 16.0


@dataclass(frozen=True)
class HardwareTier:
    """First-order hardware bandwidth, compute, and on-chip SRAM tier."""

    name: str
    memory_tech: str
    bw_ext_gbps: float
    compute_bf16_tflops: float
    onchip_sram_mb: int
    nearsram_bw_gbps: float
    eta_compute: float = 0.50
    eta_bw: float = 0.80


@dataclass(frozen=True)
class ModelConfig:
    """Standard Transformer width/depth configuration (~12 * L * d^2 parameters)."""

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
        onchip_sram_mb=256,
        nearsram_bw_gbps=3136.0,
    ),
    HardwareTier(
        name="lpddr5x_256b_workstation",
        memory_tech="LPDDR5X-8533 (256-bit)",
        bw_ext_gbps=273.0,
        compute_bf16_tflops=128.0,
        onchip_sram_mb=1024,
        nearsram_bw_gbps=12544.0,
    ),
    HardwareTier(
        name="lpddr5x_512b_unified",
        memory_tech="LPDDR5X-8533 (512-bit)",
        bw_ext_gbps=546.0,
        compute_bf16_tflops=256.0,
        onchip_sram_mb=2048,
        nearsram_bw_gbps=12544.0,
    ),
    HardwareTier(
        name="gddr6_256b_desktop",
        memory_tech="GDDR6 (256-bit, desktop class)",
        bw_ext_gbps=624.0,
        compute_bf16_tflops=150.0,
        onchip_sram_mb=256,
        nearsram_bw_gbps=12544.0,
    ),
    HardwareTier(
        name="hbm3_sxm_datacenter",
        memory_tech="HBM3 (datacenter SXM class)",
        bw_ext_gbps=3350.0,
        compute_bf16_tflops=989.0,
        onchip_sram_mb=512,
        nearsram_bw_gbps=12544.0,
    ),
    HardwareTier(
        name="hbm3e_datacenter",
        memory_tech="HBM3E (datacenter class)",
        bw_ext_gbps=8000.0,
        compute_bf16_tflops=2250.0,
        onchip_sram_mb=1024,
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
    t_fwd_bwd_s: float
    fwd_bwd_bound: str
    t_opt_adamw_s: float
    t_opt_stream_s: float
    t_opt_eff_s: float
    adamw_fits_sram: bool
    zipsr_fits_sram: bool
    crossover_tokens_10pct: int


def _compute_fwd_bwd_time(
    hw: HardwareTier,
    model: ModelConfig,
    tokens_per_step: int,
    micro_batches: int,
) -> tuple[float, str, float, float]:
    n_p = model.n_params
    s = min(model.seq_len, tokens_per_step)
    eff_flops = hw.compute_bf16_tflops * 1e12 * hw.eta_compute
    eff_bw_ext = hw.bw_ext_gbps * 1e9 * hw.eta_bw
    flops = (
        6.0 * n_p * tokens_per_step + 12.0 * model.n_layers * tokens_per_step * s * model.d_model
    )
    bytes_ext = 6.0 * n_p * micro_batches + 8.0 * model.n_layers * tokens_per_step * model.d_model
    t_comp = flops / eff_flops
    t_mem = bytes_ext / eff_bw_ext
    bound = "compute" if t_comp >= t_mem else "memory"
    return max(t_comp, t_mem), bound, eff_flops, eff_bw_ext


def _compute_step_timing(
    hw: HardwareTier,
    model: ModelConfig,
    tokens_per_step: int,
    micro_batches: int,
) -> _StepTiming:
    t_fb, bound, eff_flops, eff_bw_ext = _compute_fwd_bwd_time(
        hw, model, tokens_per_step, micro_batches
    )
    n_p = model.n_params
    t_opt_adamw = (n_p * ADAMW_OPT_TRAFFIC_BPP) / eff_bw_ext
    t_opt_local = (n_p * ZIPSR_RESIDENT_BPP) / (hw.nearsram_bw_gbps * 1e9 * 0.90)
    t_opt_stream = max((n_p * ZIPSR_STREAM_OPT_TRAFFIC_BPP) / eff_bw_ext, t_opt_local)
    usable_sram = hw.onchip_sram_mb * 1024 * 1024 * 0.85
    zipsr_fits = (n_p * ZIPSR_RESIDENT_BPP) <= usable_sram
    return _StepTiming(
        t_fwd_bwd_s=t_fb,
        fwd_bwd_bound=bound,
        t_opt_adamw_s=t_opt_adamw,
        t_opt_stream_s=t_opt_stream,
        t_opt_eff_s=t_opt_local if zipsr_fits else t_opt_stream,
        adamw_fits_sram=(n_p * ADAMW_RESIDENT_BPP) <= usable_sram,
        zipsr_fits_sram=zipsr_fits,
        crossover_tokens_10pct=int(round(42.0 * (eff_flops / eff_bw_ext))),
    )


def simulate_step_roofline(
    hw: HardwareTier,
    model: ModelConfig,
    tokens_per_step: int,
    micro_batches: int = 1,
) -> dict[str, Any]:
    """Run the analytical Roofline cycle/time model for one training step."""
    st = _compute_step_timing(hw, model, tokens_per_step, micro_batches)
    t_step_adamw = st.t_fwd_bwd_s + st.t_opt_adamw_s
    opt_frac = st.t_opt_adamw_s / t_step_adamw
    ext_reduction: Any = (
        "INF_ONCHIP_0BP"
        if st.zipsr_fits_sram
        else round(ADAMW_OPT_TRAFFIC_BPP / ZIPSR_STREAM_OPT_TRAFFIC_BPP, 4)
    )
    return {
        "hardware": hw.name,
        "memory_tech": hw.memory_tech,
        "model": model.name,
        "d_model": model.d_model,
        "n_layers": model.n_layers,
        "n_params_M": round(model.n_params / 1e6, 2),
        "tokens_per_step": tokens_per_step,
        "fwd_bwd_bound": st.fwd_bwd_bound,
        "adamw_fits_sram_85pct": st.adamw_fits_sram,
        "zipsr_fits_sram_85pct": st.zipsr_fits_sram,
        "t_fwd_bwd_ms": round(st.t_fwd_bwd_s * 1e3, 4),
        "t_opt_adamw_ms": round(st.t_opt_adamw_s * 1e3, 4),
        "t_opt_zipsr_stream_ms": round(st.t_opt_stream_s * 1e3, 4),
        "t_opt_nearsram_eff_ms": round(st.t_opt_eff_s * 1e3, 4),
        "opt_frac_baseline_pct": round(opt_frac * 100.0, 3),
        "amdahl_ceiling_x": round(1.0 / (1.0 - opt_frac), 4),
        "speedup_zipsr_stream_x": round(t_step_adamw / (st.t_fwd_bwd_s + st.t_opt_stream_s), 4),
        "speedup_nearsram_eff_x": round(t_step_adamw / (st.t_fwd_bwd_s + st.t_opt_eff_s), 4),
        "opt_step_speedup_alone_x": round(st.t_opt_adamw_s / st.t_opt_eff_s, 2),
        "ext_opt_traffic_reduction_x": ext_reduction,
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
                "bw_ext_gbps": hw.bw_ext_gbps,
                "compute_bf16_tflops": hw.compute_bf16_tflops,
                "eff_machine_balance_flop_per_byte": round(mb_eff, 2),
                "crossover_tokens_opt_ge_10pct": int(round(42.0 * mb_eff)),
                "crossover_tokens_opt_ge_25pct": int(round(14.0 * mb_eff)),
            }
        )
    return rows


def _build_amdahl_verdict(
    full_grid: list[dict[str, Any]],
    width_sweep_small: list[dict[str, Any]],
) -> dict[str, Any]:
    hbm_rows = [
        r
        for r in full_grid
        if r["hardware"] in ("hbm3_sxm_datacenter", "hbm3e_datacenter")
        and r["tokens_per_step"] >= 262144
        and r["d_model"] >= 2048
    ]
    hbm_max_opt = max(r["opt_frac_baseline_pct"] for r in hbm_rows)
    hbm_max_amdahl = max(r["amdahl_ceiling_x"] for r in hbm_rows)
    lpddr_rows = [
        r
        for r in full_grid
        if r["hardware"].startswith("lpddr5x")
        and r["tokens_per_step"] <= 2048
        and r["d_model"] <= 2048
    ]
    lp_min = min(r["opt_frac_baseline_pct"] for r in lpddr_rows)
    lp_max = max(r["opt_frac_baseline_pct"] for r in lpddr_rows)
    lp_spd = max(r["speedup_nearsram_eff_x"] for r in lpddr_rows)
    unlocks = [
        {
            "hardware": r["hardware"],
            "model": r["model"],
            "n_params_M": r["n_params_M"],
            "opt_frac_baseline_pct": r["opt_frac_baseline_pct"],
            "speedup_nearsram_eff_x": r["speedup_nearsram_eff_x"],
        }
        for r in width_sweep_small
        if (not r["adamw_fits_sram_85pct"]) and r["zipsr_fits_sram_85pct"]
    ]
    return {
        "datacenter_hbm_pretrain_invalid_claim": (
            "REJECT 'HBM-free datacenter full training chip': at T_tok >= 262k on "
            f"HBM3/HBM3E (d >= 2048), optimizer step is at most {hbm_max_opt}% of step time "
            f"(Amdahl ceiling <= {hbm_max_amdahl}x)."
        ),
        "hbm_pretrain_max_opt_frac_pct": hbm_max_opt,
        "hbm_pretrain_max_amdahl_ceiling_x": hbm_max_amdahl,
        "nearsram_hardip_sweet_spot": (
            "VALIDATED Near-SRAM Optimizer Hard-IP regime: LPDDR5X edge/workstation & "
            f"small-batch RLVR/continual (T_tok <= 2048, d <= 2048), where baseline AdamW "
            f"optimizer accounts for {lp_min}%-{lp_max}% of step time and Near-SRAM Hard-IP "
            f"delivers up to {lp_spd}x end-to-end step speedup while unlocking SRAM-resident "
            "training via 5.2245x state compression with 0% MAC/DSP contention."
        ),
        "lpddr5x_small_batch_opt_frac_min_pct": lp_min,
        "lpddr5x_small_batch_opt_frac_max_pct": lp_max,
        "lpddr5x_small_batch_max_speedup_x": lp_spd,
        "sram_resident_unlock_cases_at_1024tok": unlocks,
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
        "lpddr5x_256b_workstation",
        "hbm3_sxm_datacenter",
        "hbm3e_datacenter",
    )
    pretrain_tiers = ("lpddr5x_256b_workstation", "hbm3_sxm_datacenter", "hbm3e_datacenter")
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
            "adamw_resident_bpp": ADAMW_RESIDENT_BPP,
            "eta_compute_default": 0.50,
            "eta_bw_default": 0.80,
        },
        "amdahl_boundary_verdict": _build_amdahl_verdict(full_grid, width_small),
        "tier_amdahl_crossovers": _tier_crossovers(),
        "width_sweep_small_batch_1024tok": width_small,
        "width_sweep_datacenter_pretrain_1Mtok": width_pretrain,
        "full_grid_count": len(full_grid),
        "full_grid": full_grid,
    }
