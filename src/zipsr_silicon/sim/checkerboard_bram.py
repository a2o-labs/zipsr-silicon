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
"""2D 16x16 XOR-skewed checkerboard dual-port (1R1W) BRAM conflict simulator.

Scope note:
  - `sim_concurrent_checkerboard_dual_issue` models TWO concurrent 16-bank read streams
    (White-bank GEMM read + Black-bank Optimizer 1R1W RMW on even-aligned 2-row pairs).
  - By contrast, RTL `rtl/nearsram_checkerboard_ctrl.sv` monitors ONE 16-lane read stream
    plus ONE 16-lane write stream across the 256-bank 1R1W array, plus 4-word `TILE_4X4`
    alignment enforcement (`base_row[1:0] == 0 && base_col[1:0] == 0`).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from zipsr_silicon.core.word392 import pack_word392_int, unpack_word392_int

MASK_256 = (1 << 256) - 1
MASK_64 = (1 << 64) - 1
MASK_32 = 0xFFFFFFFF

_W_FLIP = 0x0001_0001_0001_0001_0001_0001_0001_0001
_M4_FLIP = 0x5555_5555_5555_5555
_V4_FLIP = 0xAAAA_AAAA_AAAA_AAAA
_MSC_FLIP = 0x0001_0001
_VSC_FLIP = 0x0002_0002

_BankKey = tuple[int, int]
_StagedBeat = tuple[int, int, int, int, int, int, int]
_WriteItem = tuple[int, int, int, int]


def map_bank_xor_checkerboard(
    r: int,
    c: int,
    skew_disable: bool = False,
) -> tuple[int, int, int]:
    """Map logical `(r, c)` in a 16x16 macro-tile to `(bank_y, bank_x, color)`."""
    r4 = r & 0xF
    c4 = c & 0xF
    if skew_disable:
        bank_x = c4
    else:
        hi = (r4 & 3) ^ ((c4 >> 2) & 3)
        lo = (c4 & 3) ^ ((r4 >> 2) & 3)
        bank_x = (hi << 2) | lo
    return r4, bank_x, (r4 ^ c4) & 1


def _all_tiles_4x4_conflict_free() -> bool:
    for r_hi in range(4):
        for c_hi in range(4):
            t_bx = {
                map_bank_xor_checkerboard(4 * r_hi + dr, 4 * c_hi + dc)[1]
                for dr in range(4)
                for dc in range(4)
            }
            if len(t_bx) != 16:
                return False
    return True


def _collect_bijection_sets() -> tuple[set[_BankKey], set[_BankKey], set[_BankKey], bool]:
    seen: set[_BankKey] = set()
    white: set[_BankKey] = set()
    black: set[_BankKey] = set()
    row_ok = True
    for r in range(16):
        row_bx = set()
        for c in range(16):
            by, bx, col = map_bank_xor_checkerboard(r, c)
            seen.add((by, bx))
            row_bx.add(bx)
            (white if col == 0 else black).add((by, bx))
        row_ok = row_ok and len(row_bx) == 16
    return seen, white, black, row_ok


def verify_bijection_16x16() -> dict[str, Any]:
    """Exhaustively prove `(bank_y, bank_x)` is a 256-bank bijection with 128/128 balance."""
    seen, white, black, row_ok = _collect_bijection_sets()
    col_ok = all(
        len({map_bank_xor_checkerboard(r, c)[1] for r in range(16)}) == 16 for c in range(16)
    )
    tile4x4_ok = _all_tiles_4x4_conflict_free()
    disjoint = len(white.intersection(black)) == 0
    return {
        "unique_physical_banks": len(seen),
        "expected_physical_banks": 256,
        "white_banks": len(white),
        "black_banks": len(black),
        "disjoint_white_black": disjoint,
        "all_16_rows_conflict_free": row_ok,
        "all_16_cols_conflict_free": col_ok,
        "all_16_tiles_4x4_conflict_free": tile4x4_ok,
        "bijection_pass": (
            len(seen) == 256
            and len(white) == 128
            and len(black) == 128
            and disjoint
            and row_ok
            and col_ok
            and tile4x4_ok
        ),
    }


def _gen_lane_coords(mode: str, base_r: int, base_c: int) -> list[tuple[int, int]]:
    if mode in ("ROW", "STREAM_RMW"):
        return [(base_r & 0xF, (base_c + k) & 0xF) for k in range(16)]
    if mode == "COL_TRANSPOSE":
        return [((base_r + k) & 0xF, base_c & 0xF) for k in range(16)]
    if mode == "TILE_4X4":
        return [((base_r & 0xC) | ((k >> 2) & 0x3), (base_c & 0xC) | (k & 0x3)) for k in range(16)]
    raise ValueError(f"Unknown access mode: {mode!r}")


def _eval_pattern_cycle(
    coords: list[tuple[int, int]],
    skew_disable: bool,
) -> tuple[int, int, bool]:
    seen_banks: set[_BankKey] = set()
    seen_bx: set[int] = set()
    b_conf = 0
    c_conf = 0
    for r, c in coords:
        by, bx, _ = map_bank_xor_checkerboard(r, c, skew_disable=skew_disable)
        if (by, bx) in seen_banks:
            b_conf += 1
        seen_banks.add((by, bx))
        if bx in seen_bx:
            c_conf += 1
        seen_bx.add(bx)
    return b_conf, c_conf, (b_conf > 0 or c_conf > 0)


def sim_access_pattern(
    mode: str,
    n_cycles: int,
    skew_disable: bool = False,
) -> dict[str, Any]:
    """Simulate `n_cycles` of 16-wide vector reads on the 16x16 BRAM array."""
    total_lane_ops = n_cycles * 16
    bank_conflicts = 0
    channel_conflicts = 0
    conflict_cycles = 0
    for cyc in range(n_cycles):
        coords = _gen_lane_coords(mode, (cyc * 3) & 0xF, (cyc * 5) & 0xF)
        b_conf, c_conf, had = _eval_pattern_cycle(coords, skew_disable)
        bank_conflicts += b_conf
        channel_conflicts += c_conf
        if had:
            conflict_cycles += 1
    return {
        "mode": mode,
        "skew_disable": skew_disable,
        "cycles": n_cycles,
        "total_lane_ops": total_lane_ops,
        "bank_conflicts": bank_conflicts,
        "channel_conflicts": channel_conflicts,
        "conflict_cycles": conflict_cycles,
        "channel_conflict_rate": round(channel_conflicts / total_lane_ops, 6),
        "conflict_cycle_rate": round(conflict_cycles / n_cycles, 6),
    }


@dataclass
class _RMWCounters:
    bank_conflicts: int = 0
    channel_conflicts: int = 0
    port_conflicts_1rw: int = 0
    rw_same_addr_hazards: int = 0
    conflict_cycles: int = 0
    blocks_committed: int = 0
    words_written: int = 0


@dataclass
class _RMWPipeState:
    bram: dict[_BankKey, dict[int, int]]
    pipe_latency: int
    dual_port_1r1w: bool
    skew_disable: bool
    rd_m_acc: list[int] = field(default_factory=lambda: [0] * 16)
    rd_v_acc: list[int] = field(default_factory=lambda: [0] * 16)
    staged_beats: list[list[_StagedBeat]] = field(default_factory=lambda: [[] for _ in range(16)])
    write_queue: dict[int, list[_WriteItem]] = field(default_factory=dict)
    counters: _RMWCounters = field(default_factory=_RMWCounters)


def _populate_lane_word(
    bram: dict[_BankKey, dict[int, int]],
    golden: dict[tuple[int, int, int], int],
    rng: random.Random,
    coords: tuple[int, int, int, bool],
    scales: tuple[int, int],
) -> None:
    by, bx, _ = map_bank_xor_checkerboard(coords[0], coords[1], skew_disable=coords[3])
    w_bf16 = rng.getrandbits(256)
    m4 = rng.getrandbits(64)
    v4 = rng.getrandbits(64)
    bram[(by, bx)][coords[2]] = pack_word392_int(
        w_bf16, m4, v4, scales[0], scales[1], coords[2] & 7
    )
    golden[(by, bx, coords[2])] = pack_word392_int(
        (w_bf16 ^ _W_FLIP) & MASK_256,
        (m4 ^ _M4_FLIP) & MASK_64,
        (v4 ^ _V4_FLIP) & MASK_64,
        (scales[0] ^ _MSC_FLIP) & MASK_32,
        (scales[1] ^ _VSC_FLIP) & MASK_32,
        coords[2] & 7,
    )


def _populate_block128(
    bram: dict[_BankKey, dict[int, int]],
    golden: dict[tuple[int, int, int], int],
    rng: random.Random,
    blk: int,
    skew_disable: bool,
) -> int:
    lane_scales = [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(16)]
    for beat in range(8):
        addr = ((blk >> 4) << 3) | beat
        for lane in range(16):
            _populate_lane_word(
                bram, golden, rng, (blk & 0xF, lane, addr, skew_disable), lane_scales[lane]
            )
    return 128


def _pack_updated_beat(item: _StagedBeat, new_m_sc: int, new_v_sc: int) -> _WriteItem:
    packed = pack_word392_int(
        (item[4] ^ _W_FLIP) & MASK_256,
        (item[5] ^ _M4_FLIP) & MASK_64,
        (item[6] ^ _V4_FLIP) & MASK_64,
        new_m_sc,
        new_v_sc,
        item[3],
    )
    return (item[0], item[1], item[2], packed)


def _schedule_block_writes(state: _RMWPipeState, cyc: int, lane: int, sc_byte: int) -> None:
    new_m_sc = (state.rd_m_acc[lane] ^ _MSC_FLIP) & MASK_32
    new_v_sc = (((state.rd_v_acc[lane] | (sc_byte << 24)) & MASK_32) ^ _VSC_FLIP) & MASK_32
    base_wr = cyc + state.pipe_latency - 7
    for idx_b, item in enumerate(state.staged_beats[lane]):
        state.write_queue.setdefault(base_wr + idx_b, []).append(
            _pack_updated_beat(item, new_m_sc, new_v_sc)
        )
    state.counters.blocks_committed += 1


def _stage_read_beat(
    state: _RMWPipeState,
    cyc: int,
    lane: int,
    meta: tuple[int, int, int, int],
) -> None:
    by, bx, addr, beat = meta
    w_bf16, m4, v4, sc_byte = unpack_word392_int(state.bram[(by, bx)][addr])
    entry: _StagedBeat = (by, bx, addr, beat, w_bf16, m4, v4)
    if beat == 0:
        state.rd_m_acc[lane] = sc_byte
        state.rd_v_acc[lane] = 0
        state.staged_beats[lane] = [entry]
        return
    state.staged_beats[lane].append(entry)
    if beat < 4:
        state.rd_m_acc[lane] |= sc_byte << (8 * beat)
    elif beat < 7:
        state.rd_v_acc[lane] |= sc_byte << (8 * (beat - 4))
    else:
        _schedule_block_writes(state, cyc, lane, sc_byte)


def _rmw_read_cycle(
    state: _RMWPipeState,
    cyc: int,
) -> tuple[dict[_BankKey, int], bool]:
    blk = cyc >> 3
    beat = cyc & 7
    addr = ((blk >> 4) << 3) | beat
    rd_banks: dict[_BankKey, int] = {}
    rd_bx: set[int] = set()
    had_conflict = False
    for lane in range(16):
        by, bx, _ = map_bank_xor_checkerboard(blk & 0xF, lane, skew_disable=state.skew_disable)
        if (by, bx) in rd_banks:
            state.counters.bank_conflicts += 1
            had_conflict = True
        if bx in rd_bx:
            state.counters.channel_conflicts += 1
            had_conflict = True
        rd_banks[(by, bx)] = addr
        rd_bx.add(bx)
        _stage_read_beat(state, cyc, lane, (by, bx, addr, beat))
    return rd_banks, had_conflict


def _rmw_write_cycle(
    state: _RMWPipeState,
    cyc: int,
    rd_banks: dict[_BankKey, int],
) -> bool:
    if cyc not in state.write_queue:
        return False
    wr_banks: dict[_BankKey, int] = {}
    had_conflict = False
    for s_by, s_bx, s_addr, packed in state.write_queue.pop(cyc):
        if (s_by, s_bx) in wr_banks:
            state.counters.bank_conflicts += 1
            had_conflict = True
        wr_banks[(s_by, s_bx)] = s_addr
        if (s_by, s_bx) in rd_banks:
            if not state.dual_port_1r1w:
                state.counters.port_conflicts_1rw += 1
                had_conflict = True
            if rd_banks[(s_by, s_bx)] == s_addr:
                state.counters.rw_same_addr_hazards += 1
                had_conflict = True
        state.bram[(s_by, s_bx)][s_addr] = packed
        state.counters.words_written += 1
    return had_conflict


def _build_rmw_report(
    state: _RMWPipeState,
    total_cycles: int,
    words_init: int,
    golden: dict[tuple[int, int, int], int],
) -> dict[str, Any]:
    mismatches = sum(
        1 for key, exp in golden.items() if state.bram[(key[0], key[1])][key[2]] != exp
    )
    c = state.counters
    total_conf = (
        c.bank_conflicts + c.channel_conflicts + c.port_conflicts_1rw + c.rw_same_addr_hazards
    )
    return {
        "dual_port_1r1w": state.dual_port_1r1w,
        "skew_disable": state.skew_disable,
        "pipe_latency_cycles": state.pipe_latency,
        "total_cycles": total_cycles,
        "blocks128_committed": c.blocks_committed,
        "words392_processed": c.words_written,
        "params_updated": c.words_written * 16,
        "bytes_streamed_rd_plus_wr": c.words_written * 49 * 2,
        "bank_conflicts": c.bank_conflicts,
        "channel_conflicts": c.channel_conflicts,
        "port_conflicts_1rw": c.port_conflicts_1rw,
        "rw_same_addr_hazards": c.rw_same_addr_hazards,
        "total_conflicts": total_conf,
        "conflict_cycles": c.conflict_cycles,
        "conflict_cycle_rate": round(c.conflict_cycles / total_cycles, 6),
        "bit_exact_392b_mismatches": mismatches,
        "bit_exact_pass": mismatches == 0 and c.words_written == words_init,
    }


def _run_rmw_cycles(state: _RMWPipeState, n_beats: int) -> int:
    total_cycles = n_beats + state.pipe_latency
    for cyc in range(total_cycles):
        rd_banks, r_conf = _rmw_read_cycle(state, cyc) if cyc < n_beats else ({}, False)
        if r_conf or _rmw_write_cycle(state, cyc, rd_banks):
            state.counters.conflict_cycles += 1
    return total_cycles


def sim_streaming_392b_rmw(
    n_blocks128_per_lane: int = 160,
    pipe_latency: int = 9,
    dual_port_1r1w: bool = True,
    skew_disable: bool = False,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Run cycle-accurate 16-lane streaming 392-bit RMW across 256 BRAM banks."""
    rng = random.Random(seed)
    bram: dict[_BankKey, dict[int, int]] = {(by, bx): {} for by in range(16) for bx in range(16)}
    golden: dict[tuple[int, int, int], int] = {}
    words_init = sum(
        _populate_block128(bram, golden, rng, blk, skew_disable)
        for blk in range(n_blocks128_per_lane)
    )
    state = _RMWPipeState(bram, pipe_latency, dual_port_1r1w, skew_disable)
    total_cycles = _run_rmw_cycles(state, n_blocks128_per_lane * 8)
    return _build_rmw_report(state, total_cycles, words_init, golden)


def _color_banks_for_row_pair(r_pair: int, color: int) -> set[_BankKey]:
    banks: set[_BankKey] = set()
    for dr in (0, 1):
        r = r_pair + dr
        for c in range(16):
            if ((r ^ c) & 1) == color:
                by, bx, _ = map_bank_xor_checkerboard(r, c)
                banks.add((by, bx))
    return banks


def _dual_issue_step(cyc: int, partition: bool) -> tuple[int, int, int]:
    phase = (cyc >> 6) & 1
    r_pair = (cyc * 2) & 0xE
    gemm_banks = _color_banks_for_row_pair(r_pair, phase)
    opt_banks = _color_banks_for_row_pair(r_pair, (1 - phase) if partition else phase)
    return len(gemm_banks), len(opt_banks), len(gemm_banks.intersection(opt_banks))


def sim_concurrent_checkerboard_dual_issue(
    n_cycles: int = 10240,
    enable_checkerboard_partition: bool = True,
) -> dict[str, Any]:
    """Simulate two-read-stream GEMM (White) + Optimizer RMW (Black) across 256 banks."""
    dual_read_conflicts = 0
    conflict_cycles = 0
    gemm_words = 0
    opt_words = 0
    for cyc in range(n_cycles):
        g_cnt, o_cnt, ov = _dual_issue_step(cyc, enable_checkerboard_partition)
        gemm_words += g_cnt
        opt_words += o_cnt
        if ov > 0:
            dual_read_conflicts += ov
            conflict_cycles += 1
    return {
        "enable_checkerboard_partition": enable_checkerboard_partition,
        "cycles": n_cycles,
        "gemm_words_served": gemm_words,
        "opt_rmw_words_served": opt_words,
        "dual_read_port_conflicts": dual_read_conflicts,
        "conflict_cycles": conflict_cycles,
        "conflict_cycle_rate": round(conflict_cycles / n_cycles, 6),
        "conflict_free_pass": dual_read_conflicts == 0,
    }


def _run_positive_controls(n_cycles: int, n_rmw_blocks: int) -> dict[str, dict[str, Any]]:
    return {
        "row_16wide": sim_access_pattern("ROW", n_cycles=n_cycles, skew_disable=False),
        "col_transpose_16wide": sim_access_pattern(
            "COL_TRANSPOSE", n_cycles=n_cycles, skew_disable=False
        ),
        "tile_4x4": sim_access_pattern("TILE_4X4", n_cycles=n_cycles, skew_disable=False),
        "stream_392b_rmw_lat9": sim_streaming_392b_rmw(
            n_blocks128_per_lane=n_rmw_blocks, pipe_latency=9, dual_port_1r1w=True
        ),
        "stream_392b_rmw_samebank_lat128_1r1w": sim_streaming_392b_rmw(
            n_blocks128_per_lane=64, pipe_latency=128, dual_port_1r1w=True
        ),
        "concurrent_checkerboard_dual_issue": sim_concurrent_checkerboard_dual_issue(
            n_cycles=n_cycles, enable_checkerboard_partition=True
        ),
    }


def _run_negative_controls(neg_cycles: int) -> dict[str, dict[str, Any]]:
    return {
        "col_transpose_unskewed": sim_access_pattern(
            "COL_TRANSPOSE", n_cycles=neg_cycles, skew_disable=True
        ),
        "tile_4x4_unskewed": sim_access_pattern("TILE_4X4", n_cycles=neg_cycles, skew_disable=True),
        "stream_392b_rmw_samebank_lat128_1rw": sim_streaming_392b_rmw(
            n_blocks128_per_lane=64, pipe_latency=128, dual_port_1r1w=False
        ),
        "concurrent_dual_issue_no_checkerboard": sim_concurrent_checkerboard_dual_issue(
            n_cycles=neg_cycles, enable_checkerboard_partition=False
        ),
    }


def run_checkerboard_suite(
    n_cycles: int = 10240,
    n_rmw_blocks: int = 1280,
    neg_cycles: int = 2048,
) -> dict[str, Any]:
    """Run the full positive and negative 16x16 checkerboard BRAM verification suite."""
    bijection = verify_bijection_16x16()
    pos = _run_positive_controls(n_cycles, n_rmw_blocks)
    neg = _run_negative_controls(neg_cycles)
    pos_ok = (
        bijection["bijection_pass"]
        and pos["row_16wide"]["bank_conflicts"] == 0
        and pos["row_16wide"]["channel_conflicts"] == 0
        and pos["col_transpose_16wide"]["bank_conflicts"] == 0
        and pos["col_transpose_16wide"]["channel_conflicts"] == 0
        and pos["tile_4x4"]["bank_conflicts"] == 0
        and pos["tile_4x4"]["channel_conflicts"] == 0
        and pos["stream_392b_rmw_lat9"]["total_conflicts"] == 0
        and pos["stream_392b_rmw_lat9"]["bit_exact_pass"]
        and pos["stream_392b_rmw_samebank_lat128_1r1w"]["total_conflicts"] == 0
        and pos["stream_392b_rmw_samebank_lat128_1r1w"]["bit_exact_pass"]
        and pos["concurrent_checkerboard_dual_issue"]["conflict_free_pass"]
    )
    neg_ok = (
        neg["col_transpose_unskewed"]["channel_conflicts"] > 0
        and neg["tile_4x4_unskewed"]["channel_conflicts"] > 0
        and neg["stream_392b_rmw_samebank_lat128_1rw"]["port_conflicts_1rw"] > 0
        and neg["concurrent_dual_issue_no_checkerboard"]["dual_read_port_conflicts"] > 0
    )
    bw_read = 256 * 49 * 1.0
    return {
        "architecture": {
            "grid": "16x16 (256 banks)",
            "port_type": "1R1W dual-port BRAM",
            "word_bits": 392,
            "word_bytes": 49,
            "bank_mapping_formula": (
                "bank_y = r[3:0]; bank_x = {(r[1:0]^c[3:2]), (c[1:0]^r[3:2])}; color = r[0]^c[0]"
            ),
            "stream_boundary_note": (
                "Python dual_issue models two concurrent read streams (White GEMM + Black Opt "
                "on even-aligned 2-row pairs); RTL nearsram_checkerboard_ctrl monitors one 16-lane "
                "read + one 16-lane write 1R1W stream with explicit 4-word TILE_4X4 alignment check."
            ),
            "analytical_bw_gbps_per_ghz_read": bw_read,
            "analytical_bw_gbps_per_ghz_1r1w_total": bw_read * 2.0,
            "note_clock": (
                "1.0 GHz is a normalized architectural reference rate (GB/s per GHz), "
                "NOT a physical PnR post-layout Fmax claim."
            ),
        },
        "bijection_proof": bijection,
        "positive_controls": pos,
        "negative_controls": neg,
        "positive_all_zero_conflicts": pos_ok,
        "negative_controls_fired": neg_ok,
        "all_pass": pos_ok and neg_ok,
    }
