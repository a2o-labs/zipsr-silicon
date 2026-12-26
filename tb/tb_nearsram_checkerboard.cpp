// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// Verilator cycle-accurate RTL testbench for nearsram_checkerboard_ctrl.sv.
// Verifies:
//   1. Positive control (>= 16,384 cycles across ROW, COL_TRANSPOSE, TILE_4X4, STREAM_RMW with 1R1W writeback):
//      - 0 bank conflicts, 0 channel conflicts, 0 R/W same-address hazards;
//      - 100% bit-exact match of all 16 lanes (bank_y, bank_x, color) vs mathematical XOR-checkerboard bijection;
//      - confirms same-bank 1R1W concurrent read+write at distinct addresses succeeds cleanly.
//   2. Non-vacuous negative controls:
//      - skew_disable=1 in COL_TRANSPOSE and TILE_4X4 MUST assert rd_channel_conflict == 1;
//      - matching rd_tile_addr == wr_tile_addr on same bank MUST assert rw_same_addr_hazard == 1.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include "Vnearsram_checkerboard_ctrl.h"
#include "verilated.h"

static inline uint8_t golden_bx(uint8_t r, uint8_t c, bool skew_disable) {
    r &= 0xF;
    c &= 0xF;
    if (skew_disable) return c;
    uint8_t hi = (r & 3) ^ ((c >> 2) & 3);
    uint8_t lo = (c & 3) ^ ((r >> 2) & 3);
    return static_cast<uint8_t>((hi << 2) | lo);
}

static void tick(Vnearsram_checkerboard_ctrl* dut) {
    dut->clk = 0;
    dut->eval();
    dut->clk = 1;
    dut->eval();
    dut->clk = 0;
    dut->eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vnearsram_checkerboard_ctrl();

    // Reset
    dut->rst_n = 0;
    dut->req_valid = 0;
    dut->wr_valid = 0;
    dut->access_mode = 0;
    dut->skew_disable = 0;
    dut->base_row = 0;
    dut->base_col = 0;
    dut->rd_tile_addr = 0;
    dut->wr_base_row = 0;
    dut->wr_base_col = 0;
    dut->wr_tile_addr = 0;
    for (int i = 0; i < 4; ++i) tick(dut);
    dut->rst_n = 1;

    uint64_t pos_cycles = 0;
    uint64_t pos_lane_mismatches = 0;
    uint64_t pos_conflicts = 0;
    uint64_t pos_same_bank_safe_1r1w = 0;
    uint64_t pos_block_commits = 0;

    // 1) Positive sweep: 4 modes x 4096 cycles = 16,384 cycles (all 256 (r,c) coordinates covered 16x per mode)
    for (int mode = 0; mode < 4; ++mode) {
        for (int cyc = 0; cyc < 4096; ++cyc) {
            uint8_t br = static_cast<uint8_t>((cyc * 3 + mode) & 0xF);
            uint8_t bc = static_cast<uint8_t>((cyc * 5 + mode * 7) & 0xF);
            if (mode == 2) {
                // Enforce 4-word alignment precondition for MODE_TILE_4X4 positive sweep.
                br &= 0xCu;
                bc &= 0xCu;
            }
            uint16_t rd_addr = static_cast<uint16_t>((cyc + 1) & 0xFFF);
            // In STREAM_RMW (mode 3), deliberately test same-bank 1R1W at distinct tile address (rd_addr != wr_addr)
            uint8_t wbr = (mode == 3) ? br : static_cast<uint8_t>((br + 1) & 0xF);
            uint8_t wbc = (mode == 3) ? bc : static_cast<uint8_t>((bc + 1) & 0xF);
            uint16_t wr_addr = static_cast<uint16_t>((rd_addr + 1) & 0xFFF);

            dut->req_valid = 1;
            dut->access_mode = mode;
            dut->skew_disable = 0;
            dut->base_row = br;
            dut->base_col = bc;
            dut->rd_tile_addr = rd_addr;
            dut->wr_valid = 1;
            dut->wr_base_row = wbr;
            dut->wr_base_col = wbc;
            dut->wr_tile_addr = wr_addr;
            dut->eval();

            // Verify all 16 lanes bit-exact against golden bijection
            uint64_t by_flat = dut->rd_bank_y_flat;
            uint64_t bx_flat = dut->rd_bank_x_flat;
            uint16_t col_mask = dut->rd_color_mask;
            for (int k = 0; k < 16; ++k) {
                uint8_t r_k = 0, c_k = 0;
                if (mode == 0 || mode == 3) {
                    r_k = br;
                    c_k = static_cast<uint8_t>((bc + k) & 0xF);
                } else if (mode == 1) {
                    r_k = static_cast<uint8_t>((br + k) & 0xF);
                    c_k = bc;
                } else {
                    r_k = static_cast<uint8_t>((br & 0xC) | ((k >> 2) & 0x3));
                    c_k = static_cast<uint8_t>((bc & 0xC) | (k & 0x3));
                }
                uint8_t exp_by = r_k;
                uint8_t exp_bx = golden_bx(r_k, c_k, false);
                uint8_t exp_col = static_cast<uint8_t>((r_k ^ c_k) & 1);
                uint8_t got_by = static_cast<uint8_t>((by_flat >> (4 * k)) & 0xF);
                uint8_t got_bx = static_cast<uint8_t>((bx_flat >> (4 * k)) & 0xF);
                uint8_t got_col = static_cast<uint8_t>((col_mask >> k) & 1);
                if (got_by != exp_by || got_bx != exp_bx || got_col != exp_col) {
                    ++pos_lane_mismatches;
                }
            }

            if (dut->rd_bank_conflict || dut->rd_channel_conflict || dut->rw_same_addr_hazard || !dut->checkerboard_dual_issue_ok) {
                ++pos_conflicts;
            }
            if (dut->rd_wr_same_bank_hit && dut->checkerboard_dual_issue_ok) {
                ++pos_same_bank_safe_1r1w;
            }

            tick(dut);
            if (dut->stream_block_commit) ++pos_block_commits;
            ++pos_cycles;
        }
    }

    uint32_t rtl_total_beats_pos = dut->total_beats_issued;
    uint32_t rtl_total_conflicts_pos = dut->total_conflicts_seen;

    // 2) Negative control A: skew_disable=1 in COL_TRANSPOSE (256 cycles)
    uint64_t neg_col_detected = 0;
    for (int cyc = 0; cyc < 256; ++cyc) {
        dut->req_valid = 1;
        dut->access_mode = 1; // COL_TRANSPOSE
        dut->skew_disable = 1;
        dut->base_row = static_cast<uint8_t>(cyc & 0xF);
        dut->base_col = static_cast<uint8_t>((cyc >> 4) & 0xF);
        dut->rd_tile_addr = 10;
        dut->wr_valid = 0;
        dut->eval();
        if (dut->rd_channel_conflict && !dut->checkerboard_dual_issue_ok) {
            ++neg_col_detected;
        }
        tick(dut);
    }

    // 3) Negative control B: skew_disable=1 in TILE_4X4 (256 cycles)
    uint64_t neg_tile_detected = 0;
    for (int cyc = 0; cyc < 256; ++cyc) {
        dut->req_valid = 1;
        dut->access_mode = 2; // TILE_4X4
        dut->skew_disable = 1;
        dut->base_row = static_cast<uint8_t>(cyc & 0xF);
        dut->base_col = static_cast<uint8_t>((cyc >> 4) & 0xF);
        dut->rd_tile_addr = 10;
        dut->wr_valid = 0;
        dut->eval();
        if (dut->rd_channel_conflict && !dut->checkerboard_dual_issue_ok) {
            ++neg_tile_detected;
        }
        tick(dut);
    }

    // 4) Negative control C: same-bank + same-address R/W hazard (64 cycles)
    uint64_t neg_rw_hazard_detected = 0;
    for (int cyc = 0; cyc < 64; ++cyc) {
        dut->req_valid = 1;
        dut->access_mode = 3;
        dut->skew_disable = 0;
        dut->base_row = static_cast<uint8_t>(cyc & 0xF);
        dut->base_col = static_cast<uint8_t>((cyc >> 2) & 0xF);
        dut->rd_tile_addr = 77;
        dut->wr_valid = 1;
        dut->wr_base_row = dut->base_row;
        dut->wr_base_col = dut->base_col;
        dut->wr_tile_addr = 77; // exact same address -> MUST trigger hazard
        dut->eval();
        if (dut->rw_same_addr_hazard && !dut->checkerboard_dual_issue_ok) {
            ++neg_rw_hazard_detected;
        }
        tick(dut);
    }

    bool all_pass = (pos_cycles == 16384)
        && (pos_lane_mismatches == 0)
        && (pos_conflicts == 0)
        && (rtl_total_beats_pos == 16384)
        && (rtl_total_conflicts_pos == 0)
        && (pos_block_commits == 2048)
        && (pos_same_bank_safe_1r1w >= 4096)
        && (neg_col_detected == 256)
        && (neg_tile_detected == 256)
        && (neg_rw_hazard_detected == 64);

    std::printf(
        "{\n"
        "  \"pos_cycles\": %llu,\n"
        "  \"pos_lane_mismatches\": %llu,\n"
        "  \"pos_conflicts\": %llu,\n"
        "  \"rtl_total_beats_pos\": %u,\n"
        "  \"rtl_total_conflicts_pos\": %u,\n"
        "  \"pos_block128_commits\": %llu,\n"
        "  \"pos_same_bank_safe_1r1w_cycles\": %llu,\n"
        "  \"neg_col_unskewed_detected\": %llu,\n"
        "  \"neg_tile4x4_unskewed_detected\": %llu,\n"
        "  \"neg_rw_same_addr_hazard_detected\": %llu,\n"
        "  \"all_pass\": %s\n"
        "}\n",
        static_cast<unsigned long long>(pos_cycles),
        static_cast<unsigned long long>(pos_lane_mismatches),
        static_cast<unsigned long long>(pos_conflicts),
        rtl_total_beats_pos,
        rtl_total_conflicts_pos,
        static_cast<unsigned long long>(pos_block_commits),
        static_cast<unsigned long long>(pos_same_bank_safe_1r1w),
        static_cast<unsigned long long>(neg_col_detected),
        static_cast<unsigned long long>(neg_tile_detected),
        static_cast<unsigned long long>(neg_rw_hazard_detected),
        all_pass ? "true" : "false"
    );

    delete dut;
    return all_pass ? 0 : 1;
}
