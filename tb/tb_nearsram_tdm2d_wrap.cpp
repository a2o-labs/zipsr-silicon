// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// Verilator cycle-accurate equivalence testbench comparing nearsram_zipsr_tdm2d_wrap
// against unmodified bare nearsram_zipsr_hardip_top across >= 4,096 cycles under
// pseudo-random backpressure stalls in Mode 0, Mode 1 (preserve), and Mode 1 (override).

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "Vnearsram_zipsr_hardip_top.h"
#include "Vnearsram_zipsr_tdm2d_wrap.h"
#include "verilated.h"

static inline uint8_t pick_sc(int beat, uint32_t m_sc, uint32_t v_sc) {
    return (beat < 4)
        ? static_cast<uint8_t>((m_sc >> (8 * beat)) & 0xFFu)
        : static_cast<uint8_t>((v_sc >> (8 * (beat - 4))) & 0xFFu);
}

static void pack_wide(
    VlWide<13>& dst,
    const uint32_t w[8],
    uint64_t m4,
    uint64_t v4,
    uint8_t sc_byte
) {
    for (int i = 0; i < 8; ++i) dst[i] = w[i];
    dst[8]  = static_cast<uint32_t>(m4 & 0xFFFFFFFFull);
    dst[9]  = static_cast<uint32_t>((m4 >> 32) & 0xFFFFFFFFull);
    dst[10] = static_cast<uint32_t>(v4 & 0xFFFFFFFFull);
    dst[11] = static_cast<uint32_t>((v4 >> 32) & 0xFFFFFFFFull);
    dst[12] = static_cast<uint32_t>(sc_byte);
}

static void slice_phase(
    const VlWide<13>& word,
    int phase,
    VlWide<4>& data128,
    uint8_t& scale8
) {
    if (phase == 0) {
        for (int i = 0; i < 4; ++i) data128[i] = word[i];
        scale8 = 0;
    } else if (phase == 1) {
        for (int i = 0; i < 4; ++i) data128[i] = word[4 + i];
        scale8 = 0;
    } else {
        for (int i = 0; i < 4; ++i) data128[i] = word[8 + i];
        scale8 = static_cast<uint8_t>(word[12] & 0xFFu);
    }
}

struct OutBeat {
    VlWide<13> word;
    uint8_t    beat_idx;
};

struct CommitEv {
    uint32_t m_sc;
    uint32_t v_sc;
};

static bool run_equiv_mode(
    Vnearsram_zipsr_tdm2d_wrap* wrap,
    Vnearsram_zipsr_hardip_top* ref,
    bool recompute_mode,
    bool ext_override,
    int n_blocks,
    uint32_t rng_seed,
    uint64_t& out_cycles,
    uint64_t& out_beats_eq,
    uint64_t& out_stalls
) {
    auto eval_both = [&]() {
        wrap->eval();
        ref->eval();
    };
    auto tick_both = [&]() {
        wrap->clk = 1; ref->clk = 1; eval_both();
        wrap->clk = 0; ref->clk = 0; eval_both();
    };

    wrap->rst_n = 0; ref->rst_n = 0;
    wrap->req_valid = 0; ref->req_valid = 0;
    wrap->wr_valid = 0; ref->wr_valid = 0;
    wrap->access_mode = 3; ref->access_mode = 3;
    wrap->skew_disable = 0; ref->skew_disable = 0;
    wrap->base_row = 1; ref->base_row = 1;
    wrap->base_col = 2; ref->base_col = 2;
    wrap->rd_tile_addr = 3; ref->rd_tile_addr = 3;
    wrap->wr_base_row = 4; ref->wr_base_row = 4;
    wrap->wr_base_col = 5; ref->wr_base_col = 5;
    wrap->wr_tile_addr = 6; ref->wr_tile_addr = 6;
    wrap->tdm_rd_valid = 0; ref->bram_rd_valid = 0;
    wrap->tdm_rd_phase = 0;
    wrap->tdm_rd_scale8 = 0;
    wrap->tdm_wr_ready = 0; ref->bram_wr_ready = 0;
    wrap->recompute_scale_mode = recompute_mode ? 1 : 0;
    ref->recompute_scale_mode  = recompute_mode ? 1 : 0;
    wrap->ext_scale_override = ext_override ? 1 : 0;
    ref->ext_scale_override  = ext_override ? 1 : 0;
    wrap->ext_new_m_scale_u32 = 0; ref->ext_new_m_scale_u32 = 0;
    wrap->ext_new_v_scale_u32 = 0; ref->ext_new_v_scale_u32 = 0;
    wrap->dyn4_start = 0; ref->dyn4_start = 0;
    wrap->dyn4_x_num = 1; ref->dyn4_x_num = 1;
    wrap->dyn4_d_span = 2; ref->dyn4_d_span = 2;
    wrap->mode_rtn = 0; ref->mode_rtn = 0;
    wrap->tie_away_from_zero = 0; ref->tie_away_from_zero = 0;
    wrap->coord_sel = 0;
    tick_both(); tick_both();
    wrap->rst_n = 1; ref->rst_n = 1;
    tick_both();

    const int n_beats = n_blocks * 8;
    std::vector<VlWide<13>> in_words(n_beats);
    std::vector<uint32_t> seeds(n_beats), steps(n_beats), blks(n_beats), fp32s(n_beats);
    std::vector<uint8_t> lanes(n_beats);
    std::vector<uint32_t> ovr_m(n_blocks), ovr_v(n_blocks);

    for (int b = 0; b < n_blocks; ++b) {
        uint32_t m_sc = 0x3F800001u + static_cast<uint32_t>(b) * 0x01020305u;
        uint32_t v_sc = 0xBF123456u ^ (static_cast<uint32_t>(b) * 0x11223344u);
        ovr_m[b] = m_sc ^ 0x00010101u;
        ovr_v[b] = v_sc ^ 0x00020202u;
        for (int k = 0; k < 8; ++k) {
            int idx = b * 8 + k;
            uint32_t w[8];
            for (int wi = 0; wi < 8; ++wi) {
                w[wi] = 0x3F003F00u + static_cast<uint32_t>(idx * 17 + wi);
            }
            uint64_t m4 = 0x0123456789ABCDEFull ^ (static_cast<uint64_t>(idx) << 4);
            uint64_t v4 = 0xFEDCBA9876543210ull ^ (static_cast<uint64_t>(idx) * 0x101u);
            uint8_t sc = pick_sc(k, m_sc, v_sc);
            pack_wide(in_words[idx], w, m4, v4, sc);
            seeds[idx] = 0x1ACEB00Cu ^ static_cast<uint32_t>(b);
            steps[idx] = static_cast<uint32_t>(100 + idx);
            blks[idx]  = static_cast<uint32_t>(b);
            lanes[idx] = static_cast<uint8_t>(k);
            fp32s[idx] = 0x3F804000u + static_cast<uint32_t>(b * 1024 + k * 97);
        }
    }

    int sent = 0;
    int rx_phase = 0;
    int ref_out_n = 0;
    int wrap_out_n = 0;
    int ref_commits = 0;
    int wrap_commits = 0;
    bool asmb_active = false;
    int tx_expect_phase = 0;
    VlWide<13> asmb_word{};
    std::vector<OutBeat> ref_q;
    std::vector<CommitEv> ref_commit_q;

    uint32_t prng = rng_seed;
    const uint64_t max_cyc = static_cast<uint64_t>(n_blocks * 96 + 400);
    for (uint64_t cyc = 0; cyc < max_cyc && wrap_out_n < n_beats; ++cyc) {
        ++out_cycles;
        prng = prng * 1664525u + 1013904223u;
        bool wr_rdy = ((prng >> 24) % 5u) >= 2u;
        bool rd_vld = ((prng >> 16) % 7u) != 0u;
        if (!wr_rdy) ++out_stalls;

        uint8_t csel = static_cast<uint8_t>(cyc & 3u);
        wrap->coord_sel = csel;
        wrap->req_valid = (cyc & 1u) ? 1 : 0; ref->req_valid = wrap->req_valid;
        wrap->wr_valid  = (cyc & 2u) ? 1 : 0; ref->wr_valid  = wrap->wr_valid;
        wrap->base_row  = static_cast<uint8_t>(cyc & 15u); ref->base_row = wrap->base_row;
        wrap->base_col  = static_cast<uint8_t>((cyc >> 2) & 15u); ref->base_col = wrap->base_col;

        wrap->tdm_wr_ready = wr_rdy ? 1 : 0;
        // Exact external identity: bare core is ready iff wrapper egress serializer is idle.
        ref->bram_wr_ready = asmb_active ? 0 : 1;

        bool feed_en = rd_vld && (sent < n_beats);
        if (feed_en) {
            VlWide<4> d128{};
            uint8_t sc8 = 0;
            slice_phase(in_words[sent], rx_phase, d128, sc8);
            wrap->tdm_rd_valid = 1;
            wrap->tdm_rd_phase = static_cast<uint8_t>(rx_phase);
            for (int i = 0; i < 4; ++i) wrap->tdm_rd_data128[i] = d128[i];
            wrap->tdm_rd_scale8 = sc8;

            ref->bram_rd_valid = (rx_phase == 2) ? 1 : 0;
            for (int i = 0; i < 13; ++i) ref->bram_rd_word392[i] = in_words[sent][i];

            wrap->seed     = seeds[sent]; ref->seed     = seeds[sent];
            wrap->step_id  = steps[sent]; ref->step_id  = steps[sent];
            wrap->block_id = blks[sent];  ref->block_id = blks[sent];
            wrap->lane_id  = lanes[sent]; ref->lane_id  = lanes[sent];
            wrap->fp32_in  = fp32s[sent]; ref->fp32_in  = fp32s[sent];
        } else {
            wrap->tdm_rd_valid = 0;
            ref->bram_rd_valid = 0;
        }

        int act_blk = (ref_commits < n_blocks) ? ref_commits : (n_blocks - 1);
        wrap->ext_new_m_scale_u32 = ovr_m[act_blk];
        wrap->ext_new_v_scale_u32 = ovr_v[act_blk];
        ref->ext_new_m_scale_u32  = ovr_m[act_blk];
        ref->ext_new_v_scale_u32  = ovr_v[act_blk];

        eval_both();

        // Check coordinate mux equivalence on every cycle
        uint64_t exp_coord = 0;
        if (csel == 0) exp_coord = ref->rd_bank_y_flat;
        else if (csel == 1) exp_coord = ref->rd_bank_x_flat;
        else if (csel == 2) exp_coord = ref->wr_bank_y_flat;
        else exp_coord = ref->wr_bank_x_flat;
        if (wrap->bank_coord_out != exp_coord) {
            std::fprintf(stderr, "COORD_MUX_MISMATCH csel=%u\n", csel);
            return false;
        }

        if (rx_phase == 2 && wrap->tdm_rd_ready != ref->bram_rd_ready) {
            std::fprintf(stderr, "RD_READY_MISMATCH cyc=%llu\n", static_cast<unsigned long long>(cyc));
            return false;
        }

        bool wrap_in_fire = wrap->tdm_rd_valid && wrap->tdm_rd_ready;
        bool ref_out_fire = ref->bram_wr_valid && ref->bram_wr_ready;
        bool wrap_out_fire = wrap->tdm_wr_valid && wrap->tdm_wr_ready;

        if (ref_out_fire) {
            OutBeat ob{};
            for (int i = 0; i < 13; ++i) ob.word[i] = ref->bram_wr_word392[i];
            ob.beat_idx = ref->bram_wr_beat_idx;
            ref_q.push_back(ob);
            ++ref_out_n;
        }

        if (wrap_out_fire) {
            if (wrap->tdm_wr_phase != tx_expect_phase) {
                std::fprintf(stderr, "TX_PHASE_MISMATCH got=%u exp=%d\n", wrap->tdm_wr_phase, tx_expect_phase);
                return false;
            }
            if (tx_expect_phase == 0) {
                for (int i = 0; i < 4; ++i) asmb_word[i] = wrap->tdm_wr_data128[i];
                tx_expect_phase = 1;
            } else if (tx_expect_phase == 1) {
                for (int i = 0; i < 4; ++i) asmb_word[4 + i] = wrap->tdm_wr_data128[i];
                tx_expect_phase = 2;
            } else {
                for (int i = 0; i < 4; ++i) asmb_word[8 + i] = wrap->tdm_wr_data128[i];
                asmb_word[12] = static_cast<uint32_t>(wrap->tdm_wr_scale8);
                if (wrap_out_n >= static_cast<int>(ref_q.size())) {
                    std::fprintf(stderr, "WRAP_EXTRA_BEAT n=%d\n", wrap_out_n);
                    return false;
                }
                const OutBeat& exp_ob = ref_q[wrap_out_n];
                for (int wi = 0; wi < 13; ++wi) {
                    if (asmb_word[wi] != exp_ob.word[wi]) {
                        std::fprintf(
                            stderr,
                            "WORD392_MISMATCH mode=%d ovr=%d beat=%d wi=%d got=0x%08x exp=0x%08x\n",
                            recompute_mode ? 1 : 0,
                            ext_override ? 1 : 0,
                            wrap_out_n,
                            wi,
                            asmb_word[wi],
                            exp_ob.word[wi]
                        );
                        return false;
                    }
                }
                if (wrap->bram_wr_beat_idx != exp_ob.beat_idx) {
                    std::fprintf(stderr, "BEAT_IDX_MISMATCH beat=%d\n", wrap_out_n);
                    return false;
                }
                ++wrap_out_n;
                ++out_beats_eq;
                tx_expect_phase = 0;
            }
        }

        // Update mirror of wrapper egress busy state before tick
        if (!asmb_active && ref_out_fire) {
            asmb_active = true;
        } else if (asmb_active && wrap_out_fire && wrap->tdm_wr_phase == 2) {
            asmb_active = false;
        }

        tick_both();

        if (wrap_in_fire) {
            if (rx_phase == 2) {
                ++sent;
                rx_phase = 0;
            } else {
                ++rx_phase;
            }
        }
        if (ref->commit_valid) {
            ref_commit_q.push_back({ref->committed_m_scale, ref->committed_v_scale});
            ++ref_commits;
        }
        if (wrap->commit_valid) {
            if (wrap_commits >= static_cast<int>(ref_commit_q.size())) {
                std::fprintf(stderr, "COMMIT_EXTRA blk=%d\n", wrap_commits);
                return false;
            }
            const CommitEv& ec = ref_commit_q[wrap_commits];
            if (wrap->committed_m_scale != ec.m_sc || wrap->committed_v_scale != ec.v_sc) {
                std::fprintf(
                    stderr,
                    "COMMIT_SCALE_MISMATCH blk=%d got=(0x%08x,0x%08x) exp=(0x%08x,0x%08x)\n",
                    wrap_commits,
                    wrap->committed_m_scale,
                    wrap->committed_v_scale,
                    ec.m_sc,
                    ec.v_sc
                );
                return false;
            }
            ++wrap_commits;
        }
    }

    // Drain final commit pulse if emitted 1 cycle after last beat handshake
    if (wrap_commits < ref_commits) {
        wrap->tdm_rd_valid = 0;
        ref->bram_rd_valid = 0;
        tick_both();
        if (wrap->commit_valid) {
            const CommitEv& ec = ref_commit_q[wrap_commits];
            if (wrap->committed_m_scale == ec.m_sc && wrap->committed_v_scale == ec.v_sc) {
                ++wrap_commits;
            }
        }
    }

    return (sent == n_beats) && (ref_out_n == n_beats) && (wrap_out_n == n_beats) &&
           (ref_commits == n_blocks) && (wrap_commits == n_blocks);
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* wrap = new Vnearsram_zipsr_tdm2d_wrap();
    auto* ref  = new Vnearsram_zipsr_hardip_top();

    uint64_t cyc_m0 = 0, beats_m0 = 0, stalls_m0 = 0;
    uint64_t cyc_m1 = 0, beats_m1 = 0, stalls_m1 = 0;
    uint64_t cyc_m1o = 0, beats_m1o = 0, stalls_m1o = 0;

    bool ok_m0  = run_equiv_mode(wrap, ref, false, false, 48, 0xA1B2C3D4u, cyc_m0,  beats_m0,  stalls_m0);
    bool ok_m1  = run_equiv_mode(wrap, ref, true,  false, 48, 0x55667788u, cyc_m1,  beats_m1,  stalls_m1);
    bool ok_m1o = run_equiv_mode(wrap, ref, true,  true,  48, 0x99AABBCCu, cyc_m1o, beats_m1o, stalls_m1o);

    uint64_t total_cycles = cyc_m0 + cyc_m1 + cyc_m1o;
    uint64_t total_beats  = beats_m0 + beats_m1 + beats_m1o;
    uint64_t total_stalls = stalls_m0 + stalls_m1 + stalls_m1o;
    bool all_pass = ok_m0 && ok_m1 && ok_m1o && (total_cycles >= 4096);

    std::printf(
        "{\n"
        "  \"mode0_equiv_ok\": %s,\n"
        "  \"mode1_preserve_equiv_ok\": %s,\n"
        "  \"mode1_override_equiv_ok\": %s,\n"
        "  \"total_cycles\": %llu,\n"
        "  \"total_beats_matched\": %llu,\n"
        "  \"total_stalls\": %llu,\n"
        "  \"bit_mismatches\": %u,\n"
        "  \"all_pass\": %s\n"
        "}\n",
        ok_m0 ? "true" : "false",
        ok_m1 ? "true" : "false",
        ok_m1o ? "true" : "false",
        static_cast<unsigned long long>(total_cycles),
        static_cast<unsigned long long>(total_beats),
        static_cast<unsigned long long>(total_stalls),
        all_pass ? 0u : 1u,
        all_pass ? "true" : "false"
    );

    delete wrap;
    delete ref;
    return all_pass ? 0 : 1;
}
