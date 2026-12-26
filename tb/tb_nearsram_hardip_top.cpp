// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// End-to-end Verilator cycle-accurate testbench for nearsram_zipsr_hardip_top.sv.
// Verifies:
//   1. Mode 0 (recompute_scale_mode=0): multi-block 392-bit roundtrip under pseudo-random
//      bram_wr_ready backpressure stalls — zero dropped beats, zero Block-0 scale zeroing,
//      zero +1-block causal lag, bit-exact lane-0 BF16 SR replacement + preserved lanes 1..15
//      + 1-cycle aligned SR metadata across stalls.
//   2. Mode 1 (recompute_scale_mode=1): 8-beat block-128 FIFO scale reassembly AND external
//      recomputed scale override under pseudo-random bram_wr_ready backpressure stalls —
//      zero dropped beats, exact committed dual FP32 scales on every block including Block 0.
//   3. PRNG domain separation & asymmetric prng_wang_hash32 diagonal/transpose collision check.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "Vnearsram_zipsr_hardip_top.h"
#include "Vprng_wang_hash32.h"
#include "verilated.h"

static inline uint32_t rotl32(uint32_t v, int k) {
    return (v << k) | (v >> (32 - k));
}

static inline uint32_t ref_arx_hash32(uint32_t seed, uint32_t step, uint32_t lane) {
    uint32_t a = seed + (step * 0x9E3779B9u) + ((lane + 1u) << 16) + lane;
    uint32_t b = 0x243F6A88u ^ ((lane << 13) | (lane << 5) | lane);
    const int r1s[3] = {7, 11, 19};
    const int r2s[3] = {13, 17, 9};
    for (int i = 0; i < 3; ++i) {
        a = a + b;
        b = rotl32(b ^ a, r1s[i]);
        a = a + rotl32(a ^ b, r2s[i]);
    }
    return a ^ b;
}

static inline uint16_t ref_bf16_sr(uint32_t u, uint16_t r16) {
    uint16_t sign16 = static_cast<uint16_t>((u >> 16) & 0x8000u);
    uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x7FFFFFu;
    uint16_t top16 = static_cast<uint16_t>((u >> 16) & 0xFFFFu);
    if (exp == 0xFFu) return mant ? static_cast<uint16_t>(top16 | 0x0040u) : top16;
    if (exp == 0u && mant == 0u) return sign16;
    uint16_t carry = ((u & 0xFFFFu) > r16) ? 1u : 0u;
    uint16_t mag = static_cast<uint16_t>((top16 & 0x7FFFu) + carry);
    if (mag > 0x7F80u) mag = 0x7F80u;
    return static_cast<uint16_t>(sign16 | mag);
}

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

struct BeatVec {
    uint32_t w[8];
    uint64_t m4;
    uint64_t v4;
    uint8_t  in_sc;
    uint8_t  exp_sc;
    uint32_t seed;
    uint32_t step_id;
    uint32_t block_id;
    uint8_t  lane_id;
    uint32_t fp32_in;
    uint16_t exp_bf16_lane0;
};

static bool run_mode_test(
    Vnearsram_zipsr_hardip_top* dut,
    bool recompute_mode,
    bool ext_override,
    int n_blocks,
    uint32_t lfsr_seed,
    uint64_t& out_beats_checked,
    uint64_t& out_stalls_exercised
) {
    auto tick = [&]() {
        dut->clk = 1; dut->eval();
        dut->clk = 0; dut->eval();
    };

    dut->rst_n = 0;
    dut->req_valid = 0;
    dut->wr_valid = 0;
    dut->access_mode = 3;
    dut->skew_disable = 0;
    dut->base_row = 0;
    dut->base_col = 0;
    dut->rd_tile_addr = 0;
    dut->wr_base_row = 0;
    dut->wr_base_col = 0;
    dut->wr_tile_addr = 1;
    dut->bram_rd_valid = 0;
    dut->bram_wr_ready = 0;
    dut->recompute_scale_mode = recompute_mode ? 1 : 0;
    dut->ext_scale_override = ext_override ? 1 : 0;
    dut->ext_new_m_scale_u32 = 0;
    dut->ext_new_v_scale_u32 = 0;
    dut->dyn4_start = 0;
    dut->dyn4_x_num = 1;
    dut->dyn4_d_span = 2;
    dut->mode_rtn = 0;
    dut->tie_away_from_zero = 0;
    tick(); tick();
    dut->rst_n = 1;
    tick();

    std::vector<BeatVec> beats;
    std::vector<uint32_t> exp_blk_m;
    std::vector<uint32_t> exp_blk_v;
    std::vector<uint32_t> ovr_blk_m;
    std::vector<uint32_t> ovr_blk_v;

    for (int b = 0; b < n_blocks; ++b) {
        uint32_t m_sc = 0x3F800001u + static_cast<uint32_t>(b) * 0x01020305u;
        uint32_t v_sc = 0xBF123456u ^ (static_cast<uint32_t>(b) * 0x11223344u);
        uint32_t new_m = m_sc ^ 0x00010101u;
        uint32_t new_v = v_sc ^ 0x00020202u;
        uint32_t tgt_m = (recompute_mode && ext_override) ? new_m : m_sc;
        uint32_t tgt_v = (recompute_mode && ext_override) ? new_v : v_sc;
        exp_blk_m.push_back(tgt_m);
        exp_blk_v.push_back(tgt_v);
        ovr_blk_m.push_back(new_m);
        ovr_blk_v.push_back(new_v);

        for (int k = 0; k < 8; ++k) {
            BeatVec bv{};
            for (int wi = 0; wi < 8; ++wi) {
                bv.w[wi] = 0x3F003F00u + static_cast<uint32_t>(b * 64 + k * 8 + wi);
            }
            bv.m4 = 0x0123456789ABCDEFull ^ (static_cast<uint64_t>(b * 8 + k) << 4);
            bv.v4 = 0xFEDCBA9876543210ull ^ (static_cast<uint64_t>(b * 8 + k) * 0x101u);
            bv.in_sc = pick_sc(k, m_sc, v_sc);
            bv.exp_sc = pick_sc(k, tgt_m, tgt_v);
            bv.seed = 0x1ACEB00Cu ^ static_cast<uint32_t>(b);
            bv.step_id = static_cast<uint32_t>(100 + b * 8 + k);
            bv.block_id = static_cast<uint32_t>(b);
            bv.lane_id = static_cast<uint8_t>(k);
            bv.fp32_in = 0x3F804000u + static_cast<uint32_t>(b * 1024 + k * 97);
            uint32_t h = ref_arx_hash32(bv.seed, bv.step_id, (bv.block_id << 8) | bv.lane_id);
            bv.exp_bf16_lane0 = ref_bf16_sr(bv.fp32_in, static_cast<uint16_t>(h & 0xFFFFu));
            beats.push_back(bv);
        }
    }

    size_t sent = 0;
    size_t recv = 0;
    size_t commits = 0;
    uint32_t prng_st = lfsr_seed;
    int max_cyc = n_blocks * 64 + 200;

    for (int cyc = 0; cyc < max_cyc && recv < beats.size(); ++cyc) {
        // Pseudo-random backpressure (~40% stalls on bram_wr_ready)
        prng_st = prng_st * 1664525u + 1013904223u;
        bool wr_rdy = ((prng_st >> 24) % 5u) >= 2u;
        if (!wr_rdy) ++out_stalls_exercised;

        dut->bram_wr_ready = wr_rdy ? 1 : 0;
        if (sent < beats.size()) {
            const BeatVec& sb = beats[sent];
            dut->bram_rd_valid = 1;
            pack_wide(dut->bram_rd_word392, sb.w, sb.m4, sb.v4, sb.in_sc);
            dut->seed = sb.seed;
            dut->step_id = sb.step_id;
            dut->block_id = sb.block_id;
            dut->lane_id = sb.lane_id;
            dut->fp32_in = sb.fp32_in;
        } else {
            dut->bram_rd_valid = 0;
        }
        // Supply block's override scales during beat 7 assembly (indexed by active block in unpacker)
        size_t active_blk = (commits < ovr_blk_m.size()) ? commits : (ovr_blk_m.size() - 1);
        dut->ext_new_m_scale_u32 = ovr_blk_m[active_blk];
        dut->ext_new_v_scale_u32 = ovr_blk_v[active_blk];

        dut->eval();
        bool fire_in = dut->bram_rd_valid && dut->bram_rd_ready;
        bool fire_out = dut->bram_wr_valid && dut->bram_wr_ready;

        if (fire_out) {
            if (recv >= beats.size()) return false;
            const BeatVec& eb = beats[recv];
            uint32_t exp_w[8];
            for (int wi = 0; wi < 8; ++wi) exp_w[wi] = eb.w[wi];
            exp_w[0] = (eb.w[0] & 0xFFFF0000u) | static_cast<uint32_t>(eb.exp_bf16_lane0);
            VlWide<13> exp_wide;
            pack_wide(exp_wide, exp_w, eb.m4, eb.v4, eb.exp_sc);
            for (int wi = 0; wi < 13; ++wi) {
                if (dut->bram_wr_word392[wi] != exp_wide[wi]) {
                    std::fprintf(
                        stderr,
                        "MISMATCH mode=%d ovr=%d beat=%zu wi=%d got=0x%08x exp=0x%08x\n",
                        recompute_mode ? 1 : 0,
                        ext_override ? 1 : 0,
                        recv,
                        wi,
                        dut->bram_wr_word392[wi],
                        exp_wide[wi]
                    );
                    return false;
                }
            }
            if (dut->bram_wr_beat_idx != (recv & 7u)) {
                std::fprintf(stderr, "BEAT_IDX_MISMATCH beat=%zu got=%u\n", recv, dut->bram_wr_beat_idx);
                return false;
            }
            ++recv;
            ++out_beats_checked;
        }

        tick();
        if (fire_in) ++sent;
        if (dut->commit_valid) {
            if (commits >= exp_blk_m.size()) return false;
            if (dut->committed_m_scale != exp_blk_m[commits] ||
                dut->committed_v_scale != exp_blk_v[commits]) {
                std::fprintf(
                    stderr,
                    "COMMIT_SCALE_MISMATCH mode=%d ovr=%d blk=%zu got=(0x%08x,0x%08x) exp=(0x%08x,0x%08x)\n",
                    recompute_mode ? 1 : 0,
                    ext_override ? 1 : 0,
                    commits,
                    dut->committed_m_scale,
                    dut->committed_v_scale,
                    exp_blk_m[commits],
                    exp_blk_v[commits]
                );
                return false;
            }
            ++commits;
        }
    }

    return (sent == beats.size()) && (recv == beats.size()) && (commits == static_cast<size_t>(n_blocks));
}

static bool test_wang_asymmetry_rtl(uint32_t& diag_unique, uint32_t& transpose_hits) {
    Vprng_wang_hash32 wang;
    const uint32_t seed = 0x42424242u;
    std::vector<uint32_t> diag;
    for (uint32_t i = 0; i < 64; ++i) {
        wang.seed = seed; wang.step = i; wang.lane = i; wang.eval();
        bool seen = false;
        for (uint32_t v : diag) if (v == wang.hash32) seen = true;
        if (!seen) diag.push_back(wang.hash32);
    }
    diag_unique = static_cast<uint32_t>(diag.size());
    transpose_hits = 0;
    for (uint32_t s = 0; s < 32; ++s) {
        for (uint32_t l = s + 1; l < 32; ++l) {
            wang.seed = seed; wang.step = s; wang.lane = l; wang.eval();
            uint32_t h_sl = wang.hash32;
            wang.seed = seed; wang.step = l; wang.lane = s; wang.eval();
            uint32_t h_ls = wang.hash32;
            if (h_sl == h_ls) ++transpose_hits;
        }
    }
    return (diag_unique == 64u) && (transpose_hits == 0u);
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vnearsram_zipsr_hardip_top();

    uint64_t beats_m0 = 0, stalls_m0 = 0;
    uint64_t beats_m1 = 0, stalls_m1 = 0;
    uint64_t beats_m1o = 0, stalls_m1o = 0;
    bool ok_m0  = run_mode_test(dut, false, false, 16, 0xA1B2C3D4u, beats_m0,  stalls_m0);
    bool ok_m1  = run_mode_test(dut, true,  false, 16, 0x55667788u, beats_m1,  stalls_m1);
    bool ok_m1o = run_mode_test(dut, true,  true,  16, 0x99AABBCCu, beats_m1o, stalls_m1o);

    uint32_t diag_unique = 0, transpose_hits = 0;
    bool ok_wang = test_wang_asymmetry_rtl(diag_unique, transpose_hits);

    bool all_pass = ok_m0 && ok_m1 && ok_m1o && ok_wang;
    std::printf(
        "{\n"
        "  \"mode0_passthrough_ok\": %s,\n"
        "  \"mode0_beats\": %llu,\n"
        "  \"mode0_stalls\": %llu,\n"
        "  \"mode1_fifo_preserve_ok\": %s,\n"
        "  \"mode1_beats\": %llu,\n"
        "  \"mode1_stalls\": %llu,\n"
        "  \"mode1_fifo_override_ok\": %s,\n"
        "  \"mode1_override_beats\": %llu,\n"
        "  \"mode1_override_stalls\": %llu,\n"
        "  \"wang_asymmetry_ok\": %s,\n"
        "  \"wang_diag_unique_of_64\": %u,\n"
        "  \"wang_transpose_collisions\": %u,\n"
        "  \"all_pass\": %s\n"
        "}\n",
        ok_m0 ? "true" : "false",
        static_cast<unsigned long long>(beats_m0),
        static_cast<unsigned long long>(stalls_m0),
        ok_m1 ? "true" : "false",
        static_cast<unsigned long long>(beats_m1),
        static_cast<unsigned long long>(stalls_m1),
        ok_m1o ? "true" : "false",
        static_cast<unsigned long long>(beats_m1o),
        static_cast<unsigned long long>(stalls_m1o),
        ok_wang ? "true" : "false",
        diag_unique,
        transpose_hits,
        all_pass ? "true" : "false"
    );
    delete dut;
    return all_pass ? 0 : 1;
}
