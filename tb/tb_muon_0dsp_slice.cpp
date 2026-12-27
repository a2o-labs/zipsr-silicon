// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// Verilator golden co-simulation testbench for ZipSR-Muon 0-DSP RTL modules:
//   - muon_ue8m0_scale (all 255 exponents, exp==6 boundaries, amax==0 -> 127, specials)
//   - muon_int8_rtn_quant (ties-to-even half-integers, subnormals, never -128)
//   - muon_sg1_cwd_gate (+/-0.0, +/-Inf, NaN, +/-subnormal)
//   - muon_0dsp_slice_top (streaming 128-beat blocks with backpressure stalls)
// Runs >= 65,536 pseudo-random vectors per combinational unit with 0 bit mismatch.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "Vmuon_0dsp_slice_top.h"
#include "Vmuon_int8_rtn_quant.h"
#include "Vmuon_sg1_cwd_gate.h"
#include "Vmuon_ue8m0_scale.h"
#include "verilated.h"

static inline float u32_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t f32_to_u32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline uint32_t xorshift32(uint32_t& st) {
    st ^= st << 13;
    st ^= st >> 17;
    st ^= st << 5;
    return st;
}

static inline void ref_ue8m0(uint32_t amax_u32, uint8_t& out_e8, uint8_t& out_err) {
    uint32_t sgn  = (amax_u32 >> 31) & 1u;
    uint32_t exp  = (amax_u32 >> 23) & 0xFFu;
    uint32_t mant = amax_u32 & 0x7FFFFFu;
    if ((amax_u32 & 0x7FFFFFFFu) == 0u) {
        out_e8 = 127u;
        out_err = 0u;
        return;
    }
    if (sgn == 1u || (exp == 0xFFu && mant != 0u)) {
        out_e8 = 0u;
        out_err = 1u;
        return;
    }
    if (exp == 0xFFu && mant == 0u) {
        out_e8 = 254u;
        out_err = 0u;
        return;
    }
    volatile float div_in = u32_to_f32(amax_u32);
    volatile float div_c  = 127.0f;
    float raw = div_in / div_c;
    uint32_t ru = f32_to_u32(raw);
    uint32_t re = (ru >> 23) & 0xFFu;
    uint32_t rm = ru & 0x7FFFFFu;
    int32_t e8 = (re == 0u) ? ((ru > 0x00400000u) ? 1 : 0) : static_cast<int32_t>(re + (rm ? 1u : 0u));
    if (e8 < 0) e8 = 0;
    if (e8 > 254) e8 = 254;
    out_e8 = static_cast<uint8_t>(e8);
    out_err = 0u;
}

static inline int8_t ref_int8_rtn(uint32_t x_u32, uint8_t e8m0) {
    uint32_t sgn  = (x_u32 >> 31) & 1u;
    uint32_t exp  = (x_u32 >> 23) & 0xFFu;
    uint32_t mant = x_u32 & 0x7FFFFFu;
    if ((x_u32 & 0x7FFFFFFFu) == 0u) return 0;
    if (exp == 0xFFu) {
        if (mant != 0u) return 0;
        return sgn ? -127 : 127;
    }
    double scaled = std::ldexp(static_cast<double>(u32_to_f32(x_u32)), 127 - static_cast<int>(e8m0));
    if (scaled >= 127.0) return 127;
    if (scaled <= -127.0) return -127;
    double rounded = std::nearbyint(scaled); // IEEE-754 ties-to-even under default FE_TONEAREST
    int32_t q = static_cast<int32_t>(rounded);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}

static inline uint8_t ref_cwd(uint32_t p_u32, uint32_t o_u32) {
    float p = u32_to_f32(p_u32);
    float o = u32_to_f32(o_u32);
    // Double precision avoids spurious overflow/underflow relative to pure sign/zero/NaN rule
    double pd = static_cast<double>(p);
    double od = static_cast<double>(o);
    return ((pd * od) > 0.0) ? 1u : 0u;
}

static bool test_ue8m0(uint64_t& checked) {
    Vmuon_ue8m0_scale dut;
    auto check_one = [&](uint32_t u) -> bool {
        uint8_t exp_e8 = 0, exp_err = 0;
        ref_ue8m0(u, exp_e8, exp_err);
        dut.amax_fp32 = u;
        dut.eval();
        ++checked;
        if (dut.e8m0_u8 != exp_e8 || dut.err_invalid_amax != exp_err) {
            std::fprintf(
                stderr,
                "UE8M0_MISMATCH u=0x%08x got=(%u,%u) exp=(%u,%u)\n",
                u, dut.e8m0_u8, dut.err_invalid_amax, exp_e8, exp_err
            );
            return false;
        }
        return true;
    };

    const uint32_t mants[] = {
        0u, 1u, 2u, 0x3FFFFFu, 0x400000u, 0x400001u,
        0x7DFFFFu, 0x7E0000u, 0x7E0001u, 0x7E0002u, 0x7E0003u, 0x7FFFFEu, 0x7FFFFFu
    };
    for (uint32_t e = 0; e < 256u; ++e) {
        for (uint32_t m : mants) {
            for (uint32_t s = 0; s < 2u; ++s) {
                if (!check_one((s << 31) | (e << 23) | m)) return false;
            }
        }
    }
    // Critical explicit boundary assertions
    uint32_t rng = 0x13579BDFu;
    for (int i = 0; i < 65536; ++i) {
        uint32_t u = xorshift32(rng);
        if (!check_one(u)) return false;
        if (!check_one(u & 0x7FFFFFFFu)) return false;
    }
    return true;
}

static bool test_int8_rtn(uint64_t& checked) {
    Vmuon_int8_rtn_quant dut;
    auto check_one = [&](uint32_t x, uint8_t e8) -> bool {
        int8_t exp_q = ref_int8_rtn(x, e8);
        dut.x_fp32 = x;
        dut.e8m0_u8 = e8;
        dut.eval();
        int8_t got_q = static_cast<int8_t>(dut.q_int8);
        ++checked;
        if (got_q == -128 || got_q != exp_q) {
            std::fprintf(
                stderr,
                "INT8_MISMATCH x=0x%08x e8=%u got=%d exp=%d\n",
                x, e8, static_cast<int>(got_q), static_cast<int>(exp_q)
            );
            return false;
        }
        return true;
    };

    // Mandatory ties-to-even half-integer table at e8m0=127 (scale=1.0)
    const struct { uint32_t u; int8_t exp; } ties[] = {
        {0x3F000000u, 0},    // 0.5 -> 0
        {0xBF000000u, 0},    // -0.5 -> 0
        {0x3FC00000u, 2},    // 1.5 -> 2
        {0xBFC00000u, -2},   // -1.5 -> -2
        {0x40200000u, 2},    // 2.5 -> 2
        {0xC0200000u, -2},   // -2.5 -> -2
        {0x42FD0000u, 126},  // 126.5 -> 126
        {0xC2FD0000u, -126}, // -126.5 -> -126
        {0x42FF0000u, 127},  // 127.5 -> 127
        {0xC2FF0000u, -127}, // -127.5 -> -127
        {0x00000000u, 0},
        {0x80000000u, 0},
        {0x7F800000u, 127},
        {0xFF800000u, -127},
        {0x7FC00000u, 0},
        {0xFF800001u, 0},
    };
    for (const auto& t : ties) {
        if (!check_one(t.u, 127u)) return false;
        if (static_cast<int8_t>(dut.q_int8) != t.exp) return false;
    }

    // Subnormal sweep across e8m0 in {0, 1, 2, 3}
    const uint32_t sub_m[] = {1u, 0x200000u, 0x3FFFFFu, 0x400000u, 0x400001u, 0x600000u, 0x7FFFFFu};
    for (uint8_t e8 = 0; e8 <= 3u; ++e8) {
        for (uint32_t m : sub_m) {
            if (!check_one(m, e8)) return false;
            if (!check_one(0x80000000u | m, e8)) return false;
        }
    }

    uint32_t rng = 0x2468ACE1u;
    for (int i = 0; i < 65536; ++i) {
        uint32_t r = xorshift32(rng);
        uint8_t e8 = static_cast<uint8_t>((r >> 24) % 255u);
        uint32_t x = xorshift32(rng);
        if (!check_one(x, e8)) return false;
        // Also sample near-scale normal values
        uint8_t x_exp = static_cast<uint8_t>(std::min<int>(254, std::max<int>(1, static_cast<int>(e8) + (i % 12) - 3)));
        uint32_t x_near = ((r & 1u) << 31) | (static_cast<uint32_t>(x_exp) << 23) | (x & 0x7FFFFFu);
        if (!check_one(x_near, e8)) return false;
    }
    return true;
}

static bool test_cwd(uint64_t& checked) {
    Vmuon_sg1_cwd_gate dut;
    auto check_one = [&](uint32_t p, uint32_t o) -> bool {
        uint8_t exp_d = ref_cwd(p, o);
        dut.p_fp32 = p;
        dut.o_fp32 = o;
        dut.eval();
        ++checked;
        if (dut.cwd_apply_decay != exp_d) {
            std::fprintf(
                stderr,
                "CWD_MISMATCH p=0x%08x o=0x%08x got=%u exp=%u\n",
                p, o, dut.cwd_apply_decay, exp_d
            );
            return false;
        }
        return true;
    };

    const uint32_t vals[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x3F800000u, 0xBF800000u, 0x7F7FFFFFu, 0xFF7FFFFFu,
        0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00000u,
        0x7F800001u, 0xFF800001u
    };
    for (uint32_t p : vals) {
        for (uint32_t o : vals) {
            if (!check_one(p, o)) return false;
        }
    }

    uint32_t rng = 0xDEADBEEFu;
    for (int i = 0; i < 65536; ++i) {
        if (!check_one(xorshift32(rng), xorshift32(rng))) return false;
    }
    return true;
}

static bool test_slice_top_streaming(uint64_t& blocks_checked) {
    Vmuon_0dsp_slice_top dut;
    auto tick = [&]() {
        dut.clk = 1; dut.eval();
        dut.clk = 0; dut.eval();
    };
    dut.rst_n = 0;
    dut.in_valid = 0;
    dut.q_out_ready = 0;
    dut.m_fp32_in = 0;
    dut.cwd_p_fp32 = 0x3F800000u;
    dut.cwd_o_fp32 = 0x3F800000u;
    dut.sr_seed = 0x1ACEB00Cu;
    dut.sr_step_id = 7;
    dut.sr_block_id = 0;
    dut.sr_lane_id = 0;
    dut.sr_fp32_in = 0x3F808000u;
    dut.sr_mode_rtn = 1;
    dut.sr_tie_away_from_zero = 0;
    tick(); tick();
    dut.rst_n = 1;
    tick();

    // Verify parallel CWD and BF16-SR RTN (1.0 + 0.5 ULP -> even 0x3F80)
    if (dut.cwd_apply_decay != 1u || dut.sr_bf16_out != 0x3F80u) {
        std::fprintf(stderr, "SLICE_PAR_MISMATCH cwd=%u sr=0x%04x\n", dut.cwd_apply_decay, dut.sr_bf16_out);
        return false;
    }

    uint32_t rng = 0x55AA33CCu;
    const int n_blocks = 8;
    for (int blk = 0; blk < n_blocks; ++blk) {
        std::vector<uint32_t> vals(128, 0u);
        uint32_t max_mag = 0u;
        bool has_nan = false;
        if (blk == 0) {
            // All-zero block MUST yield e8m0=127, err=0, all q=0
            vals.assign(128, 0u);
        } else if (blk == 1) {
            // NaN-poisoned block MUST yield err=1, e8m0=0
            vals[0] = 0x3F800000u;
            vals[73] = 0x7FC00001u;
            has_nan = true;
        } else if (blk == 2) {
            // Exact exp==6 boundary block
            vals[0] = (6u << 23) | 0x7E0001u;
            vals[1] = (6u << 23) | 0x7E0000u;
            max_mag = vals[0];
        } else if (blk == 3) {
            vals[0] = (6u << 23) | 0x7E0002u;
            max_mag = vals[0];
        } else {
            for (int i = 0; i < 128; ++i) {
                uint32_t r = xorshift32(rng);
                uint32_t exp = 110u + (r % 30u);
                uint32_t sgn = (r >> 31) & 1u;
                uint32_t v = (sgn << 31) | (exp << 23) | (r & 0x7FFFFFu);
                vals[i] = v;
                if ((v & 0x7FFFFFFFu) > max_mag) max_mag = (v & 0x7FFFFFFFu);
            }
        }
        uint8_t exp_e8 = 0, exp_err = 0;
        ref_ue8m0(has_nan ? 0x7FC00000u : max_mag, exp_e8, exp_err);

        // Stream 128 inputs
        for (int i = 0; i < 128; ++i) {
            dut.in_valid = 1;
            dut.m_fp32_in = vals[i];
            dut.q_out_ready = 0;
            dut.eval();
            if (!dut.in_ready) {
                std::fprintf(stderr, "SLICE_NOT_READY blk=%d i=%d\n", blk, i);
                return false;
            }
            tick();
        }
        dut.in_valid = 0;

        // Drain 128 quantized outputs with pseudo-random backpressure
        int got = 0;
        for (int cyc = 0; cyc < 512 && got < 128; ++cyc) {
            bool rdy = (xorshift32(rng) % 5u) != 0u;
            dut.q_out_ready = rdy ? 1 : 0;
            dut.eval();
            if (!dut.q_out_valid) {
                std::fprintf(stderr, "SLICE_NOT_VALID blk=%d got=%d\n", blk, got);
                return false;
            }
            if (dut.blk_e8m0_out != exp_e8 || dut.blk_err_invalid_amax != exp_err) {
                std::fprintf(
                    stderr,
                    "SLICE_E8M0_MISMATCH blk=%d got=(%u,%u) exp=(%u,%u)\n",
                    blk, dut.blk_e8m0_out, dut.blk_err_invalid_amax, exp_e8, exp_err
                );
                return false;
            }
            if (rdy) {
                int8_t exp_q = ref_int8_rtn(vals[got], exp_e8);
                int8_t got_q = static_cast<int8_t>(dut.q_int8_out);
                if (dut.q_out_idx != got || got_q == -128 || got_q != exp_q) {
                    std::fprintf(
                        stderr,
                        "SLICE_Q_MISMATCH blk=%d i=%d idx=%u got=%d exp=%d\n",
                        blk, got, dut.q_out_idx, static_cast<int>(got_q), static_cast<int>(exp_q)
                    );
                    return false;
                }
                ++got;
            }
            tick();
        }
        if (got != 128) return false;
        ++blocks_checked;
    }
    return true;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    uint64_t n_ue8m0 = 0, n_int8 = 0, n_cwd = 0, n_blks = 0;
    bool ok_u = test_ue8m0(n_ue8m0);
    bool ok_q = test_int8_rtn(n_int8);
    bool ok_c = test_cwd(n_cwd);
    bool ok_s = test_slice_top_streaming(n_blks);
    bool all_pass = ok_u && ok_q && ok_c && ok_s;

    std::printf(
        "{\n"
        "  \"ue8m0_ok\": %s,\n"
        "  \"ue8m0_vectors\": %llu,\n"
        "  \"int8_rtn_ok\": %s,\n"
        "  \"int8_rtn_vectors\": %llu,\n"
        "  \"cwd_gate_ok\": %s,\n"
        "  \"cwd_gate_vectors\": %llu,\n"
        "  \"slice_top_ok\": %s,\n"
        "  \"slice_top_blocks128\": %llu,\n"
        "  \"bit_mismatches\": %u,\n"
        "  \"all_pass\": %s\n"
        "}\n",
        ok_u ? "true" : "false",
        static_cast<unsigned long long>(n_ue8m0),
        ok_q ? "true" : "false",
        static_cast<unsigned long long>(n_int8),
        ok_c ? "true" : "false",
        static_cast<unsigned long long>(n_cwd),
        ok_s ? "true" : "false",
        static_cast<unsigned long long>(n_blks),
        all_pass ? 0u : 1u,
        all_pass ? "true" : "false"
    );
    return all_pass ? 0 : 1;
}
