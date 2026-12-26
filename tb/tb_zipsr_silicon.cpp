// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include "Vword392_packer.h"
#include "Vword392_unpacker.h"
#include "Vbf16_sr_unit.h"
#include "Vdyn4_sr_divfree.h"
#include "Vprng_arx_zero_mult.h"
#include "Vprng_wang_hash32.h"
#include "verilated.h"

static void put_u392_bytes(VlWide<13>& dst, const uint8_t* b) {
    for (int i = 0; i < 13; ++i) dst[i] = 0;
    for (int byte_i = 0; byte_i < 49; ++byte_i) {
        int wi = byte_i / 4;
        int sh = (byte_i % 4) * 8;
        dst[wi] |= static_cast<uint32_t>(b[byte_i]) << sh;
    }
}

static void get_u392_bytes(const VlWide<13>& src, uint8_t* b) {
    for (int byte_i = 0; byte_i < 49; ++byte_i) {
        int wi = byte_i / 4;
        int sh = (byte_i % 4) * 8;
        b[byte_i] = static_cast<uint8_t>((src[wi] >> sh) & 0xFFu);
    }
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    if (argc < 2) {
        std::cerr << "usage: tb_zipsr_silicon <data_dir>\n";
        return 2;
    }
    std::string dir = argv[1];

    // 1. word392_packer + word392_unpacker combinational (100k+ vectors) + streaming backpressure.
    {
        Vword392_packer pk;
        Vword392_unpacker up;
        pk.clk = 0; pk.rst_n = 0; pk.in_valid = 0; pk.out_ready = 1;
        pk.in_scale_passthrough_en = 0; pk.in_scale_byte = 0;
        up.clk = 0; up.rst_n = 0; up.in_valid = 0; up.out_ready = 1;
        pk.eval(); up.eval();

        std::ifstream fin(dir + "/word392_in.bin", std::ios::binary);
        std::ofstream fout(dir + "/word392_out.bin", std::ios::binary);
        uint32_t n_vec = 0;
        fin.read(reinterpret_cast<char*>(&n_vec), 4);
        uint8_t rec[50];  // 49 B payload + 1 B beat_idx (0..7)
        for (uint32_t i = 0; i < n_vec; ++i) {
            fin.read(reinterpret_cast<char*>(rec), 50);
            uint8_t beat_idx = rec[49];
            // Load 256-bit w, 64-bit m4, 64-bit v4, scale byte at beat_idx.
            for (int wi = 0; wi < 8; ++wi) {
                uint32_t v = 0;
                std::memcpy(&v, rec + wi * 4, 4);
                pk.comb_w_bf16[wi] = v;
            }
            uint64_t m4 = 0, v4 = 0;
            std::memcpy(&m4, rec + 32, 8);
            std::memcpy(&v4, rec + 40, 8);
            pk.comb_m4 = m4;
            pk.comb_v4 = v4;
            pk.comb_beat_idx = beat_idx;
            uint32_t sb = rec[48];
            uint32_t m_sc = 0, v_sc = 0;
            if (beat_idx < 4) m_sc = sb << (beat_idx * 8);
            else v_sc = sb << ((beat_idx - 4) * 8);
            pk.comb_m_scale_u32 = m_sc;
            pk.comb_v_scale_u32 = v_sc;
            pk.eval();

            uint8_t packed_b[49];
            get_u392_bytes(pk.comb_word392, packed_b);

            put_u392_bytes(up.comb_word392, packed_b);
            up.eval();
            uint8_t out_rec[49];
            for (int wi = 0; wi < 8; ++wi) {
                uint32_t v = up.comb_w_bf16[wi];
                std::memcpy(out_rec + wi * 4, &v, 4);
            }
            uint64_t um = up.comb_m4, uv = up.comb_v4;
            std::memcpy(out_rec + 32, &um, 8);
            std::memcpy(out_rec + 40, &uv, 8);
            out_rec[48] = up.comb_scale_byte;
            fout.write(reinterpret_cast<const char*>(out_rec), 49);
        }

        // Streaming 8-beat block-128 commit with backpressure stalls on out_ready.
        std::ifstream fblk(dir + "/blocks128_in.bin", std::ios::binary);
        std::ofstream fblko(dir + "/blocks128_out.bin", std::ios::binary);
        uint32_t n_blk = 0;
        fblk.read(reinterpret_cast<char*>(&n_blk), 4);
        auto tick = [&]() {
            pk.clk = 1; up.clk = 1; pk.eval(); up.eval();
            pk.clk = 0; up.clk = 0; pk.eval(); up.eval();
        };
        pk.rst_n = 0; up.rst_n = 0; tick(); tick();
        pk.rst_n = 1; up.rst_n = 1; tick();
        uint32_t ok_blk = 0;
        for (uint32_t b = 0; b < n_blk; ++b) {
            uint32_t m_sc = 0, v_sc = 0;
            fblk.read(reinterpret_cast<char*>(&m_sc), 4);
            fblk.read(reinterpret_cast<char*>(&v_sc), 4);
            uint32_t got_m = 0, got_v = 0;
            bool saw_commit = false, saw_up_valid = false;
            int sent = 0;
            int cycle = 0;
            while (sent < 8 || pk.out_valid || !saw_up_valid) {
                if (cycle > 100) return 11;
                // Stall out_ready every 3rd cycle to exercise backpressure!
                pk.out_ready = (cycle % 3 != 1) ? 1 : 0;
                pk.in_valid = (sent < 8) ? 1 : 0;
                for (int wi = 0; wi < 8; ++wi) pk.in_w_bf16[wi] = 0x3F803F80u + wi + sent;
                pk.in_m4 = 0x0123456789ABCDEFull ^ sent;
                pk.in_v4 = 0xFEDCBA9876543210ull ^ sent;
                pk.in_m_scale_u32 = m_sc;
                pk.in_v_scale_u32 = v_sc;
                pk.eval();
                bool fire_in = pk.in_valid && pk.in_ready;
                bool fire_out = pk.out_valid && pk.out_ready;
                up.in_valid = fire_out ? 1 : 0;
                for (int wi = 0; wi < 13; ++wi) up.in_word392[wi] = pk.out_word392[wi];
                tick();
                if (fire_in) sent++;
                if (pk.commit_valid) {
                    saw_commit = true;
                    if (pk.committed_m_scale != m_sc || pk.committed_v_scale != v_sc) return 12;
                }
                if (up.block_valid) {
                    saw_up_valid = true;
                    got_m = up.block_m_scale_u32;
                    got_v = up.block_v_scale_u32;
                }
                cycle++;
            }
            if (saw_commit && saw_up_valid && got_m == m_sc && got_v == v_sc) ok_blk++;
            fblko.write(reinterpret_cast<const char*>(&got_m), 4);
            fblko.write(reinterpret_cast<const char*>(&got_v), 4);
        }
        if (ok_blk != n_blk) {
            std::cerr << "stream block mismatch: " << ok_blk << "/" << n_blk << "\n";
            return 13;
        }
    }

    // 2. bf16_sr_unit (100k+ vectors + RTN tie modes + specials).
    {
        Vbf16_sr_unit dut;
        std::ifstream fin(dir + "/bf16_sr_in.bin", std::ios::binary);
        std::ofstream fout(dir + "/bf16_sr_out.bin", std::ios::binary);
        uint32_t n_vec = 0;
        fin.read(reinterpret_cast<char*>(&n_vec), 4);
        for (uint32_t i = 0; i < n_vec; ++i) {
            uint32_t fp32 = 0; uint16_t r16 = 0; uint8_t flags = 0;
            fin.read(reinterpret_cast<char*>(&fp32), 4);
            fin.read(reinterpret_cast<char*>(&r16), 2);
            fin.read(reinterpret_cast<char*>(&flags), 1);
            dut.fp32_in = fp32;
            dut.rand16 = r16;
            dut.mode_rtn = flags & 1;
            dut.tie_away_from_zero = (flags >> 1) & 1;
            dut.eval();
            uint16_t res = dut.bf16_out;
            fout.write(reinterpret_cast<const char*>(&res), 2);
        }
    }

    // 3. dyn4_sr_divfree (180+ cases + div0 error).
    {
        Vdyn4_sr_divfree dut;
        auto tick = [&]() { dut.clk = 1; dut.eval(); dut.clk = 0; dut.eval(); };
        dut.rst_n = 0; dut.start = 0; tick(); tick(); dut.rst_n = 1; tick();
        std::ifstream fin(dir + "/dyn4_in.bin", std::ios::binary);
        std::ofstream fout(dir + "/dyn4_out.bin", std::ios::binary);
        uint32_t n_vec = 0;
        fin.read(reinterpret_cast<char*>(&n_vec), 4);
        for (uint32_t i = 0; i < n_vec; ++i) {
            uint32_t x = 0, d = 0; uint16_t r16 = 0;
            fin.read(reinterpret_cast<char*>(&x), 4);
            fin.read(reinterpret_cast<char*>(&d), 4);
            fin.read(reinterpret_cast<char*>(&r16), 2);
            dut.x_num = x; dut.d_span = d; dut.rand16 = r16; dut.start = 1;
            tick();
            dut.start = 0;
            int guard = 0;
            while (!dut.done) {
                tick();
                if (++guard > 32) return 21;
            }
            uint8_t out_b = static_cast<uint8_t>((dut.carry_out & 1) | ((dut.err_div_zero & 1) << 1));
            fout.write(reinterpret_cast<const char*>(&out_b), 1);
        }
    }

    // 4. prng_arx_zero_mult + prng_wang_hash32 (4096 steps x 32 lanes = 131,072 hashes each).
    {
        Vprng_arx_zero_mult arx;
        Vprng_wang_hash32 wang;
        std::ifstream fin(dir + "/prng_meta.bin", std::ios::binary);
        uint32_t seed = 0, n_steps = 0, n_lanes = 0;
        fin.read(reinterpret_cast<char*>(&seed), 4);
        fin.read(reinterpret_cast<char*>(&n_steps), 4);
        fin.read(reinterpret_cast<char*>(&n_lanes), 4);
        std::ofstream farx(dir + "/arx_out.bin", std::ios::binary);
        std::ofstream fwang(dir + "/wang_out.bin", std::ios::binary);
        for (uint32_t t = 0; t < n_steps; ++t) {
            for (uint32_t l = 0; l < n_lanes; ++l) {
                arx.seed = seed; arx.step = t; arx.lane = l; arx.eval();
                wang.seed = seed; wang.step = t; wang.lane = l; wang.eval();
                uint32_t ah = arx.hash32, wh = wang.hash32;
                farx.write(reinterpret_cast<const char*>(&ah), 4);
                fwang.write(reinterpret_cast<const char*>(&wh), 4);
            }
        }
    }
    return 0;
}
