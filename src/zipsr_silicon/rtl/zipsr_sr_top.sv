// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// Integrated 0-DSP ZipSR-Silicon slice: counter-hash + bf16_sr_unit + word392_packer.
// Retry-safe `(step_id, block_id, lane_id)` counter input guarantees exact replay equivalence.
// Exposes high 16-bit `rand16_aux_out = hash32[31:16]` as an independent PRNG domain for Dyn4 SR.

module zipsr_sr_top #(
    parameter bit USE_WANG_HASH = 1'b0
) (
    input  logic          clk,
    input  logic          rst_n,
    // Retry-safe counter inputs
    input  logic [31:0]   seed,
    input  logic [31:0]   step_id,
    input  logic [23:0]   block_id,
    input  logic [7:0]    lane_id,
    // FP32 -> BF16 SR path + independent auxiliary 16-bit PRNG output
    input  logic [31:0]   fp32_in,
    input  logic          mode_rtn,
    input  logic          tie_away_from_zero,
    output logic [15:0]   rand16_out,
    output logic [15:0]   rand16_aux_out,
    output logic [15:0]   bf16_out,
    // Wide-word 392-bit beat-framed pack interface
    input  logic          in_valid,
    output logic          in_ready,
    input  logic [255:0]  in_w_bf16,
    input  logic [63:0]   in_m4,
    input  logic [63:0]   in_v4,
    input  logic [31:0]   in_m_scale_u32,
    input  logic [31:0]   in_v_scale_u32,
    input  logic          in_scale_passthrough_en,
    input  logic [7:0]    in_scale_byte,
    output logic          out_valid,
    input  logic          out_ready,
    output logic [391:0]  out_word392,
    output logic [2:0]    out_beat_idx,
    output logic          commit_valid,
    output logic [31:0]   committed_m_scale,
    output logic [31:0]   committed_v_scale,
    output logic [3:0]    accepted_beats
);

    logic [31:0]  lane_coord;
    logic [31:0]  hash32_bus;
    logic [15:0]  prng_lo16_unused;
    logic [391:0] comb_word_unused;

    assign lane_coord     = {block_id, lane_id};
    assign rand16_out     = hash32_bus[15:0];
    assign rand16_aux_out = hash32_bus[31:16];

    generate
        if (USE_WANG_HASH) begin : gen_wang
            prng_wang_hash32 u_prng (
                .seed   (seed),
                .step   (step_id),
                .lane   (lane_coord),
                .hash32 (hash32_bus),
                .rand16 (prng_lo16_unused)
            );
        end else begin : gen_arx
            prng_arx_zero_mult u_prng (
                .seed   (seed),
                .step   (step_id),
                .lane   (lane_coord),
                .hash32 (hash32_bus),
                .rand16 (prng_lo16_unused)
            );
        end
    endgenerate

    bf16_sr_unit u_sr (
        .fp32_in            (fp32_in),
        .rand16             (rand16_out),
        .mode_rtn           (mode_rtn),
        .tie_away_from_zero (tie_away_from_zero),
        .bf16_out           (bf16_out)
    );

    word392_packer u_pack (
        .clk                     (clk),
        .rst_n                   (rst_n),
        .in_valid                (in_valid),
        .in_ready                (in_ready),
        .in_w_bf16               (in_w_bf16),
        .in_m4                   (in_m4),
        .in_v4                   (in_v4),
        .in_m_scale_u32          (in_m_scale_u32),
        .in_v_scale_u32          (in_v_scale_u32),
        .in_scale_passthrough_en (in_scale_passthrough_en),
        .in_scale_byte           (in_scale_byte),
        .out_valid               (out_valid),
        .out_ready               (out_ready),
        .out_word392             (out_word392),
        .out_beat_idx            (out_beat_idx),
        .commit_valid            (commit_valid),
        .committed_m_scale       (committed_m_scale),
        .committed_v_scale       (committed_v_scale),
        .accepted_beats          (accepted_beats),
        .comb_beat_idx           (3'd0),
        .comb_w_bf16             (in_w_bf16),
        .comb_m4                 (in_m4),
        .comb_v4                 (in_v4),
        .comb_m_scale_u32        (in_m_scale_u32),
        .comb_v_scale_u32        (in_v_scale_u32),
        .comb_word392            (comb_word_unused)
    );

endmodule
