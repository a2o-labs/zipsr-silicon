// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// Single-channel ZipSR-Muon 0-DSP logic slice top:
//   - 128-beat streaming FP32 amax tracker (31-bit unsigned magnitude compare + NaN flag)
//   - Division-free muon_ue8m0_scale encoder (amax == 0 -> 127)
//   - 128-deep FP32 replay buffer feeding shift-only muon_int8_rtn_quant (no -128)
//   - Parallel multiplier-free muon_sg1_cwd_gate ((p * o) > 0.0)
//   - Reused bf16_sr_unit + prng_arx_zero_mult for master-weight BF16-SR writeback
//
// Synthesis scope disclaimer: strictly covers momentum UE8M0/INT8-RTN quantization,
// SG-1 CWD sign-gating, and BF16-SR writeback only. Excludes host/tensor-core
// Newton-Schulz / Polar Express matrix orthogonalization GEMM arithmetic.
// Strictly 0 $mul / 0 $div / 0 $mod / 0 $pow / 0 DSP.

module muon_0dsp_slice_top (
    input  logic              clk,
    input  logic              rst_n,
    // 128-beat streaming momentum ingress
    input  logic              in_valid,
    output logic              in_ready,
    input  logic [31:0]       m_fp32_in,
    // Quantized momentum & block-128 UE8M0 egress
    input  logic              q_out_ready,
    output logic              q_out_valid,
    output logic signed [7:0] q_int8_out,
    output logic [7:0]        blk_e8m0_out,
    output logic              blk_err_invalid_amax,
    output logic [6:0]        q_out_idx,
    output logic              blk_done,
    // Parallel SG-1 CWD gate
    input  logic [31:0]       cwd_p_fp32,
    input  logic [31:0]       cwd_o_fp32,
    output logic              cwd_apply_decay,
    // Parallel master-weight BF16-SR writeback (reuses bf16_sr_unit + prng_arx_zero_mult)
    input  logic [31:0]       sr_seed,
    input  logic [31:0]       sr_step_id,
    input  logic [23:0]       sr_block_id,
    input  logic [7:0]        sr_lane_id,
    input  logic [31:0]       sr_fp32_in,
    input  logic              sr_mode_rtn,
    input  logic              sr_tie_away_from_zero,
    output logic [15:0]       sr_bf16_out,
    output logic [15:0]       sr_rand16_aux_out
);

    // 128-beat streaming state & replay buffer
    logic [31:0] buf_fp32 [0:127];
    logic        draining;
    logic [6:0]  wr_idx;
    logic [6:0]  rd_idx;
    logic [30:0] amax_mag_q;
    logic        amax_nan_q;
    logic [7:0]  blk_e8m0_q;
    logic        blk_err_q;

    wire in_is_nan      = (m_fp32_in[30:23] == 8'hFF) && (m_fp32_in[22:0] != 23'd0);
    wire [30:0] in_mag  = m_fp32_in[30:0];
    wire [30:0] next_mag = (wr_idx == 7'd0)
        ? in_mag
        : ((in_mag > amax_mag_q) ? in_mag : amax_mag_q);
    wire next_nan = (wr_idx == 7'd0) ? in_is_nan : (amax_nan_q || in_is_nan);
    wire [31:0] amax_final_fp32 = next_nan ? 32'h7FC0_0000 : {1'b0, next_mag};

    logic [7:0] enc_e8m0;
    logic       enc_err;

    muon_ue8m0_scale u_ue8m0 (
        .amax_fp32        (amax_final_fp32),
        .e8m0_u8          (enc_e8m0),
        .err_invalid_amax (enc_err)
    );

    assign in_ready             = !draining;
    assign q_out_valid          = draining;
    assign blk_e8m0_out         = blk_e8m0_q;
    assign blk_err_invalid_amax = blk_err_q;
    assign q_out_idx            = rd_idx;
    assign blk_done             = draining && q_out_ready && (rd_idx == 7'd127);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            draining   <= 1'b0;
            wr_idx     <= 7'd0;
            rd_idx     <= 7'd0;
            amax_mag_q <= 31'd0;
            amax_nan_q <= 1'b0;
            blk_e8m0_q <= 8'd127;
            blk_err_q  <= 1'b0;
        end else if (!draining) begin
            if (in_valid) begin
                buf_fp32[wr_idx] <= m_fp32_in;
                amax_mag_q       <= next_mag;
                amax_nan_q       <= next_nan;
                if (wr_idx == 7'd127) begin
                    blk_e8m0_q <= enc_e8m0;
                    blk_err_q  <= enc_err;
                    wr_idx     <= 7'd0;
                    rd_idx     <= 7'd0;
                    draining   <= 1'b1;
                end else begin
                    wr_idx <= wr_idx + 7'd1;
                end
            end
        end else if (q_out_ready) begin
            if (rd_idx == 7'd127) begin
                draining <= 1'b0;
                rd_idx   <= 7'd0;
            end else begin
                rd_idx <= rd_idx + 7'd1;
            end
        end
    end

    muon_int8_rtn_quant u_int8_rtn (
        .x_fp32  (buf_fp32[rd_idx]),
        .e8m0_u8 (blk_e8m0_q),
        .q_int8  (q_int8_out)
    );

    muon_sg1_cwd_gate u_cwd (
        .p_fp32          (cwd_p_fp32),
        .o_fp32          (cwd_o_fp32),
        .cwd_apply_decay (cwd_apply_decay)
    );

    logic [31:0] sr_hash32;
    logic [15:0] sr_rand16_lo;
    prng_arx_zero_mult u_prng (
        .seed   (sr_seed),
        .step   (sr_step_id),
        .lane   ({sr_block_id, sr_lane_id}),
        .hash32 (sr_hash32),
        .rand16 (sr_rand16_lo)
    );
    assign sr_rand16_aux_out = sr_hash32[31:16];
    logic _unused_sr_lo;
    assign _unused_sr_lo = &{1'b0, sr_hash32[15:0]};

    bf16_sr_unit u_bf16_sr (
        .fp32_in            (sr_fp32_in),
        .rand16             (sr_rand16_lo),
        .mode_rtn           (sr_mode_rtn),
        .tie_away_from_zero (sr_tie_away_from_zero),
        .bf16_out           (sr_bf16_out)
    );

endmodule
