// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// Dual-instance miter over golden rtl/zipsr_sr_top.sv.
// Proof scope: proves stateless combinational equivalence of the counter-hash PRNG
// (both rand16_out and rand16_aux_out) and bf16_sr_unit cone under independent
// downstream packer backpressure stalls (`stall_b`); multi-block sequential packing
// under arbitrary stalls is verified separately by packer_formal.sby (depth 20)
// and tb_nearsram_hardip_top.cpp.
module miter_replay (
    input logic        clk,
    input logic [31:0] seed,
    input logic [31:0] step_id,
    input logic [23:0] block_id,
    input logic [7:0]  lane_id,
    input logic [31:0] fp32_in,
    input logic        mode_rtn,
    input logic        tie_away_from_zero,
    input logic        stall_b
);
    logic rst_n = 1'b0;
    always_ff @(posedge clk) rst_n <= 1'b1;

    logic [15:0]  r_a, r_b, ra_a, ra_b, bf_a, bf_b;
    logic         ir_a, ov_a, cv_a, ir_b, ov_b, cv_b;
    logic [391:0] ow_a, ow_b;
    logic [2:0]   ob_a, ob_b;
    logic [31:0]  cm_a, cv_ma, cm_b, cv_mb;
    logic [3:0]   ab_a, ab_b;

    zipsr_sr_top #(.USE_WANG_HASH(1'b0)) u_a (
        .clk(clk), .rst_n(rst_n),
        .seed(seed), .step_id(step_id), .block_id(block_id), .lane_id(lane_id),
        .fp32_in(fp32_in), .mode_rtn(mode_rtn), .tie_away_from_zero(tie_away_from_zero),
        .rand16_out(r_a), .rand16_aux_out(ra_a), .bf16_out(bf_a),
        .in_valid(1'b0), .in_ready(ir_a),
        .in_w_bf16(256'd0), .in_m4(64'd0), .in_v4(64'd0),
        .in_m_scale_u32(32'd0), .in_v_scale_u32(32'd0),
        .in_scale_passthrough_en(1'b0), .in_scale_byte(8'd0),
        .out_valid(ov_a), .out_ready(1'b1),
        .out_word392(ow_a), .out_beat_idx(ob_a),
        .commit_valid(cv_a), .committed_m_scale(cm_a), .committed_v_scale(cv_ma),
        .accepted_beats(ab_a)
    );

    // Instance B experiences independent backpressure stall (delayed retry), same counter tuple.
    zipsr_sr_top #(.USE_WANG_HASH(1'b0)) u_b (
        .clk(clk), .rst_n(rst_n),
        .seed(seed), .step_id(step_id), .block_id(block_id), .lane_id(lane_id),
        .fp32_in(fp32_in), .mode_rtn(mode_rtn), .tie_away_from_zero(tie_away_from_zero),
        .rand16_out(r_b), .rand16_aux_out(ra_b), .bf16_out(bf_b),
        .in_valid(1'b0), .in_ready(ir_b),
        .in_w_bf16(256'd0), .in_m4(64'd0), .in_v4(64'd0),
        .in_m_scale_u32(32'd0), .in_v_scale_u32(32'd0),
        .in_scale_passthrough_en(1'b0), .in_scale_byte(8'd0),
        .out_valid(ov_b), .out_ready(!stall_b),
        .out_word392(ow_b), .out_beat_idx(ob_b),
        .commit_valid(cv_b), .committed_m_scale(cm_b), .committed_v_scale(cv_mb),
        .accepted_beats(ab_b)
    );

    // Assert exact stateless replay equivalence on every active cycle.
    always_comb begin
        ReplayEquiv_rand16: assert(r_a == r_b);
        ReplayEquiv_aux16:  assert(ra_a == ra_b);
        ReplayEquiv_bf16:   assert(bf_a == bf_b);
    end
endmodule
