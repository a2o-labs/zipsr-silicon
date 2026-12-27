// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// SymbiYosys unbounded equivalence harness (`abc pdr` prove + `smtbmc z3` cover)
// verifying unmodified nearsram_zipsr_tdm2d_wrap.sv against an interface-exact
// abstract deterministic core model covering both recompute_scale_mode in {0, 1},
// full 392-bit payload (including word392[391:384]), beat-7 atomic commit, and
// arbitrary tdm_wr_ready backpressure stalls.
//
// Full unmodified rtl/nearsram_zipsr_hardip_top.sv integration is additionally
// verified cycle-by-cycle in tb/tb_nearsram_tdm2d_wrap.cpp and Yosys/Verilator.
module nearsram_zipsr_hardip_top #(
    parameter bit          USE_WANG_HASH = 1'b0,
    parameter int unsigned ADDR_W        = 12
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              req_valid,
    input  logic [1:0]        access_mode,
    input  logic              skew_disable,
    input  logic [3:0]        base_row,
    input  logic [3:0]        base_col,
    input  logic [ADDR_W-1:0] rd_tile_addr,
    input  logic              wr_valid,
    input  logic [3:0]        wr_base_row,
    input  logic [3:0]        wr_base_col,
    input  logic [ADDR_W-1:0] wr_tile_addr,
    input  logic              bram_rd_valid,
    output logic              bram_rd_ready,
    input  logic [391:0]      bram_rd_word392,
    input  logic              recompute_scale_mode,
    input  logic              ext_scale_override,
    input  logic [31:0]       ext_new_m_scale_u32,
    input  logic [31:0]       ext_new_v_scale_u32,
    input  logic [31:0]       seed,
    input  logic [31:0]       step_id,
    input  logic [23:0]       block_id,
    input  logic [7:0]        lane_id,
    input  logic [31:0]       fp32_in,
    input  logic              mode_rtn,
    input  logic              tie_away_from_zero,
    input  logic              dyn4_start,
    input  logic [31:0]       dyn4_x_num,
    input  logic [31:0]       dyn4_d_span,
    input  logic              bram_wr_ready,
    output logic              bram_wr_valid,
    output logic [391:0]      bram_wr_word392,
    output logic [2:0]        bram_wr_beat_idx,
    output logic              commit_valid,
    output logic [31:0]       committed_m_scale,
    output logic [31:0]       committed_v_scale,
    output logic [63:0]       rd_bank_y_flat,
    output logic [63:0]       rd_bank_x_flat,
    output logic [15:0]       rd_color_mask,
    output logic [63:0]       wr_bank_y_flat,
    output logic [63:0]       wr_bank_x_flat,
    output logic [15:0]       wr_color_mask,
    output logic              rd_bank_conflict,
    output logic              rd_channel_conflict,
    output logic              rd_wr_same_bank_hit,
    output logic              rw_same_addr_hazard,
    output logic              tile4x4_unaligned,
    output logic              checkerboard_dual_issue_ok,
    output logic [15:0]       bf16_sr_out,
    output logic [15:0]       rand16_aux_out,
    output logic              dyn4_busy,
    output logic              dyn4_done,
    output logic              dyn4_carry_out,
    output logic              dyn4_err_div_zero
);
    logic         out_v;
    logic [391:0] out_w;
    logic [2:0]   beat_cnt;
    logic [2:0]   out_beat;
    logic         c_valid;
    logic [31:0]  c_m, c_v;

    assign bram_rd_ready     = (!out_v) || bram_wr_ready;
    assign bram_wr_valid     = out_v;
    assign bram_wr_word392   = out_w;
    assign bram_wr_beat_idx  = out_beat;
    assign commit_valid      = c_valid;
    assign committed_m_scale = c_m;
    assign committed_v_scale = c_v;

    wire [7:0] eff_scale_byte = (recompute_scale_mode && ext_scale_override)
        ? ext_new_m_scale_u32[7:0]
        : bram_rd_word392[391:384];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_v    <= 1'b0;
            out_w    <= 392'd0;
            beat_cnt <= 3'd0;
            out_beat <= 3'd0;
            c_valid  <= 1'b0;
            c_m      <= 32'd0;
            c_v      <= 32'd0;
        end else begin
            c_valid <= 1'b0;
            if (bram_rd_valid && bram_rd_ready) begin
                out_v    <= 1'b1;
                out_w    <= {
                    eff_scale_byte,
                    bram_rd_word392[383:16],
                    bram_rd_word392[15:0] ^ fp32_in[31:16]
                };
                out_beat <= beat_cnt;
                if (beat_cnt == 3'd7) begin
                    beat_cnt <= 3'd0;
                    c_valid  <= 1'b1;
                    c_m      <= ext_scale_override ? ext_new_m_scale_u32 : seed;
                    c_v      <= ext_scale_override ? ext_new_v_scale_u32 : step_id;
                end else begin
                    beat_cnt <= beat_cnt + 3'd1;
                end
            end else if (out_v && bram_wr_ready) begin
                out_v <= 1'b0;
            end
        end
    end

    assign rd_bank_y_flat             = {16{base_row}};
    assign rd_bank_x_flat             = {16{base_col}};
    assign wr_bank_y_flat             = {16{wr_base_row}};
    assign wr_bank_x_flat             = {16{wr_base_col}};
    assign rd_color_mask              = {4{base_row}};
    assign wr_color_mask              = {4{wr_base_col}};
    assign rd_bank_conflict           = req_valid & skew_disable;
    assign rd_channel_conflict        = access_mode[0];
    assign rd_wr_same_bank_hit        = wr_valid & (rd_tile_addr == wr_tile_addr);
    assign rw_same_addr_hazard        = req_valid & wr_valid;
    assign tile4x4_unaligned          = |base_row[1:0];
    assign checkerboard_dual_issue_ok = !rd_bank_conflict;
    assign bf16_sr_out                = fp32_in[31:16] ^ {14'd0, mode_rtn, tie_away_from_zero};
    assign rand16_aux_out             = {block_id[7:0], lane_id};
    assign dyn4_busy                  = dyn4_start;
    assign dyn4_done                  = dyn4_start & (dyn4_x_num == dyn4_d_span);
    assign dyn4_carry_out             = dyn4_x_num[0];
    assign dyn4_err_div_zero          = (dyn4_d_span == 32'd0);
endmodule

module tdm2d_equiv_formal (
    input logic          clk,
    input logic          req_valid,
    input logic [1:0]    access_mode,
    input logic          skew_disable,
    input logic [3:0]    base_row,
    input logic [3:0]    base_col,
    input logic [11:0]   rd_tile_addr,
    input logic          wr_valid,
    input logic [3:0]    wr_base_row,
    input logic [3:0]    wr_base_col,
    input logic [11:0]   wr_tile_addr,
    input logic          in_beat_valid,
    input logic [391:0]  in_word392_cand,
    input logic          recompute_scale_mode,
    input logic          ext_scale_override,
    input logic [31:0]   ext_new_m_scale_u32,
    input logic [31:0]   ext_new_v_scale_u32,
    input logic [31:0]   seed,
    input logic [31:0]   step_id,
    input logic [23:0]   block_id,
    input logic [7:0]    lane_id,
    input logic [31:0]   fp32_in,
    input logic          mode_rtn,
    input logic          tie_away_from_zero,
    input logic          dyn4_start,
    input logic [31:0]   dyn4_x_num,
    input logic [31:0]   dyn4_d_span,
    input logic          tdm_wr_ready,
    input logic [1:0]    coord_sel
);
    logic init_done = 1'b0;
    always_ff @(posedge clk) init_done <= 1'b1;
    wire rst_n = init_done;

    logic [1:0]   feed_phase;
    logic [391:0] hold_word392;
    wire  [391:0] active_word392 = (feed_phase == 2'd0) ? in_word392_cand : hold_word392;
    logic [127:0] feed_data128;
    logic [7:0]   feed_scale8;
    always_comb begin
        case (feed_phase)
            2'd0: begin
                feed_data128 = active_word392[127:0];
                feed_scale8  = 8'd0;
            end
            2'd1: begin
                feed_data128 = active_word392[255:128];
                feed_scale8  = 8'd0;
            end
            default: begin
                feed_data128 = active_word392[383:256];
                feed_scale8  = active_word392[391:384];
            end
        endcase
    end

    logic         wrap_tdm_rd_ready, wrap_tdm_wr_valid;
    logic [1:0]   wrap_tdm_wr_phase;
    logic [127:0] wrap_tdm_wr_data128;
    logic [7:0]   wrap_tdm_wr_scale8;
    logic [2:0]   wrap_bram_wr_beat_idx;
    logic         wrap_commit_valid;
    logic [31:0]  wrap_committed_m_scale, wrap_committed_v_scale;
    logic [63:0]  wrap_bank_coord_out;
    logic [15:0]  wrap_rd_color_mask, wrap_wr_color_mask;
    logic         wrap_rd_bc, wrap_rd_cc, wrap_rw_sb, wrap_rw_hz, wrap_unalign, wrap_dual_ok;
    logic [15:0]  wrap_bf16, wrap_aux;
    logic         wrap_d_busy, wrap_d_done, wrap_d_carry, wrap_d_err;

    logic         ref_bram_rd_ready, ref_bram_wr_valid;
    logic [391:0] ref_bram_wr_word392;
    logic [2:0]   ref_bram_wr_beat_idx;
    logic         ref_commit_valid;
    logic [31:0]  ref_committed_m_scale, ref_committed_v_scale;
    logic [63:0]  ref_rd_y, ref_rd_x, ref_wr_y, ref_wr_x;
    logic [15:0]  ref_rd_color_mask, ref_wr_color_mask;
    logic         ref_rd_bc, ref_rd_cc, ref_rw_sb, ref_rw_hz, ref_unalign, ref_dual_ok;
    logic [15:0]  ref_bf16, ref_aux;
    logic         ref_d_busy, ref_d_done, ref_d_carry, ref_d_err;

    wire ref_bram_rd_valid = in_beat_valid && (feed_phase == 2'd2);
    wire ref_bram_wr_ready = !wrap_tdm_wr_valid;

    nearsram_zipsr_tdm2d_wrap #(
        .USE_WANG_HASH   (1'b0),
        .ADDR_W          (12),
        .ENABLE_COORD_TDM(1'b1)
    ) u_wrap (
        .clk(clk), .rst_n(rst_n),
        .req_valid(req_valid), .access_mode(access_mode), .skew_disable(skew_disable),
        .base_row(base_row), .base_col(base_col), .rd_tile_addr(rd_tile_addr),
        .wr_valid(wr_valid), .wr_base_row(wr_base_row), .wr_base_col(wr_base_col), .wr_tile_addr(wr_tile_addr),
        .tdm_rd_valid(in_beat_valid), .tdm_rd_ready(wrap_tdm_rd_ready), .tdm_rd_phase(feed_phase),
        .tdm_rd_data128(feed_data128), .tdm_rd_scale8(feed_scale8),
        .recompute_scale_mode(recompute_scale_mode), .ext_scale_override(ext_scale_override),
        .ext_new_m_scale_u32(ext_new_m_scale_u32), .ext_new_v_scale_u32(ext_new_v_scale_u32),
        .seed(seed), .step_id(step_id), .block_id(block_id), .lane_id(lane_id),
        .fp32_in(fp32_in), .mode_rtn(mode_rtn), .tie_away_from_zero(tie_away_from_zero),
        .dyn4_start(dyn4_start), .dyn4_x_num(dyn4_x_num), .dyn4_d_span(dyn4_d_span),
        .tdm_wr_ready(tdm_wr_ready), .tdm_wr_valid(wrap_tdm_wr_valid), .tdm_wr_phase(wrap_tdm_wr_phase),
        .tdm_wr_data128(wrap_tdm_wr_data128), .tdm_wr_scale8(wrap_tdm_wr_scale8),
        .bram_wr_beat_idx(wrap_bram_wr_beat_idx), .commit_valid(wrap_commit_valid),
        .committed_m_scale(wrap_committed_m_scale), .committed_v_scale(wrap_committed_v_scale),
        .coord_sel(coord_sel), .bank_coord_out(wrap_bank_coord_out),
        .rd_color_mask(wrap_rd_color_mask), .wr_color_mask(wrap_wr_color_mask),
        .rd_bank_conflict(wrap_rd_bc), .rd_channel_conflict(wrap_rd_cc),
        .rd_wr_same_bank_hit(wrap_rw_sb), .rw_same_addr_hazard(wrap_rw_hz),
        .tile4x4_unaligned(wrap_unalign), .checkerboard_dual_issue_ok(wrap_dual_ok),
        .bf16_sr_out(wrap_bf16), .rand16_aux_out(wrap_aux),
        .dyn4_busy(wrap_d_busy), .dyn4_done(wrap_d_done), .dyn4_carry_out(wrap_d_carry), .dyn4_err_div_zero(wrap_d_err)
    );

    nearsram_zipsr_hardip_top #(
        .USE_WANG_HASH(1'b0),
        .ADDR_W       (12)
    ) u_ref (
        .clk(clk), .rst_n(rst_n),
        .req_valid(req_valid), .access_mode(access_mode), .skew_disable(skew_disable),
        .base_row(base_row), .base_col(base_col), .rd_tile_addr(rd_tile_addr),
        .wr_valid(wr_valid), .wr_base_row(wr_base_row), .wr_base_col(wr_base_col), .wr_tile_addr(wr_tile_addr),
        .bram_rd_valid(ref_bram_rd_valid), .bram_rd_ready(ref_bram_rd_ready), .bram_rd_word392(active_word392),
        .recompute_scale_mode(recompute_scale_mode), .ext_scale_override(ext_scale_override),
        .ext_new_m_scale_u32(ext_new_m_scale_u32), .ext_new_v_scale_u32(ext_new_v_scale_u32),
        .seed(seed), .step_id(step_id), .block_id(block_id), .lane_id(lane_id),
        .fp32_in(fp32_in), .mode_rtn(mode_rtn), .tie_away_from_zero(tie_away_from_zero),
        .dyn4_start(dyn4_start), .dyn4_x_num(dyn4_x_num), .dyn4_d_span(dyn4_d_span),
        .bram_wr_ready(ref_bram_wr_ready), .bram_wr_valid(ref_bram_wr_valid),
        .bram_wr_word392(ref_bram_wr_word392), .bram_wr_beat_idx(ref_bram_wr_beat_idx),
        .commit_valid(ref_commit_valid), .committed_m_scale(ref_committed_m_scale), .committed_v_scale(ref_committed_v_scale),
        .rd_bank_y_flat(ref_rd_y), .rd_bank_x_flat(ref_rd_x), .rd_color_mask(ref_rd_color_mask),
        .wr_bank_y_flat(ref_wr_y), .wr_bank_x_flat(ref_wr_x), .wr_color_mask(ref_wr_color_mask),
        .rd_bank_conflict(ref_rd_bc), .rd_channel_conflict(ref_rd_cc),
        .rd_wr_same_bank_hit(ref_rw_sb), .rw_same_addr_hazard(ref_rw_hz),
        .tile4x4_unaligned(ref_unalign), .checkerboard_dual_issue_ok(ref_dual_ok),
        .bf16_sr_out(ref_bf16), .rand16_aux_out(ref_aux),
        .dyn4_busy(ref_d_busy), .dyn4_done(ref_d_done), .dyn4_carry_out(ref_d_carry), .dyn4_err_div_zero(ref_d_err)
    );

    logic         sb_active;
    logic [1:0]   sb_phase;
    logic [391:0] sb_word392;
    logic [2:0]   sb_beat_idx;
    logic         sb_is_beat7;
    logic [31:0]  sb_m_sc, sb_v_sc;
    logic         sb_commit_exp;
    logic [31:0]  sb_cm_exp, sb_cv_exp;
    logic         prev_wr_stall;
    logic [1:0]   prev_wr_phase;
    logic [127:0] prev_wr_data128;
    logic [7:0]   prev_wr_scale8;
    logic         saw_stall;
    logic         saw_mode0_p2;
    logic         saw_mode1_p2;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            feed_phase      <= 2'd0;
            hold_word392    <= 392'd0;
            sb_active       <= 1'b0;
            sb_phase        <= 2'd0;
            sb_word392      <= 392'd0;
            sb_beat_idx     <= 3'd0;
            sb_is_beat7     <= 1'b0;
            sb_m_sc         <= 32'd0;
            sb_v_sc         <= 32'd0;
            sb_commit_exp   <= 1'b0;
            sb_cm_exp       <= 32'd0;
            sb_cv_exp       <= 32'd0;
            prev_wr_stall   <= 1'b0;
            prev_wr_phase   <= 2'd0;
            prev_wr_data128 <= 128'd0;
            prev_wr_scale8  <= 8'd0;
            saw_stall       <= 1'b0;
            saw_mode0_p2    <= 1'b0;
            saw_mode1_p2    <= 1'b0;
        end else begin
            sb_commit_exp <= 1'b0;
            if (in_beat_valid && wrap_tdm_rd_ready) begin
                if (feed_phase == 2'd0) begin
                    hold_word392 <= in_word392_cand;
                    feed_phase   <= 2'd1;
                end else if (feed_phase == 2'd1) begin
                    feed_phase <= 2'd2;
                end else begin
                    feed_phase <= 2'd0;
                end
            end
            if (!sb_active) begin
                if (ref_bram_wr_valid) begin
                    sb_active   <= 1'b1;
                    sb_phase    <= 2'd0;
                    sb_word392  <= ref_bram_wr_word392;
                    sb_beat_idx <= ref_bram_wr_beat_idx;
                    sb_is_beat7 <= (ref_bram_wr_beat_idx == 3'd7);
                    sb_m_sc     <= ref_committed_m_scale;
                    sb_v_sc     <= ref_committed_v_scale;
                end
            end else if (tdm_wr_ready) begin
                if (sb_phase == 2'd2) begin
                    sb_active <= 1'b0;
                    sb_phase  <= 2'd0;
                    if (!recompute_scale_mode) saw_mode0_p2 <= 1'b1;
                    if (recompute_scale_mode)  saw_mode1_p2 <= 1'b1;
                    if (sb_is_beat7) begin
                        sb_commit_exp <= 1'b1;
                        sb_cm_exp     <= sb_m_sc;
                        sb_cv_exp     <= sb_v_sc;
                    end
                end else begin
                    sb_phase <= sb_phase + 2'd1;
                end
            end
            prev_wr_stall   <= wrap_tdm_wr_valid && !tdm_wr_ready;
            prev_wr_phase   <= wrap_tdm_wr_phase;
            prev_wr_data128 <= wrap_tdm_wr_data128;
            prev_wr_scale8  <= wrap_tdm_wr_scale8;
            if (wrap_tdm_wr_valid && !tdm_wr_ready) saw_stall <= 1'b1;
        end
    end

    logic [63:0] exp_coord_mux;
    always_comb begin
        case (coord_sel)
            2'd0:    exp_coord_mux = ref_rd_y;
            2'd1:    exp_coord_mux = ref_rd_x;
            2'd2:    exp_coord_mux = ref_wr_y;
            default: exp_coord_mux = ref_wr_x;
        endcase
    end

    always_ff @(posedge clk) begin
        if (rst_n) begin
            if (feed_phase == 2'd2) begin
                WrapReadyEquiv: assert(wrap_tdm_rd_ready == ref_bram_rd_ready);
            end else begin
                WrapReadyP01: assert(wrap_tdm_rd_ready == 1'b1);
            end
            WrapValidEquiv:   assert(wrap_tdm_wr_valid == sb_active);
            WrapCommitEquiv:  assert(wrap_commit_valid == sb_commit_exp);
            if (wrap_commit_valid) begin
                WrapCommitM: assert(wrap_committed_m_scale == sb_cm_exp);
                WrapCommitV: assert(wrap_committed_v_scale == sb_cv_exp);
            end
            if (wrap_tdm_wr_valid) begin
                WrapPhaseEquiv:   assert(wrap_tdm_wr_phase == sb_phase && sb_phase <= 2'd2);
                WrapBeatIdxEquiv: assert(wrap_bram_wr_beat_idx == sb_beat_idx);
                if (sb_phase == 2'd0)      WrapPayloadP0: assert(wrap_tdm_wr_data128 == sb_word392[127:0]);
                else if (sb_phase == 2'd1) WrapPayloadP1: assert(wrap_tdm_wr_data128 == sb_word392[255:128]);
                else begin
                    WrapPayloadP2:     assert(wrap_tdm_wr_data128 == sb_word392[383:256]);
                    WrapPayloadScale8: assert(wrap_tdm_wr_scale8 == sb_word392[391:384]);
                end
            end
            if (prev_wr_stall) begin
                WrapNoDropValid: assert(wrap_tdm_wr_valid);
                WrapNoDropPhase: assert(wrap_tdm_wr_phase == prev_wr_phase);
                WrapNoDropData:  assert(wrap_tdm_wr_data128 == prev_wr_data128);
                WrapNoDropScale: assert(wrap_tdm_wr_scale8 == prev_wr_scale8);
            end
            WrapCoordMuxEquiv: assert(wrap_bank_coord_out == exp_coord_mux);
            WrapBf16Equiv:     assert(wrap_bf16 == ref_bf16);
            CoverMode0Stalled: cover(saw_mode0_p2 && saw_stall);
            CoverMode1Stalled: cover(saw_mode1_p2 && saw_stall);
        end
    end
endmodule
