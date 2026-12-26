// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// Integrated 0-DSP Near-SRAM Optimizer Hard-IP Slice Top:
// Synthesis scope: 16-lane 2D 16x16 checkerboard BRAM controller + single-channel 392-bit
// unpack/repack pipeline + 1-lane BF16 SR + 1x 16-cycle iterative Dyn4 SR slice.
// Excludes external 49.0 MiB 256-bank SRAM macro and host FP32 momentum EMA/rsqrt arithmetic.
//
// Dual lossless block-128 scale modes (zero Block-0 zeroing, zero +1-block causal lag):
//   - recompute_scale_mode = 0: in-place scale preservation (per-beat scale byte passthrough
//     with full end-to-end ready/valid backpressure to bram_rd_ready).
//   - recompute_scale_mode = 1: 8-beat block-128 staging FIFO holds beats 0..7 until beat 7
//     completes dual FP32 scale reassembly (or external override scales), then drains beats
//     0..7 into word392_packer while backpressuring bram_rd_ready with zero dropped beats.
//
// Strictly 0 $mul / 0 $div / 0 $mod / 0 DSP48 / 0 MULT18X18 -> 0.0% MAC/DSP contention.

module nearsram_zipsr_hardip_top #(
    parameter bit USE_WANG_HASH = 1'b0,
    parameter int unsigned ADDR_W = 12
) (
    input  logic                 clk,
    input  logic                 rst_n,
    // Checkerboard 16x16 BRAM control inputs
    input  logic                 req_valid,
    input  logic [1:0]           access_mode,
    input  logic                 skew_disable,
    input  logic [3:0]           base_row,
    input  logic [3:0]           base_col,
    input  logic [ADDR_W-1:0]    rd_tile_addr,
    input  logic                 wr_valid,
    input  logic [3:0]           wr_base_row,
    input  logic [3:0]           wr_base_col,
    input  logic [ADDR_W-1:0]    wr_tile_addr,
    // Incoming 392-bit word read from BRAM with backpressure handshake
    input  logic                 bram_rd_valid,
    output logic                 bram_rd_ready,
    input  logic [391:0]         bram_rd_word392,
    // Dual block-128 scale mode & optional recomputed scale override
    input  logic                 recompute_scale_mode,
    input  logic                 ext_scale_override,
    input  logic [31:0]          ext_new_m_scale_u32,
    input  logic [31:0]          ext_new_v_scale_u32,
    // Retry-safe SR inputs (registered 1 cycle on bram_rd handshake to align with unpacker)
    input  logic [31:0]          seed,
    input  logic [31:0]          step_id,
    input  logic [23:0]          block_id,
    input  logic [7:0]           lane_id,
    input  logic [31:0]          fp32_in,
    input  logic                 mode_rtn,
    input  logic                 tie_away_from_zero,
    // Dyn4 SR inputs
    input  logic                 dyn4_start,
    input  logic [31:0]          dyn4_x_num,
    input  logic [31:0]          dyn4_d_span,
    // Outgoing 392-bit word writeback handshake
    input  logic                 bram_wr_ready,
    output logic                 bram_wr_valid,
    output logic [391:0]         bram_wr_word392,
    output logic [2:0]           bram_wr_beat_idx,
    output logic                 commit_valid,
    output logic [31:0]          committed_m_scale,
    output logic [31:0]          committed_v_scale,
    // Checkerboard bank coordinates & conflict monitors
    output logic [63:0]          rd_bank_y_flat,
    output logic [63:0]          rd_bank_x_flat,
    output logic [15:0]          rd_color_mask,
    output logic [63:0]          wr_bank_y_flat,
    output logic [63:0]          wr_bank_x_flat,
    output logic [15:0]          wr_color_mask,
    output logic                 rd_bank_conflict,
    output logic                 rd_channel_conflict,
    output logic                 rd_wr_same_bank_hit,
    output logic                 rw_same_addr_hazard,
    output logic                 tile4x4_unaligned,
    output logic                 checkerboard_dual_issue_ok,
    // SR & Dyn4 observability
    output logic [15:0]          bf16_sr_out,
    output logic [15:0]          rand16_aux_out,
    output logic                 dyn4_busy,
    output logic                 dyn4_done,
    output logic                 dyn4_carry_out,
    output logic                 dyn4_err_div_zero
);

    // Unpacker wires
    logic         unpack_out_valid;
    logic         unpack_out_ready;
    logic [255:0] unpack_w_bf16;
    logic [63:0]  unpack_m4;
    logic [63:0]  unpack_v4;
    logic [7:0]   unpack_out_scale_byte;
    logic [2:0]   unpack_out_beat_idx;
    logic         unpack_block_valid;
    logic [31:0]  unpack_m_scale_u32;
    logic [31:0]  unpack_v_scale_u32;

    // 1-cycle registered SR metadata aligned with unpacker output stage
    logic [31:0]  sr_seed_q;
    logic [31:0]  sr_step_id_q;
    logic [23:0]  sr_block_id_q;
    logic [7:0]   sr_lane_id_q;
    logic [31:0]  sr_fp32_in_q;
    logic         sr_mode_rtn_q;
    logic         sr_tie_away_q;

    // 8-beat block-128 staging FIFO for recompute_scale_mode == 1
    logic [255:0] fifo_w [0:7];
    logic [63:0]  fifo_m4 [0:7];
    logic [63:0]  fifo_v4 [0:7];
    logic [31:0]  fifo_m_scale;
    logic [31:0]  fifo_v_scale;
    logic         fifo_draining;
    logic [2:0]   drain_idx;

    // Packer input mux wires
    logic         pack_in_valid;
    logic         pack_in_ready;
    logic [255:0] pack_in_w_bf16;
    logic [63:0]  pack_in_m4;
    logic [63:0]  pack_in_v4;
    logic [31:0]  pack_in_m_scale;
    logic [31:0]  pack_in_v_scale;
    logic         pack_in_pt_en;
    logic [7:0]   pack_in_sc_byte;

    // Explicitly named debug/telemetry sink wires
    logic [255:0] comb_w_unused;
    logic [63:0]  comb_m4_unused;
    logic [63:0]  comb_v4_unused;
    logic [7:0]   comb_sc_unused;
    logic [2:0]   unpack_cur_beat_unused;
    logic [15:0]  rand16_lo_unused;
    logic [15:0]  lane0_orig_unused;
    logic [3:0]   accepted_beats_unused;
    logic [2:0]   ctrl_beat_unused;
    logic         ctrl_commit_unused;
    logic [31:0]  ctrl_beats_unused;
    logic [31:0]  ctrl_conflicts_unused;

    // Replace lane 0 BF16 with the 1-cycle aligned SR output; preserve lanes 1..15.
    logic [255:0] updated_w_bf16;
    assign lane0_orig_unused = unpack_w_bf16[15:0];
    assign updated_w_bf16    = {unpack_w_bf16[255:16], bf16_sr_out};

    // Align SR inputs 1 cycle to match word392_unpacker registered beat output across stalls.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sr_seed_q     <= 32'd0;
            sr_step_id_q  <= 32'd0;
            sr_block_id_q <= 24'd0;
            sr_lane_id_q  <= 8'd0;
            sr_fp32_in_q  <= 32'd0;
            sr_mode_rtn_q <= 1'b0;
            sr_tie_away_q <= 1'b0;
        end else if (bram_rd_valid && bram_rd_ready) begin
            sr_seed_q     <= seed;
            sr_step_id_q  <= step_id;
            sr_block_id_q <= block_id;
            sr_lane_id_q  <= lane_id;
            sr_fp32_in_q  <= fp32_in;
            sr_mode_rtn_q <= mode_rtn;
            sr_tie_away_q <= tie_away_from_zero;
        end
    end

    // 8-beat block-128 FIFO FSM for Mode 1 (recompute_scale_mode == 1).
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int i = 0; i < 8; i = i + 1) begin
                fifo_w[i]  <= 256'd0;
                fifo_m4[i] <= 64'd0;
                fifo_v4[i] <= 64'd0;
            end
            fifo_m_scale  <= 32'd0;
            fifo_v_scale  <= 32'd0;
            fifo_draining <= 1'b0;
            drain_idx     <= 3'd0;
        end else if (recompute_scale_mode) begin
            if (!fifo_draining) begin
                if (unpack_out_valid) begin
                    fifo_w[unpack_out_beat_idx]  <= updated_w_bf16;
                    fifo_m4[unpack_out_beat_idx] <= unpack_m4;
                    fifo_v4[unpack_out_beat_idx] <= unpack_v4;
                    if (unpack_block_valid) begin
                        fifo_m_scale  <= ext_scale_override ? ext_new_m_scale_u32 : unpack_m_scale_u32;
                        fifo_v_scale  <= ext_scale_override ? ext_new_v_scale_u32 : unpack_v_scale_u32;
                        fifo_draining <= 1'b1;
                        drain_idx     <= 3'd0;
                    end
                end
            end else if (pack_in_ready) begin
                if (drain_idx == 3'd7) begin
                    fifo_draining <= 1'b0;
                    drain_idx     <= 3'd0;
                end else begin
                    drain_idx <= drain_idx + 3'd1;
                end
            end
        end else begin
            fifo_draining <= 1'b0;
            drain_idx     <= 3'd0;
        end
    end

    // Dual-mode handshake & datapath selection
    always_comb begin
        if (recompute_scale_mode) begin
            unpack_out_ready = !fifo_draining;
            pack_in_valid    = fifo_draining;
            pack_in_w_bf16   = fifo_w[drain_idx];
            pack_in_m4       = fifo_m4[drain_idx];
            pack_in_v4       = fifo_v4[drain_idx];
            pack_in_m_scale  = fifo_m_scale;
            pack_in_v_scale  = fifo_v_scale;
            pack_in_pt_en    = 1'b0;
            pack_in_sc_byte  = 8'd0;
        end else begin
            unpack_out_ready = pack_in_ready;
            pack_in_valid    = unpack_out_valid;
            pack_in_w_bf16   = updated_w_bf16;
            pack_in_m4       = unpack_m4;
            pack_in_v4       = unpack_v4;
            pack_in_m_scale  = unpack_m_scale_u32;
            pack_in_v_scale  = unpack_v_scale_u32;
            pack_in_pt_en    = 1'b1;
            pack_in_sc_byte  = unpack_out_scale_byte;
        end
    end

    nearsram_checkerboard_ctrl #(
        .ADDR_W(ADDR_W)
    ) u_cb_ctrl (
        .clk                        (clk),
        .rst_n                      (rst_n),
        .req_valid                  (req_valid),
        .access_mode                (access_mode),
        .skew_disable               (skew_disable),
        .base_row                   (base_row),
        .base_col                   (base_col),
        .rd_tile_addr               (rd_tile_addr),
        .wr_valid                   (wr_valid),
        .wr_base_row                (wr_base_row),
        .wr_base_col                (wr_base_col),
        .wr_tile_addr               (wr_tile_addr),
        .rd_bank_y_flat             (rd_bank_y_flat),
        .rd_bank_x_flat             (rd_bank_x_flat),
        .rd_color_mask              (rd_color_mask),
        .wr_bank_y_flat             (wr_bank_y_flat),
        .wr_bank_x_flat             (wr_bank_x_flat),
        .wr_color_mask              (wr_color_mask),
        .rd_bank_conflict           (rd_bank_conflict),
        .rd_channel_conflict        (rd_channel_conflict),
        .rd_wr_same_bank_hit        (rd_wr_same_bank_hit),
        .rw_same_addr_hazard        (rw_same_addr_hazard),
        .tile4x4_unaligned          (tile4x4_unaligned),
        .checkerboard_dual_issue_ok (checkerboard_dual_issue_ok),
        .stream_beat_idx            (ctrl_beat_unused),
        .stream_block_commit        (ctrl_commit_unused),
        .total_beats_issued         (ctrl_beats_unused),
        .total_conflicts_seen       (ctrl_conflicts_unused)
    );

    word392_unpacker u_unpack (
        .clk               (clk),
        .rst_n             (rst_n),
        .comb_word392      (bram_rd_word392),
        .comb_w_bf16       (comb_w_unused),
        .comb_m4           (comb_m4_unused),
        .comb_v4           (comb_v4_unused),
        .comb_scale_byte   (comb_sc_unused),
        .in_valid          (bram_rd_valid),
        .in_ready          (bram_rd_ready),
        .in_word392        (bram_rd_word392),
        .out_valid         (unpack_out_valid),
        .out_ready         (unpack_out_ready),
        .out_w_bf16        (unpack_w_bf16),
        .out_m4            (unpack_m4),
        .out_v4            (unpack_v4),
        .out_scale_byte    (unpack_out_scale_byte),
        .out_beat_idx      (unpack_out_beat_idx),
        .block_valid       (unpack_block_valid),
        .block_m_scale_u32 (unpack_m_scale_u32),
        .block_v_scale_u32 (unpack_v_scale_u32),
        .cur_beat_idx      (unpack_cur_beat_unused)
    );

    zipsr_sr_top #(
        .USE_WANG_HASH(USE_WANG_HASH)
    ) u_sr_pack (
        .clk                     (clk),
        .rst_n                   (rst_n),
        .seed                    (sr_seed_q),
        .step_id                 (sr_step_id_q),
        .block_id                (sr_block_id_q),
        .lane_id                 (sr_lane_id_q),
        .fp32_in                 (sr_fp32_in_q),
        .mode_rtn                (sr_mode_rtn_q),
        .tie_away_from_zero      (sr_tie_away_q),
        .rand16_out              (rand16_lo_unused),
        .rand16_aux_out          (rand16_aux_out),
        .bf16_out                (bf16_sr_out),
        .in_valid                (pack_in_valid),
        .in_ready                (pack_in_ready),
        .in_w_bf16               (pack_in_w_bf16),
        .in_m4                   (pack_in_m4),
        .in_v4                   (pack_in_v4),
        .in_m_scale_u32          (pack_in_m_scale),
        .in_v_scale_u32          (pack_in_v_scale),
        .in_scale_passthrough_en (pack_in_pt_en),
        .in_scale_byte           (pack_in_sc_byte),
        .out_valid               (bram_wr_valid),
        .out_ready               (bram_wr_ready),
        .out_word392             (bram_wr_word392),
        .out_beat_idx            (bram_wr_beat_idx),
        .commit_valid            (commit_valid),
        .committed_m_scale       (committed_m_scale),
        .committed_v_scale       (committed_v_scale),
        .accepted_beats          (accepted_beats_unused)
    );

    dyn4_sr_divfree u_dyn4 (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (dyn4_start),
        .x_num        (dyn4_x_num),
        .d_span       (dyn4_d_span),
        .rand16       (rand16_aux_out),
        .busy         (dyn4_busy),
        .done         (dyn4_done),
        .carry_out    (dyn4_carry_out),
        .err_div_zero (dyn4_err_div_zero)
    );

endmodule
