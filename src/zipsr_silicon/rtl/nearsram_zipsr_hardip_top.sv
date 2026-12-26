// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs (ZipSR-Silicon Authors)
// Integrated 0-DSP Near-SRAM Optimizer Hard-IP Slice Top:
// Combines:
//   - nearsram_checkerboard_ctrl (2D 16x16 1R1W XOR-checkerboard BRAM controller)
//   - word392_unpacker           (streaming 392-bit -> BF16/m4/v4 + block-128 scale reassembly)
//   - zipsr_sr_top               (retry-safe ARX PRNG + BF16 SR + 392-bit atomic beat packer)
//   - dyn4_sr_divfree            (0-DSP shift-add 4-bit stochastic quantization unit)
// Strictly 0 $mul / 0 $div / 0 $mod / 0 DSP48 / 0 MULT18X18 -> zero MAC/DSP contention.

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
    // Incoming 392-bit word read from BRAM
    input  logic                 bram_rd_valid,
    input  logic [391:0]         bram_rd_word392,
    // Retry-safe SR inputs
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
    output logic                 checkerboard_dual_issue_ok,
    // SR & Dyn4 observability
    output logic [15:0]          bf16_sr_out,
    output logic                 dyn4_busy,
    output logic                 dyn4_done,
    output logic                 dyn4_carry_out,
    output logic                 dyn4_err_div_zero
);

    /* verilator lint_off UNUSEDSIGNAL */
    logic        unpack_in_ready;
    logic        unpack_out_valid;
    logic [255:0] unpack_w_bf16;
    logic [63:0]  unpack_m4;
    logic [63:0]  unpack_v4;
    logic        unpack_block_valid;
    logic [31:0] unpack_m_scale_u32;
    logic [31:0] unpack_v_scale_u32;
    logic [2:0]  unpack_beat_idx;

    logic [15:0] rand16_bus;
    logic        pack_in_ready;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [3:0]  accepted_beats_unused;
    logic [2:0]  ctrl_beat_unused;
    logic        ctrl_commit_unused;
    logic [31:0] ctrl_beats_unused;
    logic [31:0] ctrl_conflicts_unused;

    // Update lane 0 of the 16-lane BF16 vector with the SR result; keep remaining lanes wired cleanly.
    logic [255:0] updated_w_bf16;
    assign updated_w_bf16 = {unpack_w_bf16[255:16], bf16_sr_out};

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
        /* verilator lint_off PINCONNECTEMPTY */
        .comb_w_bf16       (),
        .comb_m4           (),
        .comb_v4           (),
        .comb_scale_byte   (),
        /* verilator lint_on PINCONNECTEMPTY */
        .in_valid          (bram_rd_valid),
        .in_ready          (unpack_in_ready),
        .in_word392        (bram_rd_word392),
        .out_valid         (unpack_out_valid),
        .out_w_bf16        (unpack_w_bf16),
        .out_m4            (unpack_m4),
        .out_v4            (unpack_v4),
        .block_valid       (unpack_block_valid),
        .block_m_scale_u32 (unpack_m_scale_u32),
        .block_v_scale_u32 (unpack_v_scale_u32),
        .cur_beat_idx      (unpack_beat_idx)
    );

    zipsr_sr_top #(
        .USE_WANG_HASH(USE_WANG_HASH)
    ) u_sr_pack (
        .clk                (clk),
        .rst_n              (rst_n),
        .seed               (seed),
        .step_id            (step_id),
        .block_id           (block_id),
        .lane_id            (lane_id),
        .fp32_in            (fp32_in),
        .mode_rtn           (mode_rtn),
        .tie_away_from_zero (tie_away_from_zero),
        .rand16_out         (rand16_bus),
        .bf16_out           (bf16_sr_out),
        .in_valid           (unpack_out_valid),
        .in_ready           (pack_in_ready),
        .in_w_bf16          (updated_w_bf16),
        .in_m4              (unpack_m4),
        .in_v4              (unpack_v4),
        .in_m_scale_u32     (unpack_m_scale_u32),
        .in_v_scale_u32     (unpack_v_scale_u32),
        .out_valid          (bram_wr_valid),
        .out_ready          (bram_wr_ready),
        .out_word392        (bram_wr_word392),
        .out_beat_idx       (bram_wr_beat_idx),
        .commit_valid       (commit_valid),
        .committed_m_scale  (committed_m_scale),
        .committed_v_scale  (committed_v_scale),
        .accepted_beats     (accepted_beats_unused)
    );

    dyn4_sr_divfree u_dyn4 (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (dyn4_start),
        .x_num        (dyn4_x_num),
        .d_span       (dyn4_d_span),
        .rand16       (rand16_bus),
        .busy         (dyn4_busy),
        .done         (dyn4_done),
        .carry_out    (dyn4_carry_out),
        .err_div_zero (dyn4_err_div_zero)
    );

endmodule
