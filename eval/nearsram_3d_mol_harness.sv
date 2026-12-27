// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// Original Apache-2.0 3D Memory-on-Logic (MoL) evaluation harness.
// Instantiates unmodified nearsram_zipsr_hardip_top on the Logic Tier and abstracts
// the upper SRAM Tier via eval_sram_macro_stub (4 x 128-bit slots covering the 392-bit
// wide word; bits [511:392] tied low). Zero external PDK/macro code is included.

module nearsram_3d_mol_harness #(
    parameter int unsigned NUM_SRAM_BANKS_INST = 4,
    parameter int unsigned ADDR_W              = 12,
    parameter int unsigned MACRO_ADDR_W        = 4
) (
    input  logic                 clk,
    input  logic                 rst_n,
    // Control & scheduling inputs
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
    // Handshake & scale controls
    input  logic                 bram_rd_valid,
    output logic                 bram_rd_ready,
    input  logic                 recompute_scale_mode,
    input  logic                 ext_scale_override,
    input  logic [31:0]          ext_new_m_scale_u32,
    input  logic [31:0]          ext_new_v_scale_u32,
    // SR & Dyn4 inputs
    input  logic [31:0]          seed,
    input  logic [31:0]          step_id,
    input  logic [23:0]          block_id,
    input  logic [7:0]           lane_id,
    input  logic [31:0]          fp32_in,
    input  logic                 mode_rtn,
    input  logic                 tie_away_from_zero,
    input  logic                 dyn4_start,
    input  logic [31:0]          dyn4_x_num,
    input  logic [31:0]          dyn4_d_span,
    input  logic                 bram_wr_ready,
    // Observability outputs
    output logic                 bram_wr_valid,
    output logic [2:0]           bram_wr_beat_idx,
    output logic                 commit_valid,
    output logic [31:0]          committed_m_scale,
    output logic [31:0]          committed_v_scale,
    output logic [15:0]          rd_color_mask,
    output logic [15:0]          wr_color_mask,
    output logic                 rd_bank_conflict,
    output logic                 rd_channel_conflict,
    output logic                 rd_wr_same_bank_hit,
    output logic                 rw_same_addr_hazard,
    output logic                 tile4x4_unaligned,
    output logic                 checkerboard_dual_issue_ok,
    output logic [15:0]          bf16_sr_out,
    output logic [15:0]          rand16_aux_out,
    output logic                 dyn4_busy,
    output logic                 dyn4_done,
    output logic                 dyn4_carry_out,
    output logic                 dyn4_err_div_zero,
    output logic [3:0]           sram_bank_tag_fold
);

    localparam int unsigned MACRO_W = 128;
    localparam int unsigned BUS_W   = NUM_SRAM_BANKS_INST * MACRO_W;

    logic [391:0]     logic_wr_word392;
    logic [391:0]     logic_rd_word392;
    logic [BUS_W-1:0] macro_wd_bus;
    logic [BUS_W-1:0] macro_rd_bus;

    logic [63:0] rd_bank_y_flat;
    logic [63:0] rd_bank_x_flat;
    logic [63:0] wr_bank_y_flat;
    logic [63:0] wr_bank_x_flat;

    // Pad 392-bit wide word to NUM_SRAM_BANKS_INST * 128 bits (zero-padded upper bits).
    assign macro_wd_bus     = {{(BUS_W - 392){1'b0}}, logic_wr_word392};
    assign logic_rd_word392 = macro_rd_bus[391:0];

    // Fold bank coordinate buses into bank-macro chip-enable/address pins across the tier interface.
    logic [3:0] rd_y_xor, rd_x_xor, wr_y_xor, wr_x_xor;
    assign rd_y_xor           = rd_bank_y_flat[3:0] ^ rd_bank_y_flat[35:32];
    assign rd_x_xor           = rd_bank_x_flat[3:0] ^ rd_bank_x_flat[35:32];
    assign wr_y_xor           = wr_bank_y_flat[3:0] ^ wr_bank_y_flat[35:32];
    assign wr_x_xor           = wr_bank_x_flat[3:0] ^ wr_bank_x_flat[35:32];
    assign sram_bank_tag_fold = rd_y_xor ^ rd_x_xor ^ wr_y_xor ^ wr_x_xor;

    wire [MACRO_ADDR_W-1:0] macro_addr = bram_wr_valid
        ? (wr_tile_addr[MACRO_ADDR_W-1:0] ^ wr_y_xor[MACRO_ADDR_W-1:0])
        : (rd_tile_addr[MACRO_ADDR_W-1:0] ^ rd_y_xor[MACRO_ADDR_W-1:0]);
    wire macro_ce = req_valid || bram_rd_valid || bram_wr_valid;
    wire macro_we = bram_wr_valid && bram_wr_ready;

    // Upper SRAM Tier: abstract behavioral / blackbox macro array
    genvar gi;
    generate
        for (gi = 0; gi < NUM_SRAM_BANKS_INST; gi = gi + 1) begin : gen_sram_tier
            eval_sram_macro_stub #(
                .ADDR_W(MACRO_ADDR_W),
                .WIDTH (MACRO_W)
            ) u_sram_slot (
                .clk    (clk),
                .ce_in  (macro_ce),
                .we_in  (macro_we),
                .addr_in(macro_addr),
                .wd_in  (macro_wd_bus[gi*MACRO_W +: MACRO_W]),
                .rd_out (macro_rd_bus[gi*MACRO_W +: MACRO_W])
            );
        end
    endgenerate

    // Lower Logic Tier: unmodified nearsram_zipsr_hardip_top
    nearsram_zipsr_hardip_top #(
        .USE_WANG_HASH(1'b0),
        .ADDR_W       (ADDR_W)
    ) u_logic_slice (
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
        .bram_rd_valid              (bram_rd_valid),
        .bram_rd_ready              (bram_rd_ready),
        .bram_rd_word392            (logic_rd_word392),
        .recompute_scale_mode       (recompute_scale_mode),
        .ext_scale_override         (ext_scale_override),
        .ext_new_m_scale_u32        (ext_new_m_scale_u32),
        .ext_new_v_scale_u32        (ext_new_v_scale_u32),
        .seed                       (seed),
        .step_id                    (step_id),
        .block_id                   (block_id),
        .lane_id                    (lane_id),
        .fp32_in                    (fp32_in),
        .mode_rtn                   (mode_rtn),
        .tie_away_from_zero         (tie_away_from_zero),
        .dyn4_start                 (dyn4_start),
        .dyn4_x_num                 (dyn4_x_num),
        .dyn4_d_span                (dyn4_d_span),
        .bram_wr_ready              (bram_wr_ready),
        .bram_wr_valid              (bram_wr_valid),
        .bram_wr_word392            (logic_wr_word392),
        .bram_wr_beat_idx           (bram_wr_beat_idx),
        .commit_valid               (commit_valid),
        .committed_m_scale          (committed_m_scale),
        .committed_v_scale          (committed_v_scale),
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
        .bf16_sr_out                (bf16_sr_out),
        .rand16_aux_out             (rand16_aux_out),
        .dyn4_busy                  (dyn4_busy),
        .dyn4_done                  (dyn4_done),
        .dyn4_carry_out             (dyn4_carry_out),
        .dyn4_err_div_zero          (dyn4_err_div_zero)
    );

    // Silence unused upper padding bits cleanly without lint waivers
    logic _unused_ok;
    assign _unused_ok = &{
        1'b0,
        macro_rd_bus[BUS_W-1:392],
        rd_bank_y_flat,
        rd_bank_x_flat,
        wr_bank_y_flat,
        wr_bank_x_flat
    };

endmodule
