// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// Optional 2D Time-Division Multiplexed (TDM) wrapper over nearsram_zipsr_hardip_top.
// Compresses the 1,494-pin hard-IP top to 796 pins (-46.7%, ENABLE_COORD_TDM=1 default)
// without modifying nearsram_zipsr_hardip_top.sv or truncating word392[391:384]:
//   - Ingress: 3 beats of 128-bit payload plus lossless 8-bit scale byte on phase 2.
//   - Egress:  3 beats of 128-bit payload plus lossless 8-bit scale byte on phase 2.
//   - Coord:   4:1 mux of {rd_y, rd_x, wr_y, wr_x} into 64 bits + 2-bit coord_sel.
//   - When ENABLE_COORD_TDM=0: 256-bit bank_coord_out (986 data pins + 2-bit coord_sel).
//
// Trade-off: adds ~712 FFs (pure registers, strictly 0 $mul / 0 $div / 0 DSP) and scales
// per-word I/O throughput by 1/3 (3 beats per 392-bit wide word).

module nearsram_zipsr_tdm2d_wrap #(
    parameter bit          USE_WANG_HASH    = 1'b0,
    parameter int unsigned ADDR_W           = 12,
    parameter bit          ENABLE_COORD_TDM = 1'b1,
    localparam int unsigned COORD_OUT_W     = ENABLE_COORD_TDM ? 64 : 256
) (
    input  logic                    clk,
    input  logic                    rst_n,
    // Checkerboard 16x16 BRAM control inputs
    input  logic                    req_valid,
    input  logic [1:0]              access_mode,
    input  logic                    skew_disable,
    input  logic [3:0]              base_row,
    input  logic [3:0]              base_col,
    input  logic [ADDR_W-1:0]       rd_tile_addr,
    input  logic                    wr_valid,
    input  logic [3:0]              wr_base_row,
    input  logic [3:0]              wr_base_col,
    input  logic [ADDR_W-1:0]       wr_tile_addr,
    // TDM 3-beat ingress (word392[391:384] carried losslessly on tdm_rd_scale8 at phase 2)
    input  logic                    tdm_rd_valid,
    output logic                    tdm_rd_ready,
    input  logic [1:0]              tdm_rd_phase,
    input  logic [127:0]            tdm_rd_data128,
    input  logic [7:0]              tdm_rd_scale8,
    // Dual block-128 scale mode & optional recomputed scale override
    input  logic                    recompute_scale_mode,
    input  logic                    ext_scale_override,
    input  logic [31:0]             ext_new_m_scale_u32,
    input  logic [31:0]             ext_new_v_scale_u32,
    // Retry-safe SR inputs (aligned by core on phase-2 handshake)
    input  logic [31:0]             seed,
    input  logic [31:0]             step_id,
    input  logic [23:0]             block_id,
    input  logic [7:0]              lane_id,
    input  logic [31:0]             fp32_in,
    input  logic                    mode_rtn,
    input  logic                    tie_away_from_zero,
    // Dyn4 SR inputs
    input  logic                    dyn4_start,
    input  logic [31:0]             dyn4_x_num,
    input  logic [31:0]             dyn4_d_span,
    // TDM 3-beat egress (word392[391:384] driven losslessly on tdm_wr_scale8 at phase 2)
    input  logic                    tdm_wr_ready,
    output logic                    tdm_wr_valid,
    output logic [1:0]              tdm_wr_phase,
    output logic [127:0]            tdm_wr_data128,
    output logic [7:0]              tdm_wr_scale8,
    output logic [2:0]              bram_wr_beat_idx,
    output logic                    commit_valid,
    output logic [31:0]             committed_m_scale,
    output logic [31:0]             committed_v_scale,
    // Multiplexed (or full) checkerboard bank coordinates & conflict monitors
    input  logic [1:0]              coord_sel,
    output logic [COORD_OUT_W-1:0]  bank_coord_out,
    output logic [15:0]             rd_color_mask,
    output logic [15:0]             wr_color_mask,
    output logic                    rd_bank_conflict,
    output logic                    rd_channel_conflict,
    output logic                    rd_wr_same_bank_hit,
    output logic                    rw_same_addr_hazard,
    output logic                    tile4x4_unaligned,
    output logic                    checkerboard_dual_issue_ok,
    // SR & Dyn4 observability
    output logic [15:0]             bf16_sr_out,
    output logic [15:0]             rand16_aux_out,
    output logic                    dyn4_busy,
    output logic                    dyn4_done,
    output logic                    dyn4_carry_out,
    output logic                    dyn4_err_div_zero
);

    // Core interconnect wires
    logic         core_bram_rd_valid;
    logic         core_bram_rd_ready;
    logic [391:0] core_bram_rd_word392;
    logic         core_bram_wr_ready;
    logic         core_bram_wr_valid;
    logic [391:0] core_bram_wr_word392;
    logic [2:0]   core_bram_wr_beat_idx;
    logic         core_commit_valid_unused;
    logic [31:0]  core_committed_m_scale;
    logic [31:0]  core_committed_v_scale;
    logic [63:0]  rd_bank_y_core;
    logic [63:0]  rd_bank_x_core;
    logic [63:0]  wr_bank_y_core;
    logic [63:0]  wr_bank_x_core;

    // ------------------------------------------------------------------
    // Ingress 3-beat assembler (256-bit buffer + 2-bit phase counter)
    // ------------------------------------------------------------------
    logic [255:0] rx_buf;
    logic [1:0]   rx_phase;

    assign tdm_rd_ready         = (rx_phase == 2'd2) ? core_bram_rd_ready : 1'b1;
    assign core_bram_rd_valid   = tdm_rd_valid && (rx_phase == 2'd2) && (tdm_rd_phase == 2'd2);
    assign core_bram_rd_word392 = {tdm_rd_scale8, tdm_rd_data128, rx_buf};

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rx_buf   <= 256'd0;
            rx_phase <= 2'd0;
        end else if (tdm_rd_valid && tdm_rd_ready) begin
            if (tdm_rd_phase == 2'd0) begin
                rx_buf[127:0] <= tdm_rd_data128;
            end else if (tdm_rd_phase == 2'd1) begin
                rx_buf[255:128] <= tdm_rd_data128;
            end
            if (rx_phase == 2'd2) begin
                rx_phase <= 2'd0;
            end else begin
                rx_phase <= rx_phase + 2'd1;
            end
        end
    end

    // ------------------------------------------------------------------
    // Egress 3-beat serializer (392-bit hold register + commit alignment)
    // ------------------------------------------------------------------
    logic         tx_active;
    logic [1:0]   tx_phase;
    logic [391:0] tx_word392;
    logic [2:0]   tx_beat_idx;
    logic         tx_is_beat7;
    logic [31:0]  tx_m_scale;
    logic [31:0]  tx_v_scale;
    logic         commit_valid_q;
    logic [31:0]  committed_m_scale_q;
    logic [31:0]  committed_v_scale_q;

    assign core_bram_wr_ready = !tx_active;
    assign tdm_wr_valid       = tx_active;
    assign tdm_wr_phase       = tx_phase;
    assign bram_wr_beat_idx   = tx_beat_idx;
    assign commit_valid       = commit_valid_q;
    assign committed_m_scale  = committed_m_scale_q;
    assign committed_v_scale  = committed_v_scale_q;

    always_comb begin
        case (tx_phase)
            2'd0: begin
                tdm_wr_data128 = tx_word392[127:0];
                tdm_wr_scale8  = 8'd0;
            end
            2'd1: begin
                tdm_wr_data128 = tx_word392[255:128];
                tdm_wr_scale8  = 8'd0;
            end
            default: begin
                tdm_wr_data128 = tx_word392[383:256];
                tdm_wr_scale8  = tx_word392[391:384];
            end
        endcase
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            tx_active           <= 1'b0;
            tx_phase            <= 2'd0;
            tx_word392          <= 392'd0;
            tx_beat_idx         <= 3'd0;
            tx_is_beat7         <= 1'b0;
            tx_m_scale          <= 32'd0;
            tx_v_scale          <= 32'd0;
            commit_valid_q      <= 1'b0;
            committed_m_scale_q <= 32'd0;
            committed_v_scale_q <= 32'd0;
        end else begin
            commit_valid_q <= 1'b0;
            if (!tx_active) begin
                if (core_bram_wr_valid) begin
                    tx_word392  <= core_bram_wr_word392;
                    tx_beat_idx <= core_bram_wr_beat_idx;
                    tx_is_beat7 <= (core_bram_wr_beat_idx == 3'd7);
                    tx_m_scale  <= core_committed_m_scale;
                    tx_v_scale  <= core_committed_v_scale;
                    tx_active   <= 1'b1;
                    tx_phase    <= 2'd0;
                end
            end else if (tdm_wr_ready) begin
                if (tx_phase == 2'd2) begin
                    tx_active <= 1'b0;
                    tx_phase  <= 2'd0;
                    if (tx_is_beat7) begin
                        commit_valid_q      <= 1'b1;
                        committed_m_scale_q <= tx_m_scale;
                        committed_v_scale_q <= tx_v_scale;
                    end
                end else begin
                    tx_phase <= tx_phase + 2'd1;
                end
            end
        end
    end

    // ------------------------------------------------------------------
    // Coordinate TDM mux (ENABLE_COORD_TDM=1 -> 64-bit; 0 -> full 256-bit)
    // ------------------------------------------------------------------
    generate
        if (ENABLE_COORD_TDM) begin : gen_coord_tdm
            always_comb begin
                case (coord_sel)
                    2'd0:    bank_coord_out = rd_bank_y_core;
                    2'd1:    bank_coord_out = rd_bank_x_core;
                    2'd2:    bank_coord_out = wr_bank_y_core;
                    default: bank_coord_out = wr_bank_x_core;
                endcase
            end
        end else begin : gen_coord_full
            logic coord_sel_unused;
            assign coord_sel_unused = &{1'b0, coord_sel};
            assign bank_coord_out   = {
                wr_bank_x_core,
                wr_bank_y_core,
                rd_bank_x_core,
                rd_bank_y_core
            };
        end
    endgenerate

    // Unmodified core hard-IP instance
    nearsram_zipsr_hardip_top #(
        .USE_WANG_HASH(USE_WANG_HASH),
        .ADDR_W       (ADDR_W)
    ) u_core (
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
        .bram_rd_valid              (core_bram_rd_valid),
        .bram_rd_ready              (core_bram_rd_ready),
        .bram_rd_word392            (core_bram_rd_word392),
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
        .bram_wr_ready              (core_bram_wr_ready),
        .bram_wr_valid              (core_bram_wr_valid),
        .bram_wr_word392            (core_bram_wr_word392),
        .bram_wr_beat_idx           (core_bram_wr_beat_idx),
        .commit_valid               (core_commit_valid_unused),
        .committed_m_scale          (core_committed_m_scale),
        .committed_v_scale          (core_committed_v_scale),
        .rd_bank_y_flat             (rd_bank_y_core),
        .rd_bank_x_flat             (rd_bank_x_core),
        .rd_color_mask              (rd_color_mask),
        .wr_bank_y_flat             (wr_bank_y_core),
        .wr_bank_x_flat             (wr_bank_x_core),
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

    // Silence unused telemetry sink cleanly without lint waivers
    logic _unused_ok;
    assign _unused_ok = &{1'b0, core_commit_valid_unused};

endmodule
