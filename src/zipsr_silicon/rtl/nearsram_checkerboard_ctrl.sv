// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// 2D 16x16 (256-bank) Checkerboard Dual-Port (1R1W) BRAM Address & Conflict Controller
// Pure 0-DSP / 0-mul / 0-div combinational XOR bank bijection + beat-framed RMW pipeline tracker.
//
// Scope boundary: monitors one 16-lane Read stream + one 16-lane Write stream across the 1R1W
// 256-bank array (concurrent two-read-stream White/Black GEMM + Optimizer partitioning is
// modeled separately in `zipsr_silicon.sim.checkerboard_bram`).
//
// Mathematical bijection for (r, c) in [0..15] x [0..15]:
//   bank_y(r, c) = r[3:0]
//   bank_x(r, c) = { (r[1:0] ^ c[3:2]), (c[1:0] ^ r[3:2]) }
//   color(r, c)  = r[0] ^ c[0]   (0 = White, 1 = Black checkerboard parity)
//
// Proven conflict-free (0 bank conflicts, 0 16-channel bank_x conflicts) across:
//   mode 0 (ROW):           16 words in same row r, c = 0..15
//   mode 1 (COL_TRANSPOSE): 16 words in same col c, r = 0..15
//   mode 2 (TILE_4X4):      4x4 2D tile aligned to 4-word boundaries (base_row[1:0]==0, base_col[1:0]==0)
//   mode 3 (STREAM_RMW):    16-lane 8-beat block-128 streaming 392-bit RMW (1R1W dual-port)

module nearsram_checkerboard_ctrl #(
    parameter int unsigned ADDR_W = 12
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 req_valid,
    input  logic [1:0]           access_mode,
    input  logic                 skew_disable,
    input  logic [3:0]           base_row,
    input  logic [3:0]           base_col,
    input  logic [ADDR_W-1:0]    rd_tile_addr,
    // Concurrent write-back port (1R1W dual-port BRAM write channel)
    input  logic                 wr_valid,
    input  logic [3:0]           wr_base_row,
    input  logic [3:0]           wr_base_col,
    input  logic [ADDR_W-1:0]    wr_tile_addr,
    // 16-lane mapped Read physical bank coordinates (flattened for Verilog/Yosys compatibility)
    output logic [63:0]          rd_bank_y_flat,
    output logic [63:0]          rd_bank_x_flat,
    output logic [15:0]          rd_color_mask,
    // 16-lane mapped Write physical bank coordinates
    output logic [63:0]          wr_bank_y_flat,
    output logic [63:0]          wr_bank_x_flat,
    output logic [15:0]          wr_color_mask,
    // Hardware conflict, alignment & hazard monitors (must stay 0 under valid aligned requests)
    output logic                 rd_bank_conflict,
    output logic                 rd_channel_conflict,
    output logic                 rd_wr_same_bank_hit,
    output logic                 rw_same_addr_hazard,
    output logic                 tile4x4_unaligned,
    output logic                 checkerboard_dual_issue_ok,
    // Registered block-128 8-beat streaming tracker
    output logic [2:0]           stream_beat_idx,
    output logic                 stream_block_commit,
    output logic [31:0]          total_beats_issued,
    output logic [31:0]          total_conflicts_seen
);

    localparam logic [1:0] MODE_ROW           = 2'd0;
    localparam logic [1:0] MODE_COL_TRANSPOSE = 2'd1;
    localparam logic [1:0] MODE_TILE_4X4      = 2'd2;
    localparam logic [1:0] MODE_STREAM_RMW    = 2'd3;

    logic [3:0] rd_r [0:15];
    logic [3:0] rd_c [0:15];
    logic [3:0] rd_by [0:15];
    logic [3:0] rd_bx [0:15];

    logic [3:0] wr_r [0:15];
    logic [3:0] wr_c [0:15];
    logic [3:0] wr_by [0:15];
    logic [3:0] wr_bx [0:15];

    genvar k;
    generate
        for (k = 0; k < 16; k = k + 1) begin : gen_lane_map
            localparam logic [3:0] LANE_IDX = k[3:0];

            always_comb begin
                case (access_mode)
                    MODE_ROW: begin
                        rd_r[k] = base_row;
                        rd_c[k] = base_col + LANE_IDX;
                    end
                    MODE_COL_TRANSPOSE: begin
                        rd_r[k] = base_row + LANE_IDX;
                        rd_c[k] = base_col;
                    end
                    MODE_TILE_4X4: begin
                        rd_r[k] = {base_row[3:2], LANE_IDX[3:2]};
                        rd_c[k] = {base_col[3:2], LANE_IDX[1:0]};
                    end
                    MODE_STREAM_RMW: begin
                        rd_r[k] = base_row;
                        rd_c[k] = base_col + LANE_IDX;
                    end
                endcase

                rd_by[k] = rd_r[k];
                if (skew_disable) begin
                    rd_bx[k] = rd_c[k];
                end else begin
                    rd_bx[k] = {(rd_r[k][1:0] ^ rd_c[k][3:2]), (rd_c[k][1:0] ^ rd_r[k][3:2])};
                end

                // Write port mirrors row-streaming 16-lane writeback coordinates
                wr_r[k]  = wr_base_row;
                wr_c[k]  = wr_base_col + LANE_IDX;
                wr_by[k] = wr_r[k];
                if (skew_disable) begin
                    wr_bx[k] = wr_c[k];
                end else begin
                    wr_bx[k] = {(wr_r[k][1:0] ^ wr_c[k][3:2]), (wr_c[k][1:0] ^ wr_r[k][3:2])};
                end
            end

            assign rd_bank_y_flat[4*k +: 4] = rd_by[k];
            assign rd_bank_x_flat[4*k +: 4] = rd_bx[k];
            assign rd_color_mask[k]         = rd_r[k][0] ^ rd_c[k][0];

            assign wr_bank_y_flat[4*k +: 4] = wr_by[k];
            assign wr_bank_x_flat[4*k +: 4] = wr_bx[k];
            assign wr_color_mask[k]         = wr_r[k][0] ^ wr_c[k][0];
        end
    endgenerate

    // Pairwise conflict detection across the 16 concurrent read lanes and R/W same-address hazard check.
    logic bank_hit;
    logic chan_hit;
    logic rw_haz;
    logic rd_wr_same_bank;

    always_comb begin
        bank_hit        = 1'b0;
        chan_hit        = 1'b0;
        rw_haz          = 1'b0;
        rd_wr_same_bank = 1'b0;

        for (int i = 0; i < 16; i = i + 1) begin
            for (int j = i + 1; j < 16; j = j + 1) begin
                if (rd_bx[i] == rd_bx[j]) begin
                    chan_hit = 1'b1;
                end
                if ((rd_by[i] == rd_by[j]) && (rd_bx[i] == rd_bx[j])) begin
                    bank_hit = 1'b1;
                end
            end
        end

        for (int i = 0; i < 16; i = i + 1) begin
            for (int j = 0; j < 16; j = j + 1) begin
                if ((rd_by[i] == wr_by[j]) && (rd_bx[i] == wr_bx[j])) begin
                    rd_wr_same_bank = 1'b1;
                    if (rd_tile_addr == wr_tile_addr) begin
                        rw_haz = 1'b1;
                    end
                end
            end
        end

        rd_bank_conflict           = req_valid && bank_hit;
        rd_channel_conflict        = req_valid && chan_hit;
        rd_wr_same_bank_hit        = req_valid && wr_valid && rd_wr_same_bank;
        rw_same_addr_hazard        = req_valid && wr_valid && rw_haz;
        tile4x4_unaligned          = req_valid && (access_mode == MODE_TILE_4X4)
                                     && ((base_row[1:0] != 2'b00) || (base_col[1:0] != 2'b00));
        // True when concurrent 1R + 1W have zero bank/channel conflicts, zero R/W hazard, and aligned 4x4 coords
        checkerboard_dual_issue_ok = (!rd_bank_conflict) && (!rd_channel_conflict)
                                     && (!rw_same_addr_hazard) && (!tile4x4_unaligned);
    end

    // Registered 8-beat block-128 commit & conflict telemetry counters
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            stream_beat_idx      <= 3'd0;
            stream_block_commit  <= 1'b0;
            total_beats_issued   <= 32'd0;
            total_conflicts_seen <= 32'd0;
        end else begin
            stream_block_commit <= 1'b0;
            if (req_valid) begin
                total_beats_issued <= total_beats_issued + 32'd1;
                if (rd_bank_conflict || rd_channel_conflict || rw_same_addr_hazard || tile4x4_unaligned) begin
                    total_conflicts_seen <= total_conflicts_seen + 32'd1;
                end
                if (stream_beat_idx == 3'd7) begin
                    stream_beat_idx     <= 3'd0;
                    stream_block_commit <= 1'b1;
                end else begin
                    stream_beat_idx <= stream_beat_idx + 3'd1;
                end
            end
        end
    end

endmodule
