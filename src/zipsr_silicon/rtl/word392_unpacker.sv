// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// Exact 392-bit (49 B) ZipSR wide-word unpacker with full ready/valid backpressure
// and aligned registered out_beat_idx / out_scale_byte outputs (pure wiring, 0-DSP).

module word392_unpacker (
    input  logic          clk,
    input  logic          rst_n,
    // Combinational unpack port
    input  logic [391:0]  comb_word392,
    output logic [255:0]  comb_w_bf16,
    output logic [63:0]   comb_m4,
    output logic [63:0]   comb_v4,
    output logic [7:0]    comb_scale_byte,
    // Streaming 8-beat block-128 scale reassembly with ready/valid backpressure
    input  logic          in_valid,
    output logic          in_ready,
    input  logic [391:0]  in_word392,
    output logic          out_valid,
    input  logic          out_ready,
    output logic [255:0]  out_w_bf16,
    output logic [63:0]   out_m4,
    output logic [63:0]   out_v4,
    output logic [7:0]    out_scale_byte,
    output logic [2:0]    out_beat_idx,
    output logic          block_valid,
    output logic [31:0]   block_m_scale_u32,
    output logic [31:0]   block_v_scale_u32,
    output logic [2:0]    cur_beat_idx
);

    assign comb_w_bf16     = comb_word392[255:0];
    assign comb_m4         = comb_word392[319:256];
    assign comb_v4         = comb_word392[383:320];
    assign comb_scale_byte = comb_word392[391:384];

    logic [31:0] m_acc;
    logic [23:0] v_acc;
    logic [2:0]  beat_cnt;
    logic        accept_fire;

    assign in_ready     = (!out_valid) || out_ready;
    assign accept_fire  = in_valid && in_ready;
    assign cur_beat_idx = beat_cnt;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            beat_cnt          <= 3'd0;
            m_acc             <= 32'd0;
            v_acc             <= 24'd0;
            out_valid         <= 1'b0;
            out_w_bf16        <= 256'd0;
            out_m4            <= 64'd0;
            out_v4            <= 64'd0;
            out_scale_byte    <= 8'd0;
            out_beat_idx      <= 3'd0;
            block_valid       <= 1'b0;
            block_m_scale_u32 <= 32'd0;
            block_v_scale_u32 <= 32'd0;
        end else if (accept_fire) begin
            out_valid      <= 1'b1;
            out_w_bf16     <= in_word392[255:0];
            out_m4         <= in_word392[319:256];
            out_v4         <= in_word392[383:320];
            out_scale_byte <= in_word392[391:384];
            out_beat_idx   <= beat_cnt;
            block_valid    <= 1'b0;
            case (beat_cnt)
                3'd0: m_acc[7:0]   <= in_word392[391:384];
                3'd1: m_acc[15:8]  <= in_word392[391:384];
                3'd2: m_acc[23:16] <= in_word392[391:384];
                3'd3: m_acc[31:24] <= in_word392[391:384];
                3'd4: v_acc[7:0]   <= in_word392[391:384];
                3'd5: v_acc[15:8]  <= in_word392[391:384];
                3'd6: v_acc[23:16] <= in_word392[391:384];
                default: begin
                    block_m_scale_u32 <= m_acc;
                    block_v_scale_u32 <= {in_word392[391:384], v_acc[23:0]};
                    block_valid       <= 1'b1;
                end
            endcase
            beat_cnt <= (beat_cnt == 3'd7) ? 3'd0 : (beat_cnt + 3'd1);
        end else if (out_valid && out_ready) begin
            out_valid   <= 1'b0;
            block_valid <= 1'b0;
        end
    end

endmodule
