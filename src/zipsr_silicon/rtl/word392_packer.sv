// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// Exact 392-bit (49 B) ZipSR wide-word packer with beat-framed atomic block-128 commit.
// Layout for 16 parameters per beat (8 beats = 392 B block-128; 64 beats = 3136 B 32x32 tile):
//   bits [  0:255] (32 B): 16 raw BF16 weights (little-endian uint16 lanes)
//   bits [256:319] ( 8 B): 16 m4 nibbles (lo-even / hi-odd)
//   bits [320:383] ( 8 B): 16 v4 nibbles (lo-even / hi-odd)
//   bits [384:391] ( 1 B): amortized dual FP32 scale byte (words 0..3 m_scale, 4..7 v_scale)

module word392_packer (
    input  logic          clk,
    input  logic          rst_n,
    // Valid/ready streaming beat input
    input  logic          in_valid,
    output logic          in_ready,
    input  logic [255:0]  in_w_bf16,
    input  logic [63:0]   in_m4,
    input  logic [63:0]   in_v4,
    input  logic [31:0]   in_m_scale_u32,
    input  logic [31:0]   in_v_scale_u32,
    // Optional in-place per-beat scale byte passthrough (preserves original scales without 8-beat delay)
    input  logic          in_scale_passthrough_en,
    input  logic [7:0]    in_scale_byte,
    // Ready/valid beat output
    output logic          out_valid,
    input  logic          out_ready,
    output logic [391:0]  out_word392,
    output logic [2:0]    out_beat_idx,
    // Atomic block-128 commit pulse (asserted strictly when beat 7 is accepted)
    output logic          commit_valid,
    output logic [31:0]   committed_m_scale,
    output logic [31:0]   committed_v_scale,
    output logic [3:0]    accepted_beats,
    // Pure combinational helper port for single-word co-simulation
    input  logic [2:0]    comb_beat_idx,
    input  logic [255:0]  comb_w_bf16,
    input  logic [63:0]   comb_m4,
    input  logic [63:0]   comb_v4,
    input  logic [31:0]   comb_m_scale_u32,
    input  logic [31:0]   comb_v_scale_u32,
    output logic [391:0]  comb_word392
);

    function automatic logic [7:0] pick_scale_byte(
        input logic [2:0]  idx,
        input logic [31:0] m_sc,
        input logic [31:0] v_sc
    );
        case (idx)
            3'd0: pick_scale_byte = m_sc[7:0];
            3'd1: pick_scale_byte = m_sc[15:8];
            3'd2: pick_scale_byte = m_sc[23:16];
            3'd3: pick_scale_byte = m_sc[31:24];
            3'd4: pick_scale_byte = v_sc[7:0];
            3'd5: pick_scale_byte = v_sc[15:8];
            3'd6: pick_scale_byte = v_sc[23:16];
            default: pick_scale_byte = v_sc[31:24];
        endcase
    endfunction

    // Shared lo-even / hi-odd nibble packing helper used on BOTH registered and combinational paths.
    function automatic logic [63:0] pack_nibbles64(input logic [63:0] nibs);
        logic [63:0] out_nibs;
        int j;
        for (j = 0; j < 8; j = j + 1) begin
            out_nibs[8*j +: 4]     = nibs[8*j +: 4];       // even lane -> low nibble
            out_nibs[8*j + 4 +: 4] = nibs[8*j + 4 +: 4];   // odd lane  -> high nibble
        end
        pack_nibbles64 = out_nibs;
    endfunction

    logic [63:0] comb_m_packed;
    logic [63:0] comb_v_packed;
    logic [63:0] stream_m_packed;
    logic [63:0] stream_v_packed;

    assign comb_m_packed   = pack_nibbles64(comb_m4);
    assign comb_v_packed   = pack_nibbles64(comb_v4);
    assign stream_m_packed = pack_nibbles64(in_m4);
    assign stream_v_packed = pack_nibbles64(in_v4);

    assign comb_word392 = {
        pick_scale_byte(comb_beat_idx, comb_m_scale_u32, comb_v_scale_u32),
        comb_v_packed,
        comb_m_packed,
        comb_w_bf16
    };

    // Registered ready/valid 8-beat block-128 staging & atomic commit.
    logic [2:0]   beat_cnt;
    logic [31:0]  staged_m_scale;
    logic [31:0]  staged_v_scale;
    logic         accept_fire;
    logic [7:0]   stream_scale_byte;
    logic [31:0]  eff_m_sc;
    logic [31:0]  eff_v_sc;

    assign in_ready          = (!out_valid) || out_ready;
    assign accept_fire       = in_valid && in_ready;
    assign eff_m_sc          = (beat_cnt == 3'd0) ? in_m_scale_u32 : staged_m_scale;
    assign eff_v_sc          = (beat_cnt == 3'd0) ? in_v_scale_u32 : staged_v_scale;
    assign stream_scale_byte = in_scale_passthrough_en
        ? in_scale_byte
        : pick_scale_byte(beat_cnt, eff_m_sc, eff_v_sc);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_valid         <= 1'b0;
            out_word392       <= 392'd0;
            out_beat_idx      <= 3'd0;
            beat_cnt          <= 3'd0;
            staged_m_scale    <= 32'd0;
            staged_v_scale    <= 32'd0;
            commit_valid      <= 1'b0;
            committed_m_scale <= 32'd0;
            committed_v_scale <= 32'd0;
            accepted_beats    <= 4'd0;
        end else begin
            commit_valid <= 1'b0;
            if (accept_fire) begin
                out_valid    <= 1'b1;
                out_word392  <= {stream_scale_byte, stream_v_packed, stream_m_packed, in_w_bf16};
                out_beat_idx <= beat_cnt;
                if (beat_cnt == 3'd0) begin
                    accepted_beats <= 4'd1;
                end else begin
                    accepted_beats <= accepted_beats + 4'd1;
                end
                if (in_scale_passthrough_en) begin
                    case (beat_cnt)
                        3'd0: staged_m_scale[7:0]   <= in_scale_byte;
                        3'd1: staged_m_scale[15:8]  <= in_scale_byte;
                        3'd2: staged_m_scale[23:16] <= in_scale_byte;
                        3'd3: staged_m_scale[31:24] <= in_scale_byte;
                        3'd4: staged_v_scale[7:0]   <= in_scale_byte;
                        3'd5: staged_v_scale[15:8]  <= in_scale_byte;
                        3'd6: staged_v_scale[23:16] <= in_scale_byte;
                        default: begin
                            staged_v_scale[31:24] <= in_scale_byte;
                            committed_m_scale     <= staged_m_scale;
                            committed_v_scale     <= {in_scale_byte, staged_v_scale[23:0]};
                            commit_valid          <= 1'b1;
                        end
                    endcase
                end else begin
                    if (beat_cnt == 3'd0) begin
                        staged_m_scale <= in_m_scale_u32;
                        staged_v_scale <= in_v_scale_u32;
                    end
                    if (beat_cnt == 3'd7) begin
                        commit_valid      <= 1'b1;
                        committed_m_scale <= eff_m_sc;
                        committed_v_scale <= eff_v_sc;
                    end
                end
                if (beat_cnt == 3'd7) begin
                    beat_cnt <= 3'd0;
                end else begin
                    beat_cnt <= beat_cnt + 3'd1;
                end
            end else if (out_valid && out_ready) begin
                out_valid <= 1'b0;
            end
        end
    end

endmodule
