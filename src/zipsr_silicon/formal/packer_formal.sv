// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// SymbiYosys formal wrapper over golden rtl/word392_packer.sv (depth 20, all 8 beats checked).
module packer_formal (
    input logic          clk,
    input logic          in_valid,
    input logic [255:0]  in_w_bf16,
    input logic [63:0]   in_m4,
    input logic [63:0]   in_v4,
    input logic [31:0]   in_m_scale_u32,
    input logic [31:0]   in_v_scale_u32,
    input logic          out_ready
);
    logic rst_n;
    logic init_done = 1'b0;
    always_ff @(posedge clk) init_done <= 1'b1;
    assign rst_n = init_done;

    logic         in_ready, out_valid, commit_valid;
    logic [391:0] out_word392, comb_word392;
    logic [2:0]   out_beat_idx;
    logic [31:0]  committed_m_scale, committed_v_scale;
    logic [3:0]   accepted_beats;

    word392_packer dut (
        .clk                     (clk),
        .rst_n                   (rst_n),
        .in_valid                (in_valid),
        .in_ready                (in_ready),
        .in_w_bf16               (in_w_bf16),
        .in_m4                   (in_m4),
        .in_v4                   (in_v4),
        .in_m_scale_u32          (in_m_scale_u32),
        .in_v_scale_u32          (in_v_scale_u32),
        .in_scale_passthrough_en (1'b0),
        .in_scale_byte           (8'd0),
        .out_valid               (out_valid),
        .out_ready               (out_ready),
        .out_word392             (out_word392),
        .out_beat_idx            (out_beat_idx),
        .commit_valid            (commit_valid),
        .committed_m_scale       (committed_m_scale),
        .committed_v_scale       (committed_v_scale),
        .accepted_beats          (accepted_beats),
        .comb_beat_idx           (3'd0),
        .comb_w_bf16             (in_w_bf16),
        .comb_m4                 (in_m4),
        .comb_v4                 (in_v4),
        .comb_m_scale_u32        (in_m_scale_u32),
        .comb_v_scale_u32        (in_v_scale_u32),
        .comb_word392            (comb_word392)
    );

    function automatic logic [7:0] ref_scale_byte(
        input logic [2:0]  idx,
        input logic [31:0] m_sc,
        input logic [31:0] v_sc
    );
        case (idx)
            3'd0: ref_scale_byte = m_sc[7:0];
            3'd1: ref_scale_byte = m_sc[15:8];
            3'd2: ref_scale_byte = m_sc[23:16];
            3'd3: ref_scale_byte = m_sc[31:24];
            3'd4: ref_scale_byte = v_sc[7:0];
            3'd5: ref_scale_byte = v_sc[15:8];
            3'd6: ref_scale_byte = v_sc[23:16];
            default: ref_scale_byte = v_sc[31:24];
        endcase
    endfunction

    // Shadow scoreboard tracking exact beat payloads, occupancy, scales, and atomic commit across all 8 beats.
    logic [2:0]   sb_beat;
    logic [31:0]  sb_m, sb_v;
    logic         exp_valid;
    logic         prev_stall;
    logic [391:0] prev_word;
    logic [391:0] exp_out_word;
    logic [2:0]   exp_out_beat;
    logic [31:0]  exp_cm, exp_cv;
    logic         exp_commit;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sb_beat      <= 3'd0;
            sb_m         <= 32'd0;
            sb_v         <= 32'd0;
            exp_valid    <= 1'b0;
            prev_stall   <= 1'b0;
            prev_word    <= 392'd0;
            exp_out_word <= 392'd0;
            exp_out_beat <= 3'd0;
            exp_cm       <= 32'd0;
            exp_cv       <= 32'd0;
            exp_commit   <= 1'b0;
        end else begin
            // NoBeatDrop: while stalled, output word and out_valid stay stable.
            if (prev_stall) begin
                NoBeatDrop_valid: assert(out_valid);
                NoBeatDrop_word:  assert(out_word392 == prev_word);
            end
            // NoBeatDuplicate: output valid can never remain high after beat drain without a new accepted input.
            NoBeatDuplicate: assert(!(out_valid && !exp_valid));
            // AtomicBlockCommit: commit_valid matches exact beat-7 fire and beat-0 scales.
            AtomicBlockCommit_valid: assert(commit_valid == exp_commit);
            if (commit_valid) begin
                AtomicBlockCommit_m_scale: assert(committed_m_scale == exp_cm);
                AtomicBlockCommit_v_scale: assert(committed_v_scale == exp_cv);
                AtomicBlockCommit_beats:   assert(accepted_beats == 4'd8);
            end
            // ExactWord392 & ExactScaleAlignment on ALL 8 beats (0..7) of registered out_word392[391:0].
            if (out_valid) begin
                ExactBeatIdx:           assert(out_beat_idx == exp_out_beat);
                ExactWord392_w:         assert(out_word392[255:0]   == exp_out_word[255:0]);
                ExactWord392_m4_nibble: assert(out_word392[319:256] == exp_out_word[319:256]);
                ExactWord392_v4_nibble: assert(out_word392[383:320] == exp_out_word[383:320]);
                ExactScaleAlignment:    assert(out_word392[391:384] == exp_out_word[391:384]);
            end

            prev_stall <= out_valid && !out_ready;
            prev_word  <= out_word392;
            exp_commit <= 1'b0;

            if (in_valid && in_ready) begin
                exp_valid    <= 1'b1;
                exp_out_beat <= sb_beat;
                exp_out_word <= {
                    ref_scale_byte(
                        sb_beat,
                        (sb_beat == 3'd0) ? in_m_scale_u32 : sb_m,
                        (sb_beat == 3'd0) ? in_v_scale_u32 : sb_v
                    ),
                    in_v4,
                    in_m4,
                    in_w_bf16
                };
                if (sb_beat == 3'd0) begin
                    sb_m <= in_m_scale_u32;
                    sb_v <= in_v_scale_u32;
                end
                if (sb_beat == 3'd7) begin
                    sb_beat    <= 3'd0;
                    exp_commit <= 1'b1;
                    exp_cm     <= sb_m;
                    exp_cv     <= sb_v;
                end else begin
                    sb_beat <= sb_beat + 3'd1;
                end
            end else if (out_valid && out_ready) begin
                exp_valid <= 1'b0;
            end
        end
    end

    // Combinational nibble layout exact check (even -> lo, odd -> hi).
    always_comb begin
        CombWord392_w:     assert(comb_word392[255:0]   == in_w_bf16);
        CombWord392_m4_lo: assert(comb_word392[259:256] == in_m4[3:0]);
        CombWord392_m4_hi: assert(comb_word392[263:260] == in_m4[7:4]);
        CombWord392_scale: assert(comb_word392[391:384] == in_m_scale_u32[7:0]);
    end
endmodule
