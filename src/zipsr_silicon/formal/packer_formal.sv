// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs (ZipSR-Silicon Authors)
// SymbiYosys formal wrapper over golden rtl/word392_packer.sv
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
        .clk               (clk),
        .rst_n             (rst_n),
        .in_valid          (in_valid),
        .in_ready          (in_ready),
        .in_w_bf16         (in_w_bf16),
        .in_m4             (in_m4),
        .in_v4             (in_v4),
        .in_m_scale_u32    (in_m_scale_u32),
        .in_v_scale_u32    (in_v_scale_u32),
        .out_valid         (out_valid),
        .out_ready         (out_ready),
        .out_word392       (out_word392),
        .out_beat_idx      (out_beat_idx),
        .commit_valid      (commit_valid),
        .committed_m_scale (committed_m_scale),
        .committed_v_scale (committed_v_scale),
        .accepted_beats    (accepted_beats),
        .comb_beat_idx     (3'd0),
        .comb_w_bf16       (in_w_bf16),
        .comb_m4           (in_m4),
        .comb_v4           (in_v4),
        .comb_m_scale_u32  (in_m_scale_u32),
        .comb_v_scale_u32  (in_v_scale_u32),
        .comb_word392      (comb_word392)
    );

    // Shadow scoreboard tracking exact beat count, scales, and atomic commit.
    logic [2:0]  sb_beat;
    logic [31:0] sb_m, sb_v;
    logic [7:0]  sb_in_cnt, sb_out_cnt;
    logic        prev_stall;
    logic [391:0] prev_word;
    logic [31:0] exp_cm, exp_cv;
    logic        exp_commit;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sb_beat    <= 3'd0;
            sb_m       <= 32'd0;
            sb_v       <= 32'd0;
            sb_in_cnt  <= 8'd0;
            sb_out_cnt <= 8'd0;
            prev_stall <= 1'b0;
            prev_word  <= 392'd0;
            exp_cm     <= 32'd0;
            exp_cv     <= 32'd0;
            exp_commit <= 1'b0;
        end else begin
            // NoBeatDrop: while stalled, output word and out_valid stay stable.
            if (prev_stall) begin
                assert(out_valid);
                assert(out_word392 == prev_word);
            end
            // AtomicBlockCommit: commit_valid matches exact beat-7 fire and beat-0 scales.
            assert(commit_valid == exp_commit);
            if (commit_valid) begin
                assert(committed_m_scale == exp_cm);
                assert(committed_v_scale == exp_cv);
                assert(accepted_beats == 4'd8);
            end
            // ExactScaleAlignment on beat 0 output.
            if (out_valid && out_beat_idx == 3'd0) begin
                assert(out_word392[391:384] == sb_m[7:0]);
            end
            // NoBeatDuplicate: total outputs emitted never exceed accepted inputs.
            assert(sb_out_cnt <= sb_in_cnt);

            prev_stall <= out_valid && !out_ready;
            prev_word  <= out_word392;
            exp_commit <= 1'b0;

            if (out_valid && out_ready) begin
                sb_out_cnt <= sb_out_cnt + 8'd1;
            end
            if (in_valid && in_ready) begin
                sb_in_cnt <= sb_in_cnt + 8'd1;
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
            end
        end
    end

    // Combinational nibble layout exact check (even -> lo, odd -> hi).
    always_comb begin
        assert(comb_word392[255:0]   == in_w_bf16);
        assert(comb_word392[259:256] == in_m4[3:0]);
        assert(comb_word392[263:260] == in_m4[7:4]);
        assert(comb_word392[391:384] == in_m_scale_u32[7:0]);
    end
endmodule
