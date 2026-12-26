// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// 0-DSP, 0-div FP32 -> BF16 stochastic rounding (strict `rem16 > rand16`) and RTN unit.
// Matches zipsr_silicon.core reference contracts bit-for-bit:
//   - NaN (exp=0xFF, mant!=0): preserve sign + quiet bit (`top16 | 0x0040`), never -NaN -> -Inf
//   - Inf (exp=0xFF, mant==0): preserve exact `top16` (0x7F80 / 0xFF80)
//   - Zero (exp=0, mant==0):   preserve exact sign (0x0000 / 0x8000)
//   - Subnormal (exp=0, mant!=0): NEVER flushed silently; carry unbiasedly into +/-0x0001
//   - Max finite normal (0x7F7F / 0xFF7F) with carry=1 overflows to +/-Inf (0x7F80 / 0xFF80)
//     per IEEE-754 rounding semantics (magnitude clamped at 0x7F80, never wraps into NaN).
//   - RTN tie mode: tie_away_from_zero=0 -> ties_to_even, 1 -> ties_away_from_zero

module bf16_sr_unit (
    input  logic [31:0] fp32_in,
    input  logic [15:0] rand16,
    input  logic        mode_rtn,
    input  logic        tie_away_from_zero,
    output logic [15:0] bf16_out
);

    logic [15:0] sign16;
    logic [7:0]  exp;
    logic [22:0] mant23;
    logic [15:0] top16;
    logic [15:0] rem16;
    logic        carry_sr;
    logic        carry_rtn;
    logic        carry;
    logic [15:0] mag_sum;
    logic [15:0] mag_clamped;

    assign sign16 = {fp32_in[31], 15'd0};
    assign exp    = fp32_in[30:23];
    assign mant23 = fp32_in[22:0];
    assign top16  = fp32_in[31:16];
    assign rem16  = fp32_in[15:0];

    // Strict inequality `>` (NEVER `>=`) guarantees exact 0.5 tie probability 32768/65536.
    assign carry_sr = (rem16 > rand16);

    always_comb begin
        if (rem16 > 16'h8000) begin
            carry_rtn = 1'b1;
        end else if (rem16 < 16'h8000) begin
            carry_rtn = 1'b0;
        end else begin
            carry_rtn = tie_away_from_zero ? 1'b1 : top16[0];
        end
    end

    assign carry       = mode_rtn ? carry_rtn : carry_sr;
    assign mag_sum     = {1'b0, top16[14:0]} + {15'd0, carry};
    assign mag_clamped = (mag_sum > 16'h7F80) ? 16'h7F80 : mag_sum;

    always_comb begin
        if (exp == 8'hFF) begin
            if (mant23 != 23'd0) begin
                bf16_out = top16 | 16'h0040;
            end else begin
                bf16_out = top16;
            end
        end else if ((exp == 8'd0) && (mant23 == 23'd0)) begin
            bf16_out = sign16;
        end else begin
            bf16_out = sign16 | mag_clamped;
        end
    end

endmodule
