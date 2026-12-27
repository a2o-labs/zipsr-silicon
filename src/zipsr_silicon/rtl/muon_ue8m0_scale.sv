// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// Pure-combinational, division-free, 0-DSP IEEE-754 FP32 amax -> UE8M0 encoder.
// Exploits 127 = (1 + 63/64) * 2^6 = (1 + 23'h7E0000 / 2^23) * 2^6 so no divider
// or multiplier is synthesized. Matches ceil_log2(amax / 127.0) bit-for-bit over
// the full 2^32 binary32 input space (including exp==6 subnormal RNE boundary).
//
// Special rules:
//   - amax == +0.0 or -0.0 -> e8m0_u8 = 8'd127, err_invalid_amax = 1'b0
//   - negative nonzero or NaN -> e8m0_u8 = 8'd0, err_invalid_amax = 1'b1
//   - +Inf -> e8m0_u8 = 8'd254, err_invalid_amax = 1'b0
//   - exp <= 5 -> e8m0_u8 = 8'd0
//   - exp == 6 -> (mant >= 23'h7E0002) ? 8'd1 : 8'd0
//   - exp >= 7 -> min(254, exp - 6 + (mant > 23'h7E0000 ? 1 : 0))

module muon_ue8m0_scale (
    input  logic [31:0] amax_fp32,
    output logic [7:0]  e8m0_u8,
    output logic        err_invalid_amax
);

    wire        sgn  = amax_fp32[31];
    wire [7:0]  exp  = amax_fp32[30:23];
    wire [22:0] mant = amax_fp32[22:0];

    wire is_zero = (amax_fp32[30:0] == 31'd0);
    wire is_nan  = (exp == 8'hFF) && (mant != 23'd0);
    wire is_pinf = (!sgn) && (exp == 8'hFF) && (mant == 23'd0);

    wire [8:0] inc_e = (mant > 23'h7E0000) ? 9'd1 : 9'd0;
    wire [8:0] raw_e = {1'b0, exp} - 9'd6 + inc_e;

    always_comb begin
        err_invalid_amax = 1'b0;
        if (is_zero) begin
            e8m0_u8 = 8'd127;
        end else if (sgn || is_nan) begin
            e8m0_u8          = 8'd0;
            err_invalid_amax = 1'b1;
        end else if (is_pinf) begin
            e8m0_u8 = 8'd254;
        end else if (exp <= 8'd5) begin
            e8m0_u8 = 8'd0;
        end else if (exp == 8'd6) begin
            e8m0_u8 = (mant >= 23'h7E0002) ? 8'd1 : 8'd0;
        end else begin
            e8m0_u8 = (raw_e > 9'd254) ? 8'd254 : raw_e[7:0];
        end
    end

endmodule
