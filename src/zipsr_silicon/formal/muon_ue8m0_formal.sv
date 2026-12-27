// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// SymbiYosys formal wrapper over rtl/muon_ue8m0_scale.sv
module muon_ue8m0_formal (
    input logic [31:0] amax_fp32
);
    logic [7:0] e8m0_u8;
    logic       err_invalid_amax;

    muon_ue8m0_scale dut (
        .amax_fp32        (amax_fp32),
        .e8m0_u8          (e8m0_u8),
        .err_invalid_amax (err_invalid_amax)
    );

    wire        sgn  = amax_fp32[31];
    wire [7:0]  exp  = amax_fp32[30:23];
    wire [22:0] mant = amax_fp32[22:0];
    wire [8:0]  ref_raw_ge7 = {1'b0, exp} - 9'd6 + ((mant > 23'h7E0000) ? 9'd1 : 9'd0);
    wire [7:0]  ref_ge7 = (ref_raw_ge7 > 9'd254) ? 8'd254 : ref_raw_ge7[7:0];

    always_comb begin
        // Zero (+0.0 / -0.0) MUST return 127 without error
        if (amax_fp32[30:0] == 31'd0) begin
            Ue8m0ZeroReturns127: assert(e8m0_u8 == 8'd127 && !err_invalid_amax);
        end
        // Negative non-zero or NaN MUST flag err_invalid_amax and emit 0
        if (amax_fp32[30:0] != 31'd0 && (sgn || (exp == 8'hFF && mant != 23'd0))) begin
            Ue8m0NegOrNanInvalid: assert(e8m0_u8 == 8'd0 && err_invalid_amax);
        end
        // +Inf saturates to 254 without error
        if (amax_fp32 == 32'h7F80_0000) begin
            Ue8m0PosInf254: assert(e8m0_u8 == 8'd254 && !err_invalid_amax);
        end
        // Output exponent byte never equals 255
        Ue8m0BoundMax254: assert(e8m0_u8 <= 8'd254);

        // Critical exp == 6 subnormal RNE boundary
        if (!sgn && exp == 8'd6) begin
            Ue8m0Exp6Boundary: assert(e8m0_u8 == ((mant >= 23'h7E0002) ? 8'd1 : 8'd0));
        end
        // Normal exp >= 7 exact check
        if (!sgn && exp >= 8'd7 && exp < 8'hFF) begin
            Ue8m0ExpGe7Exact: assert(e8m0_u8 == ref_ge7 && !err_invalid_amax);
        end
        // exp <= 5 non-zero positive check
        if (amax_fp32[30:0] != 31'd0 && !sgn && exp <= 8'd5) begin
            Ue8m0ExpLe5Zero: assert(e8m0_u8 == 8'd0 && !err_invalid_amax);
        end

        CoverZero:        cover(amax_fp32 == 32'h0000_0000 && e8m0_u8 == 8'd127);
        CoverNegInvalid:  cover(sgn && amax_fp32[30:0] != 31'd0 && err_invalid_amax);
        CoverNanInvalid:  cover(exp == 8'hFF && mant != 23'd0 && err_invalid_amax);
        CoverPosInf:      cover(amax_fp32 == 32'h7F80_0000 && e8m0_u8 == 8'd254);
        CoverExp6Low:     cover(!sgn && exp == 8'd6 && mant == 23'h7E0001 && e8m0_u8 == 8'd0);
        CoverExp6High:    cover(!sgn && exp == 8'd6 && mant == 23'h7E0002 && e8m0_u8 == 8'd1);
        CoverExp7Inc:     cover(!sgn && exp == 8'd7 && mant == 23'h7E0001 && e8m0_u8 == 8'd2);
    end
endmodule
