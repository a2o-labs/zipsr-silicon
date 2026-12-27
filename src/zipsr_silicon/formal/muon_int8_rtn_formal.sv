// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// SymbiYosys formal wrapper over rtl/muon_int8_rtn_quant.sv
module muon_int8_rtn_formal (
    input logic [31:0] x_fp32,
    input logic [7:0]  e8m0_u8
);
    logic signed [7:0] q_pos;
    logic signed [7:0] q_neg;

    muon_int8_rtn_quant dut_pos (
        .x_fp32  (x_fp32),
        .e8m0_u8 (e8m0_u8),
        .q_int8  (q_pos)
    );

    muon_int8_rtn_quant dut_neg (
        .x_fp32  ({~x_fp32[31], x_fp32[30:0]}),
        .e8m0_u8 (e8m0_u8),
        .q_int8  (q_neg)
    );

    wire        x_sgn  = x_fp32[31];
    wire [7:0]  x_exp  = x_fp32[30:23];
    wire [22:0] x_mant = x_fp32[22:0];
    wire        is_nan = (x_exp == 8'hFF) && (x_mant != 23'd0);
    wire        is_inf = (x_exp == 8'hFF) && (x_mant == 23'd0);

    always_comb begin
        // Never emit -128
        Int8NeverNeg128: assert(q_pos != -8'sd128 && q_neg != -8'sd128);
        // Exact odd symmetry q(-x) == -q(x)
        Int8OddSymmetry: assert(q_neg == -q_pos);
        // Zeros and NaNs map strictly to 0
        if (x_fp32[30:0] == 31'd0 || is_nan) begin
            Int8ZeroAndNanZero: assert(q_pos == 8'sd0);
        end
        // Infinities saturate strictly to +/-127
        if (is_inf) begin
            Int8InfSaturates127: assert(q_pos == (x_sgn ? -8'sd127 : 8'sd127));
        end
        // Explicit IEEE-754 ties-to-even half-integer checkpoints at scale=1.0 (e8m0=127)
        if (e8m0_u8 == 8'd127) begin
            if (x_fp32 == 32'h3F00_0000) Int8TiesToEven_0p5:   assert(q_pos == 8'sd0);    // 0.5 -> 0
            if (x_fp32 == 32'h3FC0_0000) Int8TiesToEven_1p5:   assert(q_pos == 8'sd2);    // 1.5 -> 2
            if (x_fp32 == 32'h4020_0000) Int8TiesToEven_2p5:   assert(q_pos == 8'sd2);    // 2.5 -> 2
            if (x_fp32 == 32'hBFC0_0000) Int8TiesToEven_m1p5:  assert(q_pos == -8'sd2);   // -1.5 -> -2
            if (x_fp32 == 32'h42FD_0000) Int8TiesToEven_126p5: assert(q_pos == 8'sd126);  // 126.5 -> 126
            if (x_fp32 == 32'h42FF_0000) Int8TiesToEven_127p5: assert(q_pos == 8'sd127);  // 127.5 -> 127
        end

        CoverZero:      cover(q_pos == 8'sd0);
        CoverPos127:    cover(q_pos == 8'sd127);
        CoverNeg127:    cover(q_pos == -8'sd127);
        CoverTie2p5:    cover(e8m0_u8 == 8'd127 && x_fp32 == 32'h4020_0000 && q_pos == 8'sd2);
        CoverSubnormal: cover(x_exp == 8'd0 && x_mant != 23'd0 && e8m0_u8 == 8'd0 && q_pos == 8'sd1);
    end
endmodule
