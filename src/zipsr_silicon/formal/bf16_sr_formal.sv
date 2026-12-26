// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs (ZipSR-Silicon Authors)
// SymbiYosys formal wrapper over golden rtl/bf16_sr_unit.sv
module bf16_sr_formal (
    input logic [31:0] fp32_in,
    input logic [15:0] rand16,
    input logic        mode_rtn,
    input logic        tie_away_from_zero
);
    logic [15:0] out;
    bf16_sr_unit dut (
        .fp32_in            (fp32_in),
        .rand16             (rand16),
        .mode_rtn           (mode_rtn),
        .tie_away_from_zero (tie_away_from_zero),
        .bf16_out           (out)
    );

    wire [7:0]  exp  = fp32_in[30:23];
    wire [22:0] mant = fp32_in[22:0];
    wire        sgn  = fp32_in[31];

    always_comb begin
        // Exact signed zero and Inf preservation
        if (fp32_in == 32'h0000_0000) assert(out == 16'h0000);
        if (fp32_in == 32'h8000_0000) assert(out == 16'h8000);
        if (fp32_in == 32'h7F80_0000) assert(out == 16'h7F80);
        if (fp32_in == 32'hFF80_0000) assert(out == 16'hFF80);
        // -NaN preserves sign + quiet bit (never -Inf)
        if (sgn && exp == 8'hFF && mant != 23'd0) begin
            assert(out[15] == 1'b1);
            assert(out[14:7] == 8'hFF);
            assert(out[6] == 1'b1);
            assert(out != 16'hFF80);
        end
        if (fp32_in == 32'hFF80_0001) assert(out == 16'hFFC0);
        // Subnormal never flushed when rand16 == 0
        if (!mode_rtn && exp == 8'd0 && mant != 23'd0 && rand16 == 16'd0) begin
            assert(out[14:0] != 15'd0);
        end
        // Strict `rem16 > rand16` tie check at exact 1.0 + 0.0 ULP
        if (!mode_rtn && fp32_in == 32'h3F80_0000 && rand16 == 16'd0) begin
            assert(out == 16'h3F80);
        end
        // Deterministic RTN tie mode check
        if (mode_rtn && fp32_in == 32'h3F80_8000) begin
            assert(out == (tie_away_from_zero ? 16'h3F81 : 16'h3F80));
        end
    end
endmodule
