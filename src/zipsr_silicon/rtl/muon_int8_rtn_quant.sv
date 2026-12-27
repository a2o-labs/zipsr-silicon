// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// Pure-combinational, shift-only, 0-DSP symmetric INT8-RTN (IEEE-754 ties-to-even)
// quantizer under exact power-of-two UE8M0 scale = 2^(e8m0_u8 - 127).
// Guarantees q_int8 in [-127, 127] (never emits -128) and exact odd symmetry q(-x) == -q(x).

module muon_int8_rtn_quant (
    input  logic [31:0]       x_fp32,
    input  logic [7:0]        e8m0_u8,
    output logic signed [7:0] q_int8
);

    wire        x_sgn  = x_fp32[31];
    wire [7:0]  x_exp  = x_fp32[30:23];
    wire [22:0] x_mant = x_fp32[22:0];

    wire x_is_zero = (x_fp32[30:0] == 31'd0);
    wire x_is_nan  = (x_exp == 8'hFF) && (x_mant != 23'd0);
    wire x_is_inf  = (x_exp == 8'hFF) && (x_mant == 23'd0);
    wire x_is_sub  = (x_exp == 8'd0) && (x_mant != 23'd0);

    logic [23:0]       sig24;
    logic signed [9:0] eff_exp_s;
    logic [6:0]        mag7;
    logic              guard;
    logic              round_bit;
    logic              sticky;
    logic              round_up;
    logic [7:0]        mag8;
    logic [6:0]        mag_clamped;

    always_comb begin
        if (x_is_sub) begin
            sig24     = {1'b0, x_mant};
            eff_exp_s = 10'sd1 - $signed({2'b0, e8m0_u8});
        end else begin
            sig24     = {1'b1, x_mant};
            eff_exp_s = $signed({2'b0, x_exp}) - $signed({2'b0, e8m0_u8});
        end

        mag7      = 7'd0;
        guard     = 1'b0;
        round_bit = 1'b0;
        sticky    = 1'b0;

        case (eff_exp_s)
            10'sd6: begin
                mag7      = sig24[23:17];
                guard     = sig24[16];
                round_bit = sig24[15];
                sticky    = |sig24[14:0];
            end
            10'sd5: begin
                mag7      = {1'b0, sig24[23:18]};
                guard     = sig24[17];
                round_bit = sig24[16];
                sticky    = |sig24[15:0];
            end
            10'sd4: begin
                mag7      = {2'b0, sig24[23:19]};
                guard     = sig24[18];
                round_bit = sig24[17];
                sticky    = |sig24[16:0];
            end
            10'sd3: begin
                mag7      = {3'b0, sig24[23:20]};
                guard     = sig24[19];
                round_bit = sig24[18];
                sticky    = |sig24[17:0];
            end
            10'sd2: begin
                mag7      = {4'b0, sig24[23:21]};
                guard     = sig24[20];
                round_bit = sig24[19];
                sticky    = |sig24[18:0];
            end
            10'sd1: begin
                mag7      = {5'b0, sig24[23:22]};
                guard     = sig24[21];
                round_bit = sig24[20];
                sticky    = |sig24[19:0];
            end
            10'sd0: begin
                mag7      = {6'b0, sig24[23]};
                guard     = sig24[22];
                round_bit = sig24[21];
                sticky    = |sig24[20:0];
            end
            -10'sd1: begin
                mag7      = 7'd0;
                guard     = sig24[23];
                round_bit = sig24[22];
                sticky    = |sig24[21:0];
            end
            default: begin
                mag7      = 7'd0;
                guard     = 1'b0;
                round_bit = 1'b0;
                sticky    = 1'b0;
            end
        endcase

        // IEEE-754 ties-to-even rounding rule
        round_up    = guard & (mag7[0] | round_bit | sticky);
        mag8        = {1'b0, mag7} + {7'd0, round_up};
        mag_clamped = (mag8 >= 8'd127) ? 7'd127 : mag8[6:0];

        if (x_is_zero || x_is_nan) begin
            q_int8 = 8'sd0;
        end else if (x_is_inf) begin
            q_int8 = x_sgn ? -8'sd127 : 8'sd127;
        end else if (eff_exp_s >= 10'sd7) begin
            q_int8 = x_sgn ? -8'sd127 : 8'sd127;
        end else if (eff_exp_s <= -10'sd2) begin
            q_int8 = 8'sd0;
        end else begin
            q_int8 = x_sgn ? -$signed({1'b0, mag_clamped}) : $signed({1'b0, mag_clamped});
        end
    end

endmodule
