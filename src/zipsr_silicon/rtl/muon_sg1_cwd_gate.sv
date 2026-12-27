// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// Pure bit-logic, multiplier-free, 0-DSP SG-1 Cautious Weight Decay (CWD) gate.
// Strictly equivalent to IEEE-754 binary32 `(p_f32 * o_f32) > 0.0`:
// blocks +0.0, -0.0, opposite signs, and any NaN; allows same-sign (+Inf * +min_subnormal).

module muon_sg1_cwd_gate (
    input  logic [31:0] p_fp32,
    input  logic [31:0] o_fp32,
    output logic        cwd_apply_decay
);

    wire p_is_zero = (p_fp32[30:0] == 31'd0);
    wire o_is_zero = (o_fp32[30:0] == 31'd0);
    wire p_is_nan  = (p_fp32[30:23] == 8'hFF) && (p_fp32[22:0] != 23'd0);
    wire o_is_nan  = (o_fp32[30:23] == 8'hFF) && (o_fp32[22:0] != 23'd0);
    wire same_sign = ~(p_fp32[31] ^ o_fp32[31]);

    assign cwd_apply_decay = same_sign & (~p_is_zero) & (~o_is_zero) & (~p_is_nan) & (~o_is_nan);

endmodule
