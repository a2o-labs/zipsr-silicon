// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs (ZipSR-Silicon Authors)
// 0-DSP, 0-mul, 0-div ARX counter-hash matching `zipsr_silicon.core.prng.arx_zero_mult_hash32`.
// Implements `(step * 0x9E3779B9) mod 2^32` purely by shift-add (zero `*` operators).

module prng_arx_zero_mult (
    input  logic [31:0] seed,
    input  logic [31:0] step,
    input  logic [31:0] lane,
    output logic [31:0] hash32,
    output logic [15:0] rand16
);

    localparam logic [31:0] GOLDEN_PHI = 32'h9E37_79B9;

    function automatic logic [31:0] rotl32(input logic [31:0] v, input int k);
        rotl32 = (v << k) | (v >> (32 - k));
    endfunction

    function automatic logic [31:0] mul_phi_shift_add(input logic [31:0] s);
        logic [31:0] acc;
        int k;
        acc = 32'd0;
        for (k = 0; k < 32; k = k + 1) begin
            if (GOLDEN_PHI[k]) begin
                acc = acc + (s << k);
            end
        end
        mul_phi_shift_add = acc;
    endfunction

    logic [31:0] a0, a1, a2, a3;
    logic [31:0] b0, b1, b2, b3;

    always_comb begin
        a0 = seed + mul_phi_shift_add(step) + ((lane + 32'd1) << 16) + lane;
        b0 = 32'h243F_6A88 ^ ((lane << 13) | (lane << 5) | lane);

        // Round 1: (7, 13)
        a1 = a0 + b0;
        b1 = rotl32(b0 ^ a1, 7);
        a1 = a1 + rotl32(a1 ^ b1, 13);

        // Round 2: (11, 17)
        a2 = a1 + b1;
        b2 = rotl32(b1 ^ a2, 11);
        a2 = a2 + rotl32(a2 ^ b2, 17);

        // Round 3: (19, 9)
        a3 = a2 + b2;
        b3 = rotl32(b2 ^ a3, 19);
        a3 = a3 + rotl32(a3 ^ b3, 9);

        hash32 = a3 ^ b3;
        rand16 = hash32[15:0];
    end

endmodule
