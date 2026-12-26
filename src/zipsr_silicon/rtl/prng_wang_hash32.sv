// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs (ZipSR-Silicon Authors)
// 0-DSP, 0-mul, 0-rotate shift-add-XOR counter-hash (`wang_hash32` family).
// Designed for Tenstorrent Wormhole/Blackhole SFPU lacking 1-cycle ROTL/ROTR instructions.

module prng_wang_hash32 (
    input  logic [31:0] seed,
    input  logic [31:0] step,
    input  logic [31:0] lane,
    output logic [31:0] hash32,
    output logic [15:0] rand16
);

    localparam logic [31:0] WANG_MULT = 32'h27D4_EB2D;

    function automatic logic [31:0] mul_wang_shift_add(input logic [31:0] v);
        logic [31:0] acc;
        int k;
        acc = 32'd0;
        for (k = 0; k < 32; k = k + 1) begin
            if (WANG_MULT[k]) begin
                acc = acc + (v << k);
            end
        end
        mul_wang_shift_add = acc;
    endfunction

    function automatic logic [31:0] wang32(input logic [31:0] x);
        logic [31:0] v;
        v = (x ^ 32'd61) ^ (x >> 16);
        v = v + (v << 3);
        v = v ^ (v >> 4);
        v = mul_wang_shift_add(v);
        v = v ^ (v >> 15);
        wang32 = v;
    endfunction

    logic [31:0] lane_mix;
    logic [31:0] step_mix;

    always_comb begin
        lane_mix = wang32(lane ^ 32'hA5A5_A5A5);
        step_mix = wang32(step ^ (seed >> 1) ^ (seed << 1));
        hash32   = wang32(seed ^ lane_mix ^ step_mix);
        rand16   = hash32[15:0];
    end

endmodule
