// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// SymbiYosys formal wrapper over rtl/muon_sg1_cwd_gate.sv
module muon_cwd_formal (
    input logic [31:0] p_fp32,
    input logic [31:0] o_fp32
);
    logic cwd_apply_decay;

    muon_sg1_cwd_gate dut (
        .p_fp32          (p_fp32),
        .o_fp32          (o_fp32),
        .cwd_apply_decay (cwd_apply_decay)
    );

    wire p_zero = (p_fp32[30:0] == 31'd0);
    wire o_zero = (o_fp32[30:0] == 31'd0);
    wire p_nan  = (p_fp32[30:23] == 8'hFF) && (p_fp32[22:0] != 23'd0);
    wire o_nan  = (o_fp32[30:23] == 8'hFF) && (o_fp32[22:0] != 23'd0);

    always_comb begin
        if (p_zero || o_zero) begin
            CwdBlocksZero: assert(!cwd_apply_decay);
        end
        if (p_nan || o_nan) begin
            CwdBlocksNan: assert(!cwd_apply_decay);
        end
        if (p_fp32[31] != o_fp32[31]) begin
            CwdBlocksOppSign: assert(!cwd_apply_decay);
        end
        if (!p_zero && !o_zero && !p_nan && !o_nan && (p_fp32[31] == o_fp32[31])) begin
            CwdAllowsSameSignNonZero: assert(cwd_apply_decay);
        end

        CoverPosApply:    cover(!p_fp32[31] && !o_fp32[31] && cwd_apply_decay);
        CoverNegApply:    cover(p_fp32[31] && o_fp32[31] && cwd_apply_decay);
        CoverNegZeroBlk:  cover(p_fp32 == 32'h8000_0000 && o_fp32 == 32'hBF80_0000 && !cwd_apply_decay);
        CoverInfSubAllow: cover(p_fp32 == 32'h7F80_0000 && o_fp32 == 32'h0000_0001 && cwd_apply_decay);
        CoverZeroInfBlk:  cover(p_fp32 == 32'h0000_0000 && o_fp32 == 32'h7F80_0000 && !cwd_apply_decay);
    end
endmodule
