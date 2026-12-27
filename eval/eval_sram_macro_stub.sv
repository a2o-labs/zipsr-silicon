// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs
// Original Apache-2.0 abstract SRAM macro stub for 3D MoL evaluation harness.
// Default SIM_BEHAVIORAL compiles as a small synthesizable register array.
// With -DSYNTH_MACRO_BLACKBOX, external 3D PnR flows may bind local SRAM macros.

module eval_sram_macro_stub #(
    parameter int unsigned ADDR_W = 4,
    parameter int unsigned WIDTH  = 128
) (
    input  logic              clk,
    input  logic              ce_in,
    input  logic              we_in,
    input  logic [ADDR_W-1:0] addr_in,
    input  logic [WIDTH-1:0]  wd_in,
    output logic [WIDTH-1:0]  rd_out
);
`ifdef SYNTH_MACRO_BLACKBOX
    logic _bb_sink;
    assign _bb_sink = &{1'b0, clk, ce_in, we_in, addr_in, wd_in};
    assign rd_out   = {WIDTH{_bb_sink & 1'b0}};
`else
    localparam int unsigned DEPTH = (1 << ADDR_W);
    logic [WIDTH-1:0] mem [0:DEPTH-1];
    always_ff @(posedge clk) begin
        if (ce_in) begin
            if (we_in) begin
                mem[addr_in] <= wd_in;
            end
            rd_out <= mem[addr_in];
        end
    end
`endif
endmodule
