// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 A2O Labs (ZipSR-Silicon Authors)
// 0-DSP, 0-mul, 0-div iterative shift-add Dyn4 SR decision unit.
// Decides `(x_num << 16) > (d_span * r16)` with zero `*`, `/`, or `%` operators.

module dyn4_sr_divfree (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        start,
    input  logic [31:0] x_num,
    input  logic [31:0] d_span,
    input  logic [15:0] rand16,
    output logic        busy,
    output logic        done,
    output logic        carry_out,
    output logic        err_div_zero
);

    logic [47:0] acc;
    logic [47:0] cur;
    logic [15:0] bits;
    logic [47:0] lhs_reg;
    logic [4:0]  iter_cnt;
    logic [47:0] next_acc;

    assign next_acc = bits[0] ? (acc + cur) : acc;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy         <= 1'b0;
            done         <= 1'b0;
            carry_out    <= 1'b0;
            err_div_zero <= 1'b0;
            acc          <= 48'd0;
            cur          <= 48'd0;
            bits         <= 16'd0;
            lhs_reg      <= 48'd0;
            iter_cnt     <= 5'd0;
        end else begin
            done <= 1'b0;
            if (start && !busy) begin
                err_div_zero <= 1'b0;
                if (d_span == 32'd0) begin
                    err_div_zero <= 1'b1;
                    carry_out    <= 1'b0;
                    done         <= 1'b1;
                end else if (x_num == 32'd0) begin
                    carry_out <= 1'b0;
                    done      <= 1'b1;
                end else if (x_num >= d_span) begin
                    carry_out <= 1'b1;
                    done      <= 1'b1;
                end else begin
                    busy     <= 1'b1;
                    acc      <= 48'd0;
                    cur      <= {16'd0, d_span};
                    bits     <= rand16;
                    lhs_reg  <= {x_num, 16'd0};
                    iter_cnt <= 5'd0;
                end
            end else if (busy) begin
                acc      <= next_acc;
                cur      <= cur << 1;
                bits     <= bits >> 1;
                iter_cnt <= iter_cnt + 5'd1;
                if (iter_cnt == 5'd15) begin
                    busy      <= 1'b0;
                    done      <= 1'b1;
                    carry_out <= (lhs_reg > next_acc);
                end
            end
        end
    end

endmodule
