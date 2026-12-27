# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# sky130hd tt_025C_1v80 initial timing constraint (10.0 ns = 100.0 MHz).
current_design nearsram_zipsr_tdm2d_wrap

set clk_name  core_clock
set clk_port  [get_ports clk]
set clk_period 10.0
set clk_io_pct 0.20

create_clock -name $clk_name -period $clk_period $clk_port
set_clock_uncertainty 0.25 [get_clocks $clk_name]
set_max_fanout 16 [current_design]

set non_clock_inputs [lsearch -inline -all -not -exact [all_inputs] $clk_port]
set_input_delay  [expr $clk_period * $clk_io_pct] -clock $clk_name $non_clock_inputs
set_output_delay [expr $clk_period * $clk_io_pct] -clock $clk_name [all_outputs]
