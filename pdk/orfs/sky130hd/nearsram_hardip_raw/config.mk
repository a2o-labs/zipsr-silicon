# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# ORFS sky130hd (foundry_130nm) configuration for raw 1,494-pin hard-IP top.
# Explicit DIE_AREA prevents PPL-0024 pin-limited failure on default utilization.

export DESIGN_NAME            = nearsram_zipsr_hardip_top
export PLATFORM               = sky130hd

export VERILOG_FILES          = $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/prng_arx_zero_mult.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/prng_wang_hash32.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/bf16_sr_unit.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/dyn4_sr_divfree.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/word392_packer.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/word392_unpacker.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/zipsr_sr_top.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/nearsram_checkerboard_ctrl.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/nearsram_zipsr_hardip_top.sv
export SDC_FILE               = $(dir $(lastword $(MAKEFILE_LIST)))/constraint.sdc

export DIE_AREA               = 0 0 800 800
export CORE_AREA              = 20 20 780 780
export IO_PLACER_H            = met3
export IO_PLACER_V            = met2
export PLACE_DENSITY_LB_ADDON = 0.15
