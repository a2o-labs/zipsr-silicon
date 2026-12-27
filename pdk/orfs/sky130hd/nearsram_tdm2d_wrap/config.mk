# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# ORFS sky130hd (foundry_130nm) configuration for 796-pin 2D TDM wrapper.

export DESIGN_NAME            = nearsram_zipsr_tdm2d_wrap
export PLATFORM               = sky130hd

export VERILOG_FILES          = $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/prng_arx_zero_mult.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/prng_wang_hash32.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/bf16_sr_unit.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/dyn4_sr_divfree.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/word392_packer.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/word392_unpacker.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/zipsr_sr_top.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/nearsram_checkerboard_ctrl.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/nearsram_zipsr_hardip_top.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/nearsram_zipsr_tdm2d_wrap.sv
export SDC_FILE               = $(dir $(lastword $(MAKEFILE_LIST)))/constraint.sdc

export CORE_UTILIZATION       = 30
export PLACE_DENSITY_LB_ADDON = 0.15
