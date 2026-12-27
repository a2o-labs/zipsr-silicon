# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# ORFS sky130hd (foundry_130nm) configuration for ZipSR-Muon 0-DSP slice top.

export DESIGN_NAME            = muon_0dsp_slice_top
export PLATFORM               = sky130hd

export VERILOG_FILES          = $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/prng_arx_zero_mult.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/bf16_sr_unit.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/muon_ue8m0_scale.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/muon_int8_rtn_quant.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/muon_sg1_cwd_gate.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/muon_0dsp_slice_top.sv
export SDC_FILE               = $(dir $(lastword $(MAKEFILE_LIST)))/constraint.sdc

export CORE_UTILIZATION       = 35
export PLACE_DENSITY_LB_ADDON = 0.15
