# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# ORFS asap7 configuration for ZipSR-Muon 0-DSP slice top.
# pdk_kind = predictive_academic_7nm (NOT a foundry sign-off PDK; report separately).
# Dual corners: TC = 0.70 V / 0 C, WC = 0.63 V / 100 C (time unit: ps).

export DESIGN_NAME            = muon_0dsp_slice_top
export PLATFORM               = asap7

export VERILOG_FILES          = $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/prng_arx_zero_mult.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/bf16_sr_unit.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/muon_ue8m0_scale.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/muon_int8_rtn_quant.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/muon_sg1_cwd_gate.sv \
                                $(DESIGN_HOME)/../../../src/zipsr_silicon/rtl/muon_0dsp_slice_top.sv
export SDC_FILE               = $(dir $(lastword $(MAKEFILE_LIST)))/constraint.sdc

export CORE_UTILIZATION       = 35
export PLACE_DENSITY_LB_ADDON = 0.15
