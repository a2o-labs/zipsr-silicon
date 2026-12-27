# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Unit tests for pure-stdlib ZipSR-Muon golden reference."""

from __future__ import annotations

import struct

import pytest

from zipsr_silicon.core.muon_golden import (
    muon_decode_e8m0_f32,
    muon_int8_rtn_quant_golden,
    muon_quantize_block128_golden,
    muon_sg1_cwd_gate_golden,
    muon_ue8m0_scale_golden,
)


def _f32_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", val))[0])


def test_muon_ue8m0_scale_specials_and_exp6_boundary() -> None:
    assert muon_ue8m0_scale_golden(0x00000000) == (127, False)
    assert muon_ue8m0_scale_golden(0x80000000) == (127, False)
    assert muon_ue8m0_scale_golden(0x7F800000) == (254, False)
    assert muon_ue8m0_scale_golden(0xBF800000) == (0, True)
    assert muon_ue8m0_scale_golden(0x7FC00000) == (0, True)
    assert muon_ue8m0_scale_golden((6 << 23) | 0x7E0000) == (0, False)
    assert muon_ue8m0_scale_golden((6 << 23) | 0x7E0001) == (0, False)
    assert muon_ue8m0_scale_golden((6 << 23) | 0x7E0002) == (1, False)
    assert muon_ue8m0_scale_golden((7 << 23) | 0x7E0000) == (1, False)
    assert muon_ue8m0_scale_golden((7 << 23) | 0x7E0001) == (2, False)
    assert muon_decode_e8m0_f32(127) == 1.0


def test_muon_int8_rtn_ties_to_even_and_never_neg128() -> None:
    cases = (
        (0.5, 0),
        (-0.5, 0),
        (1.5, 2),
        (-1.5, -2),
        (2.5, 2),
        (-2.5, -2),
        (126.5, 126),
        (-126.5, -126),
        (127.5, 127),
        (-127.5, -127),
        (1000.0, 127),
        (-1000.0, -127),
    )
    for val, expected in cases:
        got = muon_int8_rtn_quant_golden(_f32_bits(val), 127)
        assert got == expected, (val, got, expected)
        assert got != -128
    assert muon_int8_rtn_quant_golden(0x7FC00000, 127) == 0
    assert muon_int8_rtn_quant_golden(0xFF800000, 127) == -127
    assert muon_int8_rtn_quant_golden(0x00400001, 0) == 1
    assert muon_int8_rtn_quant_golden(0x00400000, 0) == 1
    assert muon_int8_rtn_quant_golden(0x00200000, 0) == 0
    assert muon_int8_rtn_quant_golden(0x007FFFFF, 1) == 1
    assert muon_int8_rtn_quant_golden(0x007FFFFF, 2) == 0


def test_muon_sg1_cwd_gate_specials() -> None:
    assert muon_sg1_cwd_gate_golden(_f32_bits(1.0), _f32_bits(2.0)) is True
    assert muon_sg1_cwd_gate_golden(_f32_bits(-1.0), _f32_bits(-2.0)) is True
    assert muon_sg1_cwd_gate_golden(_f32_bits(1.0), _f32_bits(-2.0)) is False
    assert muon_sg1_cwd_gate_golden(0x00000000, 0x3F800000) is False
    assert muon_sg1_cwd_gate_golden(0x80000000, 0xBF800000) is False
    assert muon_sg1_cwd_gate_golden(0x80000000, 0x80000000) is False
    assert muon_sg1_cwd_gate_golden(0x7FC00000, 0x3F800000) is False
    assert muon_sg1_cwd_gate_golden(0x7F800000, 0x00000001) is True
    assert muon_sg1_cwd_gate_golden(0x00000000, 0x7F800000) is False


def test_muon_quantize_block128_golden() -> None:
    e8, err, q_zero = muon_quantize_block128_golden([0] * 128)
    assert (e8, err) == (127, False)
    assert all(v == 0 for v in q_zero)

    blk = [_f32_bits(1.0)] * 128
    blk[17] = 0x7FC00001
    e8_nan, err_nan, _ = muon_quantize_block128_golden(blk)
    assert (e8_nan, err_nan) == (0, True)

    with pytest.raises(ValueError, match="128"):
        muon_quantize_block128_golden([0] * 127)
