# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Tests for exact 392-bit wide-word packing, unpacking, and block-128 scale framing."""

from __future__ import annotations

import pytest

from zipsr_silicon.core.word392 import (
    PADDED_WORD_BITS,
    PARAMS_PER_BLOCK128,
    PARAMS_PER_WORD,
    SRAM_RATIO_392_TO_512,
    SRAM_SAVING_FRAC,
    WORD_BITS,
    WORD_BYTES,
    WORDS_PER_BLOCK128,
    pack_block128_words,
    pack_nibbles_lo_even,
    pack_word392,
    pack_word392_int,
    pack_word392_u392,
    pick_scale_byte,
    unpack_block128_words,
    unpack_nibbles_lo_even,
    unpack_word392,
    unpack_word392_int,
    unpack_word392_u392,
    verify_roundtrip_vectors,
)


def test_word392_geometry_constants() -> None:
    assert WORD_BITS == 392
    assert WORD_BYTES == 49
    assert PADDED_WORD_BITS == 512
    assert PARAMS_PER_WORD == 16
    assert WORDS_PER_BLOCK128 == 8
    assert PARAMS_PER_BLOCK128 == 128
    assert pytest.approx(SRAM_RATIO_392_TO_512, abs=1e-12) == 392.0 / 512.0
    assert pytest.approx(SRAM_SAVING_FRAC * 100.0, abs=1e-12) == 23.4375


def test_nibble_packing_lo_even_hi_odd() -> None:
    vals = list(range(16))
    packed = pack_nibbles_lo_even(vals)
    assert len(packed) == 8
    assert packed[0] == 0x10
    assert packed[7] == 0xFE
    assert unpack_nibbles_lo_even(packed) == vals


def test_pack_unpack_u392_and_int_parity() -> None:
    w = [i * 17 + 0x3F00 for i in range(16)]
    m4 = list(range(16))
    v4 = [15 - i for i in range(16)]
    m_sc = 0x3F800001
    v_sc = 0xBF800002
    for beat in range(8):
        sb = pick_scale_byte(beat, m_sc, v_sc)
        raw = pack_word392(w, m4, v4, sb)
        assert len(raw) == 49
        w_out, m_out, v_out, sc_byte = unpack_word392(raw)
        assert (w_out, m_out, v_out, sc_byte) == (w, m4, v4, sb)

        u392 = pack_word392_u392(w, m4, v4, sb)
        assert u392 == int.from_bytes(raw, "little")
        assert unpack_word392_u392(u392) == (w, m4, v4, sb)

        w_int, m_int, v_int, sc_int = unpack_word392_int(u392)
        assert pack_word392_int(w_int, m_int, v_int, m_sc, v_sc, beat) == u392
        assert sc_int == sb


def test_block128_roundtrip_and_edge_suite() -> None:
    w_blk = [(i ^ 0xA55A) & 0xFFFF for i in range(128)]
    m_blk = [(i * 3) & 0xF for i in range(128)]
    v_blk = [(i * 5 + 7) & 0xF for i in range(128)]
    words = pack_block128_words(w_blk, m_blk, v_blk, 0x3F800000, 0xFF800001)
    assert len(words) == 8
    w_r, m_r, v_r, m_sc_r, v_sc_r = unpack_block128_words(words)
    assert (w_r, m_r, v_r, m_sc_r, v_sc_r) == (w_blk, m_blk, v_blk, 0x3F800000, 0xFF800001)

    stats = verify_roundtrip_vectors(n_vectors=512)
    assert stats.mismatches == 0
    assert stats.max_abs_dw == 0
    assert stats.n_edge_vectors == 44
