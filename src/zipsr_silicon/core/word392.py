# Copyright 2026 A2O Labs (ZipSR-Silicon Authors)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Bit-exact 392-bit (49 B) wide-word and block-128 ZipSR packing reference.

Layout per 16-parameter beat (matching `rtl/word392_packer.sv` & `rtl/word392_unpacker.sv`):
  - bits [  0..255] (32 B): 16 raw BF16 weights (little-endian uint16 lanes)
  - bits [256..319] ( 8 B): 16 m4 nibbles (lo-even / hi-odd)
  - bits [320..383] ( 8 B): 16 v4 nibbles (lo-even / hi-odd)
  - bits [384..391] ( 1 B): amortized dual FP32 block-128 scale byte
    (beats 0..3 carry little-endian m_scale bytes; beats 4..7 carry v_scale bytes)
"""

from __future__ import annotations

import random
import struct
from collections.abc import Sequence
from dataclasses import dataclass

WORD_BITS: int = 392
PADDED_WORD_BITS: int = 512
WORD_BYTES: int = 49
PARAMS_PER_WORD: int = 16
WORDS_PER_BLOCK128: int = 8
PARAMS_PER_BLOCK128: int = 128
WORDS_PER_TILE32X32: int = 64
PARAMS_PER_TILE32X32: int = 1024

SRAM_RATIO_392_TO_512: float = WORD_BITS / PADDED_WORD_BITS
SRAM_SAVING_FRAC: float = (PADDED_WORD_BITS - WORD_BITS) / PADDED_WORD_BITS
PADDING_ELIMINATED_FRAC: float = (PADDED_WORD_BITS - WORD_BITS) / WORD_BITS

_MASK_256: int = (1 << 256) - 1
_MASK_64: int = (1 << 64) - 1
_MASK_8: int = 0xFF


@dataclass(frozen=True)
class RoundTripStats:
    """Summary of bit-exact 392-bit word and block-128 round-trip verification."""

    n_vectors: int
    n_edge_vectors: int
    n_blocks128: int
    max_abs_dw: int
    mismatches: int
    sram_ratio_392_to_512: float
    sram_saving_pct: float
    padding_eliminated_pct: float


def pick_scale_byte(beat_idx: int, m_scale_u32: int, v_scale_u32: int) -> int:
    """Select the amortized scale byte for `beat_idx` (0..3 -> m_scale, 4..7 -> v_scale)."""
    b = beat_idx & 7
    if b < 4:
        return (m_scale_u32 >> (8 * b)) & _MASK_8
    return (v_scale_u32 >> (8 * (b - 4))) & _MASK_8


def pack_word392_int(
    w_bf16: int,
    m4: int,
    v4: int,
    m_scale_u32: int,
    v_scale_u32: int,
    beat_idx: int,
) -> int:
    """Pack bit-vector integers into a 392-bit integer matching `word392_packer.sv`."""
    scale_byte = pick_scale_byte(beat_idx, m_scale_u32, v_scale_u32)
    return (
        (w_bf16 & _MASK_256)
        | ((m4 & _MASK_64) << 256)
        | ((v4 & _MASK_64) << 320)
        | ((scale_byte & _MASK_8) << 384)
    )


def unpack_word392_int(word392: int) -> tuple[int, int, int, int]:
    """Unpack a 392-bit integer into `(w_bf16_u256, m4_u64, v4_u64, scale_byte_u8)`."""
    if word392 < 0 or word392 >= (1 << WORD_BITS):
        raise ValueError(f"Value outside unsigned {WORD_BITS}-bit range")
    return (
        word392 & _MASK_256,
        (word392 >> 256) & _MASK_64,
        (word392 >> 320) & _MASK_64,
        (word392 >> 384) & _MASK_8,
    )


def pack_nibbles_lo_even(vals: Sequence[int]) -> bytes:
    """Pack 16 4-bit unsigned nibbles (`0..15`) into 8 bytes (lo-even / hi-odd)."""
    if len(vals) != PARAMS_PER_WORD:
        raise ValueError(f"Expected {PARAMS_PER_WORD} nibbles, got {len(vals)}")
    out = bytearray(PARAMS_PER_WORD // 2)
    for j in range(PARAMS_PER_WORD // 2):
        lo = vals[2 * j]
        hi = vals[2 * j + 1]
        if not (0 <= lo <= 15 and 0 <= hi <= 15):
            raise ValueError(f"Nibble out of [0, 15]: lo={lo}, hi={hi}")
        out[j] = lo | (hi << 4)
    return bytes(out)


def unpack_nibbles_lo_even(raw: bytes) -> list[int]:
    """Unpack 8 bytes into 16 4-bit unsigned nibbles (lo-even / hi-odd)."""
    if len(raw) != PARAMS_PER_WORD // 2:
        raise ValueError(f"Expected {PARAMS_PER_WORD // 2} bytes, got {len(raw)}")
    out: list[int] = []
    for b in raw:
        out.append(b & 0x0F)
        out.append((b >> 4) & 0x0F)
    return out


def pack_word392(
    w_bf16_u16: Sequence[int],
    m4: Sequence[int],
    v4: Sequence[int],
    scale_share_byte: int,
) -> bytes:
    """Pack 16 BF16 weights + `m4` + `v4` + 1 scale-share byte into exact 49 B (392-bit)."""
    if len(w_bf16_u16) != PARAMS_PER_WORD:
        raise ValueError(f"Expected {PARAMS_PER_WORD} BF16 u16 weights, got {len(w_bf16_u16)}")
    if not (0 <= scale_share_byte <= 0xFF):
        raise ValueError(f"scale_share_byte out of [0, 255]: {scale_share_byte}")
    w_bytes = struct.pack("<16H", *(w & 0xFFFF for w in w_bf16_u16))
    m_bytes = pack_nibbles_lo_even(m4)
    v_bytes = pack_nibbles_lo_even(v4)
    return w_bytes + m_bytes + v_bytes + bytes((scale_share_byte,))


def unpack_word392(word: bytes) -> tuple[list[int], list[int], list[int], int]:
    """Unpack exact 49 B (392-bit) wide word into `(w_bf16_u16, m4, v4, scale_share_byte)`."""
    if len(word) != WORD_BYTES:
        raise ValueError(f"Expected {WORD_BYTES} bytes (392 bits), got {len(word)}")
    w_u16 = list(struct.unpack("<16H", word[0:32]))
    m4 = unpack_nibbles_lo_even(word[32:40])
    v4 = unpack_nibbles_lo_even(word[40:48])
    return w_u16, m4, v4, word[48]


def pack_word392_u392(
    w_bf16_u16: Sequence[int],
    m4: Sequence[int],
    v4: Sequence[int],
    scale_share_byte: int,
) -> int:
    """Bit-exact 392-bit unsigned integer matching little-endian `pack_word392`."""
    return int.from_bytes(pack_word392(w_bf16_u16, m4, v4, scale_share_byte), "little")


def unpack_word392_u392(val: int) -> tuple[list[int], list[int], list[int], int]:
    """Inverse of `pack_word392_u392`."""
    if val < 0 or val >= (1 << WORD_BITS):
        raise ValueError(f"Value outside unsigned {WORD_BITS}-bit range")
    return unpack_word392(val.to_bytes(WORD_BYTES, "little"))


def pack_block128_words(
    w_bf16_u16: Sequence[int],
    m4: Sequence[int],
    v4: Sequence[int],
    m_scale_u32: int,
    v_scale_u32: int,
) -> list[bytes]:
    """Pack one 128-parameter ZipSR block into `8 x 392-bit` (392 B) wide words."""
    if (
        len(w_bf16_u16) != PARAMS_PER_BLOCK128
        or len(m4) != PARAMS_PER_BLOCK128
        or len(v4) != PARAMS_PER_BLOCK128
    ):
        raise ValueError(f"Expected {PARAMS_PER_BLOCK128} elements per block-128")
    scale_bytes = struct.pack("<II", m_scale_u32 & 0xFFFFFFFF, v_scale_u32 & 0xFFFFFFFF)
    words: list[bytes] = []
    for k in range(WORDS_PER_BLOCK128):
        s = k * PARAMS_PER_WORD
        e = s + PARAMS_PER_WORD
        words.append(pack_word392(w_bf16_u16[s:e], m4[s:e], v4[s:e], scale_bytes[k]))
    return words


def unpack_block128_words(
    words: Sequence[bytes],
) -> tuple[list[int], list[int], list[int], int, int]:
    """Unpack `8 x 392-bit` wide words into `(w_bf16_u16, m4, v4, m_scale_u32, v_scale_u32)`."""
    if len(words) != WORDS_PER_BLOCK128:
        raise ValueError(f"Expected {WORDS_PER_BLOCK128} words per block-128, got {len(words)}")
    w_all: list[int] = []
    m_all: list[int] = []
    v_all: list[int] = []
    sc_bytes = bytearray(WORDS_PER_BLOCK128)
    for k, word in enumerate(words):
        unpacked = unpack_word392(word)
        w_all.extend(unpacked[0])
        m_all.extend(unpacked[1])
        v_all.extend(unpacked[2])
        sc_bytes[k] = unpacked[3]
    m_sc_u32, v_sc_u32 = struct.unpack("<II", bytes(sc_bytes))
    return w_all, m_all, v_all, m_sc_u32, v_sc_u32


def _build_edge_case_words() -> list[tuple[list[int], list[int], list[int], int]]:
    special_bf16 = [
        0x0000,
        0x8000,
        0x0001,
        0x8001,
        0x007F,
        0x807F,
        0x0080,
        0x8080,
        0x3F80,
        0xBF80,
        0x7F7F,
        0xFF7F,
        0x7F80,
        0xFF80,
        0x7FC0,
        0xFFC0,
    ]
    nan_payloads = [
        0x7F81,
        0xFF81,
        0x7FFF,
        0xFFFF,
        0x7FA5,
        0xFFA5,
        0x0040,
        0x8040,
        0x0055,
        0x8055,
        0x3F81,
        0xBF81,
        0x3F7F,
        0xBF7F,
        0x4000,
        0xC000,
    ]
    return [
        (special_bf16, list(range(16)), list(reversed(range(16))), 0x00),
        (nan_payloads, [0xF] * 16, [0x0] * 16, 0xFF),
        (special_bf16, [0xA, 0x5] * 8, [0x5, 0xA] * 8, 0x80),
        (nan_payloads, [0x0, 0xF] * 8, [0xF, 0x0] * 8, 0x7F),
    ]


def _check_edge_words() -> tuple[int, int, int]:
    edge_words = _build_edge_case_words()
    mismatches = 0
    max_abs_dw = 0
    for item in edge_words:
        packed = pack_word392(*item)
        got = unpack_word392(packed)
        if got != item:
            mismatches += 1
        if unpack_word392_u392(pack_word392_u392(*item)) != item:
            mismatches += 1
        max_abs_dw = max(max_abs_dw, *(abs(a - b) for a, b in zip(item[0], got[0], strict=True)))
    return len(edge_words), mismatches, max_abs_dw


def _check_special_scale_blocks(rng: random.Random) -> tuple[int, int]:
    special_scales = (
        (0x00000000, 0x80000000),
        (0x00000001, 0x80000001),
        (0x7F800000, 0xFF800000),
        (0x7FC00001, 0xFFC00042),
        (0x3F800000, 0x3DCCCCCD),
    )
    mismatches = 0
    for m_sc, v_sc in special_scales:
        ws = [rng.getrandbits(16) for _ in range(PARAMS_PER_BLOCK128)]
        ms = [rng.getrandbits(4) for _ in range(PARAMS_PER_BLOCK128)]
        vs = [rng.getrandbits(4) for _ in range(PARAMS_PER_BLOCK128)]
        if unpack_block128_words(pack_block128_words(ws, ms, vs, m_sc, v_sc)) != (
            ws,
            ms,
            vs,
            m_sc,
            v_sc,
        ):
            mismatches += 1
    return len(special_scales), mismatches


def _check_edge_words_and_blocks(rng: random.Random) -> tuple[int, int, int, int]:
    n_words, mm_w, dw = _check_edge_words()
    n_blks, mm_b = _check_special_scale_blocks(rng)
    return n_words + n_blks * WORDS_PER_BLOCK128, n_blks, mm_w + mm_b, dw


def _check_one_random_word(rng: random.Random, check_dw: bool) -> tuple[int, int]:
    raw_w = rng.randbytes(32)
    raw_m = rng.randbytes(8)
    raw_v = rng.randbytes(8)
    sb = rng.getrandbits(8)
    w_u16 = list(struct.unpack("<16H", raw_w))
    packed = pack_word392(w_u16, unpack_nibbles_lo_even(raw_m), unpack_nibbles_lo_even(raw_v), sb)
    mm = 0 if packed == (raw_w + raw_m + raw_v + bytes((sb,))) else 1
    if not check_dw:
        return mm, 0
    uw = unpack_word392(packed)[0]
    return mm, max(abs(a - b) for a, b in zip(w_u16, uw, strict=True))


def _check_random_words(rng: random.Random, count: int) -> tuple[int, int, int]:
    mismatches = 0
    max_abs_dw = 0
    blocks = 0
    for i in range(count):
        mm, dw = _check_one_random_word(rng, i < 2048)
        mismatches += mm
        max_abs_dw = max(max_abs_dw, dw)
        if i >= 2048 and i % WORDS_PER_BLOCK128 == 0:
            blocks += 1
    return blocks, mismatches, max_abs_dw


def verify_roundtrip_vectors(n_vectors: int = 10_000, seed: int = 20261227) -> RoundTripStats:
    """Verify bit-exact 392-bit word and block-128 pack/unpack round-trip."""
    if n_vectors < 64:
        raise ValueError(f"Expected n_vectors >= 64, got {n_vectors}")
    rng = random.Random(seed)
    n_edge, edge_blks, mm_e, dw_e = _check_edge_words_and_blocks(rng)
    rem = max(0, n_vectors - n_edge)
    rand_blks, mm_r, dw_r = _check_random_words(rng, rem)
    return RoundTripStats(
        n_vectors=n_vectors,
        n_edge_vectors=n_edge,
        n_blocks128=edge_blks + rand_blks,
        max_abs_dw=max(dw_e, dw_r),
        mismatches=mm_e + mm_r,
        sram_ratio_392_to_512=SRAM_RATIO_392_TO_512,
        sram_saving_pct=round(100.0 * SRAM_SAVING_FRAC, 4),
        padding_eliminated_pct=round(100.0 * PADDING_ELIMINATED_FRAC, 4),
    )
