# Copyright 2026 A2O Labs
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
"""Unified pure-stdlib golden mathematical reference entrypoint for ZipSR-Silicon."""

from __future__ import annotations

import dataclasses
from typing import Any

from zipsr_silicon.core.bf16_sr import verify_bf16_sr_contracts
from zipsr_silicon.core.dyn4_sr import verify_divfree_contracts
from zipsr_silicon.core.prng import compare_prng_vs_lfsr, verify_wang_asymmetry
from zipsr_silicon.core.word392 import verify_roundtrip_vectors


def run_golden_self_check(n_vectors: int = 1024, prng_steps: int = 512) -> dict[str, Any]:
    """Run all Layer-0 bit-exact golden reference contracts using Python stdlib only."""
    word = verify_roundtrip_vectors(n_vectors=n_vectors)
    bf16 = verify_bf16_sr_contracts()
    dyn4 = verify_divfree_contracts()
    wang_asym = verify_wang_asymmetry()
    prng_rows = compare_prng_vs_lfsr(n_steps=prng_steps, n_lanes=16)
    lfsr_spike = any(
        r["generator"] == "lfsr30_shift1" and r["adj_joint_drop_spike_vs_001"] > 3.0
        for r in prng_rows
    )
    ok = bool(
        word.mismatches == 0
        and word.max_abs_dw == 0
        and bf16["all_pass"]
        and dyn4["all_pass"]
        and wang_asym["all_pass"]
        and lfsr_spike
    )
    return {
        "ok": ok,
        "word392": dataclasses.asdict(word),
        "bf16_sr": bf16,
        "dyn4_sr": dyn4,
        "wang_asymmetry": wang_asym,
        "prng": prng_rows,
    }
