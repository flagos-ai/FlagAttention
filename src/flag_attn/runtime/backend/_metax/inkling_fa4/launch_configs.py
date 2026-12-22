# Copyright 2026 FlagOS Contributors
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

"""Triton launch parameters for Inkling FA4 on MetaX C550."""

from __future__ import annotations

import triton

BLOCK_Q = 16


def get_preset(
    *,
    head_dim_q: int,
    head_dim_v: int,
    max_seqlen_q: int,
    num_splits: int,
) -> tuple[int, dict[str, int | str]]:
    """Choose the KV tile width and compiler options for the main kernel."""
    wide_heads = max(head_dim_q, head_dim_v) > 128
    block_k = 16 if wide_heads else 32

    options: dict[str, int | str] = {"num_warps": 4 if wide_heads else 2, "num_stages": 1}
    if (head_dim_q <= 128 or max(head_dim_q, head_dim_v) <= 256) and (num_splits > 1 or max_seqlen_q > 1):
        options["pipeline"] = ""
    return block_k, options


def get_combine_config(*, output_rows: int, head_dim_v: int, num_splits: int) -> tuple[int, int, int]:
    block_s = min(triton.next_power_of_2(num_splits), 128)
    dimension_limit = 16 if output_rows < 32 and num_splits >= 16 else 128
    block_d = min(triton.next_power_of_2(head_dim_v), dimension_limit)
    num_warps = min(4, triton.next_power_of_2(triton.cdiv(block_s * block_d, 4096)))
    return block_s, block_d, num_warps
