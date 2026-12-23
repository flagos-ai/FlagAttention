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

"""Inkling launch geometry for BW1000 (gfx936, 64-lane waves, 64 KiB LDS)."""

from __future__ import annotations

from typing import NamedTuple

import triton


class LaunchConfig(NamedTuple):
    grid: tuple[int, int, int]
    tile_q: int
    tile_k: int
    q_width: int
    v_width: int
    waves: int
    sum_lanes: int
    stages: int
    pitch: int
    merge_grid: tuple[int, int, int] | None


ATTN_WAVES = 4
MERGE_WAVES = 1
LDS_BYTES = 64 * 1024


def get_launch_config(
    max_q,
    batch,
    tokens,
    heads,
    kv_heads,
    pages,
    page_size,
    dq,
    dv,
    splits,
    *,
    allow_v_tiles=False,
):
    # Keep 32 keys per softmax update to match the portable kernel's rounding order.
    tile_q = 16 if max_q <= 16 else 32
    tile_k = 32
    k_width = max(16, triton.next_power_of_2(dq))
    v_width = max(16, triton.next_power_of_2(dv))

    long_kv = pages * page_size >= 256
    single_wave = (
        long_kv
        and splits == 1
        and page_size == 16
        and dq == dv == 128
    )
    if single_wave:
        # Derive the portable reduction layout before shrinking the query tile.
        sum_lanes = 64 // tile_q
        waves, tile_q, target = 1, 16, 2
    else:
        sum_lanes = 0
        waves = ATTN_WAVES
        target = 4 if long_kv else 2

    batch_heads = batch * kv_heads
    q_tiles = triton.cdiv(max_q * (heads // kv_heads), tile_q)
    if (
        single_wave
        and allow_v_tiles
        and batch_heads * q_tiles <= 16
    ):
        v_width = 32

    tile_bytes = 2 * tile_k * (k_width + v_width)
    stages = min(target, max(1, LDS_BYTES // tile_bytes))

    # Grid Z indexes either KV splits or independent output columns, never both.
    if splits > 1:
        grid_z = splits
        # Each aligned row holds the partial outputs, maxima and sums for all splits.
        pitch = triton.cdiv(splits * (dv + 2), 4) * 4
        merge_grid = (tokens * heads, 1, 1)
    else:
        grid_z = triton.cdiv(dv, v_width)
        pitch, merge_grid = 0, None

    grid = (batch_heads, q_tiles, grid_z)
    return LaunchConfig(
        grid,
        tile_q,
        tile_k,
        k_width,
        v_width,
        waves,
        sum_lanes,
        stages,
        pitch,
        merge_grid,
    )
