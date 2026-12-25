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

"""Ascend Triton implementation of the HY3 BF16 decode formats.

The kernels cover both MTP=1 and MTP>=2: the page gather, the QK and PV
producers, and the finalize/reduce tail in ``decode/mtp_reduce.py``. The host side builds
the task maps, prepares the workspace and launches the phases.

The ``static`` and ``dynamic`` wrappers import these implementations directly.
Backend entry points are registered only in ``_ascend/__init__.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import torch
import triton
import triton.language as tl
import triton.experimental.tle as tle  # noqa: F401
from triton.compiler.errors import CompilationError, MLIRCompilationError
from triton.experimental.tle.language import raw
from triton.experimental.tle.language.dsa import (
    tile_alloc,
    tile_copy,
    tile_to_tensor,
)
from triton.experimental.tle.language.dsa.ascend import (
    PIPE,
    sync_block_set,
    sync_block_wait,
)
from triton.experimental.tle.raw import dialect
from triton.experimental.tle.raw.cann.runtime import _find_ccec, _find_llvm_link

from .launch import (
    _ENTER_CALLS,
    _EXIT_CALLS,
    _get_raw_stream,
    cached_launch,
    resolve_launcher,
)
from .mtp_reduce import (
    _bf16_mtp_finalize_groups_kernel,
    _bf16_mtp_finalize_kernel,
    _bf16_mtp_reduce_splits_kernel,
)


HAS_TLE = False
USE_TLE = False
# 64 tokens per KV page, so a split covers PAGES_PER_SPLIT * 64 tokens.
PAGES_PER_SPLIT = 8
# Candidate MTP1 split sizes, in 64-token pages. Longer splits amortize program
# overhead but add tail-page work; limit candidates to bound L1 scratch use.
PAGES_PER_SPLIT_CHOICES = (8, 16, 32)
# Relative program and per-page costs used by the MTP1 split-size model.
# Both weights use microsecond units; only their ratio affects selection.
PRODUCER_PROGRAM_COST_US = 0.133
PRODUCER_PAGE_COST_US = 0.0522
# Pages combined in one MTP1 PV dot. The gather kernel places them in a
# contiguous scratch operand while QK continues to read the paged cache.
PAGES_PER_DOT = 8
SPLITS_PER_REDUCTION = 32
RAW_TILE_TOKENS = 512
_RAW_SOURCE = Path(__file__).with_name("raw_gather_pages.cpp")


@lru_cache(maxsize=1)
def _raw_toolchain_available() -> bool:
    if not _RAW_SOURCE.is_file():
        return False
    try:
        _find_llvm_link(_find_ccec())
    except RuntimeError:
        return False
    return True


def _supports_raw_decode(inputs) -> bool:
    if inputs.q.dtype != torch.bfloat16:
        return False
    if inputs.k_cache.shape[1] != 64 or inputs.k_cache.shape[3] != 128:
        return False
    for cache in (inputs.k_cache, inputs.v_cache):
        strides = cache.stride()
        if (
            strides[3] != 1
            or cache.data_ptr() % 32 != 0
            or not (128 <= strides[1] <= 65535)
            or any(stride % 16 != 0 for stride in strides[:3])
        ):
            return False
    return True


@lru_cache(maxsize=16)
def _zero_page(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    zeros = torch.zeros((64, 128), dtype=dtype, device=device)
    torch.npu.synchronize(device)
    return zeros


if _RAW_SOURCE.is_file():
    @dialect(
        name="cann",
        file=str(_RAW_SOURCE),
        extern_func_name="hy3_gather_pages_bf16",
        pipeline={"core": "cube", "pipe": "PIPE_MTE2"},
    )
    def _gather_pages(*args):
        ...
else:
    _gather_pages = None


@triton.jit
def _load_pages(
    source,
    page_ids,
    zeros,
    end,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
):
    return raw.call(
        _gather_pages,
        [
            source,
            page_ids,
            zeros,
            tl.full((), TILE, tl.int64),
            tl.full((), WIDTH, tl.int64),
            tl.full((), PAGE_STRIDE, tl.int64),
            tl.full((), ROW_STRIDE, tl.int64),
            tl.full((), 0, tl.int64),
            end.to(tl.int64),
            tl.full((TILE, WIDTH), 0, tl.bfloat16),
        ],
        output_indices=[9],
    )


@triton.jit
def _bf16_mtp1_raw_kernel(
    TASK_MAP,
    Q,
    K,
    V,
    BLOCK_IDS,
    KV_LENS,
    ZEROS,
    SPLIT_OUT,
    SPLIT_LSE,
    OUT,
    CACHE_ROWS: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    D: tl.constexpr,
    TILE: tl.constexpr,
    TILES_PER_SPLIT: tl.constexpr,
    Q_SB: tl.constexpr,
    Q_SH: tl.constexpr,
    K_SBLOCK: tl.constexpr,
    K_STOKEN: tl.constexpr,
    K_SHEAD: tl.constexpr,
    V_SBLOCK: tl.constexpr,
    V_STOKEN: tl.constexpr,
    V_SHEAD: tl.constexpr,
    BID_SB: tl.constexpr,
    SO_SB: tl.constexpr,
    SO_SP: tl.constexpr,
    SO_SH: tl.constexpr,
    SL_SB: tl.constexpr,
    SL_SP: tl.constexpr,
    O_SB: tl.constexpr,
    O_SH: tl.constexpr,
    USE_TASK_MAP: tl.constexpr,
    DIRECT_OUTPUT: tl.constexpr,
):
    if USE_TASK_MAP:
        task = tl.program_id(0) * 3
        batch = tl.load(TASK_MAP + task)
        hkv = tl.load(TASK_MAP + task + 1)
        split_id = tl.load(TASK_MAP + task + 2)
    else:
        batch = tl.program_id(0)
        hkv = tl.program_id(1)
        split_id = tl.program_id(2)

    seq_len = tl.load(KV_LENS + batch)
    split_start = split_id * (TILES_PER_SPLIT * TILE)
    if split_start >= seq_len:
        return

    q_ptr = tl.make_block_ptr(
        base=Q + batch * Q_SB + hkv * HEADS_PER_GROUP * Q_SH,
        shape=(HEADS_PER_GROUP, D),
        strides=(Q_SH, 1),
        offsets=(0, 0),
        block_shape=(HEADS_PER_GROUP, D),
        order=(1, 0),
    )
    q = tl.load(q_ptr)

    k_src = tl.make_block_ptr(
        K + hkv.to(tl.int64) * K_SHEAD,
        (CACHE_ROWS, D),
        (K_STOKEN, 1),
        (0, 0),
        (TILE, D),
        (1, 0),
    )
    v_src = tl.make_block_ptr(
        V + hkv.to(tl.int64) * V_SHEAD,
        (CACHE_ROWS, D),
        (V_STOKEN, 1),
        (0, 0),
        (TILE, D),
        (1, 0),
    )
    zero_page = tl.make_block_ptr(ZEROS, (64, D), (D, 1), (0, 0), (64, D), (1, 0))
    scale = tl.rsqrt(tl.full((), D, tl.float32)) * 1.4426950408889634
    offs_n = tl.arange(0, TILE)
    pages_per_tile: tl.constexpr = TILE // 64
    table_base = BLOCK_IDS + batch.to(tl.int64) * BID_SB

    if TILES_PER_SPLIT == 1:
        first_page = split_start // 64
        valid_end = tl.minimum(TILE, seq_len - split_start)
        page_ids = tl.make_block_ptr(
            table_base,
            (TABLE_WIDTH, 1),
            (1, 1),
            (first_page, 0),
            (pages_per_tile, 1),
            (1, 0),
        )
        key = _load_pages(k_src, page_ids, zero_page, valid_end, D, TILE, K_SBLOCK, K_STOKEN)
        scores = tl.dot(q, tl.trans(key)) * scale
        value = _load_pages(v_src, page_ids, zero_page, valid_end, D, TILE, V_SBLOCK, V_STOKEN)
        scores = tl.where((offs_n < valid_end)[None, :], scores, -float("inf"))
        row_max = tl.max(scores, 1)
        p = tl.exp2(scores - row_max[:, None])
        split_sum = tl.sum(p, 1)
        acc = tl.dot(p.to(tl.bfloat16), value)
    else:
        row_max = tl.full((HEADS_PER_GROUP,), -1.0e30, tl.float32)
        split_sum = tl.zeros((HEADS_PER_GROUP,), tl.float32)
        acc = tl.zeros((HEADS_PER_GROUP, D), tl.float32)
        split_end = tl.minimum(split_start + TILES_PER_SPLIT * TILE, seq_len)
        for tile_idx in tl.static_range(0, TILES_PER_SPLIT):
            tile_start = split_start + tile_idx * TILE
            if tile_start < split_end:
                first_page = tile_start // 64
                valid_end = tl.minimum(TILE, split_end - tile_start)
                page_ids = tl.make_block_ptr(
                    table_base,
                    (TABLE_WIDTH, 1),
                    (1, 1),
                    (first_page, 0),
                    (pages_per_tile, 1),
                    (1, 0),
                )
                key = _load_pages(k_src, page_ids, zero_page, valid_end, D, TILE, K_SBLOCK, K_STOKEN)
                scores = tl.dot(q, tl.trans(key)) * scale
                value = _load_pages(v_src, page_ids, zero_page, valid_end, D, TILE, V_SBLOCK, V_STOKEN)
                scores = tl.where((offs_n < valid_end)[None, :], scores, -float("inf"))
                next_max = tl.maximum(row_max, tl.max(scores, 1))
                rescale = tl.exp2(row_max - next_max)
                p = tl.exp2(scores - next_max[:, None])
                split_sum = split_sum * rescale + tl.sum(p, 1)
                acc = tl.dot(p.to(tl.bfloat16), value, acc * rescale[:, None])
                row_max = next_max

    partial = acc / tl.where(split_sum > 0.0, split_sum, 1.0)[:, None]
    offs_h = tl.arange(0, HEADS_PER_GROUP)
    offs_d = tl.arange(0, D)
    hq = hkv * HEADS_PER_GROUP + offs_h
    if DIRECT_OUTPUT:
        tl.store(OUT + batch * O_SB + hq[:, None] * O_SH + offs_d[None, :], partial)
    else:
        tl.store(
            SPLIT_OUT + batch * SO_SB + split_id * SO_SP + hq[:, None] * SO_SH + offs_d[None, :],
            partial,
        )
        tl.store(
            SPLIT_LSE + batch * SL_SB + split_id * SL_SP + hq,
            tl.log2(split_sum) + row_max,
        )


@triton.jit
def _bf16_mtp1_bucket_raw_kernel(
    TASK_MAP,
    Q,
    K,
    V,
    BLOCK_IDS,
    KV_LENS,
    ZEROS,
    SPLIT_OUT,
    SPLIT_LSE,
    OUT,
    KV_ROWS: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    D: tl.constexpr,
    TILE: tl.constexpr,
    MAX_TASKS: tl.constexpr,
    Q_SB: tl.constexpr,
    Q_SH: tl.constexpr,
    K_SBLOCK: tl.constexpr,
    K_STOKEN: tl.constexpr,
    K_SHEAD: tl.constexpr,
    V_SBLOCK: tl.constexpr,
    V_STOKEN: tl.constexpr,
    V_SHEAD: tl.constexpr,
    BID_SB: tl.constexpr,
    H_Q: tl.constexpr,
    O_SB: tl.constexpr,
    O_SH: tl.constexpr,
):
    """20-CTA persistent bucketed MTP1 decode with direct-output fast path."""
    cta = tl.program_id(0)
    offs_h = tl.arange(0, HEADS_PER_GROUP)
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, TILE)
    scale = tl.rsqrt(tl.full((), D, tl.float32)) * 1.4426950408889634

    slot = 0
    has_task = True
    while (slot < MAX_TASKS) & has_task:
        base = (cta * MAX_TASKS + slot) * 6
        batch = tl.load(TASK_MAP + base + 0)
        has_task = batch >= 0
        if has_task:
            hkv = tl.load(TASK_MAP + base + 1)
            first_page = tl.load(TASK_MAP + base + 2)
            num_pages = tl.load(TASK_MAP + base + 3)
            chunk_id = tl.load(TASK_MAP + base + 4)
            is_only = tl.load(TASK_MAP + base + 5)

            seq_len = tl.load(KV_LENS + batch)
            hq = hkv * HEADS_PER_GROUP + offs_h
            q = tl.load(Q + batch * Q_SB + hq[:, None] * Q_SH + offs_d[None, :])

            row_max = tl.full((HEADS_PER_GROUP,), -float("inf"), tl.float32)
            split_sum = tl.zeros((HEADS_PER_GROUP,), tl.float32)
            split_acc = tl.zeros((HEADS_PER_GROUP, D), tl.float32)

            p_off = 0
            TILE_PAGES: tl.constexpr = TILE // 64
            while p_off < num_pages:
                cur_page = first_page + p_off
                rem_tokens = seq_len - cur_page * 64
                tile_pages = tl.minimum(TILE_PAGES, num_pages - p_off)
                end = tl.minimum(tile_pages * 64, rem_tokens)
                page_ids = tl.make_block_ptr(
                    base=BLOCK_IDS + batch * BID_SB,
                    shape=(cur_page + TILE_PAGES, 1),
                    strides=(1, 1),
                    offsets=(cur_page, 0),
                    block_shape=(TILE_PAGES, 1),
                    order=(1, 0),
                )
                k = _load_pages(K + hkv * K_SHEAD, page_ids, ZEROS, end, D, TILE, K_SBLOCK, K_STOKEN)
                scores = tl.dot(q, tl.trans(k)) * scale
                scores = tl.where(offs_t[None, :] < end, scores, -float("inf"))
                tile_max = tl.max(scores, axis=1)
                new_max = tl.maximum(row_max, tile_max)
                rescale = tl.exp2(row_max - new_max)
                p = tl.exp2(scores - new_max[:, None])
                v = _load_pages(V + hkv * V_SHEAD, page_ids, ZEROS, end, D, TILE, V_SBLOCK, V_STOKEN)
                split_sum = split_sum * rescale + tl.sum(p, axis=1)
                split_acc = split_acc * rescale[:, None] + tl.dot(p.to(tl.bfloat16), v)
                row_max = new_max
                p_off += TILE_PAGES

            partial = split_acc / split_sum[:, None]
            if is_only == 1:
                tl.store(OUT + batch * O_SB + hq[:, None] * O_SH + offs_d[None, :], partial.to(tl.bfloat16))
            else:
                so_row = (batch * 20 + chunk_id) * H_Q + hq
                tl.store(SPLIT_OUT + so_row[:, None] * D + offs_d[None, :], partial)
                tl.store(SPLIT_LSE + so_row, row_max + tl.log2(split_sum))
        slot += 1


@triton.jit
def _bf16_mtp1_flatten_tiles_kernel(
    TASK_MAP,
    KV_LENS,
    TILE_MAP,
    TILE_COUNTS,
    MAX_TASKS: tl.constexpr,
    MAX_TILES: tl.constexpr,
    TILE_PAGES: tl.constexpr,
):
    """Flatten per-CTA tasks into a continuous tile queue for non-draining RING=2 pipelining."""
    cta = tl.program_id(0)
    slot = 0
    t_idx = 0
    has_task = True
    while (slot < MAX_TASKS) & has_task:
        base = (cta * MAX_TASKS + slot) * 6
        batch = tl.load(TASK_MAP + base + 0)
        if batch < 0:
            has_task = False
        else:
            hkv = tl.load(TASK_MAP + base + 1)
            first_page = tl.load(TASK_MAP + base + 2)
            num_pages = tl.load(TASK_MAP + base + 3)
            chunk_id = tl.load(TASK_MAP + base + 4)
            is_only = tl.load(TASK_MAP + base + 5)
            seq_len = tl.load(KV_LENS + batch)
            num_tiles = (num_pages + TILE_PAGES - 1) // TILE_PAGES
            t = 0
            while t < num_tiles:
                p_off = t * TILE_PAGES
                cur_page = first_page + p_off
                rem_tokens = seq_len - cur_page * 64
                tile_pages = tl.minimum(TILE_PAGES, num_pages - p_off)
                end = tl.minimum(tile_pages * 64, rem_tokens)
                flags = (1 if t == 0 else 0) + (2 if t == num_tiles - 1 else 0) + (4 if is_only == 1 else 0)
                if t_idx < MAX_TILES:
                    tbase = (cta * MAX_TILES + t_idx) * 6
                    tl.store(TILE_MAP + tbase + 0, batch)
                    tl.store(TILE_MAP + tbase + 1, hkv)
                    tl.store(TILE_MAP + tbase + 2, cur_page)
                    tl.store(TILE_MAP + tbase + 3, end)
                    tl.store(TILE_MAP + tbase + 4, chunk_id)
                    tl.store(TILE_MAP + tbase + 5, flags)
                    t_idx += 1
                t += 1
        slot += 1
    tl.store(TILE_COUNTS + cta, t_idx)


@triton.jit
def _bf16_mtp1_bucket_manual_cv_kernel(
    TILE_MAP,
    TILE_COUNTS,
    Q,
    K,
    V,
    BLOCK_IDS,
    ZEROS,
    SPLIT_OUT,
    SPLIT_LSE,
    OUT,
    SWORK,
    PWORK,
    PVWORK,
    KV_ROWS: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    D: tl.constexpr,
    TILE: tl.constexpr,
    MAX_TILES: tl.constexpr,
    Q_SB: tl.constexpr,
    Q_SH: tl.constexpr,
    K_SBLOCK: tl.constexpr,
    K_STOKEN: tl.constexpr,
    K_SHEAD: tl.constexpr,
    V_SBLOCK: tl.constexpr,
    V_STOKEN: tl.constexpr,
    V_SHEAD: tl.constexpr,
    BID_SB: tl.constexpr,
    H_Q: tl.constexpr,
    O_SB: tl.constexpr,
    O_SH: tl.constexpr,
):
    """20-CTA persistent bucketed MTP1 decode with continuous cross-task RING=2 Cube/Vector pipeline."""
    cta = tl.program_id(0)
    cta_tiles = tl.load(TILE_COUNTS + cta)
    if cta_tiles <= 0:
        return

    offs_h = tl.arange(0, HEADS_PER_GROUP)
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, TILE)
    scale = tl.rsqrt(tl.full((), D, tl.float32)) * 1.4426950408889634
    TILE_PAGES: tl.constexpr = TILE // 64
    RING: tl.constexpr = 2

    with tle.scope(core_mode="cube"):
        for r in tl.static_range(RING):
            sync_block_set("cube", "vector", RING + r, PIPE.PIPE_MTE2, PIPE.PIPE_MTE3)
    with tle.scope(core_mode="vector"):
        for r in tl.static_range(RING):
            sync_block_set("vector", "cube", r, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
            sync_block_set("vector", "cube", 2 * RING + r, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)

    row_max = tl.full((HEADS_PER_GROUP,), -float("inf"), tl.float32)
    split_sum = tl.zeros((HEADS_PER_GROUP,), tl.float32)
    split_acc = tl.zeros((HEADS_PER_GROUP, D), tl.float32)
    previous_rescale = tl.zeros((HEADS_PER_GROUP,), tl.float32)
    previous_sum = tl.zeros((HEADS_PER_GROUP,), tl.float32)
    previous_lse = tl.zeros((HEADS_PER_GROUP,), tl.float32)
    q_loaded = False
    q = tl.zeros((HEADS_PER_GROUP, D), tl.bfloat16)

    for tick in range(cta_tiles + 1):
        ring = tick % RING
        prev = tick - 1
        pring = prev % RING
        with tle.scope(core_mode="cube"):
            if tick < cta_tiles:
                tbase = (cta * MAX_TILES + tick) * 6
                batch = tl.load(TILE_MAP + tbase + 0)
                hkv = tl.load(TILE_MAP + tbase + 1)
                cur_page = tl.load(TILE_MAP + tbase + 2)
                end = tl.load(TILE_MAP + tbase + 3)
                flags = tl.load(TILE_MAP + tbase + 5)
                if ((flags & 1) != 0) | (not q_loaded):
                    hq = hkv * HEADS_PER_GROUP + offs_h
                    q = tl.load(Q + batch * Q_SB + hq[:, None] * Q_SH + offs_d[None, :])
                    q_loaded = True
                sync_block_wait("vector", "cube", ring, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
                page_ids = tl.make_block_ptr(
                    base=BLOCK_IDS + batch * BID_SB,
                    shape=(cur_page + TILE_PAGES, 1),
                    strides=(1, 1),
                    offsets=(cur_page, 0),
                    block_shape=(TILE_PAGES, 1),
                    order=(1, 0),
                )
                k = _load_pages(K + hkv * K_SHEAD, page_ids, ZEROS, end, D, TILE, K_SBLOCK, K_STOKEN)
                score = tl.dot(q, tl.trans(k))
                sb = tl.make_block_ptr(
                    SWORK + (cta * RING + ring) * HEADS_PER_GROUP * TILE,
                    (HEADS_PER_GROUP, TILE),
                    (TILE, 1),
                    (0, 0),
                    (HEADS_PER_GROUP, TILE),
                    (1, 0),
                )
                tl.store(sb, score)
                sync_block_set("cube", "vector", ring, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            if tick > 0:
                ptbase = (cta * MAX_TILES + prev) * 6
                pbatch = tl.load(TILE_MAP + ptbase + 0)
                phkv = tl.load(TILE_MAP + ptbase + 1)
                pcur_page = tl.load(TILE_MAP + ptbase + 2)
                pend = tl.load(TILE_MAP + ptbase + 3)
                sync_block_wait("vector", "cube", RING + pring, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                sync_block_wait("vector", "cube", 2 * RING + pring, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
                pb = tl.make_block_ptr(
                    PWORK + (cta * RING + pring) * HEADS_PER_GROUP * TILE,
                    (HEADS_PER_GROUP, TILE),
                    (TILE, 1),
                    (0, 0),
                    (HEADS_PER_GROUP, TILE),
                    (1, 0),
                )
                p = tl.load(pb)
                ppage_ids = tl.make_block_ptr(
                    base=BLOCK_IDS + pbatch * BID_SB,
                    shape=(pcur_page + TILE_PAGES, 1),
                    strides=(1, 1),
                    offsets=(pcur_page, 0),
                    block_shape=(TILE_PAGES, 1),
                    order=(1, 0),
                )
                v = _load_pages(V + phkv * V_SHEAD, ppage_ids, ZEROS, pend, D, TILE, V_SBLOCK, V_STOKEN)
                pv = tl.dot(p, v)
                pvdst = tl.make_block_ptr(
                    PVWORK + (cta * RING + pring) * HEADS_PER_GROUP * D,
                    (HEADS_PER_GROUP, D),
                    (D, 1),
                    (0, 0),
                    (HEADS_PER_GROUP, D),
                    (1, 0),
                )
                tl.store(pvdst, pv)
                sync_block_set("cube", "vector", RING + pring, PIPE.PIPE_MTE2, PIPE.PIPE_MTE3)
                sync_block_set("cube", "vector", 2 * RING + pring, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

        current_rescale = tl.zeros((HEADS_PER_GROUP,), tl.float32)
        current_sum = tl.zeros((HEADS_PER_GROUP,), tl.float32)
        current_lse = tl.zeros((HEADS_PER_GROUP,), tl.float32)
        with tle.scope(core_mode="vector"):
            if tick < cta_tiles:
                tbase = (cta * MAX_TILES + tick) * 6
                end = tl.load(TILE_MAP + tbase + 3)
                flags = tl.load(TILE_MAP + tbase + 5)
                if (flags & 1) != 0:
                    row_max = tl.full((HEADS_PER_GROUP,), -float("inf"), tl.float32)
                    split_sum = tl.zeros((HEADS_PER_GROUP,), tl.float32)
                sync_block_wait("cube", "vector", ring, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                sync_block_wait("cube", "vector", RING + ring, PIPE.PIPE_MTE2, PIPE.PIPE_MTE3)
                sb = tl.make_block_ptr(
                    SWORK + (cta * RING + ring) * HEADS_PER_GROUP * TILE,
                    (HEADS_PER_GROUP, TILE),
                    (TILE, 1),
                    (0, 0),
                    (HEADS_PER_GROUP, TILE),
                    (1, 0),
                )
                scores = tl.load(sb) * scale
                scores = tl.where(offs_t[None, :] < end, scores, -float("inf"))
                tile_max = tl.max(scores, axis=1)
                new_max = tl.maximum(row_max, tile_max)
                rescale = tl.exp2(row_max - new_max)
                p = tl.exp2(scores - new_max[:, None])
                split_sum = split_sum * rescale + tl.sum(p, axis=1)
                row_max = new_max
                current_rescale = rescale
                current_sum = split_sum
                if (flags & 2) != 0:
                    current_lse = row_max + tl.log2(split_sum)
                pb = tl.make_block_ptr(
                    PWORK + (cta * RING + ring) * HEADS_PER_GROUP * TILE,
                    (HEADS_PER_GROUP, TILE),
                    (TILE, 1),
                    (0, 0),
                    (HEADS_PER_GROUP, TILE),
                    (1, 0),
                )
                tl.store(pb, p.to(tl.bfloat16))
                sync_block_set("vector", "cube", ring, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
                sync_block_set("vector", "cube", RING + ring, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            if tick > 0:
                ptbase = (cta * MAX_TILES + prev) * 6
                pbatch = tl.load(TILE_MAP + ptbase + 0)
                phkv = tl.load(TILE_MAP + ptbase + 1)
                pchunk_id = tl.load(TILE_MAP + ptbase + 4)
                pflags = tl.load(TILE_MAP + ptbase + 5)
                if (pflags & 1) != 0:
                    split_acc = tl.zeros((HEADS_PER_GROUP, D), tl.float32)
                sync_block_wait("cube", "vector", 2 * RING + pring, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                pvsrc = tl.make_block_ptr(
                    PVWORK + (cta * RING + pring) * HEADS_PER_GROUP * D,
                    (HEADS_PER_GROUP, D),
                    (D, 1),
                    (0, 0),
                    (HEADS_PER_GROUP, D),
                    (1, 0),
                )
                pv = tl.load(pvsrc)
                split_acc = split_acc * previous_rescale[:, None] + pv
                sync_block_set("vector", "cube", 2 * RING + pring, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
                if (pflags & 2) != 0:
                    partial = split_acc / previous_sum[:, None]
                    hq = phkv * HEADS_PER_GROUP + offs_h
                    if (pflags & 4) != 0:
                        tl.store(OUT + pbatch * O_SB + hq[:, None] * O_SH + offs_d[None, :], partial.to(tl.bfloat16))
                    else:
                        so_row = (pbatch * 20 + pchunk_id) * H_Q + hq
                        tl.store(SPLIT_OUT + so_row[:, None] * D + offs_d[None, :], partial)
                        tl.store(SPLIT_LSE + so_row, previous_lse)
        previous_rescale = current_rescale
        previous_sum = current_sum
        previous_lse = current_lse

    with tle.scope(core_mode="cube"):
        for r in tl.static_range(RING):
            sync_block_wait("vector", "cube", r, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
            sync_block_wait("vector", "cube", 2 * RING + r, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
    with tle.scope(core_mode="vector"):
        for r in tl.static_range(RING):
            sync_block_wait("cube", "vector", RING + r, PIPE.PIPE_MTE2, PIPE.PIPE_MTE3)


@triton.jit
def _bf16_mtp1_assign_bucket_kernel(
    KV_LENS,
    TASK_MAP,
    REDUCE_PAIRS,
    REDUCE_COUNT,
    B: tl.constexpr,
    H_KV: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    MAX_TASKS: tl.constexpr,
):
    """Build 20-CTA balanced dynamic task map and compact reduce_pairs on device."""
    if tl.program_id(0) != 0:
        return
    total_pages = 0
    min_pages = 1 << 30
    max_pages = 0
    bi = 0
    while bi < B:
        l = tl.load(KV_LENS + bi)
        p = (l + 63) // 64
        total_pages += p
        if p > 0:
            if p < min_pages:
                min_pages = p
            if p > max_pages:
                max_pages = p
        bi += 1

    if total_pages == 0:
        tl.store(REDUCE_COUNT, 0)
        cta = 0
        while cta < NUM_CTAS:
            tl.store(TASK_MAP + cta * MAX_TASKS * 6, -1)
            cta += 1
        return

    task_overhead = 6 if min_pages < 16 else 0
    avg_pages = (total_pages * H_KV + NUM_CTAS - 1) // NUM_CTAS
    if avg_pages < 1:
        avg_pages = 1
    total_cost = 0
    bi = 0
    while bi < B:
        l = tl.load(KV_LENS + bi)
        p = (l + 63) // 64
        if p > 0:
            est_chunks = (p + avg_pages - 1) // avg_pages if task_overhead > 0 else 1
            total_cost += p + task_overhead * est_chunks
        bi += 1
    total_pages_all = total_pages * H_KV
    total_cost_all = total_cost * H_KV
    rem_pages = total_pages_all
    cost_per_cta = (total_cost_all + NUM_CTAS - 1) // NUM_CTAS
    if cost_per_cta < 1:
        cost_per_cta = 1

    cta = 0
    rem_cost = cost_per_cta
    slot = 0
    rp_idx = 0
    h = 0
    while h < H_KV:
        bi = 0
        while bi < B:
            l = tl.load(KV_LENS + bi)
            p_total = (l + 63) // 64
            if p_total > 0:
                advance = False
                if (max_pages <= 16) & (total_pages_all <= 640):
                    if (rem_cost < p_total + task_overhead) & (cta + 1 < NUM_CTAS):
                        advance = True
                elif task_overhead > 0:
                    if (p_total + task_overhead <= cost_per_cta) & (rem_cost < p_total + task_overhead) & (cta + 1 < NUM_CTAS):
                        if (rem_cost <= task_overhead) | (p_total <= 16):
                            advance = True
                if advance:
                    if slot < MAX_TASKS:
                        tl.store(TASK_MAP + (cta * MAX_TASKS + slot) * 6, -1)
                    cta += 1
                    if (max_pages > 16) & (task_overhead > 0):
                        rem_ctas = NUM_CTAS - cta
                        rem_cost = (rem_pages + rem_ctas - 1) // rem_ctas + task_overhead
                    else:
                        rem_cost = cost_per_cta
                    slot = 0

                p_left = p_total
                first_p = 0
                chunk = 0
                while p_left > 0:
                    if (rem_cost <= task_overhead) & (cta + 1 < NUM_CTAS):
                        if slot < MAX_TASKS:
                            tl.store(TASK_MAP + (cta * MAX_TASKS + slot) * 6, -1)
                        cta += 1
                        if (max_pages > 16) & (task_overhead > 0):
                            rem_ctas = NUM_CTAS - cta
                            rem_cost = (rem_pages + rem_ctas - 1) // rem_ctas + task_overhead
                        else:
                            rem_cost = cost_per_cta
                        slot = 0
                    avail = rem_cost - task_overhead
                    if avail < 1:
                        avail = 1
                    take = p_left
                    if cta < NUM_CTAS - 1:
                        if avail < p_left:
                            take = avail
                    is_only = 1 if ((chunk == 0) & (take == p_left)) else 0
                    if slot < MAX_TASKS - 1:
                        base = (cta * MAX_TASKS + slot) * 6
                        tl.store(TASK_MAP + base + 0, bi)
                        tl.store(TASK_MAP + base + 1, h)
                        tl.store(TASK_MAP + base + 2, first_p)
                        tl.store(TASK_MAP + base + 3, take)
                        tl.store(TASK_MAP + base + 4, chunk)
                        tl.store(TASK_MAP + base + 5, is_only)
                        slot += 1
                    first_p += take
                    p_left -= take
                    rem_pages -= take
                    rem_cost -= take + (task_overhead if chunk == 0 else 0)
                    chunk += 1
                if chunk > 1:
                    rbase = rp_idx * 3
                    tl.store(REDUCE_PAIRS + rbase + 0, bi)
                    tl.store(REDUCE_PAIRS + rbase + 1, h)
                    tl.store(REDUCE_PAIRS + rbase + 2, chunk)
                    rp_idx += 1
            bi += 1
        h += 1

    if slot < MAX_TASKS:
        tl.store(TASK_MAP + (cta * MAX_TASKS + slot) * 6, -1)
    cta += 1
    while cta < NUM_CTAS:
        tl.store(TASK_MAP + cta * MAX_TASKS * 6, -1)
        cta += 1
    tl.store(REDUCE_COUNT, rp_idx)


@triton.jit
def _bf16_mtp1_bucket_finalize_kernel(
    SPLIT_OUT,
    SPLIT_LSE,
    REDUCE_PAIRS,
    REDUCE_COUNT,
    OUT,
    HPG: tl.constexpr,
    H_Q: tl.constexpr,
    D: tl.constexpr,
    O_SB: tl.constexpr,
    O_SH: tl.constexpr,
):
    """Persistent merge for only the (batch, hkv) pairs with >1 chunk."""
    n_rp = tl.load(REDUCE_COUNT)
    if n_rp <= 0:
        return
    offs_h = tl.arange(0, HPG)
    offs_d = tl.arange(0, D)
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    while pid < n_rp:
        batch = tl.load(REDUCE_PAIRS + pid * 3 + 0)
        hkv = tl.load(REDUCE_PAIRS + pid * 3 + 1)
        nchunks = tl.load(REDUCE_PAIRS + pid * 3 + 2)
        hq = hkv * HPG + offs_h
        running_max = tl.full((HPG,), -float("inf"), tl.float32)
        running_sum = tl.zeros((HPG,), tl.float32)
        acc = tl.zeros((HPG, D), tl.float32)
        for c in range(0, nchunks):
            so_row = (batch * 20 + c) * H_Q + hq
            lse = tl.load(SPLIT_LSE + so_row)
            part = tl.load(SPLIT_OUT + so_row[:, None] * D + offs_d[None, :])
            new_max = tl.maximum(running_max, lse)
            w_old = tl.exp2(running_max - new_max)
            w_new = tl.exp2(lse - new_max)
            acc = acc * w_old[:, None] + part * w_new[:, None]
            running_sum = running_sum * w_old + w_new
            running_max = new_max
        tl.store(OUT + batch * O_SB + hq[:, None] * O_SH + offs_d[None, :], (acc / running_sum[:, None]).to(tl.bfloat16))
        pid += stride


def _choose_pages_per_split(lengths, mtp: int) -> int:
    """Pick the MTP1 producer's pages per split from the KV length histogram.

    A split covers ``PAGES_PER_SPLIT * 64`` tokens, so ``length`` needs
    ``ceil(length / (PAGES_PER_SPLIT * 64))`` producer programs and the last one
    only pays for the pages it has.  The model therefore scores each candidate
    as::

        sum_b ceil(length_b / (PPS * 64)) * (program_cost + PPS * page_cost)

    which prefers longer splits on long sequences (fewer programs for the same
    page work) and shorter splits as soon as the tail splits stop being full.
    The choice is fixed when the workspace is built and reused afterwards, so a
    growing KV length cannot re-shard an existing workspace.
    """
    if mtp != 1:
        # Adaptive split selection applies to MTP1; MTP2/3/4 use eight-page splits.
        return PAGES_PER_SPLIT
    if not lengths:
        return PAGES_PER_SPLIT
    best = PAGES_PER_SPLIT
    best_cost = None
    for candidate in PAGES_PER_SPLIT_CHOICES:
        programs = sum(
            triton.cdiv(length, candidate * 64) for length in lengths
        )
        cost = programs * (
            PRODUCER_PROGRAM_COST_US + candidate * PRODUCER_PAGE_COST_US
        )
        if best_cost is None or cost < best_cost:
            best, best_cost = candidate, cost
    return best


@dataclass
class AscendBF16MTP1Workspace:
    """Split-K buffers for the Ascend BF16 MTP1 decode kernel."""

    producer_task_map: torch.Tensor
    reduce_task_map: torch.Tensor
    final_task_map: torch.Tensor
    split_out: torch.Tensor
    split_lse: torch.Tensor
    reduced_out: torch.Tensor
    reduced_lse: torch.Tensor
    # Contiguous per-split copies of V.  K remains paged and is consumed one
    # page at a time; contiguous V lets the producer issue one PV dot per split.
    gather_v: torch.Tensor
    # MTP3/4 materialise probabilities between the combined QK/V-gather stage
    # and the contiguous PV stage.  MTP1 keeps its lower-overhead fused path.
    score_p: torch.Tensor
    score_sum: torch.Tensor
    out: torch.Tensor
    max_splits: int
    max_reduction_groups: int
    num_producer_tasks: int
    num_reduce_tasks: int
    num_final_tasks: int
    compact_producer: bool
    hierarchical_reduction: bool
    full_producer_splits: bool
    mtp: int
    # Pages per split chosen from the KV lengths when the workspace was built.
    # Every kernel that re-shards by split must use this, not the module
    # default, so that a schedule refresh (KV lengths grow during decoding)
    # cannot change the sharding of an existing workspace.
    pages_per_split: int

    def is_reset(self) -> bool:
        """No completion counters persist between the separate kernel launches."""
        return True

    @property
    def route(self) -> str:
        """Describe the actual producer and reduction choices for callers."""
        producer = "staged-qk-pv" if self.mtp >= 3 else "fused-pv"
        schedule = "compact" if self.compact_producer else "rectangular"
        reduction = "hierarchical" if self.hierarchical_reduction else "direct"
        return f"ascend/mtp{self.mtp}/{producer}/{schedule}/pps{self.pages_per_split}/{reduction}"


@triton.jit
def _bf16_mtp1_update_page(
    scores,
    valid_h,
    valid_n,
    v,
    unit,
    split_sum,
    split_acc,
):
    """Fold one page into a fixed-shift softmax accumulation.

    ``unit`` is exactly 1.0 but comes from a loaded value, so the compiler
    cannot fold the rescale away.  Keeping that vector op is required by the
    BiSheng store lowering (an untouched Cube accumulator stays in L0C and
    cannot be stored to GM), and it lets us drop the per-page ``tl.max`` /
    ``tl.maximum`` running max in favour of one clamp.
    """
    scores = tl.where(
        valid_h[:, None] & valid_n[None, :],
        scores,
        -float("inf"),
    )
    p = tl.exp2(tl.minimum(scores, 100.0))
    split_sum = split_sum * unit + tl.sum(p, axis=1)
    split_acc = split_acc * unit[:, None] + tl.dot(
        p.to(tl.bfloat16), v
    )
    return split_sum, split_acc


@triton.jit
def _bf16_mtp_gather_v_kernel(
    TASK_MAP,
    V,
    BLOCK_IDS,
    KV_LENS,
    GATHER_V,
    BLOCK_SIZE: tl.constexpr,
    D: tl.constexpr,
    PAGES_PER_SPLIT: tl.constexpr,
    V_SBLOCK: tl.constexpr,
    V_STOKEN: tl.constexpr,
    V_SHEAD: tl.constexpr,
    V_SD: tl.constexpr,
    BID_SB: tl.constexpr,
    GK_SB: tl.constexpr,
    GK_SH: tl.constexpr,
    GK_SP: tl.constexpr,
    USE_TASK_MAP: tl.constexpr,
):
    """Copy one split's V pages into a contiguous scratch buffer."""
    if USE_TASK_MAP:
        task = tl.program_id(0) * 3
        batch = tl.load(TASK_MAP + task)
        hkv = tl.load(TASK_MAP + task + 1)
        split_id = tl.load(TASK_MAP + task + 2)
    else:
        batch = tl.program_id(0)
        hkv = tl.program_id(1)
        split_id = tl.program_id(2)
    first_page = split_id * PAGES_PER_SPLIT
    seq_len = tl.load(KV_LENS + batch)
    if first_page * BLOCK_SIZE >= seq_len:
        return
    offs_n = tl.arange(0, BLOCK_SIZE)
    offs_d = tl.arange(0, D)
    num_pages = tl.minimum(
        (seq_len - first_page * BLOCK_SIZE + BLOCK_SIZE - 1) // BLOCK_SIZE,
        PAGES_PER_SPLIT,
    )
    base = batch * GK_SB + hkv * GK_SH + split_id * GK_SP
    for slot in tl.static_range(0, PAGES_PER_SPLIT):
        off = slot * BLOCK_SIZE * D + offs_n[:, None] * D + offs_d[None, :]
        if slot < num_pages:
            physical = tl.load(
                BLOCK_IDS + batch * BID_SB + first_page + slot
            ).to(tl.int64)
            tl.store(
                GATHER_V + base + off,
                tl.load(
                    V
                    + physical * V_SBLOCK
                    + hkv * V_SHEAD
                    + offs_n[:, None] * V_STOKEN
                    + offs_d[None, :] * V_SD
                ),
            )
        else:
            tl.store(GATHER_V + base + off, tl.zeros([BLOCK_SIZE, D], tl.bfloat16))



@triton.jit
def _bf16_mtp1_page_kernel(
    TASK_MAP,
    Q,
    K,
    GATHER_V,
    BLOCK_IDS,
    KV_LENS,
    SPLIT_OUT,
    SPLIT_LSE,
    OUT,
    HEADS_PER_GROUP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    D: tl.constexpr,
    PAGES_PER_SPLIT: tl.constexpr,
    PAGES_PER_DOT: tl.constexpr,
    Q_SB: tl.constexpr,
    Q_SH: tl.constexpr,
    K_SBLOCK: tl.constexpr,
    K_STOKEN: tl.constexpr,
    K_SHEAD: tl.constexpr,
    K_SD: tl.constexpr,
    BID_SB: tl.constexpr,
    GK_SB: tl.constexpr,
    GK_SH: tl.constexpr,
    GK_SP: tl.constexpr,
    SO_SB: tl.constexpr,
    SO_SP: tl.constexpr,
    SO_SH: tl.constexpr,
    SL_SB: tl.constexpr,
    SL_SP: tl.constexpr,
    O_SB: tl.constexpr,
    O_SH: tl.constexpr,
    USE_TASK_MAP: tl.constexpr,
    DIRECT_OUTPUT: tl.constexpr,
    FULL_SPLITS: tl.constexpr,
):
    """Produce one partial attention result for a fixed group of KV pages.

    QK reads paged K one page at a time. V was gathered by
    ``_bf16_mtp_gather_v_kernel``, so PV consumes one contiguous split operand.
    """
    if USE_TASK_MAP:
        task = tl.program_id(0) * 3
        batch = tl.load(TASK_MAP + task)
        hkv = tl.load(TASK_MAP + task + 1)
        split_id = tl.load(TASK_MAP + task + 2)
    else:
        batch = tl.program_id(0)
        hkv = tl.program_id(1)
        split_id = tl.program_id(2)
    first_page = split_id * PAGES_PER_SPLIT
    seq_len = tl.load(KV_LENS + batch)
    if first_page * BLOCK_SIZE >= seq_len:
        return

    block_h: tl.constexpr = HEADS_PER_GROUP
    block_n: tl.constexpr = BLOCK_SIZE
    offs_h = tl.arange(0, block_h)
    offs_n = tl.arange(0, block_n)
    offs_d = tl.arange(0, D)
    valid_h = offs_h < HEADS_PER_GROUP
    q_ptrs = tl.make_block_ptr(
        base=Q + batch * Q_SB + hkv * HEADS_PER_GROUP * Q_SH,
        shape=(HEADS_PER_GROUP, D),
        strides=(Q_SH, 1),
        offsets=(0, 0),
        block_shape=(block_h, D),
        order=(1, 0),
    )
    q_l1 = tile_alloc(
        [block_h, D],
        Q.dtype.element_ty,
        tle.language.dsa.ascend.L1,
    )
    tile_copy(q_ptrs, q_l1, [block_h, D], inter_no_alias=True)
    q = tile_to_tensor(q_l1, writable=False)
    scale = tl.rsqrt(tl.full((), D, tl.float32)) * 1.4426950408889634
    # Loaded (not computed) unit rescale: see _bf16_mtp1_update_page.
    unit = tl.load(
        KV_LENS + batch + offs_h * 0
    ).to(tl.float32) * 0.0 + 1.0
    split_sum = tl.zeros((block_h,), tl.float32)
    split_acc = tl.zeros((block_h, D), tl.float32)
    lanes: tl.constexpr = PAGES_PER_SPLIT * BLOCK_SIZE
    offs_l = tl.arange(0, lanes)
    offs_p = tl.arange(0, PAGES_PER_SPLIT)
    offs_n = tl.arange(0, BLOCK_SIZE)
    gather_base = batch * GK_SB + hkv * GK_SH + split_id * GK_SP
    num_pages = tl.minimum(
        (seq_len - first_page * BLOCK_SIZE + BLOCK_SIZE - 1) // BLOCK_SIZE,
        PAGES_PER_SPLIT,
    )
    last_page = first_page + tl.maximum(num_pages - 1, 0)
    # QK stays per page (K is read straight from the cache through L1); the
    # per-page probabilities are accumulated into a [HEADS, PAGES, BLOCK]
    # tensor so that PV becomes a single dot over the gathered V.
    if PAGES_PER_SPLIT == 16:
        half_pages: tl.constexpr = PAGES_PER_SPLIT // 2
        half_lanes: tl.constexpr = half_pages * BLOCK_SIZE
        offs_half_p = tl.arange(0, half_pages)
        p3_lo = tl.zeros((block_h, half_pages, BLOCK_SIZE), tl.bfloat16)
        p3_hi = tl.zeros((block_h, half_pages, BLOCK_SIZE), tl.bfloat16)
    else:
        p3 = tl.zeros((block_h, PAGES_PER_SPLIT, BLOCK_SIZE), tl.bfloat16)
    for slot in tl.static_range(0, PAGES_PER_SPLIT):
        # One L1 tile per page: reusing a single tile across the eight
        # iterations leaves a write-after-read dependency between the tile_copy
        # and the previous read that the backend does not always fence.
        k_l1 = tile_alloc(
            [BLOCK_SIZE, D], Q.dtype.element_ty, tle.language.dsa.ascend.L1,
        )
        # Full splits need neither the tail-page clamp nor its lane mask.  Keep
        # the clamped re-read only for a workload that has at least one tail
        # split; its invalid lanes become -inf below and contribute zero.
        if FULL_SPLITS:
            page = first_page + slot
        else:
            page = tl.minimum(first_page + slot, last_page)
        physical = tl.load(BLOCK_IDS + batch * BID_SB + page).to(tl.int64)
        k_ptr = tl.make_block_ptr(
            base=K + physical * K_SBLOCK + hkv * K_SHEAD,
            shape=(BLOCK_SIZE, D),
            strides=(K_STOKEN, K_SD),
            offsets=(0, 0),
            block_shape=(BLOCK_SIZE, D),
            order=(1, 0),
        )
        tile_copy(k_ptr, k_l1, [BLOCK_SIZE, D], inter_no_alias=True)
        k = tile_to_tensor(k_l1, writable=False)
        scores = tl.dot(q, tl.trans(k)) * scale
        if not FULL_SPLITS:
            valid_n = (first_page + slot) * BLOCK_SIZE + offs_n < seq_len
            scores = tl.where(valid_n[None, :], scores, -float("inf"))
        p = tl.exp2(tl.minimum(scores, 100.0))
        split_sum = split_sum * unit + tl.sum(p, axis=1)
        if PAGES_PER_SPLIT == 16:
            if slot < half_pages:
                p3_lo = tl.where(
                    offs_half_p[None, :, None] == slot,
                    tl.broadcast_to(
                        p.to(tl.bfloat16)[:, None, :],
                        (block_h, half_pages, BLOCK_SIZE),
                    ),
                    p3_lo,
                )
            else:
                p3_hi = tl.where(
                    offs_half_p[None, :, None] == slot - half_pages,
                    tl.broadcast_to(
                        p.to(tl.bfloat16)[:, None, :],
                        (block_h, half_pages, BLOCK_SIZE),
                    ),
                    p3_hi,
                )
        else:
            p3 = tl.where(
                offs_p[None, :, None] == slot,
                tl.broadcast_to(
                    p.to(tl.bfloat16)[:, None, :],
                    (block_h, PAGES_PER_SPLIT, BLOCK_SIZE),
                ),
                p3,
            )
    if PAGES_PER_SPLIT == 16:
        offs_half_l = tl.arange(0, half_lanes)
        pm_lo = tl.reshape(p3_lo, (block_h, half_lanes))
        pm_hi = tl.reshape(p3_hi, (block_h, half_lanes))
        vm_lo = tl.load(
            GATHER_V
            + gather_base
            + offs_half_l[:, None] * D
            + offs_d[None, :]
        )
        vm_hi = tl.load(
            GATHER_V
            + gather_base
            + (offs_half_l[:, None] + half_lanes) * D
            + offs_d[None, :]
        )
        split_acc = (
            split_acc * unit[:, None]
            + tl.dot(pm_lo, vm_lo)
            + tl.dot(pm_hi, vm_hi)
        )
    else:
        pm = tl.reshape(p3, (block_h, lanes))
        vm = tl.load(
            GATHER_V + gather_base + offs_l[:, None] * D + offs_d[None, :]
        )
        split_acc = split_acc * unit[:, None] + tl.dot(pm, vm)
    partial = split_acc / split_sum[:, None]
    hq = hkv * HEADS_PER_GROUP + offs_h
    if DIRECT_OUTPUT:
        tl.store(
            OUT + batch * O_SB + hq[:, None] * O_SH + offs_d[None, :],
            partial,
            mask=valid_h[:, None],
        )
    else:
        tl.store(
            SPLIT_OUT
            + batch * SO_SB
            + split_id * SO_SP
            + hq[:, None] * SO_SH
            + offs_d[None, :],
            partial,
            mask=valid_h[:, None],
        )
        tl.store(
            SPLIT_LSE + batch * SL_SB + split_id * SL_SP + hq,
            tl.log2(split_sum),
            mask=valid_h,
        )


@triton.jit
def _bf16_mtp_page_kernel(
    TASK_MAP,
    Q,
    K,
    GATHER_V,
    BLOCK_IDS,
    KV_LENS,
    SPLIT_OUT,
    SPLIT_LSE,
    NUM_SEQ_Q: tl.constexpr,
    Q_ROWS: tl.constexpr,
    H_Q: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    D: tl.constexpr,
    PAGES_PER_SPLIT: tl.constexpr,
    Q_SB: tl.constexpr,
    Q_SH: tl.constexpr,
    K_SBLOCK: tl.constexpr,
    K_STOKEN: tl.constexpr,
    K_SHEAD: tl.constexpr,
    K_SD: tl.constexpr,
    BID_SB: tl.constexpr,
    GV_SB: tl.constexpr,
    GV_SH: tl.constexpr,
    GV_SP: tl.constexpr,
    SO_SB: tl.constexpr,
    SO_SP: tl.constexpr,
    SO_SR: tl.constexpr,
    SL_SB: tl.constexpr,
    SL_SP: tl.constexpr,
    USE_TASK_MAP: tl.constexpr,
    FULL_SPLITS: tl.constexpr,
):
    """Produce fused MTP partials for one KV head and split."""
    if USE_TASK_MAP:
        task = tl.program_id(0) * 3
        batch = tl.load(TASK_MAP + task)
        hkv = tl.load(TASK_MAP + task + 1)
        split_id = tl.load(TASK_MAP + task + 2)
    else:
        batch = tl.program_id(0)
        hkv = tl.program_id(1)
        split_id = tl.program_id(2)
    first_page = split_id * PAGES_PER_SPLIT
    seq_len = tl.load(KV_LENS + batch)
    if first_page * BLOCK_SIZE >= seq_len:
        return

    offs_r = tl.arange(0, Q_ROWS)
    offs_n = tl.arange(0, BLOCK_SIZE)
    offs_d = tl.arange(0, D)
    seq_m = offs_r // HEADS_PER_GROUP
    h_in_group = offs_r - seq_m * HEADS_PER_GROUP
    hq = hkv * HEADS_PER_GROUP + h_in_group
    valid_row = (
        (seq_m < NUM_SEQ_Q)
        & (h_in_group < HEADS_PER_GROUP)
        & (hq < H_Q)
    )
    q = tl.load(
        Q
        + (batch * NUM_SEQ_Q + seq_m[:, None]) * Q_SB
        + hq[:, None] * Q_SH
        + offs_d[None, :],
        mask=valid_row[:, None],
        other=0.0,
    )
    scale = tl.rsqrt(tl.full((), D, tl.float32)) * 1.4426950408889634
    # Loaded (not computed) unit rescale: see _bf16_mtp1_update_page.  The
    # rescale has to stay so the Cube accumulator passes through UB for the
    # BiSheng store lowering.
    unit = tl.load(
        KV_LENS + batch + offs_r * 0
    ).to(tl.float32) * 0.0 + 1.0
    split_sum = tl.zeros((Q_ROWS,), tl.float32)
    split_acc = tl.zeros((Q_ROWS, D), tl.float32)
    lanes: tl.constexpr = PAGES_PER_SPLIT * BLOCK_SIZE
    offs_l = tl.arange(0, lanes)
    offs_p = tl.arange(0, PAGES_PER_SPLIT)
    p3 = tl.zeros((Q_ROWS, PAGES_PER_SPLIT, BLOCK_SIZE), tl.bfloat16)
    remaining_tokens = seq_len - first_page * BLOCK_SIZE
    num_pages = tl.minimum(
        (remaining_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE,
        PAGES_PER_SPLIT,
    )
    last_page = first_page + tl.maximum(num_pages - 1, 0)
    query_pos = seq_len - NUM_SEQ_Q + seq_m
    for page_offset in tl.static_range(0, PAGES_PER_SPLIT):
        if FULL_SPLITS:
            page_id = first_page + page_offset
        else:
            page_id = tl.minimum(first_page + page_offset, last_page)
        global_n = (first_page + page_offset) * BLOCK_SIZE + offs_n
        physical = tl.load(
            BLOCK_IDS + batch * BID_SB + page_id,
        ).to(tl.int64)
        k_ptrs = (
            K
            + physical * K_SBLOCK
            + offs_n[:, None] * K_STOKEN
            + hkv * K_SHEAD
            + offs_d[None, :] * K_SD
        )
        if FULL_SPLITS:
            k = tl.load(k_ptrs)
        else:
            valid_n = global_n < seq_len
            k = tl.load(k_ptrs, mask=valid_n[:, None], other=0.0)
        scores = tl.dot(q, tl.trans(k)) * scale
        if FULL_SPLITS:
            score_mask = (
                valid_row[:, None]
                & (global_n[None, :] <= query_pos[:, None])
            )
        else:
            score_mask = (
                valid_row[:, None]
                & valid_n[None, :]
                & (global_n[None, :] <= query_pos[:, None])
            )
        scores = tl.where(score_mask, scores, -float("inf"))
        p = tl.exp2(tl.minimum(scores, 100.0))
        split_sum = split_sum * unit + tl.sum(p, axis=1)
        p3 = tl.where(
            offs_p[None, :, None] == page_offset,
            tl.broadcast_to(
                p.to(tl.bfloat16)[:, None, :],
                (Q_ROWS, PAGES_PER_SPLIT, BLOCK_SIZE),
            ),
            p3,
        )
    gather_base = batch * GV_SB + hkv * GV_SH + split_id * GV_SP
    pm = tl.reshape(p3, (Q_ROWS, lanes))
    vm = tl.load(
        GATHER_V + gather_base + offs_l[:, None] * D + offs_d[None, :]
    )
    split_acc = split_acc * unit[:, None] + tl.dot(pm, vm)
    has_value = split_sum > 0.0
    partial = tl.where(
        has_value[:, None],
        split_acc / tl.where(split_sum[:, None] > 0.0, split_sum[:, None], 1.0),
        0.0,
    )
    row = seq_m * H_Q + hq
    # Unmasked: the split buffer is padded to Q_ROWS, and invalid rows land in
    # padding that finalisation never reads.
    tl.store(
        SPLIT_OUT
        + batch * SO_SB
        + split_id * SO_SP
        + row[:, None] * SO_SR
        + offs_d[None, :],
        partial,
    )
    tl.store(
        SPLIT_LSE + batch * SL_SB + split_id * SL_SP + row,
        tl.where(
            has_value,
            tl.log2(tl.where(has_value, split_sum, 1.0)),
            -float("inf"),
        ),
        mask=valid_row,
    )


@triton.jit
def _bf16_mtp_qk_gather_v_kernel(
    TASK_MAP,
    Q,
    K,
    V,
    BLOCK_IDS,
    KV_LENS,
    GATHER_V,
    SCORE_P,
    SCORE_SUM,
    NUM_SEQ_Q: tl.constexpr,
    Q_ROWS: tl.constexpr,
    H_Q: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    D: tl.constexpr,
    PAGES_PER_SPLIT: tl.constexpr,
    Q_SB: tl.constexpr,
    Q_SH: tl.constexpr,
    K_SBLOCK: tl.constexpr,
    K_STOKEN: tl.constexpr,
    K_SHEAD: tl.constexpr,
    K_SD: tl.constexpr,
    V_SBLOCK: tl.constexpr,
    V_STOKEN: tl.constexpr,
    V_SHEAD: tl.constexpr,
    V_SD: tl.constexpr,
    BID_SB: tl.constexpr,
    GV_SB: tl.constexpr,
    GV_SH: tl.constexpr,
    GV_SP: tl.constexpr,
    SP_SB: tl.constexpr,
    SP_SH: tl.constexpr,
    SP_SP: tl.constexpr,
    SP_SR: tl.constexpr,
    SS_SB: tl.constexpr,
    SS_SH: tl.constexpr,
    SS_SP: tl.constexpr,
    USE_TASK_MAP: tl.constexpr,
    FULL_SPLITS: tl.constexpr,
):
    """Overlap paged QK work with the V copy needed by the following PV."""
    if USE_TASK_MAP:
        task = tl.program_id(0) * 3
        batch = tl.load(TASK_MAP + task)
        hkv = tl.load(TASK_MAP + task + 1)
        split_id = tl.load(TASK_MAP + task + 2)
    else:
        batch = tl.program_id(0)
        hkv = tl.program_id(1)
        split_id = tl.program_id(2)
    first_page = split_id * PAGES_PER_SPLIT
    seq_len = tl.load(KV_LENS + batch)
    if first_page * BLOCK_SIZE >= seq_len:
        return

    offs_r = tl.arange(0, Q_ROWS)
    offs_n = tl.arange(0, BLOCK_SIZE)
    offs_d = tl.arange(0, D)
    seq_m = offs_r // HEADS_PER_GROUP
    h_in_group = offs_r - seq_m * HEADS_PER_GROUP
    hq = hkv * HEADS_PER_GROUP + h_in_group
    valid_row = (
        (seq_m < NUM_SEQ_Q)
        & (h_in_group < HEADS_PER_GROUP)
        & (hq < H_Q)
    )
    q = tl.load(
        Q
        + (batch * NUM_SEQ_Q + seq_m[:, None]) * Q_SB
        + hq[:, None] * Q_SH
        + offs_d[None, :],
        mask=valid_row[:, None],
        other=0.0,
    )
    scale = tl.rsqrt(tl.full((), D, tl.float32)) * 1.4426950408889634
    unit = tl.load(KV_LENS + batch + offs_r * 0).to(tl.float32) * 0.0 + 1.0
    split_sum = tl.zeros((Q_ROWS,), tl.float32)
    remaining_tokens = seq_len - first_page * BLOCK_SIZE
    num_pages = tl.minimum(
        (remaining_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE,
        PAGES_PER_SPLIT,
    )
    last_page = first_page + tl.maximum(num_pages - 1, 0)
    query_pos = seq_len - NUM_SEQ_Q + seq_m
    gv_base = batch * GV_SB + hkv * GV_SH + split_id * GV_SP
    p_base = batch * SP_SB + hkv * SP_SH + split_id * SP_SP
    for page_offset in tl.static_range(0, PAGES_PER_SPLIT):
        if FULL_SPLITS:
            page_id = first_page + page_offset
        else:
            page_id = tl.minimum(first_page + page_offset, last_page)
        global_n = (first_page + page_offset) * BLOCK_SIZE + offs_n
        valid_n = global_n < seq_len
        physical = tl.load(
            BLOCK_IDS + batch * BID_SB + page_id,
        ).to(tl.int64)
        k_ptrs = (
            K
            + physical * K_SBLOCK
            + offs_n[:, None] * K_STOKEN
            + hkv * K_SHEAD
            + offs_d[None, :] * K_SD
        )
        v_ptrs = (
            V
            + physical * V_SBLOCK
            + offs_n[:, None] * V_STOKEN
            + hkv * V_SHEAD
            + offs_d[None, :] * V_SD
        )
        if FULL_SPLITS:
            k = tl.load(k_ptrs)
            v = tl.load(v_ptrs)
        else:
            k = tl.load(k_ptrs, mask=valid_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
        tl.store(
            GATHER_V
            + gv_base
            + (page_offset * BLOCK_SIZE + offs_n[:, None]) * D
            + offs_d[None, :],
            v,
        )
        scores = tl.dot(q, tl.trans(k)) * scale
        scores = tl.where(
            valid_row[:, None]
            & valid_n[None, :]
            & (global_n[None, :] <= query_pos[:, None]),
            scores,
            -float("inf"),
        )
        p = tl.exp2(tl.minimum(scores, 100.0))
        split_sum = split_sum * unit + tl.sum(p, axis=1)
        tl.store(
            SCORE_P
            + p_base
            + offs_r[:, None] * SP_SR
            + page_offset * BLOCK_SIZE
            + offs_n[None, :],
            p.to(tl.bfloat16),
        )
    tl.store(
        SCORE_SUM
        + batch * SS_SB
        + hkv * SS_SH
        + split_id * SS_SP
        + offs_r,
        split_sum,
    )


@triton.jit
def _bf16_mtp_pv_kernel(
    TASK_MAP,
    SCORE_P,
    SCORE_SUM,
    GATHER_V,
    KV_LENS,
    SPLIT_OUT,
    SPLIT_LSE,
    NUM_SEQ_Q: tl.constexpr,
    Q_ROWS: tl.constexpr,
    H_Q: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    D: tl.constexpr,
    PAGES_PER_SPLIT: tl.constexpr,
    SP_SB: tl.constexpr,
    SP_SH: tl.constexpr,
    SP_SP: tl.constexpr,
    SP_SR: tl.constexpr,
    SS_SB: tl.constexpr,
    SS_SH: tl.constexpr,
    SS_SP: tl.constexpr,
    GV_SB: tl.constexpr,
    GV_SH: tl.constexpr,
    GV_SP: tl.constexpr,
    SO_SB: tl.constexpr,
    SO_SP: tl.constexpr,
    SO_SR: tl.constexpr,
    SL_SB: tl.constexpr,
    SL_SP: tl.constexpr,
    USE_TASK_MAP: tl.constexpr,
):
    """Finish MTP3/4 with one contiguous PV dot per split."""
    if USE_TASK_MAP:
        task = tl.program_id(0) * 3
        batch = tl.load(TASK_MAP + task)
        hkv = tl.load(TASK_MAP + task + 1)
        split_id = tl.load(TASK_MAP + task + 2)
    else:
        batch = tl.program_id(0)
        hkv = tl.program_id(1)
        split_id = tl.program_id(2)
    offs_r = tl.arange(0, Q_ROWS)
    offs_l = tl.arange(0, PAGES_PER_SPLIT * BLOCK_SIZE)
    offs_d = tl.arange(0, D)
    seq_m = offs_r // HEADS_PER_GROUP
    h_in_group = offs_r - seq_m * HEADS_PER_GROUP
    hq = hkv * HEADS_PER_GROUP + h_in_group
    valid_row = (
        (seq_m < NUM_SEQ_Q)
        & (h_in_group < HEADS_PER_GROUP)
        & (hq < H_Q)
    )
    p = tl.load(
        SCORE_P
        + batch * SP_SB
        + hkv * SP_SH
        + split_id * SP_SP
        + offs_r[:, None] * SP_SR
        + offs_l[None, :]
    )
    vm = tl.load(
        GATHER_V
        + batch * GV_SB
        + hkv * GV_SH
        + split_id * GV_SP
        + offs_l[:, None] * D
        + offs_d[None, :]
    )
    unit = tl.load(KV_LENS + batch + offs_r * 0).to(tl.float32) * 0.0 + 1.0
    split_acc = tl.dot(p, vm) * unit[:, None]
    split_sum = tl.load(
        SCORE_SUM
        + batch * SS_SB
        + hkv * SS_SH
        + split_id * SS_SP
        + offs_r
    )
    has_value = split_sum > 0.0
    partial = tl.where(
        has_value[:, None],
        split_acc / tl.where(split_sum[:, None] > 0.0, split_sum[:, None], 1.0),
        0.0,
    )
    row = seq_m * H_Q + hq
    tl.store(
        SPLIT_OUT
        + batch * SO_SB
        + split_id * SO_SP
        + row[:, None] * SO_SR
        + offs_d[None, :],
        partial,
    )
    tl.store(
        SPLIT_LSE + batch * SL_SB + split_id * SL_SP + row,
        tl.where(
            has_value,
            tl.log2(tl.where(has_value, split_sum, 1.0)),
            -float("inf"),
        ),
        mask=valid_row,
    )


@triton.jit
def _bf16_mtp1_finalize_kernel(
    SPLIT_OUT,
    SPLIT_LSE,
    KV_LENS,
    OUT,
    HEADS_PER_GROUP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    PAGES_PER_SPLIT: tl.constexpr,
    D: tl.constexpr,
    SO_SB: tl.constexpr,
    SO_SP: tl.constexpr,
    SO_SH: tl.constexpr,
    SL_SB: tl.constexpr,
    SL_SP: tl.constexpr,
    O_SB: tl.constexpr,
    O_SH: tl.constexpr,
):
    """Merge all split partials for one batch/GQA group."""
    batch = tl.program_id(0)
    hkv = tl.program_id(1)
    offs_h = tl.arange(0, HEADS_PER_GROUP)
    offs_d = tl.arange(0, D)
    hq = hkv * HEADS_PER_GROUP + offs_h
    num_splits = (
        tl.load(KV_LENS + batch) + BLOCK_SIZE * PAGES_PER_SPLIT - 1
    ) // (BLOCK_SIZE * PAGES_PER_SPLIT)
    running_max = tl.full((HEADS_PER_GROUP,), -float("inf"), tl.float32)
    running_sum = tl.zeros((HEADS_PER_GROUP,), tl.float32)
    accumulator = tl.zeros((HEADS_PER_GROUP, D), tl.float32)
    split_id = 0
    while split_id < num_splits:
        lse = tl.load(
            SPLIT_LSE + batch * SL_SB + split_id * SL_SP + hq,
        )
        partial = tl.load(
            SPLIT_OUT
            + batch * SO_SB
            + split_id * SO_SP
            + hq[:, None] * SO_SH
            + offs_d[None, :],
        )
        new_max = tl.maximum(running_max, lse)
        old_weight = tl.exp2(running_max - new_max)
        new_weight = tl.exp2(lse - new_max)
        accumulator = (
            accumulator * old_weight[:, None]
            + partial * new_weight[:, None]
        )
        running_sum = running_sum * old_weight + new_weight
        running_max = new_max
        split_id += 1
    tl.store(
        OUT + batch * O_SB + hq[:, None] * O_SH + offs_d[None, :],
        accumulator / running_sum[:, None],
    )


@triton.jit
def _bf16_mtp1_reduce_splits_kernel(
    TASK_MAP,
    SPLIT_OUT,
    SPLIT_LSE,
    KV_LENS,
    REDUCED_OUT,
    REDUCED_LSE,
    OUT,
    HEADS_PER_GROUP: tl.constexpr,
    TOKENS_PER_SPLIT: tl.constexpr,
    SPLITS_PER_REDUCTION: tl.constexpr,
    D: tl.constexpr,
    SO_SB: tl.constexpr,
    SO_SP: tl.constexpr,
    SO_SH: tl.constexpr,
    SL_SB: tl.constexpr,
    SL_SP: tl.constexpr,
    RO_SB: tl.constexpr,
    RO_SG: tl.constexpr,
    RO_SH: tl.constexpr,
    RL_SB: tl.constexpr,
    RL_SG: tl.constexpr,
    O_SB: tl.constexpr,
    O_SH: tl.constexpr,
):
    """Reduce a compact task's consecutive split range."""
    task = tl.program_id(0) * 3
    batch = tl.load(TASK_MAP + task)
    hkv = tl.load(TASK_MAP + task + 1)
    group = tl.load(TASK_MAP + task + 2)
    offs_h = tl.arange(0, HEADS_PER_GROUP)
    hq = hkv * HEADS_PER_GROUP + offs_h
    num_splits = (
        tl.load(KV_LENS + batch) + TOKENS_PER_SPLIT - 1
    ) // TOKENS_PER_SPLIT
    num_groups = (
        num_splits + SPLITS_PER_REDUCTION - 1
    ) // SPLITS_PER_REDUCTION
    first_split = group * SPLITS_PER_REDUCTION
    end_split = tl.minimum(first_split + SPLITS_PER_REDUCTION, num_splits)
    offs_d = tl.arange(0, D)
    running_max = tl.full((HEADS_PER_GROUP,), -float("inf"), tl.float32)
    running_sum = tl.zeros((HEADS_PER_GROUP,), tl.float32)
    accumulator = tl.zeros((HEADS_PER_GROUP, D), tl.float32)
    split_id = first_split
    while split_id < end_split:
        lse = tl.load(
            SPLIT_LSE + batch * SL_SB + split_id * SL_SP + hq,
        )
        partial = tl.load(
            SPLIT_OUT
            + batch * SO_SB
            + split_id * SO_SP
            + hq[:, None] * SO_SH
            + offs_d[None, :],
        )
        new_max = tl.maximum(running_max, lse)
        old_weight = tl.exp2(running_max - new_max)
        new_weight = tl.exp2(lse - new_max)
        accumulator = (
            accumulator * old_weight[:, None]
            + partial * new_weight[:, None]
        )
        running_sum = running_sum * old_weight + new_weight
        running_max = new_max
        split_id += 1
    combined = accumulator / running_sum[:, None]
    combined_lse = running_max + tl.log2(running_sum)
    if num_groups == 1:
        tl.store(
            OUT + batch * O_SB + hq[:, None] * O_SH + offs_d[None, :],
            combined,
        )
    else:
        tl.store(
            REDUCED_OUT
            + batch * RO_SB
            + group * RO_SG
            + hq[:, None] * RO_SH
            + offs_d[None, :],
            combined,
        )
        tl.store(
            REDUCED_LSE + batch * RL_SB + group * RL_SG + hq,
            combined_lse,
        )


@triton.jit
def _bf16_mtp1_finalize_groups_kernel(
    TASK_MAP,
    REDUCED_OUT,
    REDUCED_LSE,
    KV_LENS,
    OUT,
    HEADS_PER_GROUP: tl.constexpr,
    TOKENS_PER_GROUP: tl.constexpr,
    D: tl.constexpr,
    RO_SB: tl.constexpr,
    RO_SG: tl.constexpr,
    RO_SH: tl.constexpr,
    RL_SB: tl.constexpr,
    RL_SG: tl.constexpr,
    O_SB: tl.constexpr,
    O_SH: tl.constexpr,
):
    """Finalize only heads whose first reduction produced multiple groups."""
    task = tl.program_id(0) * 2
    batch = tl.load(TASK_MAP + task)
    hkv = tl.load(TASK_MAP + task + 1)
    offs_h = tl.arange(0, HEADS_PER_GROUP)
    hq = hkv * HEADS_PER_GROUP + offs_h
    num_groups = (
        tl.load(KV_LENS + batch) + TOKENS_PER_GROUP - 1
    ) // TOKENS_PER_GROUP
    offs_d = tl.arange(0, D)
    running_max = tl.full((HEADS_PER_GROUP,), -float("inf"), tl.float32)
    running_sum = tl.zeros((HEADS_PER_GROUP,), tl.float32)
    accumulator = tl.zeros((HEADS_PER_GROUP, D), tl.float32)
    group = 0
    while group < num_groups:
        lse = tl.load(
            REDUCED_LSE + batch * RL_SB + group * RL_SG + hq,
        )
        partial = tl.load(
            REDUCED_OUT
            + batch * RO_SB
            + group * RO_SG
            + hq[:, None] * RO_SH
            + offs_d[None, :],
        )
        new_max = tl.maximum(running_max, lse)
        old_weight = tl.exp2(running_max - new_max)
        new_weight = tl.exp2(lse - new_max)
        accumulator = (
            accumulator * old_weight[:, None]
            + partial * new_weight[:, None]
        )
        running_sum = running_sum * old_weight + new_weight
        running_max = new_max
        group += 1
    tl.store(
        OUT + batch * O_SB + hq[:, None] * O_SH + offs_d[None, :],
        accumulator / running_sum[:, None],
    )


def _build_ascend_bf16_mtp1_schedule(
    inputs,
    pages_per_split: int = PAGES_PER_SPLIT,
) -> dict[str, object]:
    lengths = inputs.kv_lens.detach().cpu().to(torch.int64).tolist()
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError("each KV length must be positive")
    hq = int(inputs.q.shape[1])
    hkv = int(inputs.k_cache.shape[2])
    tokens_per_split = 64 * pages_per_split
    split_counts = [triton.cdiv(length, tokens_per_split) for length in lengths]
    max_splits = max(split_counts)
    compact_producer = any(count != max_splits for count in split_counts)
    full_producer_splits = all(
        length % tokens_per_split == 0 for length in lengths
    )
    producer_records = [
        [batch, kv_head, split]
        for batch, count in enumerate(split_counts)
        for split in range(count)
        for kv_head in range(hkv)
    ]
    group_counts = [
        triton.cdiv(count, SPLITS_PER_REDUCTION) for count in split_counts
    ]
    hierarchical_reduction = max_splits > SPLITS_PER_REDUCTION
    reduction_heads = hkv if inputs.mtp == 1 else hq
    reduce_records = [
        [batch, reduction_head, group]
        for batch, count in enumerate(group_counts)
        for group in range(count)
        for reduction_head in range(reduction_heads)
    ]
    final_records = [
        [batch, reduction_head]
        for batch, count in enumerate(group_counts)
        if count > 1
        for reduction_head in range(reduction_heads)
    ]
    device = inputs.q.device

    def records_tensor(records: list[list[int]], width: int) -> torch.Tensor:
        if not records:
            records = [[0] * width]
        return torch.tensor(records, dtype=torch.int32, device=device)

    return {
        "producer_task_map": records_tensor(producer_records, 3),
        "reduce_task_map": records_tensor(reduce_records, 3),
        "final_task_map": records_tensor(final_records, 2),
        "max_splits": max_splits,
        "max_reduction_groups": max(group_counts),
        "num_producer_tasks": len(producer_records),
        "num_reduce_tasks": len(reduce_records),
        "num_final_tasks": len(final_records),
        "compact_producer": compact_producer,
        "hierarchical_reduction": hierarchical_reduction,
        "full_producer_splits": full_producer_splits,
        "pages_per_split": pages_per_split,
    }


def _prepare_ascend_bf16_workspace(
    inputs,
    mtp: int,
    *,
    static_sched: bool = False,
) -> AscendBF16MTP1Workspace:
    batch = inputs.batch
    hq = int(inputs.q.shape[1])
    if inputs.mtp != mtp:
        raise ValueError(f"expected MTP={mtp}, got MTP={inputs.mtp}")
    if int(inputs.kv_lens.min().item()) < mtp:
        raise ValueError("each final KV length must be at least MTP")
    pages_per_split = _choose_pages_per_split(
        inputs.kv_lens.detach().cpu().to(torch.int64).tolist(), mtp
    )
    schedule = _build_ascend_bf16_mtp1_schedule(inputs, pages_per_split)
    if static_sched:
        # A static launch covers the rectangular batch/head/split grid.  Empty
        # tail programs leave through the producer's first-page guard instead
        # of consulting the compact dynamic task map.
        schedule["compact_producer"] = False
    max_splits = int(schedule["max_splits"])
    max_reduction_groups = int(schedule["max_reduction_groups"])
    # Pad split buffers for every row the producer can write without masking.
    # Its row index is seq_m * hq + head; finalization reads only rows < mtp * hq.
    hkv = int(inputs.k_cache.shape[2])
    heads_per_group = hq // hkv
    q_rows = triton.next_power_of_2(mtp * heads_per_group)
    padded_rows = (q_rows // heads_per_group) * hq
    rows = max(mtp * hq, padded_rows)
    partial_dtype = torch.bfloat16 if mtp == 1 else torch.float32
    return AscendBF16MTP1Workspace(
        producer_task_map=schedule["producer_task_map"],
        reduce_task_map=schedule["reduce_task_map"],
        final_task_map=schedule["final_task_map"],
        split_out=torch.empty(
            (batch, max_splits, rows, 128),
            dtype=partial_dtype,
            device=inputs.q.device,
        ),
        split_lse=torch.empty(
            (batch, max_splits, rows),
            dtype=torch.float32,
            device=inputs.q.device,
        ),
        reduced_out=torch.empty(
            (batch, max_reduction_groups, rows, 128),
            dtype=partial_dtype,
            device=inputs.q.device,
        ),
        reduced_lse=torch.empty(
            (batch, max_reduction_groups, rows),
            dtype=torch.float32,
            device=inputs.q.device,
        ),
        gather_v=torch.empty(
            (1,) if (mtp == 1 and _supports_raw_decode(inputs) and _raw_toolchain_available())
            else (batch, hkv, max_splits, pages_per_split * 64, 128),
            dtype=inputs.v_cache.dtype,
            device=inputs.q.device,
        ),
        score_p=torch.empty(
            (
                (batch, hkv, max_splits, q_rows, pages_per_split * 64)
                if mtp >= 3 else (1,)
            ),
            dtype=inputs.q.dtype,
            device=inputs.q.device,
        ),
        score_sum=torch.empty(
            ((batch, hkv, max_splits, q_rows) if mtp >= 3 else (1,)),
            dtype=torch.float32,
            device=inputs.q.device,
        ),
        out=torch.empty(
            inputs.q.shape,
            dtype=inputs.q.dtype,
            device=inputs.q.device,
        ),
        max_splits=max_splits,
        max_reduction_groups=max_reduction_groups,
        num_producer_tasks=int(schedule["num_producer_tasks"]),
        num_reduce_tasks=int(schedule["num_reduce_tasks"]),
        num_final_tasks=int(schedule["num_final_tasks"]),
        compact_producer=bool(schedule["compact_producer"]),
        hierarchical_reduction=bool(schedule["hierarchical_reduction"]),
        full_producer_splits=bool(schedule["full_producer_splits"]),
        mtp=mtp,
        pages_per_split=pages_per_split,
    )


def prepare_ascend_bf16_mtp1_workspace(
    inputs, *, static_sched: bool = False,
) -> AscendBF16MTP1Workspace:
    ws = _prepare_ascend_bf16_workspace(inputs, 1, static_sched=static_sched)
    if _gather_pages is not None and _supports_raw_decode(inputs) and _raw_toolchain_available():
        hkv = int(inputs.k_cache.shape[2])
        hq = int(inputs.q.shape[1])
        b = int(inputs.kv_lens.numel())
        dev = inputs.q.device
        max_tasks = b * hkv + 2
        tmap = torch.empty((20, max_tasks, 6), dtype=torch.int32, device=dev)
        rpairs = torch.empty((b * hkv, 3), dtype=torch.int32, device=dev)
        rcount = torch.empty((1,), dtype=torch.int32, device=dev)
        a_csts = (b, hkv, 20, max_tasks)
        cached_launch(
            _bf16_mtp1_assign_bucket_kernel,
            (1,),
            (inputs.kv_lens, tmap, rpairs, rcount),
            a_csts,
            {"num_warps": 1, "num_stages": 1},
            cache_key=a_csts,
        )
        bsout = torch.empty((b, 20, hq, 128), dtype=torch.float32, device=dev)
        bslse = torch.empty((b, 20, hq), dtype=torch.float32, device=dev)
        has_multi = bool(int(rcount.item()) > 0)
        ws._bucket_sched = (tmap, rpairs, rcount, max_tasks, bsout, bslse, has_multi)
    return ws


def prepare_ascend_bf16_mtp2_workspace(
    inputs, *, static_sched: bool = False,
) -> AscendBF16MTP1Workspace:
    return _prepare_ascend_bf16_workspace(inputs, 2, static_sched=static_sched)


def prepare_ascend_bf16_mtp3_workspace(
    inputs, *, static_sched: bool = False,
) -> AscendBF16MTP1Workspace:
    return _prepare_ascend_bf16_workspace(inputs, 3, static_sched=static_sched)


def prepare_ascend_bf16_mtp4_workspace(
    inputs, *, static_sched: bool = False,
) -> AscendBF16MTP1Workspace:
    return _prepare_ascend_bf16_workspace(inputs, 4, static_sched=static_sched)


def refresh_ascend_bf16_mtp1_task_map(
    inputs,
    workspace: AscendBF16MTP1Workspace,
) -> None:
    schedule = _build_ascend_bf16_mtp1_schedule(inputs, workspace.pages_per_split)
    topology = (
        int(schedule["max_splits"]),
        int(schedule["max_reduction_groups"]),
        int(schedule["num_producer_tasks"]),
        int(schedule["num_reduce_tasks"]),
        int(schedule["num_final_tasks"]),
        bool(schedule["compact_producer"]),
        bool(schedule["hierarchical_reduction"]),
    )
    expected = (
        workspace.max_splits,
        workspace.max_reduction_groups,
        workspace.num_producer_tasks,
        workspace.num_reduce_tasks,
        workspace.num_final_tasks,
        workspace.compact_producer,
        workspace.hierarchical_reduction,
    )
    if topology != expected:
        raise ValueError("dynamic schedule topology changed; rebuild the workspace")
    for destination, name in (
        (workspace.producer_task_map, "producer_task_map"),
        (workspace.reduce_task_map, "reduce_task_map"),
        (workspace.final_task_map, "final_task_map"),
    ):
        source = schedule[name]
        if destination.shape != source.shape:
            raise ValueError("dynamic schedule capacity changed; rebuild the workspace")
        destination.copy_(source)
    workspace.full_producer_splits = bool(schedule["full_producer_splits"])
    if hasattr(workspace, "_bucket_sched"):
        tmap, rpairs, rcount, max_tasks, bsout, bslse, has_multi = workspace._bucket_sched
        hkv = int(inputs.k_cache.shape[2])
        b = int(inputs.kv_lens.numel())
        a_csts = (b, hkv, 20, max_tasks)
        cached_launch(
            _bf16_mtp1_assign_bucket_kernel,
            (1,),
            (inputs.kv_lens, tmap, rpairs, rcount),
            a_csts,
            {"num_warps": 1, "num_stages": 1},
            cache_key=a_csts,
        )
        if not has_multi:
            workspace._bucket_sched = (tmap, rpairs, rcount, max_tasks, bsout, bslse, True)
            if hasattr(workspace, "_mtp1_plan"):
                delattr(workspace, "_mtp1_plan")


_RAW_LAUNCH_OPTS = {
    "num_warps": 4,
    "num_stages": 1,
    "enable_legacy_insert_load_store_for_mix_cv": True,
}
_MANUAL_CV_LAUNCH_OPTS = {
    "multibuffer": False,
    "num_stages": 1,
    "disable_auto_inject_block_sync": True,
    "use_bytecode": False,
    "disable_auto_cv_work_space_manage": True,
    "unit_flag": False,
    "enable_auto_bind_sub_block": True,
    "enable_hivm_auto_cv_balance": False,
    "limit_auto_multi_buffer_only_for_local_buffer": False,
}
_FIN_LAUNCH_OPTS = {"num_warps": 4, "num_stages": 1}


def _resolve_manual_cv_launcher(grid, r_vals, r_csts, r_key):
    from triton.backends.ascend import compiler as backend_compiler

    original = backend_compiler._parse_linalg_metadata

    def compatible_parse(linalg, metadata):
        text, meta = original(linalg, metadata)
        if "_bf16_mtp1_bucket_manual_cv_kernel" in text:
            text = re.sub(r"(bufferization\.to_tensor[^\n]*: memref<[^\n]+>) to tensor<[^\n>]+>", r"\1", text)
        return text, meta

    backend_compiler._parse_linalg_metadata = compatible_parse
    try:
        return resolve_launcher(
            _bf16_mtp1_bucket_manual_cv_kernel,
            grid,
            r_vals,
            r_csts,
            _MANUAL_CV_LAUNCH_OPTS,
            cache_key=r_key,
        )
    finally:
        backend_compiler._parse_linalg_metadata = original


def attention_decode_ascend_bf16_mtp1(
    inputs,
    workspace: AscendBF16MTP1Workspace,
) -> torch.Tensor:
    cached_plan = getattr(workspace, "_mtp1_plan", None)
    if cached_plan is not None:
        (
            cq,
            ck,
            cv,
            cbids,
            ckvl,
            cfull,
            producer_fn,
            producer_grid,
            raw_values,
            raw_constants,
            raw_key,
            fin_spec,
            r_resolved,
            f_resolved,
        ) = cached_plan
        if (
            inputs.q is cq
            and inputs.k_cache is ck
            and inputs.v_cache is cv
            and inputs.block_ids is cbids
            and inputs.kv_lens is ckvl
            and workspace.full_producer_splits == cfull
        ):
            if r_resolved is not None and not _ENTER_CALLS and not _EXIT_CALLS:
                r_launch, r_fn, r_packed, dev_idx = r_resolved
                stream = _get_raw_stream(dev_idx)
                r_launch(producer_grid[0], 1, 1, stream, r_fn, r_packed, None, None, None, *raw_values, *raw_constants)
                if f_resolved is not None:
                    f_launch, f_fn, f_packed, f_gx, f_vals, f_csts = f_resolved
                    f_launch(f_gx, 1, 1, stream, f_fn, f_packed, None, None, None, *f_vals, *f_csts)
                return workspace.out
            cached_launch(
                producer_fn,
                producer_grid,
                raw_values,
                raw_constants,
                _RAW_LAUNCH_OPTS,
                cache_key=raw_key,
            )
            if fin_spec is not None:
                fin_fn, fin_grid, fin_vals, fin_csts, fin_key = fin_spec
                cached_launch(fin_fn, fin_grid, fin_vals, fin_csts, _FIN_LAUNCH_OPTS, cache_key=fin_key)
            return workspace.out

    hq = int(inputs.q.shape[1])
    hkv = int(inputs.k_cache.shape[2])
    heads_per_group = hq // hkv
    batch = inputs.batch
    producer_grid = (
        (workspace.num_producer_tasks,)
        if workspace.compact_producer
        else (batch, hkv, workspace.max_splits)
    )
    bsched = getattr(workspace, "_bucket_sched", None)
    if bsched is not None and _gather_pages is not None and _supports_raw_decode(inputs) and _raw_toolchain_available():
        tmap, rpairs, rcount, max_tasks, bsout, bslse, has_multi = bsched
        zeros = _zero_page(inputs.q.device, inputs.q.dtype)
        use_manual_cv = True
        tile_tokens = RAW_TILE_TOKENS
        if use_manual_cv:
            tile_pages = tile_tokens // 64
            max_tiles = int(inputs.block_ids.shape[1]) * hkv + max_tasks + 16
            tile_sched = getattr(workspace, "_tile_sched", None)
            if tile_sched is None or tile_sched[2] != max_tiles or tile_sched[3] != tile_pages:
                dev = inputs.q.device
                tile_map = torch.empty((20, max_tiles, 6), dtype=torch.int32, device=dev)
                tile_counts = torch.empty((20,), dtype=torch.int32, device=dev)
                fl_csts = (max_tasks, max_tiles, tile_pages)
                cached_launch(
                    _bf16_mtp1_flatten_tiles_kernel,
                    (20,),
                    (tmap, inputs.kv_lens, tile_map, tile_counts),
                    fl_csts,
                    {"num_warps": 1, "num_stages": 1},
                    cache_key=fl_csts,
                )
                tile_sched = (tile_map, tile_counts, max_tiles, tile_pages)
                workspace._tile_sched = tile_sched
            tile_map, tile_counts, max_tiles, _ = tile_sched
            r_csts = (
                inputs.k_cache.shape[0] * 64,
                inputs.block_ids.shape[1],
                heads_per_group,
                128,
                tile_tokens,
                max_tiles,
                inputs.q.stride(0),
                inputs.q.stride(1),
                inputs.k_cache.stride(0),
                inputs.k_cache.stride(1),
                inputs.k_cache.stride(2),
                inputs.v_cache.stride(0),
                inputs.v_cache.stride(1),
                inputs.v_cache.stride(2),
                inputs.block_ids.stride(0),
                hq,
                workspace.out.stride(0),
                workspace.out.stride(1),
            )
            r_key = ("mcv", r_csts, inputs.q.dtype)
            cv_bufs = getattr(workspace, "_cv_ring_bufs", None)
            if cv_bufs is None or cv_bufs[0].shape[3] != tile_tokens or cv_bufs[0].shape[2] != heads_per_group:
                dev = inputs.q.device
                cv_bufs = (
                    torch.empty((20, 2, heads_per_group, tile_tokens), dtype=torch.float32, device=dev),
                    torch.empty((20, 2, heads_per_group, tile_tokens), dtype=torch.bfloat16, device=dev),
                    torch.empty((20, 2, heads_per_group, 128), dtype=torch.float32, device=dev),
                )
                workspace._cv_ring_bufs = cv_bufs
            swork, pwork, pvwork = cv_bufs
            r_vals = (
                tile_map,
                tile_counts,
                inputs.q,
                inputs.k_cache,
                inputs.v_cache,
                inputs.block_ids,
                zeros,
                bsout,
                bslse,
                workspace.out,
                swork,
                pwork,
                pvwork,
            )
            producer_fn = _bf16_mtp1_bucket_manual_cv_kernel
            r_resolved = _resolve_manual_cv_launcher((20,), r_vals, r_csts, r_key)
        else:
            r_csts = (
                inputs.k_cache.shape[0] * 64,
                inputs.block_ids.shape[1],
                heads_per_group,
                128,
                tile_tokens,
                max_tasks,
                inputs.q.stride(0),
                inputs.q.stride(1),
                inputs.k_cache.stride(0),
                inputs.k_cache.stride(1),
                inputs.k_cache.stride(2),
                inputs.v_cache.stride(0),
                inputs.v_cache.stride(1),
                inputs.v_cache.stride(2),
                inputs.block_ids.stride(0),
                hq,
                workspace.out.stride(0),
                workspace.out.stride(1),
            )
            r_key = (r_csts, inputs.q.dtype)
            r_vals = (
                tmap,
                inputs.q,
                inputs.k_cache,
                inputs.v_cache,
                inputs.block_ids,
                inputs.kv_lens,
                zeros,
                bsout,
                bslse,
                workspace.out,
            )
            producer_fn = _bf16_mtp1_bucket_raw_kernel
            r_resolved = resolve_launcher(producer_fn, (20,), r_vals, r_csts, _RAW_LAUNCH_OPTS, cache_key=r_key)
        fin_spec = None
        if has_multi:
            fin_grid = (min(batch * hkv, 20),)
            f_vals = (bsout, bslse, rpairs, rcount, workspace.out)
            f_csts = (
                heads_per_group,
                hq,
                128,
                workspace.out.stride(0),
                workspace.out.stride(1),
            )
            fin_spec = (_bf16_mtp1_bucket_finalize_kernel, fin_grid, f_vals, f_csts, (f_csts, inputs.q.dtype))
        f_resolved = None
        if fin_spec is not None:
            fin_fn, fin_grid, fin_vals, fin_csts, fin_key = fin_spec
            fr = resolve_launcher(fin_fn, fin_grid, fin_vals, fin_csts, _FIN_LAUNCH_OPTS, cache_key=fin_key)
            if fr is not None:
                f_resolved = (fr[0], fr[1], fr[2], fin_grid[0], fin_vals, fin_csts)
        workspace._mtp1_plan = (
            inputs.q,
            inputs.k_cache,
            inputs.v_cache,
            inputs.block_ids,
            inputs.kv_lens,
            workspace.full_producer_splits,
            producer_fn,
            (20,),
            r_vals,
            r_csts,
            r_key,
            fin_spec,
            r_resolved,
            f_resolved,
        )
        return workspace.out

    use_raw = (
        _gather_pages is not None
        and workspace.pages_per_split % 8 == 0
        and _supports_raw_decode(inputs)
        and _raw_toolchain_available()
    )
    if use_raw:
        zeros = _zero_page(inputs.q.device, inputs.q.dtype)
        raw_values = (
            workspace.producer_task_map,
            inputs.q,
            inputs.k_cache,
            inputs.v_cache,
            inputs.block_ids,
            inputs.kv_lens,
            zeros,
            workspace.split_out,
            workspace.split_lse,
            workspace.out,
        )
        raw_constants = (
            inputs.k_cache.shape[0] * 64,
            inputs.block_ids.shape[1],
            heads_per_group,
            128,
            RAW_TILE_TOKENS,
            workspace.pages_per_split // 8,
            inputs.q.stride(0),
            inputs.q.stride(1),
            inputs.k_cache.stride(0),
            inputs.k_cache.stride(1),
            inputs.k_cache.stride(2),
            inputs.v_cache.stride(0),
            inputs.v_cache.stride(1),
            inputs.v_cache.stride(2),
            inputs.block_ids.stride(0),
            workspace.split_out.stride(0),
            workspace.split_out.stride(1),
            workspace.split_out.stride(2),
            workspace.split_lse.stride(0),
            workspace.split_lse.stride(1),
            workspace.out.stride(0),
            workspace.out.stride(1),
            workspace.compact_producer,
            workspace.max_splits == 1,
        )
        raw_key = (raw_constants, inputs.q.dtype)
        fin_spec = None
        if workspace.max_splits > 1 and not workspace.hierarchical_reduction:
            f_vals = (
                workspace.split_out,
                workspace.split_lse,
                inputs.kv_lens,
                workspace.out,
            )
            f_csts = (
                heads_per_group,
                64,
                workspace.pages_per_split,
                128,
                workspace.split_out.stride(0),
                workspace.split_out.stride(1),
                workspace.split_out.stride(2),
                workspace.split_lse.stride(0),
                workspace.split_lse.stride(1),
                workspace.out.stride(0),
                workspace.out.stride(1),
            )
            fin_spec = (_bf16_mtp1_finalize_kernel, (batch, hkv), f_vals, f_csts, (f_csts, inputs.q.dtype))
        if workspace.max_splits == 1 or fin_spec is not None:
            workspace._mtp1_plan = (
                inputs.q,
                inputs.k_cache,
                inputs.v_cache,
                inputs.block_ids,
                inputs.kv_lens,
                workspace.full_producer_splits,
                _bf16_mtp1_raw_kernel,
                producer_grid,
                raw_values,
                raw_constants,
                raw_key,
                fin_spec,
                None,
                None,
            )
        cached_launch(
            _bf16_mtp1_raw_kernel,
            producer_grid,
            raw_values,
            raw_constants,
            _RAW_LAUNCH_OPTS,
            cache_key=raw_key,
        )
        if fin_spec is not None:
            fin_fn, fin_grid, fin_vals, fin_csts, fin_key = fin_spec
            cached_launch(fin_fn, fin_grid, fin_vals, fin_csts, _FIN_LAUNCH_OPTS, cache_key=fin_key)
            return workspace.out
    else:
        _bf16_mtp_gather_v_kernel[producer_grid](
            workspace.producer_task_map,
            inputs.v_cache,
            inputs.block_ids,
            inputs.kv_lens,
            workspace.gather_v,
            BLOCK_SIZE=64,
            D=128,
            PAGES_PER_SPLIT=workspace.pages_per_split,
            V_SBLOCK=inputs.v_cache.stride(0),
            V_STOKEN=inputs.v_cache.stride(1),
            V_SHEAD=inputs.v_cache.stride(2),
            V_SD=inputs.v_cache.stride(3),
            BID_SB=inputs.block_ids.stride(0),
            GK_SB=workspace.gather_v.stride(0),
            GK_SH=workspace.gather_v.stride(1),
            GK_SP=workspace.gather_v.stride(2),
            USE_TASK_MAP=workspace.compact_producer,
            num_warps=4,
            num_stages=1,
        )
        _bf16_mtp1_page_kernel[producer_grid](
            workspace.producer_task_map,
            inputs.q,
            inputs.k_cache,
            workspace.gather_v,
            inputs.block_ids,
            inputs.kv_lens,
            workspace.split_out,
            workspace.split_lse,
            workspace.out,
            HEADS_PER_GROUP=heads_per_group,
            BLOCK_SIZE=64,
            D=128,
            PAGES_PER_SPLIT=workspace.pages_per_split,
            PAGES_PER_DOT=PAGES_PER_DOT,
            Q_SB=inputs.q.stride(0),
            Q_SH=inputs.q.stride(1),
            K_SBLOCK=inputs.k_cache.stride(0),
            K_STOKEN=inputs.k_cache.stride(1),
            K_SHEAD=inputs.k_cache.stride(2),
            K_SD=inputs.k_cache.stride(3),
            BID_SB=inputs.block_ids.stride(0),
            GK_SB=workspace.gather_v.stride(0),
            GK_SH=workspace.gather_v.stride(1),
            GK_SP=workspace.gather_v.stride(2),
            SO_SB=workspace.split_out.stride(0),
            SO_SP=workspace.split_out.stride(1),
            SO_SH=workspace.split_out.stride(2),
            SL_SB=workspace.split_lse.stride(0),
            SL_SP=workspace.split_lse.stride(1),
            O_SB=workspace.out.stride(0),
            O_SH=workspace.out.stride(1),
            USE_TASK_MAP=workspace.compact_producer,
            DIRECT_OUTPUT=workspace.max_splits == 1,
            FULL_SPLITS=workspace.full_producer_splits,
            # Use fewer warps for direct output than for split-output accumulation.
            num_warps=4 if workspace.max_splits == 1 else 8,
            num_stages=1,
        )
    if workspace.max_splits == 1:
        pass
    elif workspace.hierarchical_reduction:
        r_vals = (
            workspace.reduce_task_map,
            workspace.split_out,
            workspace.split_lse,
            inputs.kv_lens,
            workspace.reduced_out,
            workspace.reduced_lse,
            workspace.out,
        )
        r_csts = (
            heads_per_group,
            64 * workspace.pages_per_split,
            SPLITS_PER_REDUCTION,
            128,
            workspace.split_out.stride(0),
            workspace.split_out.stride(1),
            workspace.split_out.stride(2),
            workspace.split_lse.stride(0),
            workspace.split_lse.stride(1),
            workspace.reduced_out.stride(0),
            workspace.reduced_out.stride(1),
            workspace.reduced_out.stride(2),
            workspace.reduced_lse.stride(0),
            workspace.reduced_lse.stride(1),
            workspace.out.stride(0),
            workspace.out.stride(1),
        )
        cached_launch(_bf16_mtp1_reduce_splits_kernel, (workspace.num_reduce_tasks,), r_vals, r_csts, {"num_warps": 4, "num_stages": 1})
        f_vals = (
            workspace.final_task_map,
            workspace.reduced_out,
            workspace.reduced_lse,
            inputs.kv_lens,
            workspace.out,
        )
        f_csts = (
            heads_per_group,
            64 * workspace.pages_per_split * SPLITS_PER_REDUCTION,
            128,
            workspace.reduced_out.stride(0),
            workspace.reduced_out.stride(1),
            workspace.reduced_out.stride(2),
            workspace.reduced_lse.stride(0),
            workspace.reduced_lse.stride(1),
            workspace.out.stride(0),
            workspace.out.stride(1),
        )
        cached_launch(_bf16_mtp1_finalize_groups_kernel, (workspace.num_final_tasks,), f_vals, f_csts, {"num_warps": 4, "num_stages": 1})
    else:
        f_vals = (
            workspace.split_out,
            workspace.split_lse,
            inputs.kv_lens,
            workspace.out,
        )
        f_csts = (
            heads_per_group,
            64,
            workspace.pages_per_split,
            128,
            workspace.split_out.stride(0),
            workspace.split_out.stride(1),
            workspace.split_out.stride(2),
            workspace.split_lse.stride(0),
            workspace.split_lse.stride(1),
            workspace.out.stride(0),
            workspace.out.stride(1),
        )
        cached_launch(_bf16_mtp1_finalize_kernel, (inputs.batch, hkv), f_vals, f_csts, {"num_warps": 4, "num_stages": 1})
    return workspace.out


def _attention_decode_ascend_bf16_mtp(
    inputs,
    workspace: AscendBF16MTP1Workspace,
    mtp: int,
    q_rows: int,
) -> torch.Tensor:
    if workspace.mtp != mtp or inputs.mtp != mtp:
        raise ValueError(f"MTP{mtp} attention requires an MTP{mtp} workspace")
    hq = int(inputs.q.shape[1])
    hkv = int(inputs.k_cache.shape[2])
    heads_per_group = hq // hkv
    producer_grid = (
        (workspace.num_producer_tasks,)
        if workspace.compact_producer
        else (inputs.batch, hkv, workspace.max_splits)
    )
    if mtp == 2:
        _bf16_mtp_gather_v_kernel[producer_grid](
            workspace.producer_task_map,
            inputs.v_cache,
            inputs.block_ids,
            inputs.kv_lens,
            workspace.gather_v,
            BLOCK_SIZE=64,
            D=128,
            PAGES_PER_SPLIT=workspace.pages_per_split,
            V_SBLOCK=inputs.v_cache.stride(0),
            V_STOKEN=inputs.v_cache.stride(1),
            V_SHEAD=inputs.v_cache.stride(2),
            V_SD=inputs.v_cache.stride(3),
            BID_SB=inputs.block_ids.stride(0),
            GK_SB=workspace.gather_v.stride(0),
            GK_SH=workspace.gather_v.stride(1),
            GK_SP=workspace.gather_v.stride(2),
            USE_TASK_MAP=workspace.compact_producer,
            num_warps=4,
            num_stages=1,
        )
        _bf16_mtp_page_kernel[producer_grid](
            workspace.producer_task_map,
            inputs.q,
            inputs.k_cache,
            workspace.gather_v,
            inputs.block_ids,
            inputs.kv_lens,
            workspace.split_out,
            workspace.split_lse,
            NUM_SEQ_Q=mtp,
            Q_ROWS=q_rows,
            H_Q=hq,
            HEADS_PER_GROUP=heads_per_group,
            BLOCK_SIZE=64,
            D=128,
            PAGES_PER_SPLIT=workspace.pages_per_split,
            Q_SB=inputs.q.stride(0),
            Q_SH=inputs.q.stride(1),
            K_SBLOCK=inputs.k_cache.stride(0),
            K_STOKEN=inputs.k_cache.stride(1),
            K_SHEAD=inputs.k_cache.stride(2),
            K_SD=inputs.k_cache.stride(3),
            BID_SB=inputs.block_ids.stride(0),
            GV_SB=workspace.gather_v.stride(0),
            GV_SH=workspace.gather_v.stride(1),
            GV_SP=workspace.gather_v.stride(2),
            SO_SB=workspace.split_out.stride(0),
            SO_SP=workspace.split_out.stride(1),
            SO_SR=workspace.split_out.stride(2),
            SL_SB=workspace.split_lse.stride(0),
            SL_SP=workspace.split_lse.stride(1),
            USE_TASK_MAP=workspace.compact_producer,
            FULL_SPLITS=workspace.full_producer_splits,
            num_warps=4 if workspace.max_splits == 1 else 8,
            num_stages=1,
        )
    else:
        _bf16_mtp_qk_gather_v_kernel[producer_grid](
            workspace.producer_task_map,
            inputs.q,
            inputs.k_cache,
            inputs.v_cache,
            inputs.block_ids,
            inputs.kv_lens,
            workspace.gather_v,
            workspace.score_p,
            workspace.score_sum,
            NUM_SEQ_Q=mtp,
            Q_ROWS=q_rows,
            H_Q=hq,
            HEADS_PER_GROUP=heads_per_group,
            BLOCK_SIZE=64,
            D=128,
            PAGES_PER_SPLIT=workspace.pages_per_split,
            Q_SB=inputs.q.stride(0),
            Q_SH=inputs.q.stride(1),
            K_SBLOCK=inputs.k_cache.stride(0),
            K_STOKEN=inputs.k_cache.stride(1),
            K_SHEAD=inputs.k_cache.stride(2),
            K_SD=inputs.k_cache.stride(3),
            V_SBLOCK=inputs.v_cache.stride(0),
            V_STOKEN=inputs.v_cache.stride(1),
            V_SHEAD=inputs.v_cache.stride(2),
            V_SD=inputs.v_cache.stride(3),
            BID_SB=inputs.block_ids.stride(0),
            GV_SB=workspace.gather_v.stride(0),
            GV_SH=workspace.gather_v.stride(1),
            GV_SP=workspace.gather_v.stride(2),
            SP_SB=workspace.score_p.stride(0),
            SP_SH=workspace.score_p.stride(1),
            SP_SP=workspace.score_p.stride(2),
            SP_SR=workspace.score_p.stride(3),
            SS_SB=workspace.score_sum.stride(0),
            SS_SH=workspace.score_sum.stride(1),
            SS_SP=workspace.score_sum.stride(2),
            USE_TASK_MAP=workspace.compact_producer,
            FULL_SPLITS=workspace.full_producer_splits,
            num_warps=4 if workspace.max_splits == 1 else 8,
            num_stages=1,
        )
        _bf16_mtp_pv_kernel[producer_grid](
            workspace.producer_task_map,
            workspace.score_p,
            workspace.score_sum,
            workspace.gather_v,
            inputs.kv_lens,
            workspace.split_out,
            workspace.split_lse,
            NUM_SEQ_Q=mtp,
            Q_ROWS=q_rows,
            H_Q=hq,
            HEADS_PER_GROUP=heads_per_group,
            BLOCK_SIZE=64,
            D=128,
            PAGES_PER_SPLIT=workspace.pages_per_split,
            SP_SB=workspace.score_p.stride(0),
            SP_SH=workspace.score_p.stride(1),
            SP_SP=workspace.score_p.stride(2),
            SP_SR=workspace.score_p.stride(3),
            SS_SB=workspace.score_sum.stride(0),
            SS_SH=workspace.score_sum.stride(1),
            SS_SP=workspace.score_sum.stride(2),
            GV_SB=workspace.gather_v.stride(0),
            GV_SH=workspace.gather_v.stride(1),
            GV_SP=workspace.gather_v.stride(2),
            SO_SB=workspace.split_out.stride(0),
            SO_SP=workspace.split_out.stride(1),
            SO_SR=workspace.split_out.stride(2),
            SL_SB=workspace.split_lse.stride(0),
            SL_SP=workspace.split_lse.stride(1),
            USE_TASK_MAP=workspace.compact_producer,
            num_warps=4 if workspace.max_splits == 1 else 8,
            num_stages=1,
        )
    if workspace.hierarchical_reduction:
        _bf16_mtp_reduce_splits_kernel[(workspace.num_reduce_tasks * mtp,)](
            workspace.reduce_task_map,
            workspace.split_out,
            workspace.split_lse,
            inputs.kv_lens,
            workspace.reduced_out,
            workspace.reduced_lse,
            workspace.out,
            TOKENS_PER_SPLIT=64 * workspace.pages_per_split,
            SPLITS_PER_REDUCTION=SPLITS_PER_REDUCTION,
            RO_SB=workspace.reduced_out.stride(0),
            RO_SG=workspace.reduced_out.stride(1),
            RO_SR=workspace.reduced_out.stride(2),
            RL_SB=workspace.reduced_lse.stride(0),
            RL_SG=workspace.reduced_lse.stride(1),
            NUM_SEQ_Q=mtp,
            H_Q=hq,
            D=128,
            SO_SB=workspace.split_out.stride(0),
            SO_SP=workspace.split_out.stride(1),
            SO_SR=workspace.split_out.stride(2),
            SL_SB=workspace.split_lse.stride(0),
            SL_SP=workspace.split_lse.stride(1),
            O_SB=workspace.out.stride(0),
            O_SH=workspace.out.stride(1),
            num_warps=4,
            num_stages=1,
        )
        _bf16_mtp_finalize_groups_kernel[(workspace.num_final_tasks * mtp,)](
            workspace.final_task_map,
            workspace.reduced_out,
            workspace.reduced_lse,
            inputs.kv_lens,
            workspace.out,
            TOKENS_PER_GROUP=(
                64 * workspace.pages_per_split * SPLITS_PER_REDUCTION
            ),
            RO_SB=workspace.reduced_out.stride(0),
            RO_SG=workspace.reduced_out.stride(1),
            RO_SR=workspace.reduced_out.stride(2),
            RL_SB=workspace.reduced_lse.stride(0),
            RL_SG=workspace.reduced_lse.stride(1),
            NUM_SEQ_Q=mtp,
            H_Q=hq,
            D=128,
            O_SB=workspace.out.stride(0),
            O_SH=workspace.out.stride(1),
            num_warps=4,
            num_stages=1,
        )
    else:
        _bf16_mtp_finalize_kernel[(inputs.batch, mtp * hq)](
            workspace.split_out,
            workspace.split_lse,
            inputs.kv_lens,
            workspace.out,
            TOKENS_PER_SPLIT=64 * workspace.pages_per_split,
            MAX_SPLITS=SPLITS_PER_REDUCTION,
            NUM_SEQ_Q=mtp,
            H_Q=hq,
            D=128,
            SO_SB=workspace.split_out.stride(0),
            SO_SP=workspace.split_out.stride(1),
            SO_SR=workspace.split_out.stride(2),
            SL_SB=workspace.split_lse.stride(0),
            SL_SP=workspace.split_lse.stride(1),
            O_SB=workspace.out.stride(0),
            O_SH=workspace.out.stride(1),
            num_warps=4,
            num_stages=1,
        )
    return workspace.out


def attention_decode_ascend_bf16_mtp2(
    inputs,
    workspace: AscendBF16MTP1Workspace,
) -> torch.Tensor:
    return _attention_decode_ascend_bf16_mtp(inputs, workspace, 2, 16)


def attention_decode_ascend_bf16_mtp3(
    inputs,
    workspace: AscendBF16MTP1Workspace,
) -> torch.Tensor:
    return _attention_decode_ascend_bf16_mtp(inputs, workspace, 3, 32)


def attention_decode_ascend_bf16_mtp4(
    inputs,
    workspace: AscendBF16MTP1Workspace,
) -> torch.Tensor:
    return _attention_decode_ascend_bf16_mtp(inputs, workspace, 4, 32)
