# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0.
# NVIDIA NSA kernels derived from flash-linear-attention (MIT); see LICENSE.fla.
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from flag_attn.nsa.index import prepare_chunk_offsets
from flag_attn.nsa.utils import tensor_cache


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "USE_BLOCK_COUNTS": lambda args: isinstance(args["block_counts"], torch.Tensor),
    }
)
@triton.jit(do_not_specialize=["T", "N", "TC"])
def prepare_block_csr_kernel(
    block_indices,
    block_counts,
    cu_seqlens,
    chunk_offsets,
    cursor,
    csr_indices,
    csr_offsets,
    N,
    T,
    H: tl.constexpr,
    S: tl.constexpr,
    S_PAD: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    TC,
    LOG_N: tl.constexpr,
    COUNT_ONLY: tl.constexpr,
    USE_BLOCK_COUNTS: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HIST_BINS: tl.constexpr = 0,
    TILE_CURSOR: tl.constexpr = False,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    o_t = i_t * BT + tl.arange(0, BT)
    o_s = tl.arange(0, S_PAD)
    m_t = o_t < T
    # [BT] flattened (batch, query, kv-head) index; int64 to keep address arithmetic safe at large T
    i_qh = ((i_b * T).to(tl.int64) + o_t) * H + i_h

    # [BT, S_PAD] selected blocks, masked to each query's valid causal in-range slots
    b_m = m_t[:, None] & (o_s[None, :] < S)
    b_i = tl.load(block_indices + i_qh[:, None] * S + o_s[None, :], mask=b_m, other=-1).to(tl.int64)
    if USE_BLOCK_COUNTS:
        b_m = b_m & (o_s[None, :] < tl.load(block_counts + i_qh, mask=m_t, other=0)[:, None])
    else:
        b_m = b_m & (o_s[None, :] < block_counts)
    b_m = b_m & (b_i >= 0) & (b_i < TC) & (b_i * BS <= o_t[:, None])

    if IS_VARLEN:
        # vectorized binary search for the sequence holding each query (LOG_N steps cover N sequences)
        lo, hi = tl.zeros([BT], dtype=tl.int32), tl.full([BT], N, dtype=tl.int32)
        for _ in tl.static_range(LOG_N):
            mid = tl.minimum((lo + hi) // 2, N - 1)
            go = tl.load(cu_seqlens + mid + 1, mask=m_t, other=0) <= o_t
            lo, hi = tl.where(go, mid + 1, lo), tl.where(go, hi, mid)
        bos = tl.load(cu_seqlens + lo, mask=m_t, other=0).to(tl.int64)
        eos = tl.load(cu_seqlens + lo + 1, mask=m_t, other=0).to(tl.int64)
        # Block indices and causal positions are local to each packed sequence.
        b_m = b_m & (b_i < tl.cdiv(eos - bos, BS)[:, None]) & (b_i * BS <= (o_t - bos)[:, None])
        block_base = tl.load(chunk_offsets + lo, mask=m_t, other=0).to(tl.int64)
        block_id = (block_base[:, None] + b_i) * H + i_h
    else:
        block_id = (i_b * H + i_h) * TC + b_i

    if COUNT_ONLY:
        if HIST_BINS > 0 and not IS_VARLEN:
            # Combine duplicate block selections inside each CTA before global atomics.
            counts = tl.histogram(
                tl.reshape(b_i.to(tl.int32), [BT * S_PAD]), HIST_BINS, mask=tl.reshape(b_m, [BT * S_PAD])
            )
            bins = tl.arange(0, HIST_BINS)
            if TILE_CURSOR:
                # A private histogram row per query tile removes inter-CTA contention.
                tl.store(cursor + (i_bh * tl.cdiv(T, BT) + i_t) * HIST_BINS + bins, counts)
            else:
                tl.atomic_add(
                    csr_offsets + (i_b * H + i_h) * TC + bins + 1,
                    counts,
                    mask=(bins < TC) & (counts > 0),
                    sem="relaxed",
                )
        else:
            tl.atomic_add(csr_offsets + block_id + 1, 1, mask=b_m, sem="relaxed")
    else:
        if TILE_CURSOR:
            counter = (i_bh * tl.cdiv(T, BT) + i_t) * HIST_BINS + b_i
        else:
            counter = block_id
        dst = tl.load(csr_offsets + block_id, mask=b_m, other=0).to(tl.int64) + tl.atomic_add(
            cursor + counter, 1, mask=b_m, sem="relaxed"
        )
        b_q = tl.broadcast_to((i_b * T + o_t)[:, None], (BT, S_PAD))
        tl.store(csr_indices + dst, b_q.to(csr_indices.dtype.element_ty), mask=b_m)


@tensor_cache
def prepare_block_csr(
    block_indices: torch.LongTensor,
    block_counts: torch.LongTensor | int,
    cu_seqlens: torch.LongTensor | None,
    chunk_indices: torch.LongTensor | None,
    num_blocks: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""
    Invert a per-query block selection into CSR (compressed sparse row) form.

    `block_indices[b, t, h, :]` lists the blocks query `t` (kv-head `h`) selects.
    The inverse maps each block to the queries that selected it,
    which a block-parallel backward (e.g. NSA `bwd_dkv`) needs.
    The result is CSR over a `[block, query]` matrix: `csr_indices` holds the selecting query positions grouped by block,
    and `csr_offsets` holds the per-block row offsets,
    so block `i` owns `csr_indices[csr_offsets[i]:csr_offsets[i + 1]]`.

    Block ids follow the launching kernel's program-id layout:
    `(b * H + h) * num_blocks + s` for dense, `(global_block + s) * H + h` for varlen,
    where the varlen block base comes from an in-kernel binary search over `cu_seqlens` into `chunk_offsets`.
    Short problems use a counting-then-scatter sort (`csr_indices` over-allocated to its upper bound, so its length
    need not be read back to the host). Dense long problems use private per-tile histograms and
    exclusive tile prefixes, yielding query-chunk-ordered rows without inter-tile scatter contention.

    Example (dense, B = H = 1, block_size = 1 so block b covers token b; causal needs b <= t):

        # input: each query lists the blocks it selects, -1 is padding
        block_indices[0, :, 0, :] =
            [[ 0, -1],   # query 0 selects block 0
             [ 0,  1],   # query 1 selects blocks 0, 1
             [ 1,  2],   # query 2 selects blocks 1, 2
             [ 0,  3]]   # query 3 selects blocks 0, 3

        # invert -> which queries selected each block:
        #   block 0: queries 0, 1, 3
        #   block 1: queries 1, 2
        #   block 2: query 2
        #   block 3: query 3

        csr_indices = [0, 1, 3,  1, 2,  2,  3]   # 7 selections, grouped by block (order within a block is arbitrary)
        csr_offsets = [0, 3, 5, 6, 7]            # block i's queries = csr_indices[csr_offsets[i]:csr_offsets[i+1]]

    Args:
        block_indices (torch.LongTensor):
            Selected block ids of shape `[B, T, H, S]`, padded with `-1`.
        block_counts (torch.LongTensor or int):
            Number of valid slots per query, a `[B, T, H]` tensor or an int.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths for variable-length packing. Default: `None` (dense).
        chunk_indices (torch.LongTensor):
            Per-chunk `(sequence, local-block)` index pairs; read only to size the varlen block-id space.
        num_blocks (int):
            Number of blocks per `(batch, head)`, i.e. the dense kernel's `TC`.
        block_size (int):
            Selected block size, used for the causal check and varlen block ids.

    Returns:
        csr_indices (torch.Tensor):
            `int32` selecting query positions, grouped by block; absolute (`b * T + t`).
        csr_offsets (torch.Tensor):
            `int32` CSR row offsets of shape `[NB + 1]`, one per block plus a final end offset.
    """
    B, T, H, S = block_indices.shape
    N = 0 if cu_seqlens is None else cu_seqlens.numel() - 1
    NB = B * H * num_blocks if cu_seqlens is None else chunk_indices.shape[0] * H
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, block_size) if cu_seqlens is not None else None

    workspace = block_indices.new_zeros(2 * NB + 1, dtype=torch.int32)
    csr_offsets = workspace[: NB + 1]
    cursor = workspace[NB + 1 :]
    csr_indices = block_indices.new_empty(B * T * H * S, dtype=torch.int32)

    BT = 256 if T >= 8192 and S <= 16 else max(1, min(128, triton.next_power_of_2(max(1, 2048 // S))))
    grid = (triton.cdiv(T, BT), B * H)
    tile_cursor = (
        cu_seqlens is None
        and T >= 8192
        and num_blocks <= 2048
        and B * H * grid[0] * triton.next_power_of_2(num_blocks) <= 16 * 1024 * 1024
    )
    if tile_cursor:
        hist_bins = triton.next_power_of_2(num_blocks)
        cursor = block_indices.new_empty((B * H, grid[0], hist_bins), dtype=torch.int32)
    # bucket LOG_N to avoid recompilation across varying sequence counts while cutting global loads
    if N <= 15:
        LOG_N = 4
    elif N <= 255:
        LOG_N = 8
    elif N <= 65535:
        LOG_N = 16
    else:
        LOG_N = 32

    # counting sort: tally per-block counts, prefix-sum them into start offsets, then scatter.
    # the two kernel passes can't merge -- the scatter position needs csr_offsets ready (global prefix sum).
    kwargs = dict(
        block_indices=block_indices,
        block_counts=block_counts,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        cursor=cursor,
        csr_indices=csr_indices,
        csr_offsets=csr_offsets,
        N=N,
        T=T,
        H=H,
        S=S,
        S_PAD=triton.next_power_of_2(S),
        BT=BT,
        BS=block_size,
        TC=num_blocks,
        LOG_N=LOG_N,
        TILE_CURSOR=tile_cursor,
        HIST_BINS=triton.next_power_of_2(num_blocks) if cu_seqlens is None and num_blocks <= 2048 and T >= 8192 else 0,
    )
    prepare_block_csr_kernel[grid](**kwargs, COUNT_ONLY=True, num_warps=4)
    if tile_cursor:
        # Exclusive per-tile prefixes guarantee query-chunk order within every row.
        prefixes = cursor.cumsum(1, dtype=torch.int32)
        csr_offsets[1:] = prefixes[:, -1, :num_blocks].reshape(-1)
        prefixes -= cursor
        kwargs["cursor"] = prefixes
    csr_offsets.cumsum_(0)
    prepare_block_csr_kernel[grid](**kwargs, COUNT_ONLY=False, num_warps=4)
    return csr_indices, csr_offsets
