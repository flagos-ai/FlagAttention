# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MUSA InfLLM-V2 routing, attention, mask and cache kernels."""

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.language.extra.musa import libdevice

if TYPE_CHECKING:
    from flag_attn.infllmv2.operator import InfLLMV2Config

# The low bits encode the reversed block ID for stable tie-breaking.
_BLOCK_ID_BITS = tl.constexpr(16)
_MAX_BLOCK_COUNT = tl.constexpr(1 << _BLOCK_ID_BITS.value)
_BLOCK_ID_MASK = tl.constexpr(_MAX_BLOCK_COUNT.value - 1)
_BF16_POS_INF = tl.constexpr(0x7F80)
_FORCED_BLOCK_PRIORITY = tl.constexpr(0x7FFF)


@triton.jit
def _infllmv2_compress_k_kernel(
    K, CuSeqlensK, CompressedK, NUM_KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
    KERNEL_SIZE: tl.constexpr, STRIDE: tl.constexpr, CAPACITY: tl.constexpr,
    BLOCK_W: tl.constexpr, BLOCK_D: tl.constexpr, WIDE_OFFSETS: tl.constexpr,
):
    window_idx, kv_head, batch_idx = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if WIDE_OFFSETS:
        window_idx = window_idx.to(tl.int64)
        batch_idx = batch_idx.to(tl.int64)
    start = tl.load(CuSeqlensK + batch_idx) + window_idx * STRIDE
    if start + KERNEL_SIZE > tl.load(CuSeqlensK + batch_idx + 1):
        return
    r = tl.arange(0, BLOCK_W)
    d = tl.arange(0, BLOCK_D)
    src = ((start + r[:, None]) * NUM_KV_HEADS + kv_head) * HEAD_DIM + d[None, :]
    x = tl.load(K + src, (r[:, None] < KERNEL_SIZE) & (d[None, :] < HEAD_DIM), 0.)
    avg = tl.sum(x.to(tl.float32), 0) / KERNEL_SIZE
    tl.store(
        CompressedK + ((batch_idx * NUM_KV_HEADS + kv_head) * CAPACITY + window_idx) * HEAD_DIM + d,
        avg, d < HEAD_DIM,
    )


def _compress_keys(
    k, cu_seqlens_k, max_seqlen_k, kernel_size, stride,
):
    # Padded head-major storage avoids reading dynamic lengths back to the CPU.
    capacity = max(1, (max_seqlen_k - kernel_size) // stride + 1)
    batch_size, num_kv_heads, head_dim = cu_seqlens_k.numel() - 1, *k.shape[1:]
    # Align adjacent score rows and key banks to a complete key tile.
    capacity = triton.cdiv(capacity, 64) * 64
    compressed_k = k.new_empty((batch_size, num_kv_heads, capacity, head_dim))
    _infllmv2_compress_k_kernel[(capacity, num_kv_heads, batch_size)](
        k, cu_seqlens_k, compressed_k, num_kv_heads, head_dim, kernel_size, stride, capacity,
        triton.next_power_of_2(kernel_size), triton.next_power_of_2(head_dim),
        max(k.numel(), compressed_k.numel()) >= 2**31,
    )
    return compressed_k


@triton.jit
def _compressed_causal_limit(
    compressed_len, query_len, query_idx, stride: tl.constexpr, CAUSAL: tl.constexpr,
):
    if CAUSAL:
        # OpenBMB mask.h aligns the suffix after compression, with C++
        # truncation toward zero for short query chunks.
        shift = compressed_len - tl.maximum(query_len + 1 - stride, 0) // stride
        return tl.minimum(compressed_len, tl.maximum(0, shift + (query_idx + 1) // stride - 1))
    return compressed_len + query_idx * 0


@triton.jit
def _infllmv2_stage1_kernel(
    Q, CuSeqlensQ, CuSeqlensK, FineK, CoarseK, Scores, softmax_scale,
    NUM_KV_HEADS: tl.constexpr, GROUP_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
    K1_SIZE: tl.constexpr, K1_STRIDE: tl.constexpr, K2_SIZE: tl.constexpr,
    K2_STRIDE: tl.constexpr, FINE_CAPACITY: tl.constexpr, COARSE_CAPACITY: tl.constexpr,
    CAUSAL: tl.constexpr, BLOCK_G: tl.constexpr, BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr, TOPK: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr, MASK_Q_TAIL: tl.constexpr,
):
    query_idx, kv_head, batch_idx = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    query_idx = query_idx * BLOCK_Q
    row = tl.load(CuSeqlensQ + batch_idx) + query_idx
    if WIDE_OFFSETS:
        row = row.to(tl.int64)
        batch_idx = batch_idx.to(tl.int64)
    query_len = tl.load(CuSeqlensQ + batch_idx + 1) - tl.load(CuSeqlensQ + batch_idx)
    if query_idx >= query_len:
        return
    kv_len = tl.load(CuSeqlensK + batch_idx + 1) - tl.load(CuSeqlensK + batch_idx)
    # Earlier rows take all visible blocks. Local blocks have forced scores,
    # so their fine logits cannot affect the selection. The last unforced
    # pooling window ends at (last_block - LOCAL_BLOCKS) * (BLOCK_SIZE // K1_STRIDE), exclusive.
    last_block = (kv_len - query_len + query_idx + BLOCK_Q - 1) // BLOCK_SIZE
    if CAUSAL:
        if last_block < TOPK:
            return
    fine_len = tl.maximum(kv_len - K1_SIZE + K1_STRIDE, 0) // K1_STRIDE
    coarse_len = tl.maximum(kv_len - K2_SIZE + K2_STRIDE, 0) // K2_STRIDE
    fine_end = _compressed_causal_limit(fine_len, query_len, query_idx + BLOCK_Q - 1, K1_STRIDE, CAUSAL)
    if CAUSAL:
        fine_end = tl.minimum(fine_end, tl.maximum(0, last_block - LOCAL_BLOCKS) * (BLOCK_SIZE // K1_STRIDE))
    coarse_end = _compressed_causal_limit(coarse_len, query_len, query_idx + BLOCK_Q - 1, K2_STRIDE, CAUSAL)
    g, d, j = tl.arange(0, BLOCK_G * BLOCK_Q), tl.arange(0, BLOCK_D), tl.arange(0, BLOCK_N)
    r = g // BLOCK_G
    q_offsets = (
        (((row + r[:, None]) * NUM_KV_HEADS + kv_head) * GROUP_SIZE + g[:, None] % BLOCK_G)
        * HEAD_DIM + d[None, :]
    )
    valid_q = (g[:, None] % BLOCK_G < GROUP_SIZE) & (d[None, :] < HEAD_DIM)
    if MASK_Q_TAIL:
        valid_q = valid_q & (query_idx + r[:, None] < query_len)
    q = tl.load(Q + q_offsets, valid_q, 0.)
    # Online coarse log-partition, one independent normalizer per query head.
    running_max = tl.full((BLOCK_G * BLOCK_Q,), -float("inf"), tl.float32)
    row_sum = tl.full((BLOCK_G * BLOCK_Q,), 0., tl.float32)
    for at in range(0, coarse_end, BLOCK_N):
        col = at + j
        ptr = (
            CoarseK + ((batch_idx * NUM_KV_HEADS + kv_head) * COARSE_CAPACITY + col[None, :])
            * HEAD_DIM + d[:, None]
        )
        keys = tl.load(ptr, d[:, None] < HEAD_DIM, 0.)
        limit = _compressed_causal_limit(coarse_len, query_len, query_idx + r, K2_STRIDE, CAUSAL)
        logits = tl.where(col[None, :] < limit[:, None], tl.dot(q, keys) * softmax_scale, -float("inf"))
        row_max = tl.maximum(running_max, tl.max(logits, 1))
        row_max = tl.maximum(row_max, -1.0e30)
        row_sum = row_sum * tl.exp(running_max - row_max) + tl.sum(tl.exp(logits - row_max[:, None]), 1)
        running_max = row_max
    # Match the MUSA FP32 log reference before BF16 rounding at the TopK boundary.
    log_sum = tl.log2(row_sum) * 0.6931471805599453
    coarse_lse = tl.where(row_sum > 0, running_max + log_sum, float("inf"))
    for at in range(0, fine_end, BLOCK_N):
        col = at + j
        ptr = (
            FineK + ((batch_idx * NUM_KV_HEADS + kv_head) * FINE_CAPACITY + col[None, :])
            * HEAD_DIM + d[:, None]
        )
        keys = tl.load(ptr, d[:, None] < HEAD_DIM, 0.)
        prob = libdevice.exp(tl.dot(q, keys) * softmax_scale - coarse_lse[:, None])
        grouped = tl.reshape(tl.where(g[:, None] % BLOCK_G < GROUP_SIZE, prob, 0.), (BLOCK_Q, BLOCK_G, BLOCK_N))
        score = tl.sum(grouped, 1)
        rows = tl.arange(0, BLOCK_Q)
        fine_limit = _compressed_causal_limit(fine_len, query_len, query_idx + rows, K1_STRIDE, CAUSAL)
        dst = Scores + ((row + rows[:, None]) * NUM_KV_HEADS + kv_head) * FINE_CAPACITY + col[None, :]
        valid_score = col[None, :] < tl.minimum(fine_limit, fine_end)[:, None]
        if MASK_Q_TAIL:
            valid_score = valid_score & (query_idx + rows[:, None] < query_len)
        tl.store(dst, score, valid_score)


@triton.jit
def _store_topk_blocks(Out, keys, rank, TOPK: tl.constexpr, WIDTH: tl.constexpr):
    best = tl.topk(keys, WIDTH)
    selected = _BLOCK_ID_MASK - (best & _BLOCK_ID_MASK).to(tl.int32)
    if WIDTH != TOPK:
        # Discard lower scores before restoring the winners to KV order.
        selected = tl.where(rank < TOPK, selected, _MAX_BLOCK_COUNT)
    tl.store(Out + rank, tl.sort(selected), rank < TOPK)


@triton.jit
def _infllmv2_select_blocks_kernel(
    Scores, CuQ, CuK, Out, rows, blocks, BLOCK_SIZE: tl.constexpr,
    TOPK: tl.constexpr, BLOCKS_PER_ROW: tl.constexpr,
):
    query, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tl.load(CuQ + batch) + query
    end = tl.load(CuQ + batch + 1)
    if row >= end:
        return
    length = tl.load(CuK + batch + 1) - tl.load(CuK + batch)
    visible = tl.minimum(blocks, tl.cdiv(length - (end - row) + 1, BLOCK_SIZE))
    index = head.to(tl.int64) * rows + row
    out = Out + index * TOPK
    selection_width: tl.constexpr = triton.next_power_of_2(TOPK)
    rank = tl.arange(0, selection_width)
    if visible <= TOPK:
        tl.store(out + rank, tl.where(rank < visible, rank, -1), rank < TOPK)
        return
    # Pre-pooled scores can be signed FP32. Canonicalize both zeros before ordering by sign.
    block = tl.arange(0, BLOCKS_PER_ROW)
    score = tl.load(Scores + index * blocks + block, block < visible, 0.).to(tl.float32)
    score = tl.where(score == score, score, -float("inf"))
    bits = score.to(tl.uint32, bitcast=True)
    bits = tl.where(score == 0., 0, bits).to(tl.uint32)
    sortable_bits = bits ^ tl.where(bits >> 31 != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
    key = (sortable_bits.to(tl.int64) << _BLOCK_ID_BITS) | (_BLOCK_ID_MASK - block).to(tl.int64)
    _store_topk_blocks(out, tl.where(block < visible, key, 0), rank, TOPK, selection_width)


def select_blocks(
    block_score: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    topk: int,
    block_size: int = 64,
    cu_seqlens_k: torch.Tensor | None = None,
    *,
    _allow_tle: bool = True,
) -> torch.Tensor:
    """Select from pre-pooled [KV heads, tokens, blocks] scores."""
    from flag_attn.infllmv2.forward import select_blocks as standard_select_blocks

    if topk <= 0 or (topk & (topk - 1)) == 0:
        return standard_select_blocks(
            block_score, cu_seqlens_q, topk, block_size, cu_seqlens_k, _allow_tle=_allow_tle,
        )
    if cu_seqlens_k is None:
        cu_seqlens_k = cu_seqlens_q
    if not all(t.is_contiguous() for t in (block_score, cu_seqlens_q, cu_seqlens_k)):
        raise ValueError("InfLLM-V2 Triton kernels require contiguous tensors")
    heads, rows, blocks = block_score.shape
    if block_size <= 0 or max(blocks, topk) > _MAX_BLOCK_COUNT.value:
        raise ValueError(f"Expected positive block size and at most {_MAX_BLOCK_COUNT.value} blocks")
    out = block_score.new_empty((heads, rows, topk), dtype=torch.int32)
    if rows and heads:
        max_q = int(cu_seqlens_q.diff().max().item())
        grid = (max_q, heads, cu_seqlens_q.numel() - 1)
        _infllmv2_select_blocks_kernel[grid](
            block_score, cu_seqlens_q, cu_seqlens_k, out, rows, blocks, block_size,
            topk, triton.next_power_of_2(max(topk, blocks)),
        )
    return out


@triton.jit
def _infllmv2_pool_topk_kernel(
    Scores, CuSeqlensQ, CuSeqlensK, SelectedBlocks, NUM_KV_HEADS: tl.constexpr,
    FINE_CAPACITY: tl.constexpr, POOL_SIZE: tl.constexpr, POOL_STRIDE: tl.constexpr,
    POOL_PADDING: tl.constexpr, BLOCK_SIZE: tl.constexpr, INIT_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr, TOPK: tl.constexpr, BLOCKS_PER_ROW: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr, CAUSAL: tl.constexpr,
):
    query_idx, kv_head, batch_idx = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tl.load(CuSeqlensQ + batch_idx) + query_idx
    if WIDE_OFFSETS:
        row = row.to(tl.int64)
    q_end = tl.load(CuSeqlensQ + batch_idx + 1)
    if row >= q_end:
        return
    kv_len = tl.load(CuSeqlensK + batch_idx + 1) - tl.load(CuSeqlensK + batch_idx)
    query_block = (kv_len - (q_end - row)) // BLOCK_SIZE
    last_block = query_block if CAUSAL else (kv_len - 1) // BLOCK_SIZE
    out = SelectedBlocks + (row * NUM_KV_HEADS + kv_head) * TOPK
    selection_width: tl.constexpr = triton.next_power_of_2(TOPK)
    rank = tl.arange(0, selection_width)
    if last_block < TOPK:
        tl.store(out + rank, tl.where(rank <= last_block, rank, -1), rank < TOPK)
        return
    block = tl.arange(0, BLOCKS_PER_ROW)
    if CAUSAL:
        forced = (block < INIT_BLOCKS) | (block >= last_block - LOCAL_BLOCKS)
    else:
        forced = (block < INIT_BLOCKS) | (
            (block <= query_block) & (block >= query_block - LOCAL_BLOCKS)
        )
    value = tl.full((BLOCKS_PER_ROW,), 0., tl.float32)
    for offset in tl.static_range(POOL_SIZE):
        col = block * POOL_STRIDE + offset - POOL_PADDING
        x = tl.load(Scores + (row * NUM_KV_HEADS + kv_head) * FINE_CAPACITY + col,
                    (col >= 0) & (col < FINE_CAPACITY) & ~forced, 0.)
        value = tl.maximum(value, x.to(tl.float32))
    # Nonnegative FP16/BF16 scores are exactly representable by their
    # 16-bit payload. Break ties by smaller block id, then restore KV order.
    bits = value.to(Scores.dtype.element_ty).to(tl.uint16, bitcast=True).to(tl.uint32)
    # Reserve a priority above +inf for mandatory blocks. Otherwise a
    # saturated remote score could displace the suffix consumed by Stage 2.
    bits = tl.where(forced, _FORCED_BLOCK_PRIORITY, tl.minimum(bits, _BF16_POS_INF)).to(tl.uint32)
    key = (bits << _BLOCK_ID_BITS) | (_BLOCK_ID_MASK - block).to(tl.uint32)
    keys = tl.where(block <= last_block, key, 0).to(tl.uint32)
    _store_topk_blocks(out, keys, rank, TOPK, selection_width)


# S5000 needs enough parallel work after pairing two query rows.
_PAIRED_ROWS_PER_UNIT = 32


def select_kv_blocks(
    q: torch.Tensor,
    k: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    config: "InfLLMV2Config | None",
    softmax_scale: float,
) -> torch.Tensor:
    k1_size, k1_stride = config.k1_kernel_size, config.k1_stride
    k2_size, k2_stride = config.k2_kernel_size, config.k2_stride
    block_size, topk = config.block_size, config.topk
    blocks_per_row = triton.next_power_of_2(max(topk, triton.cdiv(max_seqlen_k, block_size)))
    if blocks_per_row > _MAX_BLOCK_COUNT.value or topk <= 0:
        raise ValueError(f"Expected positive topk and at most {_MAX_BLOCK_COUNT.value} blocks")
    fine_k = _compress_keys(k, cu_seqlens_k, max_seqlen_k, k1_size, k1_stride)
    coarse_k = _compress_keys(k, cu_seqlens_k, max_seqlen_k, k2_size, k2_stride)
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads, fine_capacity = fine_k.shape[1:3]
    group_size = num_q_heads // num_kv_heads
    grid = (max_seqlen_q, num_kv_heads, cu_seqlens_q.numel() - 1)
    scores = q.new_zeros((total_q, num_kv_heads, fine_capacity))
    # Promote before multiplying by the row stride, including both the
    # producer and the consumer of the potentially quadratic score tensor.
    wide_offsets = max(
        q.numel(), fine_k.numel(), coarse_k.numel(), scores.numel(),
        total_q * num_kv_heads * topk,
    ) >= 2**31
    # Pair rows only when enough programs remain to hide latency. Each
    # single-row dot already fills the 32-row tile for groups above 16.
    block_q = 1
    if group_size <= 16 and max_seqlen_q > 1:
        units = torch.musa.get_device_properties(q.device).multi_processor_count
        if total_q * num_kv_heads >= _PAIRED_ROWS_PER_UNIT * units:
            block_q = 2
    mask_q_tail = block_q > 1 and (grid[2] > 1 or total_q % block_q != 0)
    _infllmv2_stage1_kernel[(triton.cdiv(max_seqlen_q, block_q), num_kv_heads, cu_seqlens_q.numel() - 1)](
        q, cu_seqlens_q, cu_seqlens_k, fine_k, coarse_k, scores, softmax_scale,
        num_kv_heads, group_size, head_dim, k1_size, k1_stride, k2_size, k2_stride,
        fine_capacity, coarse_k.shape[2], config.causal and max_seqlen_q > 1,
        max(16, triton.next_power_of_2(group_size)),
        max(16, triton.next_power_of_2(head_dim)), 64 // block_q, block_q, block_size,
        config.local_blocks, topk, wide_offsets, mask_q_tail, num_stages=1,
    )
    selected_blocks = torch.empty((total_q, num_kv_heads, topk), device=q.device, dtype=torch.int32)
    pool_padding = k1_size // k1_stride - 1
    _infllmv2_pool_topk_kernel[grid](
        scores, cu_seqlens_q, cu_seqlens_k, selected_blocks, num_kv_heads,
        fine_capacity, block_size // k1_stride + pool_padding, block_size // k1_stride,
        pool_padding, block_size,
        config.init_blocks, config.local_blocks, topk, blocks_per_row, wide_offsets, config.causal,
    )
    return selected_blocks


@triton.jit
def _infllmv2_attn_fwd_kernel(
    Q, K, V, CuSeqlensQ, CuSeqlensK, SelectedBlocks, Out, LSE, WindowOut, WindowLog2SumExp,
    softmax_scale, NUM_KV_HEADS: tl.constexpr, GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_SIZE: tl.constexpr, TOPK: tl.constexpr,
    BLOCK_G: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr, CAUSAL: tl.constexpr,
    SAVE_LSE: tl.constexpr, ALIGNED_KV: tl.constexpr, WINDOW_BLOCKS: tl.constexpr,
):
    # One program owns one query and a full group of heads sharing K/V.
    query_idx, kv_head, batch_idx = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if WINDOW_BLOCKS:
        query_idx = tl.num_programs(0) - 1 - query_idx
    row = tl.load(CuSeqlensQ + batch_idx) + query_idx
    q_end = tl.load(CuSeqlensQ + batch_idx + 1)
    if row >= q_end:
        return
    kv_start = tl.load(CuSeqlensK + batch_idx)
    if WIDE_OFFSETS:
        row = row.to(tl.int64)
        kv_start = kv_start.to(tl.int64)
    visible_tokens = tl.load(CuSeqlensK + batch_idx + 1) - kv_start
    if CAUSAL:
        visible_tokens = visible_tokens - (q_end - row) + 1
    num_blocks = tl.cdiv(visible_tokens, BLOCK_SIZE)
    if TOPK:
        num_blocks = tl.minimum(num_blocks, TOPK)

    g, d, n = tl.arange(0, BLOCK_G), tl.arange(0, BLOCK_D), tl.arange(0, BLOCK_N)
    head = (row * NUM_KV_HEADS + kv_head) * GROUP_SIZE + g
    q_offsets = head[:, None] * HEAD_DIM + d[None, :]
    valid = (g[:, None] < GROUP_SIZE) & (d[None, :] < HEAD_DIM)
    if visible_tokens <= 0:
        tl.store(Out + q_offsets, 0.0, valid)
        if SAVE_LSE:
            tl.store(LSE + head, float("inf"), g < GROUP_SIZE)
        return
    q = tl.load(Q + q_offsets, valid, 0.)
    acc = tl.full((BLOCK_G, BLOCK_D), 0., tl.float32)
    row_max = tl.full((BLOCK_G,), -float("inf"), tl.float32)
    row_sum = tl.full((BLOCK_G,), 0., tl.float32)

    if WINDOW_BLOCKS:
        # Merge the shared suffix as one normalized softmax contribution.
        num_blocks = tl.maximum(num_blocks - WINDOW_BLOCKS, 0)
        acc = tl.load(WindowOut + q_offsets, valid, 0.)
        row_sum = tl.full((BLOCK_G,), 1., tl.float32)
        row_max = tl.load(WindowLog2SumExp + head, g < GROUP_SIZE, 0.)

    for step in range(0, num_blocks * tl.cdiv(BLOCK_SIZE, BLOCK_N)):
        rank = step // tl.cdiv(BLOCK_SIZE, BLOCK_N)
        if TOPK:
            block = tl.load(SelectedBlocks + (row * NUM_KV_HEADS + kv_head) * TOPK + rank)
        else:
            block = rank
        offset = step % tl.cdiv(BLOCK_SIZE, BLOCK_N) * BLOCK_N + n
        col = block * BLOCK_SIZE + offset
        active = (col < visible_tokens) & (offset < BLOCK_SIZE)
        kv_offsets = ((kv_start + col[:, None]) * NUM_KV_HEADS + kv_head) * HEAD_DIM + d[None, :]
        mask = active[:, None] & (d[None, :] < HEAD_DIM)
        if ALIGNED_KV:
            key = tl.load(K + kv_offsets)
            val = tl.load(V + kv_offsets)
        else:
            key = tl.load(K + kv_offsets, mask, 0.)
            val = tl.load(V + kv_offsets, mask, 0.)
        score = tl.dot(q, tl.trans(key)) * (softmax_scale * 1.4426950408889634)
        if not WINDOW_BLOCKS or BLOCK_SIZE % BLOCK_N != 0:
            score = tl.where(active[None, :], score, -float("inf"))
        new_row_max = tl.maximum(row_max, tl.max(score, 1))
        p = tl.exp2(score - new_row_max[:, None])
        alpha = tl.exp2(row_max - new_row_max)
        row_sum = alpha * row_sum + tl.sum(p, 1)
        acc = alpha[:, None] * acc + tl.dot(p.to(q.dtype), val)
        row_max = new_row_max
    tl.store(Out + q_offsets, acc / row_sum[:, None], valid)
    if SAVE_LSE:
        tl.store(LSE + head, row_max * 0.6931471805599453 + tl.log(row_sum), g < GROUP_SIZE)


@triton.jit
def _infllmv2_shared_window_fwd_kernel(
    Q, K, V, Out, WindowLog2SumExp, prefix_len, softmax_scale, NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    WINDOW_BLOCKS: tl.constexpr,
):
    # Flatten adjacent queries and their 16 heads into a single matrix.
    # Tiles never cross a 64-token boundary. Only the last block needs masking.
    tile, kv_head = tl.num_programs(0) - 1 - tl.program_id(0), tl.program_id(1)
    r = tl.arange(0, BLOCK_M)
    d = tl.arange(0, HEAD_DIM)
    row = tile * (BLOCK_M // 16) + r // 16
    head = (row * NUM_KV_HEADS + kv_head) * 16 + r % 16
    q_offsets = head[:, None] * HEAD_DIM + d[None, :]
    q = tl.load(Q + q_offsets)
    last_block = (prefix_len + tile * (BLOCK_M // 16)) // 64
    first_block = 0
    if WINDOW_BLOCKS:
        first_block = tl.maximum(0, last_block + 1 - WINDOW_BLOCKS)
    running_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    row_sum = tl.full((BLOCK_M,), 0., tl.float32)
    acc = tl.full((BLOCK_M, HEAD_DIM), 0., tl.float32)
    for start in range(first_block * 64, (last_block + 1) * 64, BLOCK_N):
        col = start + tl.arange(0, BLOCK_N)
        kv_offsets = (col[:, None] * NUM_KV_HEADS + kv_head) * HEAD_DIM + d[None, :]
        if not WINDOW_BLOCKS:
            kv_len = prefix_len + tl.num_programs(0) * (BLOCK_M // 16)
            kv_offsets = (kv_head * kv_len + col[:, None]) * HEAD_DIM + d[None, :]
        k = tl.load(K + kv_offsets)
        v = tl.load(V + kv_offsets)
        logits = tl.dot(q, tl.trans(k)) * (softmax_scale * 1.4426950408889634)
        if start >= last_block * 64:
            logits = tl.where(col[None, :] <= prefix_len + row[:, None], logits, -float("inf"))
        row_max = tl.maximum(running_max, tl.max(logits, 1))
        prob = tl.exp2(logits - row_max[:, None])
        factor = tl.exp2(running_max - row_max)
        row_sum = row_sum * factor + tl.sum(prob, 1)
        acc = tl.dot(prob.to(q.dtype), v, acc * factor[:, None])
        running_max = row_max
    tl.store(Out + q_offsets, acc / row_sum[:, None])
    if WINDOW_BLOCKS:
        tl.store(WindowLog2SumExp + head, running_max + tl.log2(row_sum))


@triton.jit
def _infllmv2_packed_window_fwd_kernel(
    Q, K, V, CuQ, CuK, Out, Stats, scale, KV_HEADS: tl.constexpr, GROUP: tl.constexpr,
    DIM: tl.constexpr, BLOCK_SIZE: tl.constexpr, WINDOW: tl.constexpr, CAUSAL: tl.constexpr,
    SAVE_LSE: tl.constexpr, WIDE: tl.constexpr, TILE_G: tl.constexpr, TILE_D: tl.constexpr, TILE_N: tl.constexpr,
):
    # Each program shares KV between adjacent queries in the same sequence.
    tile_start, lane, batch = tl.program_id(0) * (32 // TILE_G), tl.program_id(1), tl.program_id(2)
    kv_head = lane // tl.cdiv(GROUP, TILE_G)
    group_start = lane % tl.cdiv(GROUP, TILE_G) * TILE_G
    q0 = tl.load(CuQ + batch)
    if WIDE:
        q0 = q0.to(tl.int64)
    nq = tl.load(CuQ + batch + 1) - q0
    if tile_start >= nq:
        return
    k0 = tl.load(CuK + batch)
    if WIDE:
        k0 = k0.to(tl.int64)
    nk = tl.load(CuK + batch + 1) - k0
    r = tl.arange(0, 32)
    d = tl.arange(0, TILE_D)
    j = tl.arange(0, TILE_N)
    qi = tile_start + r // TILE_G
    g = group_start + r % TILE_G
    valid = (qi < nq) & (g < GROUP)
    head = ((q0.to(tl.int64) + qi) * KV_HEADS + kv_head) * GROUP + g
    offsets = head[:, None] * DIM + d[None, :]
    mask = valid[:, None] & (d[None, :] < DIM)
    q = tl.load(Q + offsets, mask, 0.)
    # Scan the union, but mask each row separately across block boundaries.
    end = nk + qi * 0
    stop = nk
    if CAUSAL:
        end = nk - nq + qi + 1
        stop = tl.minimum(nk, nk - nq + tile_start + 32 // TILE_G)
    begin = end * 0
    first = nk * 0
    if WINDOW:
        begin = tl.maximum(0, (end - 1) // BLOCK_SIZE + 1 - WINDOW) * BLOCK_SIZE
        first = tl.maximum(0, (nk - nq + tile_start) // BLOCK_SIZE + 1 - WINDOW) * BLOCK_SIZE
    peak = tl.full((32,), -float("inf"), tl.float32)
    total = tl.full((32,), 0., tl.float32)
    acc = tl.full((32, TILE_D), 0., tl.float32)
    for start in range(first, stop, TILE_N):
        col = start + j
        kv = ((k0.to(tl.int64) + col[:, None]) * KV_HEADS + kv_head) * DIM + d[None, :]
        active = (col[:, None] < stop) & (d[None, :] < DIM)
        key = tl.load(K + kv, active, 0.)
        value = tl.load(V + kv, active, 0.)
        score = tl.dot(q, tl.trans(key)) * (scale * 1.4426950408889634)
        visible = (col[None, :] >= begin[:, None]) & (col[None, :] < end[:, None])
        score = tl.where(visible, score, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(score, 1))
        safe_peak = tl.where(new_peak == -float("inf"), 0., new_peak)
        weight = tl.exp2(score - safe_peak[:, None])
        alpha = tl.exp2(peak - safe_peak)
        acc = tl.dot(weight.to(q.dtype), value, acc * alpha[:, None])
        total = total * alpha + tl.sum(weight, 1)
        peak = new_peak
    denom = tl.where(total > 0, total, 1.)
    tl.store(Out + offsets, acc / denom[:, None], mask)
    if WINDOW:
        tl.store(Stats + head, peak + tl.log2(denom), valid)
    elif SAVE_LSE:
        lse = peak * 0.6931471805599453 + tl.log(denom)
        tl.store(Stats + head, tl.where(total > 0, lse, float("inf")), valid)


@triton.jit
def _bitwise_or_reduce(a, b):
    return a | b


@triton.jit
def _infllmv2_pack_mask_kernel(X, Out, width, words, TOPK: tl.constexpr, TILE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    row, word = pid // words, pid % words
    i = tl.arange(0, TILE)
    if TOPK:
        col = tl.load(X + row * width + i, i < width, -1)
        enabled = (col >= 0) & (col // 64 == word)
    else:
        col = word * 64 + i
        enabled = tl.load(X + row * width + col, col < width, 0) != 0
    bits = enabled.to(tl.int64) << (col & 63).to(tl.int64)
    tl.store(Out + pid, tl.reduce(bits, 0, _bitwise_or_reduce))


@triton.jit
def _infllmv2_unpack_mask_kernel(Words, Out, length, width, total, TILE: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    row, col = i // length, i % length
    word = tl.load(Words + row * width + col // 64, i < total, 0)
    tl.store(Out + i, (word >> (col % 64)) & 1, i < total)


def _pack_block_mask(x, length, topk):
    words = triton.cdiv(length, 64)
    shape = (*x.shape[:-1], words)
    out = x.new_empty(shape, dtype=torch.int64)
    if out.numel():
        tile = max(64, triton.next_power_of_2(max(1, x.size(-1)))) if topk else 64
        with torch.musa.device(x.device):
            _infllmv2_pack_mask_kernel[(out.numel(),)](
                x.contiguous(), out, x.size(-1), words, topk, tile,
            )
    return out, length


def blockmask_to_uint64(blockmask: torch.Tensor) -> tuple[torch.Tensor, int]:
    return _pack_block_mask(blockmask, blockmask.size(-1), False)


def topk_to_uint64(
    topk_idx: torch.Tensor,
    max_seqlen_k: int,
    block_size: int,
    memory_buffer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    if topk_idx.dtype != torch.int32 or block_size <= 0:
        raise ValueError("Expected int32 indices and positive block size")
    # OpenBMB accepts this argument but always allocates independent storage.
    del memory_buffer
    if topk_idx.ndim not in (3, 4):
        raise ValueError("Expected [heads, tokens, topk] with an optional batch axis")
    return _pack_block_mask(topk_idx, triton.cdiv(max_seqlen_k, block_size), True)


def uint64_to_bool(uint64_array: torch.Tensor, last_dim_size: int) -> torch.Tensor:
    if not 0 <= last_dim_size <= 64 * uint64_array.size(-1):
        raise ValueError("Invalid mask length")
    out = uint64_array.new_empty((*uint64_array.shape[:-1], last_dim_size), dtype=torch.bool)
    if out.numel():
        with torch.musa.device(out.device):
            _infllmv2_unpack_mask_kernel[(triton.cdiv(out.numel(), 256),)](
                uint64_array.contiguous(), out, last_dim_size, uint64_array.size(-1), out.numel(), 256,
            )
    return out


@triton.jit
def _infllmv2_pool_scores_kernel(X, Out, rows, start, k, width, blocks, prefix,
                        local, initial, BS: tl.constexpr, STEP: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    b = tl.program_id(2) * 128 + tl.arange(0, 128)
    offset = h * rows + start + row
    distance = (row + prefix) // BS - b
    forced = (b < initial) | ((distance >= 0) & (distance <= local))
    maximum = tl.full((128,), -float("inf"), tl.float32)
    for j in tl.static_range(STEP + 1):
        col = b * STEP - 1 + j
        x = tl.load(X + offset * width + col, (col >= 0) & (col < k), -float("inf"))
        maximum = tl.maximum(maximum, x.to(tl.float32))
    tl.store(Out + offset * blocks + b, tl.where(forced, float("inf"), maximum), b < blocks)


def _max_pool_block_scores(input, bounds, blocks, local, initial, block_size, stride):
    if input.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("Pooling expects FP16 or BF16 scores")
    if not 0 < stride <= block_size:
        raise ValueError("Invalid pooling stride")
    x = input.contiguous()
    heads, rows, width = x.shape
    out = x.new_empty((heads, rows, blocks))
    with torch.musa.device(x.device):
        for start, end, length, prefix in bounds:
            if not (0 <= start <= end <= rows and 0 <= length <= width):
                raise ValueError("Invalid packed pooling dimensions")
            if end > start and blocks:
                _infllmv2_pool_scores_kernel[(end - start, heads, triton.cdiv(blocks, 128))](
                    x, out, rows, start, length, width, blocks, prefix,
                    local, initial, block_size, block_size // stride,
                )
    return out


def max_pooling_1d(
    input: torch.Tensor,
    cache_len: int,
    local_blocks: int,
    init_blocks: int,
    block_size: int = 64,
    stride: int = 16,
) -> torch.Tensor:
    blocks = triton.cdiv(input.size(1) + cache_len, block_size)
    return _max_pool_block_scores(
        input, [(0, input.size(1), input.size(2), cache_len)], blocks,
        local_blocks, init_blocks, block_size, stride,
    )


def max_pooling_1d_varlen(
    input: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    cache_lens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    local_blocks: int,
    init_blocks: int,
    block_size: int = 64,
    stride: int = 16,
) -> torch.Tensor:
    if any(x.dtype != torch.int32 for x in (cu_seqlens_q, cu_seqlens_k, cache_lens)):
        raise TypeError("Pooling lengths must be int32")
    query_offsets = cu_seqlens_q.tolist()
    key_offsets = cu_seqlens_k.tolist()
    prefixes = cache_lens.tolist()
    if (
        query_offsets[0] or input.shape[1:] != (query_offsets[-1], max_seqlen_k)
        or len(query_offsets) != len(key_offsets) or len(prefixes) != len(query_offsets) - 1
    ):
        raise ValueError("Inconsistent packed pooling dimensions")
    blocks = triton.cdiv(max_seqlen_q + max(prefixes, default=0), block_size)
    bounds = [
        (query_offsets[i], query_offsets[i + 1], key_offsets[i + 1] - key_offsets[i], prefix)
        for i, prefix in enumerate(prefixes)
    ]
    return _max_pool_block_scores(input, bounds, blocks, local_blocks, init_blocks, block_size, stride)


# Extended attention uses the same score transform for forward, probability
# export and both gradient reductions. Each launch handles one packed sequence.
@triton.jit
def _in_attention_window(distance, LEFT: tl.constexpr, RIGHT: tl.constexpr):
    valid = distance == distance
    if LEFT >= 0:
        valid = valid & (distance <= LEFT)
    if RIGHT >= 0:
        valid = valid & (distance >= -RIGHT)
    return valid


@triton.jit
def _compute_attention_scores(
    q, k, rows, cols, h, nq, nk, Mask, Slopes, scale, cap,
    H: tl.constexpr, MASK_H: tl.constexpr, PACK_GROUP: tl.constexpr,
    LEFT: tl.constexpr, RIGHT: tl.constexpr, SOFTCAP: tl.constexpr,
):
    distance = rows[:, None] + (nk - nq) - cols[None, :]
    valid = (rows[:, None] < nq) & (cols[None, :] < nk) & _in_attention_window(distance, LEFT, RIGHT)
    if MASK_H:
        # Each 32-token tile is contained in one 64-token mask block.
        word = (h // (H // MASK_H) * nq + rows) * tl.cdiv(nk, 4096)
        packed = tl.load(Mask + word + tl.min(cols, 0) // 4096, rows < nq, 0)
        bit = (tl.min(cols, 0) // 64) % 64
        valid = valid & (((packed >> bit) & 1) != 0)[:, None]
    logits = tl.dot(q, tl.trans(k)) * scale
    if SOFTCAP:
        t = 2.0 * tl.sigmoid(2.0 * logits / cap) - 1.0
        logits = t * cap
        derivative = 1.0 - t * t
    else:
        derivative = 1.0
    if Slopes is not None:
        slope = tl.load(Slopes + h // PACK_GROUP).to(tl.float32)
        if LEFT < 0 and RIGHT == 0:
            # CUDA omits the row-constant causal bias. This affects exported LSE.
            logits += slope * cols[None, :]
        else:
            logits -= slope * tl.abs(distance)
    return tl.where(valid, logits, -float("inf")), derivative


@triton.jit
def _dropout_keep_mask(seed, h, rows, cols, nq, nk, dropout):
    index = (h * nq + rows[:, None]) * nk + cols[None, :]
    return tl.rand(seed, index.to(tl.uint64)) >= dropout


@triton.jit
def _infllmv2_varlen_fwd_kernel(
    Q, K, V, Mask, Slopes, Out, LSE, Probs, nq, nk, scale, cap, dropout, seed,
    H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, TD: tl.constexpr,
    MASK_H: tl.constexpr, PACK_GROUP: tl.constexpr, LEFT: tl.constexpr, RIGHT: tl.constexpr,
    SOFTCAP: tl.constexpr, DROP: tl.constexpr, SPLITS: tl.constexpr,
    EXPORT: tl.constexpr, MAX_Q: tl.constexpr, MAX_K: tl.constexpr,
):
    h, part = tl.program_id(1), tl.program_id(2)
    rows = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16)
    d = tl.arange(0, TD)
    offsets = (rows[:, None] * H + h) * D + d[None, :]
    valid = (rows[:, None] < nq) & (d[None, :] < D)
    q = tl.load(Q + offsets, valid, 0.)
    lse_ptr = LSE + (part.to(tl.int64) * nq + rows) * H + h
    if EXPORT:
        norm = tl.load(lse_ptr, rows < nq, float("inf"))
    peak = tl.full((16,), -float("inf"), tl.float32)
    mass = tl.full((16,), 0., tl.float32)
    acc = tl.full((16, TD), 0., tl.float32)
    for start in range(part * 32, nk, SPLITS * 32):
        cols = start.to(tl.int64) + tl.arange(0, 32)
        kv = (cols[:, None] * HK + h // (H // HK)) * D + d[None, :]
        active = (cols[:, None] < nk) & (d[None, :] < D)
        k = tl.load(K + kv, active, 0.)
        z, _ = _compute_attention_scores(
            q, k, rows, cols, h, nq, nk, Mask, Slopes, scale, cap,
            H, MASK_H, PACK_GROUP, LEFT, RIGHT, SOFTCAP,
        )
        if DROP:
            keep = _dropout_keep_mask(seed, h, rows, cols, nq, nk, dropout)
        if EXPORT:
            p = tl.exp(z - norm[:, None])
            if DROP:
                p = tl.where(keep, p, -p)
            packed_row = rows * PACK_GROUP + h % PACK_GROUP
            idx = (h // PACK_GROUP * MAX_Q + packed_row[:, None]) * MAX_K + cols[None, :]
            tl.store(Probs + idx, p, (rows[:, None] < nq) & (cols[None, :] < nk))
        else:
            v = tl.load(V + kv, active, 0.)
            mx = tl.maximum(peak, tl.max(z, 1))
            mx = tl.maximum(mx, -3.4028234663852886e38)
            alpha = tl.exp(peak - mx)
            p = tl.exp(z - mx[:, None])
            mass = mass * alpha + tl.sum(p, 1)
            if DROP:
                p = tl.where(keep, p / (1.0 - dropout), 0.)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            peak = mx
    if not EXPORT:
        denom = tl.where(mass > 0., mass, 1.)
        tl.store(Out + part.to(tl.int64) * nq * H * D + offsets, acc / denom[:, None], valid)
        tl.store(lse_ptr, tl.where(mass > 0., peak + tl.log(denom), float("inf")), rows < nq)


@triton.jit
def _infllmv2_merge_kv_splits_kernel(Parts, Stats, Out, LSE, nq, H: tl.constexpr,
                            D: tl.constexpr, TD: tl.constexpr, SPLITS: tl.constexpr):
    row, h = tl.program_id(0).to(tl.int64), tl.program_id(1)
    d = tl.arange(0, TD)
    idx = (row * H + h) * D + d
    peak = -float("inf")
    mass = 0.
    acc = tl.full((TD,), 0., tl.float32)
    for i in range(SPLITS):
        z = tl.load(Stats + (i * nq + row) * H + h)
        if z != float("inf"):
            mx = tl.maximum(z, peak)
            a, b = tl.exp(peak - mx), tl.exp(z - mx)
            x = tl.load(Parts + i.to(tl.int64) * nq * H * D + idx, d < D, 0.)
            acc = acc * a + x * b
            mass = mass * a + b
            peak = mx
    tl.store(Out + idx, acc / tl.where(mass > 0., mass, 1.), d < D)
    tl.store(LSE + row * H + h, tl.where(mass > 0., peak + tl.log(mass), float("inf")))


@triton.jit
def _stage1_logits(q, keys, row, col, nq, length, stride, Slopes,
                   scale, cap, CAUSAL: tl.constexpr, LEFT: tl.constexpr,
                   RIGHT: tl.constexpr, SOFTCAP: tl.constexpr):
    limit = (row + 1) // stride - 1 + length - tl.maximum(0, nq - stride + 1) // stride
    valid = col < length
    if CAUSAL or RIGHT >= 0:
        valid = valid & (col < tl.maximum(0, limit) + (0 if CAUSAL else RIGHT))
    if LEFT >= 0:
        valid = valid & (col >= tl.maximum(0, row + 1 - stride) // stride - LEFT)
    scores = tl.dot(q, tl.trans(keys)) * scale
    if SOFTCAP:
        scores = (2. * tl.sigmoid(2. * scores / cap) - 1.) * cap
    if Slopes is not None:
        scores += Slopes * col[None, :]
    return tl.where(valid[None, :], scores, -float("inf"))


@triton.jit
def _infllmv2_compressed_scores_kernel(
    Q, Fine, Coarse, Slopes, Out, nq, nf, nc, scale, cap,
    TOTAL: tl.constexpr, WIDTH: tl.constexpr, H: tl.constexpr, HK: tl.constexpr,
    D: tl.constexpr, TD: tl.constexpr, TG: tl.constexpr, CAUSAL: tl.constexpr,
    LEFT: tl.constexpr, RIGHT: tl.constexpr, SOFTCAP: tl.constexpr,
):
    row, h = tl.program_id(0).to(tl.int64), tl.program_id(1)
    d, g = tl.arange(0, TD), tl.arange(0, TG)
    heads = h * (H // HK) + g
    q = tl.load(Q + (row * H + heads[:, None]) * D + d[None, :],
                (g[:, None] < H // HK) & (d[None, :] < D), 0.)
    bias = None
    # Stage 1 receives one ALiBi slope per folded KV head.
    if Slopes is not None and (CAUSAL or RIGHT == 0) and LEFT < 0:
        bias = tl.load(Slopes + h).to(tl.float32)
    peak = tl.full((TG,), -float("inf"), tl.float32)
    mass = tl.full((TG,), 0., tl.float32)
    for start in range(0, nc, 64):
        col = start.to(tl.int64) + tl.arange(0, 64)
        ptr = Coarse + (col[:, None] * HK + h) * D + d[None, :]
        k = tl.load(ptr, (col[:, None] < nc) & (d[None, :] < D), 0.)
        z = _stage1_logits(q, k, row, col, nq, nc, tl.where(nf == nc, 16, 64),
                           bias, scale, cap, CAUSAL, LEFT, RIGHT, SOFTCAP)
        mx = tl.maximum(peak, tl.max(z, 1))
        mx = tl.maximum(mx, -3.4028234663852886e38)
        mass = mass * tl.exp(peak - mx) + tl.sum(tl.exp(z - mx[:, None]), 1)
        peak = mx
    norm = tl.where(mass > 0., peak + tl.log(mass), float("inf"))
    for start in range(0, nf, 64):
        col = start.to(tl.int64) + tl.arange(0, 64)
        ptr = Fine + (col[:, None] * HK + h) * D + d[None, :]
        k = tl.load(ptr, (col[:, None] < nf) & (d[None, :] < D), 0.)
        z = _stage1_logits(q, k, row, col, nq, nf, 16, bias, scale, cap,
                           CAUSAL, LEFT, RIGHT, SOFTCAP)
        prob = tl.exp(z - norm[:, None])
        # The CUDA Stage 1 reduction consumes pre-dropout scores.
        score = tl.sum(tl.where(g[:, None] < H // HK, prob, 0.), 0)
        tl.store(Out + (h * TOTAL + row) * WIDTH + col, tl.where(score == score, score, 0.), col < nf)


@triton.jit
def _infllmv2_cache_transfer_kernel(Cache, Linear, Table, start, stride_page, stride_token,
                           stride_head, PAGE: tl.constexpr, H: tl.constexpr,
                           D: tl.constexpr, TD: tl.constexpr, WRITE: tl.constexpr):
    row, h = tl.program_id(0).to(tl.int64), tl.program_id(1)
    pos = start + row
    page = tl.load(Table + pos // PAGE).to(tl.int64) if Table is not None else 0
    d = tl.arange(0, TD)
    ptr = Cache + page * stride_page + (pos % PAGE) * stride_token + h * stride_head + d
    buf = Linear + (row * H + h) * D + d
    if WRITE:
        tl.store(ptr, tl.load(buf, d < D, 0.), d < D)
    else:
        tl.store(buf, tl.load(ptr, d < D, 0.), d < D)


@triton.jit
def _infllmv2_apply_rotary_embedding_kernel(
    X, Cos, Sin, Out, start, H: tl.constexpr, D: tl.constexpr,
    TD: tl.constexpr, HALF: tl.constexpr, INTERLEAVED: tl.constexpr, ADVANCE: tl.constexpr,
):
    row, h = tl.program_id(0).to(tl.int64), tl.program_id(1)
    d = tl.arange(0, TD)
    pos = start + row if ADVANCE else start
    if INTERLEAVED:
        partner = d ^ 1
        freq = d // 2
        sign = tl.where(d % 2 == 0, -1., 1.)
    else:
        partner = tl.where(d < HALF, d + HALF, d - HALF)
        freq = d % HALF
        sign = tl.where(d < HALF, -1., 1.)
    base = (row * H + h) * D
    x = tl.load(X + base + d, d < D, 0.).to(tl.float32)
    y = tl.load(X + base + partner, d < 2 * HALF, 0.).to(tl.float32)
    cos = tl.load(Cos + pos * HALF + freq, d < 2 * HALF, 1.).to(tl.float32)
    sin = tl.load(Sin + pos * HALF + freq, d < 2 * HALF, 0.).to(tl.float32)
    tl.store(Out + base + d, x * cos + sign * y * sin, d < D)
