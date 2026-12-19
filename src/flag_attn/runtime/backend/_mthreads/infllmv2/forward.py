# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MUSA InfLLM-V2 routing, attention, mask and cache kernels."""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.musa import libdevice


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
        CompressedK + ((batch_idx * CAPACITY + window_idx) * NUM_KV_HEADS + kv_head) * HEAD_DIM + d,
        avg, d < HEAD_DIM,
    )


def _compress_keys(
    k, cu_seqlens_k, max_seqlen_k, kernel_size, stride,
):
    # Padded token-major storage avoids reading dynamic lengths back to the CPU.
    capacity = max(1, (max_seqlen_k - kernel_size) // stride + 1)
    batch_size, num_kv_heads, head_dim = cu_seqlens_k.numel() - 1, *k.shape[1:]
    # Align adjacent score rows and key banks to a complete key tile.
    capacity = triton.cdiv(capacity, 64) * 64
    compressed_k = k.new_empty((batch_size, capacity, num_kv_heads, head_dim))
    _infllmv2_compress_k_kernel[(capacity, num_kv_heads, batch_size)](
        k, cu_seqlens_k, compressed_k, num_kv_heads, head_dim, kernel_size, stride, capacity,
        triton.next_power_of_2(kernel_size), triton.next_power_of_2(head_dim),
        True,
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
    BLOCK_N: tl.constexpr, BLOCK_Q: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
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
    fine_len = tl.maximum(kv_len - K1_SIZE + K1_STRIDE, 0) // K1_STRIDE
    coarse_len = tl.maximum(kv_len - K2_SIZE + K2_STRIDE, 0) // K2_STRIDE
    fine_end = _compressed_causal_limit(fine_len, query_len, query_idx + BLOCK_Q - 1, K1_STRIDE, CAUSAL)
    coarse_end = _compressed_causal_limit(coarse_len, query_len, query_idx + BLOCK_Q - 1, K2_STRIDE, CAUSAL)
    g, d, j = tl.arange(0, BLOCK_G * BLOCK_Q), tl.arange(0, BLOCK_D), tl.arange(0, BLOCK_N)
    r = g // BLOCK_G
    q_offsets = (
        (((row + r[:, None]) * NUM_KV_HEADS + kv_head) * GROUP_SIZE + g[:, None] % BLOCK_G)
        * HEAD_DIM + d[None, :]
    )
    q = tl.load(Q + q_offsets, (g[:, None] % BLOCK_G < GROUP_SIZE) & (d[None, :] < HEAD_DIM), 0.)
    # Online coarse log-partition, one independent normalizer per query head.
    running_max = tl.full((BLOCK_G * BLOCK_Q,), -float("inf"), tl.float32)
    row_sum = tl.full((BLOCK_G * BLOCK_Q,), 0., tl.float32)
    for at in range(0, coarse_end, BLOCK_N):
        col = at + j
        ptr = (
            CoarseK + ((batch_idx * COARSE_CAPACITY + col[None, :]) * NUM_KV_HEADS + kv_head)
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
            FineK + ((batch_idx * FINE_CAPACITY + col[None, :]) * NUM_KV_HEADS + kv_head)
            * HEAD_DIM + d[:, None]
        )
        keys = tl.load(ptr, d[:, None] < HEAD_DIM, 0.)
        prob = libdevice.exp(tl.dot(q, keys) * softmax_scale - coarse_lse[:, None])
        grouped = tl.reshape(tl.where(g[:, None] % BLOCK_G < GROUP_SIZE, prob, 0.), (BLOCK_Q, BLOCK_G, BLOCK_N))
        score = tl.sum(grouped, 1)
        rows = tl.arange(0, BLOCK_Q)
        fine_limit = _compressed_causal_limit(fine_len, query_len, query_idx + rows, K1_STRIDE, CAUSAL)
        dst = Scores + ((row + rows[:, None]) * NUM_KV_HEADS + kv_head) * FINE_CAPACITY + col[None, :]
        tl.store(dst, score, col[None, :] < tl.minimum(fine_limit, fine_end)[:, None])


@triton.jit
def _infllmv2_pool_kernel(
    Scores, CuSeqlensQ, CuSeqlensK, Pooled, NUM_KV_HEADS: tl.constexpr,
    FINE_CAPACITY: tl.constexpr, POOL_SIZE: tl.constexpr, POOL_STRIDE: tl.constexpr,
    POOL_PADDING: tl.constexpr, BLOCK_SIZE: tl.constexpr, INIT_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr, BLOCKS_PER_ROW: tl.constexpr,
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
                    (col >= 0) & (col < FINE_CAPACITY), 0.)
        value = tl.maximum(value, x.to(tl.float32))

    out = Pooled + (row * NUM_KV_HEADS + kv_head) * BLOCKS_PER_ROW
    tl.store(out + block, tl.where(forced, float("inf"), value))


@triton.jit
def _infllmv2_select_blocks_kernel(
    Scores, CuSeqlensQ, CuSeqlensK, SelectedBlocks, NUM_KV_HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr, INIT_BLOCKS: tl.constexpr,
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
    rank = tl.arange(0, TOPK)

    block = tl.arange(0, BLOCKS_PER_ROW)
    x = tl.load(Scores + (row * NUM_KV_HEADS + kv_head) * BLOCKS_PER_ROW + block)
    forced = (block < INIT_BLOCKS) | ((block <= query_block) & (block >= query_block - LOCAL_BLOCKS))
    bits = tl.where(forced, 0x7fffffff, x.to(tl.float32).to(tl.int32, bitcast=True))
    key = (bits.to(tl.int64) << 16) | (65535 - block).to(tl.int64)
    best = tl.topk(tl.where(block <= last_block, key, -1), TOPK)
    ids = tl.where(best >= 0, 65535 - (best & 65535).to(tl.int32), 65536)
    ordered = tl.sort(ids)
    tl.store(out + rank, tl.where(ordered == 65536, -1, ordered))


def select_kv_blocks(
    q, k, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, config, softmax_scale,
):
    k1_size, k1_stride = config.k1_kernel_size, config.k1_stride
    k2_size, k2_stride = config.k2_kernel_size, config.k2_stride
    block_size, topk = config.block_size, config.topk
    blocks_per_row = triton.next_power_of_2(max(topk, triton.cdiv(max_seqlen_k, block_size)))
    if blocks_per_row > 65536 or topk <= 0 or topk & (topk - 1):
        raise ValueError("Expected power-of-two topk and at most 65536 blocks")
    fine_k = _compress_keys(k, cu_seqlens_k, max_seqlen_k, k1_size, k1_stride)
    coarse_k = _compress_keys(k, cu_seqlens_k, max_seqlen_k, k2_size, k2_stride)
    total_q, num_q_heads, head_dim = q.shape
    fine_capacity, num_kv_heads = fine_k.shape[1:3]
    group_size = num_q_heads // num_kv_heads
    grid = (max_seqlen_q, num_kv_heads, cu_seqlens_q.numel() - 1)
    scores = q.new_zeros((total_q, num_kv_heads, fine_capacity))
    # Promote before multiplying by the row stride, including both the
    # producer and the consumer of the potentially quadratic score tensor.
    wide_offsets = True
    block_q = 1
    _infllmv2_stage1_kernel[(triton.cdiv(max_seqlen_q, block_q), num_kv_heads, cu_seqlens_q.numel() - 1)](
        q, cu_seqlens_q, cu_seqlens_k, fine_k, coarse_k, scores, softmax_scale,
        num_kv_heads, group_size, head_dim, k1_size, k1_stride, k2_size, k2_stride,
        fine_capacity, coarse_k.shape[1], config.causal and max_seqlen_q > 1,
        max(16, triton.next_power_of_2(group_size)),
        max(16, triton.next_power_of_2(head_dim)), 64 // block_q, block_q,
        wide_offsets, num_stages=1,
    )
    selected_blocks = torch.empty((total_q, num_kv_heads, topk), device=q.device, dtype=torch.int32)
    pool_padding = k1_size // k1_stride - 1
    pooled = q.new_empty((total_q, num_kv_heads, blocks_per_row))
    _infllmv2_pool_kernel[grid](
        scores, cu_seqlens_q, cu_seqlens_k, pooled, num_kv_heads,
        fine_capacity, block_size // k1_stride + pool_padding, block_size // k1_stride,
        pool_padding, block_size,
        config.init_blocks, config.local_blocks, blocks_per_row, wide_offsets, config.causal,
    )
    _infllmv2_select_blocks_kernel[grid](
        pooled, cu_seqlens_q, cu_seqlens_k, selected_blocks, num_kv_heads,
        block_size,
        config.init_blocks, config.local_blocks, topk, blocks_per_row, wide_offsets, config.causal,
    )
    return selected_blocks


@triton.jit
def _infllmv2_attn_fwd_kernel(
    Q, K, V, CuSeqlensQ, CuSeqlensK, Out, LSE,
    softmax_scale, NUM_KV_HEADS: tl.constexpr, GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_SIZE: tl.constexpr, TOPK: tl.constexpr,
    BLOCK_G: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr, CAUSAL: tl.constexpr,
    Packed, words,
):
    # One program owns one query and a full group of heads sharing K/V.
    query_idx, kv_head, batch_idx = tl.program_id(0), tl.program_id(1), tl.program_id(2)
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
        tl.store(LSE + head, float("inf"), g < GROUP_SIZE)
        return
    q = tl.load(Q + q_offsets, valid, 0.)
    acc = tl.full((BLOCK_G, BLOCK_D), 0., tl.float32)
    row_max = tl.full((BLOCK_G,), -float("inf"), tl.float32)
    row_sum = tl.full((BLOCK_G,), 0., tl.float32)

    word_idx = tl.cdiv(tl.cdiv(visible_tokens, BLOCK_SIZE), 64)
    word = tl.full((), 0, tl.uint64)
    block = num_blocks
    for step in range(0, num_blocks * tl.cdiv(BLOCK_SIZE, BLOCK_N)):
        if step % tl.cdiv(BLOCK_SIZE, BLOCK_N) == 0:
            if TOPK:
                while (word == 0) & (word_idx > 0):
                    word_idx -= 1
                    word = tl.load(Packed + (row * NUM_KV_HEADS + kv_head) * words + word_idx).to(tl.uint64)
                bits = word
                idx = tl.full((), 0, tl.int32)
                for power in tl.static_range(6):
                    shift = 32 >> power
                    upper = bits >> shift
                    idx += tl.where(upper != 0, shift, 0)
                    bits = tl.where(upper != 0, upper, bits)
                block = word_idx * 64 + idx
                word = word ^ (tl.full((), 1, tl.uint64) << idx.to(tl.uint64))
            else:
                block -= 1
        offset = step % tl.cdiv(BLOCK_SIZE, BLOCK_N) * BLOCK_N + n
        col = block * BLOCK_SIZE + offset
        active = (col < visible_tokens) & (offset < BLOCK_SIZE)
        kv_offsets = ((kv_start + col[:, None]) * NUM_KV_HEADS + kv_head) * HEAD_DIM + d[None, :]
        mask = active[:, None] & (d[None, :] < HEAD_DIM)
        key = tl.load(K + kv_offsets, mask, 0.)
        val = tl.load(V + kv_offsets, mask, 0.)
        score = tl.dot(q, tl.trans(key)) * (softmax_scale * 1.4426950408889634)
        score = tl.where(active[None, :], score, -float("inf"))
        new_row_max = tl.maximum(row_max, tl.max(score, 1))
        p = tl.exp2(score - new_row_max[:, None])
        alpha = tl.exp2(row_max - new_row_max)
        row_sum = alpha * row_sum + tl.sum(p, 1)
        acc = alpha[:, None] * acc + tl.dot(p.to(q.dtype), val)
        row_max = new_row_max
    tl.store(Out + q_offsets, acc / row_sum[:, None], valid)
    tl.store(LSE + head, row_max * 0.6931471805599453 + tl.log(row_sum), g < GROUP_SIZE)


@triton.jit
def _or_bits(a, b):
    return a | b


@triton.jit
def _pack_mask_kernel(X, Out, length, width, words, TOPK: tl.constexpr, TILE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    row, word = pid // words, pid % words
    i = tl.arange(0, TILE)
    if TOPK:
        col = tl.load(X + row * width + i, i < width, -1)
        enabled = (col >= 0) & (col < length) & (col // 64 == word)
    else:
        col = word * 64 + i
        enabled = tl.load(X + row * width + col, col < width, 0) != 0
    bits = enabled.to(tl.int64) << (col % 64).to(tl.int64)
    tl.store(Out + pid, tl.reduce(bits, 0, _or_bits))


@triton.jit
def _unpack_mask_kernel(Words, Out, length, width, total, TILE: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    row, col = i // length, i % length
    word = tl.load(Words + row * width + col // 64, i < total, 0)
    tl.store(Out + i, (word >> (col % 64)) & 1, i < total)


def _pack(x, length, topk, buffer=None):
    words = triton.cdiv(length, 64)
    shape = (*x.shape[:-1], words)
    if buffer is None:
        out = x.new_empty(shape, dtype=torch.int64)
    else:
        if buffer.dtype != torch.int64 or buffer.device != x.device or buffer.numel() < math.prod(shape):
            raise ValueError("Expected sufficient int64 mask storage on the input device")
        out = buffer.view(-1)[:math.prod(shape)].view(shape)
    if out.numel():
        tile = max(64, triton.next_power_of_2(max(1, x.size(-1)))) if topk else 64
        with torch.musa.device(x.device):
            _pack_mask_kernel[(out.numel(),)](
                x.contiguous(), out, length, x.size(-1), words, topk, tile,
            )
    return out, length


def blockmask_to_uint64(blockmask):
    return _pack(blockmask, blockmask.size(-1), False)


def topk_to_uint64(topk_idx, max_seqlen_k, block_size, memory_buffer=None):
    if topk_idx.dtype != torch.int32 or block_size <= 0:
        raise ValueError("Expected int32 indices and positive block size")
    return _pack(topk_idx, triton.cdiv(max_seqlen_k, block_size), True, memory_buffer)


def uint64_to_bool(uint64_array, last_dim_size):
    if not 0 <= last_dim_size <= 64 * uint64_array.size(-1):
        raise ValueError("Invalid mask length")
    out = uint64_array.new_empty((*uint64_array.shape[:-1], last_dim_size), dtype=torch.bool)
    if out.numel():
        with torch.musa.device(out.device):
            _unpack_mask_kernel[(triton.cdiv(out.numel(), 256),)](
                uint64_array.contiguous(), out, last_dim_size, uint64_array.size(-1), out.numel(), 256,
            )
    return out


@triton.jit
def _pool_scores_kernel(X, Out, rows, start, k, width, blocks, prefix,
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


def _pool(input, bounds, blocks, local, initial, block_size, stride):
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
                _pool_scores_kernel[(end-start, heads, triton.cdiv(blocks, 128))](
                    x, out, rows, start, length, width, blocks, prefix,
                    local, initial, block_size, block_size // stride,
                )
    return out


def max_pooling_1d(input, cache_len, local_blocks, init_blocks, block_size=64, stride=16):
    blocks = triton.cdiv(input.size(1) + cache_len, block_size)
    return _pool(input, [(0, input.size(1), input.size(2), cache_len)], blocks,
                 local_blocks, init_blocks, block_size, stride)


def max_pooling_1d_varlen(
    input, cu_seqlens_q, cu_seqlens_k, cache_lens, max_seqlen_q, max_seqlen_k,
    local_blocks, init_blocks, block_size=64, stride=16,
):
    q, k, prefixes = cu_seqlens_q.tolist(), cu_seqlens_k.tolist(), cache_lens.tolist()
    if q[0] or input.shape[1:] != (q[-1], max_seqlen_k) or len(q) != len(k) or len(prefixes) != len(q)-1:
        raise ValueError("Inconsistent packed pooling dimensions")
    blocks = triton.cdiv(max_seqlen_q + max(prefixes, default=0), block_size)
    bounds = [(q[i], q[i+1], k[i+1]-k[i], p) for i, p in enumerate(prefixes)]
    return _pool(input, bounds, blocks, local_blocks, init_blocks, block_size, stride)


# Extended attention uses the same score transform for forward, probability
# export and both gradient reductions. Each launch handles one packed sequence.
@triton.jit
def _window(distance, LEFT: tl.constexpr, RIGHT: tl.constexpr):
    valid = distance == distance
    if LEFT >= 0:
        valid = valid & (distance <= LEFT)
    if RIGHT >= 0:
        valid = valid & (distance >= -RIGHT)
    return valid


@triton.jit
def _score_tile(q, k, rows, cols, h, nq, nk, Mask, Slopes, scale, cap,
                H: tl.constexpr, MASK_H: tl.constexpr, LEFT: tl.constexpr,
                RIGHT: tl.constexpr, SOFTCAP: tl.constexpr):
    distance = rows[:, None] + (nk - nq) - cols[None, :]
    valid = (rows[:, None] < nq) & (cols[None, :] < nk) & _window(distance, LEFT, RIGHT)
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
        logits -= tl.load(Slopes + h).to(tl.float32) * tl.abs(distance)
    return tl.where(valid, logits, -float("inf")), derivative


@triton.jit
def _keep(seed, h, rows, cols, nq, nk, dropout):
    index = (h * nq + rows[:, None]) * nk + cols[None, :]
    return tl.rand(seed, index.to(tl.uint64)) >= dropout


@triton.jit
def _varlen_fwd_kernel(
    Q, K, V, Mask, Slopes, Out, LSE, Probs, nq, nk, scale, cap, dropout, seed,
    H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, TD: tl.constexpr,
    MASK_H: tl.constexpr, LEFT: tl.constexpr, RIGHT: tl.constexpr,
    SOFTCAP: tl.constexpr, DROP: tl.constexpr, SPLITS: tl.constexpr,
    EXPORT: tl.constexpr, MAX_Q: tl.constexpr, MAX_K: tl.constexpr,
):
    h, part = tl.program_id(1), tl.program_id(2)
    rows = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16)
    d = tl.arange(0, TD)
    offsets = (rows[:, None] * H + h) * D + d[None, :]
    valid = (rows[:, None] < nq) & (d[None, :] < D)
    q = tl.load(Q + offsets, valid, 0.)
    lse_ptr = LSE + (part * nq + rows) * H + h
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
        z, _ = _score_tile(q, k, rows, cols, h, nq, nk, Mask, Slopes, scale, cap,
                           H, MASK_H, LEFT, RIGHT, SOFTCAP)
        if DROP:
            keep = _keep(seed, h, rows, cols, nq, nk, dropout)
        if EXPORT:
            p = tl.exp(z - norm[:, None])
            if DROP:
                p = tl.where(keep, p, -p)
            idx = (h * MAX_Q + rows[:, None]) * MAX_K + cols[None, :]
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
def _merge_kv_splits_kernel(Parts, Stats, Out, LSE, nq, H: tl.constexpr,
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
    distance = limit - 1 - col
    valid = (col < length) & _window(distance, LEFT, RIGHT)
    if CAUSAL:
        valid = valid & (col < limit)
    scores = tl.dot(q, tl.trans(keys)) * scale
    if SOFTCAP:
        scores = (2. * tl.sigmoid(2. * scores / cap) - 1.) * cap
    if Slopes is not None:
        scores -= Slopes[:, None] * tl.abs(distance)[None, :]
    return tl.where(valid[None, :], scores, -float("inf"))


@triton.jit
def _compressed_scores_kernel(
    Q, Fine, Coarse, Slopes, Out, nq, nf, nc, scale, cap, dropout, seed,
    TOTAL: tl.constexpr, WIDTH: tl.constexpr, H: tl.constexpr, HK: tl.constexpr,
    D: tl.constexpr, TD: tl.constexpr, TG: tl.constexpr, CAUSAL: tl.constexpr,
    LEFT: tl.constexpr, RIGHT: tl.constexpr, SOFTCAP: tl.constexpr, DROP: tl.constexpr,
):
    row, h = tl.program_id(0).to(tl.int64), tl.program_id(1)
    d, g = tl.arange(0, TD), tl.arange(0, TG)
    heads = h * (H // HK) + g
    q = tl.load(Q + (row * H + heads[:, None]) * D + d[None, :],
                (g[:, None] < H // HK) & (d[None, :] < D), 0.)
    bias = None
    if Slopes is not None:
        bias = tl.load(Slopes + heads, g < H // HK, 0.).to(tl.float32)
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
        if DROP:
            keep = _keep(seed, row, heads, col, H, nf, dropout)
            prob = tl.where(keep, prob / (1. - dropout), 0.)
        score = tl.sum(tl.where(g[:, None] < H // HK, prob, 0.), 0)
        tl.store(Out + (h * TOTAL + row) * WIDTH + col, score, col < nf)


@triton.jit
def _cache_transfer_kernel(Cache, Linear, Table, start, stride_page, stride_token,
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
def _rotary_kernel(X, Cos, Sin, Out, start, H: tl.constexpr, D: tl.constexpr,
                   TD: tl.constexpr, HALF: tl.constexpr, INTERLEAVED: tl.constexpr,
                   ADVANCE: tl.constexpr):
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
