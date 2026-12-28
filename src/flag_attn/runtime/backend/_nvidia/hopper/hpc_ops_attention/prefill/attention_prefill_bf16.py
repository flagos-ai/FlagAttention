# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""HY3 BF16 prefill on SM90 with TLE-Struct.

One warp group fills double-buffered K/V tiles via TMA. Two consumer
groups each own 64 query rows, sharing a 128-token KV block. BF16 WGMMA
accepts V in its original orientation, so both rings have the same layout.
"""

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flag_attn.hpc_ops_attention.prefill.attention_prefill_bf16 import _triton_prefill


@triton.jit
def _load_block(src, buf, ready, free, stage, phase, offsets, col, PAGE: tl.constexpr):
    tle.gpu.barrier_wait(free[stage], phaseIdx=phase)
    if PAGE:
        # A 128-wide BF16 WGMMA tile is stored as two 64-column panels.
        # Assemble each panel in logical page order, even for shuffled pages.
        PARTS: tl.constexpr = 128 // PAGE
        for i in tl.static_range(2 * PARTS):
            dest = tle.gpu.alloc(
                [PAGE, 64], dtype=tl.bfloat16, alias=buf.slot(stage), alias_offset_bytes=i * PAGE * 128
            )
            coord = [offsets[i % PARTS], col + (i // PARTS) * 64]
            tle.gpu.copy(src, dest, [PAGE, 64], coord, barrier=ready[stage * 2 * PARTS + i])
    else:
        tle.gpu.copy(src, buf.slot(stage), [128, 128], [offsets[0], col], barrier=ready[stage])


@triton.jit
def _produce(
    Q,
    K,
    V,
    pages,
    pitch,
    head_row,
    head_col,
    width,
    stride_b,
    stride_p,
    b,
    kh,
    nk,
    first,
    start,
    h,
    size,
    rank,
    q,
    k,
    v,
    q_done,
    k_done,
    v_done,
    k_free,
    v_free,
    PAGE: tl.constexpr,
    SPLITS: tl.constexpr,
):
    for half in tl.static_range(2):
        tle.gpu.copy(Q, q.slot(half), [64, 128], [start + half * 64, h * 128], barrier=q_done[half])
    if PAGE:
        valid_pages = tl.minimum(tl.cdiv(nk, PAGE), width)
        table = pages + b * stride_b
    for step in tl.range(0, size, num_stages=1):
        block = step * SPLITS + rank
        stage, phase = step % 2, step // 2
        if PAGE:
            offsets = ()
            for part in tl.static_range(128 // PAGE):
                p = block * (128 // PAGE) + part
                # Negative row coordinates make TMA zero-fill missing pages.
                physical = tl.load(table + p * stride_p, mask=p < valid_pages, other=-1)
                offsets += (physical * pitch + kh * head_row,)
        else:
            offsets = (first + block * 128,)
        _load_block(K, k, k_done, k_free, stage, phase, offsets, kh * head_col, PAGE)
        _load_block(V, v, v_done, v_free, stage, phase, offsets, kh * head_col, PAGE)


@triton.jit
def _consume(
    out,
    lse,
    tokens,
    heads,
    remaining,
    base,
    start,
    h,
    size,
    rank,
    q,
    k,
    v,
    q_done,
    k_done,
    v_done,
    k_free,
    v_free,
    COPIES: tl.constexpr,
    SPLITS: tl.constexpr,
    HALF: tl.constexpr,
):
    LOG_SCALE: tl.constexpr = 1.4426950408889634 / 11.313708498984761
    frontier = base + HALF * 64
    rows = tl.arange(0, 64)
    cols = tl.arange(0, 128)
    maximum = tl.full((64,), -float("inf"), tl.float32)
    denominator = tl.zeros((64,), tl.float32)
    acc = tl.zeros((64, 128), tl.float32)
    tle.gpu.barrier_wait(q_done[HALF], phaseIdx=0)
    for step in tl.range(0, size, num_stages=1):
        block = step * SPLITS + rank
        stage, phase = step % 2, step // 2
        for part in tl.static_range(COPIES):
            tle.gpu.barrier_wait(k_done[stage * COPIES + part], phaseIdx=phase)
        scores = tle.gpu.wgmma(q.slot(HALF), k.slot(stage), trans_b=True, out_dtype=tl.float32)
        scores = tle.gpu.wgmma_wait(0, scores)
        tle.gpu.barrier_arrive(k_free[stage], phaseIdx=phase)
        # Only blocks intersecting the causal frontier need masking.
        if block * 128 + 127 > frontier:
            keep = block * 128 + cols[None, :] <= frontier + rows[:, None]
            scores = tl.where(keep, scores, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, 1) * LOG_SCALE)
        # A split can be entirely masked for early rows.
        safe = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp2(maximum - safe)
        p = tl.exp2(scores * LOG_SCALE - safe[:, None])
        acc *= alpha[:, None]
        prob = p.to(tl.bfloat16)
        for part in tl.static_range(COPIES):
            tle.gpu.barrier_wait(v_done[stage * COPIES + part], phaseIdx=phase)
        acc = tle.gpu.wgmma(prob, v.slot(stage), acc, out_dtype=tl.float32)
        denominator = denominator * alpha + tl.sum(p, 1)
        acc = tle.gpu.wgmma_wait(0, acc)
        tle.gpu.barrier_arrive(v_free[stage], phaseIdx=phase)
        maximum = new_max

    valid = HALF * 64 + rows < remaining
    rid = (rank * tokens + start + HALF * 64 + rows) * heads + h
    if SPLITS > 1:
        tl.store(lse + rid, maximum + tl.log2(denominator), mask=valid)
    inv = 1.0 / tl.where(denominator > 0.0, denominator, 1.0)
    result = (acc * inv[:, None]).to(tl.bfloat16)
    ptr = out + rid[:, None].to(tl.int64) * 128 + cols[None, :]
    tl.store(ptr, result, mask=valid[:, None])


@triton.jit
def _prefill(
    Q,
    K,
    V,
    pages,
    pitch,
    head_row,
    head_col,
    width,
    stride_b,
    stride_p,
    out,
    lse,
    tokens,
    cu,
    lengths,
    heads,
    group,
    batches,
    PAGE: tl.constexpr,
    SPLITS: tl.constexpr,
):
    # Traverse from the causal frontier backwards to balance the final wave.
    pid = tl.program_id(0)
    h = pid % heads
    b = pid // heads % batches
    first = tl.load(cu + b)
    end = tl.load(cu + b + 1)
    nq = end - first
    nk = tl.load(lengths + b)
    tile = tl.cdiv(nq, 128) - 1 - pid // (heads * batches)
    if (tile < 0) | (first < 0) | (end > tokens):
        return
    row = tile * 128
    base = nk - nq + row
    remaining = nq - row
    blocks = tl.cdiv(tl.maximum(0, base + tl.minimum(128, remaining)), 128)
    rank = tl.program_id(1) if SPLITS > 1 else 0
    size = (blocks + SPLITS - 1 - rank) // SPLITS

    # Two 64-column transfers per page, or one full packed tile.
    COPIES: tl.constexpr = 256 // PAGE if PAGE else 1
    BYTES: tl.constexpr = PAGE * 128 if PAGE else 128 * 256
    q = tle.gpu.alloc([2, 64, 128], dtype=tl.bfloat16)
    k = tle.gpu.alloc([2, 128, 128], dtype=tl.bfloat16)
    v = tle.gpu.alloc([2, 128, 128], dtype=tl.bfloat16)
    q_done = tle.gpu.alloc_barriers(num_barriers=2, arrive_count=1, expect_bytes=64 * 256)
    k_done = tle.gpu.alloc_barriers(num_barriers=2 * COPIES, arrive_count=1, expect_bytes=BYTES)
    v_done = tle.gpu.alloc_barriers(num_barriers=2 * COPIES, arrive_count=1, expect_bytes=BYTES)
    k_free = tle.gpu.alloc_barriers(num_barriers=2, arrive_count=2, init=tle.gpu.READY)
    v_free = tle.gpu.alloc_barriers(num_barriers=2, arrive_count=2, init=tle.gpu.READY)

    shared = (first + row, h, size, rank, q, k, v, q_done, k_done, v_done, k_free, v_free)
    produce = (Q, K, V, pages, pitch, head_row, head_col, width, stride_b, stride_p, b, h // group, nk, first) + shared
    consume = (out, lse, tokens, heads, remaining, base) + shared
    tle.gpu.warp_specialize(
        [
            (_produce, produce + (PAGE, SPLITS)),
            (_consume, consume + (COPIES, SPLITS, 0)),
            (_consume, consume + (COPIES, SPLITS, 1)),
        ],
        [4, 4],
        [216, 216],
    )


@triton.jit
def _merge(parts, lse, out, rows, SPLITS: tl.constexpr):
    row = tl.program_id(0)
    offsets = row + tl.arange(0, SPLITS) * rows
    d = tl.arange(0, 128)
    stats = tl.load(lse + offsets)
    peak = tl.max(stats, 0)
    safe = tl.where(peak == -float("inf"), 0.0, peak)
    weights = tl.exp2(stats - safe)
    z = tl.sum(weights, 0)
    partials = tl.load(parts + offsets[:, None].to(tl.int64) * 128 + d[None, :])
    value = tl.sum(partials.to(tl.float32) * weights[:, None], 0)
    tl.store(out + row.to(tl.int64) * 128 + d, value / tl.where(z > 0.0, z, 1.0))


def _tma_compatible(t):
    return (
        t.data_ptr() % 16 == 0
        and t.stride(-1) == 1
        and (t.size(-2) == 1 or t.stride(-2) == 128)
        and t.stride(0) >= t.size(-2) * 128
        and t.stride(0) % 8 == 0
    )


def _split_count(tiles, blocks, sms):
    # Stripe KV only when whole query tiles cannot fill the GPU. Limit
    # scratch traffic using the KV capacity, without reading GPU lengths.
    limit = min(16, sms // tiles, blocks // 3)
    return 1 if limit < 2 else 1 << (limit.bit_length() - 1)


def hopper_prefill(q, k, v, cu, lengths, max_q, pages, output):
    tokens, heads, _ = q.shape
    kv_heads = k.size(-2)
    batches = lengths.numel()
    if not _tma_compatible(q):
        return _triton_prefill(q, k, v, cu, lengths, max_q, pages, output)
    if pages is not None:
        # Express the leading and head strides as TMA row/column offsets.
        # The page stride may include an interleaved second cache.
        count, page = k.shape[:2]
        stride = k.stride(1)
        if (
            k.stride() != v.stride()
            or k.stride(-1) != 1
            or k.data_ptr() % 16
            or v.data_ptr() % 16
            or stride < 128
            or stride % 8
            or k.stride(0) % stride
            or k.stride(0) < page * stride
            or (kv_heads > 1 and (stride, k.stride(2)) not in ((kv_heads * 128, 128), (128, page * 128)))
        ):
            return _triton_prefill(q, k, v, cu, lengths, max_q, pages, output)
        pitch = k.stride(0) // stride
        head_row, head_col = divmod(k.stride(2), stride) if kv_heads > 1 else (0, 0)
        rows = (count - 1) * pitch + (kv_heads - 1) * head_row + page
        cols = (kv_heads - 1) * head_col + 128
        desc_k = TensorDescriptor(k, [rows, cols], [stride, 1], [page, 64])
        desc_v = TensorDescriptor(v, [rows, cols], [stride, 1], [page, 64])
        width = pages.size(1)
        capacity = width * page
        table, strides = pages, pages.stride()
    else:
        if not _tma_compatible(k) or not _tma_compatible(v):
            return _triton_prefill(q, k, v, cu, lengths, max_q, pages, output)
        page, pitch, head_row, head_col = 0, 0, 0, 128
        desc_k = TensorDescriptor(k, [tokens, kv_heads * 128], [k.stride(0), 1], [128, 128])
        desc_v = TensorDescriptor(v, [tokens, kv_heads * 128], [v.stride(0), 1], [128, 128])
        width, capacity = 0, max_q
        table, strides = cu, (0, 0)

    tiles = triton.cdiv(max_q, 128) * batches * heads
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    splits = _split_count(tiles, triton.cdiv(capacity, 128), sms)
    if splits > 1:
        parts = torch.empty((splits * tokens, heads, 128), dtype=q.dtype, device=q.device)
        lse = torch.empty((splits * tokens, heads), dtype=torch.float32, device=q.device)
    else:
        # No workspace on the unsplit path. The LSE pointer is unused.
        parts, lse = output, output
    desc_q = TensorDescriptor(q, [tokens, heads * 128], [q.stride(0), 1], [64, 128])
    _prefill[(tiles, splits)](
        desc_q,
        desc_k,
        desc_v,
        table,
        pitch,
        head_row,
        head_col,
        width,
        *strides,
        parts,
        lse,
        tokens,
        cu,
        lengths,
        heads,
        heads // kv_heads,
        batches,
        PAGE=page,
        SPLITS=splits,
        num_warps=4,
        num_stages=1,
    )
    if splits > 1:
        rows = tokens * heads
        _merge[(rows,)](parts, lse, output, rows, splits, num_warps=1 if splits <= 8 else 2, num_stages=1)
