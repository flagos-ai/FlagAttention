# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Grouped block-sparse attention for packed MUSA tensors."""

import triton
import triton.language as tl

from .forward import _compute_attention_scores, _dropout_keep_mask


@triton.jit
def _infllmv2_attn_bwd_kernel(
    Q, K, V, CuSeqlensQ, CuSeqlensK, SelectedBlocks, Out, LSE, GradOut, DQ, DK, DV,
    softmax_scale, NUM_KV_HEADS: tl.constexpr, GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_SIZE: tl.constexpr, TOPK: tl.constexpr,
    BLOCK_G: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr, CAUSAL: tl.constexpr,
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
        # No KV contributions. The caller zero-initializes dK and dV.
        tl.store(DQ + q_offsets, 0.0, valid)
        return
    q = tl.load(Q + q_offsets, valid, 0.)
    acc = tl.full((BLOCK_G, BLOCK_D), 0., tl.float32)
    grad = tl.load(GradOut + q_offsets, valid, 0.)
    y = tl.load(Out + q_offsets, valid, 0.)
    delta = tl.sum(grad.to(tl.float32) * y.to(tl.float32), 1)
    norm = tl.load(LSE + head, g < GROUP_SIZE, float("inf"))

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
        key = tl.load(K + kv_offsets, mask, 0.)
        val = tl.load(V + kv_offsets, mask, 0.)
        score = tl.dot(q, tl.trans(key)) * softmax_scale
        score = tl.where(active[None, :], score, -float("inf"))
        p = tl.exp(score - norm[:, None])
        dp = tl.dot(grad, tl.trans(val))
        ds = (p * (dp - delta[:, None]) * softmax_scale).to(q.dtype)
        acc += tl.dot(ds, key)
        dk = tl.dot(tl.trans(ds), q)
        dv = tl.dot(tl.trans(p.to(q.dtype)), grad)
        tl.atomic_add(DK + kv_offsets, dk, mask, sem="relaxed")
        tl.atomic_add(DV + kv_offsets, dv, mask, sem="relaxed")
    tl.store(DQ + q_offsets, acc, valid)


# Each program owns its output tile. KV owners traverse query heads and
# queries in fixed order, so no atomics are used for the extended API.
@triton.jit
def _infllmv2_varlen_bwd_kernel(
    Q, K, V, Mask, Slopes, Out, LSE, Grad, DQ, DK, DV, nq, nk, scale, cap, dropout, seed,
    H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, TD: tl.constexpr,
    MASK_H: tl.constexpr, PACK_GROUP: tl.constexpr, LEFT: tl.constexpr, RIGHT: tl.constexpr,
    SOFTCAP: tl.constexpr, DROP: tl.constexpr, KV: tl.constexpr,
):
    owner = tl.program_id(1)
    tile = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, TD)
    dq = tl.full((16, TD), 0., tl.float32)
    dk = tl.full((32, TD), 0., tl.float32)
    dv = tl.full((32, TD), 0., tl.float32)
    if KV:
        cols = tile * 32 + tl.arange(0, 32)
        ki = (cols[:, None] * HK + owner) * D + d[None, :]
        km = (cols[:, None] < nk) & (d[None, :] < D)
        k = tl.load(K + ki, km, 0.)
        v = tl.load(V + ki, km, 0.)
        steps = tl.cdiv(nq, 16) * (H // HK)
    else:
        h = owner
        rows = tile * 16 + tl.arange(0, 16)
        qi = (rows[:, None] * H + h) * D + d[None, :]
        qm = (rows[:, None] < nq) & (d[None, :] < D)
        q = tl.load(Q + qi, qm, 0.)
        steps = tl.cdiv(nk, 32)
    for i in range(steps):
        if KV:
            h = owner * (H // HK) + i % (H // HK)
            rows = (i.to(tl.int64) // (H // HK)) * 16 + tl.arange(0, 16)
            qi = (rows[:, None] * H + h) * D + d[None, :]
            qm = (rows[:, None] < nq) & (d[None, :] < D)
            q = tl.load(Q + qi, qm, 0.)
        else:
            cols = i.to(tl.int64) * 32 + tl.arange(0, 32)
            ki = (cols[:, None] * HK + h // (H // HK)) * D + d[None, :]
            km = (cols[:, None] < nk) & (d[None, :] < D)
            k = tl.load(K + ki, km, 0.)
            v = tl.load(V + ki, km, 0.)
        grad = tl.load(Grad + qi, qm, 0.)
        y = tl.load(Out + qi, qm, 0.)
        delta = tl.sum(grad.to(tl.float32) * y.to(tl.float32), 1)
        norm = tl.load(LSE + rows * H + h, rows < nq, float("inf"))
        z, derivative = _compute_attention_scores(
            q, k, rows, cols, h, nq, nk, Mask, Slopes, scale, cap,
            H, MASK_H, PACK_GROUP, LEFT, RIGHT, SOFTCAP,
        )
        p = tl.exp(z - norm[:, None])
        dp = tl.dot(grad, tl.trans(v))
        weights = p
        if DROP:
            keep = _dropout_keep_mask(seed, h, rows, cols, nq, nk, dropout)
            dp = tl.where(keep, dp / (1. - dropout), 0.)
            weights = tl.where(keep, p / (1. - dropout), 0.)
        ds = (p * (dp - delta[:, None]) * scale * derivative).to(q.dtype)
        if KV:
            dk += tl.dot(tl.trans(ds), q)
            dv += tl.dot(tl.trans(weights.to(q.dtype)), grad)
        else:
            dq += tl.dot(ds, k)
    if KV:
        tl.store(DK + ki, dk, km)
        tl.store(DV + ki, dv, km)
    else:
        tl.store(DQ + qi, dq, qm)


@triton.jit
def _infllmv2_accumulate_page_kernel(Grad, PageGrad, size):
    i = tl.program_id(0).to(tl.int64) * 256 + tl.arange(0, 256)
    old = tl.load(PageGrad + i, i < size, 0.)
    update = tl.load(Grad + i, i < size, 0.)
    tl.store(PageGrad + i, old + update, i < size)


@triton.jit
def _infllmv2_cast_kv_gradients_kernel(DK, DV, GradK, GradV, count):
    offset = tl.program_id(0).to(tl.int64) * 256 + tl.arange(0, 256)
    active = offset < count
    tl.store(GradK + offset, tl.load(DK + offset, active, 0.), active)
    tl.store(GradV + offset, tl.load(DV + offset, active, 0.), active)
