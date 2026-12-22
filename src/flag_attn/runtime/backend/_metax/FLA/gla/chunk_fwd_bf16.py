# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed-length BF16 GLA inference kernels for MetaX."""

import torch
import triton
import triton.language as tl

from flag_attn.utils import input_guard


@triton.jit
def _prepare_blocks(
    q, k, v, g, gated_q, gated_k, packed_v, decay, scores, scale,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr,
):
    # Each program handles a disjoint feature slice of one (batch, chunk, head).
    part = tl.program_id(0)
    block = tl.program_id(1).to(tl.int64)
    time = tl.arange(0, BT)
    feat = part * BK + tl.arange(0, BK)
    row = (block // H * BT + time) * H + block % H
    src = row[:, None] * D + feat[None, :]
    dst = (block * BT + time[:, None]) * D + feat[None, :]
    query = tl.load(q + src)
    key = tl.load(k + src)
    gate = tl.cumsum(tl.load(g + src).to(tl.float32), 0) * 1.4426950216
    last = tl.sum(tl.where(time[:, None] == BT - 1, gate, 0.0), 0)
    tl.store(decay + block * D + feat, tl.exp2(last))
    tl.store(gated_q + dst, query * tl.exp2(gate))
    tl.store(gated_k + dst, key * tl.exp2(last[None, :] - gate))
    tl.store(packed_v + dst, tl.load(v + src))

    # Center the exponents before the BF16 dot. For wide spans, form only
    # causal gate differences so that individual factors cannot overflow.
    centered = gate - 0.5 * last[None, :]
    # Reserve exponent headroom for the inputs as well as the gate factors.
    large_operand = (tl.abs(query) > 2.0**60) | (tl.abs(key) > 2.0**60)
    if tl.max(tl.where(large_operand, 128.0, tl.abs(centered))) <= 65.0:
        lhs = (query * tl.exp2(centered)).to(query.dtype)
        rhs = (key * tl.exp2(-centered)).to(key.dtype)
        score = tl.dot(lhs, tl.trans(rhs))
    else:
        score = tl.full((BT, BT), 0, tl.float32)
        for col in range(BT):
            gate_col = tl.sum(tl.where(time[:, None] == col, gate, 0.0), 0)
            key_col = tl.sum(tl.where(time[:, None] == col, key.to(tl.float32), 0.0), 0)
            delta = tl.where(time[:, None] >= col, gate - gate_col[None, :], 0.0)
            value = tl.sum(query * tl.exp2(delta) * key_col[None, :], 1)
            score += tl.where(time[None, :] == col, value[:, None], 0.0)
    offset = (block * (D // BK) + part) * BT * BT
    causal = time[:, None] >= time[None, :]
    tl.store(scores + offset + time[:, None] * BT + time[None, :], tl.where(causal, score * scale, 0.0))


@triton.jit
def _reduce_scores(partials, scores, PARTS: tl.constexpr, BT: tl.constexpr, TILE: tl.constexpr):
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    block = tl.program_id(1).to(tl.int64)
    score = tl.full((TILE,), 0, tl.float32)
    for part in tl.static_range(PARTS):
        score += tl.load(partials + (block * PARTS + part) * BT * BT + col)
    tl.store(scores + block * BT * BT + col, score)


@triton.jit
def _chunk_states(
    gated_k, v, decay, states, NT: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
):
    tile, bh = tl.program_id(0), tl.program_id(1)
    ik = tile // (D // BV) * BK + tl.arange(0, BK)
    iv = tile % (D // BV) * BV + tl.arange(0, BV)
    time = tl.arange(0, BT)
    first = (bh // H * NT * H + bh % H).to(tl.int64)
    state = tl.full((BK, BV), 0, tl.float32)
    # The output kernel handles the zero initial state directly.
    for chunk in range(NT - 1):
        block = first + chunk * H
        key = tl.load(gated_k + block * BT * D + time[:, None] * D + ik[None, :])
        value = tl.load(v + block * BT * D + time[:, None] * D + iv[None, :])
        factor = tl.load(decay + block * D + ik)
        state = state * factor[:, None] + tl.dot(tl.trans(key), value)
        tl.store(states + (block + H) * D * D + ik[:, None] * D + iv[None, :], state)


@triton.jit
def _output(
    gated_q, v, scores, states, out, scale, NT: tl.constexpr, H: tl.constexpr,
    D: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
):
    iv = tl.program_id(0) * BV + tl.arange(0, BV)
    block = tl.program_id(1).to(tl.int64)
    time = tl.arange(0, BT)
    packed = block * BT + time
    result = tl.full((BT, BV), 0, tl.float32)
    if block // H % NT != 0:
        for tile in range(D // BK):
            ik = tile * BK + tl.arange(0, BK)
            query = tl.load(gated_q + packed[:, None] * D + ik[None, :])
            state = tl.load(states + block * D * D + ik[:, None] * D + iv[None, :])
            result += tl.dot(query, state)
        result *= scale
    weight = tl.load(scores + packed[:, None] * BT + time[None, :])
    value = tl.load(v + packed[:, None] * D + iv[None, :])
    result += tl.dot(weight, value)
    row = (block // H * BT + time) * H + block % H
    tl.store(out + row[:, None] * D + iv[None, :], result)


@input_guard
def chunk_fwd_bf16(q, k, v, g, scale):
    batch, length, heads, width = q.shape
    bt, bk = 64, 128
    chunks = length // bt
    blocks = batch * chunks * heads
    parts = width // bk
    gated_q, gated_k, packed_v = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    scores = q.new_empty((blocks, bt, bt))
    decay = q.new_empty((blocks, width), dtype=torch.float32)
    partials = scores if parts == 1 else q.new_empty((blocks, parts, bt, bt), dtype=torch.float32)
    _prepare_blocks[(parts, blocks)](
        q, k, v, g, gated_q, gated_k, packed_v, decay, partials, scale,
        heads, width, bt, bk, num_warps=4, num_stages=1,
    )
    if parts > 1:
        _reduce_scores[(bt * bt // 256, blocks)](partials, scores, parts, bt, 256, num_warps=2)
    del partials
    states = q.new_empty((blocks, width, width))
    bv = 64 if width >= 256 and chunks >= 64 else 32
    _chunk_states[(width // 64 * (width // bv), batch * heads)](
        gated_k, packed_v, decay, states, chunks, heads, width, bt, 64, bv,
        num_warps=4 if bv == 64 else 2, num_stages=2,
    )
    out = torch.empty_like(v)
    _output[(width // 128, blocks)](
        gated_q, packed_v, scores, states, out, scale, chunks, heads, width, bt, 32, 128,
        num_warps=4,
    )
    return out, None
