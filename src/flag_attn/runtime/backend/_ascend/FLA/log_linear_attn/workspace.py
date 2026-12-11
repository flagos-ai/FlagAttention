# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Explicit Cube/Vector boundaries for the Ascend dense forward path."""

import triton
import triton.language as tl


@triton.jit
def _local_qk(
    q,
    k,
    raw,
    T: tl.constexpr,
    K: tl.constexpr,
    NT: tl.constexpr,
    NK: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    lanes = tl.arange(0, 64)
    for work_index in range(tl.program_id(0), WORK, GRID):
        pid = work_index.to(tl.int64)
        batch = pid // (NT * NK)
        chunk = (pid // NK) % NT
        key_tile = pid % NK
        tokens = chunk * 64 + lanes
        keys = key_tile * 64 + lanes
        offsets = (batch * T + tokens[:, None]) * K + keys[None, :]
        score = tl.dot(tl.load(q + offsets), tl.trans(tl.load(k + offsets)))
        tl.store(raw + pid * 4096 + lanes[:, None] * 64 + lanes[None, :], score)


@triton.jit
def _local_weight_qk(
    raw,
    g,
    scales,
    lut,
    weights,
    T: tl.constexpr,
    H: tl.constexpr,
    L: tl.constexpr,
    NT: tl.constexpr,
    NK: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    lanes = tl.arange(0, 64)
    row = lanes[:, None]
    col = lanes[None, :]
    tile_offsets = row * 64 + col
    level = tl.load(lut + tile_offsets)
    for work_index in range(tl.program_id(0), WORK, GRID):
        pid = work_index.to(tl.int64)
        batch = pid // (NT * H * NK)
        chunk = (pid // (H * NK)) % NT
        head = (pid // NK) % H
        key_tile = pid % NK
        token_heads = (batch * T + chunk * 64 + lanes) * H + head
        gate = tl.load(g + token_heads)
        scale = tl.load(scales + token_heads[:, None] * L + level)
        weight = tl.exp(gate[:, None] - gate[None, :]) * scale
        raw_pid = (batch * NT + chunk) * NK + key_tile
        score = tl.load(raw + raw_pid * 4096 + tile_offsets) * weight
        tl.store(weights + pid * 4096 + tile_offsets, tl.where(row >= col, score, 0.0))


@triton.jit
def _local_scale_values(
    v,
    g,
    scaled,
    chunk_gates,
    T: tl.constexpr,
    H: tl.constexpr,
    V: tl.constexpr,
    NT: tl.constexpr,
    NV: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    lanes = tl.arange(0, 64)
    for work_index in range(tl.program_id(0), WORK, GRID):
        pid = work_index.to(tl.int64)
        batch = pid // (NT * H * NV)
        chunk = (pid // (H * NV)) % NT
        head = (pid // NV) % H
        value_tile = pid % NV
        first_head = (batch * T + chunk * 64) * H + head
        token_heads = first_head + lanes * H
        value_offsets = token_heads[:, None] * V + value_tile * 64 + lanes[None, :]
        gate = tl.load(g + token_heads)
        last = tl.load(g + first_head + 63 * H)
        value = tl.load(v + value_offsets).to(tl.float32)
        tl.store(scaled + value_offsets, value * tl.exp(last - gate)[:, None])
        if value_tile == 0:
            tl.store(chunk_gates + ((batch * NT + chunk) * H + head), last)


@triton.jit
def _local_product(
    lhs,
    rhs,
    dst,
    T: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    NT: tl.constexpr,
    NK: tl.constexpr,
    NV: tl.constexpr,
    STATE: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    lanes = tl.arange(0, 64)
    for work_index in range(tl.program_id(0), WORK, GRID):
        pid = work_index.to(tl.int64)
        score_pid = pid // NV
        batch = score_pid // (NT * H * NK)
        chunk = (score_pid // (H * NK)) % NT
        head = (score_pid // NK) % H
        key_tile = score_pid % NK
        value_tile = pid % NV
        tokens = batch * T + chunk * 64 + lanes
        token_heads = tokens * H + head
        keys = key_tile * 64 + lanes
        values = value_tile * 64 + lanes
        if STATE:
            a = tl.trans(tl.load(lhs + tokens[:, None] * K + keys[None, :]))
            dst_rows = (((batch * NT + chunk) * H + head) * K + keys) * V
        else:
            a = tl.load(lhs + score_pid * 4096 + lanes[:, None] * 64 + lanes[None, :])
            dst_rows = (token_heads * NK + key_tile) * V
        b = tl.load(rhs + token_heads[:, None] * V + values[None, :])
        tl.store(dst + dst_rows[:, None] + values[None, :], tl.dot(a, b))


@triton.jit
def _active_chunk(active, LEVEL: tl.constexpr):
    width: tl.constexpr = 1 << LEVEL
    return (active // width) * (2 * width) + width + active % width


@triton.jit
def _inter_query(
    q,
    g,
    scales,
    decays,
    dst,
    T: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    NT: tl.constexpr,
    BH: tl.constexpr,
    LEVEL: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    active_count: tl.constexpr = NT // 2
    lanes = tl.arange(0, 64)
    for work_index in range(tl.program_id(0), WORK, GRID):
        pid = work_index.to(tl.int64)
        active = pid % active_count
        batch_head = (pid // active_count) % BH
        key_tile = pid // (active_count * BH)
        chunk = _active_chunk(active, LEVEL)
        tokens = (batch_head // H) * T + chunk * 64 + lanes
        token_heads = tokens * H + batch_head % H
        gate = tl.load(g + token_heads)
        scale = tl.load(scales + token_heads * L + 7 + LEVEL).to(tl.float32)
        decay = tl.load(decays + (LEVEL * BH + batch_head) * NT + chunk)
        queried = tl.load(q + tokens[:, None] * K + key_tile * 64 + lanes[None, :]).to(tl.float32)
        dst_offsets = pid * 4096 + lanes[:, None] * 64 + lanes[None, :]
        tl.store(dst + dst_offsets, queried * (scale * tl.exp(gate + decay))[:, None])


@triton.jit
def _inter_dot(
    query,
    states,
    contribution,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    NT: tl.constexpr,
    BH: tl.constexpr,
    NV: tl.constexpr,
    LEVEL: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    count: tl.constexpr = NT // 2
    width: tl.constexpr = 1 << LEVEL
    nodes: tl.constexpr = NT // width
    lanes = tl.arange(0, 64)
    tile_offsets = lanes[:, None] * 64 + lanes[None, :]
    for work_index in range(tl.program_id(0), WORK, GRID):
        pid = work_index.to(tl.int64)
        active = pid % count
        batch_head = (pid // count) % BH
        tile = pid // (count * BH)
        key_tile = tile // NV
        value_tile = tile % NV
        chunk = _active_chunk(active, LEVEL)
        node = chunk // width - 1
        state = (batch_head // H * nodes + node) * H + batch_head % H
        base = tl.full((), 2 * (NT - nodes) * BH * K * V, tl.int64)
        keys = key_tile * 64 + lanes
        values = value_tile * 64 + lanes
        q_pid = (key_tile * BH + batch_head) * count + active
        a = tl.load(query + q_pid * 4096 + tile_offsets)
        b = tl.load(states + base + (state * K + keys[:, None]) * V + values[None, :])
        tl.store(contribution + pid * 4096 + tile_offsets, tl.dot(a, b))


@triton.jit
def _inter_add(
    contribution,
    previous,
    dst,
    B: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    NT: tl.constexpr,
    BH: tl.constexpr,
    LEVEL: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    count: tl.constexpr = NT // 2
    lanes = tl.arange(0, 64)
    for work_index in range(tl.program_id(0), WORK, GRID):
        pid = work_index.to(tl.int64)
        active = pid % count
        batch_head = (pid // count) % BH
        tile = pid // (count * BH)
        chunk = _active_chunk(active, LEVEL)
        tokens = (batch_head // H) * T + chunk * 64 + lanes
        token_heads = tokens * H + batch_head % H
        offsets = (tile * B * T * H + token_heads[:, None]) * 64 + lanes[None, :]
        local_offsets = pid * 4096 + lanes[:, None] * 64 + lanes[None, :]
        tl.store(dst + offsets, tl.load(previous + offsets) + tl.load(contribution + local_offsets))
