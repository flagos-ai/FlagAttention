# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Explicit Cube/Vector boundaries for the Ascend dense forward path."""

import triton
import triton.language as tl
import triton.experimental.tle as tle


@triton.jit
def _local_qk(
    q,
    k,
    raw,
    T: tl.constexpr,
    K: tl.constexpr,
    NT: tl.constexpr,
    KEY_TILES: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    lanes = tl.arange(0, 64)
    for work_index in range(tl.program_id(0), WORK, GRID):
        pid = work_index.to(tl.int64)
        batch = pid // NT
        chunk = pid % NT
        tokens = chunk * 64 + lanes
        score = tl.zeros((64, 64), dtype=tl.float32)
        for key_tile in tl.static_range(KEY_TILES):
            keys = key_tile * 64 + lanes
            offsets = (batch * T + tokens[:, None]) * K + keys[None, :]
            score = tl.dot(tl.load(q + offsets), tl.trans(tl.load(k + offsets)), acc=score)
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
    NT: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    lanes = tl.arange(0, 64)
    row = lanes[:, None]
    col = lanes[None, :]
    tile_offsets = row * 64 + col
    # Stage the invariant topology once per program. Only the lower triangle is live.
    lut_ub = tle.dsa.alloc([64, 64], dtype=tl.int32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(lut + tile_offsets, lut_ub, [64, 64])
    level = tle.dsa.to_tensor(lut_ub)
    for work_index in range(tl.program_id(0), WORK, GRID):
        pid = work_index.to(tl.int64)
        batch = pid // (NT * H)
        chunk = (pid // H) % NT
        head = pid % H
        token_heads = (batch * T + chunk * 64 + lanes) * H + head
        gate = tl.load(g + token_heads)
        # Each of the seven loads reads a contiguous vector, independent of the LUT.
        base = ((batch * NT + chunk) * H + head) * (7 * 64)
        scale = tl.zeros((64, 64), dtype=tl.float32)
        for layer in tl.static_range(7):
            row_scale = tl.load(scales + base + layer * 64 + lanes).to(tl.float32)
            scale = tl.where(level == layer, row_scale[:, None], scale)
        weight = tl.exp(gate[:, None] - gate[None, :]) * scale
        raw_pid = batch * NT + chunk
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
    STATE_KEY_TILES: tl.constexpr,
    NV: tl.constexpr,
    STATE: tl.constexpr,
    WORK: tl.constexpr,
    GRID: tl.constexpr,
):
    key_count: tl.constexpr = STATE_KEY_TILES if STATE else 1
    lanes = tl.arange(0, 64)
    for work_index in range(tl.program_id(0), WORK, GRID):
        pid = work_index.to(tl.int64)
        score_pid = pid // NV
        # Only a state tile has a key-row coordinate. W @ V owns its full reduction.
        batch = score_pid // (NT * H * key_count)
        chunk = (score_pid // (H * key_count)) % NT
        head = (score_pid // key_count) % H
        key_tile = score_pid % key_count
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
            dst_rows = token_heads * V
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
        chunk = _active_chunk(active, LEVEL)
        tokens = (batch_head // H) * T + chunk * 64 + lanes
        token_heads = tokens * H + batch_head % H
        gate = tl.load(g + token_heads)
        scale = tl.load(scales + token_heads * L + 7 + LEVEL).to(tl.float32)
        decay = tl.load(decays + (LEVEL * BH + batch_head) * NT + chunk)
        alpha = scale * tl.exp(gate + decay)
        for key_tile in tl.static_range(K // 64):
            keys = key_tile * 64 + lanes
            queried = tl.load(q + tokens[:, None] * K + keys[None, :]).to(tl.float32)
            dst_offsets = (pid * (K // 64) + key_tile) * 4096 + lanes[:, None] * 64 + lanes[None, :]
            tl.store(dst + dst_offsets, queried * alpha[:, None])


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
        value_tile = tile % NV
        chunk = _active_chunk(active, LEVEL)
        node = chunk // width - 1
        compact = NT - nodes + node // 2
        state = (batch_head // H * (NT - 1) + compact) * H + batch_head % H
        values = value_tile * 64 + lanes
        acc = tl.zeros((64, 64), dtype=tl.float32)
        for key_tile in tl.static_range(K // 64):
            keys = key_tile * 64 + lanes
            q_pid = (batch_head * count + active) * (K // 64) + key_tile
            a = tl.load(query + q_pid * 4096 + tile_offsets)
            b = tl.load(states + (state * K + keys[:, None]) * V + values[None, :])
            acc = tl.dot(a, b, acc=acc)
        tl.store(contribution + pid * 4096 + tile_offsets, acc)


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
