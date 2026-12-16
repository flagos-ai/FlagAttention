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

"""MUSA Log-Linear Attention with FP32 tree merges and BF16 prefix states."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_attn.FLA.log_linear_attn.chunk_tle import (
    BLOCK_KEY,
    BLOCK_VALUE,
    CHUNK_SIZE,
    _chunk_local_cumsum,
    tle,
)

_MERGE_LEVELS = 3
_MERGE_WIDTH = 512


@lru_cache(maxsize=None)
def _level_lut(device):
    levels = [[(row ^ col).bit_length() for col in range(CHUNK_SIZE)] for row in range(CHUNK_SIZE)]
    return torch.tensor(levels, device=device, dtype=torch.int32)


@triton.jit
def _chunk_state(
    k,
    v,
    g,
    batch,
    head,
    chunk,
    keys,
    values,
    T: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
):
    tokens = batch * T + chunk * BT + tl.arange(0, BT)
    rows = tokens * H + head
    key = tle.load(k + tokens[:, None] * K + keys[None, :], is_async=True)
    value = tle.load(v + rows[:, None] * V + values[None, :], is_async=True)
    gate = tl.load(g + rows)
    last = tl.load(g + (batch * T + (chunk + 1) * BT - 1) * H + head)
    weighted = value.to(tl.float32) * tl.exp(last - gate)[:, None]
    return tl.dot(tl.trans(key), weighted.to(v.dtype.element_ty)), last


@triton.jit
def _build_pairs(
    k,
    v,
    g,
    states,
    parents,
    T: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    pair = tl.program_id(0).to(tl.int64)
    batch_head = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(2)
    batch = batch_head // H
    head = batch_head % H
    keys = tile // (V // BV) * BK + tl.arange(0, BK)
    values = tile % (V // BV) * BV + tl.arange(0, BV)
    offsets = keys[:, None] * V + values[None, :]
    # Even chunks are complete prefix nodes. Keep their FP32 values for the pair merge.
    left, _ = _chunk_state(k, v, g, batch, head, 2 * pair, keys, values, T, H, K, V, BT)
    row = (batch * (T // BT) + 2 * pair) * H + head
    tl.store(states + row * K * V + offsets, left)
    if pair < T // (2 * BT) - 1:
        right, gate = _chunk_state(k, v, g, batch, head, 2 * pair + 1, keys, values, T, H, K, V, BT)
        parent = left * tl.exp(gate) + right
        pos = (batch * (T // (2 * BT)) + pair) * H + head
        tl.store(parents + pos * K * V + offsets, parent)


@triton.jit
def _merge_groups(
    parents,
    states,
    gates,
    H: tl.constexpr,
    NT: tl.constexpr,
    SIZE: tl.constexpr,
    LEVEL: tl.constexpr,
    DEPTH: tl.constexpr,
    WIDTH: tl.constexpr,
):
    group = tl.program_id(0).to(tl.int64)
    batch_head = tl.program_id(1).to(tl.int64)
    offsets = tl.program_id(2) * WIDTH + tl.arange(0, WIDTH)
    batch = batch_head // H
    head = batch_head % H
    stack = ()
    for i in tl.static_range(1 << DEPTH):
        end = ((group * (1 << DEPTH) + i + 1) << LEVEL) - 1
        row = (batch * NT + end) * H + head
        pos = (batch * (NT // 2) + end // 2) * H + head
        address = parents + pos * SIZE + offsets
        state = tl.load(address, end < NT - 1, other=0.0)
        # A completed pair consumes the left sibling saved at that level.
        for step in tl.static_range(DEPTH):
            if (i + 1) % (2 << step) == 0:
                spans = tl.arange(0, 1 << (LEVEL + step))
                decay = tl.sum(tl.load(gates + row - spans * H), 0)
                state = stack[-1] * tl.exp(decay) + state
                stack = stack[:-1]

        # Only group roots needed by the next launch must stay in FP32.
        if i + 1 < (1 << DEPTH):
            tl.store(states + row * SIZE + offsets, state)
        elif (1 << (LEVEL + DEPTH)) < NT:
            tl.store(address, state)
        stack += (state,)


@triton.jit
def _shared_scores(
    q,
    k,
    scores,
    K: tl.constexpr,
    BT: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    cols = tl.arange(0, K)
    indices = rows[:, None] * K + cols[None, :]
    query = tl.load(q + indices)
    key = tl.load(k + indices)
    block = tl.dot(query, tl.trans(key))
    tl.store(scores + rows[:, None] * BT + tl.arange(0, BT)[None, :], block)


@triton.jit
def _forward(
    q,
    k,
    scores,
    v,
    g,
    scales,
    lut,
    states,
    gates,
    output,
    T: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    L: tl.constexpr,
    LEVELS: tl.constexpr,
    FIRST_LEVEL: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    chunk = tl.program_id(0).to(tl.int64)
    batch_head = tl.program_id(1).to(tl.int64)
    values = tl.program_id(2) * BV + tl.arange(0, BV)
    batch = batch_head // H
    head = batch_head % H
    offsets = tl.arange(0, BT)
    tokens = batch * T + chunk * BT + offsets
    rows = tokens * H + head
    local_gate = tl.load(g + rows)
    levels = tl.load(lut + offsets[:, None] * BT + offsets[None, :])
    weight = tl.load(scales + rows[:, None] * L + levels).to(tl.float32)
    factor = tl.exp(local_gate[:, None] - local_gate[None, :]) * weight
    value = tle.load(v + rows[:, None] * V + values[None, :], is_async=True)
    if scores is None:
        indices = tokens[:, None] * K + tl.arange(0, K)[None, :]
        local = tl.dot(tl.load(q + indices), tl.trans(tl.load(k + indices)))
    else:
        local = tl.load(scores + tokens[:, None] * BT + offsets[None, :])
    masked = tl.where(offsets[:, None] >= offsets[None, :], local * factor, 0.0)
    result = tl.dot(masked.to(v.dtype.element_ty), value)
    for key_tile in tl.static_range(K // BK):
        keys = key_tile * BK + tl.arange(0, BK)
        indices = tokens[:, None] * K + keys[None, :]
        query = tl.load(q + indices)
        # Set bits partition the exclusive prefix from nearest to farthest.
        later_gate = tl.full((), 0.0, tl.float32)
        for level in tl.static_range(LEVELS):
            if chunk & (1 << level):
                end = (chunk >> level << level) - 1
                row = (batch * (T // BT) + end) * H + head
                node = tl.load(states + row * K * V + keys[:, None] * V + values[None, :])
                scale = tl.load(scales + rows * L + FIRST_LEVEL + level).to(tl.float32)
                weighted = query.to(tl.float32) * (scale * tl.exp(local_gate + later_gate))[:, None]
                result += tl.dot(weighted.to(q.dtype.element_ty), node)
                later_gate += tl.sum(tl.load(gates + row - tl.arange(0, 1 << level) * H), 0)
    tl.store(output + rows[:, None] * V + values[None, :], result)


def _validate_inputs(q, k, v, g, level_scales):
    tensors = (q, k, v, g, level_scales)
    if q.device.type != "musa" or any(t.device != q.device for t in tensors):
        raise ValueError("all inputs must be on the same MUSA device")
    if any(t.requires_grad for t in tensors):
        raise RuntimeError("log_linear_attn is forward-only and does not support autograd")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v, level_scales)) or g.dtype != torch.float32:
        raise ValueError("q, k, v and level_scales must be BF16 and g must be FP32")
    if q.ndim != 4 or k.shape != q.shape or q.shape[2] != 1:
        raise ValueError("q and k must have matching shape [B, T, 1, K]")
    batch, length, _, key_dim = q.shape
    if length < CHUNK_SIZE or length & (length - 1):
        raise ValueError("sequence length must be a power of two and at least 64")
    if v.ndim != 4 or v.shape[:2] != (batch, length):
        raise ValueError("v must have shape [B, T, H, V]")
    heads, value_dim = v.shape[2:]
    if key_dim not in (64, 128, 256) or value_dim not in (64, 128, 256):
        raise ValueError("key and value dimensions must each be 64, 128 or 256")
    if g.shape != (batch, length, heads):
        raise ValueError("g must have shape [B, T, H]")
    levels = length.bit_length()
    if level_scales.shape != (batch, length, heads, levels):
        raise ValueError("level_scales must have shape [B, T, H, log2(T) + 1]")
    return batch, length, heads, key_dim, value_dim, levels


def log_linear_attn(q, k, v, g, level_scales):
    """Compute causal, forward-only Log-Linear Attention with a shared Q/K head."""
    if tle is None:
        raise RuntimeError("MUSA Log-Linear Attention requires a Triton build with triton.experimental.tle")
    batch, length, heads, key_dim, value_dim, levels = _validate_inputs(q, k, v, g, level_scales)
    if batch == 0 or heads == 0:
        return torch.empty_like(v)

    with torch.musa.device(q.device):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        scales = level_scales.contiguous()
        local_g = _chunk_local_cumsum(g.contiguous())
        chunks = length // CHUNK_SIZE
        key_tiles = key_dim // BLOCK_KEY
        value_tiles = value_dim // BLOCK_VALUE
        depth = chunks.bit_length() - 1
        states = gates = None
        if depth:
            gates = local_g[:, CHUNK_SIZE - 1 :: CHUNK_SIZE, :].contiguous()
            states = v.new_empty((batch, chunks, heads, key_dim, value_dim))
            parents = g.new_empty((batch, chunks // 2, heads, key_dim, value_dim))
            _build_pairs[(chunks // 2, batch * heads, key_tiles * value_tiles)](
                k,
                v,
                local_g,
                states,
                parents,
                T=length,
                H=heads,
                K=key_dim,
                V=value_dim,
                BT=CHUNK_SIZE,
                BK=BLOCK_KEY,
                BV=BLOCK_VALUE,
                num_warps=4,
                num_stages=1,
            )
            for level in range(1, depth, _MERGE_LEVELS):
                steps = min(_MERGE_LEVELS, depth - level)
                grid = (chunks >> (level + steps), batch * heads, key_dim * value_dim // _MERGE_WIDTH)
                _merge_groups[grid](
                    parents,
                    states,
                    gates,
                    H=heads,
                    NT=chunks,
                    SIZE=key_dim * value_dim,
                    LEVEL=level,
                    DEPTH=steps,
                    WIDTH=_MERGE_WIDTH,
                    num_warps=4,
                    num_stages=1,
                )
            del parents

        # A single 64x64 tile can reuse Q directly without a separate score launch.
        scores = None
        if key_tiles > 1 or value_tiles > 1:
            scores = g.new_empty((batch, length, CHUNK_SIZE))
            _shared_scores[(batch * chunks,)](
                q,
                k,
                scores,
                K=key_dim,
                BT=CHUNK_SIZE,
                num_warps=4,
                num_stages=1,
            )

        output = torch.empty_like(v)
        _forward[(chunks, batch * heads, value_tiles)](
            q,
            k,
            scores,
            v,
            local_g,
            scales,
            _level_lut(q.device),
            states,
            gates,
            output,
            T=length,
            H=heads,
            K=key_dim,
            V=value_dim,
            L=levels,
            LEVELS=depth,
            FIRST_LEVEL=CHUNK_SIZE.bit_length(),
            BT=CHUNK_SIZE,
            BK=BLOCK_KEY,
            BV=BLOCK_VALUE,
            num_warps=4,
            num_stages=1,
        )
        return output
