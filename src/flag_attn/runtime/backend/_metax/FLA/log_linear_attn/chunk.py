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

"""Dense Log-Linear Attention forward for MetaX."""

import math

import torch
import triton
import triton.language as tl

from flag_attn.FLA.log_linear_attn.chunk_tle import (
    BLOCK_KEY,
    BLOCK_T,
    CHUNK_SIZE,
    _chunk_local_cumsum,
)

_MERGE_BLOCK_SIZE = 512
_MERGE_LEVELS = 4
_QH_HEADS_PER_GROUP = 16


@triton.jit
def _snapshot_offset(batch, head, end, NT: tl.constexpr, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr):
    return ((batch * (NT - 1) + end) * H + head) * K * V


@triton.jit
def _leaf_state(k, v, g, batch, head, chunk, offsets_k, offsets_v,
                T: tl.constexpr, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr):
    token = chunk * BLOCK_T + tl.arange(0, BLOCK_T)
    k_tile = tl.load(k + (batch * T + token[:, None]) * K + offsets_k[None, :])
    v_tile = tl.load(v + ((batch * T + token[:, None]) * H + head) * V + offsets_v[None, :])
    gate = tl.load(g + (batch * T + token) * H + head)
    last_gate = tl.load(g + (batch * T + (chunk + 1) * BLOCK_T - 1) * H + head)
    scaled_v = v_tile.to(tl.float32) * tl.exp(last_gate - gate)[:, None]
    state = tl.trans(tl.dot(tl.trans(scaled_v.to(v.dtype.element_ty)), k_tile))
    return state, last_gate


@triton.jit
def _local_fwd_kernel(
    k, v, g, parents, chunk_gates, snapshots,
    B: tl.constexpr, T: tl.constexpr, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    NT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr, NV: tl.constexpr,
):
    index_type: tl.constexpr = tl.int32 if B * NT * H * K * V < 2**31 else tl.int64
    tile = tl.program_id(0)
    batch_head = tl.program_id(1).to(index_type)
    pair = tl.program_id(2).to(index_type)
    batch = batch_head // H
    head = batch_head % H
    offsets_k = (tile // NV) * BK + tl.arange(0, BK)
    offsets_v = (tile % NV) * BV + tl.arange(0, BV)
    offsets = offsets_k[:, None] * V + offsets_v[None, :]

    even = 2 * pair
    left, left_gate = _leaf_state(k, v, g, batch, head, even, offsets_k, offsets_v, T, H, K, V)
    leaf = _snapshot_offset(batch, head, even, NT, H, K, V)
    tl.store(snapshots + leaf + offsets, left.to(tl.bfloat16))
    gate_pos = (batch * NT + even) * H + head
    if tile == 0:
        tl.store(chunk_gates + gate_pos, left_gate)

    if pair < NT // 2 - 1:
        right, right_gate = _leaf_state(k, v, g, batch, head, even + 1, offsets_k, offsets_v, T, H, K, V)
        merged = left * tl.exp(right_gate) + right
        if tile == 0:
            level_stride = tl.full((), B, index_type) * NT * H
            tl.store(chunk_gates + level_stride + gate_pos + H, left_gate + right_gate)
        if NT > 4:
            parent_pos = (batch * (NT // 2) + pair) * H + head
            tl.store(parents + parent_pos * K * V + offsets, merged)
        if (pair & 1) == 0:
            node = _snapshot_offset(batch, head, even + 1, NT, H, K, V)
            tl.store(snapshots + node + offsets, merged.to(tl.bfloat16))


@triton.jit
def _merge_tree_node(
    left, left_gate, right, right_gate, parents, chunk_gates, snapshots,
    batch_index, head_index, node, end, offsets,
    B: tl.constexpr, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    NT: tl.constexpr, LEVEL: tl.constexpr, GROUP_ROOT: tl.constexpr,
):
    merged = left * tl.exp(right_gate) + right
    gate = left_gate + right_gate
    if end < NT - 1:
        position = (batch_index * NT + end) * H + head_index
        if tl.program_id(0) == 0:
            level_stride = tl.full((), B, tl.int64) * NT * H
            tl.store(chunk_gates + LEVEL * level_stride + position, gate)
        # Only group roots need FP32 storage between merge launches.
        if GROUP_ROOT and (1 << LEVEL) < NT // 2:
            parent_pos = (batch_index * (NT // 2) + end // 2) * H + head_index
            tl.store(parents + parent_pos * K * V + offsets, merged)
        if (node & 1) == 0:
            node_offset = _snapshot_offset(batch_index, head_index, end, NT, H, K, V)
            tl.store(snapshots + node_offset + offsets, merged.to(tl.bfloat16))
    return merged, gate


@triton.jit
def _merge_states_kernel(
    parents, chunk_gates, snapshots,
    B: tl.constexpr, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    NT: tl.constexpr, LEVEL: tl.constexpr, DEPTH: tl.constexpr, WIDTH: tl.constexpr,
):
    batch_head = tl.program_id(1).to(tl.int64)
    group = tl.program_id(2).to(tl.int64)
    batch_index = batch_head // H
    head_index = batch_head % H
    offsets = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    count: tl.constexpr = 1 << DEPTH
    child_width: tl.constexpr = 1 << (LEVEL - 1)
    gate_base = tl.full((), LEVEL - 1, tl.int64) * B * NT * H


    pending = ()
    for child in tl.static_range(count):
        ordinal = group * count + child
        end = (ordinal + 1) * child_width - 1
        pos = (batch_index * NT + end) * H + head_index
        parent_pos = (batch_index * (NT // 2) + end // 2) * H + head_index
        value = tl.load(parents + parent_pos * K * V + offsets, mask=end < NT - 1, other=0.0)
        gate = tl.load(chunk_gates + gate_base + pos, mask=end < NT - 1, other=0.0)
        for step in tl.static_range(DEPTH):
            if (child + 1) % (2 << step) == 0:
                left, left_gate = pending[-1]
                pending = pending[:-1]
                value, gate = _merge_tree_node(
                    left, left_gate, value, gate, parents, chunk_gates, snapshots,
                    batch_index, head_index, ordinal >> (step + 1), end, offsets,
                    B, H, K, V, NT, LEVEL + step, step + 1 == DEPTH,
                )
        pending += ((value, gate),)


@triton.jit
def _tree_weights(level_scales, chunk_gates, scale_row, b_g, batch_index, head_index, chunk_index,
                  B: tl.constexpr, NT: tl.constexpr, H: tl.constexpr, NUM_LEVELS: tl.constexpr):
    remaining = chunk_index
    later_decay = tl.full((), 0.0, tl.float32)
    weights = ()
    for level in tl.static_range(NUM_LEVELS):
        weight = tl.full((BLOCK_T,), 0.0, tl.float32)
        if (chunk_index & (1 << level)) != 0:
            scale = tl.load(level_scales + scale_row + 7 + level).to(tl.float32)
            weight = scale * tl.exp(b_g + later_decay)
            gate_base = tl.full((), level, tl.int64) * B * NT * H
            gate_row = (batch_index * NT + remaining - 1) * H + head_index
            later_decay += tl.load(chunk_gates + gate_base + gate_row)
            remaining -= 1 << level
        weights += (weight,)
    return weights


@triton.jit
def _inter_fwd_kernel(
    q,
    k,
    v,
    g,
    level_scales,
    output,
    chunk_gates,
    snapshots,
    B: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    L: tl.constexpr,
    NT: tl.constexpr,
    NUM_LEVELS: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NK: tl.constexpr,
):
    index_type: tl.constexpr = tl.int32 if B * NT * H * K * V < 2**31 else tl.int64
    group_tile = tl.program_id(2)
    batch_head = (group_tile % HEAD_GROUPS).to(index_type) * HEADS_PER_GROUP + tl.program_id(0)
    chunk_index = tl.program_id(1).to(index_type)
    value_tile = group_tile // HEAD_GROUPS
    batch_index = batch_head // H
    head_index = batch_head % H

    offsets_t = tl.arange(0, BLOCK_T)
    offsets_v = value_tile * BV + tl.arange(0, BV)
    token_offsets = chunk_index * BLOCK_T + offsets_t
    rows = (batch_index * T + token_offsets) * H + head_index
    b_v = tl.load(v + rows[:, None] * V + offsets_v[None, :])
    b_g = tl.load(g + rows)
    query_row = offsets_t[None, :]
    key_row = offsets_t[:, None]
    distance = query_row ^ key_row
    scale_row = rows * L

    exponent = distance.to(tl.float32).to(tl.int32, bitcast=True) >> 23
    b_level = tl.maximum(exponent - 126, 0)
    b_level_scale = tl.load(level_scales + scale_row[None, :] + b_level).to(tl.float32)

    factor = tl.exp(b_g[None, :] - b_g[:, None]) * b_level_scale

    pair_weights: tl.constexpr = NK == 4 and V == 256
    weights = ()
    if not pair_weights:
        weights = _tree_weights(
            level_scales, chunk_gates, scale_row, b_g, batch_index, head_index, chunk_index,
            B, NT, H, NUM_LEVELS,
        )

    result = tl.full((BLOCK_T, BV), 0.0, tl.float32)
    for key_tile in tl.static_range(NK):
        offsets_k = key_tile * BK + tl.arange(0, BK)
        qk_offsets = (batch_index * T + token_offsets[:, None]) * K + offsets_k[None, :]
        query = tl.load(q + qk_offsets)
        key = tl.load(k + qk_offsets)
        scores = tl.dot(key, tl.trans(query)) * factor
        scores = tl.where(query_row >= key_row, scores, 0.0)
        local = tl.trans(tl.dot(tl.trans(b_v), scores.to(v.dtype.element_ty)))
        partial = local.to(v.dtype.element_ty).to(tl.float32)
        if pair_weights and key_tile % 2 == 0:
            weights = _tree_weights(
                level_scales, chunk_gates, scale_row, b_g, batch_index, head_index, chunk_index,
                B, NT, H, NUM_LEVELS,
            )
        for level in tl.static_range(NUM_LEVELS):
            if (chunk_index & (1 << level)) != 0:
                end = ((chunk_index >> level) << level) - 1
                node = _snapshot_offset(batch_index, head_index, end, NT, H, K, V)
                state = tl.load(snapshots + node + offsets_k[:, None] * V + offsets_v[None, :])
                scaled_query = (query.to(tl.float32) * weights[level][:, None]).to(q.dtype.element_ty)
                partial += tl.trans(tl.dot(tl.trans(state), tl.trans(scaled_query)))
        if NK == 1:
            result = partial
        else:
            result += partial.to(v.dtype.element_ty).to(tl.float32)

    tl.store(output + rows[:, None] * V + offsets_v[None, :], result.to(v.dtype.element_ty))


def _validate_inputs(q, k, v, g, level_scales):
    tensors = (q, k, v, g, level_scales)
    if not all(tensor.is_cuda for tensor in tensors):
        raise ValueError("chunk_log_linear_attn requires CUDA tensors")
    if len({tensor.device for tensor in tensors}) != 1:
        raise ValueError("all inputs must be on the same CUDA device")
    if any(tensor.requires_grad for tensor in tensors):
        raise RuntimeError("chunk_log_linear_attn is forward-only and does not support autograd")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("chunk_log_linear_attn supports BF16 q, k, and v")
    if g.dtype != torch.float32:
        raise ValueError("g must use float32")
    if level_scales.dtype != q.dtype:
        raise ValueError("level_scales must have the same dtype as q")
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4:
        raise ValueError("q, k, and v must be rank-4 tensors with matching q/k shapes")
    if q.shape[2] != 1 or k.shape[2] != 1:
        raise ValueError("chunk_log_linear_attn requires one shared Q/K head")
    batch, sequence, _, key_dim = q.shape
    heads, value_dim = v.shape[2], v.shape[-1]
    if v.shape[:2] != (batch, sequence):
        raise ValueError("v must have shape [B, T, H, V]")
    if g.shape != (batch, sequence, heads):
        raise ValueError("g must have shape [B, T, H]")
    if sequence % CHUNK_SIZE != 0 or sequence & (sequence - 1):
        raise ValueError("sequence must be a power of two and divisible by 64")
    if key_dim not in (64, 128, 256) or value_dim not in (64, 128, 256):
        raise ValueError("chunk_log_linear_attn supports K/V in {64, 128, 256}")
    if level_scales.ndim != 4:
        raise ValueError("level_scales must be rank 4")
    levels = level_scales.shape[-1]
    if level_scales.shape[:3] != (batch, sequence, heads):
        raise ValueError("level_scales must have shape [B, T, H, L]")
    if levels != math.ceil(math.log2(sequence)) + 1:
        raise ValueError("invalid level_scales level count")
    return batch, sequence, heads, key_dim, value_dim, levels


def _prepare_forward(
    q,
    k,
    v,
    g,
    level_scales,
    block_value=128,
    local_warps=2,
    merge_warps=4,
    inter_warps=4,
    num_stages=2,
):
    batch, sequence, heads, key_dim, value_dim, levels = _validate_inputs(
        q, k, v, g, level_scales
    )
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    g = g.contiguous()
    level_scales = level_scales.contiguous()
    num_chunks = sequence // CHUNK_SIZE
    num_levels = num_chunks.bit_length() - 1
    num_key_tiles = key_dim // BLOCK_KEY
    block_value = min(block_value, value_dim)
    if inter_warps not in (None, 4):
        raise ValueError("the fused MetaX Log-Linear Attention output requires four warps")
    num_value_tiles = value_dim // block_value
    num_tiles = num_key_tiles * num_value_tiles
    num_merge_tiles = key_dim * value_dim // _MERGE_BLOCK_SIZE
    local_g = _chunk_local_cumsum(g.contiguous())
    output = v.new_empty(v.shape) if num_key_tiles == 1 else torch.empty_like(v)
    snapshots = None
    chunk_gates = None
    parents = None
    if num_chunks > 1:
        snapshots = v.new_empty((batch, num_chunks - 1, heads, key_dim, value_dim))
        chunk_gates = g.new_empty((num_levels, batch, num_chunks, heads))
    if num_chunks > 4:
        if num_key_tiles == 1:
            parents = output.view(torch.float32)
        else:
            parents = g.new_empty((batch, num_chunks // 2, heads, key_dim, value_dim))

    batch_heads = batch * heads
    if num_tiles > 1 and batch_heads % _QH_HEADS_PER_GROUP == 0:
        heads_per_group = _QH_HEADS_PER_GROUP
        head_groups = batch_heads // heads_per_group
    else:
        heads_per_group = batch_heads
        head_groups = 1

    state_value_tiles = value_dim // BLOCK_KEY

    def run():
        if num_chunks > 1:
            _local_fwd_kernel[(num_key_tiles * state_value_tiles, batch * heads, num_chunks // 2)](
                k,
                v,
                local_g,
                parents,
                chunk_gates,
                snapshots,
                B=batch,
                T=sequence,
                H=heads,
                K=key_dim,
                V=value_dim,
                NT=num_chunks,
                BK=BLOCK_KEY,
                BV=BLOCK_KEY,
                NV=state_value_tiles,
                num_warps=local_warps,
                num_stages=num_stages,
            )
        for level in range(2, num_levels, _MERGE_LEVELS):
            depth = min(_MERGE_LEVELS, num_levels - level)
            num_groups = num_chunks >> (level - 1 + depth)
            _merge_states_kernel[(num_merge_tiles, batch * heads, num_groups)](
                parents,
                chunk_gates,
                snapshots,
                B=batch,
                H=heads,
                K=key_dim,
                V=value_dim,
                NT=num_chunks,
                LEVEL=level,
                DEPTH=depth,
                WIDTH=_MERGE_BLOCK_SIZE,
                num_warps=merge_warps,
                num_stages=num_stages,
            )
        _inter_fwd_kernel[(heads_per_group, num_chunks, num_value_tiles * head_groups)](
            q,
            k,
            v,
            local_g,
            level_scales,
            output,
            chunk_gates,
            snapshots,
            B=batch,
            T=sequence,
            H=heads,
            K=key_dim,
            V=value_dim,
            L=levels,
            NT=num_chunks,
            NUM_LEVELS=num_levels,
            HEADS_PER_GROUP=heads_per_group,
            HEAD_GROUPS=head_groups,
            BK=BLOCK_KEY,
            BV=block_value,
            NK=num_key_tiles,
            num_warps=4,
            num_stages=num_stages,
        )

    return run, output


def chunk_log_linear_attn(q, k, v, g, level_scales):
    """Run dense, forward-only Log-Linear Attention on MetaX."""
    run, output = _prepare_forward(q, k, v, g, level_scales)
    run()
    return output
