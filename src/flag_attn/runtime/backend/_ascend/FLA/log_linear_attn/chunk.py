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

"""Forward-only Triton implementation of dense Log-Linear Attention on Ascend."""

import math
from functools import cache

import torch
import torch_npu  # noqa: F401 - initialise the Ascend runtime
import triton
import triton.language as tl

from .workspace import (
    _inter_add,
    _inter_dot,
    _inter_query,
    _local_product,
    _local_qk,
    _local_scale_values,
    _local_weight_qk,
)

CHUNK_SIZE = 64
BLOCK_KEY = 64
BLOCK_VALUE = 64
BLOCK_T = tl.constexpr(64)


@triton.jit
def _single_token_kernel(
    q,
    k,
    v,
    level_scales,
    output,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    batch_head = tl.program_id(0)
    batch = batch_head // H

    key_offsets = tl.arange(0, BK)
    q_values = tl.load(q + batch * K + key_offsets).to(tl.float32)
    k_values = tl.load(k + batch * K + key_offsets).to(tl.float32)
    score = tl.sum(q_values * k_values, axis=0)
    scale = tl.load(level_scales + batch_head).to(tl.float32)

    value_offsets = tl.arange(0, BV)
    value_ptrs = v + batch_head * V + value_offsets
    values = tl.load(value_ptrs).to(tl.float32)
    result = (score * scale) * values
    tl.store(output + batch_head * V + value_offsets, result)


@cache
def _level_lut(device: torch.device) -> torch.Tensor:
    # Constant table, built on the host and copied with a blocking H2D transfer so
    # the cached tensor is complete before any stream can read it. A concurrent
    # cache miss may build a second copy; both are complete, so no lock is needed.
    rows = torch.arange(CHUNK_SIZE, dtype=torch.int32, device="cpu")[:, None]
    cols = torch.arange(CHUNK_SIZE, dtype=torch.int32, device="cpu")[None, :]
    lut = torch.zeros((CHUNK_SIZE, CHUNK_SIZE), dtype=torch.int32, device="cpu")
    for level in range(1, int(math.log2(CHUNK_SIZE)) + 1):
        half = 1 << (level - 1)
        anchor = rows - rows % half
        selected = (rows % (2 * half) >= half) & (cols + half >= anchor) & (cols < anchor)
        lut = torch.where(selected, level, lut)
    return lut.to(device, non_blocking=False)


def _chunk_local_cumsum(g: torch.Tensor) -> torch.Tensor:
    batch, sequence, heads = g.shape
    return g.view(batch, sequence // CHUNK_SIZE, CHUNK_SIZE, heads).cumsum(dim=2).view_as(g)


@triton.jit
def _merge_states_kernel(
    states,
    chunk_gates,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    NT: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NV: tl.constexpr,
    GRID_SIZE: tl.constexpr,
):
    child_count: tl.constexpr = NT // HALF
    parent_count: tl.constexpr = NT // BLOCK
    # Each level is packed as [batch, node, head, key, value].
    child_offset: tl.constexpr = 2 * (NT - child_count) * B * H * K * V
    parent_offset: tl.constexpr = 2 * (NT - parent_count) * B * H * K * V
    for work_index in range(tl.program_id(0), parent_count * B * H * (K // BK) * NV, GRID_SIZE):
        node_index = (work_index % parent_count).to(tl.int64)
        batch_head = (work_index // parent_count) % (B * H)
        tile_index = work_index // (parent_count * B * H)
        key_tile = tile_index // NV
        value_tile = tile_index % NV
        batch_index = (batch_head // H).to(tl.int64)
        head_index = batch_head % H

        right_end = (node_index + 1) * BLOCK - 1
        offsets_k = key_tile * BK + tl.arange(0, BK)
        offsets_v = value_tile * BV + tl.arange(0, BV)

        previous_level_base = tl.full((), child_offset, tl.int64)
        left_base = (
            previous_level_base
            + (((batch_index * child_count + 2 * node_index) * H + head_index) * K) * V
            + offsets_k[:, None] * V
            + offsets_v[None, :]
        )
        right_base = (
            previous_level_base
            + (((batch_index * child_count + 2 * node_index + 1) * H + head_index) * K) * V
            + offsets_k[:, None] * V
            + offsets_v[None, :]
        )
        left_state = tl.load(states + left_base)
        right_state = tl.load(states + right_base)

        offsets_chunk = tl.arange(0, HALF)
        gate_ptrs = chunk_gates + (batch_index * NT + right_end - HALF + 1 + offsets_chunk) * H + head_index
        right_decay = tl.exp(tl.sum(tl.load(gate_ptrs), axis=0))
        merged = left_state * right_decay + right_state

        output_level_base = tl.full((), parent_offset, tl.int64)
        output_base = (
            output_level_base
            + (((batch_index * parent_count + node_index) * H + head_index) * K) * V
            + offsets_k[:, None] * V
            + offsets_v[None, :]
        )
        tl.store(states + output_base, merged)


@triton.jit
def _inter_decay_kernel(
    chunk_gates,
    decays,
    H: tl.constexpr,
    NT: tl.constexpr,
    BH: tl.constexpr,
    NUM_LEVELS: tl.constexpr,
    GRID_SIZE: tl.constexpr,
):
    # Keep each chunk's accumulator scalar and load a window only for set bits.
    for work_index in range(tl.program_id(0), BH * NT, GRID_SIZE):
        work = work_index.to(tl.int64)
        chunk = work % NT
        batch_head = work // NT
        batch = batch_head // H
        head = batch_head % H
        later_decay = tl.full((), 0, tl.float32)
        for level in tl.static_range(NUM_LEVELS):
            tl.store(decays + level * BH * NT + work, later_decay)
            if level + 1 < NUM_LEVELS:
                width = 1 << level
                if (chunk & width) != 0:
                    start = (chunk // width - 1) * width
                    offsets = start + tl.arange(0, 1 << level)
                    gates = tl.load(chunk_gates + (batch * NT + offsets) * H + head)
                    later_decay += tl.sum(gates, axis=0)


@triton.jit
def _reduce_output_kernel(
    partial,
    output,
    T: tl.constexpr,
    H: tl.constexpr,
    BH: tl.constexpr,
    V: tl.constexpr,
    NK: tl.constexpr,
    BV: tl.constexpr,
    GRID_SIZE: tl.constexpr,
):
    chunks: tl.constexpr = T // BLOCK_T
    for work_index in range(tl.program_id(0), chunks * BH * (V // BV), GRID_SIZE):
        chunk_index = (work_index % chunks).to(tl.int64)
        batch_head = (work_index // chunks) % BH
        value_tile = work_index // (chunks * BH)
        batch_index = (batch_head // H).to(tl.int64)
        head_index = batch_head % H
        token_index = chunk_index * BLOCK_T + tl.arange(0, BLOCK_T)
        token_head = (batch_index * T + token_index) * H + head_index
        offsets_v = value_tile * BV + tl.arange(0, BV)

        accumulator = tl.zeros((BLOCK_T, BV), dtype=tl.float32)
        for key_tile in tl.static_range(NK):
            partial_ptrs = partial + (token_head[:, None] * NK + key_tile) * V + offsets_v[None, :]
            accumulator += tl.load(partial_ptrs).to(tl.float32)

        output_ptrs = output + token_head[:, None] * V + offsets_v[None, :]
        tl.store(output_ptrs, accumulator.to(output.dtype.element_ty))


def _validate_inputs(q, k, v, g, level_scales):
    tensors = (q, k, v, g, level_scales)
    if not all(tensor.device.type == "npu" for tensor in tensors):
        raise ValueError("chunk_log_linear_attn requires NPU tensors")
    if len({tensor.device for tensor in tensors}) != 1:
        raise ValueError("all inputs must be on the same NPU device")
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
    if (sequence != 1 and sequence < CHUNK_SIZE) or sequence & (sequence - 1):
        raise ValueError("sequence must be 1 or a power of two of at least 64")
    if key_dim not in (64, 128, 256) or value_dim not in (64, 128, 256):
        raise ValueError("this kernel supports K/V in {64, 128, 256}")
    if level_scales.ndim != 4:
        raise ValueError("level_scales must be rank 4")
    levels = level_scales.shape[-1]
    if level_scales.shape[:3] != (batch, sequence, heads):
        raise ValueError("level_scales must have shape [B, T, H, L]")
    if levels != math.ceil(math.log2(sequence)) + 1:
        raise ValueError("invalid level_scales level count")
    return batch, sequence, heads, key_dim, value_dim, levels


def _prepare_triton_forward(
    q,
    k,
    v,
    g,
    level_scales,
    block_value=BLOCK_VALUE,
    local_warps=4,
    merge_warps=4,
    inter_warps=4,
    reduction_warps=4,
    num_stages=2,
):
    batch, sequence, heads, key_dim, value_dim, levels = _validate_inputs(q, k, v, g, level_scales)
    if batch == 0 or heads == 0:
        return None, torch.empty_like(v, memory_format=torch.contiguous_format)
    if block_value != BLOCK_VALUE:
        raise ValueError("explicit workspace kernels require 64-wide value tiles")
    single_token = sequence == 1
    if single_token:
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        level_scales = level_scales.contiguous()
        output = torch.empty_like(v, memory_format=torch.contiguous_format)
        work = batch * heads

        def run_single_token():
            compiled = _single_token_kernel.warmup(
                q,
                k,
                v,
                level_scales,
                output,
                H=heads,
                K=key_dim,
                V=value_dim,
                BK=key_dim,
                BV=value_dim,
                grid=(work,),
                num_warps=4,
            )
            if getattr(compiled.metadata, "workspace_size", 0) > 0 or getattr(compiled.metadata, "lock_num", 0) > 0:
                raise RuntimeError("_single_token_kernel requires an unsupported implicit launcher allocation")
            _single_token_kernel[(work,)](
                q,
                k,
                v,
                level_scales,
                output,
                H=heads,
                K=key_dim,
                V=value_dim,
                BK=key_dim,
                BV=value_dim,
                num_warps=4,
            )

        return run_single_token, output

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    g = g.contiguous()
    level_scales = level_scales.contiguous()
    num_chunks = sequence // CHUNK_SIZE
    num_levels = max(1, math.ceil(math.log2(num_chunks)))
    num_key_tiles = key_dim // BLOCK_KEY
    num_value_tiles = value_dim // block_value
    num_tiles = num_key_tiles * num_value_tiles
    batch_heads = batch * heads
    device_properties = triton.runtime.driver.active.utils.get_device_properties(q.device.index)
    cube_cores = device_properties["num_aicore"]
    vector_cores = device_properties["num_vectorcore"]
    local_g = _chunk_local_cumsum(g)
    level_lut = _level_lut(q.device)
    partial_shape = (
        batch,
        sequence,
        heads,
        num_key_tiles,
        value_dim,
    )
    local_output = torch.empty(partial_shape, device=v.device, dtype=v.dtype)
    output_partial = torch.empty_like(local_output)
    output = output_partial.squeeze(3) if num_key_tiles == 1 else torch.empty_like(v)
    # The full-sequence root has no consumer; for N=1 keep the leaf.
    num_state_nodes = 1 if num_chunks == 1 else 2 * num_chunks - 2
    states = torch.empty(
        num_state_nodes * batch,
        heads,
        key_dim,
        value_dim,
        device=v.device,
        dtype=torch.float32,
    )
    chunk_gates = torch.empty(batch, num_chunks, heads, device=v.device, dtype=torch.float32)
    raw_work = batch * num_chunks * num_key_tiles
    score_work = raw_work * heads
    value_work = batch_heads * num_chunks * num_value_tiles
    raw_qk = torch.empty((raw_work, CHUNK_SIZE, CHUNK_SIZE), device=q.device, dtype=torch.float32)
    weights = torch.empty((score_work, CHUNK_SIZE, CHUNK_SIZE), device=q.device, dtype=q.dtype)
    scaled_values = torch.empty_like(v)

    if num_chunks > 1:
        inter_partial = torch.empty(
            (num_key_tiles, num_value_tiles, batch * sequence * heads, block_value),
            device=v.device,
            dtype=torch.float32,
        )
        inter_next_partial = torch.empty_like(inter_partial)
        inter_decays = torch.empty((num_levels, batch * heads, num_chunks), device=v.device, dtype=torch.float32)
        inter_states = torch.empty_like(states, dtype=q.dtype)
        inter_query_work = score_work // 2
        inter_work = inter_query_work * num_value_tiles
        inter_query = torch.empty((inter_query_work, CHUNK_SIZE, BLOCK_KEY), device=q.device, dtype=q.dtype)
        contributions = torch.empty((inter_work, CHUNK_SIZE, block_value), device=q.device, dtype=torch.float32)

    def launch(kernel, grid, *args, **options):
        # Compile with the real tensor arguments. Reject any specialization that
        # would invoke the Ascend launcher's implicit workspace or lock allocator.
        compiled = kernel.warmup(*args, grid=(grid,), **options)
        if getattr(compiled.metadata, "workspace_size", 0) > 0 or getattr(compiled.metadata, "lock_num", 0) > 0:
            raise RuntimeError(f"{kernel.__name__} requires an unsupported implicit launcher allocation")
        kernel[(grid,)](*args, **options)

    def run():
        common = {"T": sequence, "NT": num_chunks}
        local_options = {"num_warps": local_warps, "num_stages": num_stages}
        raw_grid = min(raw_work, cube_cores)
        launch(
            _local_qk,
            raw_grid,
            q,
            k,
            raw_qk,
            K=key_dim,
            NK=num_key_tiles,
            WORK=raw_work,
            GRID=raw_grid,
            **common,
            **local_options,
        )
        score_grid = min(score_work, vector_cores)
        launch(
            _local_weight_qk,
            score_grid,
            raw_qk,
            local_g,
            level_scales,
            level_lut,
            weights,
            H=heads,
            L=levels,
            NK=num_key_tiles,
            WORK=score_work,
            GRID=score_grid,
            **common,
            **local_options,
        )
        value_grid = min(value_work, vector_cores)
        launch(
            _local_scale_values,
            value_grid,
            v,
            local_g,
            scaled_values,
            chunk_gates,
            H=heads,
            V=value_dim,
            NV=num_value_tiles,
            WORK=value_work,
            GRID=value_grid,
            **common,
            **local_options,
        )
        product_work = score_work * num_value_tiles
        product_grid = min(product_work, cube_cores)
        for left, right, destination, make_state in (
            (weights, v, local_output, False),
            (k, scaled_values, states, True),
        ):
            launch(
                _local_product,
                product_grid,
                left,
                right,
                destination,
                H=heads,
                K=key_dim,
                V=value_dim,
                NK=num_key_tiles,
                NV=num_value_tiles,
                STATE=make_state,
                WORK=product_work,
                GRID=product_grid,
                **common,
                **local_options,
            )
        for level in range(1, num_levels):
            block = 1 << level
            half = block >> 1
            merge_grid_size = min((num_chunks // block) * batch_heads * num_tiles, vector_cores)
            launch(
                _merge_states_kernel,
                merge_grid_size,
                states,
                chunk_gates,
                B=batch,
                H=heads,
                K=key_dim,
                V=value_dim,
                NT=num_chunks,
                HALF=half,
                BLOCK=block,
                BK=BLOCK_KEY,
                BV=block_value,
                NV=num_value_tiles,
                GRID_SIZE=merge_grid_size,
                num_warps=merge_warps,
                num_stages=num_stages,
            )
        if num_chunks > 1:
            # Keep inter-level partials in FP32, then round at the BF16 output boundary.
            tile_view = (batch * sequence * heads, num_key_tiles, num_value_tiles, block_value)
            partial, next_partial = inter_partial, inter_next_partial
            partial.copy_(local_output.view(tile_view).permute(1, 2, 0, 3))
            decay_grid = min(batch_heads * num_chunks, vector_cores)
            launch(
                _inter_decay_kernel,
                decay_grid,
                chunk_gates,
                inter_decays,
                H=heads,
                NT=num_chunks,
                BH=batch * heads,
                NUM_LEVELS=num_levels,
                GRID_SIZE=decay_grid,
            )
            inter_states.copy_(states)
            query_grid = min(inter_query_work, vector_cores)
            dot_grid = min(inter_work, cube_cores)
            add_grid = min(inter_work, vector_cores)
            inter_options = {"num_warps": inter_warps, "num_stages": num_stages}
            for level in range(num_levels):
                # Preserve results for the chunks omitted by this level's grid.
                next_partial.copy_(partial)
                launch(
                    _inter_query,
                    query_grid,
                    q,
                    local_g,
                    level_scales,
                    inter_decays,
                    inter_query,
                    T=sequence,
                    H=heads,
                    K=key_dim,
                    L=levels,
                    NT=num_chunks,
                    BH=batch_heads,
                    LEVEL=level,
                    WORK=inter_query_work,
                    GRID=query_grid,
                    **inter_options,
                )
                launch(
                    _inter_dot,
                    dot_grid,
                    inter_query,
                    inter_states,
                    contributions,
                    H=heads,
                    K=key_dim,
                    V=value_dim,
                    NT=num_chunks,
                    BH=batch_heads,
                    NV=num_value_tiles,
                    LEVEL=level,
                    WORK=inter_work,
                    GRID=dot_grid,
                    **inter_options,
                )
                launch(
                    _inter_add,
                    add_grid,
                    contributions,
                    partial,
                    next_partial,
                    B=batch,
                    T=sequence,
                    H=heads,
                    NT=num_chunks,
                    BH=batch_heads,
                    LEVEL=level,
                    WORK=inter_work,
                    GRID=add_grid,
                    **inter_options,
                )
                partial, next_partial = next_partial, partial
            output_partial.view(tile_view).copy_(partial.permute(2, 0, 1, 3))
        else:
            output_partial.copy_(local_output)
        if num_key_tiles > 1:
            reduction_grid_size = min(value_work, vector_cores)
            launch(
                _reduce_output_kernel,
                reduction_grid_size,
                output_partial,
                output,
                T=sequence,
                H=heads,
                BH=batch * heads,
                V=value_dim,
                NK=num_key_tiles,
                BV=block_value,
                GRID_SIZE=reduction_grid_size,
                num_warps=reduction_warps,
            )

    return run, output


def chunk_log_linear_attn(q, k, v, g, level_scales):
    """Run dense, forward-only Log-Linear Attention on Ascend.

    Args:
        q: ``[B, T, 1, K]`` BF16 shared query/key head.
        k: ``[B, T, 1, K]`` BF16.
        v: ``[B, T, H, V]`` BF16 values, one head per output head.
        g: ``[B, T, H]`` finite FP32 log-gates.
        level_scales: ``[B, T, H, L]`` BF16 with ``L = ceil(log2(T)) + 1``.

    A single-token input (``T == 1``) uses a direct FP32 reduction and returns
    one BF16 output token. Gate values have no sign restriction.

    Returns:
        ``[B, T, H, V]`` BF16 output.  The kernel is forward-only.
    """
    if q.device.type != "npu":
        raise ValueError("chunk_log_linear_attn requires NPU tensors")
    with torch.npu.device(q.device):
        run, output = _prepare_triton_forward(q, k, v, g, level_scales)
        if run is not None:
            run()
    return output


log_linear_attn = chunk_log_linear_attn


__all__ = [
    "chunk_log_linear_attn",
    "log_linear_attn",
]
