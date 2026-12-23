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

"""Paged Inkling FA4 relative attention for MetaX C550."""

from __future__ import annotations

import os
from typing import Any

import torch
import triton
import triton.language as tl

from flag_attn.inkling_fa4.inkling_fa4_rel_attention import _validate_inputs

from . import launch_configs

_TLE_UNAVAILABLE = "TLE is unavailable on MetaX"


@torch.no_grad()
def inkling_fa4_rel_attention_triton(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    causal: bool,
    window_size: tuple[int, int],
    rel_extent: int,
    rel_logits: torch.Tensor,
    num_splits: int = 1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply paged varlen attention with Inkling relative-position logits.

    Args mirror vLLM's ``inkling_fa4_rel_attention`` operator. ``q`` and
    ``rel_logits`` are packed by Query sequence, while ``key_cache`` and
    ``value_cache`` use the logical layout
    ``[num_blocks, block_size, num_kv_heads, head_dim]``. ``block_table`` maps
    each sequence's logical KV blocks to physical cache blocks.

    This is an inference-only implementation.
    """
    _check_metax_support(q, key_cache, value_cache, rel_logits, block_table, cache_seqlens, cu_seqlens_q)
    _validate_inputs(
        q=q,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        window_size=window_size,
        rel_extent=rel_extent,
        rel_logits=rel_logits,
        num_splits=num_splits,
        out=out,
    )

    # Match FA4 interface window canonicalization. The vLLM wrapper only turns
    # exactly (-1, -1) into (None, None); mixed -1 values remain real local
    # window widths when their sum is non-negative.
    window_left, window_right = (None, None) if window_size == (-1, -1) else window_size
    if causal:
        window_right = 0
    if window_left is not None and window_right is not None and window_left + window_right < 0:
        window_left = None
        window_right = None
    if window_left is None and window_right == 0:
        resolved_causal = True
        is_local = False
        window_right = None
    elif window_left is not None or window_right is not None:
        resolved_causal = False
        is_local = True
    else:
        resolved_causal = causal
        is_local = False

    rel_logits = rel_logits.contiguous()
    batch_size = cache_seqlens.shape[0]
    num_heads = q.shape[1]
    num_kv_heads = key_cache.shape[2]
    head_dim_q = q.shape[2]
    head_dim_v = value_cache.shape[3]
    block_size = key_cache.shape[1]
    if out is None:
        out = torch.empty(
            (q.shape[0], num_heads, head_dim_v),
            dtype=q.dtype,
            device=q.device,
        )

    # FA4 explicitly zeroes empty-Q output instead of returning uninitialized
    # storage. No scheduler coordinate exists for an empty batch or query.
    if batch_size == 0 or q.shape[0] == 0:
        return out.zero_()
    if max_seqlen_q == 0:
        raise ValueError("max_seqlen_q must be positive for non-empty q")

    q_heads_per_kv_head = num_heads // num_kv_heads
    # Use the page-table capacity as a synchronization-free upper bound for KV
    # work.  Reading cache_seqlens.max().item() here would serialize every
    # serving invocation with the CPU.
    max_seqlen_k_bound = block_table.shape[1] * block_size
    # Spread long, low-batch decode across KV tiles, then normalize each row once.
    # Start at 16 serial KV tiles. Cap the FP32 buffer at 1 MiB and the reduction at 8192 keys.
    if (
        num_splits == 1 and max_seqlen_q == 1 and resolved_causal and not is_local
        and 512 <= max_seqlen_k_bound <= 8192 and batch_size * num_heads <= 32
        and head_dim_q <= 128 and head_dim_q & (head_dim_q - 1) == 0
        and all(t.is_contiguous() for t in (q, key_cache, value_cache, block_table, rel_logits))
    ):
        cap = max_seqlen_k_bound
        shape = (q.shape[0] * num_heads, cap)
        scores = torch.empty(shape, device=q.device, dtype=torch.float32)
        rows = batch_size * num_heads
        tile_k, tile_d = 32, 8
        grid_qk = (triton.cdiv(cap, tile_k), rows, 1)
        grid_v = (head_dim_v // tile_d, rows, 1)
        _decode_scores_kernel[grid_qk](
            q, key_cache, rel_logits, block_table, cache_seqlens, cu_seqlens_q, scores, softmax_scale,
            num_heads, num_kv_heads, head_dim_q, block_size, cap, rel_extent, tile_k,
            num_warps=2, num_stages=1,
        )
        _decode_value_kernel[grid_v](
            scores, value_cache, block_table, cache_seqlens, cu_seqlens_q, out,
            *out.stride(), num_heads, num_kv_heads, head_dim_v, block_size, cap,
            triton.next_power_of_2(cap), tile_d,
            num_warps=8, num_stages=1,
        )
        return out
    dot_tile = launch_configs.BLOCK_Q
    pack_gqa = q_heads_per_kv_head > 1
    scheduler_heads = num_kv_heads if pack_gqa else num_heads
    rows_per_q_token = q_heads_per_kv_head if pack_gqa else 1
    max_scheduler_rows = max_seqlen_q * rows_per_q_token
    max_q_blocks = triton.cdiv(max_scheduler_rows, dot_tile)

    # Split long KV scans only when the Q grid leaves most of the device idle.
    if (
        num_splits == 1 and max_seqlen_q > 1 and 256 <= max_seqlen_k_bound <= 1024
        and block_size == 16 and head_dim_q == head_dim_v == 128
        and (resolved_causal or (is_local and window_right == 0 and window_left >= 127))
        and (rel_extent >= max_seqlen_k_bound or (is_local and window_left < rel_extent))
        and max_q_blocks * batch_size * scheduler_heads <= 32
        and all(t.is_contiguous() for t in (q, key_cache, value_cache, block_table))
        and max(key_cache.numel(), value_cache.numel(), rel_logits.numel()) < 2**31
    ):
        parts = 8
        rows = q.shape[0] * num_heads
        # Each row holds the partial vectors, followed by their maxima and sums.
        partial = torch.empty((rows, parts * (head_dim_v + 2)), device=q.device, dtype=torch.float32)
        grid = (max_q_blocks, batch_size * scheduler_heads, parts)
        _prefill_partials_kernel[grid](
            q, key_cache, value_cache, rel_logits, partial, block_table, cache_seqlens, cu_seqlens_q,
            softmax_scale, num_heads, num_kv_heads, block_table.shape[1], rel_extent,
            is_local, window_left if is_local else 0, parts, head_dim_v, dot_tile,
            num_warps=2, num_stages=1, pipeline="",
        )
        _prefill_merge_kernel[(rows, 1)](
            partial, out, *out.stride(), num_heads, parts, head_dim_v, num_warps=2,
        )
        return out

    block_k, kernel_options = launch_configs.get_preset(
        head_dim_q=head_dim_q,
        head_dim_v=head_dim_v,
        max_seqlen_q=max_seqlen_q,
        num_splits=num_splits,
    )
    split_kv = num_splits > 1
    single_tile_shortcut = num_splits >= 16
    if split_kv:
        partial_out = torch.empty_strided(
            (num_splits, q.shape[0], num_heads, head_dim_v),
            (head_dim_v, num_heads * num_splits * head_dim_v, num_splits * head_dim_v, 1),
            dtype=torch.float32,
            device=q.device,
        )
        partial_max = torch.empty_strided(
            (num_splits, q.shape[0], num_heads),
            (1, num_heads * num_splits, num_splits),
            dtype=torch.float32,
            device=q.device,
        )
        partial_sum = torch.empty_like(partial_max)
    else:
        # Unused placeholders keep a single compiled kernel signature.
        partial_out = out
        partial_max = out
        partial_sum = out
    grid = (max_q_blocks, batch_size * scheduler_heads, num_splits)
    _fa4_rel_attn_paged_kernel[grid](
        q_ptr=q,
        k_ptr=key_cache,
        v_ptr=value_cache,
        rel_ptr=rel_logits,
        out_ptr=out,
        partial_out_ptr=partial_out,
        partial_max_ptr=partial_max,
        partial_sum_ptr=partial_sum,
        block_table_ptr=block_table,
        cache_seqlens_ptr=cache_seqlens,
        cu_seqlens_q_ptr=cu_seqlens_q,
        stride_q_t=q.stride(0),
        stride_q_h=q.stride(1),
        stride_q_d=q.stride(2),
        stride_k_block=key_cache.stride(0),
        stride_k_t=key_cache.stride(1),
        stride_k_h=key_cache.stride(2),
        stride_k_d=key_cache.stride(3),
        stride_v_block=value_cache.stride(0),
        stride_v_t=value_cache.stride(1),
        stride_v_h=value_cache.stride(2),
        stride_v_d=value_cache.stride(3),
        stride_rel_t=rel_logits.stride(0),
        stride_rel_h=rel_logits.stride(1),
        stride_rel_d=rel_logits.stride(2),
        stride_out_t=out.stride(0),
        stride_out_h=out.stride(1),
        stride_out_d=out.stride(2),
        stride_partial_s=partial_out.stride(0),
        stride_partial_t=partial_out.stride(1) if split_kv else 0,
        stride_partial_h=partial_out.stride(2) if split_kv else 0,
        stride_partial_d=partial_out.stride(3) if split_kv else 0,
        stride_stats_s=partial_max.stride(0) if split_kv else 0,
        stride_stats_t=partial_max.stride(1) if split_kv else 0,
        stride_stats_h=partial_max.stride(2) if split_kv else 0,
        stride_bt_b=block_table.stride(0),
        stride_bt_block=block_table.stride(1),
        softmax_scale=softmax_scale,
        SCHEDULER_HEADS=scheduler_heads,
        Q_HEADS_PER_KV_HEAD=q_heads_per_kv_head,
        PACK_GQA=pack_gqa,
        NUM_SPLITS=num_splits,
        SPLIT_KV=split_kv,
        HEAD_DIM_Q=head_dim_q,
        HEAD_DIM_V=head_dim_v,
        BLOCK_D_Q=max(dot_tile, triton.next_power_of_2(head_dim_q)),
        BLOCK_D_V=max(dot_tile, triton.next_power_of_2(head_dim_v)),
        REL_EXTENT=rel_extent,
        REL_COVERS_VISIBLE_PAST=rel_extent >= max_seqlen_k_bound or (is_local and window_left < rel_extent),
        BLOCK_SIZE=block_size,
        BLOCK_Q=dot_tile,
        BLOCK_K=block_k,
        CAUSAL=resolved_causal,
        LOCAL=is_local,
        WINDOW_LEFT=0 if window_left is None else window_left,
        WINDOW_RIGHT=0 if window_right is None else window_right,
        SINGLE_QUERY=max_seqlen_q == 1,
        SINGLE_TILE_SHORTCUT=single_tile_shortcut,
        **kernel_options,
    )
    if split_kv:
        combine_block_s, combine_block_d, combine_warps = launch_configs.get_combine_config(
            output_rows=q.shape[0] * num_heads,
            head_dim_v=head_dim_v,
            num_splits=num_splits,
        )
        combine_grid = (q.shape[0] * num_heads, triton.cdiv(head_dim_v, combine_block_d))
        _combine_split_kv_metax_kernel[combine_grid](
            partial_out_ptr=partial_out,
            partial_max_ptr=partial_max,
            partial_sum_ptr=partial_sum,
            out_ptr=out,
            stride_partial_s=partial_out.stride(0),
            stride_partial_t=partial_out.stride(1),
            stride_partial_h=partial_out.stride(2),
            stride_partial_d=partial_out.stride(3),
            stride_stats_s=partial_max.stride(0),
            stride_stats_t=partial_max.stride(1),
            stride_stats_h=partial_max.stride(2),
            stride_out_t=out.stride(0),
            stride_out_h=out.stride(1),
            stride_out_d=out.stride(2),
            NUM_HEADS=num_heads,
            NUM_SPLITS=num_splits,
            BLOCK_S=combine_block_s,
            SINGLE_TILE_SHORTCUT=single_tile_shortcut,
            HEAD_DIM_V=head_dim_v,
            BLOCK_D_V=combine_block_d,
            num_warps=combine_warps,
        )
    return out


def _check_metax_support(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
) -> None:
    # Keep malformed shapes and inconsistent arguments in the shared validator.
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise NotImplementedError("MetaX attention supports only BF16 and FP16")
    if any(t.dtype != q.dtype for t in (key_cache, value_cache, rel_logits)):
        raise NotImplementedError("MetaX attention requires a single Q/K/V and bias dtype")
    if any(t.dtype != torch.int32 for t in (block_table, cache_seqlens, cu_seqlens_q)):
        raise NotImplementedError("MetaX page tables and sequence metadata require int32")
    if any(t.ndim == 1 and t.stride(0) != 1 for t in (cache_seqlens, cu_seqlens_q)):
        raise NotImplementedError("MetaX sequence metadata requires unit stride")
    if q.ndim == 3 and value_cache.ndim == 4:
        if any(d < 8 or d > 512 or d % 8 for d in (q.shape[2], value_cache.shape[3])):
            raise NotImplementedError("MetaX head dimensions must be multiples of 8 in [8, 512]")


@triton.jit
def _decode_scores_kernel(
    Q, K, Rel, Table, Lens, Cu, Scores, scale,
    H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
    CAP: tl.constexpr, EXTENT: tl.constexpr, TILE: tl.constexpr,
):
    seq_head = tl.program_id(1)
    seq = seq_head // H
    head = seq_head % H
    start = tl.load(Cu + seq)
    if start == tl.load(Cu + seq + 1):
        return
    length = tl.load(Lens + seq)
    t = tl.program_id(0) * TILE + tl.arange(0, TILE)
    d = tl.arange(0, D)
    valid = t < length
    page = tl.load(Table + seq * (CAP // PAGE) + t // PAGE, valid, 0)
    token = page.to(tl.int64) * PAGE + t % PAGE
    kv_head = head // (H // HK)
    row = start * H + head
    q = tl.load(Q + row * D + d)
    k = tl.load(K + (token[:, None] * HK + kv_head) * D + d[None, :], valid[:, None], 0.0)
    dot = tl.sum(k.to(tl.float32) * q[None, :].to(tl.float32), axis=1)
    dist = length - 1 - t
    bias = tl.load(Rel + row.to(tl.int64) * EXTENT + dist, valid & (dist < EXTENT), 0.0)
    tl.store(Scores + row * CAP + t, dot * scale + bias.to(tl.float32), valid)


@triton.jit
def _decode_value_kernel(
    Scores, V, Table, Lens, Cu, Out, stride_t, stride_h, stride_d,
    H: tl.constexpr, HK: tl.constexpr, DV: tl.constexpr, PAGE: tl.constexpr,
    CAP: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr,
):
    seq_head = tl.program_id(1)
    seq = seq_head // H
    head = seq_head % H
    start = tl.load(Cu + seq)
    if start == tl.load(Cu + seq + 1):
        return
    row = start * H + head
    length = tl.load(Lens + seq)
    t = tl.arange(0, BLOCK_K)
    d = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
    valid = t < length
    x = tl.load(Scores + row * CAP + t, valid, -float("inf"))
    peak = tl.max(x, axis=0)
    weights = tl.exp(x - tl.where(peak != -float("inf"), peak, 0.0))
    total = tl.sum(weights, axis=0)
    page = tl.load(Table + seq * (CAP // PAGE) + t // PAGE, valid, 0)
    token = page.to(tl.int64) * PAGE + t % PAGE
    kv_head = head // (H // HK)
    values = tl.load(V + (token[:, None] * HK + kv_head) * DV + d[None, :], valid[:, None], 0.0)
    num = tl.sum(weights[:, None] * values.to(tl.float32), axis=0)
    tl.store(Out + start * stride_t + head * stride_h + d * stride_d, num / tl.where(total > 0.0, total, 1.0))


@triton.jit
def _fa4_rel_attn_paged_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rel_ptr,
    out_ptr,
    partial_out_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    block_table_ptr,
    cache_seqlens_ptr,
    cu_seqlens_q_ptr,
    stride_q_t,
    stride_q_h,
    stride_q_d,
    stride_k_block,
    stride_k_t,
    stride_k_h,
    stride_k_d,
    stride_v_block,
    stride_v_t,
    stride_v_h,
    stride_v_d,
    stride_rel_t,
    stride_rel_h,
    stride_rel_d,
    stride_out_t,
    stride_out_h,
    stride_out_d,
    stride_partial_s,
    stride_partial_t,
    stride_partial_h,
    stride_partial_d,
    stride_stats_s,
    stride_stats_t,
    stride_stats_h,
    stride_bt_b,
    stride_bt_block,
    softmax_scale,
    SCHEDULER_HEADS: tl.constexpr,
    Q_HEADS_PER_KV_HEAD: tl.constexpr,
    PACK_GQA: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    HEAD_DIM_Q: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    BLOCK_D_Q: tl.constexpr,
    BLOCK_D_V: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    REL_COVERS_VISIBLE_PAST: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CAUSAL: tl.constexpr,
    LOCAL: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    WINDOW_RIGHT: tl.constexpr,
    SINGLE_TILE_SHORTCUT: tl.constexpr,
    SINGLE_QUERY: tl.constexpr = False,
):
    # The regular 3D grid directly encodes (Q block, sequence/head, split).
    pid_q_grid = tl.program_id(0)
    seq_head_id = tl.program_id(1)
    split_idx = tl.program_id(2)
    seq_id = seq_head_id // SCHEDULER_HEADS
    scheduler_head = seq_head_id - seq_id * SCHEDULER_HEADS

    q_start = tl.load(cu_seqlens_q_ptr + seq_id)
    q_end = tl.load(cu_seqlens_q_ptr + seq_id + 1)
    q_len = q_end - q_start
    if SINGLE_QUERY:
        scheduler_rows = Q_HEADS_PER_KV_HEAD if PACK_GQA else 1
        num_q_blocks = (scheduler_rows + BLOCK_Q - 1) // BLOCK_Q
        task_valid = (q_len > 0) & (pid_q_grid < num_q_blocks)
    else:
        scheduler_rows = q_len * (Q_HEADS_PER_KV_HEAD if PACK_GQA else 1)
        num_q_blocks = (scheduler_rows + BLOCK_Q - 1) // BLOCK_Q
        task_valid = pid_q_grid < num_q_blocks
    pid_q = pid_q_grid

    # FA4 uses long-processing-time order for causal/local attention: later Q
    # tiles generally see more KV work, so schedule them first.
    if CAUSAL or LOCAL:
        pid_q = tl.where(task_valid, num_q_blocks - 1 - pid_q_grid, 0)
    else:
        pid_q = tl.where(task_valid, pid_q, 0)

    q_start = tl.where(task_valid, q_start, 0)
    if SINGLE_QUERY:
        q_len = tl.where(task_valid, 1, 0)
    else:
        q_len = tl.where(task_valid, q_len, 0)
    # Setting k_len to zero is essential: an invalid regular-grid program must
    # not walk the full KV range in non-causal attention before masked stores.
    k_len = tl.where(
        task_valid,
        tl.load(cache_seqlens_ptr + seq_id),
        0,
    )

    off_q = tl.arange(0, BLOCK_Q)
    off_k = tl.arange(0, BLOCK_K)
    off_d_q = tl.arange(0, BLOCK_D_Q)
    off_d_v = tl.arange(0, BLOCK_D_V)
    d_q_valid = off_d_q < HEAD_DIM_Q
    d_v_valid = off_d_v < HEAD_DIM_V
    scheduler_row = pid_q * BLOCK_Q + off_q
    if SINGLE_QUERY:
        q_local = tl.full([BLOCK_Q], 0, tl.int32)
        q_head = scheduler_head
        if PACK_GQA:
            q_head = scheduler_head * Q_HEADS_PER_KV_HEAD + scheduler_row
        kv_head = scheduler_head
    elif PACK_GQA:
        q_local = scheduler_row // Q_HEADS_PER_KV_HEAD
        q_head = scheduler_head * Q_HEADS_PER_KV_HEAD + scheduler_row % Q_HEADS_PER_KV_HEAD
        kv_head = scheduler_head
    else:
        q_local = scheduler_row
        q_head = scheduler_head
        kv_head = scheduler_head
    if PACK_GQA:
        q_head_offset = q_head[:, None]
    else:
        q_head_offset = q_head
    q_valid = task_valid & (scheduler_row < scheduler_rows)
    q_global = q_start + q_local
    q_pos = q_local + k_len - q_len

    if SPLIT_KV and SINGLE_TILE_SHORTCUT:
        if k_len <= BLOCK_K and split_idx > 0:
            return

    q_ptrs = q_ptr + q_global[:, None] * stride_q_t + q_head_offset * stride_q_h + off_d_q[None, :] * stride_q_d
    q_value = tl.load(
        q_ptrs,
        mask=q_valid[:, None] & d_q_valid[None, :],
        other=0.0,
    )

    m_i = tl.full([BLOCK_Q], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_Q], dtype=tl.float32)
    acc = tl.zeros([BLOCK_Q, BLOCK_D_V], dtype=tl.float32)

    # Prune KV blocks that cannot contain a valid score for any row in this Q
    # tile. The per-token masks below are still required for boundary blocks.
    if SINGLE_QUERY:
        q_pos_min = k_len - q_len
        q_pos_max = q_pos_min
    else:
        q_pos_min = tl.min(tl.where(q_valid, q_pos, k_len), axis=0)
        q_pos_max = tl.max(tl.where(q_valid, q_pos, -1), axis=0)
    valid_k_start = 0
    valid_k_end = k_len
    if CAUSAL:
        valid_k_end = tl.minimum(valid_k_end, q_pos_max + 1)
    if LOCAL:
        valid_k_start = tl.maximum(valid_k_start, q_pos_min - WINDOW_LEFT)
        valid_k_end = tl.minimum(valid_k_end, q_pos_max + WINDOW_RIGHT + 1)
    valid_k_start = tl.maximum(valid_k_start, 0)
    valid_k_end = tl.maximum(tl.minimum(valid_k_end, k_len), 0)
    valid_block_start = valid_k_start // BLOCK_K
    valid_block_end = (valid_k_end + BLOCK_K - 1) // BLOCK_K

    num_k_blocks = (k_len + BLOCK_K - 1) // BLOCK_K
    blocks_per_split = (num_k_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    split_block_start = split_idx * blocks_per_split
    split_block_end = tl.minimum(split_block_start + blocks_per_split, num_k_blocks)
    block_start = tl.maximum(split_block_start, valid_block_start)
    block_end = tl.minimum(split_block_end, valid_block_end)
    no_future_keys: tl.constexpr = CAUSAL or (LOCAL and WINDOW_RIGHT <= 0)
    all_keys_have_bias: tl.constexpr = REL_COVERS_VISIBLE_PAST and no_future_keys
    split_bias_range: tl.constexpr = not all_keys_have_bias and BLOCK_D_Q <= 128 and BLOCK_D_V <= 128
    if split_bias_range:
        first_bias_tile = tl.maximum(0, q_pos_min - REL_EXTENT + 1) // BLOCK_K
        bias_start = tl.minimum(block_end, tl.maximum(block_start, first_bias_tile))
        if not no_future_keys:
            past_bias_tile = tl.cdiv(tl.maximum(0, q_pos_max + 1), BLOCK_K)
            bias_end = tl.maximum(bias_start, tl.minimum(block_end, past_bias_tile))
    phases: tl.constexpr = (2 if no_future_keys else 3) if split_bias_range else 1
    for phase in tl.static_range(phases):
        if not split_bias_range:
            range_start, range_end = block_start, block_end
        elif phase == 0:
            range_start, range_end = block_start, bias_start
        elif phase == 1:
            if no_future_keys:
                range_start, range_end = bias_start, block_end
            else:
                range_start, range_end = bias_start, bias_end
        else:
            range_start, range_end = bias_end, block_end
        for block_k in range(range_start, range_end):
            k_local = block_k * BLOCK_K + off_k
            k_valid = k_local < k_len
            logical_block = k_local // BLOCK_SIZE
            offset_in_block = k_local % BLOCK_SIZE
            # A page-aligned tile needs one page-table scalar instead of BLOCK_K
            # identical entries.
            if BLOCK_K == BLOCK_SIZE:
                physical_page = tl.load(
                    block_table_ptr + seq_id * stride_bt_b + block_k * stride_bt_block
                )
                physical_block = physical_page + tl.zeros([BLOCK_K], tl.int32)
            elif BLOCK_K % BLOCK_SIZE == 0:
                pages_per_tile: tl.constexpr = BLOCK_K // BLOCK_SIZE
                pages = block_k * pages_per_tile + tl.arange(0, pages_per_tile)
                physical_pages = tl.load(
                    block_table_ptr + seq_id * stride_bt_b + pages * stride_bt_block,
                    mask=pages * BLOCK_SIZE < k_len,
                    other=0,
                )
                physical_block = tl.reshape(
                    tl.broadcast_to(physical_pages[:, None], (pages_per_tile, BLOCK_SIZE)), (BLOCK_K,)
                )
            else:
                physical_block = tl.load(
                    block_table_ptr + seq_id * stride_bt_b + logical_block * stride_bt_block,
                    mask=k_valid,
                    other=0,
                )

            mask = q_valid[:, None] & k_valid[None, :]
            if CAUSAL and not SINGLE_QUERY:
                mask = mask & (k_local[None, :] <= q_pos[:, None])
            if LOCAL:
                mask = mask & (k_local[None, :] >= q_pos[:, None] - WINDOW_LEFT)
            if LOCAL:
                mask = mask & (k_local[None, :] <= q_pos[:, None] + WINDOW_RIGHT)
            if not split_bias_range or phase == 1:
                if all_keys_have_bias:
                    bias_mask = mask
                else:
                    bias_mask = mask & (k_local[None, :] > q_pos[:, None] - REL_EXTENT)
                    if not no_future_keys:
                        bias_mask &= k_local[None, :] <= q_pos[:, None]
                rel_ptrs = (
                    rel_ptr + q_global[:, None] * stride_rel_t + q_head_offset * stride_rel_h
                    + q_pos[:, None] * stride_rel_d - k_local[None, :] * stride_rel_d
                )
                rel_bias = tl.load(rel_ptrs, mask=bias_mask, other=0.0)

            k_ptrs = (
                k_ptr
                + physical_block[:, None] * stride_k_block
                + offset_in_block[:, None] * stride_k_t
                + kv_head * stride_k_h
                + off_d_q[None, :] * stride_k_d
            )
            k_value = tl.load(
                k_ptrs,
                mask=k_valid[:, None] & d_q_valid[None, :],
                other=0.0,
            )
            scores = tl.dot(q_value, tl.trans(k_value)).to(tl.float32) * softmax_scale

            if not split_bias_range or phase == 1:
                scores += rel_bias.to(tl.float32)

            scores = tl.where(
                mask,
                scores * 1.4426950408889634,
                -float("inf"),
            )

            tile_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, tile_max)
            row_has_value = m_new != -float("inf")
            m_safe = tl.where(row_has_value, m_new, 0.0)
            alpha = tl.where(
                m_i == -float("inf"),
                0.0,
                tl.exp2(m_i - m_safe),
            )
            probabilities = tl.exp2(scores - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(probabilities, axis=1)
            acc = acc * alpha[:, None]

            v_ptrs = (
                v_ptr
                + physical_block[:, None] * stride_v_block
                + offset_in_block[:, None] * stride_v_t
                + kv_head * stride_v_h
                + off_d_v[None, :] * stride_v_d
            )
            v_value = tl.load(
                v_ptrs,
                mask=k_valid[:, None] & d_v_valid[None, :],
                other=0.0,
            )
            acc = tl.dot(probabilities.to(v_value.dtype), v_value, acc)
            m_i = m_new

    if SPLIT_KV:
        partial_ptrs = (
            partial_out_ptr
            + split_idx * stride_partial_s
            + q_global[:, None] * stride_partial_t
            + q_head_offset * stride_partial_h
            + off_d_v[None, :] * stride_partial_d
        )
        stats_ptrs = split_idx * stride_stats_s + q_global * stride_stats_t + q_head * stride_stats_h
        stored_max = m_i
        stored_sum = l_i
        if SINGLE_TILE_SHORTCUT:
            stored_max = tl.where(k_len <= BLOCK_K, l_i, m_i)
            stored_sum = tl.where(k_len <= BLOCK_K, -1.0, l_i)
        tl.store(partial_ptrs, acc, mask=q_valid[:, None] & d_v_valid[None, :])
        tl.store(partial_max_ptr + stats_ptrs, stored_max, mask=q_valid)
        tl.store(partial_sum_ptr + stats_ptrs, stored_sum, mask=q_valid)
    else:
        denominator = tl.where(l_i > 0.0, l_i, 1.0)
        output = acc / denominator[:, None]
        out_ptrs = (
            out_ptr + q_global[:, None] * stride_out_t + q_head_offset * stride_out_h + off_d_v[None, :] * stride_out_d
        )
        tl.store(out_ptrs, output, mask=q_valid[:, None] & d_v_valid[None, :])


@triton.jit
def _combine_split_kv_metax_kernel(
    partial_out_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    out_ptr,
    stride_partial_s,
    stride_partial_t,
    stride_partial_h,
    stride_partial_d,
    stride_stats_s,
    stride_stats_t,
    stride_stats_h,
    stride_out_t,
    stride_out_h,
    stride_out_d,
    NUM_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    SINGLE_TILE_SHORTCUT: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    BLOCK_D_V: tl.constexpr,
):
    output_id = tl.program_id(0)
    q_global = output_id // NUM_HEADS
    q_head = output_id % NUM_HEADS
    off_d = tl.program_id(1) * BLOCK_D_V + tl.arange(0, BLOCK_D_V)
    d_valid = off_d < HEAD_DIM_V
    if SINGLE_TILE_SHORTCUT:
        first_stats_offset = q_global * stride_stats_t + q_head * stride_stats_h
        first_sum = tl.load(partial_sum_ptr + first_stats_offset)
        if first_sum < 0.0:
            denominator = tl.load(partial_max_ptr + first_stats_offset)
            partial = tl.load(
                partial_out_ptr + q_global * stride_partial_t + q_head * stride_partial_h
                + off_d * stride_partial_d,
                mask=d_valid,
                other=0.0,
            )
            output = partial / tl.where(denominator > 0.0, denominator, 1.0)
            tl.store(
                out_ptr + q_global * stride_out_t + q_head * stride_out_h + off_d * stride_out_d,
                output,
                mask=d_valid,
            )
            return
    running_max = tl.full((), -float("inf"), tl.float32)
    denominator = tl.full((), 0.0, tl.float32)
    numerator = tl.zeros([BLOCK_D_V], tl.float32)
    for split_block in range(tl.cdiv(NUM_SPLITS, BLOCK_S)):
        split = split_block * BLOCK_S + tl.arange(0, BLOCK_S)
        split_valid = split < NUM_SPLITS
        stats_offset = split * stride_stats_s + q_global * stride_stats_t + q_head * stride_stats_h
        split_max = tl.load(partial_max_ptr + stats_offset, mask=split_valid, other=-float("inf"))
        split_sum = tl.load(partial_sum_ptr + stats_offset, mask=split_valid, other=0.0)
        next_max = tl.max(split_max, axis=0)
        if NUM_SPLITS > BLOCK_S:
            next_max = tl.maximum(running_max, next_max)
        max_safe = tl.where(next_max != -float("inf"), next_max, 0.0)
        split_active = split_valid & (split_max != -float("inf")) & (split_sum > 0.0)
        weight = tl.where(split_active, tl.exp2(split_max - max_safe), 0.0)
        partial_ptrs = (
            partial_out_ptr
            + split[:, None] * stride_partial_s
            + q_global * stride_partial_t
            + q_head * stride_partial_h
            + off_d[None, :] * stride_partial_d
        )
        partial = tl.load(partial_ptrs, mask=split_active[:, None] & d_valid[None, :], other=0.0)
        block_numerator = tl.sum(partial * weight[:, None], axis=0)
        block_denominator = tl.sum(split_sum * weight, axis=0)
        if NUM_SPLITS > BLOCK_S:
            previous_weight = tl.exp2(running_max - max_safe)
            numerator = numerator * previous_weight + block_numerator
            denominator = denominator * previous_weight + block_denominator
            running_max = next_max
        else:
            numerator = block_numerator
            denominator = block_denominator
    denominator_safe = tl.where(denominator > 0.0, denominator, 1.0)
    output = tl.where(denominator > 0.0, numerator / denominator_safe, 0.0)
    out_ptrs = out_ptr + q_global * stride_out_t + q_head * stride_out_h + off_d * stride_out_d
    tl.store(out_ptrs, output, mask=d_valid)


@triton.jit
def _prefill_partials_kernel(
    Q, K, V, Rel, Partial, Table, Lens, Cu, scale,
    H: tl.constexpr, HK: tl.constexpr, PAGES: tl.constexpr, EXTENT: tl.constexpr,
    LOCAL: tl.constexpr, LEFT: tl.constexpr, PARTS: tl.constexpr, D: tl.constexpr, TILE_Q: tl.constexpr,
):
    # Specialize the paged kernel for contiguous input and a packed FP32 workspace.
    row: tl.constexpr = PARTS * (D + 2)
    _fa4_rel_attn_paged_kernel(
        q_ptr=Q, k_ptr=K, v_ptr=V, rel_ptr=Rel, out_ptr=Partial,
        partial_out_ptr=Partial, partial_max_ptr=Partial + PARTS * D,
        partial_sum_ptr=Partial + PARTS * (D + 1),
        block_table_ptr=Table, cache_seqlens_ptr=Lens, cu_seqlens_q_ptr=Cu,
        stride_q_t=H * D, stride_q_h=D, stride_q_d=1,
        stride_k_block=16 * HK * D, stride_k_t=HK * D, stride_k_h=D, stride_k_d=1,
        stride_v_block=16 * HK * D, stride_v_t=HK * D, stride_v_h=D, stride_v_d=1,
        stride_rel_t=H * EXTENT, stride_rel_h=EXTENT, stride_rel_d=1,
        stride_out_t=H * D, stride_out_h=D, stride_out_d=1,
        stride_partial_s=D, stride_partial_t=H * row, stride_partial_h=row, stride_partial_d=1,
        stride_stats_s=1, stride_stats_t=H * row, stride_stats_h=row,
        stride_bt_b=PAGES, stride_bt_block=1, softmax_scale=scale,
        SCHEDULER_HEADS=HK, Q_HEADS_PER_KV_HEAD=H // HK, PACK_GQA=H != HK,
        NUM_SPLITS=PARTS, SPLIT_KV=True,
        HEAD_DIM_Q=D, HEAD_DIM_V=D, BLOCK_D_Q=D, BLOCK_D_V=D,
        REL_EXTENT=EXTENT, REL_COVERS_VISIBLE_PAST=True,
        BLOCK_SIZE=16, BLOCK_Q=TILE_Q, BLOCK_K=32,
        CAUSAL=not LOCAL, LOCAL=LOCAL, WINDOW_LEFT=LEFT, WINDOW_RIGHT=0,
        SINGLE_TILE_SHORTCUT=False, SINGLE_QUERY=False,
    )


@triton.jit
def _prefill_merge_kernel(
    Partial, Out, stride_t, stride_h, stride_d, H: tl.constexpr, PARTS: tl.constexpr, D: tl.constexpr,
):
    row: tl.constexpr = PARTS * (D + 2)
    _combine_split_kv_metax_kernel(
        partial_out_ptr=Partial, partial_max_ptr=Partial + PARTS * D,
        partial_sum_ptr=Partial + PARTS * (D + 1), out_ptr=Out,
        stride_partial_s=D, stride_partial_t=H * row, stride_partial_h=row, stride_partial_d=1,
        stride_stats_s=1, stride_stats_t=H * row, stride_stats_h=row,
        stride_out_t=stride_t, stride_out_h=stride_h, stride_out_d=stride_d,
        NUM_HEADS=H, NUM_SPLITS=PARTS, BLOCK_S=PARTS, SINGLE_TILE_SHORTCUT=False,
        HEAD_DIM_V=D, BLOCK_D_V=D,
    )


def _unsupported_tle(*args: Any, **kwargs: Any) -> torch.Tensor:
    raise RuntimeError(_TLE_UNAVAILABLE)


def tle_available() -> tuple[bool, str]:
    return False, _TLE_UNAVAILABLE


def _require_triton(name: str | None, tle_error: type[Exception]) -> None:
    selected = (name or os.getenv("INKLING_FA4_BACKEND", "auto")).strip().lower()
    if selected in ("auto", "triton", "base"):
        return
    if selected in ("tle", "triton_tle", "triton-tle"):
        raise tle_error(_TLE_UNAVAILABLE)
    raise ValueError(f"unknown Inkling FA4 backend={selected!r}; choose from auto, triton, base")


def get_backend(name: str | None = None):
    _require_triton(name, ImportError)
    return inkling_fa4_rel_attention_triton


def inkling_fa4_rel_attention(
    *args: Any,
    backend: str | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    _require_triton(backend, RuntimeError)
    return inkling_fa4_rel_attention_triton(*args, **kwargs)
