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

"""Ascend 910B MiniMax M3 indexing.

The public entry points choose separated scoring, fused Vector selection, or
Cube/Vector collaboration. Short Prefill reuses the shared index_topk scorer.
All paths retain the same Init/Local priorities and causal visibility rules.
"""

import hashlib
import os
import re
import threading
import shutil
from pathlib import Path

import torch
import triton
import triton.language as tl
import triton.experimental.tle as tle
import triton.experimental.tle.language.raw as tle_raw
from triton.experimental.tle.language.dsa.ascend import (
    PIPE,
    sync_block_set,
    sync_block_wait,
)
from triton.experimental.tle.raw import dialect

from flag_attn.minimax_sparse_attention import index_topk



_FP8_DTYPES = tuple(
    dtype for dtype in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)) if dtype is not None
)


def is_fp8(tensor: torch.Tensor) -> bool:
    return tensor.dtype in _FP8_DTYPES


@triton.jit
def _decode_fp8(Bytes, Output, N: tl.constexpr, E4M3: tl.constexpr, BLOCK: tl.constexpr):
    for tile in range(tl.program_id(0), tl.cdiv(N, BLOCK), tl.num_programs(0)):
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        bits = tl.load(Bytes + offsets, offsets < N, 0).to(tl.int32)
        if E4M3:
            exponent = (bits >> 3) & 15
            mantissa = bits & 7
            normal = (1.0 + mantissa.to(tl.float32) / 8.0) * tl.exp2(exponent.to(tl.float32) - 7.0)
            value = tl.where(exponent == 0, mantissa.to(tl.float32) / 512.0, normal)
            value = tl.where((exponent == 15) & (mantissa == 7), float("nan"), value)
        else:
            exponent = (bits >> 2) & 31
            mantissa = bits & 3
            normal = (1.0 + mantissa.to(tl.float32) / 4.0) * tl.exp2(exponent.to(tl.float32) - 15.0)
            value = tl.where(exponent == 0, mantissa.to(tl.float32) / 65536.0, normal)
            value = tl.where(exponent == 31, tl.where(mantissa == 0, float("inf"), float("nan")), value)
        # Set the IEEE sign bit explicitly so negative zero survives compiler folding.
        value = (value.to(tl.int32, bitcast=True) | ((bits & 128) << 24)).to(tl.float32, bitcast=True)
        tl.store(Output + offsets, value, offsets < N)


def to_bf16(tensor: torch.Tensor) -> torch.Tensor:
    """Widen BF16/FP8 storage without requiring the device's FP8 cast operator."""
    if tensor.dtype == torch.bfloat16:
        return tensor
    if not is_fp8(tensor):
        raise TypeError("Ascend MSA expects BF16, float8_e4m3fn or float8_e5m2 inputs")
    # Materialize byte storage rather than invoking unsupported FP8 copy kernels.
    storage = tensor.view(torch.uint8).contiguous()
    output = torch.empty(tensor.shape, device=tensor.device, dtype=torch.bfloat16)
    if tensor.numel():
        _decode_fp8[(min(triton.cdiv(tensor.numel(), 512), 65535),)](
            storage,
            output,
            tensor.numel(),
            E4M3=tensor.dtype == torch.float8_e4m3fn,
            BLOCK=512,
        )
    return output


SPARSE_BLOCK_SIZE = 128

# Workload is measured in eight-page panels across query/head tasks.
_PIPELINE_PANEL_TASK_THRESHOLD = 768


# Device helpers: query positions, forced priorities and Top-K.
@triton.jit
def _position(
    Token, Cu, Prefix, Lengths, DECODE: tl.constexpr, QLEN: tl.constexpr, BATCH: tl.constexpr, BATCH_TILE: tl.constexpr
):
    """Return the causal position of a packed query token."""
    if DECODE:
        request = Token // QLEN
        position = tl.load(Lengths + request) - QLEN + Token % QLEN
    else:
        requests = tl.arange(0, BATCH_TILE)
        ends = tl.load(Cu + requests + 1, requests < BATCH, 2147483647)
        request = tl.sum((Token >= ends).to(tl.int32), 0)
        position = tl.load(Prefix + request) + Token - tl.load(Cu + request)
    return position


@triton.jit
def _select_topk(
    Score,
    Out,
    Cu,
    Prefix,
    Lengths,
    stride_score_head: tl.constexpr,
    stride_score_token: tl.constexpr,
    stride_score_block: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_column: tl.constexpr,
    WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
    INIT: tl.constexpr,
    LOCAL: tl.constexpr,
    DECODE: tl.constexpr,
    QLEN: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_TILE: tl.constexpr,
    TILE: tl.constexpr,
    OUT_TILE: tl.constexpr,
    KEEP: tl.constexpr,
    PROPS: tl.constexpr,
):
    """Fuse query positions, block priorities, Top-K and index stores."""
    token = tl.program_id(0)
    head = tl.program_id(1)
    position = _position(token, Cu, Prefix, Lengths, DECODE, QLEN, BATCH, BATCH_TILE)
    visible = tl.minimum(tl.maximum((position + 128) // 128, 0), WIDTH)
    slots = tl.arange(0, OUT_TILE)
    if visible <= TOPK:
        selected = tl.where(slots < visible, slots, -1)
    else:
        blocks = tl.arange(0, TILE)
        scores = tl.load(
            Score + head * stride_score_head + token * stride_score_token + blocks * stride_score_block,
            blocks < WIDTH,
            -float("inf"),
        ).to(tl.float32)
        scores = tl.where(blocks < INIT, 1e30, scores)
        scores = tl.where(blocks >= tl.maximum(visible - LOCAL, 0), 1e29, scores)
        scores = tl.where(blocks < visible, scores, -float("inf"))
        temporary = tl.zeros((4 * TILE,), tl.float32)
        proposals = tl.zeros((PROPS,), tl.float32)
        proposals = tle_raw.call("ascend_sort_1d_pack", scores, temporary, True, KEEP, 0, 0, out=proposals)
        packed_ids = tl.gather(proposals, tl.minimum(2 * slots + 1, PROPS - 1), 0)
        selected = packed_ids.to(tl.int32, bitcast=True)
        selected = tl.where((selected >= 0) & (selected < visible), selected, -1)
    tl.store(
        Out + head * stride_out_head + token * stride_out_token + slots * stride_out_column, selected, slots < TOPK
    )


@triton.jit
def _decode_metadata(Lengths, Cu, Prefix, BATCH: tl.constexpr, QLEN: tl.constexpr, BLOCK: tl.constexpr):
    """Build packed query offsets and prefix lengths for fixed-length Decode."""
    requests = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(Lengths + requests, requests < BATCH, 0)
    tl.store(Cu + requests, requests * QLEN, requests <= BATCH)
    tl.store(Prefix + requests, length - QLEN, requests < BATCH)


@triton.jit
def _rank_decode(
    Score,
    Out,
    Lengths,
    stride_score_head: tl.constexpr,
    stride_score_token: tl.constexpr,
    stride_score_block: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_column: tl.constexpr,
    SRC_WIDTH: tl.constexpr,
    WIDTH: tl.constexpr,
    QLEN: tl.constexpr,
    INIT: tl.constexpr,
    LOCAL: tl.constexpr,
    TILE: tl.constexpr,
):
    """Apply forced Init/Local priorities and causal visibility to Decode scores."""
    token = tl.program_id(0)
    head = tl.program_id(1)
    position = tl.load(Lengths + token // QLEN) - QLEN + token % QLEN
    visible = tl.minimum(tl.maximum((position + 128) // 128, 0), WIDTH)
    blocks = tl.arange(0, TILE)
    scores = tl.load(
        Score + head * stride_score_head + token * stride_score_token + blocks * stride_score_block,
        blocks < SRC_WIDTH,
        -float("inf"),
    )
    scores = tl.where(blocks < INIT, 1e30, scores)
    scores = tl.where(blocks >= tl.maximum(visible - LOCAL, 0), 1e29, scores)
    scores = tl.where(blocks < visible, scores, -float("inf"))
    tl.store(
        Out + head * stride_out_head + token * stride_out_token + blocks * stride_out_column, scores, blocks < WIDTH
    )


# Paged block-score kernels for Decode and Prefill.
@triton.jit(do_not_specialize_on_alignment=["seq_lens", "prefix_lens"])
def _index_block_score_split_kernel(
    q_ptr,  # idx_q: [total_q, num_idx_heads, head_dim]
    ik_cache_ptr,  # index-K cache: [num_blocks, 128, head_dim]
    score_ptr,  # [num_idx_heads, total_q, max_block]
    block_table_ptr,  # [num_reqs, max_blocks]
    cu_seqlens,  # [batch+1] query start offsets
    seq_lens,  # [batch] total K length
    prefix_lens,  # [batch] context length before this chunk's queries
    num_idx_heads,
    head_dim: tl.constexpr,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_ik_blk,
    stride_ik_pos,
    stride_ik_d,
    stride_s_h,
    stride_s_n,
    stride_s_k,
    stride_bt_b,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,  # == SPARSE_BLOCK_SIZE (128)
    BLOCKS_PER_CHUNK: tl.constexpr,
    DECODE_QUERY_LEN: tl.constexpr,
):
    """Score disjoint KV-page chunks for fixed-length Decode queries."""
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // num_idx_heads
    pid_h = pid_bh % num_idx_heads

    seq_start = pid_b * DECODE_QUERY_LEN
    q_len = DECODE_QUERY_LEN
    seq_len = tl.load(seq_lens + pid_b)
    prefix_len = seq_len - DECODE_QUERY_LEN
    if BLOCK_SIZE_Q * pid_q >= q_len:
        return

    q_ptrs = tl.make_block_ptr(
        base=q_ptr + seq_start * stride_q_n + pid_h * stride_q_h,
        shape=(q_len, head_dim),
        strides=(stride_q_n, stride_q_d),
        offsets=(pid_q * BLOCK_SIZE_Q, 0),
        block_shape=(BLOCK_SIZE_Q, head_dim),
        order=(1, 0),
    )
    q = tl.load(q_ptrs, boundary_check=(0,), padding_option="zero")
    q_start = prefix_len + pid_q * BLOCK_SIZE_Q

    off_q = tl.arange(0, BLOCK_SIZE_Q) + pid_q * BLOCK_SIZE_Q + prefix_len
    off_k = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, head_dim)
    # Block table row for this request.
    bt_row = block_table_ptr + pid_b * stride_bt_b
    # Causal window: only blocks up to the last query token's position.
    hi = min(seq_len, prefix_len + (pid_q + 1) * BLOCK_SIZE_Q)
    first_key = tl.program_id(2) * BLOCKS_PER_CHUNK * BLOCK_SIZE_K
    last_key = min(hi, first_key + BLOCKS_PER_CHUNK * BLOCK_SIZE_K)
    for i in tl.range(first_key, last_key, BLOCK_SIZE_K):
        blk = i // BLOCK_SIZE_K
        page = tl.load(bt_row + blk).to(tl.int64)
        pos = i + off_k
        # index-K for this page: [BLOCK_SIZE_D, BLOCK_SIZE_K] (transposed)
        # we don't need masked load for K, because KV cache ensures
        # allocation is multiple of BLOCK_SIZE_K.
        # for tokens beyond seqlen, they will be masked in qk later.
        k = tl.load(
            ik_cache_ptr + page * stride_ik_blk + off_k[None, :] * stride_ik_pos + off_d[:, None] * stride_ik_d,
        )
        # FP8 MMA may round distinct block scores to the same value. Widening
        # FP8 inputs to FP16 is exact and preserves their ordering with FP32
        # accumulation, which matters when selecting the last top-k block.
        if q.dtype.is_fp8():
            qk = tl.dot(q.to(tl.float16), k.to(tl.float16))
        else:
            qk = tl.dot(q, k)
        # apply causal mask as needed
        if q_start < i + BLOCK_SIZE_K:
            qk = tl.where(off_q[:, None] >= pos[None, :], qk, float("-inf"))
        # one sparse block per K-tile -> max over the 128 positions
        score = tl.max(qk, axis=1)  # [BLOCK_SIZE_Q]
        s_ptrs = (
            score_ptr
            + pid_h * stride_s_h
            + (seq_start + pid_q * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)) * stride_s_n
            + blk * stride_s_k
        )
        q_store_mask = (pid_q * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)) < q_len
        tl.store(s_ptrs, score, mask=q_store_mask)


@triton.jit(do_not_specialize_on_alignment=["seq_lens", "prefix_lens"])
def _index_prefill_score_split_kernel(
    q_ptr,  # idx_q: [total_q, num_idx_heads, head_dim]
    ik_cache_ptr,  # index-K cache: [num_blocks, 128, head_dim]
    score_ptr,  # [num_idx_heads, total_q, max_block]
    block_table_ptr,  # [num_reqs, max_blocks]
    cu_seqlens,  # [batch+1] query start offsets
    seq_lens,  # [batch] total K length
    prefix_lens,  # [batch] context length before this chunk's queries
    num_idx_heads,
    head_dim: tl.constexpr,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_ik_blk,
    stride_ik_pos,
    stride_ik_d,
    stride_s_h,
    stride_s_n,
    stride_s_k,
    stride_bt_b,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,  # == SPARSE_BLOCK_SIZE (128)
    BLOCKS_PER_CHUNK: tl.constexpr,
):
    """Score a query tile against one independent chunk of KV pages."""
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // num_idx_heads
    pid_h = pid_bh % num_idx_heads

    seq_start = tl.load(cu_seqlens + pid_b)
    q_len = tl.load(cu_seqlens + pid_b + 1) - seq_start
    seq_len = tl.load(seq_lens + pid_b)
    prefix_len = tl.load(prefix_lens + pid_b)
    if BLOCK_SIZE_Q * pid_q >= q_len:
        return

    q_ptrs = tl.make_block_ptr(
        base=q_ptr + seq_start * stride_q_n + pid_h * stride_q_h,
        shape=(q_len, head_dim),
        strides=(stride_q_n, stride_q_d),
        offsets=(pid_q * BLOCK_SIZE_Q, 0),
        block_shape=(BLOCK_SIZE_Q, head_dim),
        order=(1, 0),
    )
    q = tl.load(q_ptrs, boundary_check=(0,), padding_option="zero")
    q_start = prefix_len + pid_q * BLOCK_SIZE_Q

    off_q = tl.arange(0, BLOCK_SIZE_Q) + pid_q * BLOCK_SIZE_Q + prefix_len
    off_k = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, head_dim)
    # Block table row for this request.
    bt_row = block_table_ptr + pid_b * stride_bt_b
    # Causal window: only blocks up to the last query token's position.
    hi = min(seq_len, prefix_len + (pid_q + 1) * BLOCK_SIZE_Q)
    first_key = tl.program_id(2) * BLOCKS_PER_CHUNK * BLOCK_SIZE_K
    last_key = min(hi, first_key + BLOCKS_PER_CHUNK * BLOCK_SIZE_K)
    for i in tl.range(first_key, last_key, BLOCK_SIZE_K):
        blk = i // BLOCK_SIZE_K
        page = tl.load(bt_row + blk).to(tl.int64)
        pos = i + off_k
        # index-K for this page: [BLOCK_SIZE_D, BLOCK_SIZE_K] (transposed)
        # we don't need masked load for K, because KV cache ensures
        # allocation is multiple of BLOCK_SIZE_K.
        # for tokens beyond seqlen, they will be masked in qk later.
        k = tl.load(
            ik_cache_ptr + page * stride_ik_blk + off_k[None, :] * stride_ik_pos + off_d[:, None] * stride_ik_d,
        )
        # FP8 MMA may round distinct block scores to the same value. Widening
        # FP8 inputs to FP16 is exact and preserves their ordering with FP32
        # accumulation, which matters when selecting the last top-k block.
        if q.dtype.is_fp8():
            qk = tl.dot(q.to(tl.float16), k.to(tl.float16))
        else:
            qk = tl.dot(q, k)
        # apply causal mask as needed
        if q_start < i + BLOCK_SIZE_K:
            qk = tl.where(off_q[:, None] >= pos[None, :], qk, float("-inf"))
        # one sparse block per K-tile -> max over the 128 positions
        score = tl.max(qk, axis=1)  # [BLOCK_SIZE_Q]
        s_ptrs = (
            score_ptr
            + pid_h * stride_s_h
            + (seq_start + pid_q * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)) * stride_s_n
            + blk * stride_s_k
        )
        q_store_mask = (pid_q * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)) < q_len
        tl.store(s_ptrs, score, mask=q_store_mask)


# Prefill API and dispatch.
def minimax_m3_index_score(
    idx_q: torch.Tensor,
    index_kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    num_kv_heads: int,
) -> torch.Tensor:
    """Compute Prefill block scores, using the shared scorer for short sequences."""
    idx_q = to_bf16(idx_q)
    index_kv_cache = to_bf16(index_kv_cache)
    blocks = triton.cdiv(max_seq_len, 128)
    if blocks <= 32:
        return index_topk.minimax_m3_index_score(
            idx_q,
            index_kv_cache,
            block_table,
            cu_seqlens_q,
            seq_lens,
            prefix_lens,
            max_query_len,
            max_seq_len,
            num_kv_heads,
        )
    if idx_q.shape[1] != num_kv_heads:
        raise ValueError("M3 index heads must equal KV heads")
    width = triton.cdiv(blocks, 16) * 16
    score = torch.empty((num_kv_heads, idx_q.shape[0], width), device=idx_q.device, dtype=torch.float32)
    query_tile = 64
    pages_per_chunk = 32
    grid = (
        triton.cdiv(max_query_len, query_tile),
        seq_lens.numel() * num_kv_heads,
        triton.cdiv(blocks, pages_per_chunk),
    )
    _index_prefill_score_split_kernel[grid](
        idx_q,
        index_kv_cache,
        score,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        num_kv_heads,
        idx_q.shape[-1],
        *idx_q.stride(),
        *index_kv_cache.stride(),
        *score.stride(),
        block_table.stride(0),
        BLOCK_SIZE_Q=query_tile,
        BLOCK_SIZE_K=128,
        BLOCKS_PER_CHUNK=pages_per_chunk,
    )
    return score


def _select(score, cu, prefix, lengths, topk, init_blocks, local_blocks, decode_query_len=0, out=None):
    """Choose the batched Sort32 or general device Top-K path."""
    if topk <= 0:
        raise ValueError("topk must be positive")
    heads, tokens, width = score.shape
    result = (
        out[:, :tokens, :]
        if out is not None
        else torch.empty(
            (heads, tokens, topk),
            device=score.device,
            dtype=torch.int32,
        )
    )
    if tokens == 0:
        return result
    batch = lengths.numel() if decode_query_len else prefix.numel()
    if (
        width == 32
        and tokens * heads >= 1024
        and tokens % 4 == 0
        and 4 <= topk < 32
        and topk == triton.next_power_of_2(topk)
        and score.stride(1) == 32
        and score.stride(2) == 1
        and result.stride(1) == topk
        and result.stride(2) == 1
        and (decode_query_len > 0 or batch <= 64)
    ):
        rows = 16 if tokens % 16 == 0 else (8 if tokens % 8 == 0 else 4)
        _select_topk_sort32_flat[(tokens // rows, heads)](
            score,
            result,
            cu,
            prefix,
            lengths,
            *score.stride(),
            result.stride(0),
            result.stride(2),
            WIDTH=width,
            TOKENS=tokens,
            TOPK=topk,
            INIT=init_blocks,
            LOCAL=local_blocks,
            DECODE=decode_query_len > 0,
            QLEN=decode_query_len,
            BATCH=batch,
            BT=max(8, triton.next_power_of_2(batch)),
            ROWS=rows,
        )
        return result
    keep = min(topk, width)
    _select_topk[(tokens, heads)](
        score,
        result,
        cu,
        prefix,
        lengths,
        *score.stride(),
        *result.stride(),
        WIDTH=width,
        TOPK=topk,
        INIT=init_blocks,
        LOCAL=local_blocks,
        DECODE=decode_query_len > 0,
        QLEN=decode_query_len,
        BATCH=batch,
        BATCH_TILE=triton.next_power_of_2(batch),
        TILE=max(32, triton.next_power_of_2(width)),
        OUT_TILE=triton.next_power_of_2(topk),
        KEEP=keep,
        PROPS=triton.next_power_of_2(2 * keep),
    )
    return result


def minimax_m3_index_topk(
    score: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_query_len: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select visible blocks with forced Init/Local priorities."""
    return _select(score, cu_seqlens_q, prefix_lens, prefix_lens, topk, init_blocks, local_blocks, out=out)


# Decode scoring and selection paths.
@triton.jit
def _decode_index_vector(
    Q,
    K,
    Table,
    Lengths,
    O,
    stride_q_token: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_q_dim: tl.constexpr,
    stride_k_page: tl.constexpr,
    stride_k_token: tl.constexpr,
    stride_k_dim: tl.constexpr,
    stride_table_request: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_column: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCKS: tl.constexpr,
    USE_EXPLICIT_UB: tl.constexpr,
):
    """Compute one query/head per Vector program, returning per-page maxima."""
    token = tl.program_id(0) // HEADS
    head = tl.program_id(0) % HEADS
    dims = tl.arange(0, D)
    keys = tl.arange(0, 128)
    query = tl.load(Q + token * stride_q_token + head * stride_q_head + dims * stride_q_dim).to(tl.float32)
    length = tl.load(Lengths + token)
    if USE_EXPLICIT_UB:
        key_buffer = tle.dsa.tile_alloc((128, D), tl.bfloat16, tle.dsa.ascend.UB)
    for block in range(tl.minimum(tl.cdiv(length, 128), BLOCKS)):
        page = tl.load(Table + token * stride_table_request + block)
        source = tl.make_block_ptr(
            K + page * stride_k_page, (128, D), (stride_k_token, stride_k_dim), (0, 0), (128, D), (1, 0)
        )
        if USE_EXPLICIT_UB:
            tle.dsa.tile_copy(source, key_buffer, (128, D))
            key = tle.dsa.tile_to_tensor(key_buffer)
        else:
            key = tl.load(source)
        scores = tl.sum(key.to(tl.float32) * query[None, :], 1)
        scores = tl.where(block * 128 + keys < length, scores, -float("inf"))
        tl.store(O + head * stride_out_head + token * stride_out_token + block * stride_out_column, tl.max(scores, 0))


def _decode_raw_score(
    idx_q, index_kv_cache, block_table, seq_lens, max_seq_len, num_kv_heads, decode_query_len, max_decode_query_len
):
    """Compute Decode scores without applying selection priorities."""
    idx_q = to_bf16(idx_q)
    index_kv_cache = to_bf16(index_kv_cache)
    if not 0 < decode_query_len <= max_decode_query_len:
        raise ValueError("decode_query_len must be positive and within max_decode_query_len")
    if idx_q.shape[0] != seq_lens.numel() * decode_query_len:
        raise ValueError("Decode tokens must equal request count times decode_query_len")
    # Fixed-length decode metadata is derived directly inside each score
    # program; no separate metadata allocation or Vector launch is needed.
    cu = seq_lens
    prefix = seq_lens
    # Keep the verified block-pointer score computation; distribute disjoint
    # key-page ranges across AI Cores instead of serializing all pages.
    blocks = triton.cdiv(max_seq_len, 128)
    width = triton.cdiv(blocks, 16) * 16
    score = torch.empty((num_kv_heads, idx_q.shape[0], width), device=idx_q.device, dtype=torch.float32)
    work = idx_q.shape[0] * num_kv_heads
    dimension = idx_q.shape[-1]
    if (
        decode_query_len == 1
        and work >= 64
        and dimension <= 128
        and dimension == triton.next_power_of_2(dimension)
        and idx_q.shape[1] == num_kv_heads
        and idx_q.stride(2) == 1
        and index_kv_cache.stride(2) == 1
    ):
        _decode_index_vector[(work,)](
            idx_q,
            index_kv_cache,
            block_table,
            seq_lens,
            score,
            *idx_q.stride(),
            *index_kv_cache.stride(),
            block_table.stride(0),
            *score.stride(),
            HEADS=num_kv_heads,
            D=dimension,
            BLOCKS=blocks,
            USE_EXPLICIT_UB=(work >= 128),
            multibuffer=False,
            num_stages=1,
        )
        return score
    pages_per_chunk = 32
    query_tile = 16
    grid = (
        triton.cdiv(decode_query_len, query_tile),
        seq_lens.numel() * num_kv_heads,
        triton.cdiv(blocks, pages_per_chunk),
    )
    _index_block_score_split_kernel[grid](
        idx_q,
        index_kv_cache,
        score,
        block_table,
        cu,
        seq_lens,
        prefix,
        num_kv_heads,
        idx_q.shape[-1],
        *idx_q.stride(),
        *index_kv_cache.stride(),
        *score.stride(),
        block_table.stride(0),
        BLOCK_SIZE_Q=query_tile,
        BLOCK_SIZE_K=128,
        BLOCKS_PER_CHUNK=pages_per_chunk,
        DECODE_QUERY_LEN=decode_query_len,
    )
    return score


def minimax_m3_index_decode_score(
    idx_q: torch.Tensor,
    index_kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    init_blocks: int,
    local_blocks: int,
    num_kv_heads: int,
    decode_query_len: int,
    max_decode_query_len: int,
    score_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return Decode block scores with visibility and priority rules applied."""
    score = _decode_raw_score(
        idx_q, index_kv_cache, block_table, seq_lens, max_seq_len, num_kv_heads, decode_query_len, max_decode_query_len
    )
    result = score_out if score_out is not None else score
    _rank_decode[(idx_q.shape[0], num_kv_heads)](
        score,
        result,
        seq_lens,
        *score.stride(),
        *result.stride(),
        SRC_WIDTH=score.shape[-1],
        WIDTH=result.shape[-1],
        QLEN=decode_query_len,
        INIT=init_blocks,
        LOCAL=local_blocks,
        TILE=triton.next_power_of_2(result.shape[-1]),
    )
    return result


def minimax_m3_index_decode(
    idx_q: torch.Tensor,
    index_kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    num_kv_heads: int,
    decode_query_len: int,
    max_decode_query_len: int,
    out: torch.Tensor | None = None,
    score_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select Decode blocks using Vector, Cube/Vector or separated kernels."""
    idx_q = to_bf16(idx_q)
    index_kv_cache = to_bf16(index_kv_cache)
    if not 0 < decode_query_len <= max_decode_query_len:
        raise ValueError("decode_query_len must be positive and within max_decode_query_len")
    if idx_q.shape[0] != seq_lens.numel() * decode_query_len:
        raise ValueError("Decode tokens must equal request count times decode_query_len")
    if idx_q.shape[1] != num_kv_heads:
        raise ValueError("Index heads must equal KV heads")
    blocks = triton.cdiv(max_seq_len, 128)
    num_tasks = idx_q.shape[0] * num_kv_heads
    head_dim = idx_q.shape[-1]
    if (
        score_out is None
        and decode_query_len == 1
        and num_tasks >= 64
        and blocks <= 1024
        and 0 < topk <= 32
        and head_dim <= 128
        and head_dim == triton.next_power_of_2(head_dim)
        and idx_q.stride(2) == 1
        and index_kv_cache.stride(2) == 1
    ):
        result = (
            out[:, : idx_q.shape[0], :]
            if out is not None
            else torch.empty((num_kv_heads, idx_q.shape[0], topk), device=idx_q.device, dtype=torch.int32)
        )
        if (
            head_dim == 128
            and num_kv_heads == 1
            and num_tasks * triton.cdiv(blocks, 8) >= _PIPELINE_PANEL_TASK_THRESHOLD
        ):
            qk_workspace = torch.empty((20, 2, 1, 1024), device=idx_q.device, dtype=torch.float32)
            _launch_cube_vector_index(
                (20,),
                idx_q,
                index_kv_cache,
                block_table,
                seq_lens,
                result,
                qk_workspace,
                *idx_q.stride(),
                *index_kv_cache.stride(),
                block_table.stride(0),
                *result.stride(),
                BATCH=num_tasks,
                BLOCKS=blocks,
                TOPK=topk,
                INIT=init_blocks,
                LOCAL=local_blocks,
                OT=triton.next_power_of_2(topk),
                TILE=max(32, triton.next_power_of_2(blocks)),
                PROPS=triton.next_power_of_2(2 * min(topk, blocks)),
                CORES=20,
                RING=2,
                use_bytecode=False,
                multibuffer=False,
                num_stages=1,
                disable_auto_inject_block_sync=True,
                disable_auto_cv_work_space_manage=True,
                unit_flag=False,
                enable_auto_bind_sub_block=True,
                enable_hivm_auto_cv_balance=False,
                limit_auto_multi_buffer_only_for_local_buffer=False,
            )

        else:
            _decode_index_vector_topk[(num_tasks,)](
                idx_q,
                index_kv_cache,
                block_table,
                seq_lens,
                result,
                *idx_q.stride(),
                *index_kv_cache.stride(),
                block_table.stride(0),
                *result.stride(),
                HEADS=num_kv_heads,
                D=head_dim,
                BLOCKS=blocks,
                TOPK=topk,
                INIT=init_blocks,
                LOCAL=local_blocks,
                USE_EXPLICIT_UB=num_tasks >= 128,
                OUT_TILE=triton.next_power_of_2(topk),
                TILE=max(32, triton.next_power_of_2(blocks)),
                PROPS=triton.next_power_of_2(2 * min(topk, blocks)),
                multibuffer=False,
                num_stages=1,
            )
        return result
    if blocks <= topk and score_out is None:
        score = torch.empty((num_kv_heads, idx_q.shape[0], blocks), device=idx_q.device, dtype=torch.float32)
    elif score_out is not None:
        score = minimax_m3_index_decode_score(
            idx_q,
            index_kv_cache,
            block_table,
            seq_lens,
            max_seq_len,
            init_blocks,
            local_blocks,
            num_kv_heads,
            decode_query_len,
            max_decode_query_len,
            score_out,
        )
    else:
        score = _decode_raw_score(
            idx_q,
            index_kv_cache,
            block_table,
            seq_lens,
            max_seq_len,
            num_kv_heads,
            decode_query_len,
            max_decode_query_len,
        )
    return _select(score, seq_lens, seq_lens, seq_lens, topk, init_blocks, local_blocks, decode_query_len, out)


@triton.jit
def _select_topk_sort32_flat(
    Score,
    Out,
    Cu,
    Prefix,
    Lengths,
    stride_score_head: tl.constexpr,
    stride_score_token: tl.constexpr,
    stride_score_block: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_out_column: tl.constexpr,
    WIDTH: tl.constexpr,
    TOKENS: tl.constexpr,
    TOPK: tl.constexpr,
    INIT: tl.constexpr,
    LOCAL: tl.constexpr,
    DECODE: tl.constexpr,
    QLEN: tl.constexpr,
    BATCH: tl.constexpr,
    BT: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Batch independent 32-candidate rows in one Vector sorting program."""
    start = tl.program_id(0) * ROWS
    head = tl.program_id(1)
    rows = tl.arange(0, ROWS)
    tokens = start + rows
    live = tokens < TOKENS
    if DECODE:
        positions = tl.load(Lengths + tokens // QLEN, live, 0) - QLEN + tokens % QLEN
    elif BATCH == 1:
        positions = tl.load(Prefix) + tokens - tl.load(Cu)
    else:
        req = tl.arange(0, BT)
        ends = tl.load(Cu + req + 1, req < BATCH, 2147483647)
        request = tl.sum((tokens[:, None] >= ends[None, :]).to(tl.int32), 1)
        positions = tl.load(Prefix + request, live, 0) + tokens - tl.load(Cu + request, live, 0)
    visible = tl.minimum(tl.maximum((positions + 128) // 128, 0), WIDTH)
    lane = tl.arange(0, ROWS * 32)
    block = lane % 32
    visible_pad = tl.join(visible.to(tl.float32), visible.to(tl.float32)).reshape((2 * ROWS,))
    vis = tl.gather(visible_pad, 2 * (lane // 32), 0).to(tl.int32)
    slot = tl.arange(0, ROWS * TOPK)
    local = slot % TOPK
    row = slot // TOPK
    visout = tl.gather(visible_pad, 2 * row, 0).to(tl.int32)
    chosen = tl.where(local < visout, local, -1)
    if tl.max(visible, 0) > TOPK:
        if tl.min(visible, 0) > TOPK:
            src = tl.make_block_ptr(
                Score + head * stride_score_head,
                (TOKENS, WIDTH),
                (stride_score_token, stride_score_block),
                (start, 0),
                (ROWS, 32),
                (1, 0),
            )
            values = tl.load(src, boundary_check=(0, 1), padding_option="zero").reshape((ROWS * 32,))
        else:
            tokens_flat = start + lane // 32
            values = tl.load(
                Score + head * stride_score_head + tokens_flat * stride_score_token + block * stride_score_block,
                (tokens_flat < TOKENS) & (block < WIDTH) & (vis > TOPK),
                -float("inf"),
            )
        values = tl.where(block < INIT, 1e30, values)
        values = tl.where(block >= tl.maximum(vis - LOCAL, 0), 1e29, values)
        values = tl.where(block < vis, values, -float("inf"))
        prop = tl.zeros((ROWS * 64,), tl.float32)
        prop = tle_raw.call("ascend_sort32", values, block.to(tl.uint32), ROWS, out=prop)
        ranked = tl.gather(prop, row * 64 + 2 * local + 1, 0).to(tl.int32, bitcast=True)
        ranked = tl.where((ranked >= 0) & (ranked < visout), ranked, -1)
        chosen = tl.where(visout <= TOPK, chosen, ranked)
    dst = tl.make_block_ptr(
        Out + head * stride_out_head, (TOKENS * TOPK,), (stride_out_column,), (start * TOPK,), (ROWS * TOPK,), (0,)
    )
    tl.store(dst, chosen, boundary_check=(0,))


@triton.jit
def _decode_index_vector_topk(
    Q,
    K,
    Table,
    Lengths,
    Out,
    stride_q_token: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_q_dim: tl.constexpr,
    stride_k_page: tl.constexpr,
    stride_k_token: tl.constexpr,
    stride_k_dim: tl.constexpr,
    stride_table_request: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_column: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCKS: tl.constexpr,
    TOPK: tl.constexpr,
    INIT: tl.constexpr,
    LOCAL: tl.constexpr,
    USE_EXPLICIT_UB: tl.constexpr,
    OUT_TILE: tl.constexpr,
    TILE: tl.constexpr,
    PROPS: tl.constexpr,
):
    """Fuse single-query Vector scoring and Top-K, with reusable UB buffers."""
    token = tl.program_id(0) // HEADS
    head = tl.program_id(0) % HEADS
    length = tl.load(Lengths + token)
    visible = tl.minimum(tl.maximum(tl.cdiv(length, 128), 0), BLOCKS)
    slots = tl.arange(0, OUT_TILE)
    if visible <= TOPK:
        result = tl.where(slots < visible, slots, -1)
    else:
        dims = tl.arange(0, D)
        keys = tl.arange(0, 128)
        columns = tl.arange(0, TILE)
        query = tl.load(Q + token * stride_q_token + head * stride_q_head + dims * stride_q_dim).to(tl.float32)
        values = tl.full((TILE,), -float("inf"), tl.float32)
        if D == 128:
            first = tl.minimum(INIT, visible)
            last = tl.maximum(first, visible - LOCAL)
            page = tl.load(Table + token * stride_table_request + tl.minimum(first, visible - 1))
            source = tl.make_block_ptr(
                K + page * stride_k_page, (128, D), (stride_k_token, stride_k_dim), (0, 0), (128, D), (1, 0)
            )
            buffer_a = tle.dsa.tile_alloc((128, D), tl.bfloat16, tle.dsa.ascend.UB)
            buffer_b = tle.dsa.tile_alloc((128, D), tl.bfloat16, tle.dsa.ascend.UB)
            tle.dsa.tile_copy(source, buffer_a, (128, D))
            values = tl.where(columns < INIT, 1e30, values)
            values = tl.where(columns >= visible - LOCAL, 1e29, values)
            values = tl.where(columns < visible, values, -float("inf"))
            work = tl.zeros((16384,), tl.float32)
            partial = tl.zeros((256,), tl.float32)
            for start in range(first, last, 2):
                if start + 1 < last:
                    page = tl.load(Table + token * stride_table_request + start + 1)
                    source_b = tl.make_block_ptr(
                        K + page * stride_k_page, (128, D), (stride_k_token, stride_k_dim), (0, 0), (128, D), (1, 0)
                    )
                    tle.dsa.tile_copy(source_b, buffer_b, (128, D))
                key_a = tle.dsa.tile_to_tensor(buffer_a)
                maximum = tl.zeros((128,), tl.float32)
                work, partial, maximum = tle_raw.call(
                    _fused_qk, [key_a.reshape((16384,)), query, work, partial, maximum], output_indices=[2, 3, 4]
                )
                score = tl.max(tl.where(start * 128 + keys < length, maximum, -float("inf")), 0)
                values = tl.where(columns == start, score, values)
                if start + 2 < last:
                    page = tl.load(Table + token * stride_table_request + start + 2)
                    source_a = tl.make_block_ptr(
                        K + page * stride_k_page, (128, D), (stride_k_token, stride_k_dim), (0, 0), (128, D), (1, 0)
                    )
                    tle.dsa.tile_copy(source_a, buffer_a, (128, D))
                if start + 1 < last:
                    key_b = tle.dsa.tile_to_tensor(buffer_b)
                    maximum2 = tl.zeros((128,), tl.float32)
                    work, partial, maximum2 = tle_raw.call(
                        _fused_qk, [key_b.reshape((16384,)), query, work, partial, maximum2], output_indices=[2, 3, 4]
                    )
                    score = tl.max(tl.where((start + 1) * 128 + keys < length, maximum2, -float("inf")), 0)
                    values = tl.where(columns == start + 1, score, values)
        else:
            if USE_EXPLICIT_UB:
                key_buffer = tle.dsa.tile_alloc((128, D), tl.bfloat16, tle.dsa.ascend.UB)
            for block in range(visible):
                score = tl.full((), 1e30, tl.float32)
                if block >= tl.maximum(visible - LOCAL, 0):
                    score = tl.full((), 1e29, tl.float32)
                elif block >= INIT:
                    page = tl.load(Table + token * stride_table_request + block)
                    source = tl.make_block_ptr(
                        K + page * stride_k_page, (128, D), (stride_k_token, stride_k_dim), (0, 0), (128, D), (1, 0)
                    )
                    if USE_EXPLICIT_UB:
                        tle.dsa.tile_copy(source, key_buffer, (128, D))
                        key = tle.dsa.tile_to_tensor(key_buffer)
                    else:
                        key = tl.load(source)
                    if D == 128:
                        work = tl.zeros((16384,), tl.float32)
                        partial = tl.zeros((256,), tl.float32)
                        scores = tl.zeros((128,), tl.float32)
                        work, partial, scores = tle_raw.call(
                            _fused_qk, [key.reshape((16384,)), query, work, partial, scores], output_indices=[2, 3, 4]
                        )
                    else:
                        scores = tl.sum(key.to(tl.float32) * query[None, :], 1)
                    scores = tl.where(block * 128 + keys < length, scores, -float("inf"))
                    score = tl.max(scores, 0)
                values = tl.where(columns == block, score, values)
        props = tl.zeros((PROPS,), tl.float32)
        temporary = tl.zeros((4 * TILE,), tl.float32)
        props = tle_raw.call("ascend_sort_1d_pack", values, temporary, True, TOPK, 0, 0, out=props)
        ranked = tl.gather(props, 2 * slots + 1, 0).to(tl.int32, bitcast=True)
        result = tl.where((ranked >= 0) & (ranked < visible), ranked, -1)
    tl.store(Out + head * stride_out_head + token * stride_out_token + slots * stride_out_column, result, slots < TOPK)


# AscendC raw primitive: D=128 Vector QK.
_QK_CPP = r"""

#define TILING_KEY_VAR 0
#include "kernel_operator.h"
#include <stdint.h>
template <typename T, int N> struct memref_t {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[N];
  int64_t strides[N];
};
extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_msa_fused_vector_qk(memref_t<__ubuf__ bfloat16_t, 1> *key,
                                 memref_t<__ubuf__ float, 1> *query,
                                 memref_t<__ubuf__ float, 1> *work,
                                 memref_t<__ubuf__ float, 1> *partial,
                                 memref_t<__ubuf__ float, 1> *out) {
  using namespace AscendC;
  auto kp = key->aligned + key->offset;
  auto qp = query->aligned + query->offset;
  auto wp = work->aligned + work->offset;
  auto pp = partial->aligned + partial->offset;
  auto op = out->aligned + out->offset;
  LocalTensor<bfloat16_t> k(TPosition::VECCALC, (uint32_t)(uint64_t)kp, 16384);
  LocalTensor<float> w(TPosition::VECCALC, (uint32_t)(uint64_t)wp, 16384);
  LocalTensor<float> q(TPosition::VECCALC, (uint32_t)(uint64_t)qp, 128);
  PipeBarrier<PIPE_V>();
  Cast(w, k, RoundMode::CAST_NONE, 16384);
  PipeBarrier<PIPE_V>();
  BinaryRepeatParams p{1, 1, 1, 16, 16, 0};
  Mul(w, w, q, (uint64_t)64, (uint8_t)128, p);
  Mul(w[64], w[64], q[64], (uint64_t)64, (uint8_t)128, p);
  PipeBarrier<PIPE_V>();
  set_mask_norm();
  set_vector_mask((uint64_t)0, ~(uint64_t)0);
  vcadd(pp, wp, (uint8_t)128, (uint16_t)1, (uint16_t)1, (uint16_t)8, 0);
  vcadd(pp + 128, wp + 8192, (uint8_t)128, (uint16_t)1, (uint16_t)1, (uint16_t)8, 0);
  PipeBarrier<PIPE_V>();
  vcpadd(op, pp, (uint8_t)4, (uint16_t)1, (uint16_t)1, (uint16_t)8);
  PipeBarrier<PIPE_V>();
  set_vector_mask(~(uint64_t)0, ~(uint64_t)0);
}
"""


def _ascendc_include_dirs():
    """Locate AscendC headers from the active CANN environment or compiler.

    TLE locates ccec itself. Additional include directories are needed only
    for this primitive's kernel_operator.h and its AscendC API headers.
    """
    roots = []
    for name in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_HOME"):
        value = os.environ.get(name)
        if value:
            roots.append(Path(value).expanduser())
    compiler = os.environ.get("CCEC") or shutil.which("ccec")
    if not compiler and os.environ.get("TRITON_NPU_COMPILER_PATH"):
        compiler = str(Path(os.environ["TRITON_NPU_COMPILER_PATH"]) / "ccec")
    if compiler:
        roots.extend(Path(compiler).resolve().parents)
    for root in dict.fromkeys(roots):
        candidates = [root / "asc", root / "compiler/ascendc", root]
        # CANN can place architecture-specific headers below the toolkit root.
        candidates.extend(root.glob("*-linux/asc"))
        candidates.extend(root.glob("*-linux/compiler/ascendc"))
        for candidate in candidates:
            if (candidate / "include/kernel_operator.h").is_file():
                return [
                    str(path)
                    for path in (
                        candidate,
                        candidate / "include",
                        candidate / "include/basic_api",
                        candidate / "impl/basic_api",
                    )
                    if path.is_dir()
                ]
    # CPATH/CPLUS_INCLUDE_PATH can also provide headers to the compiler.
    return []


def _make_fused_qk():
    """Register the D=128 Vector dot-product primitive and its working buffers."""
    directory = Path(os.environ.get("TRITON_CACHE_DIR", str(Path.home() / ".triton/cache"))) / "flagattn_msa"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("vector_qk_" + hashlib.sha256(_QK_CPP.encode()).hexdigest() + ".cpp")
    if not path.exists():
        path.write_text(_QK_CPP)

    @dialect(
        name="cann",
        file=str(path),
        extern_func_name="msa_fused_vector_qk",
        pipeline={"core": "vector", "pipe": "PIPE_V"},
        includes=_ascendc_include_dirs(),
    )
    def op(*args):
        pass

    return op


_fused_qk = _make_fused_qk()


# AscendC raw primitive: gather four KV pages into Cube L1.
_INDEX_PANEL_CPP = r"""

#include <stdint.h>
template <typename T, int N> struct memref_t {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[N];
  int64_t strides[N];
};
extern "C" __aicore__ __attribute__((always_inline)) void _mlir_ciface_msa_index_pages(
    memref_t<__gm__ uint16_t, 2> *src, memref_t<__gm__ int32_t, 2> *table,
    memref_t<__gm__ int32_t, 1> *lengths, int64_t first, int64_t batch, int64_t block,
    int64_t page_stride, int64_t dim, memref_t<__cbuf__ uint16_t, 4> *dst) {
  auto input = src->aligned + src->offset;
  auto bt = table->aligned + table->offset;
  auto lens = lengths->aligned + lengths->offset;
  auto out = dst->aligned + dst->offset;
  int64_t nz_n = dst->strides[0] / dst->strides[2];
  for (int64_t i = 0; i < 4; ++i) {
    int64_t req = first;
    if (req >= batch)
      req = batch - 1;
    int64_t len = lens[req * lengths->strides[0]];
    int64_t b = block + i;
    if (b * 128 >= len)
      b = 0;
    int64_t page = bt[req * table->strides[0] + b * table->strides[1]];
    int64_t valid = len - b * 128;
    if (valid > 128)
      valid = 128;
    if (valid < 1)
      valid = 1;
    copy_gm_to_cbuf_multi_nd2nz_b16(out + i * 128 * 16, input + page * page_stride, 0,
                                    1, (uint16_t)valid, (uint16_t)dim, 0,
                                    (uint16_t)src->strides[0], (uint16_t)nz_n, 1, 1);
    for (int64_t j = valid; j < 128; ++j)
      copy_gm_to_cbuf_multi_nd2nz_b16(out + (i * 128 + j) * 16,
                                      input + page * page_stride, 0, 1, 1,
                                      (uint16_t)dim, 0, 0, (uint16_t)nz_n, 0, 1);
  }
}
"""


def _make_index_panel_copy():
    """Register the four-page GM-to-L1 gather used by the Index Cube pipeline."""
    directory = Path(os.environ.get("TRITON_CACHE_DIR", str(Path.home() / ".triton/cache"))) / "flagattn_msa"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("request_pages_" + hashlib.sha256(_INDEX_PANEL_CPP.encode()).hexdigest() + ".cpp")
    if not path.exists():
        path.write_text(_INDEX_PANEL_CPP)

    @dialect(
        name="cann", file=str(path), extern_func_name="msa_index_pages", pipeline={"core": "cube", "pipe": "PIPE_MTE2"}
    )
    def op(*args):
        pass

    return op


_index_panel_copy = _make_index_panel_copy()


# Both MSA modules serialize temporary compiler hooks with this shared lock.
_msa_compile_lock = threading.RLock()


def _launch_cube_vector_index(grid, *args, **kwargs):
    """Launch the Index kernel whose compile hook handles the CANN IR grammar."""
    return _index_cube_vector_topk[grid](*args, **kwargs)


# Persistent Index Cube/Vector pipeline: eight-page panels, two slots.
@triton.jit
def _index_cube_vector_topk(
    Q,
    K,
    Table,
    Lengths,
    Out,
    Work,
    stride_q_token: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_q_dim: tl.constexpr,
    stride_k_page: tl.constexpr,
    stride_k_token: tl.constexpr,
    stride_k_dim: tl.constexpr,
    stride_table_request: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_column: tl.constexpr,
    BATCH: tl.constexpr,
    BLOCKS: tl.constexpr,
    TOPK: tl.constexpr,
    INIT: tl.constexpr,
    LOCAL: tl.constexpr,
    OT: tl.constexpr,
    TILE: tl.constexpr,
    PROPS: tl.constexpr,
    CORES: tl.constexpr,
    RING: tl.constexpr,
):
    """Pipeline eight-page Cube scores and Vector selection through two GM slots."""
    cid = tl.program_id(0)
    panels: tl.constexpr = tl.cdiv(BLOCKS, 8)
    owned = tl.cdiv(tl.maximum(BATCH - cid, 0), CORES)
    tasks = owned * panels
    row = tl.arange(0, 8)
    keys = tl.arange(0, 128)
    columns = tl.arange(0, TILE)
    values = tl.full((TILE,), -float("inf"), tl.float32)
    with tle.scope(core_mode="vector"):
        for r in tl.static_range(RING):
            sync_block_set("vector", "cube", r, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
    for tick in range(tasks + 1):
        first = cid + tick // panels * CORES
        panel = tick % panels
        ring = tick % RING
        prev = tick - 1
        pfirst = cid + prev // panels * CORES
        ppanel = prev % panels
        pring = prev % RING
        with tle.scope(core_mode="cube"):
            if tick < tasks:
                sync_block_wait("vector", "cube", ring, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
                request_length = tl.load(Lengths + first)
                if tl.minimum(tl.cdiv(request_length, 128), BLOCKS) > TOPK:
                    qptr = tl.make_block_ptr(
                        Q + first * stride_q_token, (1, 128), (stride_q_head, stride_q_dim), (0, 0), (8, 128), (1, 0)
                    )
                    q = tl.load(qptr, boundary_check=(0,), padding_option="zero")
                    src = tl.make_block_ptr(K, (128, 128), (stride_k_token, stride_k_dim), (0, 0), (512, 128), (1, 0))
                    table = tl.make_block_ptr(Table, (BATCH, BLOCKS), (stride_table_request, 1), (0, 0), (1, 1), (1, 0))
                    lengths = tl.make_block_ptr(Lengths, (BATCH,), (1,), (0,), (1,), (0,))
                    template = tl.zeros((512, 128), tl.bfloat16)
                    key0 = tle_raw.call(
                        _index_panel_copy,
                        [
                            src,
                            table,
                            lengths,
                            first.to(tl.int64),
                            BATCH,
                            (panel * 8).to(tl.int64),
                            stride_k_page,
                            128,
                            template,
                        ],
                        output_indices=[8],
                    )
                    dot0 = tl.dot(q, tl.trans(key0))
                    key1 = tle_raw.call(
                        _index_panel_copy,
                        [
                            src,
                            table,
                            lengths,
                            first.to(tl.int64),
                            BATCH,
                            (panel * 8 + 4).to(tl.int64),
                            stride_k_page,
                            128,
                            template,
                        ],
                        output_indices=[8],
                    )
                    firstrow0 = tle.dsa.extract_slice(dot0, [0, 0], [1, 512], [1, 1])
                    dst0 = tl.make_block_ptr(
                        Work + (cid * RING + ring) * 1024, (1, 512), (512, 1), (0, 0), (1, 512), (1, 0)
                    )
                    tl.store(dst0, firstrow0)
                    dot1 = tl.dot(q, tl.trans(key1))
                    firstrow1 = tle.dsa.extract_slice(dot1, [0, 0], [1, 512], [1, 1])
                    dst1 = tl.make_block_ptr(
                        Work + (cid * RING + ring) * 1024 + 512, (1, 512), (512, 1), (0, 0), (1, 512), (1, 0)
                    )
                    tl.store(dst1, firstrow1)
                sync_block_set("cube", "vector", ring, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
        with tle.scope(core_mode="vector"):
            if tick > 0:
                sync_block_wait("cube", "vector", pring, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                length = tl.load(Lengths + pfirst)
                visible = tl.minimum(tl.cdiv(length, 128), BLOCKS)
                dot = tl.load(
                    Work + (cid * RING + pring) * 1024 + row[:, None] * 128 + keys[None, :],
                    visible > TOPK,
                    -float("inf"),
                )
                block = ppanel * 8 + row
                score = tl.max(tl.where(block[:, None] * 128 + keys[None, :] < length, dot, -float("inf")), 1)
                if ppanel == 0:
                    values = tl.full((TILE,), -float("inf"), tl.float32)
                # Expand8 panel maxima only into their corresponding global columns.
                mapped = tl.gather(score, columns % 8, 0)
                values = tl.where((columns // 8 == ppanel) & (columns < BLOCKS), mapped, values)
                if ppanel == panels - 1:
                    values = tl.where(columns < INIT, 1e30, values)
                    values = tl.where(columns >= visible - LOCAL, 1e29, values)
                    values = tl.where(columns < visible, values, -float("inf"))
                    if TILE == 32:
                        props = tl.zeros((64,), tl.float32)
                        props = tle_raw.call("ascend_sort32", values, columns.to(tl.uint32), 1, out=props)
                    else:
                        props = tl.zeros((PROPS,), tl.float32)
                        temporary = tl.zeros((4 * TILE,), tl.float32)
                        props = tle_raw.call("ascend_sort_1d_pack", values, temporary, True, TOPK, 0, 0, out=props)
                    slots = tl.arange(0, OT)
                    ranked = tl.gather(props, 2 * slots + 1, 0).to(tl.int32, bitcast=True)
                    chosen = tl.where(slots < visible, slots, -1)
                    ranked = tl.where(visible <= TOPK, chosen, ranked)
                    tl.store(Out + pfirst * stride_out_token + slots * stride_out_column, ranked, slots < TOPK)
                sync_block_set("vector", "cube", pring, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
    with tle.scope(core_mode="cube"):
        for r in tl.static_range(RING):
            sync_block_wait("vector", "cube", r, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)


# Toolchain compatibility for the manually scheduled Cube/Vector kernel.
# In the verified environment, FlagTree emitted MLIR from the LLVM 22 development
# line, while CANN 9.2.1 bishengir-opt reported LLVM 19.1.7. The upstream syntax
# includes `: memref<...> to tensor<...>`; the downstream parser rejects the trailing
# `to tensor<...>` with "custom op 'to' is unknown". LLVM 19 infers the tensor type
# from the memref instead. Adapt only this kernel's matching ToTensor statements.
# This is a temporary textual-IR compatibility workaround, not a change to MSA
# arithmetic. Remove it after validating a toolchain that accepts the emitted IR.
def _bind_compilation_translation(kernel, symbol):
    # Bind to _do_compile so cached launches skip hook installation entirely.
    """Apply the CANN ToTensor grammar translation only on compilation misses."""
    original_compile = kernel._do_compile

    def compile_compatible(*args, **kwargs):
        from triton.backends.ascend import compiler

        # Both MSA modules temporarily replace the same process-wide parser.
        # Serialize their hooks so one cannot restore over the other.
        with _msa_compile_lock:
            original = compiler._parse_linalg_metadata

            def parse(linalg, metadata):
                text, meta = original(linalg, metadata)
                if symbol in text:
                    # Keep group 1 (the operation through memref<...>), dropping only
                    # the explicit result type. Operands and operation attributes stay intact.
                    text = re.sub(r"(bufferization\.to_tensor[^\n]*: memref<[^\n]+>) to tensor<[^\n>]+>", r"\1", text)
                return text, meta

            compiler._parse_linalg_metadata = parse
            try:
                return original_compile(*args, **kwargs)
            finally:
                # Restore the parser even if compilation fails; installed files are untouched.
                compiler._parse_linalg_metadata = original

    kernel._do_compile = compile_compatible


_bind_compilation_translation(_index_cube_vector_topk, "_index_cube_vector_topk")
