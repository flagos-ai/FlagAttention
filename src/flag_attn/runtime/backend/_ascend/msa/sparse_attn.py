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

"""Ascend 910B BF16 paged MiniMax M3 sparse attention.

Prefill selects bulk, dense-prefix, prepacked-NZ or explicit Cube/Vector
execution. Decode can prefetch four-page panels. The public entry points share
one explicit dispatcher; kernels update online-Softmax state panel by panel.
"""

import hashlib
import os
import re
import tempfile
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

from flag_attn.runtime.backend._ascend.msa.index_topk import (
    _PIPELINE_PANEL_TASK_THRESHOLD,
    _msa_compile_lock,
    is_fp8,
    to_bf16,
)


def prepare_kv_cache(
    kv_cache: torch.Tensor,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
) -> torch.Tensor:
    """Decode packed FP8 KV and apply scalar or [KVH, physical-token] scales."""
    if (k_scale is None) != (v_scale is None):
        raise ValueError("k_scale and v_scale must be both provided or both None")
    if k_scale is not None:
        if k_scale.device != kv_cache.device or v_scale.device != kv_cache.device:
            raise ValueError("KV scales must be on the same device as the cache")
        scalar = k_scale.numel() == 1 and v_scale.numel() == 1
        per_token = (
            k_scale.ndim == v_scale.ndim == 2
            and k_scale.shape == v_scale.shape
            and k_scale.shape[0] == kv_cache.shape[1]
            and k_scale.shape[1] >= kv_cache.shape[0] * kv_cache.shape[2]
        )
        if not (scalar or per_token):
            raise ValueError("KV scales must be scalars or [KV heads, physical cache tokens]")
    decoded = to_bf16(kv_cache)
    if not is_fp8(kv_cache) or k_scale is None:
        return decoded
    head_dim = kv_cache.shape[-1] // 2
    parts = []
    for values, scale in ((decoded[..., :head_dim], k_scale), (decoded[..., head_dim:], v_scale)):
        if scale.numel() == 1:
            factor = scale.reshape(1, 1, 1, 1)
        else:
            factor = (
                scale[:, : kv_cache.shape[0] * kv_cache.shape[2]]
                .reshape(
                    kv_cache.shape[1],
                    kv_cache.shape[0],
                    kv_cache.shape[2],
                )
                .permute(1, 0, 2)
                .unsqueeze(-1)
            )
        parts.append((values.float() * factor).to(torch.bfloat16))
    return torch.cat(parts, dim=-1)


# Baseline page-at-a-time path.
@triton.jit
def _sparse_attention(
    Q,
    KV,
    Indices,
    Table,
    Cu,
    Lengths,
    Prefix,
    O,
    stride_q_token: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_q_dim: tl.constexpr,
    stride_kv_page: tl.constexpr,
    stride_kv_head: tl.constexpr,
    stride_kv_token: tl.constexpr,
    stride_kv_dim: tl.constexpr,
    stride_indices_head: tl.constexpr,
    stride_indices_token: tl.constexpr,
    stride_indices_slot: tl.constexpr,
    stride_table_request: tl.constexpr,
    stride_table_block: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_out_dim: tl.constexpr,
    GROUP: tl.constexpr,
    DIM: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    DECODE: tl.constexpr,
    QLEN: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    KV_HEADS: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_TILE: tl.constexpr,
):
    """Evaluate one selected page per iteration for a query/KV-head task."""
    token = tl.program_id(0) // KV_HEADS
    head = tl.program_id(0) % KV_HEADS
    if DECODE:
        request = token // QLEN
        local_query = token % QLEN
        length = tl.load(Lengths + request)
        position = length - QLEN + local_query
    else:
        requests = tl.arange(0, BATCH_TILE)
        ends = tl.load(Cu + requests + 1, requests < BATCH, 2147483647)
        request = tl.sum((token >= ends).to(tl.int32), 0)
        start = tl.load(Cu + request)
        local_query = token - start
        length = tl.load(Lengths + request)
        position = tl.load(Prefix + request) + local_query
    heads = tl.arange(0, HEADS)
    dims = tl.arange(0, D)
    keys = tl.arange(0, 128)
    query = tl.load(
        Q + token * stride_q_token + (head * GROUP + heads[:, None]) * stride_q_head + dims[None, :] * stride_q_dim,
        (heads[:, None] < GROUP) & (dims[None, :] < DIM),
        0,
    )
    maximum = tl.full((HEADS,), -float("inf"), tl.float32)
    denominator = tl.zeros((HEADS,), tl.float32)
    accumulator = tl.zeros((HEADS, D), tl.float32)
    for slot in range(TOPK):
        block = tl.load(
            Indices + head * stride_indices_head + token * stride_indices_token + slot * stride_indices_slot
        )
        if (block >= 0) & (block * 128 <= position) & (block * 128 < length):
            page = tl.load(Table + request * stride_table_request + block * stride_table_block)
            base = KV + page * stride_kv_page + head * stride_kv_head
            key = tl.load(
                base + keys[None, :] * stride_kv_token + dims[:, None] * stride_kv_dim,
                (dims[:, None] < DIM) & (block * 128 + keys[None, :] < length),
                0,
            )
            scores = tl.dot(query, key) * SCALE
            visible = (block * 128 + keys <= position) & (block * 128 + keys < length)
            scores = tl.where(visible[None, :], scores, -float("inf"))
            next_maximum = tl.maximum(maximum, tl.max(scores, 1))
            weights = tl.exp(scores - next_maximum[:, None])
            rescale = tl.exp(maximum - next_maximum)
            value = tl.load(
                base + keys[:, None] * stride_kv_token + (DIM + dims[None, :]) * stride_kv_dim,
                (dims[None, :] < DIM) & (block * 128 + keys[:, None] < length),
                0,
            )
            accumulator = accumulator * rescale[:, None]
            accumulator += tl.dot(weights.to(value.dtype), value)
            denominator = denominator * rescale + tl.sum(weights, 1)
            maximum = next_maximum
    result = accumulator / tl.where(denominator > 0, denominator, 1)[:, None]
    tl.store(
        O
        + token * stride_out_token
        + (head * GROUP + heads[:, None]) * stride_out_head
        + dims[None, :] * stride_out_dim,
        result,
        (heads[:, None] < GROUP) & (dims[None, :] < DIM),
    )


# Paged dispatch: bulk panels, dense prefixes, NZ and Decode prefetch.
def _run_paged_attention(
    q, kv_cache, topk_idx, block_table, cu, seq_lens, prefix, max_query_len, num_kv_heads, sm_scale, output, decode
):
    """Dispatch page, bulk, dense-prefix, NZ and Decode-prefetch paths."""
    if q.dtype != torch.bfloat16 or kv_cache.dtype != torch.bfloat16:
        raise TypeError("Ascend 910B MSA requires BF16 query and cache tensors")
    if q.shape[1] % num_kv_heads:
        raise ValueError("Query heads must be divisible by KV heads")
    head_dim = q.shape[-1]
    if kv_cache.ndim != 4 or kv_cache.shape[1:] != (num_kv_heads, 128, 2 * head_dim):
        raise ValueError("KV cache must have shape [pages, KV heads, 128, 2 * head_dim]")
    if output.shape != q.shape or output.dtype != q.dtype:
        raise ValueError("output must match the query shape and dtype")
    if q.shape[0] == 0:
        return
    num_tasks = q.shape[0] * num_kv_heads
    q_heads_per_kv = q.shape[1] // num_kv_heads
    if (
        num_tasks >= 64
        and 16 <= head_dim <= 128
        and head_dim == triton.next_power_of_2(head_dim)
        and q_heads_per_kv <= 16
        and topk_idx.shape[-1] >= 4
        and topk_idx.shape[-1] % 4 == 0
        and kv_cache.stride(2) == 2 * head_dim
        and kv_cache.stride(3) == 1
        and topk_idx.dtype == torch.int32
        and block_table.dtype == torch.int32
    ):
        use_dense_prefix = (
            not decode
            and seq_lens.numel() == 1
            and num_kv_heads == 1
            and q_heads_per_kv == 8
            and q.is_contiguous()
            and output.is_contiguous()
            and topk_idx.is_contiguous()
            and topk_idx.shape[-1] <= 32
            and topk_idx.shape[-1] == triton.next_power_of_2(topk_idx.shape[-1])
            and max_query_len >= max(1, (block_table.shape[1] - 1) * 128)
        )
        if use_dense_prefix:
            _dense_prefix_attention[(triton.cdiv(min(q.shape[0], topk_idx.shape[-1] * 128), 4),)](
                q,
                kv_cache,
                topk_idx,
                block_table,
                cu,
                seq_lens,
                prefix,
                output,
                *q.stride(),
                *kv_cache.stride(),
                *topk_idx.stride(),
                *block_table.stride(),
                *output.stride(),
                TOTAL=q.shape[0],
                TOPK=topk_idx.shape[-1],
                DIM=head_dim,
                SCALE=sm_scale,
                BLOCKS=block_table.shape[1],
                CACHE_PAGES=kv_cache.shape[0],
                enable_legacy_insert_load_store_for_mix_cv=True,
                multibuffer=False,
                num_stages=1,
            )
        trim_early = (
            not decode and topk_idx.shape[-1] <= 32 and max_query_len >= max(1, (block_table.shape[1] - 1) * 128)
        )
        use_packed_kv = not decode and num_tasks >= 1024 and head_dim == 128 and kv_cache.is_contiguous()
        prepared_kv_cache = kv_cache
        use_decode_prefetch = (
            decode
            and head_dim == 128
            and q_heads_per_kv == 8
            and 0 < topk_idx.shape[-1] <= 32
            and topk_idx.shape[-1] % 4 == 0
            and num_tasks * triton.cdiv(topk_idx.shape[-1], 8) >= _PIPELINE_PANEL_TASK_THRESHOLD
        )
        kernel = _sparse_attention_prefetch3 if use_decode_prefetch else _sparse_attention_bulk
        if use_packed_kv:
            prepared_kv_cache = torch.empty_like(kv_cache)
            _pack_kv_nz[(min(kv_cache.shape[0] * num_kv_heads, 16383), 2, 2)](
                kv_cache,
                prepared_kv_cache,
                kv_cache.stride(0),
                kv_cache.stride(1),
                kv_cache.stride(2),
                DIM=head_dim,
                KVH=num_kv_heads,
                PHYS=kv_cache.shape[0],
            )
            kernel = _sparse_attention_bulk_nz
        if use_decode_prefetch:
            num_programs = 40
        elif num_tasks >= 1024:
            num_programs = 160
        else:
            num_programs = num_tasks
        kernel[(num_programs,)](
            q,
            prepared_kv_cache,
            topk_idx,
            block_table,
            cu,
            seq_lens,
            prefix,
            output,
            *q.stride(),
            *kv_cache.stride(),
            *topk_idx.stride(),
            *block_table.stride(),
            *output.stride(),
            GROUP=q_heads_per_kv,
            DIM=head_dim,
            TOPK=topk_idx.shape[-1],
            SCALE=sm_scale,
            DECODE=decode,
            QLEN=(max_query_len if decode else 0),
            HEADS=max(8, triton.next_power_of_2(q_heads_per_kv)),
            D=head_dim,
            KV_HEADS=num_kv_heads,
            BATCH=seq_lens.numel(),
            BATCH_TILE=triton.next_power_of_2(seq_lens.numel()),
            BLOCKS=block_table.shape[1],
            CACHE_PAGES=kv_cache.shape[0],
            PAGES=(4 if use_decode_prefetch else (8 if topk_idx.shape[-1] % 8 == 0 else 4)),
            TRIM_EARLY=trim_early,
            DENSE_PREFIX=use_dense_prefix,
            TOTAL=q.shape[0],
            enable_legacy_insert_load_store_for_mix_cv=True,
            multibuffer=False,
            num_stages=1,
        )
        return
    # Launch only real query/head pairs. Ragged requests must not create
    # early-return programs around the Cube/Vector matmul pipeline.
    _sparse_attention[(num_tasks,)](
        q,
        kv_cache,
        topk_idx,
        block_table,
        cu,
        seq_lens,
        prefix,
        output,
        *q.stride(),
        *kv_cache.stride(),
        *topk_idx.stride(),
        *block_table.stride(),
        *output.stride(),
        GROUP=q_heads_per_kv,
        DIM=head_dim,
        TOPK=topk_idx.shape[-1],
        SCALE=sm_scale,
        DECODE=decode,
        QLEN=max_query_len,
        HEADS=max(16, triton.next_power_of_2(q_heads_per_kv)),
        D=max(16, triton.next_power_of_2(head_dim)),
        KV_HEADS=num_kv_heads,
        BATCH=seq_lens.numel(),
        BATCH_TILE=triton.next_power_of_2(seq_lens.numel()),
    )


def minimax_m3_sparse_attn(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_query_len: int,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> None:
    """Run Prefill attention, decoding optional FP8 KV storage before BF16 compute."""
    q = to_bf16(q)
    kv_cache = prepare_kv_cache(kv_cache, k_scale, v_scale)
    original_output = output
    if output.dtype != torch.bfloat16:
        output = torch.empty_like(output, dtype=torch.bfloat16)
    _run_attention(
        q,
        kv_cache,
        topk_idx,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        max_query_len,
        num_kv_heads,
        sm_scale,
        output,
        False,
    )
    if output is not original_output:
        original_output.copy_(output)


def minimax_m3_sparse_attn_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,
    decode_query_len: int,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> None:
    """Run fixed-length Decode attention, preserving the supplied output dtype."""
    q = to_bf16(q)
    kv_cache = prepare_kv_cache(kv_cache, k_scale, v_scale)
    original_output = output
    if output.dtype != torch.bfloat16:
        output = torch.empty_like(output, dtype=torch.bfloat16)
    if decode_query_len <= 0 or q.shape[0] != seq_lens.numel() * decode_query_len:
        raise ValueError("Decode tokens must equal request count times decode_query_len")
    _run_attention(
        q,
        kv_cache,
        topk_idx,
        block_table,
        seq_lens,
        seq_lens,
        seq_lens,
        decode_query_len,
        num_kv_heads,
        sm_scale,
        output,
        True,
    )
    if output is not original_output:
        original_output.copy_(output)


# TLE raw page gathers. Source is formatted as standalone AscendC code.
def _make_page_copy():
    """Register sparse-page gather and ND-to-NZ conversion into Cube L1."""
    source = r"""
// Project-local copy-only raw primitive; ND2NZ invocation follows installed FlagTree.
#include <stdint.h>
template <typename T, int N> struct memref_t {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[N];
  int64_t strides[N];
};
extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_msa_gather_page_group(memref_t<__gm__ uint16_t, 2> *src,
                                   memref_t<__gm__ int32_t, 2> *indices,
                                   memref_t<__gm__ int32_t, 2> *table, int64_t pages,
                                   int64_t cols, int64_t page_stride,
                                   int64_t logical_blocks, int64_t length,
                                   int64_t position, int64_t start, int64_t topk,
                                   int64_t part, memref_t<__cbuf__ uint16_t, 4> *dst) {
  auto input = src->aligned + src->offset;
  auto ids = indices->aligned + indices->offset;
  auto mapping = table->aligned + table->offset;
  auto output = dst->aligned + dst->offset;
  int64_t nz_n = dst->strides[0] / dst->strides[2];
  int64_t fallback_block = 0;
  for (int64_t j = 0; j < topk; ++j) {
    int64_t block = ids[j * indices->strides[0]];
    if (block >= 0 && block < logical_blocks && block * 128 < length &&
        block * 128 <= position) {
      fallback_block = block;
      break;
    }
  }
  for (int64_t i = 0; i < pages; ++i) {
    int64_t block = ids[(start + i) * indices->strides[0]];
    if (!(block >= 0 && block < logical_blocks && block * 128 < length &&
          block * 128 <= position))
      block = fallback_block;
    int64_t page = mapping[block * table->strides[0]];
    int64_t valid = length - block * 128;
    if (valid > 128)
      valid = 128;
    copy_gm_to_cbuf_multi_nd2nz_b16(
        output + i * 128 * 16, input + page * page_stride + part * cols, 0, 1,
        static_cast<uint16_t>(valid), static_cast<uint16_t>(cols), 0,
        static_cast<uint16_t>(2 * cols), static_cast<uint16_t>(nz_n), 1, 1);
    // Repeat a valid row instead of reading NaN/uninitialized physical padding.
    for (int64_t j = valid; j < 128; ++j)
      copy_gm_to_cbuf_multi_nd2nz_b16(
          output + (i * 128 + j) * 16, input + page * page_stride + part * cols, 0, 1,
          1, static_cast<uint16_t>(cols), 0, 0, static_cast<uint16_t>(nz_n), 0, 1);
  }
}
"""
    digest = hashlib.sha256(source.encode()).hexdigest()
    directory = Path(os.environ.get("TRITON_CACHE_DIR", str(Path.home() / ".triton/cache"))) / "flagattn_msa"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("page_group_" + digest + ".cpp")
    if not path.exists():
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as f:
            f.write(source)
            temporary = Path(f.name)
        temporary.replace(path)

    @dialect(
        name="cann", file=path, extern_func_name="msa_gather_page_group", pipeline={"core": "cube", "pipe": "PIPE_MTE2"}
    )
    def page_copy(*args, **kwargs):
        pass

    return page_copy


_page_group_copy = _make_page_copy()


@triton.jit(do_not_specialize=["stride_indices_head", "CACHE_PAGES"])
def _sparse_attention_bulk(
    Q,
    KV,
    Indices,
    Table,
    Cu,
    Lengths,
    Prefix,
    O,
    stride_q_token: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_q_dim: tl.constexpr,
    stride_kv_page: tl.constexpr,
    stride_kv_head: tl.constexpr,
    stride_kv_token: tl.constexpr,
    stride_kv_dim: tl.constexpr,
    stride_indices_head,
    stride_indices_token: tl.constexpr,
    stride_indices_slot: tl.constexpr,
    stride_table_request: tl.constexpr,
    stride_table_block: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_out_dim: tl.constexpr,
    GROUP: tl.constexpr,
    DIM: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    DECODE: tl.constexpr,
    QLEN: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    KV_HEADS: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_TILE: tl.constexpr,
    BLOCKS: tl.constexpr,
    CACHE_PAGES,
    PAGES: tl.constexpr,
    TRIM_EARLY: tl.constexpr,
    DENSE_PREFIX: tl.constexpr,
    TOTAL: tl.constexpr,
):
    """Process four/eight selected pages per online-Softmax iteration."""
    for task in range(tl.program_id(0), TOTAL * KV_HEADS, tl.num_programs(0)):
        token = task // KV_HEADS
        head = task % KV_HEADS
        if DECODE:
            request = token // QLEN
            length = tl.load(Lengths + request)
            position = length - QLEN + token % QLEN
        else:
            requests = tl.arange(0, BATCH_TILE)
            ends = tl.load(Cu + requests + 1, requests < BATCH, 2147483647)
            request = tl.sum((token >= ends).to(tl.int32), 0)
            start = tl.load(Cu + request)
            length = tl.load(Lengths + request)
            position = tl.load(Prefix + request) + token - start
        if length > 0:
            skip = tl.full((), False, tl.int1)
            if DENSE_PREFIX:
                skip = _prefix_identity(
                    Indices,
                    head,
                    token,
                    position,
                    length,
                    stride_indices_head,
                    stride_indices_token,
                    stride_indices_slot,
                    TOPK,
                    TOTAL,
                )
            if not skip:
                heads = tl.arange(0, HEADS)
                dims = tl.arange(0, D)
                slots = tl.arange(0, PAGES)
                keys = tl.arange(0, 128)
                query = tl.load(
                    Q
                    + token * stride_q_token
                    + (head * GROUP + heads[:, None]) * stride_q_head
                    + dims[None, :] * stride_q_dim,
                    heads[:, None] < GROUP,
                    0,
                )
                source = tl.make_block_ptr(
                    KV + head * stride_kv_head,
                    (CACHE_PAGES * 128, 2 * DIM),
                    (stride_kv_token, stride_kv_dim),
                    (0, 0),
                    (PAGES * 128, 2 * D),
                    (1, 0),
                )
                table = tl.make_block_ptr(
                    Table + request * stride_table_request, (BLOCKS, 1), (stride_table_block, 1), (0, 0), (1, 1), (1, 0)
                )
                key_template = tl.zeros((PAGES * 128, D), tl.bfloat16)
                value_template = tl.zeros((PAGES * 128, D), tl.bfloat16)
                maximum = tl.full((HEADS,), -float("inf"), tl.float32)
                denominator = tl.zeros((HEADS,), tl.float32)
                accumulator = tl.zeros((HEADS, D), tl.float32)
                if TRIM_EARLY:
                    stop = tl.full((), TOPK, tl.int32)
                    if position < (TOPK - 1) * 128:
                        stop = tl.full((), 0, tl.int32)
                        # Small scalar metadata scan avoids a vector-produced loop bound.
                        for slot in tl.static_range(TOPK):
                            block = tl.load(
                                Indices
                                + head * stride_indices_head
                                + token * stride_indices_token
                                + slot * stride_indices_slot
                            )
                            selected = (
                                (block >= 0) & (block < BLOCKS) & (block * 128 <= position) & (block * 128 < length)
                            )
                            stop = tl.maximum(stop, tl.where(selected, slot + 1, 0))
                else:
                    stop = TOPK
                for start in range(0, stop, PAGES):
                    blocks = tl.load(
                        Indices
                        + head * stride_indices_head
                        + token * stride_indices_token
                        + (start + slots) * stride_indices_slot
                    )
                    valid = (blocks >= 0) & (blocks < BLOCKS) & (blocks * 128 <= position) & (blocks * 128 < length)
                    ids = tl.make_block_ptr(
                        Indices + head * stride_indices_head + token * stride_indices_token,
                        (TOPK, 1),
                        (stride_indices_slot, 1),
                        (0, 0),
                        (PAGES, 1),
                        (1, 0),
                    )
                    key = tle_raw.call(
                        _page_group_copy,
                        [
                            source,
                            ids,
                            table,
                            PAGES,
                            D,
                            stride_kv_page,
                            BLOCKS,
                            length.to(tl.int64),
                            position.to(tl.int64),
                            start.to(tl.int64),
                            TOPK,
                            0,
                            key_template,
                        ],
                        output_indices=[12],
                    )
                    scores = tl.dot(query, tl.trans(key)) * SCALE
                    visible = (
                        valid[:, None]
                        & (
                            (blocks[:, None] * 128 + keys[None, :] <= position)
                            & (blocks[:, None] * 128 + keys[None, :] < length)
                        )
                    ).reshape((PAGES * 128,))
                    scores = tl.where(visible[None, :], scores, -float("inf"))
                    next_maximum = tl.maximum(maximum, tl.max(scores, 1))
                    safe_maximum = tl.where(next_maximum > -float("inf"), next_maximum, 0)
                    weights = tl.exp(scores - safe_maximum[:, None])
                    rescale = tl.exp(maximum - safe_maximum)
                    value = tle_raw.call(
                        _page_group_copy,
                        [
                            source,
                            ids,
                            table,
                            PAGES,
                            D,
                            stride_kv_page,
                            BLOCKS,
                            length.to(tl.int64),
                            position.to(tl.int64),
                            start.to(tl.int64),
                            TOPK,
                            1,
                            value_template,
                        ],
                        output_indices=[12],
                    )
                    accumulator = accumulator * rescale[:, None] + tl.dot(weights.to(tl.bfloat16), value)
                    denominator = denominator * rescale + tl.sum(weights, 1)
                    maximum = next_maximum
                result = tl.where(
                    denominator[:, None] > 0, accumulator / tl.where(denominator > 0, denominator, 1)[:, None], 0
                )
                tl.store(
                    O
                    + token * stride_out_token
                    + (head * GROUP + heads[:, None]) * stride_out_head
                    + dims[None, :] * stride_out_dim,
                    result,
                    heads[:, None] < GROUP,
                )
        else:
            heads = tl.arange(0, HEADS)
            dims = tl.arange(0, D)
            tl.store(
                O
                + token * stride_out_token
                + (head * GROUP + heads[:, None]) * stride_out_head
                + dims[None, :] * stride_out_dim,
                tl.full((HEADS, D), 0, tl.float32),
                heads[:, None] < GROUP,
            )


# Dense causal prefixes: four queries share their KV pages.
@triton.jit
def _prefix_identity(
    Indices,
    head,
    token,
    position,
    length,
    stride_indices_head,
    stride_indices_token: tl.constexpr,
    stride_indices_slot: tl.constexpr,
    TOPK: tl.constexpr,
    TOTAL: tl.constexpr,
):
    """Check that selection is the complete ordered causal prefix."""
    identity = tl.full((), False, tl.int1)
    if (token < TOTAL) & (position >= 0) & (position < length) & (position < TOPK * 128):
        visible = (position + 128) // 128
        slot = tl.arange(0, TOPK)
        actual = tl.load(
            Indices + head * stride_indices_head + token * stride_indices_token + slot * stride_indices_slot
        )
        expected = tl.where(slot < visible, slot, -1)
        identity = tl.sum((actual == expected).to(tl.int32), 0) == TOPK
    return identity


@triton.jit(do_not_specialize=["stride_indices_head", "CACHE_PAGES"])
def _dense_prefix_attention(
    Q,
    KV,
    Indices,
    Table,
    Cu,
    Lengths,
    Prefix,
    O,
    stride_q_token: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_q_dim: tl.constexpr,
    stride_kv_page: tl.constexpr,
    stride_kv_head: tl.constexpr,
    stride_kv_token: tl.constexpr,
    stride_kv_dim: tl.constexpr,
    stride_indices_head,
    stride_indices_token: tl.constexpr,
    stride_indices_slot: tl.constexpr,
    stride_table_request: tl.constexpr,
    stride_table_block: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_out_dim: tl.constexpr,
    TOTAL: tl.constexpr,
    TOPK: tl.constexpr,
    DIM: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCKS: tl.constexpr,
    CACHE_PAGES,
):
    """Share a KV panel across four queries and their eight GQA heads."""
    first = tl.program_id(0) * 4
    length = tl.load(Lengths)
    base = tl.load(Prefix) - tl.load(Cu)
    a = _prefix_identity(
        Indices,
        0,
        first,
        base + first,
        length,
        stride_indices_head,
        stride_indices_token,
        stride_indices_slot,
        TOPK,
        TOTAL,
    )
    b = _prefix_identity(
        Indices,
        0,
        first + 1,
        base + first + 1,
        length,
        stride_indices_head,
        stride_indices_token,
        stride_indices_slot,
        TOPK,
        TOTAL,
    )
    c = _prefix_identity(
        Indices,
        0,
        first + 2,
        base + first + 2,
        length,
        stride_indices_head,
        stride_indices_token,
        stride_indices_slot,
        TOPK,
        TOTAL,
    )
    d = _prefix_identity(
        Indices,
        0,
        first + 3,
        base + first + 3,
        length,
        stride_indices_head,
        stride_indices_token,
        stride_indices_slot,
        TOPK,
        TOTAL,
    )
    if a | b | c | d:
        last = tl.where(d, 3, tl.where(c, 2, tl.where(b, 1, 0)))
        last_position = base + first + last
        row = tl.arange(0, 32)
        query_lane = row // 8
        active = ((query_lane == 0) & a) | ((query_lane == 1) & b) | ((query_lane == 2) & c) | ((query_lane == 3) & d)
        tokens = first + query_lane
        keys = tl.arange(0, 128)
        positions = base + tokens
        query_source = tl.make_block_ptr(
            Q, (TOTAL * 8, DIM), (stride_q_head, stride_q_dim), (first * 8, 0), (32, DIM), (1, 0)
        )
        query = tl.load(query_source, boundary_check=(0,), padding_option="zero")
        source = tl.make_block_ptr(
            KV, (CACHE_PAGES * 128, 2 * DIM), (stride_kv_token, stride_kv_dim), (0, 0), (128, 2 * DIM), (1, 0)
        )
        table = tl.make_block_ptr(Table, (BLOCKS, 1), (stride_table_block, 1), (0, 0), (1, 1), (1, 0))
        ids = tl.make_block_ptr(
            Indices + (first + last) * stride_indices_token, (TOPK, 1), (stride_indices_slot, 1), (0, 0), (1, 1), (1, 0)
        )
        key_template = tl.zeros((128, DIM), tl.bfloat16)
        value_template = tl.zeros((128, DIM), tl.bfloat16)
        maximum = tl.full((32,), -float("inf"), tl.float32)
        denominator = tl.zeros((32,), tl.float32)
        accumulator = tl.zeros((32, DIM), tl.float32)
        pages = (last_position + 128) // 128
        for page in range(pages):
            key = tle_raw.call(
                _page_group_copy,
                [
                    source,
                    ids,
                    table,
                    1,
                    DIM,
                    stride_kv_page,
                    BLOCKS,
                    length.to(tl.int64),
                    last_position.to(tl.int64),
                    page.to(tl.int64),
                    TOPK,
                    0,
                    key_template,
                ],
                output_indices=[12],
            )
            scores = tl.dot(query, tl.trans(key)) * SCALE
            visible = (
                (page * 128 + keys[None, :] <= positions[:, None])
                & (page * 128 + keys[None, :] < length)
                & active[:, None]
            )
            scores = tl.where(visible, scores, -float("inf"))
            next_maximum = tl.maximum(maximum, tl.max(scores, 1))
            safe = tl.where(next_maximum > -float("inf"), next_maximum, 0)
            weights = tl.exp(scores - safe[:, None])
            rescale = tl.exp(maximum - safe)
            value = tle_raw.call(
                _page_group_copy,
                [
                    source,
                    ids,
                    table,
                    1,
                    DIM,
                    stride_kv_page,
                    BLOCKS,
                    length.to(tl.int64),
                    last_position.to(tl.int64),
                    page.to(tl.int64),
                    TOPK,
                    1,
                    value_template,
                ],
                output_indices=[12],
            )
            accumulator = accumulator * rescale[:, None] + tl.dot(weights.to(tl.bfloat16), value)
            denominator = denominator * rescale + tl.sum(weights, 1)
            maximum = next_maximum
        output = accumulator / tl.where(denominator > 0, denominator, 1)[:, None]
        lane = tl.arange(0, 32 * DIM)
        qlane = lane // (8 * DIM)
        active_flat = ((qlane == 0) & a) | ((qlane == 1) & b) | ((qlane == 2) & c) | ((qlane == 3) & d)
        tl.store(O + first * 8 * DIM + lane, output.reshape((32 * DIM,)), active_flat)


# Prefill KV prepacking and the matching NZ reader.
@triton.jit
def _pack_kv_nz(
    KV,
    Packed,
    stride_kv_page: tl.constexpr,
    stride_kv_head: tl.constexpr,
    stride_kv_token: tl.constexpr,
    DIM: tl.constexpr,
    KVH: tl.constexpr,
    PHYS: tl.constexpr,
):
    """Prepack the KV cache as per-part NZ blocks for reuse across Prefill queries."""
    for task in range(tl.program_id(0), PHYS * KVH, tl.num_programs(0)):
        page = task // KVH
        head = task % KVH
        part = tl.program_id(1)
        # One 64-row panel, in final NZ order: [D/16, 64, 16].
        lane = tl.arange(0, 64 * DIM)
        dc = lane // (64 * 16)
        row = (lane // 16) % 64 + tl.program_id(2) * 64
        col = dc * 16 + lane % 16
        src = KV + page * stride_kv_page + head * stride_kv_head + row * stride_kv_token + part * DIM + col
        value = tl.load(src)
        dst = (
            Packed
            + page * stride_kv_page
            + head * stride_kv_head
            + part * 128 * DIM
            + dc * 128 * 16
            + row * 16
            + lane % 16
        )
        tl.store(dst, value)


def _make_nz_page_copy():
    """Register the L1 gather for an already NZ-packed KV cache."""
    source = r"""
#include <stdint.h>
template <typename T, int N> struct memref_t {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[N];
  int64_t strides[N];
};
extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_msa_gather_nz_page_group(
    memref_t<__gm__ uint16_t, 2> *src, memref_t<__gm__ int32_t, 2> *indices,
    memref_t<__gm__ int32_t, 2> *table, int64_t pages, int64_t cols,
    int64_t page_stride, int64_t logical_blocks, int64_t length, int64_t position,
    int64_t start, int64_t topk, int64_t part, memref_t<__cbuf__ uint16_t, 4> *dst) {
  auto input = src->aligned + src->offset;
  auto ids = indices->aligned + indices->offset;
  auto mapping = table->aligned + table->offset;
  auto output = dst->aligned + dst->offset;
  int64_t fallback_block = 0;
  for (int64_t j = 0; j < topk; ++j) {
    int64_t block = ids[j * indices->strides[0]];
    if (block >= 0 && block < logical_blocks && block * 128 < length &&
        block * 128 <= position) {
      fallback_block = block;
      break;
    }
  }
  for (int64_t i = 0; i < pages; ++i) {
    int64_t block = ids[(start + i) * indices->strides[0]];
    if (!(block >= 0 && block < logical_blocks && block * 128 < length &&
          block * 128 <= position))
      block = fallback_block;
    int64_t page = mapping[block * table->strides[0]];
    int64_t valid = length - block * 128;
    if (valid > 128)
      valid = 128;
    auto srcPage = input + page * page_stride + part * 128 * cols;
    if (valid == 128) {
      copy_gm_to_cbuf(output + i * 128 * 16, srcPage, 0, cols / 16, 128, 0,
                      (pages - 1) * 128, 0);
    } else {
      for (int64_t dc = 0; dc < cols / 16; ++dc) {
        auto target = output + (dc * pages * 128 + i * 128) * 16;
        auto origin = srcPage + dc * 128 * 16;
        copy_gm_to_cbuf(target, origin, 0, 1, valid, 0, 0, 0);
        for (int64_t row = valid; row < 128; ++row)
          copy_gm_to_cbuf(target + row * 16, origin, 0, 1, 1, 0, 0, 0);
      }
    }
  }
}
"""
    digest = hashlib.sha256(source.encode()).hexdigest()
    directory = Path(os.environ.get("TRITON_CACHE_DIR", str(Path.home() / ".triton/cache"))) / "flagattn_msa"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("nz_page_" + digest + ".cpp")
    if not path.exists():
        path.write_text(source)

    @dialect(
        name="cann",
        file=str(path),
        extern_func_name="msa_gather_nz_page_group",
        pipeline={"core": "cube", "pipe": "PIPE_MTE2"},
    )
    def copy(*args):
        pass

    return copy


_page_group_copy_nz = _make_nz_page_copy()


@triton.jit(do_not_specialize=["stride_indices_head", "CACHE_PAGES"])
def _sparse_attention_bulk_nz(
    Q,
    KV,
    Indices,
    Table,
    Cu,
    Lengths,
    Prefix,
    O,
    stride_q_token: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_q_dim: tl.constexpr,
    stride_kv_page: tl.constexpr,
    stride_kv_head: tl.constexpr,
    stride_kv_token: tl.constexpr,
    stride_kv_dim: tl.constexpr,
    stride_indices_head,
    stride_indices_token: tl.constexpr,
    stride_indices_slot: tl.constexpr,
    stride_table_request: tl.constexpr,
    stride_table_block: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_out_dim: tl.constexpr,
    GROUP: tl.constexpr,
    DIM: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    DECODE: tl.constexpr,
    QLEN: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    KV_HEADS: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_TILE: tl.constexpr,
    BLOCKS: tl.constexpr,
    CACHE_PAGES,
    PAGES: tl.constexpr,
    TRIM_EARLY: tl.constexpr,
    DENSE_PREFIX: tl.constexpr,
    TOTAL: tl.constexpr,
):
    """Compute bulk attention while reusing the prepacked NZ cache."""
    for task in range(tl.program_id(0), TOTAL * KV_HEADS, tl.num_programs(0)):
        token = task // KV_HEADS
        head = task % KV_HEADS
        if DECODE:
            request = token // QLEN
            length = tl.load(Lengths + request)
            position = length - QLEN + token % QLEN
        else:
            requests = tl.arange(0, BATCH_TILE)
            ends = tl.load(Cu + requests + 1, requests < BATCH, 2147483647)
            request = tl.sum((token >= ends).to(tl.int32), 0)
            start = tl.load(Cu + request)
            length = tl.load(Lengths + request)
            position = tl.load(Prefix + request) + token - start
        if length > 0:
            skip = tl.full((), False, tl.int1)
            if DENSE_PREFIX:
                skip = _prefix_identity(
                    Indices,
                    head,
                    token,
                    position,
                    length,
                    stride_indices_head,
                    stride_indices_token,
                    stride_indices_slot,
                    TOPK,
                    TOTAL,
                )
            if not skip:
                heads = tl.arange(0, HEADS)
                dims = tl.arange(0, D)
                slots = tl.arange(0, PAGES)
                keys = tl.arange(0, 128)
                query = tl.load(
                    Q
                    + token * stride_q_token
                    + (head * GROUP + heads[:, None]) * stride_q_head
                    + dims[None, :] * stride_q_dim,
                    heads[:, None] < GROUP,
                    0,
                )
                source = tl.make_block_ptr(
                    KV + head * stride_kv_head,
                    (CACHE_PAGES * 128, 2 * DIM),
                    (stride_kv_token, stride_kv_dim),
                    (0, 0),
                    (PAGES * 128, 2 * D),
                    (1, 0),
                )
                table = tl.make_block_ptr(
                    Table + request * stride_table_request, (BLOCKS, 1), (stride_table_block, 1), (0, 0), (1, 1), (1, 0)
                )
                key_template = tl.zeros((PAGES * 128, D), tl.bfloat16)
                value_template = tl.zeros((PAGES * 128, D), tl.bfloat16)
                maximum = tl.full((HEADS,), -float("inf"), tl.float32)
                denominator = tl.zeros((HEADS,), tl.float32)
                accumulator = tl.zeros((HEADS, D), tl.float32)
                if TRIM_EARLY:
                    stop = tl.full((), TOPK, tl.int32)
                    if position < (TOPK - 1) * 128:
                        stop = tl.full((), 0, tl.int32)
                        # Small scalar metadata scan avoids a vector-produced loop bound.
                        for slot in tl.static_range(TOPK):
                            block = tl.load(
                                Indices
                                + head * stride_indices_head
                                + token * stride_indices_token
                                + slot * stride_indices_slot
                            )
                            selected = (
                                (block >= 0) & (block < BLOCKS) & (block * 128 <= position) & (block * 128 < length)
                            )
                            stop = tl.maximum(stop, tl.where(selected, slot + 1, 0))
                else:
                    stop = TOPK
                for start in range(0, stop, PAGES):
                    blocks = tl.load(
                        Indices
                        + head * stride_indices_head
                        + token * stride_indices_token
                        + (start + slots) * stride_indices_slot
                    )
                    valid = (blocks >= 0) & (blocks < BLOCKS) & (blocks * 128 <= position) & (blocks * 128 < length)
                    ids = tl.make_block_ptr(
                        Indices + head * stride_indices_head + token * stride_indices_token,
                        (TOPK, 1),
                        (stride_indices_slot, 1),
                        (0, 0),
                        (PAGES, 1),
                        (1, 0),
                    )
                    key = tle_raw.call(
                        _page_group_copy_nz,
                        [
                            source,
                            ids,
                            table,
                            PAGES,
                            D,
                            stride_kv_page,
                            BLOCKS,
                            length.to(tl.int64),
                            position.to(tl.int64),
                            start.to(tl.int64),
                            TOPK,
                            0,
                            key_template,
                        ],
                        output_indices=[12],
                    )
                    scores = tl.dot(query, tl.trans(key)) * SCALE
                    visible = (
                        valid[:, None]
                        & (
                            (blocks[:, None] * 128 + keys[None, :] <= position)
                            & (blocks[:, None] * 128 + keys[None, :] < length)
                        )
                    ).reshape((PAGES * 128,))
                    scores = tl.where(visible[None, :], scores, -float("inf"))
                    next_maximum = tl.maximum(maximum, tl.max(scores, 1))
                    safe_maximum = tl.where(next_maximum > -float("inf"), next_maximum, 0)
                    weights = tl.exp(scores - safe_maximum[:, None])
                    rescale = tl.exp(maximum - safe_maximum)
                    value = tle_raw.call(
                        _page_group_copy_nz,
                        [
                            source,
                            ids,
                            table,
                            PAGES,
                            D,
                            stride_kv_page,
                            BLOCKS,
                            length.to(tl.int64),
                            position.to(tl.int64),
                            start.to(tl.int64),
                            TOPK,
                            1,
                            value_template,
                        ],
                        output_indices=[12],
                    )
                    accumulator = accumulator * rescale[:, None] + tl.dot(weights.to(tl.bfloat16), value)
                    denominator = denominator * rescale + tl.sum(weights, 1)
                    maximum = next_maximum
                result = tl.where(
                    denominator[:, None] > 0, accumulator / tl.where(denominator > 0, denominator, 1)[:, None], 0
                )
                tl.store(
                    O
                    + token * stride_out_token
                    + (head * GROUP + heads[:, None]) * stride_out_head
                    + dims[None, :] * stride_out_dim,
                    result,
                    heads[:, None] < GROUP,
                )
        else:
            heads = tl.arange(0, HEADS)
            dims = tl.arange(0, D)
            tl.store(
                O
                + token * stride_out_token
                + (head * GROUP + heads[:, None]) * stride_out_head
                + dims[None, :] * stride_out_dim,
                tl.full((HEADS, D), 0, tl.float32),
                heads[:, None] < GROUP,
            )


# Explicit Prefill Cube/Vector pipeline and its metadata.
@triton.jit
def _pipeline_query_meta(
    Cu,
    Prefix,
    Lengths,
    Meta,
    TOTAL: tl.constexpr,
    BATCH: tl.constexpr,
    BT: tl.constexpr,
    DECODE: tl.constexpr,
    QLEN: tl.constexpr,
):
    """Prepare request ids, sequence lengths and causal positions for the CV kernel."""
    t = tl.program_id(0) * 128 + tl.arange(0, 128)
    if DECODE:
        req = t // QLEN
        length = tl.load(Lengths + req, t < TOTAL, 0)
        pos = length - QLEN + t % QLEN
    else:
        r = tl.arange(0, BT)
        ends = tl.load(Cu + r + 1, r < BATCH, 2147483647)
        req = tl.sum((t[:, None] >= ends[None, :]).to(tl.int32), 1)
        length = tl.load(Lengths + req, t < TOTAL, 0)
        pos = tl.load(Prefix + req, t < TOTAL, 0) + t - tl.load(Cu + req, t < TOTAL, 0)
    tl.store(Meta + t, req, t < TOTAL)
    tl.store(Meta + TOTAL + t, length, t < TOTAL)
    tl.store(Meta + 2 * TOTAL + t, pos, t < TOTAL)


@triton.jit
def _msa_manual_cv(
    Q,
    KV,
    Indices,
    Table,
    Meta,
    O,
    Swork,
    Pwork,
    PVwork,
    stride_q_token: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_q_dim: tl.constexpr,
    stride_kv_page: tl.constexpr,
    stride_kv_head: tl.constexpr,
    stride_kv_token: tl.constexpr,
    stride_kv_dim: tl.constexpr,
    stride_indices_head: tl.constexpr,
    stride_indices_token: tl.constexpr,
    stride_indices_slot: tl.constexpr,
    stride_table_request: tl.constexpr,
    stride_table_block: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_out_dim: tl.constexpr,
    TOTAL: tl.constexpr,
    BLOCKS: tl.constexpr,
    CACHE_PAGES: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    PAGES: tl.constexpr,
    N: tl.constexpr,
    RING: tl.constexpr,
    CORES: tl.constexpr,
):
    """Pipeline Cube QK/PV with Vector Softmax/accumulation through two GM slots."""
    cid = tl.program_id(0)
    panels: tl.constexpr = TOPK // PAGES
    owned = tl.cdiv(tl.maximum(TOTAL - cid, 0), CORES)
    tasks = owned * panels
    heads = tl.arange(0, 8)
    dims = tl.arange(0, 128)
    slots = tl.arange(0, PAGES)
    maximum = tl.full((8,), -float("inf"), tl.float32)
    den = tl.zeros((8,), tl.float32)
    accum = tl.zeros((8, 128), tl.float32)
    previous_rescale = tl.zeros((8,), tl.float32)
    previous_den = tl.zeros((8,), tl.float32)
    with tle.scope(core_mode="cube"):
        for r in tl.static_range(RING):
            sync_block_set("cube", "vector", RING + r, PIPE.PIPE_MTE2, PIPE.PIPE_MTE3)
    with tle.scope(core_mode="vector"):
        for r in tl.static_range(RING):
            sync_block_set("vector", "cube", r, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
            sync_block_set("vector", "cube", 2 * RING + r, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
    for tick in range(tasks + 1):
        token = cid + (tick // panels) * CORES
        panel = tick % panels
        ring = tick % RING
        prev = tick - 1
        ptoken = cid + (prev // panels) * CORES
        ppanel = prev % panels
        pring = prev % RING
        with tle.scope(core_mode="cube"):
            if tick < tasks:
                request = tl.load(Meta + token)
                length = tl.load(Meta + TOTAL + token)
                position = tl.load(Meta + 2 * TOTAL + token)
                sync_block_wait("vector", "cube", ring, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
                q = tl.load(Q + token * stride_q_token + heads[:, None] * stride_q_head + dims[None, :] * stride_q_dim)
                src = tl.make_block_ptr(
                    KV, (CACHE_PAGES * 128, 256), (stride_kv_token, stride_kv_dim), (0, 0), (N, 256), (1, 0)
                )
                table = tl.make_block_ptr(
                    Table + request * stride_table_request, (BLOCKS, 1), (stride_table_block, 1), (0, 0), (1, 1), (1, 0)
                )
                ids = tl.make_block_ptr(
                    Indices + token * stride_indices_token,
                    (TOPK, 1),
                    (stride_indices_slot, 1),
                    (0, 0),
                    (PAGES, 1),
                    (1, 0),
                )
                kt = tl.zeros((N, 128), tl.bfloat16)
                key = tle_raw.call(
                    _page_group_copy_nz,
                    [
                        src,
                        ids,
                        table,
                        PAGES,
                        128,
                        stride_kv_page,
                        BLOCKS,
                        length.to(tl.int64),
                        position.to(tl.int64),
                        (panel * PAGES).to(tl.int64),
                        TOPK,
                        0,
                        kt,
                    ],
                    output_indices=[12],
                )
                score = tl.dot(q, tl.trans(key))
                sb = tl.make_block_ptr(Swork + (cid * RING + ring) * 8 * N, (8, N), (N, 1), (0, 0), (8, N), (1, 0))
                tl.store(sb, score)
                sync_block_set("cube", "vector", ring, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            if tick > 0:
                request = tl.load(Meta + ptoken)
                length = tl.load(Meta + TOTAL + ptoken)
                position = tl.load(Meta + 2 * TOTAL + ptoken)
                sync_block_wait("vector", "cube", RING + pring, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                sync_block_wait("vector", "cube", 2 * RING + pring, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
                pb = tl.make_block_ptr(Pwork + (cid * RING + pring) * 8 * N, (8, N), (N, 1), (0, 0), (8, N), (1, 0))
                p = tl.load(pb)
                src = tl.make_block_ptr(
                    KV, (CACHE_PAGES * 128, 256), (stride_kv_token, stride_kv_dim), (0, 0), (N, 256), (1, 0)
                )
                table = tl.make_block_ptr(
                    Table + request * stride_table_request, (BLOCKS, 1), (stride_table_block, 1), (0, 0), (1, 1), (1, 0)
                )
                ids = tl.make_block_ptr(
                    Indices + ptoken * stride_indices_token,
                    (TOPK, 1),
                    (stride_indices_slot, 1),
                    (0, 0),
                    (PAGES, 1),
                    (1, 0),
                )
                vt = tl.zeros((N, 128), tl.bfloat16)
                value = tle_raw.call(
                    _page_group_copy_nz,
                    [
                        src,
                        ids,
                        table,
                        PAGES,
                        128,
                        stride_kv_page,
                        BLOCKS,
                        length.to(tl.int64),
                        position.to(tl.int64),
                        (ppanel * PAGES).to(tl.int64),
                        TOPK,
                        1,
                        vt,
                    ],
                    output_indices=[12],
                )
                pv = tl.dot(p, value)
                dst = tl.make_block_ptr(
                    PVwork + (cid * RING + pring) * 8 * 128, (8, 128), (128, 1), (0, 0), (8, 128), (1, 0)
                )
                tl.store(dst, pv)
                sync_block_set("cube", "vector", RING + pring, PIPE.PIPE_MTE2, PIPE.PIPE_MTE3)
                sync_block_set("cube", "vector", 2 * RING + pring, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
        current_rescale = tl.zeros((8,), tl.float32)
        current_den = tl.zeros((8,), tl.float32)
        with tle.scope(core_mode="vector"):
            if tick < tasks:
                length = tl.load(Meta + TOTAL + token)
                position = tl.load(Meta + 2 * TOTAL + token)
                sync_block_wait("cube", "vector", ring, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                sync_block_wait("cube", "vector", RING + ring, PIPE.PIPE_MTE2, PIPE.PIPE_MTE3)
                sb = tl.make_block_ptr(Swork + (cid * RING + ring) * 8 * N, (8, N), (N, 1), (0, 0), (8, N), (1, 0))
                score = tl.load(sb) * SCALE
                block = tl.load(Indices + token * stride_indices_token + (panel * PAGES + slots) * stride_indices_slot)
                logical = (block[:, None] * 128 + tl.arange(0, 128)[None, :]).reshape((N,))
                visible = (
                    tl.broadcast_to(((block >= 0) & (block < BLOCKS))[:, None], (PAGES, 128)).reshape((N,))
                    & (logical <= position)
                    & (logical < length)
                )
                score = tl.where(visible[None, :], score, -float("inf"))
                if panel == 0:
                    maximum = tl.full((8,), -float("inf"), tl.float32)
                    den = tl.zeros((8,), tl.float32)
                panelmax = tl.max(score, 1)
                nextmax = tl.where(maximum > panelmax, maximum, panelmax)
                safe = tl.where(nextmax > -float("inf"), nextmax, 0)
                weights = tl.exp(score - safe[:, None])
                rescale = tl.exp(maximum - safe)
                den = den * rescale + tl.sum(weights, 1)
                maximum = nextmax
                current_rescale = rescale
                current_den = den
                pb = tl.make_block_ptr(Pwork + (cid * RING + ring) * 8 * N, (8, N), (N, 1), (0, 0), (8, N), (1, 0))
                tl.store(pb, weights.to(tl.bfloat16))
                sync_block_set("vector", "cube", ring, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
                sync_block_set("vector", "cube", RING + ring, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            if tick > 0:
                sync_block_wait("cube", "vector", 2 * RING + pring, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                pvptr = tl.make_block_ptr(
                    PVwork + (cid * RING + pring) * 8 * 128, (8, 128), (128, 1), (0, 0), (8, 128), (1, 0)
                )
                pv = tl.load(pvptr)
                if ppanel == 0:
                    accum = tl.zeros((8, 128), tl.float32)
                accum = accum * previous_rescale[:, None] + pv
                if ppanel == panels - 1:
                    result = accum / tl.where(previous_den > 0, previous_den, 1)[:, None]
                    tl.store(
                        O
                        + ptoken * stride_out_token
                        + heads[:, None] * stride_out_head
                        + dims[None, :] * stride_out_dim,
                        result,
                    )
                sync_block_set("vector", "cube", 2 * RING + pring, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
        previous_rescale = current_rescale
        previous_den = current_den
    with tle.scope(core_mode="cube"):
        for r in tl.static_range(RING):
            sync_block_wait("vector", "cube", r, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
            sync_block_wait("vector", "cube", 2 * RING + r, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
    with tle.scope(core_mode="vector"):
        for r in tl.static_range(RING):
            sync_block_wait("cube", "vector", RING + r, PIPE.PIPE_MTE2, PIPE.PIPE_MTE3)


# Top-level dispatch: choose manual Prefill CV or the paged paths.
def _run_attention(
    q, kv_cache, topk_idx, block_table, cu, seq_lens, prefix, max_query_len, num_kv_heads, sm_scale, output, decode
):
    """Select the large-Prefill Cube/Vector pipeline before the paged dispatcher."""
    if (
        not decode
        and q.shape[0] * num_kv_heads * triton.cdiv(topk_idx.shape[-1], 8) >= _PIPELINE_PANEL_TASK_THRESHOLD
        and q.dtype == torch.bfloat16
        and kv_cache.dtype == torch.bfloat16
        and num_kv_heads == 1
        and q.shape[1:] == (8, 128)
        and q.is_contiguous()
        and output.shape == q.shape
        and output.dtype == q.dtype
        and kv_cache.shape[1:] == (1, 128, 256)
        and kv_cache.is_contiguous()
        and topk_idx.dtype == torch.int32
        and block_table.dtype == torch.int32
        and topk_idx.shape[-1] > 0
        and topk_idx.shape[-1] % 8 == 0
    ):
        num_query_tokens = q.shape[0]
        if num_query_tokens == 0:
            return
        query_metadata = torch.empty((3, num_query_tokens), device=q.device, dtype=torch.int32)
        _pipeline_query_meta[(triton.cdiv(num_query_tokens, 128),)](
            cu,
            prefix,
            seq_lens,
            query_metadata,
            TOTAL=num_query_tokens,
            BATCH=seq_lens.numel(),
            BT=triton.next_power_of_2(seq_lens.numel()),
            DECODE=decode,
            QLEN=max_query_len,
        )
        packed_kv_cache = torch.empty_like(kv_cache)
        _pack_kv_nz[(min(kv_cache.shape[0], 16383), 2, 2)](
            kv_cache,
            packed_kv_cache,
            kv_cache.stride(0),
            kv_cache.stride(1),
            kv_cache.stride(2),
            DIM=128,
            KVH=1,
            PHYS=kv_cache.shape[0],
        )
        num_programs = 20
        ring_slots = 2
        pages_per_panel = 8
        tokens_per_panel = pages_per_panel * 128
        score_workspace = torch.empty(
            (num_programs, ring_slots, 8, tokens_per_panel), device=q.device, dtype=torch.float32
        )
        weights_workspace = torch.empty(
            (num_programs, ring_slots, 8, tokens_per_panel), device=q.device, dtype=torch.bfloat16
        )
        pv_workspace = torch.empty((num_programs, ring_slots, 8, 128), device=q.device, dtype=torch.float32)
        return _launch_manual_cv(
            (num_programs,),
            q,
            packed_kv_cache,
            topk_idx,
            block_table,
            query_metadata,
            output,
            score_workspace,
            weights_workspace,
            pv_workspace,
            *q.stride(),
            *kv_cache.stride(),
            *topk_idx.stride(),
            *block_table.stride(),
            *output.stride(),
            TOTAL=num_query_tokens,
            BLOCKS=block_table.shape[1],
            CACHE_PAGES=kv_cache.shape[0],
            TOPK=topk_idx.shape[-1],
            SCALE=sm_scale,
            PAGES=pages_per_panel,
            N=tokens_per_panel,
            RING=ring_slots,
            CORES=num_programs,
            multibuffer=False,
            num_stages=1,
            disable_auto_inject_block_sync=True,
            use_bytecode=False,
            disable_auto_cv_work_space_manage=True,
            unit_flag=False,
            enable_auto_bind_sub_block=True,
            enable_hivm_auto_cv_balance=False,
            limit_auto_multi_buffer_only_for_local_buffer=False,
        )
    return _run_paged_attention(
        q, kv_cache, topk_idx, block_table, cu, seq_lens, prefix, max_query_len, num_kv_heads, sm_scale, output, decode
    )


# Toolchain compatibility for the manually scheduled Cube/Vector kernel.
# In the verified environment, FlagTree emitted MLIR from the LLVM 22 development
# line, while CANN 9.2.1 bishengir-opt reported LLVM 19.1.7. The upstream syntax
# includes `: memref<...> to tensor<...>`; the downstream parser rejects the trailing
# `to tensor<...>` with "custom op 'to' is unknown". LLVM 19 infers the tensor type
# from the memref instead. Adapt only this kernel's matching ToTensor statements.
# This is a temporary textual-IR compatibility workaround, not a change to MSA
# arithmetic. Remove it after validating a toolchain that accepts the emitted IR.
def _launch_manual_cv(grid, *args, **kwargs):
    """Translate the CANN ToTensor IR grammar while holding the shared compile lock."""
    from triton.backends.ascend import compiler as backend_compiler

    # Index and Attention share this lock because the parser hook is process-wide.
    # The parser is invoked during compilation; cached launches do not rewrite IR.
    with _msa_compile_lock:
        original = backend_compiler._parse_linalg_metadata

        def compatible_parse(linalg, metadata):
            text, meta = original(linalg, metadata)
            if "_msa_manual_cv" in text:
                # Keep group 1 (the operation through memref<...>), dropping only
                # the explicit result type. Operands and operation attributes stay intact.
                text = re.sub(r"(bufferization\.to_tensor[^\n]*: memref<[^\n]+>) to tensor<[^\n>]+>", r"\1", text)
            return text, meta

        backend_compiler._parse_linalg_metadata = compatible_parse
        try:
            return _msa_manual_cv[grid](*args, **kwargs)
        finally:
            # Restore the parser on success or failure; installed files are untouched.
            backend_compiler._parse_linalg_metadata = original


# Decode software prefetch: four pages per panel, 40 persistent programs.
@triton.jit(do_not_specialize=["stride_indices_head", "CACHE_PAGES"])
def _sparse_attention_prefetch3(
    Q,
    KV,
    Indices,
    Table,
    Cu,
    Lengths,
    Prefix,
    O,
    stride_q_token: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_q_dim: tl.constexpr,
    stride_kv_page: tl.constexpr,
    stride_kv_head: tl.constexpr,
    stride_kv_token: tl.constexpr,
    stride_kv_dim: tl.constexpr,
    stride_indices_head,
    stride_indices_token: tl.constexpr,
    stride_indices_slot: tl.constexpr,
    stride_table_request: tl.constexpr,
    stride_table_block: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_out_dim: tl.constexpr,
    GROUP: tl.constexpr,
    DIM: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    DECODE: tl.constexpr,
    QLEN: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    KV_HEADS: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_TILE: tl.constexpr,
    BLOCKS: tl.constexpr,
    CACHE_PAGES,
    PAGES: tl.constexpr,
    TRIM_EARLY: tl.constexpr,
    DENSE_PREFIX: tl.constexpr,
    TOTAL: tl.constexpr,
):
    """Prefetch four-page K/V panels for Decode with persistent programs."""
    for task in range(tl.program_id(0), TOTAL * KV_HEADS, tl.num_programs(0)):
        token = task // KV_HEADS
        head = task % KV_HEADS
        if DECODE:
            request = token // QLEN
            length = tl.load(Lengths + request)
            position = length - QLEN + token % QLEN
        else:
            requests = tl.arange(0, BATCH_TILE)
            ends = tl.load(Cu + requests + 1, requests < BATCH, 2147483647)
            request = tl.sum((token >= ends).to(tl.int32), 0)
            start = tl.load(Cu + request)
            length = tl.load(Lengths + request)
            position = tl.load(Prefix + request) + token - start
        if length > 0:
            skip = tl.full((), False, tl.int1)
            if DENSE_PREFIX:
                skip = _prefix_identity(
                    Indices,
                    head,
                    token,
                    position,
                    length,
                    stride_indices_head,
                    stride_indices_token,
                    stride_indices_slot,
                    TOPK,
                    TOTAL,
                )
            if not skip:
                heads = tl.arange(0, HEADS)
                dims = tl.arange(0, D)
                slots = tl.arange(0, PAGES)
                keys = tl.arange(0, 128)
                query = tl.load(
                    Q
                    + token * stride_q_token
                    + (head * GROUP + heads[:, None]) * stride_q_head
                    + dims[None, :] * stride_q_dim,
                    heads[:, None] < GROUP,
                    0,
                )
                source = tl.make_block_ptr(
                    KV + head * stride_kv_head,
                    (CACHE_PAGES * 128, 2 * DIM),
                    (stride_kv_token, stride_kv_dim),
                    (0, 0),
                    (PAGES * 128, 2 * D),
                    (1, 0),
                )
                table = tl.make_block_ptr(
                    Table + request * stride_table_request, (BLOCKS, 1), (stride_table_block, 1), (0, 0), (1, 1), (1, 0)
                )
                key_template = tl.zeros((PAGES * 128, D), tl.bfloat16)
                value_template = tl.zeros((PAGES * 128, D), tl.bfloat16)
                maximum = tl.full((HEADS,), -float("inf"), tl.float32)
                denominator = tl.zeros((HEADS,), tl.float32)
                accumulator = tl.zeros((HEADS, D), tl.float32)
                if TRIM_EARLY:
                    stop = tl.full((), TOPK, tl.int32)
                    if position < (TOPK - 1) * 128:
                        stop = tl.full((), 0, tl.int32)
                        # Small scalar metadata scan avoids a vector-produced loop bound.
                        for slot in tl.static_range(TOPK):
                            block = tl.load(
                                Indices
                                + head * stride_indices_head
                                + token * stride_indices_token
                                + slot * stride_indices_slot
                            )
                            selected = (
                                (block >= 0) & (block < BLOCKS) & (block * 128 <= position) & (block * 128 < length)
                            )
                            stop = tl.maximum(stop, tl.where(selected, slot + 1, 0))
                else:
                    stop = TOPK
                ids = tl.make_block_ptr(
                    Indices + head * stride_indices_head + token * stride_indices_token,
                    (TOPK, 1),
                    (stride_indices_slot, 1),
                    (0, 0),
                    (PAGES, 1),
                    (1, 0),
                )
                key = tle_raw.call(
                    _page_group_copy,
                    [
                        source,
                        ids,
                        table,
                        PAGES,
                        D,
                        stride_kv_page,
                        BLOCKS,
                        length.to(tl.int64),
                        position.to(tl.int64),
                        tl.full((), 0, tl.int64),
                        TOPK,
                        0,
                        key_template,
                    ],
                    output_indices=[12],
                )
                value = tle_raw.call(
                    _page_group_copy,
                    [
                        source,
                        ids,
                        table,
                        PAGES,
                        D,
                        stride_kv_page,
                        BLOCKS,
                        length.to(tl.int64),
                        position.to(tl.int64),
                        tl.full((), 0, tl.int64),
                        TOPK,
                        1,
                        value_template,
                    ],
                    output_indices=[12],
                )
                for panel in tl.static_range(TOPK // PAGES):
                    start = panel * PAGES
                    scores = tl.dot(query, tl.trans(key)) * SCALE
                    if panel + 1 < TOPK // PAGES:
                        next_key = tle_raw.call(
                            _page_group_copy,
                            [
                                source,
                                ids,
                                table,
                                PAGES,
                                D,
                                stride_kv_page,
                                BLOCKS,
                                length.to(tl.int64),
                                position.to(tl.int64),
                                tl.full((), (panel + 1) * PAGES, tl.int64),
                                TOPK,
                                0,
                                key_template,
                            ],
                            output_indices=[12],
                        )
                    blocks = tl.load(
                        Indices
                        + head * stride_indices_head
                        + token * stride_indices_token
                        + (start + slots) * stride_indices_slot
                    )
                    valid = (blocks >= 0) & (blocks < BLOCKS) & (blocks * 128 <= position) & (blocks * 128 < length)
                    visible = (
                        valid[:, None]
                        & (
                            (blocks[:, None] * 128 + keys[None, :] <= position)
                            & (blocks[:, None] * 128 + keys[None, :] < length)
                        )
                    ).reshape((PAGES * 128,))
                    scores = tl.where(visible[None, :], scores, -float("inf"))
                    next_maximum = tl.maximum(maximum, tl.max(scores, 1))
                    safe_maximum = tl.where(next_maximum > -float("inf"), next_maximum, 0)
                    weights = tl.exp(scores - safe_maximum[:, None])
                    rescale = tl.exp(maximum - safe_maximum)
                    partial = tl.dot(weights.to(tl.bfloat16), value)
                    if panel + 1 < TOPK // PAGES:
                        next_value = tle_raw.call(
                            _page_group_copy,
                            [
                                source,
                                ids,
                                table,
                                PAGES,
                                D,
                                stride_kv_page,
                                BLOCKS,
                                length.to(tl.int64),
                                position.to(tl.int64),
                                tl.full((), (panel + 1) * PAGES, tl.int64),
                                TOPK,
                                1,
                                value_template,
                            ],
                            output_indices=[12],
                        )
                    accumulator = accumulator * rescale[:, None] + partial
                    denominator = denominator * rescale + tl.sum(weights, 1)
                    maximum = next_maximum
                    if panel + 1 < TOPK // PAGES:
                        key = next_key
                        value = next_value
                result = tl.where(
                    denominator[:, None] > 0, accumulator / tl.where(denominator > 0, denominator, 1)[:, None], 0
                )
                tl.store(
                    O
                    + token * stride_out_token
                    + (head * GROUP + heads[:, None]) * stride_out_head
                    + dims[None, :] * stride_out_dim,
                    result,
                    heads[:, None] < GROUP,
                )
        else:
            heads = tl.arange(0, HEADS)
            dims = tl.arange(0, D)
            tl.store(
                O
                + token * stride_out_token
                + (head * GROUP + heads[:, None]) * stride_out_head
                + dims[None, :] * stride_out_dim,
                tl.full((HEADS, D), 0, tl.float32),
                heads[:, None] < GROUP,
            )
