# Copyright 2026 FlagOS Contributors
# Copyright contributors to the vLLM project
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

"""Triton kernels for DiffKV paged attention (asymmetric Q/K and V head dims)."""

from __future__ import annotations

import triton
import triton.language as tl

from flag_attn.runtime.backend._thead.diffkv.helpers import (
    apply_alibi_to_score,
    apply_softcap,
    cdiv_fn,
    compute_kv_seq_mask,
    compute_tile_loop_bounds,
    find_seq_idx,
    init_softmax_state,
    resolve_seq_and_query_len,
    softmax_step,
    store_segm_reduce_scalars,
)


@triton.jit
def diffkv_unified_attention_kernel(
    output_ptr,
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    q_descale_ptr,
    k_descale_ptr,
    v_descale_ptr,
    sink_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    alibi_slopes_ptr,
    scale,
    softcap,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE_QK: tl.constexpr,
    HEAD_SIZE_QK_PADDED: tl.constexpr,
    USE_SPLIT_QK: tl.constexpr,
    HEAD_SIZE_QK_LO: tl.constexpr,
    HEAD_SIZE_QK_HI: tl.constexpr,
    HEAD_SIZE_V: tl.constexpr,
    HEAD_SIZE_V_PADDED: tl.constexpr,
    USE_ALIBI_SLOPES: tl.constexpr,
    USE_ALIBI_SQRT: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    USE_SINKS: tl.constexpr,
    USE_Q_SCALE: tl.constexpr,
    USE_KV_SCALES: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_k_cache_3: tl.constexpr,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    stride_v_cache_3: tl.constexpr,
    query_start_len_ptr,
    BLOCK_Q: tl.constexpr,
    num_seqs: tl.int32,
    BLOCK_M: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    IS_3D: tl.constexpr,
):
    """Unified 2D/3D paged DiffKV attention forward kernel."""
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2) if IS_3D else 0

    (
        seq_idx,
        q_block_local_idx,
        cur_batch_start,
        cur_batch_query_len,
        seq_len,
    ) = resolve_seq_and_query_len(
        query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q
    )

    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return

    if IS_3D:
        tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
        if segm_idx * tiles_per_segment * TILE_SIZE >= seq_len:
            return
    else:
        tiles_per_segment = 0

    offs_m = tl.arange(0, BLOCK_M)
    offs_d_v = tl.arange(0, HEAD_SIZE_V_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)

    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
    query_offset_0 = cur_batch_start + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    query_offset_base = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
    )

    dim_mask_v = offs_d_v < HEAD_SIZE_V
    query_mask_0 = query_pos < cur_batch_query_len
    query_mask_1 = query_offset_1 < num_query_heads
    query_row_mask = query_mask_0 & query_mask_1

    if USE_SPLIT_QK:
        offs_d_qk_lo = tl.arange(0, HEAD_SIZE_QK_LO)
        offs_d_qk_hi = HEAD_SIZE_QK_LO + tl.arange(0, HEAD_SIZE_QK_HI)
        q_lo = tl.load(
            query_ptr + query_offset_base + offs_d_qk_lo[None, :],
            mask=query_row_mask[:, None],
            other=0.0,
        )
        q_hi = tl.load(
            query_ptr + query_offset_base + offs_d_qk_hi[None, :],
            mask=query_row_mask[:, None],
            other=0.0,
        )
    else:
        offs_d_qk = tl.arange(0, HEAD_SIZE_QK_PADDED)
        dim_mask_qk = offs_d_qk < HEAD_SIZE_QK
        q = tl.load(
            query_ptr + query_offset_base + offs_d_qk[None, :],
            mask=dim_mask_qk[None, :] & query_row_mask[:, None],
            other=0.0,
        )

    if USE_Q_SCALE:
        scale *= tl.load(q_descale_ptr)
    if USE_KV_SCALES:
        scale *= tl.load(k_descale_ptr)
        v_descale = tl.load(v_descale_ptr)

    block_table_offset = seq_idx * block_table_stride
    row_max, row_expsum = init_softmax_state(
        sink_ptr,
        query_offset_1,
        query_mask_1,
        segm_idx,
        BLOCK_M,
        USE_SINKS,
        IS_3D,
    )
    acc = tl.zeros([BLOCK_M, HEAD_SIZE_V_PADDED], dtype=tl.float32)

    context_len = seq_len - cur_batch_query_len

    if USE_ALIBI_SLOPES:
        alibi_slope = tl.load(
            alibi_slopes_ptr + query_offset_1, mask=query_mask_1, other=0.0
        )

    loop_lo, loop_hi, max_seq_prefix_len = compute_tile_loop_bounds(
        context_len,
        seq_len,
        cur_batch_query_len,
        q_block_local_idx,
        segm_idx,
        tiles_per_segment,
        TILE_SIZE,
        BLOCK_M,
        BLOCK_Q,
        num_queries_per_kv,
        SLIDING_WINDOW,
        IS_3D,
    )

    for tile_idx in range(loop_lo, loop_hi):
        seq_offset = tile_idx * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len

        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE,
            mask=tile_mask,
            other=0,
        ).to(tl.int64)
        block_offset = seq_offset % BLOCK_SIZE

        k_base = (
            physical_block_idx[:, None] * stride_k_cache_0
            + block_offset[:, None] * stride_k_cache_1
            + kv_head_idx * stride_k_cache_2
        )
        v_offset = (
            physical_block_idx[:, None] * stride_v_cache_0
            + block_offset[:, None] * stride_v_cache_1
            + kv_head_idx * stride_v_cache_2
            + offs_d_v[None, :] * stride_v_cache_3
        )

        if USE_SPLIT_QK:
            k_lo = tl.load(
                key_cache_ptr + k_base + offs_d_qk_lo[None, :] * stride_k_cache_3,
                mask=tile_mask[:, None],
                other=0.0,
            ).to(q_lo.dtype)
            k_hi = tl.load(
                key_cache_ptr + k_base + offs_d_qk_hi[None, :] * stride_k_cache_3,
                mask=tile_mask[:, None],
                other=0.0,
            ).to(q_hi.dtype)
            v_tile = tl.load(
                value_cache_ptr + v_offset,
                mask=dim_mask_v[None, :] & tile_mask[:, None],
                other=0.0,
            ).to(q_lo.dtype)
            scores = tl.dot(q_lo, tl.trans(k_lo), out_dtype=tl.float32)
            scores = tl.dot(q_hi, tl.trans(k_hi), acc=scores, out_dtype=tl.float32)
            scores = scale * scores
        else:
            k_tile = tl.load(
                key_cache_ptr + k_base + offs_d_qk[None, :] * stride_k_cache_3,
                mask=dim_mask_qk[None, :] & tile_mask[:, None],
                other=0.0,
            ).to(q.dtype)
            v_tile = tl.load(
                value_cache_ptr + v_offset,
                mask=dim_mask_v[None, :] & tile_mask[:, None],
                other=0.0,
            ).to(q.dtype)
            scores = scale * tl.dot(q, tl.trans(k_tile), out_dtype=tl.float32)

        query_abs_pos = context_len + query_pos[:, None]
        seq_mask = compute_kv_seq_mask(query_abs_pos, seq_offset, SLIDING_WINDOW)
        if USE_SOFTCAP:
            scores = apply_softcap(scores, softcap)

        scores = tl.where(
            query_row_mask[:, None] & seq_mask & tile_mask[None, :],
            scores,
            float("-inf"),
        )

        if USE_ALIBI_SLOPES:
            scores = apply_alibi_to_score(
                scores, alibi_slope, seq_offset, context_len, query_pos, USE_ALIBI_SQRT
            )

        row_max, row_expsum, probs, alpha = softmax_step(scores, row_max, row_expsum)
        acc = acc * alpha[:, None]

        if SLIDING_WINDOW > 0:
            qpos_lo = q_block_local_idx * BLOCK_Q
            v_tile = tl.where(
                (context_len + qpos_lo - seq_offset[:, None]) < SLIDING_WINDOW,
                v_tile,
                0.0,
            )
        acc += tl.dot(probs.to(v_tile.dtype), v_tile, out_dtype=tl.float32)

    if USE_KV_SCALES:
        acc *= v_descale

    if IS_3D:
        segm_output_offset = (
            query_offset_0[:, None].to(tl.int64)
            * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
            + query_offset_1[:, None] * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
            + segm_idx * HEAD_SIZE_V_PADDED
            + offs_d_v[None, :]
        )
        tl.store(
            segm_output_ptr + segm_output_offset,
            acc,
            mask=dim_mask_v[None, :] & query_row_mask[:, None],
        )
        row_max = tl.where(row_expsum > 0.0, row_max, float("-inf"))
        store_segm_reduce_scalars(
            segm_max_ptr,
            segm_expsum_ptr,
            query_offset_0,
            query_offset_1,
            segm_idx,
            row_max,
            row_expsum,
            query_mask_0,
            query_mask_1,
            num_query_heads,
            NUM_SEGMENTS_PER_SEQ,
        )
    else:
        acc = tl.where(row_expsum[:, None] > 0.0, acc / row_expsum[:, None], 0.0)
        output_offset = (
            query_offset_0[:, None] * output_stride_0
            + query_offset_1[:, None] * output_stride_1
            + offs_d_v[None, :]
        )
        tl.store(
            output_ptr + output_offset,
            acc,
            mask=dim_mask_v[None, :] & query_row_mask[:, None],
        )


@triton.jit
def diffkv_reduce_segments_kernel(
    output_ptr,
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    seq_lens_ptr,
    num_seqs,
    num_query_heads: tl.constexpr,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE_V: tl.constexpr,
    HEAD_SIZE_V_PADDED: tl.constexpr,
    query_start_len_ptr,
    BLOCK_Q: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
):
    """Combine per-segment 3D partials into the final DiffKV attention output."""
    query_token_idx = tl.program_id(0)
    query_head_idx = tl.program_id(1)

    seq_idx = find_seq_idx(
        query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, False
    )
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
    active_segments = cdiv_fn(seq_len, tiles_per_segment * TILE_SIZE)

    segm_ids = tl.arange(0, NUM_SEGMENTS_PER_SEQ)
    offs_d_v = tl.arange(0, HEAD_SIZE_V_PADDED)
    segm_mask = segm_ids < active_segments
    dim_mask = offs_d_v < HEAD_SIZE_V

    segm_offset = (
        query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
        + query_head_idx * NUM_SEGMENTS_PER_SEQ
        + segm_ids
    )
    segm_max = tl.load(segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf"))
    overall_max = tl.max(segm_max)
    overall_max = tl.where(overall_max > float("-inf"), overall_max, 0.0)

    segm_scale = tl.exp(segm_max - overall_max)
    segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
    overall_expsum = tl.sum(segm_expsum * segm_scale)

    segm_output_offset = (
        query_token_idx.to(tl.int64)
        * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
        + query_head_idx * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
        + segm_ids[:, None] * HEAD_SIZE_V_PADDED
        + offs_d_v[None, :]
    )
    segm_output = tl.load(
        segm_output_ptr + segm_output_offset,
        mask=segm_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )
    acc_sum = tl.sum(segm_output * segm_scale[:, None], axis=0)
    acc = tl.where(overall_expsum == 0.0, 0.0, acc_sum / overall_expsum)

    output_offset = (
        query_token_idx * output_stride_0
        + query_head_idx * output_stride_1
        + offs_d_v
    )
    tl.store(output_ptr + output_offset, acc, mask=dim_mask)


@triton.jit
def diffkv_decode_page_kernel(
    output_ptr,
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    scale,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    NUM_QUERY_HEADS: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_SIZE_QK: tl.constexpr,
    HEAD_SIZE_QK_PADDED: tl.constexpr,
    USE_SPLIT_QK: tl.constexpr,
    HEAD_SIZE_QK_LO: tl.constexpr,
    HEAD_SIZE_QK_HI: tl.constexpr,
    HEAD_SIZE_V: tl.constexpr,
    HEAD_SIZE_V_PADDED: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    IS_3D: tl.constexpr,
    PAGES: tl.constexpr,
    USE_LOG2: tl.constexpr,
):
    """Paged decode with optional multi-page tiles for direct full attention."""
    seq_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2) if IS_3D else 0

    seq_len = tl.load(seq_lens_ptr + seq_idx)
    num_pages = cdiv_fn(seq_len, BLOCK_SIZE)
    if SLIDING_WINDOW > 0:
        first_allowed = tl.maximum(0, seq_len - SLIDING_WINDOW)
        page_start = first_allowed // BLOCK_SIZE
    else:
        first_allowed = 0
        page_start = 0

    if IS_3D:
        pages_per_seg = cdiv_fn(num_pages, NUM_SEGMENTS_PER_SEQ)
        seg_lo = segm_idx * pages_per_seg
        if seg_lo >= num_pages:
            return
        p_hi = tl.minimum(seg_lo + pages_per_seg, num_pages)
        p_lo = tl.maximum(seg_lo, page_start)
    else:
        p_lo = page_start
        p_hi = num_pages

    offs_m = tl.arange(0, 16)
    offs_v = tl.arange(0, HEAD_SIZE_V_PADDED)
    offs_t = tl.arange(0, BLOCK_SIZE * PAGES)
    dim_mask_v = offs_v < HEAD_SIZE_V

    q_head_idx = kv_head_idx * GQA_GROUP + offs_m
    q_mask = offs_m < GQA_GROUP
    q_base = seq_idx.to(tl.int64) * query_stride_0 + q_head_idx[:, None] * query_stride_1

    if USE_SPLIT_QK:
        offs_lo = tl.arange(0, HEAD_SIZE_QK_LO)
        offs_hi = HEAD_SIZE_QK_LO + tl.arange(0, HEAD_SIZE_QK_HI)
        q_lo = tl.load(query_ptr + q_base + offs_lo[None, :], mask=q_mask[:, None], other=0.0)
        q_hi = tl.load(query_ptr + q_base + offs_hi[None, :], mask=q_mask[:, None], other=0.0)
    else:
        offs_qk = tl.arange(0, HEAD_SIZE_QK_PADDED)
        dim_mask_qk = offs_qk < HEAD_SIZE_QK
        q = tl.load(
            query_ptr + q_base + offs_qk[None, :],
            mask=q_mask[:, None] & dim_mask_qk[None, :],
            other=0.0,
        )

    row_max = tl.full([16], float("-inf"), dtype=tl.float32)
    row_expsum = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, HEAD_SIZE_V_PADDED], dtype=tl.float32)

    bt_base = block_tables_ptr + seq_idx.to(tl.int64) * block_table_stride
    k_head = key_cache_ptr + kv_head_idx.to(tl.int64) * stride_k_cache_2
    v_head = value_cache_ptr + kv_head_idx.to(tl.int64) * stride_v_cache_2

    if USE_LOG2:
        scale = scale * 1.4426950408889634
    for p in range(p_lo, p_hi, PAGES):
        if PAGES == 1:
            pid = tl.load(bt_base + p).to(tl.int64)
            k_p = k_head + pid * stride_k_cache_0 + offs_t[:, None] * stride_k_cache_1
            v_p = v_head + pid * stride_v_cache_0 + offs_t[:, None] * stride_v_cache_1
        else:
            page = tl.minimum(p + offs_t // BLOCK_SIZE, p_hi - 1)
            pid = tl.load(bt_base + page).to(tl.int64)
            offset = (offs_t % BLOCK_SIZE)[:, None]
            k_p = k_head + pid[:, None] * stride_k_cache_0 + offset * stride_k_cache_1
            v_p = v_head + pid[:, None] * stride_v_cache_0 + offset * stride_v_cache_1

        if USE_SPLIT_QK:
            k_lo = tl.load(k_p + offs_lo[None, :]).to(q_lo.dtype)
            k_hi = tl.load(k_p + offs_hi[None, :]).to(q_hi.dtype)
        else:
            k_tile = tl.load(
                k_p + offs_qk[None, :],
                mask=dim_mask_qk[None, :],
                other=0.0,
            ).to(q.dtype)

        if HEAD_SIZE_V == HEAD_SIZE_V_PADDED:
            v_t = tl.load(v_p + offs_v[None, :]).to(query_ptr.dtype.element_ty)
        else:
            v_t = tl.load(
                v_p + offs_v[None, :], mask=dim_mask_v[None, :], other=0.0
            ).to(query_ptr.dtype.element_ty)

        if USE_SPLIT_QK:
            scores = tl.dot(q_lo, tl.trans(k_lo), out_dtype=tl.float32)
            scores = tl.dot(q_hi, tl.trans(k_hi), acc=scores, out_dtype=tl.float32)
            scores = scale * scores
        else:
            scores = scale * tl.dot(q, tl.trans(k_tile), out_dtype=tl.float32)

        seq_off = p * BLOCK_SIZE + offs_t
        if SLIDING_WINDOW > 0:
            valid = (seq_off < seq_len) & (seq_off >= first_allowed)
        else:
            valid = seq_off < seq_len
        scores = tl.where(valid[None, :], scores, float("-inf"))

        new_max = tl.maximum(row_max, tl.max(scores, axis=1))
        safe_max = tl.where(new_max > float("-inf"), new_max, 0.0)
        if USE_LOG2:
            probs = tl.exp2(scores - safe_max[:, None])
            alpha = tl.exp2(row_max - safe_max)
        else:
            probs = tl.exp(scores - safe_max[:, None])
            alpha = tl.exp(row_max - safe_max)
        row_expsum = row_expsum * alpha + tl.sum(probs, axis=1)

        acc = acc * alpha[:, None] + tl.dot(probs.to(v_t.dtype), v_t, out_dtype=tl.float32)
        row_max = new_max

    if IS_3D:
        so_off = (
            seq_idx.to(tl.int64) * (NUM_QUERY_HEADS * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
            + q_head_idx[:, None].to(tl.int64) * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
            + segm_idx * HEAD_SIZE_V_PADDED
            + offs_v[None, :]
        )
        tl.store(
            segm_output_ptr + so_off,
            acc,
            mask=q_mask[:, None] & dim_mask_v[None, :],
        )
        row_max = tl.where(row_expsum > 0.0, row_max, float("-inf"))
        sc_off = (
            seq_idx.to(tl.int64) * (NUM_QUERY_HEADS * NUM_SEGMENTS_PER_SEQ)
            + q_head_idx.to(tl.int64) * NUM_SEGMENTS_PER_SEQ
            + segm_idx
        )
        # The shared reduction kernel expects segment maxima in natural-log units.
        if USE_LOG2:
            row_max = row_max * 0.6931471805599453
        tl.store(segm_max_ptr + sc_off, row_max, mask=q_mask)
        tl.store(segm_expsum_ptr + sc_off, row_expsum, mask=q_mask)
    else:
        acc = tl.where(row_expsum[:, None] > 0.0, acc / row_expsum[:, None], 0.0)
        o_base = seq_idx.to(tl.int64) * output_stride_0 + q_head_idx[:, None] * output_stride_1
        tl.store(
            output_ptr + o_base + offs_v[None, :],
            acc.to(output_ptr.dtype.element_ty),
            mask=q_mask[:, None] & dim_mask_v[None, :],
        )
