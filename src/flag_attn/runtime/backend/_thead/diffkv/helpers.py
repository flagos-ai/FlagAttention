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

"""Triton JIT helper routines shared by the DiffKV attention kernels."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def cdiv_fn(x, y):
    """Integer ceiling division."""
    return (x + y - 1) // y


@triton.jit
def apply_softcap(scores, softcap):
    """Apply overflow-safe tanh softcap: ``softcap * tanh(scores / softcap)``."""
    scaled = scores / softcap
    return softcap * (1.0 - 2.0 / (tl.exp(2.0 * scaled) + 1.0))


@triton.jit
def find_seq_idx(
    query_start_len_ptr,
    target_idx,
    num_seqs,
    BLOCK_Q: tl.constexpr,
    use_q_block_mode: tl.constexpr,
):
    """Binary search over cumulative query lengths to locate ``target_idx``."""
    left: tl.int32 = 0
    right = num_seqs
    while left < right:
        mid = (left + right) // 2
        val = tl.load(query_start_len_ptr + mid)
        mid_val = val // BLOCK_Q + mid if use_q_block_mode else val
        if mid_val <= target_idx:
            left = mid + 1
        else:
            right = mid
    return left - 1


@triton.jit
def resolve_seq_and_query_len(
    query_start_len_ptr,
    seq_lens_ptr,
    q_block_global_idx,
    num_seqs,
    BLOCK_Q: tl.constexpr,
):
    """Resolve ``(seq_idx, q_block_local_idx, q_start, q_len, seq_len)``."""
    seq_idx = find_seq_idx(
        query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q, True
    )
    q_start = tl.load(query_start_len_ptr + seq_idx)
    q_stop = tl.load(query_start_len_ptr + seq_idx + 1)
    q_block_start_idx = q_start // BLOCK_Q + seq_idx
    q_block_local_idx = q_block_global_idx - q_block_start_idx
    cur_batch_query_len = q_stop - q_start
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    return seq_idx, q_block_local_idx, q_start, cur_batch_query_len, seq_len


@triton.jit
def init_softmax_state(
    sink_ptr,
    query_offset_1,
    query_mask_1,
    segm_idx,
    BLOCK_M: tl.constexpr,
    USE_SINKS: tl.constexpr,
    IS_3D: tl.constexpr,
):
    """Initialize running softmax ``(row_max, row_expsum)`` (loading sinks once on segment 0)."""
    row_max = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    row_expsum = tl.zeros([BLOCK_M], dtype=tl.float32)
    if USE_SINKS:
        if (not IS_3D) or (segm_idx == 0):
            row_max = tl.load(
                sink_ptr + query_offset_1,
                mask=query_mask_1,
                other=float("-inf"),
            ).to(tl.float32)
            row_expsum = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    return row_max, row_expsum


@triton.jit
def compute_tile_loop_bounds(
    context_len,
    seq_len,
    cur_batch_query_len,
    q_block_local_idx,
    segm_idx,
    tiles_per_segment,
    TILE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    IS_3D: tl.constexpr,
):
    """Compute ``(loop_lo, loop_hi, max_seq_prefix_len)`` with SWA and 3D bounds."""
    max_seq_prefix_len = (
        context_len
        + q_block_local_idx * BLOCK_Q
        + (BLOCK_M - 1) // num_queries_per_kv
        + 1
    )
    max_seq_prefix_len = tl.minimum(max_seq_prefix_len, seq_len)
    num_tiles = cdiv_fn(max_seq_prefix_len, TILE_SIZE)

    tile_start = 0
    tile_end = num_tiles
    if SLIDING_WINDOW > 0:
        qpos_lo = q_block_local_idx * BLOCK_Q
        qpos_hi = tl.minimum(
            qpos_lo + (BLOCK_M - 1) // num_queries_per_kv,
            cur_batch_query_len - 1,
        )
        first_allowed_key = context_len + qpos_lo - SLIDING_WINDOW + 1
        last_allowed_key = tl.minimum(context_len + qpos_hi, seq_len - 1)
        tile_start = tl.maximum(0, first_allowed_key // TILE_SIZE)
        tile_end = tl.minimum((last_allowed_key // TILE_SIZE) + 1, num_tiles)

    if IS_3D:
        segm_lo = segm_idx * tiles_per_segment
        loop_lo = tl.maximum(segm_lo, tile_start)
        loop_hi = tl.minimum(segm_lo + tiles_per_segment, tile_end)
    else:
        loop_lo = tile_start
        loop_hi = tile_end

    return loop_lo, loop_hi, max_seq_prefix_len


@triton.jit
def compute_kv_seq_mask(
    query_abs_pos,
    seq_offset,
    SLIDING_WINDOW: tl.constexpr,
):
    """Build causal (and optional sliding-window) KV mask for one tile."""
    seq_mask = seq_offset[None, :] <= query_abs_pos
    if SLIDING_WINDOW > 0:
        seq_mask = seq_mask & ((query_abs_pos - seq_offset[None, :]) < SLIDING_WINDOW)
    return seq_mask


@triton.jit
def apply_alibi_to_score(
    scores,
    alibi_slope,
    seq_offset,
    context_len,
    query_pos,
    USE_ALIBI_SQRT: tl.constexpr,
):
    """Add linear or sqrt ALiBi positional bias to attention scores."""
    if USE_ALIBI_SQRT:
        relative_pos = seq_offset[None, :] - (context_len + query_pos[:, None])
        alibi_offset = tl.where(
            relative_pos <= 0,
            -tl.sqrt((-relative_pos).to(tl.float32)),
            0.0,
        )
    else:
        alibi_offset = seq_offset[None, :] - context_len
    return scores + alibi_slope[:, None] * alibi_offset


@triton.jit
def softmax_step(scores, row_max, row_expsum):
    """Online softmax update returning ``(new_max, new_expsum, probs, alpha)``."""
    new_max = tl.maximum(row_max, tl.max(scores, axis=1))
    safe_max = tl.where(new_max > float("-inf"), new_max, 0.0)
    probs = tl.exp(scores - safe_max[:, None])
    tile_expsum = tl.sum(probs, axis=1)
    alpha = tl.exp(row_max - safe_max)
    new_expsum = row_expsum * alpha + tile_expsum
    return new_max, new_expsum, probs, alpha


@triton.jit
def store_segm_reduce_scalars(
    segm_max_ptr,
    segm_expsum_ptr,
    query_offset_0,
    query_offset_1,
    segm_idx,
    row_max,
    row_expsum,
    query_mask_0,
    query_mask_1,
    num_query_heads: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
):
    """Store per-segment softmax max and expsum for the 3D reduction kernel."""
    segm_offset = (
        query_offset_0.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
        + query_offset_1 * NUM_SEGMENTS_PER_SEQ
        + segm_idx
    )
    valid_mask = query_mask_0 & query_mask_1
    tl.store(segm_max_ptr + segm_offset, row_max, mask=valid_mask)
    tl.store(segm_expsum_ptr + segm_offset, row_expsum, mask=valid_mask)
