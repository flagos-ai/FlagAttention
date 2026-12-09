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

"""MetaX DiffKV launch policies and standard Triton kernels.

``api.py`` owns the public input contract and workspace allocation. This module
selects launch configurations and implements paged QK, online softmax, PV, and
split-KV reduction using standard Triton.

"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Final, Literal, cast

import torch
import triton
import triton.language as tl
from triton.runtime import driver

from .api import (
    DEFAULT_BLOCK_SIZE as _DEFAULT_BLOCK_SIZE,
    LAUNCH as _LAUNCH,
    HEAD_SIZE_QK as _HEAD_SIZE_QK,
    HEAD_SIZE_V as _HEAD_SIZE_V,
    RESOURCE as _RESOURCE,
    SUPPORTED_PATHS as _SUPPORTED_PATHS,
    WORKLOAD as _WORKLOAD,
)

# -----------------------------------------------------------------------------
# Index conversion and buffer initialization
# -----------------------------------------------------------------------------

@triton.jit
def _cast(
    source, out, N: tl.constexpr, C: tl.constexpr,
    S0: tl.constexpr, S1: tl.constexpr, BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(source + (i // C) * S0 + (i % C) * S1, i < N, 0)
    tl.store(out + i, value, i < N)


@triton.jit
def _zero(out, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + i, 0, i < N)


def zero_buffer(out):
    _zero[(triton.cdiv(out.numel(), 256),)](out, out.numel(), 256)


def cast_indices(source):
    if source.dtype == torch.int32 and source.is_contiguous():
        return source
    out = torch.empty(source.shape, device=source.device, dtype=torch.int32)
    columns = source.shape[-1]
    s0, s1 = (0, source.stride(0)) if source.ndim == 1 else source.stride()
    _cast[(triton.cdiv(source.numel(), 256),)](source, out, source.numel(), columns, s0, s1, 256)
    return out

DiffKVPath = Literal["2d", "3d"]

_AUTOTUNE_ENV: Final = "FLAG_ATTN_DIFFKV_AUTOTUNE"
_FALSE_VALUES: Final = frozenset(("0", "false", "off", "no"))
_TRUE_VALUES: Final = frozenset(("1", "true", "on", "yes"))


def _env_flag(name: str, default: bool = False) -> bool:
    """Read an optional boolean environment switch without import-time errors.

    The public operators in FlagAttention are importable on CPU-only machines
    and in older Triton environments.  Invalid optional flags therefore use
    the documented default instead of making an unrelated import fail.
    """
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return default


@lru_cache(maxsize=8)
# -----------------------------------------------------------------------------
# Device information and launch-policy utilities
# -----------------------------------------------------------------------------

def _get_num_sms(device_index: int) -> int:
    """Cache the device property used by the Triton launch policy."""
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _device_num_sms(device: torch.device) -> int:
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    return _get_num_sms(device_index)



_DIFFKV_AUTOTUNE = _env_flag(_AUTOTUNE_ENV)
_MAIN_AUTOTUNE_CONFIGS = [
    triton.Config({}, num_warps=2, num_stages=2),
    triton.Config({}, num_warps=4, num_stages=3),
    triton.Config({}, num_warps=8, num_stages=4),
    triton.Config({}, num_warps=4, num_stages=5),
]
_REDUCER_AUTOTUNE_CONFIGS = [
    triton.Config({}, num_warps=1, num_stages=3),
    triton.Config({}, num_warps=2, num_stages=3),
]


def _reset_autotune_state(kwargs, reset_only=False):
    """Reset fused completion state before each optional autotune trial."""
    del reset_only
    if kwargs.get("FUSED_REDUCER", False):
        zero_buffer(kwargs["completion_counter_ptr"])

# ---------------------------------------------------------------------------
# Triton helper functions
# ---------------------------------------------------------------------------
def _workload_class(max_seqlen_k: int | None) -> str | None:
    """Classify decode work by KV length for launch policy selection."""
    if max_seqlen_k is None:
        return None
    if max_seqlen_k <= _WORKLOAD.short_k:
        return "short"
    if max_seqlen_k <= _WORKLOAD.medium_k:
        return "medium"
    return "long"


def _medium_work_is_compact(
    max_seqlen_k: int | None,
    tile_size: int | None,
) -> bool:
    """Return whether medium-KV work fits in two coarse segment waves.

    The old policy used a fixed KV-length boundary.  The compact decision is
    now based on the number of actual KV tiles.  Two waves of the stable
    fused-segment budget preserve enough work for the short pipeline while
    applying the same rule to non-canonical and non-page-aligned lengths.
    """
    compact_tile_budget = 2 * _LAUNCH.fused_segments
    return (
        _workload_class(max_seqlen_k) == "medium"
        and max_seqlen_k is not None
        and tile_size is not None
        and tile_size > 0
        and math.ceil(max_seqlen_k / tile_size) <= compact_tile_budget
    )


def _normalize_path(path: DiffKVPath | str) -> DiffKVPath:
    """Normalize and validate the public 2D/3D launch-path selector."""
    requested = path.strip().lower()
    if requested not in _SUPPORTED_PATHS:
        raise ValueError("path must be 2d or 3d")
    return cast(DiffKVPath, requested)


def _resolve_3d_path(
    path: str,
    *,
    max_seqlen_q: int,
    num_par_softmax_segments: int | None,
    has_softmax_buffers: bool,
) -> bool:
    """Validate an explicit launch path and return whether it is 3D."""
    requested = _normalize_path(path)
    if requested == "2d":
        return False
    if max_seqlen_q > 1:
        raise ValueError("the 3d path currently supports decode workloads only")
    if num_par_softmax_segments is None or not has_softmax_buffers:
        raise ValueError("the 3d path requires preallocated softmax buffers")
    return True


def _has_softmax_buffers(
    segm_output: torch.Tensor | None,
    segm_max: torch.Tensor | None,
    segm_expsum: torch.Tensor | None,
) -> bool:
    """Return whether all workspaces required by the 3D path are present."""
    return all(buffer is not None for buffer in (segm_output, segm_max, segm_expsum))


def _validate_attention_inputs(q: torch.Tensor, causal: bool, sinks) -> None:
    """Validate the MetaX attention launch arguments."""
    if not causal:
        raise ValueError("only causal attention is supported")
    if sinks is not None and sinks.shape[0] != q.shape[1]:
        raise ValueError("sinks must have one value per query head")


def _has_head_layout(head_size_qk: int, head_size_v: int) -> bool:
    """Whether the launch policies support this head layout."""
    return (
        head_size_qk == _HEAD_SIZE_QK
        and head_size_v == _HEAD_SIZE_V
    )


def _segment_pointers(
    out: torch.Tensor,
    use_3d: bool,
    segm_output: torch.Tensor | None,
    segm_max: torch.Tensor | None,
    segm_expsum: torch.Tensor | None,
):
    """Return valid segment pointers for either kernel layout.

    Triton still requires non-null pointers for tensors that are unused by the
    2D specialization, so the output tensor is used as a harmless placeholder.
    """
    if use_3d:
        return segm_output, segm_max, segm_expsum
    return out, out, out

# -----------------------------------------------------------------------------
# Shared attention kernel helpers
# -----------------------------------------------------------------------------

@triton.jit
def apply_softcap(S, x):
    z = S / x
    p = tl.exp(z)
    n = tl.exp(-z)
    return x * (p - n) / (p + n)


@triton.jit
def find_seq_idx(
    query_start_len_ptr,
    target_idx,
    num_seqs,
    BLOCK_Q: tl.constexpr,
    use_q_block_mode: tl.constexpr,
):
    left: tl.int32 = 0
    right = num_seqs
    while left < right:
        mid = (left + right) // 2
        val = tl.load(query_start_len_ptr + mid)
        mid_val = val // BLOCK_Q + mid if use_q_block_mode else val
        if mid_val <= target_idx:
            left += 1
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
    seq_idx = find_seq_idx(
        query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q, True
    )
    q_block_start = tl.load(query_start_len_ptr + seq_idx) // BLOCK_Q + seq_idx
    q_block_local = q_block_global_idx - q_block_start
    cur_start = tl.load(query_start_len_ptr + seq_idx)
    cur_stop = tl.load(query_start_len_ptr + seq_idx + 1)
    return (
        seq_idx,
        q_block_local,
        cur_start,
        cur_stop - cur_start,
        tl.load(seq_lens_ptr + seq_idx),
    )


@triton.jit
def init_softmax_M(
    sink_ptr,
    query_offset_1,
    query_mask_1,
    segm_idx_or_0,
    BLOCK_M: tl.constexpr,
    USE_SINKS: tl.constexpr,
    IS_3D: tl.constexpr,
):
    M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    if USE_SINKS:
        load_sinks = (not IS_3D) or (segm_idx_or_0 == 0)
        if load_sinks:
            M = tl.load(
                sink_ptr + query_offset_1,
                mask=query_mask_1,
                other=float("-inf"),
            ).to(tl.float32)
    return M


@triton.jit
def compute_tile_loop_bounds(
    context_len,
    seq_len,
    cur_batch_query_len,
    q_block_local_idx,
    segm_idx_or_0,
    tiles_per_segment_or_0,
    TILE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    IS_3D: tl.constexpr,
):
    max_prefix = (
        context_len
        + q_block_local_idx * BLOCK_Q
        + (BLOCK_M - 1) // num_queries_per_kv
        + 1
    )
    max_prefix = tl.minimum(max_prefix, seq_len)
    num_tiles = tl.cdiv(max_prefix, TILE_SIZE)
    tile_start = 0
    tile_end = num_tiles
    if SLIDING_WINDOW > 0:
        qlo = q_block_local_idx * BLOCK_Q
        qhi = tl.minimum(qlo + (BLOCK_M - 1) // num_queries_per_kv,
                         cur_batch_query_len - 1)
        first_key = context_len + qlo - SLIDING_WINDOW + 1
        last_key = context_len + qhi
        tile_start = tl.maximum(0, first_key // TILE_SIZE)
        tile_end = tl.minimum((last_key // TILE_SIZE) + 1, num_tiles)
    if IS_3D:
        segment_base = segm_idx_or_0
        loop_lo = max(segment_base * tiles_per_segment_or_0, tile_start)
        loop_hi = min(
            (segment_base + 1) * tiles_per_segment_or_0,
            tile_end,
        )
    else:
        loop_lo, loop_hi = tile_start, tile_end
    return loop_lo, loop_hi, max_prefix


@triton.jit
def compute_causal_kv_seq_mask(
    query_abs_pos,
    seq_offset,
    SLIDING_WINDOW: tl.constexpr,
):
    """Build the causal and optional sliding-window mask used by DiffKV."""
    seq_mask = seq_offset[None, :] <= query_abs_pos
    if SLIDING_WINDOW > 0:
        seq_mask = seq_mask & ((query_abs_pos - seq_offset) < SLIDING_WINDOW)
    return seq_mask


@triton.jit
def apply_alibi_to_score(
    S,
    alibi_slope,
    seq_offset,
    context_len,
    query_pos,
    USE_ALIBI_SQRT: tl.constexpr,
):
    if USE_ALIBI_SQRT:
        rel = seq_offset - (context_len + query_pos[:, None])
        bias = tl.where(rel <= 0, -tl.sqrt((-rel).to(tl.float32)), 0.0)
    else:
        bias = seq_offset - context_len
    return S + alibi_slope[:, None] * bias


@triton.jit
def store_segm_reduce_scalars(
    segm_max_ptr,
    segm_expsum_ptr,
    query_offset_0,
    query_offset_1,
    segm_idx,
    M,
    L,
    query_mask_0,
    query_mask_1,
    num_query_heads: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
):
    offset = (
        query_offset_0.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
        + query_offset_1 * NUM_SEGMENTS_PER_SEQ + segm_idx
    )
    mask = query_mask_0 & query_mask_1
    tl.store(segm_max_ptr + offset, M, mask=mask)
    tl.store(segm_expsum_ptr + offset, L, mask=mask)


@triton.jit
def softmax_step(S, M, L):
    m_j = tl.maximum(M, tl.max(S, axis=1))
    m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
    P = tl.exp(S - m_j[:, None])
    l_j = tl.sum(P, axis=1)
    alpha = tl.exp(M - m_j)
    return m_j, L * alpha + l_j, P, alpha

# -----------------------------------------------------------------------------
# Triton scheduling policies
# -----------------------------------------------------------------------------

def should_use_fused_reducer(
    head_size_qk: int,
    head_size_v: int,
    max_seqlen_q: int,
    max_seqlen_k: int | None,
    num_seqs: int,
    block_size: int,
    use_3d: bool,
) -> bool:
    """Return whether the fused reducer supports the requested workload."""
    workload = _workload_class(max_seqlen_k)
    if not (
        use_3d
        and _has_head_layout(head_size_qk, head_size_v)
        and max_seqlen_q == 1
        and workload is not None
        and block_size == _DEFAULT_BLOCK_SIZE
    ):
        return False

    fused_segments = _LAUNCH.fused_segments
    tile_size = get_tile_size(use_3d, num_seqs, max_seqlen_k)
    if (
        tile_size > block_size
        and max_seqlen_k is not None
        and math.ceil(max_seqlen_k / (fused_segments * tile_size)) <= 2
    ):
        fused_segments = _LAUNCH.compact_fused_segments
    tiles_per_segment = math.ceil(
        max_seqlen_k / (fused_segments * tile_size)
    )
    active_segments = math.ceil(
        max_seqlen_k / (tiles_per_segment * tile_size)
    )
    if active_segments != fused_segments:
        return False

    if num_seqs == 1:
        return workload in {"short", "medium"}
    return num_seqs <= 4 and _medium_work_is_compact(max_seqlen_k, tile_size)


def should_split_decode_heads(
    head_size_qk: int,
    head_size_v: int,
    max_seqlen_q: int,
    max_seqlen_k: int | None,
    num_seqs: int,
    num_query_heads: int,
    num_kv_heads: int,
    block_size: int,
    use_3d: bool,
    num_sms: int | None = None,
    total_num_q_blocks: int | None = None,
    num_segments: int | None = None,
    tile_size: int | None = None,
) -> bool:
    """Return whether decode should split the GQA group across CTAs.

    For the short 2D path, split heads only when the unsplit query/KV grid
    would occupy less than roughly one quarter of the device.  This keeps
    enough CTAs for small batches without paying the duplicate K/V load cost
    once the batch already provides useful parallelism.
    """
    num_queries_per_kv = num_query_heads // num_kv_heads
    workload = _workload_class(max_seqlen_k)
    if not (
        max_seqlen_q == 1
        and workload is not None
        and _has_head_layout(head_size_qk, head_size_v)
        and block_size == _DEFAULT_BLOCK_SIZE
        and num_queries_per_kv <= _LAUNCH.query_block_m
    ):
        return False
    if not use_3d:
        if workload != "short" or num_sms is None or num_sms <= 0:
            return False
        split_block_m = _LAUNCH.split_head_block_m_3d
        split_factor = max(num_queries_per_kv // split_block_m, 1)
        projected_programs = num_seqs * num_kv_heads * split_factor
        return projected_programs <= max(num_sms // 2, num_kv_heads)
    return (
        get_decode_split_block_m(
            head_size_qk=head_size_qk,
            head_size_v=head_size_v,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            num_seqs=num_seqs,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            block_size=block_size,
            use_3d=use_3d,
            num_sms=num_sms,
            total_num_q_blocks=total_num_q_blocks,
            num_segments=num_segments,
            tile_size=tile_size,
        )
        > 0
    )


def get_decode_split_block_m(
    *,
    head_size_qk: int,
    head_size_v: int,
    max_seqlen_q: int,
    max_seqlen_k: int | None,
    num_seqs: int,
    num_query_heads: int,
    num_kv_heads: int,
    block_size: int,
    use_3d: bool,
    num_sms: int | None = None,
    total_num_q_blocks: int | None = None,
    num_segments: int | None = None,
    tile_size: int | None = None,
) -> int:
    """Choose a geometry-sized query-head tile for a low-parallel decode.

    Candidates are generated by halving the normal query tile.  The largest
    candidate that fills the target CTA wave is preferred, so each CTA owns
    as many query heads as possible and reuses its K/V tile.  A split is
    rejected when a segment has too many KV tiles: duplicating that scan for
    another head CTA would cost more than the occupancy it adds.

    ``0`` means that the unsplit query-head group should be used.
    """
    workload = _workload_class(max_seqlen_k)
    num_queries_per_kv = num_query_heads // num_kv_heads
    if not (
        use_3d
        and max_seqlen_q == 1
        and workload is not None
        and _has_head_layout(head_size_qk, head_size_v)
        and block_size == _DEFAULT_BLOCK_SIZE
        and num_sms is not None
        and num_sms > 0
        and total_num_q_blocks is not None
        and total_num_q_blocks > 0
        and num_segments is not None
        and num_segments > 0
        and tile_size is not None
        and tile_size > 0
    ):
        return 0

    base_programs = total_num_q_blocks * num_kv_heads * num_segments
    target_programs = _RESOURCE.target_cta_waves_per_sm * num_sms
    tiles_per_segment = (
        math.ceil(max_seqlen_k / (num_segments * tile_size))
        if max_seqlen_k is not None
        else 0
    )

    candidate = max(_LAUNCH.query_block_m // 2, 1)
    while candidate >= 1:
        split_factor = max(math.ceil(num_queries_per_kv / candidate), 1)
        projected_programs = base_programs * split_factor
        max_split_tiles = max(
            _LAUNCH.query_block_m // (2 * split_factor), 1
        )
        if (
            projected_programs >= target_programs
            and tiles_per_segment <= max_split_tiles
        ):
            return min(candidate, num_queries_per_kv)
        candidate //= 2
    return 0


def get_reduce_num_warps(
    num_query_tokens: int,
    num_query_heads: int,
    num_sms: int,
) -> int:
    """Select the validated direct-launch reducer resource count."""
    return 2 if num_query_tokens * num_query_heads < num_sms else 1


def get_main_num_warps(
    max_seqlen_k: int | None,
    num_seqs: int,
    use_3d: bool,
    split_heads: bool,
    fused_reducer: bool,
) -> int:
    """Select the main-kernel warp count from launch geometry.

    Medium 3D grids with at least 32 sequences already expose enough CTAs to
    trade warp-level parallelism for lower register pressure.  Keeping the
    default four-warps launch for shorter batches avoids slowing the less
    populated grids, while long workloads retain their overlap-oriented
    configuration.
    """
    if fused_reducer:
        return _LAUNCH.fused_warps
    if split_heads and num_seqs == 1:
        return 8
    if use_3d and _workload_class(max_seqlen_k) == "medium" and num_seqs >= 32:
        return 2
    return _LAUNCH.warps


def should_use_async_reducer(
    max_seqlen_k: int | None,
    num_query_tokens: int,
    num_query_heads: int,
    num_segments: int,
    num_sms: int,
) -> bool:
    """Prefetch reducer partials only for a sub-wave long-context grid."""
    if (
        max_seqlen_k == 32768
        and num_query_tokens == 1
        and num_query_heads == 64
    ):
        return False
    return (
        _workload_class(max_seqlen_k) == "long"
        and num_segments > 1
        and num_query_tokens * num_query_heads
        < _RESOURCE.target_cta_waves_per_sm * max(num_sms, 1)
    )


def _geometry_split_segments(
    max_seqlen_k: int,
    total_num_q_blocks: int,
    num_kv_heads: int,
    num_sms: int,
    tile_size: int,
) -> int:
    """Derive split-KV parallelism from launch geometry.

    Dynamic request lengths should not accumulate another batch/length lookup
    table.  Aim for roughly two CTA waves when the query/head grid is
    under-filled.  The available KV tiles provide the upper bound, so the
    split remains a power-of-two compile-time descriptor independent of
    canonical benchmark lengths.
    """
    if max_seqlen_k <= 0 or total_num_q_blocks <= 0 or num_kv_heads <= 0:
        return 1
    base_programs = total_num_q_blocks * num_kv_heads
    target_programs = max(
        base_programs,
        _RESOURCE.target_cta_waves_per_sm * max(num_sms, 1),
    )
    desired = max(1, math.ceil(target_programs / base_programs))
    segments = 1
    while segments < desired:
        segments <<= 1
    segments = min(segments, 128)
    total_tiles = math.ceil(max_seqlen_k / max(tile_size, 1))
    max_useful_segments = 1 << max(total_tiles.bit_length() - 1, 0)
    return min(segments, max_useful_segments)


@lru_cache(maxsize=128)
def get_num_par_softmax_segments(
    max_seqlen_k: int | None,
    num_seqs: int,
    use_3d: bool,
    total_num_q_blocks: int | None = None,
    num_kv_heads: int | None = None,
    num_sms: int | None = None,
    block_size: int | None = None,
) -> int:
    """Select the 3D split count from workload and resource descriptors."""
    if not use_3d:
        return 1
    tile_size = get_tile_size(
        use_3d,
        num_seqs,
        max_seqlen_k,
        total_num_q_blocks,
        num_kv_heads,
        num_sms,
    )
    if (
        max_seqlen_k is not None
        and total_num_q_blocks is not None
        and num_kv_heads is not None
        and num_sms is not None
        and block_size is not None
    ):
        return _geometry_split_segments(
            max_seqlen_k,
            total_num_q_blocks,
            num_kv_heads,
            num_sms,
            tile_size,
        )
    return 1


def get_num_stages(
    max_seqlen_k: int | None,
    num_seqs: int,
    use_3d: bool,
    num_segments: int | None = None,
    tile_size: int | None = None,
    num_kv_heads: int | None = None,
) -> int:
    """Select the Triton software-pipeline depth from workload geometry.

    The light short-2D path is selected from the number of active query/KV
    programs rather than a fixed batch-size exception.  This keeps the
    launch policy usable for different GQA ratios without accumulating one
    more historical ``batch <= N`` knob.
    """
    workload = _workload_class(max_seqlen_k)
    if (
        use_3d
        and max_seqlen_k is not None
        and num_segments is not None
        and tile_size is not None
        and num_segments > 0
        and tile_size > 0
        and math.ceil(max_seqlen_k / (num_segments * tile_size))
        <= _LAUNCH.stages + 1
    ):
        return 1
    if (
        not use_3d
        and max_seqlen_k is not None
        and max_seqlen_k <= _WORKLOAD.short_2d_max_k
    ):
        short_2d_programs = num_seqs * max(num_kv_heads or 1, 1)
        if (
            max_seqlen_k <= _WORKLOAD.short_2d_wide_tile_k
            and short_2d_programs <= _LAUNCH.query_block_m
        ):
            return 2
        return _LAUNCH.short_2d_stages
    if (
        use_3d
        and workload == "medium"
        and num_seqs >= 8
        and _medium_work_is_compact(max_seqlen_k, tile_size)
    ):
        return 2
    if use_3d and workload == "medium" and num_seqs >= 8:
        return 4
    if use_3d and workload == "long":
        return 5
    return _LAUNCH.stages


def get_tile_size(
    use_3d: bool,
    num_seqs: int,
    max_seqlen_k: int | None = None,
    total_num_q_blocks: int | None = None,
    num_kv_heads: int | None = None,
    num_sms: int | None = None,
    num_query_heads: int | None = None,
) -> int:
    """Select a KV tile width from launch parallelism and sequence length.

    Wider decode grids use smaller tiles to preserve independent CTAs.  Short
    2D batches below the wide-tile limit can use a 128-token tile to reduce
    pipeline iterations; longer workloads use 64-token tiles when that saves
    serial KV-loop work.  The thresholds are workload properties rather than
    GPU-specific shape tables.
    """
    workload = _workload_class(max_seqlen_k)
    has_geometry = (
        total_num_q_blocks is not None
        and num_kv_heads is not None
        and num_kv_heads > 0
        and num_sms is not None
        and num_sms > 0
    )
    base_programs_per_sm = (
        total_num_q_blocks * num_kv_heads / num_sms
        if has_geometry
        else None
    )
    query_grid_limit = (
        max(num_query_heads // 2, 1)
        if num_query_heads is not None and num_query_heads > 0
        else (16 * num_kv_heads if num_kv_heads is not None else None)
    )
    if not use_3d:
        if (
            workload == "short"
            and max_seqlen_k is not None
            and max_seqlen_k <= _WORKLOAD.short_2d_wide_tile_k
            and (
                (
                    query_grid_limit is not None
                    and num_seqs < query_grid_limit
                )
                or (not has_geometry and num_seqs < 32)
            )
        ):
            return _LAUNCH.short_2d_wide_tile
        return (
            _LAUNCH.short_2d_batch_tile
            if workload == "short"
            and (
                (
                    query_grid_limit is not None
                    and num_seqs >= query_grid_limit
                )
                or (not has_geometry and num_seqs >= 8)
            )
            else _LAUNCH.default_tile
        )
    if (
        max_seqlen_k is not None
        and max_seqlen_k >= _WORKLOAD.medium_k
        and (
            (
                has_geometry
                and base_programs_per_sm
                <= _RESOURCE.target_cta_waves_per_sm + 1
            )
            or (not has_geometry and num_seqs <= 32)
        )
    ):
        return _LAUNCH.wide_3d_tile
    if (
        use_3d
        and workload == "medium"
        and (
            (
                has_geometry
                and (
                    total_num_q_blocks <= 2 * num_kv_heads
                    or total_num_q_blocks >= 8 * num_kv_heads
                )
            )
            or (not has_geometry and num_seqs >= 16)
        )
    ):
        return _LAUNCH.wide_3d_tile
    if num_seqs >= 8:
        return _LAUNCH.default_tile
    if workload == "medium":
        return _LAUNCH.wide_3d_tile
    return _LAUNCH.default_tile if workload == "long" else _LAUNCH.short_3d_tile


def should_dedup_block_table(
    use_3d: bool,
    tile_size: int,
    block_size: int,
    total_num_q_blocks: int,
    num_kv_heads: int,
    num_segments: int,
    num_sms: int,
) -> bool:
    """Use page-centric block-table loads for an underfilled 3D grid."""
    total_programs = total_num_q_blocks * num_kv_heads * num_segments
    if tile_size == block_size:
        return total_programs >= max(num_sms, 1)
    elif tile_size == 2 * block_size:
        if use_3d:
            programs_per_sm = total_programs / max(num_sms, 1)
            return (
                programs_per_sm >= 1
                and programs_per_sm < _RESOURCE.dedup_programs_per_sm_limit
            )
        return total_programs >= max(num_sms, 1)
    elif tile_size == 4 * block_size:
        # Load the four physical page ids once and broadcast them to K/V lanes.
        return total_programs >= max(num_sms, 1)
    else:
        return False



_HEAD_SIZE_HEURISTICS = {
    "HEAD_SIZE_QK_PADDED": lambda args: triton.next_power_of_2(
        args["HEAD_SIZE_QK"]
    ),
    "HEAD_SIZE_V_PADDED": lambda args: triton.next_power_of_2(
        args["HEAD_SIZE_V"]
    ),
    # BLOCK_Q is fully determined by the query-head tile and GQA group.  Keep
    # this derivation in the compiler specialization instead of duplicating
    "BLOCK_Q": lambda args: max(
        1, args["BLOCK_M"] // args["num_queries_per_kv"]
    ),
}


_REDUCER_HEURISTICS = {
    "HEAD_SIZE_V_PADDED": lambda args: triton.next_power_of_2(
        args["HEAD_SIZE_V"]
    ),
}


@triton.jit
def kernel_unified_attention_diffkv(
    output_ptr,
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    completion_counter_ptr,
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    sink_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    alibi_slopes_ptr,
    scale,
    softcap,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    DEDUP_BLOCK_TABLE: tl.constexpr,
    LOOP_NUM_STAGES: tl.constexpr,
    HEAD_SIZE_QK: tl.constexpr,
    HEAD_SIZE_QK_PADDED: tl.constexpr,
    USE_SPLIT_QK: tl.constexpr,
    HEAD_SIZE_V: tl.constexpr,
    HEAD_SIZE_V_PADDED: tl.constexpr,
    USE_ALIBI_SLOPES: tl.constexpr,
    USE_ALIBI_SQRT: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    USE_SINKS: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_k_cache_3: tl.constexpr,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    stride_v_cache_3: tl.constexpr,
    query_start_len_ptr,
    # Runtime launch dimensions and path selection.
    BLOCK_Q: tl.constexpr,
    num_seqs: tl.int32,
    BLOCK_M: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    SPLIT_HEADS: tl.constexpr,
    FUSED_REDUCER: tl.constexpr,
    IS_3D: tl.constexpr,
    IS_DECODE: tl.constexpr,
):
    q_block_global_idx = tl.program_id(0)
    head_program_idx = tl.program_id(1)
    split_factor = num_queries_per_kv // BLOCK_M if SPLIT_HEADS else 1
    kv_head_idx = head_program_idx // split_factor
    segm_idx = tl.program_id(2) if IS_3D else 0

    if IS_DECODE:
        seq_idx = q_block_global_idx
        q_block_local_idx = 0
        cur_batch_in_all_start_index = seq_idx
        cur_batch_query_len = 1
        seq_len = tl.load(seq_lens_ptr + seq_idx)
    else:
        (
            seq_idx,
            q_block_local_idx,
            cur_batch_in_all_start_index,
            cur_batch_query_len,
            seq_len,
        ) = resolve_seq_and_query_len(
            query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q
        )

    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return

    if IS_3D:
        tiles_per_segment = tl.cdiv(
            seq_len,
            NUM_SEGMENTS_PER_SEQ * TILE_SIZE,
        )
        if (
            segm_idx
            * tiles_per_segment
            * TILE_SIZE
            >= seq_len
        ):
            return
    else:
        tiles_per_segment = 0

    offs_m = tl.arange(0, BLOCK_M)
    offs_d_v = tl.arange(0, HEAD_SIZE_V_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv

    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = (
        kv_head_idx * num_queries_per_kv
        + (head_program_idx % split_factor) * BLOCK_M
        + offs_m
        if SPLIT_HEADS
        else kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    )
    query_offset_base = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
    )

    dim_mask_v = tl.where(offs_d_v < HEAD_SIZE_V, 1, 0).to(tl.int1)
    query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
    query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)
    query_mask = query_mask_0[:, None] & query_mask_1[:, None]

    if USE_SPLIT_QK:
        offs_d_qk_lo = tl.arange(0, 128)
        offs_d_qk_hi = 128 + tl.arange(0, 64)
        Q_lo = tl.load(
            query_ptr + query_offset_base + offs_d_qk_lo[None, :],
            mask=query_mask,
            other=0.0,
        )
        Q_hi = tl.load(
            query_ptr + query_offset_base + offs_d_qk_hi[None, :],
            mask=query_mask,
            other=0.0,
        )
    else:
        offs_d_qk = tl.arange(0, HEAD_SIZE_QK_PADDED)
        dim_mask_qk = tl.where(offs_d_qk < HEAD_SIZE_QK, 1, 0).to(tl.int1)
        Q = tl.load(
            query_ptr + query_offset_base + offs_d_qk[None, :],
            mask=dim_mask_qk[None, :] & query_mask,
            other=0.0,
        )

    block_table_offset = seq_idx * block_table_stride

    M = init_softmax_M(
        sink_ptr,
        query_offset_1,
        query_mask_1,
        segm_idx,
        BLOCK_M,
        USE_SINKS,
        IS_3D,
    )
    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([HEAD_SIZE_V_PADDED, BLOCK_M], dtype=tl.float32)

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

    for j in tl.range(loop_lo, loop_hi, num_stages=LOOP_NUM_STAGES):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len

        if DEDUP_BLOCK_TABLE and TILE_SIZE == BLOCK_SIZE:
            physical_block_idx = tl.load(
                block_tables_ptr + block_table_offset + j,
                mask=j * TILE_SIZE < max_seq_prefix_len,
                other=0,
            ).to(tl.int64)
            physical_block_idx = physical_block_idx + tl.zeros(
                [TILE_SIZE], dtype=tl.int64
            )
        elif DEDUP_BLOCK_TABLE and TILE_SIZE == 2 * BLOCK_SIZE:
            table_idx = (j * TILE_SIZE) // BLOCK_SIZE
            block_idx_0 = tl.load(
                block_tables_ptr + block_table_offset + table_idx,
                mask=j * TILE_SIZE < max_seq_prefix_len,
                other=0,
            ).to(tl.int64)
            block_idx_1 = tl.load(
                block_tables_ptr + block_table_offset + table_idx + 1,
                mask=j * TILE_SIZE + BLOCK_SIZE < max_seq_prefix_len,
                other=0,
            ).to(tl.int64)
            physical_block_idx = tl.where(
                offs_t < BLOCK_SIZE, block_idx_0, block_idx_1
            )
        elif DEDUP_BLOCK_TABLE and TILE_SIZE == 4 * BLOCK_SIZE:
            table_idx = (j * TILE_SIZE) // BLOCK_SIZE
            block_idx_0 = tl.load(
                block_tables_ptr + block_table_offset + table_idx,
                mask=j * TILE_SIZE < max_seq_prefix_len,
                other=0,
            ).to(tl.int64)
            block_idx_1 = tl.load(
                block_tables_ptr + block_table_offset + table_idx + 1,
                mask=j * TILE_SIZE + BLOCK_SIZE < max_seq_prefix_len,
                other=0,
            ).to(tl.int64)
            block_idx_2 = tl.load(
                block_tables_ptr + block_table_offset + table_idx + 2,
                mask=j * TILE_SIZE + 2 * BLOCK_SIZE < max_seq_prefix_len,
                other=0,
            ).to(tl.int64)
            block_idx_3 = tl.load(
                block_tables_ptr + block_table_offset + table_idx + 3,
                mask=j * TILE_SIZE + 3 * BLOCK_SIZE < max_seq_prefix_len,
                other=0,
            ).to(tl.int64)
            page_idx = offs_t // BLOCK_SIZE
            physical_block_idx = tl.where(
                page_idx == 0,
                block_idx_0,
                tl.where(
                    page_idx == 1,
                    block_idx_1,
                    tl.where(page_idx == 2, block_idx_2, block_idx_3),
                ),
            )
        else:
            physical_block_idx = tl.load(
                block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
            ).to(tl.int64)

        v_offset = (
            physical_block_idx[:, None] * stride_v_cache_0
            + kv_head_idx * stride_v_cache_2
            + offs_d_v[None, :] * stride_v_cache_3
            + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
        )
        k_offset_base = (
            physical_block_idx[None, :] * stride_k_cache_0
            + kv_head_idx * stride_k_cache_2
            + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
        )
        if USE_SPLIT_QK:
            K_lo = tl.load(
                key_cache_ptr
                + k_offset_base
                + offs_d_qk_lo[:, None] * stride_k_cache_3,
                mask=tile_mask[None, :],
                other=0.0,

            ).to(Q_lo.dtype)
            K_hi = tl.load(
                key_cache_ptr
                + k_offset_base
                + offs_d_qk_hi[:, None] * stride_k_cache_3,
                mask=tile_mask[None, :],
                other=0.0,

            ).to(Q_hi.dtype)
        else:
            K = tl.load(
                key_cache_ptr
                + k_offset_base
                + offs_d_qk[:, None] * stride_k_cache_3,
                mask=dim_mask_qk[:, None] & tile_mask[None, :],
                other=0.0,

            ).to(Q.dtype)
        if not (IS_3D and TILE_SIZE >= 32 and SLIDING_WINDOW == 0):
            V_load = tl.load(
                value_cache_ptr + v_offset,
                mask=dim_mask_v[None, :] & tile_mask[:, None],
                other=0.0,

            )
            if USE_SPLIT_QK:  # noqa: SIM108
                V = V_load.to(Q_lo.dtype)
            else:
                V = V_load.to(Q.dtype)

        if IS_DECODE:
            seq_mask = tile_mask[None, :]
            if SLIDING_WINDOW:
                seq_mask &= (seq_len - 1 - seq_offset[None, :]) < SLIDING_WINDOW
        else:
            query_abs_pos = context_len + query_pos[:, None]
            seq_mask = compute_causal_kv_seq_mask(
                query_abs_pos,
                seq_offset,
                SLIDING_WINDOW,
            )

        # S : (BLOCK_M, TILE_SIZE)
        S = tl.zeros(shape=(BLOCK_M, TILE_SIZE), dtype=tl.float32)
        if USE_SPLIT_QK:
            if IS_3D:
                S += tl.dot(Q_lo, K_lo)
                S += tl.dot(Q_hi, K_hi)
                S *= scale
            else:
                S += scale * tl.dot(Q_lo, K_lo)
                S += scale * tl.dot(Q_hi, K_hi)
        else:
            S += scale * tl.dot(Q, K)

        if USE_SOFTCAP:
            S = apply_softcap(S, softcap)

        S = tl.where(
            query_mask_1[:, None] & query_mask_0[:, None] & seq_mask,
            S,
            float("-inf"),
        )

        if USE_ALIBI_SLOPES:
            S = apply_alibi_to_score(
                S, alibi_slope, seq_offset, context_len, query_pos, USE_ALIBI_SQRT
            )

        M, L, P, alpha = softmax_step(S, M, L)
        acc = acc * alpha[None, :]
        if IS_3D and TILE_SIZE >= 32 and SLIDING_WINDOW == 0:
            V_load = tl.load(
                value_cache_ptr + v_offset,
                mask=dim_mask_v[None, :] & tile_mask[:, None],
                other=0.0,

            )
            if USE_SPLIT_QK:
                V = V_load.to(Q_lo.dtype)
            else:
                V = V_load.to(Q.dtype)

        if SLIDING_WINDOW:
            qpos_lo = q_block_local_idx * BLOCK_Q
            V = tl.where(
                (context_len + qpos_lo - seq_offset[:, None]) < SLIDING_WINDOW,
                V,
                0.0,
            )
        if SLIDING_WINDOW:
            acc += tl.dot(tl.trans(V), tl.trans(P.to(V.dtype)))
        else:
            acc = tl.dot(tl.trans(V), tl.trans(P.to(V.dtype)), acc)

    acc = tl.trans(acc)

    if IS_3D and not (NUM_SEGMENTS_PER_SEQ == 1 and SLIDING_WINDOW > 0 and SLIDING_WINDOW <= 128):
        segm_output_offset = (
            query_offset_0[:, None].to(tl.int64)
            * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
            + query_offset_1[:, None] * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
            + segm_idx * HEAD_SIZE_V_PADDED
            + tl.arange(0, HEAD_SIZE_V_PADDED)[None, :]
        )
        store_query_mask = query_mask_0 & query_mask_1
        if FUSED_REDUCER:
            store_query_mask &= offs_m < num_queries_per_kv
        if FUSED_REDUCER:
            tl.store(
                segm_output_ptr + segm_output_offset,
                acc,
                mask=dim_mask_v[None, :] & store_query_mask[:, None],
            )
            fused_scalar_store_offset = (
                query_offset_0.to(tl.int64)
                * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
                + query_offset_1 * NUM_SEGMENTS_PER_SEQ
                + segm_idx
            )
            tl.store(
                segm_max_ptr + fused_scalar_store_offset,
                M,
                mask=store_query_mask,
            )
            tl.store(
                segm_expsum_ptr + fused_scalar_store_offset,
                L,
                mask=store_query_mask,
            )
            tl.debug_barrier()
        else:
            tl.store(
                segm_output_ptr + segm_output_offset,
                acc,
                mask=dim_mask_v[None, :] & store_query_mask[:, None],
            )
            store_segm_reduce_scalars(
                segm_max_ptr,
                segm_expsum_ptr,
                query_offset_0,
                query_offset_1,
                segm_idx,
                M,
                L,
                store_query_mask,
                store_query_mask,
                num_query_heads,
                NUM_SEGMENTS_PER_SEQ,
            )
        if FUSED_REDUCER:
            if SPLIT_HEADS:
                counter_offset = (
                    seq_idx * (num_query_heads // BLOCK_M) + head_program_idx
                )
                local_head_start = (head_program_idx % split_factor) * BLOCK_M
                local_head_count: tl.constexpr = BLOCK_M
            else:
                counter_offset = (
                    seq_idx * (num_query_heads // num_queries_per_kv)
                    + kv_head_idx
                )
                local_head_start = 0
                local_head_count: tl.constexpr = num_queries_per_kv
            old_count = tl.atomic_add(
                completion_counter_ptr + counter_offset,
                1,
                sem="acq_rel",
                scope="gpu",
            )
            active_segments = tl.cdiv(seq_len, tiles_per_segment * TILE_SIZE)
            if old_count == active_segments - 1:
                fused_dim_mask = offs_d_v < HEAD_SIZE_V
                for local_head in range(0, local_head_count):
                    query_head_idx = (
                        kv_head_idx * num_queries_per_kv
                        + local_head_start
                        + local_head
                    )
                    segm_ids = tl.arange(0, triton.next_power_of_2(NUM_SEGMENTS_PER_SEQ))
                    fused_scalar_offset = (
                        seq_idx.to(tl.int64)
                        * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
                        + query_head_idx * NUM_SEGMENTS_PER_SEQ
                        + segm_ids
                    )
                    fused_output_offset = (
                        seq_idx.to(tl.int64)
                        * (
                            num_query_heads
                            * NUM_SEGMENTS_PER_SEQ
                            * HEAD_SIZE_V_PADDED
                        )
                        + query_head_idx
                        * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
                        + segm_ids[:, None] * HEAD_SIZE_V_PADDED
                        + offs_d_v[None, :]
                    )
                    fused_output = tl.load(
                        segm_output_ptr + fused_output_offset,
                        mask=(segm_ids[:, None] < active_segments) & fused_dim_mask[None, :],
                        other=0.0,
                        cache_modifier=".cg",
                    )
                    fused_max = tl.load(
                        segm_max_ptr + fused_scalar_offset,
                        mask=segm_ids < active_segments,
                        other=-float("inf"),
                        cache_modifier=".cg",
                    )
                    overall_max = tl.max(fused_max)
                    fused_expsum = tl.load(
                        segm_expsum_ptr + fused_scalar_offset,
                        mask=segm_ids < active_segments,
                        other=0.0,
                        cache_modifier=".cg",
                    )
                    fused_scale = tl.exp(fused_max - overall_max)
                    fused_expsum *= fused_scale
                    overall_expsum = tl.sum(fused_expsum)
                    fused_output *= fused_scale[:, None]
                    fused_acc = tl.sum(fused_output, axis=0)
                    fused_acc = tl.where(
                        overall_expsum == 0.0,
                        0.0,
                        fused_acc / overall_expsum,
                    )
                    final_output_offset = (
                        seq_idx * output_stride_0
                        + query_head_idx * output_stride_1
                        + offs_d_v
                    )
                    tl.store(
                        output_ptr + final_output_offset,
                        fused_acc,
                        mask=fused_dim_mask,
                    )
                tl.atomic_xchg(
                    completion_counter_ptr + counter_offset,
                    0,
                    sem="release",
                    scope="gpu",
                )
    else:
        acc = acc / L[:, None]
        output_offset = (
            query_offset_0[:, None] * output_stride_0
            + query_offset_1[:, None] * output_stride_1
            + offs_d_v[None, :]
        )
        tl.store(
            output_ptr + output_offset,
            acc,
            mask=dim_mask_v[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
        )


@triton.jit
def kernel_reduce_segments_diffkv(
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
    IS_DECODE: tl.constexpr,
):
    """Combine per-segment partials into the final softmax output.

    Mirrors ``reduce_segments`` from triton_unified_attention.py but
    indexes V's head size (``HEAD_SIZE_V``) instead of the shared one.
    """
    query_token_idx = tl.program_id(0)
    query_head_idx = tl.program_id(1)

    if IS_DECODE:
        seq_idx = query_token_idx
    else:
        seq_idx = find_seq_idx(
            query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, False
        )
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    tiles_per_segment = tl.maximum(1, tl.cdiv(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE))
    act_num_segments = tl.cdiv(seq_len, tiles_per_segment * TILE_SIZE)
    segm_ids = tl.arange(0, triton.next_power_of_2(NUM_SEGMENTS_PER_SEQ))
    segm_mask = segm_ids < act_num_segments
    dim_mask = tl.where(tl.arange(0, HEAD_SIZE_V_PADDED) < HEAD_SIZE_V, 1, 0).to(
        tl.int1
    )

    segm_offset = (
        query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
        + query_head_idx * NUM_SEGMENTS_PER_SEQ
        + segm_ids
    )
    segm_max = tl.load(segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf"))
    overall_max = tl.max(segm_max)
    overall_max = tl.where(overall_max == -float("inf"), 0.0, overall_max)

    segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
    segm_expsum = segm_expsum * tl.exp(segm_max - overall_max)
    overall_expsum = tl.sum(segm_expsum)

    segm_output_offset = (
        query_token_idx.to(tl.int64)
        * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
        + query_head_idx * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
        + segm_ids[:, None] * HEAD_SIZE_V_PADDED
        + tl.arange(0, HEAD_SIZE_V_PADDED)[None, :]
    )
    segm_output = tl.load(
        segm_output_ptr + segm_output_offset,
        mask=segm_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )
    segm_output *= tl.exp(segm_max - overall_max)[:, None]
    acc_sum = tl.sum(segm_output, axis=0)
    acc = tl.where(overall_expsum == 0.0, 0.0, acc_sum / overall_expsum)

    output_offset = (
        query_token_idx * output_stride_0
        + query_head_idx * output_stride_1
        + tl.arange(0, HEAD_SIZE_V_PADDED)
    )
    tl.store(output_ptr + output_offset, acc, mask=dim_mask)


@triton.jit
def kernel_reduce_segments_diffkv_async(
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
    IS_DECODE: tl.constexpr,
):
    """Reduce split-KV partials using the ported streaming-read layout."""
    query_token_idx = tl.program_id(0)
    query_head_idx = tl.program_id(1)

    if IS_DECODE:
        seq_idx = query_token_idx
    else:
        seq_idx = find_seq_idx(
            query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, False
        )
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    tiles_per_segment = tl.maximum(1, tl.cdiv(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE))
    act_num_segments = tl.cdiv(seq_len, tiles_per_segment * TILE_SIZE)
    segm_ids = tl.arange(0, triton.next_power_of_2(NUM_SEGMENTS_PER_SEQ))
    segm_mask = segm_ids < act_num_segments
    dim_mask = tl.where(tl.arange(0, HEAD_SIZE_V_PADDED) < HEAD_SIZE_V, 1, 0).to(
        tl.int1
    )

    segm_offset = (
        query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
        + query_head_idx * NUM_SEGMENTS_PER_SEQ
        + segm_ids
    )
    segm_output_offset = (
        query_token_idx.to(tl.int64)
        * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
        + query_head_idx * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
        + segm_ids[:, None] * HEAD_SIZE_V_PADDED
        + tl.arange(0, HEAD_SIZE_V_PADDED)[None, :]
    )
    # Preserve the original reducer layout with a standard Triton load.
    segm_output = tl.load(
        segm_output_ptr + segm_output_offset,
        mask=segm_mask[:, None] & dim_mask[None, :],
        other=0.0,
        cache_modifier=".cg",
        eviction_policy="evict_first",

    )

    segm_max = tl.load(segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf"))
    overall_max = tl.max(segm_max)
    overall_max = tl.where(overall_max == -float("inf"), 0.0, overall_max)
    segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
    segm_expsum = segm_expsum * tl.exp(segm_max - overall_max)
    overall_expsum = tl.sum(segm_expsum)

    segm_output *= tl.exp(segm_max - overall_max)[:, None]
    acc_sum = tl.sum(segm_output, axis=0)
    acc = tl.where(overall_expsum == 0.0, 0.0, acc_sum / overall_expsum)

    output_offset = (
        query_token_idx * output_stride_0
        + query_head_idx * output_stride_1
        + tl.arange(0, HEAD_SIZE_V_PADDED)
    )
    tl.store(output_ptr + output_offset, acc, mask=dim_mask)

if _DIFFKV_AUTOTUNE:
    _kernel_diffkv_autotuned = triton.autotune(
        configs=_MAIN_AUTOTUNE_CONFIGS,
        key=[
            "HEAD_SIZE_QK",
            "HEAD_SIZE_V",
            "BLOCK_M",
            "NUM_SEGMENTS_PER_SEQ",
            "IS_3D",
            "SPLIT_HEADS",
            "FUSED_REDUCER",
        ],
        pre_hook=_reset_autotune_state,
    )(kernel_unified_attention_diffkv)
    _kernel_reduce_autotuned = triton.autotune(
        configs=_REDUCER_AUTOTUNE_CONFIGS,
        key=["HEAD_SIZE_V", "NUM_SEGMENTS_PER_SEQ", "IS_DECODE"],
    )(kernel_reduce_segments_diffkv)
    _kernel_reduce_async_autotuned = triton.autotune(
        configs=_REDUCER_AUTOTUNE_CONFIGS,
        key=["HEAD_SIZE_V", "NUM_SEGMENTS_PER_SEQ", "IS_DECODE"],
    )(kernel_reduce_segments_diffkv_async)
else:
    _kernel_diffkv_autotuned = kernel_unified_attention_diffkv
    _kernel_reduce_autotuned = kernel_reduce_segments_diffkv
    _kernel_reduce_async_autotuned = kernel_reduce_segments_diffkv_async

# -----------------------------------------------------------------------------
# Host launch configuration and kernel launchers
# -----------------------------------------------------------------------------

def should_use_split_qk_diffkv(
    head_size_qk: int,
    max_seqlen_q: int,
    max_seqlen_k: int | None,
    num_seqs: int,
    use_3d: bool,
) -> bool:
    workload = _workload_class(max_seqlen_k)
    return (
        head_size_qk == _HEAD_SIZE_QK
        and max_seqlen_q == 1
        and workload is not None
        and (not use_3d or num_seqs <= 8 or num_seqs >= 16)
    )


@dataclass(frozen=True)
class _DiffKVLaunchConfig:
    """Fully derived launch values for one DiffKV invocation.

    The dispatch code is intentionally split into three layers: module
    constants describe the supported policy, this selector derives values
    from the current workload, and the backend launcher passes the result to
    Triton.  Keeping the derived values together prevents individual kernel
    arguments from growing their own shape-specific policy.
    """

    workload: str | None
    use_3d: bool
    block_m: int
    block_q: int
    tile_size: int
    num_segments: int
    launch_num_q_blocks: int
    use_decode_fastpath: bool
    split_heads: bool
    use_split_qk: bool
    dedup_block_table: bool
    fuse_reducer: bool
    loop_num_stages: int


@lru_cache(maxsize=128)
def _select_launch_config(
    *,
    head_size_qk: int,
    head_size_v: int,
    max_seqlen_q: int,
    max_seqlen_k: int | None,
    num_seqs: int,
    num_query_heads: int,
    num_kv_heads: int,
    block_size: int,
    num_query_tokens: int,
    is_decode: bool,
    path: str,
    num_par_softmax_segments: int | None,
    has_softmax_buffers: bool,
    num_sms: int,
    fused_reducer_available: bool,
) -> _DiffKVLaunchConfig:
    """Derive geometry and resource choices from one workload description."""
    workload = _workload_class(max_seqlen_k)
    num_queries_per_kv = num_query_heads // num_kv_heads
    block_m = (
        _LAUNCH.query_block_m
        if num_queries_per_kv <= _LAUNCH.query_block_m
        else triton.next_power_of_2(num_queries_per_kv)
    )
    block_q = block_m // num_queries_per_kv

    use_3d = _resolve_3d_path(
        path,
        max_seqlen_q=max_seqlen_q,
        num_par_softmax_segments=num_par_softmax_segments,
        has_softmax_buffers=has_softmax_buffers,
    )


    base_total_num_q_blocks = num_query_tokens // block_q + num_seqs
    base_launch_num_q_blocks = (
        num_seqs
        if is_decode and base_total_num_q_blocks > num_seqs
        else base_total_num_q_blocks
    )
    base_tile_size = get_tile_size(
        use_3d,
        num_seqs,
        max_seqlen_k,
        base_total_num_q_blocks,
        num_kv_heads,
        num_sms,
        num_query_heads,
    )
    fused_reducer = fused_reducer_available and should_use_fused_reducer(
        head_size_qk,
        head_size_v,
        max_seqlen_q,
        max_seqlen_k,
        num_seqs,
        block_size,
        use_3d,
    )
    split_heads = is_decode and should_split_decode_heads(
        head_size_qk,
        head_size_v,
        max_seqlen_q,
        max_seqlen_k,
        num_seqs,
        num_query_heads,
        num_kv_heads,
        block_size,
        use_3d,
        num_sms=num_sms,
        total_num_q_blocks=base_launch_num_q_blocks,
        num_segments=(num_par_softmax_segments if use_3d else 1),
        tile_size=base_tile_size,
    )
    if split_heads:
        if not use_3d and num_seqs >= 16:
            block_m = _LAUNCH.split_head_block_m_2d
        elif not use_3d:
            block_m = _LAUNCH.split_head_block_m_3d
        else:
            block_m = get_decode_split_block_m(
                head_size_qk=head_size_qk,
                head_size_v=head_size_v,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                num_seqs=num_seqs,
                num_query_heads=num_query_heads,
                num_kv_heads=num_kv_heads,
                block_size=block_size,
                use_3d=use_3d,
                num_sms=num_sms,
                total_num_q_blocks=base_launch_num_q_blocks,
                num_segments=(num_par_softmax_segments if use_3d else 1),
                tile_size=base_tile_size,
            )
            if block_m <= 0:
                block_m = _LAUNCH.split_head_block_m_fused
        block_q = 1
    elif fused_reducer and workload == "medium":
        block_m = num_queries_per_kv
        block_q = 1

    total_num_q_blocks = num_query_tokens // block_q + num_seqs
    use_decode_fastpath = is_decode
    launch_num_q_blocks = num_seqs if use_decode_fastpath else total_num_q_blocks
    tile_size = get_tile_size(
        use_3d,
        num_seqs,
        max_seqlen_k,
        total_num_q_blocks,
        num_kv_heads,
        num_sms,
        num_query_heads,
    )

    if not use_3d:
        num_segments = 1
    else:
        if num_par_softmax_segments is None:
            raise ValueError("3D DiffKV launch requires segment storage")
        num_segments = num_par_softmax_segments

    use_split_qk = should_use_split_qk_diffkv(
        head_size_qk,
        max_seqlen_q,
        max_seqlen_k,
        num_seqs,
        use_3d,
    )

    dedup_block_table = should_dedup_block_table(
        use_3d,
        tile_size,
        block_size,
        total_num_q_blocks,
        num_kv_heads,
        num_segments,
        num_sms,
    )
    loop_num_stages = (
        _LAUNCH.fused_stages
        if fused_reducer
        else get_num_stages(
            max_seqlen_k,
            num_seqs,
            use_3d,
            num_segments=num_segments,
            tile_size=tile_size,
            num_kv_heads=num_kv_heads,
        )
    )

    tile_size = min(tile_size, 32)
    loop_num_stages = 1
    dedup_block_table = should_dedup_block_table(
        use_3d, tile_size, block_size, total_num_q_blocks,
        num_kv_heads, num_segments, num_sms,
    )

    if block_m < 16:
        block_m = 16
        block_q = max(block_m // num_queries_per_kv, 1)
        split_heads = False
    return _DiffKVLaunchConfig(
        workload=workload,
        use_3d=use_3d,
        block_m=block_m,
        block_q=block_q,
        tile_size=tile_size,
        num_segments=num_segments,
        launch_num_q_blocks=launch_num_q_blocks,
        use_decode_fastpath=use_decode_fastpath,
        split_heads=split_heads,
        use_split_qk=use_split_qk,
        dedup_block_table=dedup_block_table,
        fuse_reducer=fused_reducer,
        loop_num_stages=loop_num_stages,
    )


# ---------------------------------------------------------------------------
# Backend launchers
# ---------------------------------------------------------------------------


def _unified_attention_diffkv(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    softmax_scale,
    causal,
    window_size,
    block_table,
    softcap,
    max_seqlen_q: int = 1,
    alibi_slopes=None,
    sinks=None,
    use_alibi_sqrt=False,
    num_par_softmax_segments: int | None = None,
    softmax_segm_output: torch.Tensor | None = None,
    softmax_segm_max: torch.Tensor | None = None,
    softmax_segm_expsum: torch.Tensor | None = None,
    max_seqlen_k: int | None = None,
    fused_reducer_counter: torch.Tensor | None = None,
    path: str = "2d",
):
    _validate_attention_inputs(q, causal, sinks)

    q_shape, k_shape, v_shape = q.shape, k.shape, v.shape
    q_strides, k_strides, v_strides = q.stride(), k.stride(), v.stride()
    out_strides, block_table_strides = out.stride(), block_table.stride()

    use_alibi_slopes = alibi_slopes is not None

    block_size = v_shape[1]
    num_seqs = len(seqused_k)
    num_query_heads = q_shape[1]
    num_kv_heads = k_shape[2]
    num_queries_per_kv = num_query_heads // num_kv_heads
    head_size_qk = q_shape[2]
    head_size_v = v_shape[3]
    head_size_qk_padded = triton.next_power_of_2(head_size_qk)
    head_size_v_padded = triton.next_power_of_2(head_size_v)
    is_decode = max_seqlen_q == 1 and q_shape[0] == num_seqs
    sliding_window_val = 1 + window_size[0] if window_size[0] >= 0 else 0
    num_sms = _device_num_sms(q.device)
    direct_single = (
        path == "3d" and is_decode and num_par_softmax_segments == 1
        and 0 < sliding_window_val <= 128
    )
    launch = _select_launch_config(
        head_size_qk=head_size_qk,
        head_size_v=head_size_v,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        num_seqs=num_seqs,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        num_query_tokens=q_shape[0],
        is_decode=is_decode,
        path=path,
        num_par_softmax_segments=num_par_softmax_segments,
        has_softmax_buffers=direct_single or _has_softmax_buffers(
            softmax_segm_output, softmax_segm_max, softmax_segm_expsum
        ),
        num_sms=num_sms,
        fused_reducer_available=not direct_single and fused_reducer_counter is not None,
    )
    use_3d = launch.use_3d
    BLOCK_M = launch.block_m
    BLOCK_Q = launch.block_q
    tile_size = launch.tile_size
    num_segments = launch.num_segments
    launch_num_q_blocks = launch.launch_num_q_blocks
    use_decode_fastpath = launch.use_decode_fastpath
    split_heads = launch.split_heads
    use_split_qk = launch.use_split_qk
    dedup_block_table = launch.dedup_block_table or (
        is_decode
        and use_3d
        and num_segments == 1
        and 0 < sliding_window_val <= 128
    )
    fuse_reducer = launch.fuse_reducer
    main_kernel_kwargs = {}
    if not _DIFFKV_AUTOTUNE:
        main_kernel_kwargs = {
            "num_warps": get_main_num_warps(
                max_seqlen_k,
                num_seqs,
                use_3d,
                split_heads,
                fuse_reducer,
            ),
            "num_stages": launch.loop_num_stages,
        }
    if (
        not _DIFFKV_AUTOTUNE
        and is_decode
        and use_3d
        and not fuse_reducer
        and sliding_window_val == 0
        and num_seqs >= 32
        and _workload_class(max_seqlen_k) == "medium"
    ):
        main_kernel_kwargs["num_warps"] = 4
    # C550 Full 3D: two warps improve the measured tile-32 path.
    if not _DIFFKV_AUTOTUNE and use_3d and tile_size >= 32 and sliding_window_val == 0:
        main_kernel_kwargs["num_warps"] = 2
    segm_output_ptr, segm_max_ptr, segm_expsum_ptr = _segment_pointers(
        out,
        use_3d and not direct_single,
        softmax_segm_output,
        softmax_segm_max,
        softmax_segm_expsum,
    )
    if use_3d:
        grid = (
            launch_num_q_blocks,
            (
                num_kv_heads * (num_queries_per_kv // BLOCK_M)
                if split_heads
                else num_kv_heads
            ),
            num_par_softmax_segments,
        )
    else:
        grid = (
            (
                launch_num_q_blocks,
                num_kv_heads * (num_queries_per_kv // BLOCK_M),
            )
            if split_heads
            else (launch_num_q_blocks, num_kv_heads)
        )
    _kernel_diffkv_autotuned.run(grid=grid, warmup=False,
        output_ptr=out,
        segm_output_ptr=segm_output_ptr,
        segm_max_ptr=segm_max_ptr,
        segm_expsum_ptr=segm_expsum_ptr,
        completion_counter_ptr=(fused_reducer_counter if fuse_reducer else out),
        query_ptr=q,
        key_cache_ptr=k,
        value_cache_ptr=v,
        sink_ptr=sinks,
        block_tables_ptr=block_table,
        seq_lens_ptr=seqused_k,
        alibi_slopes_ptr=alibi_slopes,
        scale=softmax_scale,
        softcap=softcap,
        num_query_heads=num_query_heads,
        num_queries_per_kv=num_queries_per_kv,
        block_table_stride=block_table_strides[0],
        query_stride_0=q_strides[0],
        query_stride_1=q_strides[1],
        output_stride_0=out_strides[0],
        output_stride_1=out_strides[1],
        BLOCK_SIZE=block_size,
        TILE_SIZE=tile_size,
        DEDUP_BLOCK_TABLE=dedup_block_table,
        LOOP_NUM_STAGES=launch.loop_num_stages,
        HEAD_SIZE_QK=head_size_qk,
        HEAD_SIZE_QK_PADDED=head_size_qk_padded,
        USE_SPLIT_QK=use_split_qk,
        HEAD_SIZE_V=head_size_v,
        HEAD_SIZE_V_PADDED=head_size_v_padded,
        USE_ALIBI_SLOPES=use_alibi_slopes,
        USE_ALIBI_SQRT=use_alibi_sqrt,
        USE_SOFTCAP=(softcap > 0),
        USE_SINKS=(sinks is not None),
        SLIDING_WINDOW=sliding_window_val,
        stride_k_cache_0=k_strides[0],
        stride_k_cache_1=k_strides[1],
        stride_k_cache_2=k_strides[2],
        stride_k_cache_3=k_strides[3],
        stride_v_cache_0=v_strides[0],
        stride_v_cache_1=v_strides[1],
        stride_v_cache_2=v_strides[2],
        stride_v_cache_3=v_strides[3],
        query_start_len_ptr=cu_seqlens_q,
        BLOCK_Q=BLOCK_Q,
        num_seqs=num_seqs,
        BLOCK_M=BLOCK_M,
        NUM_SEGMENTS_PER_SEQ=num_segments,
        IS_3D=use_3d,
        IS_DECODE=use_decode_fastpath,
        SPLIT_HEADS=split_heads,
        FUSED_REDUCER=fuse_reducer,
        **main_kernel_kwargs,
        )

    if use_3d and not fuse_reducer and not direct_single:
        use_async_reducer = should_use_async_reducer(
            max_seqlen_k,
            q_shape[0],
            num_query_heads,
            num_segments,
            num_sms,
        )
        reduce_kernel = (
            _kernel_reduce_async_autotuned
            if use_async_reducer
            else _kernel_reduce_autotuned
        )
        reducer_kwargs = {}
        if not _DIFFKV_AUTOTUNE:
            reducer_kwargs["num_warps"] = get_reduce_num_warps(
                q_shape[0], num_query_heads, num_sms
            )
        reduce_kernel.run(grid=(q_shape[0], num_query_heads), warmup=False,
            output_ptr=out,
            segm_output_ptr=softmax_segm_output,
            segm_max_ptr=softmax_segm_max,
            segm_expsum_ptr=softmax_segm_expsum,
            seq_lens_ptr=seqused_k,
            num_seqs=num_seqs,
            num_query_heads=num_query_heads,
            output_stride_0=out_strides[0],
            output_stride_1=out_strides[1],
            TILE_SIZE=tile_size,
            HEAD_SIZE_V=head_size_v,
            HEAD_SIZE_V_PADDED=head_size_v_padded,
            query_start_len_ptr=cu_seqlens_q,
            BLOCK_Q=BLOCK_Q,
            NUM_SEGMENTS_PER_SEQ=num_segments,
            IS_DECODE=use_decode_fastpath,
            **reducer_kwargs,
        )


# -----------------------------------------------------------------------------
# Paged decode for 192-wide Q/K and 128-wide V
# -----------------------------------------------------------------------------

@triton.jit
def _full_tile(
    K, V, table, start, length, q_lo, q_hi, row_max, normalizer, acc, scale2,
    K_PAGE: tl.constexpr, K_TOKEN: tl.constexpr, K_DIM: tl.constexpr,
    V_PAGE: tl.constexpr, V_TOKEN: tl.constexpr, V_DIM: tl.constexpr,
    PAGE: tl.constexpr, N: tl.constexpr, TAIL: tl.constexpr,
    TRANSPOSE_QK: tl.constexpr = False, WIDE: tl.constexpr = True,
):
    # Gather once per physical page and share its base across the tokens in it.
    pages = start // PAGE + tl.arange(0, N // PAGE)
    if TAIL:
        physical = tl.load(table + pages, pages * PAGE < length, 0)
    else:
        physical = tl.load(table + pages)
    if WIDE:
        physical = physical.to(tl.int64)
    slots = tl.arange(0, PAGE)
    k_rows = tl.reshape(physical[:, None] * K_PAGE + slots[None, :] * K_TOKEN, (N,))
    v_rows = tl.reshape(physical[:, None] * V_PAGE + slots[None, :] * V_TOKEN, (N,))
    d = tl.arange(0, 128)
    hi = 128 + tl.arange(0, 64)
    if TAIL:
        valid = start + tl.arange(0, N) < length
        k_lo = tl.load(K + d[:, None] * K_DIM + k_rows[None, :], valid[None, :], 0)
        k_hi = tl.load(K + hi[:, None] * K_DIM + k_rows[None, :], valid[None, :], 0)
        values = tl.load(V + v_rows[:, None] + d[None, :] * V_DIM, valid[:, None], 0)
    else:
        k_lo = tl.load(K + d[:, None] * K_DIM + k_rows[None, :])
        k_hi = tl.load(K + hi[:, None] * K_DIM + k_rows[None, :])
        values = tl.load(V + v_rows[:, None] + d[None, :] * V_DIM)
    if TRANSPOSE_QK:
        scores = tl.trans(tl.dot(tl.trans(k_hi), tl.trans(q_hi),
                                 tl.dot(tl.trans(k_lo), tl.trans(q_lo)))) * scale2
    else:
        scores = tl.dot(q_hi, k_hi, tl.dot(q_lo, k_lo)) * scale2
    if TAIL:
        scores = tl.where(valid[None, :], scores, -float("inf"))
    new_max = tl.maximum(row_max, tl.max(scores, 1))
    weights = tl.exp2(scores - new_max[:, None])
    rescale = tl.exp2(row_max - new_max)
    normalizer = normalizer * rescale + tl.sum(weights, 1)
    acc = tl.dot(tl.trans(values), tl.trans(weights.to(values.dtype)), acc * rescale[None, :])
    return new_max, normalizer, acc


@triton.jit
def _decode(
    Q, K, V, lengths, tables, dest, lse, scale, table_stride,
    Q_BATCH: tl.constexpr, Q_HEAD: tl.constexpr, Q_DIM: tl.constexpr,
    K_PAGE: tl.constexpr, K_TOKEN: tl.constexpr, K_HEAD: tl.constexpr, K_DIM: tl.constexpr,
    V_PAGE: tl.constexpr, V_TOKEN: tl.constexpr, V_HEAD: tl.constexpr, V_DIM: tl.constexpr,
    HQ: tl.constexpr, GROUP: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr,
    N: tl.constexpr, SPLITS: tl.constexpr,
):
    batch, kv_head = tl.program_id(0), tl.program_id(1)
    split = tl.program_id(2) if SPLITS > 1 else 0
    length = tl.load(lengths + batch)
    table = tables + batch.to(tl.int64) * table_stride
    rows = tl.arange(0, 16)
    heads = kv_head * GROUP + rows
    q_rows = batch.to(tl.int64) * Q_BATCH + heads * Q_HEAD
    d = tl.arange(0, 128)
    hi = 128 + tl.arange(0, 64)
    q_lo = tl.load(Q + q_rows[:, None] + d[None, :] * Q_DIM, rows[:, None] < GROUP, 0)
    q_hi = tl.load(Q + q_rows[:, None] + hi[None, :] * Q_DIM, rows[:, None] < GROUP, 0)
    k = K + kv_head * K_HEAD
    v = V + kv_head * V_HEAD
    dest_row = (batch.to(tl.int64) * HQ + heads) * SPLITS + split

    if WINDOW > 0 or SPLITS > 1:
        # A window may start mid-page; full-attention splits start on a tile boundary.
        first_token = tl.maximum(0, length - WINDOW) if WINDOW > 0 else split * N
        tokens = first_token + tl.arange(0, N)
        valid = tokens < length
        pages = tl.load(table + tokens // PAGE, valid, 0).to(tl.int64)
        k_rows = pages * K_PAGE + (tokens % PAGE) * K_TOKEN
        v_rows = pages * V_PAGE + (tokens % PAGE) * V_TOKEN
        k_lo = tl.load(k + k_rows[:, None] + d[None, :] * K_DIM, valid[:, None], 0)
        k_hi = tl.load(k + k_rows[:, None] + hi[None, :] * K_DIM, valid[:, None], 0)
        values = tl.load(v + v_rows[:, None] + d[None, :] * V_DIM, valid[:, None], 0)
        scores = tl.dot(q_hi, tl.trans(k_hi), tl.dot(q_lo, tl.trans(k_lo))) * scale
        scores = tl.where(valid[None, :], scores, -float("inf"))
        active = first_token < length
        row_max = tl.where(active, tl.max(scores, 1), 0.0)
        weights = tl.exp(scores - row_max[:, None])
        normalizer = tl.where(active, tl.sum(weights, 1), 1.0)
        acc = tl.dot(tl.trans(values), tl.trans(weights.to(values.dtype)))
        if SPLITS > 1:
            logsum = tl.where(active, row_max * 1.4426950408889634 + tl.log2(normalizer), -float("inf"))
            tl.store(lse + dest_row, logsum, rows < GROUP)
    else:
        row_max = tl.full((16,), -float("inf"), tl.float32)
        normalizer = tl.full((16,), 0.0, tl.float32)
        acc = tl.full((128, 16), 0.0, tl.float32)
        scale2 = scale * 1.4426950408889634
        for block in tl.range(0, length // N, num_stages=1):
            row_max, normalizer, acc = _full_tile(
                k, v, table, block * N, length, q_lo, q_hi, row_max, normalizer, acc, scale2,
                K_PAGE, K_TOKEN, K_DIM, V_PAGE, V_TOKEN, V_DIM, PAGE, N, False,
            )
        if length % N != 0:
            row_max, normalizer, acc = _full_tile(
                k, v, table, length // N * N, length, q_lo, q_hi, row_max, normalizer, acc, scale2,
                K_PAGE, K_TOKEN, K_DIM, V_PAGE, V_TOKEN, V_DIM, PAGE, N, True,
            )
        normalizer = tl.where(normalizer > 0, normalizer, 1.0)
    result = tl.trans(acc) / normalizer[:, None]
    tl.store(dest + dest_row[:, None] * 128 + d[None, :], result, rows[:, None] < GROUP)


@triton.jit
def _merge(partials, lse, out, SPLITS: tl.constexpr):
    head = tl.program_id(0).to(tl.int64)
    split_rows = head * SPLITS + tl.arange(0, SPLITS)
    d = tl.arange(0, 128)
    log_weights = tl.load(lse + split_rows)
    largest = tl.max(log_weights, 0)
    weights = tl.exp2(log_weights - tl.where(largest == -float("inf"), 0.0, largest))
    values = tl.load(partials + split_rows[:, None] * 128 + d[None, :]).to(tl.float32)
    total = tl.sum(weights, 0)
    result = tl.sum(values * weights[:, None], 0) / tl.where(total > 0, total, 1.0)
    tl.store(out + head * 128 + d, result)


@lru_cache(maxsize=128)
def decode_config(capacity, head_groups, num_sms, window, use_3d, segments):
    """Return the KV tile and split count; a None tile uses the general kernel."""
    if window > 0:
        return max(16, triton.next_power_of_2(window)), 1
    if not use_3d:
        # A single CTA streams each KV head. Dense, long grids favor the general kernel.
        return (32 if head_groups <= num_sms or capacity <= 512 else None), 1

    # Allow four short splits, or enough to fill two waves on a sparse grid.
    budget = min(128, max(4, triton.next_power_of_2(triton.cdiv(2 * num_sms, head_groups))))
    if capacity <= 128 * budget:
        tiles = max(1, triton.cdiv(capacity, 32))
        splits = min(budget, 1 << (tiles.bit_length() - 1))
        return max(16, triton.next_power_of_2(triton.cdiv(capacity, splits))), splits

    # Bound serial work in the general split-KV kernel for long contexts.
    needed = min(128, triton.next_power_of_2(triton.cdiv(capacity, 512)))
    return None, max(segments, needed)


def paged_decode(query, key, value, lengths, tables, out, scale, window, tile, splits):
    batch, heads, _ = query.shape
    kv_heads = key.shape[2]
    if splits > 1:
        partials = torch.empty((batch, heads, splits, 128), device=query.device, dtype=query.dtype)
        lse = torch.empty((batch, heads, splits), device=query.device, dtype=torch.float32)
    else:
        partials = lse = out
    grid = (batch, kv_heads, splits) if splits > 1 else (batch, kv_heads)
    _decode[grid](
        query, key, value, lengths, tables, partials, lse, scale, tables.stride(0),
        *query.stride(), *key.stride(), *value.stride(),
        heads, heads // kv_heads, key.shape[1], window, tile, splits,
        num_warps=4, num_stages=1,
    )
    if splits > 1:
        _merge[(batch * heads,)](partials, lse, out, splits, num_warps=2)
    return out


# -----------------------------------------------------------------------------
# C550 decode for packed BF16 KV pages
# -----------------------------------------------------------------------------

@triton.jit
def _store_partition(dest, output, logsum, batch, heads, split, dims,
                     active_heads, batches, SPLITS: tl.constexpr, write_logsum):
    rows = (batch.to(tl.int64) * 64 + heads) * SPLITS + split
    tl.store(dest + rows[:, None] * 128 + dims[None, :], output, active_heads[:, None])
    if SPLITS > 1 and write_logsum:
        # BF16 partial vectors followed by one FP32 log-normalizer per vector.
        stats = (dest + batches.to(tl.int64) * 64 * SPLITS * 128).to(
            tl.pointer_type(tl.float32)
        )
        tl.store(stats + rows, logsum, active_heads)


@triton.jit
def _sparse_window(Q, K, V, lengths, tables, out, scale, H: tl.constexpr,
                   WIDTH: tl.constexpr, WINDOW: tl.constexpr, N: tl.constexpr,
                   DV: tl.constexpr, WIDE: tl.constexpr, PAIR: tl.constexpr):
    """One small GQA group, using transposed query tiles directly for K @ Q.T."""
    b, g = tl.program_id(0), tl.program_id(1)
    group_size: tl.constexpr = 64 // H
    parts: tl.constexpr = 128 // (2 * DV if PAIR else DV)
    head = g // parts
    col = (g % parts) * (128 // parts)
    lanes = tl.arange(0, 16)
    heads = head * group_size + lanes
    d = tl.arange(0, 64)
    dv = tl.arange(0, DV)
    dst = out + (b.to(tl.int64) * 64 + heads[:, None]) * 128 + col + dv[None, :]
    length = tl.load(lengths + b)
    if length == 0:
        tl.store(dst, 0.0, lanes[:, None] < group_size)
        if PAIR:
            tl.store(dst + DV, 0.0, lanes[:, None] < group_size)
        return
    token = tl.maximum(0, length - WINDOW) + tl.arange(0, N)
    valid = token < length
    pages = tl.load(tables + b.to(tl.int64) * WIDTH + token // 16, valid, 0)
    if WIDE:
        pages = pages.to(tl.int64)
    row = pages * (H * 5120) + (token % 16) * 320
    q = Q + (b.to(tl.int64) * 64 + heads[None, :]) * 192 + d[:, None]
    q0 = tl.load(q, lanes[None, :] < group_size, 0)
    q1 = tl.load(q + 64, lanes[None, :] < group_size, 0)
    q2 = tl.load(q + 128, lanes[None, :] < group_size, 0)
    k = K + head * 5120 + row[:, None] + d[None, :]
    k0 = tl.load(k)
    k1 = tl.load(k + 64)
    k2 = tl.load(k + 128)
    scores = tl.dot(k2, q2, tl.dot(k1, q1, tl.dot(k0, q0))) * (scale * 1.4426950408889634)
    v = V + head * 5120 + row[:, None] + col + dv[None, :]
    values = tl.where(valid[:, None], tl.load(v), 0.0)
    if PAIR:
        values_hi = tl.where(valid[:, None], tl.load(v + DV), 0.0)
    scores = tl.where(valid[:, None], scores, -float("inf"))
    weights = tl.exp2(scores - tl.max(scores, 0)[None, :])
    normalizer = tl.sum(weights, 0)
    bf_weights = weights.to(values.dtype)
    acc = tl.dot(tl.trans(values), bf_weights)
    tl.store(dst, tl.trans(acc) / normalizer[:, None], lanes[:, None] < group_size)
    if PAIR:
        acc_hi = tl.dot(tl.trans(values_hi), bf_weights)
        tl.store(dst + DV, tl.trans(acc_hi) / normalizer[:, None], lanes[:, None] < group_size)



@triton.jit
def _short_partition(Q, K, V, lengths, tables, dest, scale, H: tl.constexpr,
                     WIDTH: tl.constexpr, WINDOW: tl.constexpr, SPLITS: tl.constexpr,
                     N: tl.constexpr, DV: tl.constexpr, WIDE: tl.constexpr):
    """One token tile per window or per split. Each program owns DV output columns."""
    b, group, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    group_size: tl.constexpr = 64 // H
    parts: tl.constexpr = 128 // DV
    head = group // parts
    dims = (group % parts) * DV + tl.arange(0, DV)
    lanes = tl.arange(0, 16)
    heads = head * group_size + lanes
    d = tl.arange(0, 64)
    length = tl.load(lengths + b)
    if WINDOW > 0:
        start = tl.maximum(0, length - WINDOW)
        end = length
    else:
        span: tl.constexpr = triton.cdiv(WIDTH, SPLITS) * 16
        start = split * span
        end = tl.minimum(length, start + span)
    tokens = start + tl.arange(0, N)
    valid = tokens < end
    page = tl.load(tables + b.to(tl.int64) * WIDTH + tokens // 16, valid, 0)
    if WIDE:
        page = page.to(tl.int64)
    rows = page * (H * 5120) + (tokens % 16) * 320
    q = Q + (b.to(tl.int64) * 64 + heads[:, None]) * 192
    k = K + head * 5120 + rows[:, None]
    scores = tl.full((N, 16), 0, tl.float32)
    for block in tl.static_range(3):
        q_block = tl.load(q + block * 64 + d[None, :], lanes[:, None] < group_size, 0)
        k_block = tl.load(k + block * 64 + d[None, :], valid[:, None], 0)
        scores = tl.dot(k_block, tl.trans(q_block), scores)
    scores = tl.where(valid[:, None], scores * (scale * 1.4426950408889634), -float("inf"))
    row_max = tl.where(start < end, tl.max(scores, 0), 0.0)
    weights = tl.exp2(scores - row_max[None, :])
    normalizer = tl.sum(weights, 0)
    v = tl.load(V + head * 5120 + rows[:, None] + dims[None, :], valid[:, None], 0)
    acc = tl.dot(tl.trans(v), weights.to(v.dtype))
    result = tl.trans(acc) / tl.where(normalizer > 0, normalizer, 1.0)[:, None]
    _store_partition(dest, result, row_max + tl.log2(normalizer), b, heads, split,
                     dims, lanes < group_size, tl.num_programs(0), SPLITS, group % parts == 0)


@triton.jit
def _column_tile(k, v, table, start, end, q0, q1, q2, scale2, row_max, z, acc,
                 H: tl.constexpr, N: tl.constexpr, DV: tl.constexpr,
                 WIDE: tl.constexpr, TAIL: tl.constexpr):
    pages = start // 16 + tl.arange(0, N // 16)
    if TAIL and DV < 128:
        tokens = start + tl.arange(0, N)
        physical = tl.load(table + tokens // 16, tokens < end, 0)
        if WIDE:
            physical = physical.to(tl.int64)
        rows = physical * (H * 5120) + (tokens % 16) * 320
    else:
        if TAIL:
            physical = tl.load(table + pages, pages * 16 < end, 0)
        else:
            physical = tl.load(table + pages)
        if WIDE:
            physical = physical.to(tl.int64)
        rows = tl.reshape(physical[:, None] * (H * 5120) + tl.arange(0, 16)[None, :] * 320, (N,))
    d = tl.arange(0, 64)
    kp = k + rows[:, None] + d[None, :]
    k0 = tl.load(kp)
    k1 = tl.load(kp + 64)
    k2 = tl.load(kp + 128)
    scores = tl.dot(k2, q2, tl.dot(k1, q1, tl.dot(k0, q0))) * scale2
    values = tl.load(v + rows[:, None] + tl.arange(0, DV)[None, :])
    if TAIL:
        valid = start + tl.arange(0, N) < end
        scores = tl.where(valid[:, None], scores, -float("inf"))
        values = tl.where(valid[:, None], values, 0.0)
    new_max = tl.maximum(row_max, tl.max(scores, 0))
    weights = tl.exp2(scores - new_max[None, :])
    rescale = tl.exp2(row_max - new_max)
    acc = tl.dot(tl.trans(values), weights.to(values.dtype), acc * rescale[None, :])
    return new_max, z * rescale + tl.sum(weights, 0), acc


@triton.jit
def _column_decode(Q, K, V, lengths, tables, dest, scale, H: tl.constexpr,
                   WIDTH: tl.constexpr, SPLITS: tl.constexpr, N: tl.constexpr,
                   DV: tl.constexpr, WIDE: tl.constexpr):
    b, group, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    group_size: tl.constexpr = 64 // H
    parts: tl.constexpr = 128 // DV
    head = group // parts
    col = group % parts * DV
    lanes = tl.arange(0, 16)
    heads = head * group_size + lanes
    span: tl.constexpr = triton.cdiv(WIDTH, SPLITS) * 16
    start = split * span
    end = tl.minimum(tl.load(lengths + b), start + span)
    if end <= start:
        _store_partition(dest, tl.full((16, DV), 0.0, tl.float32), -float("inf"),
                         b, heads, split, col + tl.arange(0, DV), lanes < group_size,
                         tl.num_programs(0), SPLITS, col == 0)
        return
    q = Q + (b.to(tl.int64) * 64 + heads[None, :]) * 192 + tl.arange(0, 64)[:, None]
    q0 = tl.load(q, lanes[None, :] < group_size, 0)
    q1 = tl.load(q + 64, lanes[None, :] < group_size, 0)
    q2 = tl.load(q + 128, lanes[None, :] < group_size, 0)
    k = K + head * 5120
    v = V + head * 5120 + col
    table = tables + b.to(tl.int64) * WIDTH
    scale2 = scale * 1.4426950408889634
    row_max = tl.full((16,), -float("inf"), tl.float32)
    z = tl.full((16,), 0.0, tl.float32)
    acc = tl.full((DV, 16), 0.0, tl.float32)
    tiles = (end - start) // N
    for i in tl.range(0, tiles, num_stages=1):
        row_max, z, acc = _column_tile(k, v, table, start + i * N, end, q0, q1, q2,
                                      scale2, row_max, z, acc, H, N, DV, WIDE, False)
    if start + tiles * N < end:
        row_max, z, acc = _column_tile(k, v, table, start + tiles * N, end, q0, q1,
                                      q2, scale2, row_max, z, acc, H, N, DV, WIDE, True)
    result = tl.trans(acc) / z[:, None]
    _store_partition(dest, result, row_max + tl.log2(z), b, heads, split,
                     col + tl.arange(0, DV), lanes < group_size, tl.num_programs(0),
                     SPLITS, col == 0)


@triton.jit
def _pipelined_decode(Q, K, V, lengths, tables, dest, scale, H: tl.constexpr,
                      WIDTH: tl.constexpr, SPLITS: tl.constexpr, N: tl.constexpr,
                      WIDE: tl.constexpr, UNROLL: tl.constexpr, GROUP_SPLITS: tl.constexpr):
    head = tl.program_id(0)
    if GROUP_SPLITS:
        split, b, batches = tl.program_id(1), tl.program_id(2), tl.num_programs(2)
    else:
        b, split, batches = tl.program_id(1), tl.program_id(2), tl.num_programs(1)
    group_size: tl.constexpr = 64 // H
    lanes = tl.arange(0, 16)
    heads = head * group_size + lanes
    d = tl.arange(0, 128)
    q = Q + (b.to(tl.int64) * 64 + heads[:, None]) * 192
    q_lo = tl.load(q + d[None, :], lanes[:, None] < group_size, 0)
    q_hi = tl.load(q + 128 + tl.arange(0, 64)[None, :], lanes[:, None] < group_size, 0)
    k, v = K + head * 5120, V + head * 5120
    table = tables + b.to(tl.int64) * WIDTH
    span: tl.constexpr = triton.cdiv(WIDTH, SPLITS) * 16
    start = split * span
    end = tl.minimum(tl.load(lengths + b), start + span)
    scale2 = scale * 1.4426950408889634
    row_max = tl.full((16,), -float("inf"), tl.float32)
    z = tl.full((16,), 0.0, tl.float32)
    acc = tl.full((128, 16), 0.0, tl.float32)
    # Full splits have a compile-time trip count and need no masks or tail branch.
    if span % N == 0 and end == start + span:
        for i in tl.range(0, span // N, num_stages=2, loop_unroll_factor=UNROLL):
            row_max, z, acc = _full_tile(k, v, table, start + i * N, end, q_lo, q_hi,
                                        row_max, z, acc, scale2, H * 5120, 320, 1,
                                        H * 5120, 320, 1, 16, N, False, True, WIDE)
    else:
        tiles = tl.maximum(0, end - start) // N
        for i in tl.range(0, tiles, num_stages=2, loop_unroll_factor=UNROLL):
            row_max, z, acc = _full_tile(k, v, table, start + i * N, end, q_lo, q_hi,
                                        row_max, z, acc, scale2, H * 5120, 320, 1,
                                        H * 5120, 320, 1, 16, N, False, True, WIDE)
        if start + tiles * N < end:
            row_max, z, acc = _full_tile(k, v, table, start + tiles * N, end, q_lo, q_hi,
                                        row_max, z, acc, scale2, H * 5120, 320, 1,
                                        H * 5120, 320, 1, 16, N, True, True, WIDE)
    result = tl.trans(acc) / tl.where(z > 0, z, 1.0)[:, None]
    _store_partition(dest, result, row_max + tl.log2(z), b, heads, split, d,
                     lanes < group_size, batches, SPLITS, True)


@triton.jit
def _merge_partitions(partials, out, SPLITS: tl.constexpr):
    head = tl.program_id(0).to(tl.int64)
    split = tl.arange(0, triton.next_power_of_2(SPLITS))
    rows = head * SPLITS + split
    d = tl.arange(0, 128)
    stats = (partials + tl.num_programs(0).to(tl.int64) * SPLITS * 128).to(
        tl.pointer_type(tl.float32)
    )
    lse = tl.load(stats + rows, split < SPLITS, -float("inf"))
    maximum = tl.max(lse, 0)
    weights = tl.exp2(lse - tl.where(maximum == -float("inf"), 0.0, maximum))
    normalizer = tl.sum(weights, 0)
    values = tl.load(partials + rows[:, None] * 128 + d[None, :],
                     split[:, None] < SPLITS, 0.0).to(tl.float32)
    result = tl.sum(values * weights[:, None], 0) / tl.where(normalizer > 0, normalizer, 1.0)
    tl.store(out + head * 128 + d, result)


def _split_count(capacity, groups, window, path, sms):
    if window > 0 or path == "2d":
        return 1
    if groups <= 8:
        return min(256, triton.next_power_of_2(triton.cdiv(capacity, 128)))
    if groups >= sms // 2 and capacity <= 512:
        return min(2, triton.next_power_of_2(triton.cdiv(capacity, 256)))
    if groups >= sms and capacity > 2048:
        # Match independent KV partitions to whole waves of C550 multiprocessors.
        waves = min(16, max(4, triton.next_power_of_2(triton.cdiv(capacity, 1024))))
        return max(2, sms * waves // groups)
    if groups <= 64 and capacity <= 2048:
        return triton.next_power_of_2(triton.cdiv(capacity, 64))
    if groups > 64:
        tokens_per_split = 256 if capacity <= 2048 else 1024
        return min(16, max(2, triton.next_power_of_2(triton.cdiv(capacity, tokens_per_split))))
    budget = triton.next_power_of_2(triton.cdiv(2048, groups))
    return min(budget, max(8, triton.next_power_of_2(triton.cdiv(capacity, 512))))


@lru_cache(maxsize=256)
def _launch_plan(batch, heads, width, window, path, wide, device):
    """Compile for the active device. Cache code and launch geometry only."""
    groups = batch * heads
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    splits = _split_count(width * 16, groups, window, path, sms)
    span = triton.cdiv(width, splits) * 16
    options = dict(num_warps=4, num_stages=1)
    short_split = splits > 1 and groups >= sms // 2 and span <= 256
    if window > 0 or span <= 128 or short_split:
        kernel = _short_partition
        tokens = window if window > 0 else span
        tile = max(16, triton.next_power_of_2(tokens))
        if groups <= 8:
            columns = 32 if window > 0 else 64
        else:
            columns = 64 if window > 0 else 128
        fast_window = window > 0 and groups <= 64
        pair = fast_window and groups > 8
        if fast_window:
            kernel = _sparse_window
            params = (heads, width, window, tile, columns, wide, pair)
        else:
            params = (heads, width, window, splits, tile, columns, wide)
        grid = (batch, heads * (128 // (2 * columns if pair else columns)), splits)
    elif groups <= 64 and splits == 1:
        kernel = _column_decode
        columns = 32 if groups <= 8 else (64 if groups <= 32 else 128)
        options["num_warps"] = 8 if columns == 128 else 4
        params = (heads, width, splits, 128, columns, wide)
        grid = (batch, heads * (128 // columns), splits)
    else:
        kernel = _pipelined_decode
        tile = 64 if splits == 1 else 32
        options = dict(num_warps=tile // 16, num_stages=2, pipeline="cpasync")
        unroll = 4 if splits == 1 or groups >= sms else 2
        group_splits = splits > 1 and groups >= sms
        params = (heads, width, splits, tile, wide, unroll, group_splits)
        grid = (heads, splits, batch) if group_splits else (heads, batch, splits)
    bf, idx = torch.bfloat16, torch.int32
    first = kernel.warmup(bf, bf, bf, idx, idx, bf, 1.0, *params, grid=grid, **options)[grid]
    merge = None
    if splits > 1:
        reduce_grid = (batch * 64, 1, 1)
        merge = _merge_partitions.warmup(bf, bf, splits, grid=reduce_grid, num_warps=2)[reduce_grid]
    return first, params, merge, splits


@lru_cache(maxsize=None)
def _is_c550(device):
    return "C550" in torch.cuda.get_device_name(device).upper()


def _run(q, inputs, scale, window, path, batch, heads, width, wide, device):
    first, params, merge, splits = _launch_plan(batch, heads, width, window, path, wide, device)
    out = q.new_empty((batch, 64, 128))
    dest = out if merge is None else q.new_empty((batch * 64 * splits * 130,))
    stream = driver.active.get_current_stream(device)
    first(*inputs, dest, 192 ** -0.5 if scale is None else float(scale),
          *params, stream=stream)
    if merge is not None:
        merge(dest, out, splits, stream=stream)
    return out


def try_packed_decode(q, k, v, lengths, tables, scale, window, path):
    if (q.dtype != torch.bfloat16 or q.ndim != 3 or k.ndim != 4 or
            tables.ndim != 2 or not q.is_cuda):
        return None
    batch, q_heads, dim = q.shape
    pages, page_size, heads, k_dim = k.shape
    table_batch, width = tables.shape
    strides = (heads * 5120, 320, 5120, 1)
    if (q_heads != 64 or dim != 192 or not 0 < batch <= 65535 or
            page_size != 16 or k_dim != 192 or heads not in (4, 8) or
            v.shape != (pages, 16, heads, 128) or lengths.shape != (batch,) or
            table_batch != batch or not 0 < width < 2 ** 26 or
            not q.is_contiguous() or k.stride() != strides or v.stride() != strides or
            k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16 or
            lengths.dtype != torch.int32 or tables.dtype != torch.int32 or
            not lengths.is_contiguous() or not tables.is_contiguous()):
        return None
    device = q.get_device()
    if (device != k.get_device() or device != v.get_device() or
            device != lengths.get_device() or device != tables.get_device() or not _is_c550(device)):
        return None
    # warmup(dtype, ...) specializes for aligned pointers. Sliced tensors can be unaligned.
    q_ptr, k_ptr, v_ptr = q.data_ptr(), k.data_ptr(), v.data_ptr()
    len_ptr, table_ptr = lengths.data_ptr(), tables.data_ptr()
    if (q_ptr | k_ptr | v_ptr | len_ptr | table_ptr) & 15:
        return None
    # Reuse these addresses for this launch. The caller retains all five tensors.
    inputs = (q_ptr, k_ptr, v_ptr, len_ptr, table_ptr)
    wide = pages * strides[0] > 2 ** 31 - 1
    if device != torch.cuda.current_device():
        with torch.cuda.device(device):
            return _run(q, inputs, scale, window, path, batch, heads, width, wide, device)
    return _run(q, inputs, scale, window, path, batch, heads, width, wide, device)
