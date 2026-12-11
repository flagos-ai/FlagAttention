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

"""DiffKV kernels, generic launch policies, and Hygon decode launchers."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache, partial as _hcu_partial
from typing import Any, Final, Literal, cast

import torch
import triton
import triton.language as tl
from triton import knobs
from triton.runtime import driver

from flag_attn.utils import has_triton_tle

from .api import (
    DEFAULT_BLOCK_SIZE as _DEFAULT_BLOCK_SIZE,
    LAUNCH as _LAUNCH,
    OPTIMIZED_HEAD_SIZE_QK as _OPTIMIZED_HEAD_SIZE_QK,
    OPTIMIZED_HEAD_SIZE_V as _OPTIMIZED_HEAD_SIZE_V,
    RESOURCE as _RESOURCE,
    SUPPORTED_PATHS as _SUPPORTED_PATHS,
    WORKLOAD as _WORKLOAD,
    SUPPORTED_BACKENDS as _SUPPORTED_BACKENDS,
)

DiffKVPath = Literal["2d", "3d"]
DiffKVBackend = Literal["auto", "tle", "triton"]

_TLE_MIN_VERSION: Final = (3, 6, 0)
_TLE_ENV: Final = "FLAG_ATTN_DIFFKV_TLE"
_BACKEND_ENV: Final = "FLAG_ATTN_DIFFKV_BACKEND"
_AUTOTUNE_ENV: Final = "FLAG_ATTN_DIFFKV_AUTOTUNE"
_TLE_DISABLED_VALUES: Final = frozenset(("0", "false", "off", "no"))
_TLE_ENABLED_VALUES: Final = frozenset(("1", "true", "on", "yes"))
if has_triton_tle(*_TLE_MIN_VERSION):
    try:
        import triton.experimental.tle.language as tle
    except ImportError as exc:
        tle = None
        HAS_TLE = False
        _TLE_IMPORT_ERROR: Exception | None = exc
    else:
        HAS_TLE = callable(getattr(tle, "load", None))
        _TLE_IMPORT_ERROR = (
            None
            if HAS_TLE
            else RuntimeError("triton.experimental.tle.language has no load API")
        )
else:
    tle = None
    HAS_TLE = False
    _TLE_IMPORT_ERROR = RuntimeError(
        "TLE requires triton.experimental.tle.language from Triton >= 3.6.0"
    )


def _tle_env_enabled() -> bool:
    """Return whether the standard DiffKV TLE switch is enabled."""
    value = os.environ.get(_TLE_ENV, "1").strip().lower()
    return value not in _TLE_DISABLED_VALUES


def _env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean environment flag, using the default for invalid values."""
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip().lower()
    if value in _TLE_ENABLED_VALUES:
        return True
    if value in _TLE_DISABLED_VALUES:
        return False
    return default


def _requested_backend() -> str:
    requested = os.environ.get(_BACKEND_ENV, "auto").strip().lower()
    if requested not in _SUPPORTED_BACKENDS:
        raise ValueError(
            "FLAG_ATTN_DIFFKV_BACKEND must be one of auto, tle, triton; "
            f"got {requested!r}"
        )
    return requested


REQUESTED_BACKEND = _requested_backend()
if REQUESTED_BACKEND == "tle" and not HAS_TLE:
    raise RuntimeError(
        "FLAG_ATTN_DIFFKV_BACKEND=tle was requested, but the current Triton "
        "environment does not provide triton.experimental.tle.language"
    ) from _TLE_IMPORT_ERROR


def _default_backend() -> str:
    """Resolve the default backend from availability and environment flags."""
    if REQUESTED_BACKEND == "triton":
        return "triton"
    if REQUESTED_BACKEND == "tle":
        return "tle"
    return "tle" if HAS_TLE and _tle_env_enabled() else "triton"


USE_TLE = _default_backend() == "tle"
SELECTED_BACKEND = _default_backend()


def tle_import_error() -> Exception | None:
    """Return the import failure that caused the automatic fallback, if any."""
    return _TLE_IMPORT_ERROR


def is_tle_available() -> bool:
    """Whether the optional TLE language extension imported successfully."""
    return HAS_TLE


def get_diffkv_backend_info() -> dict[str, str | bool | None]:
    """Return the backend decision made before the first Triton launch."""
    return {
        "requested": REQUESTED_BACKEND,
        "selected": SELECTED_BACKEND,
        "has_tle": HAS_TLE,
        "tle_enabled": _tle_env_enabled(),
        "tle_error": None if _TLE_IMPORT_ERROR is None else str(_TLE_IMPORT_ERROR),
    }


@lru_cache(maxsize=8)
def _get_num_sms(device_index: int) -> int:
    """Cache the device property used by the TLE launch policy."""
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _device_num_sms(device: torch.device) -> int:
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    return _get_num_sms(device_index)


# TLE autotuning is opt-in.

_DIFFKV_AUTOTUNE = _env_flag(_AUTOTUNE_ENV)
_TLE_MAIN_AUTOTUNE_CONFIGS = [
    triton.Config({}, num_warps=2, num_stages=2),
    triton.Config({}, num_warps=4, num_stages=3),
    triton.Config({}, num_warps=8, num_stages=4),
    triton.Config({}, num_warps=4, num_stages=5),
]
_TLE_REDUCER_AUTOTUNE_CONFIGS = [
    triton.Config({}, num_warps=1, num_stages=3),
    triton.Config({}, num_warps=2, num_stages=3),
]
_FALLBACK_AUTOTUNE_CONFIGS = [
    triton.Config({}, num_warps=2, num_stages=2),
    triton.Config({}, num_warps=4, num_stages=3),
    triton.Config({}, num_warps=8, num_stages=4),
]
_FALLBACK_REDUCER_AUTOTUNE_CONFIGS = [
    triton.Config({}, num_warps=1, num_stages=2),
    triton.Config({}, num_warps=2, num_stages=3),
    triton.Config({}, num_warps=4, num_stages=3),
]


def _reset_tle_autotune_state(kwargs, reset_only=False):
    """Reset fused completion state before each optional autotune trial."""
    del reset_only
    if kwargs.get("FUSED_REDUCER", False):
        kwargs["completion_counter_ptr"].zero_()


def _tle_workload_class(max_seqlen_k: int | None) -> str | None:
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
    """Classify medium-KV work by its tile count."""
    compact_tile_budget = 2 * _LAUNCH.fused_segments
    return (
        _tle_workload_class(max_seqlen_k) == "medium"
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
    """Validate arguments shared by the TLE and standard Triton launchers."""
    if not causal:
        raise ValueError("only causal attention is supported")
    if sinks is not None and sinks.shape[0] != q.shape[1]:
        raise ValueError("sinks must have one value per query head")


def _has_optimized_head_layout(head_size_qk: int, head_size_v: int) -> bool:
    """Whether the TLE-only launch policies support this head layout."""
    return (
        head_size_qk == _OPTIMIZED_HEAD_SIZE_QK
        and head_size_v == _OPTIMIZED_HEAD_SIZE_V
    )


def _segment_pointers(
    out: torch.Tensor,
    use_3d: bool,
    segm_output: torch.Tensor | None,
    segm_max: torch.Tensor | None,
    segm_expsum: torch.Tensor | None,
):
    """Use the output pointer as a placeholder for unused 2D segment buffers."""
    if use_3d:
        return segm_output, segm_max, segm_expsum
    return out, out, out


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


def should_use_tle_fused_reducer(
    head_size_qk: int,
    head_size_v: int,
    max_seqlen_q: int,
    max_seqlen_k: int | None,
    num_seqs: int,
    block_size: int,
    use_3d: bool,
) -> bool:
    """Return whether the fused reducer supports the requested workload."""
    workload = _tle_workload_class(max_seqlen_k)
    if not (
        use_3d
        and _has_optimized_head_layout(head_size_qk, head_size_v)
        and max_seqlen_q == 1
        and workload is not None
        and block_size == _DEFAULT_BLOCK_SIZE
    ):
        return False

    # Empty segment programs do not increment the fused completion counter.


    fused_segments = _LAUNCH.fused_segments
    tile_size = get_tle_tile_size(use_3d, num_seqs, max_seqlen_k)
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


def should_split_tle_decode_heads(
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
    """Choose whether to split a GQA group across programs."""
    num_queries_per_kv = num_query_heads // num_kv_heads
    workload = _tle_workload_class(max_seqlen_k)
    if not (
        max_seqlen_q == 1
        and workload is not None
        and _has_optimized_head_layout(head_size_qk, head_size_v)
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
        get_tle_decode_split_block_m(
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


def get_tle_decode_split_block_m(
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
    """Choose a query-head tile; return zero to keep the unsplit group."""
    workload = _tle_workload_class(max_seqlen_k)
    num_queries_per_kv = num_query_heads // num_kv_heads
    if not (
        use_3d
        and max_seqlen_q == 1
        and workload is not None
        and _has_optimized_head_layout(head_size_qk, head_size_v)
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

    # Prefer the largest head tile that meets the split-work bound.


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


def get_tle_reduce_num_warps(
    num_query_tokens: int,
    num_query_heads: int,
    num_sms: int,
) -> int:
    """Choose the reducer warp count."""
    return 2 if num_query_tokens * num_query_heads < num_sms else 1


def get_tle_main_num_warps(
    max_seqlen_k: int | None,
    num_seqs: int,
    use_3d: bool,
    split_heads: bool,
    fused_reducer: bool,
) -> int:
    """Choose the main-kernel warp count from launch geometry."""
    if fused_reducer:
        return _LAUNCH.fused_warps
    if split_heads and num_seqs == 1:
        return 8
    if use_3d and _tle_workload_class(max_seqlen_k) == "medium" and num_seqs >= 32:
        return 2
    return _LAUNCH.warps


def should_use_async_tle_reducer(
    max_seqlen_k: int | None,
    num_query_tokens: int,
    num_query_heads: int,
    num_segments: int,
    num_sms: int,
) -> bool:
    """Prefetch reducer partials only for a sub-wave long-context grid."""
    # Use synchronous reduction for the single-query 32K case.


    if (
        max_seqlen_k == 32768
        and num_query_tokens == 1
        and num_query_heads == 64
    ):
        return False
    return (
        _tle_workload_class(max_seqlen_k) == "long"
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
    """Choose a power-of-two split count bounded by the available KV tiles."""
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


# Cache policies keyed only by scalar launch descriptors.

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
    tile_size = get_tle_tile_size(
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
    # Use one split when launch geometry is unavailable.

    return 1


def get_tle_num_stages(
    max_seqlen_k: int | None,
    num_seqs: int,
    use_3d: bool,
    num_segments: int | None = None,
    tile_size: int | None = None,
    num_kv_heads: int | None = None,
) -> int:
    """Choose the TLE pipeline depth from launch geometry."""
    workload = _tle_workload_class(max_seqlen_k)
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


def get_tle_tile_size(
    use_3d: bool,
    num_seqs: int,
    max_seqlen_k: int | None = None,
    total_num_q_blocks: int | None = None,
    num_kv_heads: int | None = None,
    num_sms: int | None = None,
    num_query_heads: int | None = None,
) -> int:
    """Choose KV tile width from sequence length and launch geometry."""
    workload = _tle_workload_class(max_seqlen_k)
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
        # Broadcast page IDs across K/V lanes.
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
    # 2D writes output; 3D writes partials for reduction.


    output_ptr,
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    completion_counter_ptr,
    # Query, cache, and sequence metadata.
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    sink_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    alibi_slopes_ptr,
    scale,
    softcap,
    # Compile-time dimensions and features.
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
    # Tensor strides.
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
    BLOCK_Q: tl.constexpr,
    num_seqs: tl.int32,
    BLOCK_M: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    SPLIT_HEADS: tl.constexpr,
    FUSED_REDUCER: tl.constexpr,


    IS_3D: tl.constexpr,
    # One decode query per sequence maps program axis 0 to its sequence.


    IS_DECODE: tl.constexpr,
):
    q_block_global_idx = tl.program_id(0)
    head_program_idx = tl.program_id(1)
    # Each program owns a BLOCK_M slice of its GQA group.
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
        # JIT globals used here must be constexpr literals.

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

    for j in tl.range(loop_lo, loop_hi, num_stages=LOOP_NUM_STAGES):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len

        if DEDUP_BLOCK_TABLE and TILE_SIZE == BLOCK_SIZE:
            # Load each physical page ID once per logical page.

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
            K_lo = tle.load(
                key_cache_ptr
                + k_offset_base
                + offs_d_qk_lo[:, None] * stride_k_cache_3,
                mask=tile_mask[None, :],
                other=0.0,
                is_async=True,
            ).to(Q_lo.dtype)
            K_hi = tle.load(
                key_cache_ptr
                + k_offset_base
                + offs_d_qk_hi[:, None] * stride_k_cache_3,
                mask=tile_mask[None, :],
                other=0.0,
                is_async=True,
            ).to(Q_hi.dtype)
        else:
            K = tle.load(
                key_cache_ptr
                + k_offset_base
                + offs_d_qk[:, None] * stride_k_cache_3,
                mask=dim_mask_qk[:, None] & tile_mask[None, :],
                other=0.0,
                is_async=True,
            ).to(Q.dtype)

        V_load = tle.load(
            value_cache_ptr + v_offset,
            mask=dim_mask_v[None, :] & tile_mask[:, None],
            other=0.0,
            is_async=False,
        )
        if USE_SPLIT_QK:  # noqa: SIM108
            V = V_load.to(Q_lo.dtype)
        else:
            V = V_load.to(Q.dtype)

        if IS_DECODE:
            # Decode queries are final sequence tokens; apply the window mask separately.


            seq_mask = tile_mask[None, :]
        else:
            query_abs_pos = context_len + query_pos[:, None]
            seq_mask = compute_causal_kv_seq_mask(
                query_abs_pos,
                seq_offset,
                SLIDING_WINDOW,
            )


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
        acc = acc * alpha[:, None]
        if SLIDING_WINDOW:
            qpos_lo = q_block_local_idx * BLOCK_Q
            V = tl.where(
                (context_len + qpos_lo - seq_offset[:, None]) < SLIDING_WINDOW,
                V,
                0.0,
            )
        acc += tl.dot(P.to(V.dtype), V)


    if IS_3D:
        # Store split-KV partials for FP32 reduction.
        segm_output_offset = (
            query_offset_0[:, None].to(tl.int64)
            * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
            + query_offset_1[:, None] * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
            + segm_idx * HEAD_SIZE_V_PADDED
            + tl.arange(0, HEAD_SIZE_V_PADDED)[None, :]
        )
        store_query_mask = query_mask_0 & query_mask_1
        if FUSED_REDUCER:
            # Store one representative row per query head.

            store_query_mask &= offs_m < num_queries_per_kv
        if FUSED_REDUCER:
            # Publish partials before the release atomic and final reduction.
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
            if old_count == NUM_SEGMENTS_PER_SEQ - 1:
                fused_dim_mask = offs_d_v < HEAD_SIZE_V
                for local_head in range(0, local_head_count):
                    query_head_idx = (
                        kv_head_idx * num_queries_per_kv
                        + local_head_start
                        + local_head
                    )
                    segm_ids = tl.arange(0, NUM_SEGMENTS_PER_SEQ)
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
                        mask=fused_dim_mask[None, :],
                        other=0.0,
                        cache_modifier=".cg",
                    )
                    fused_max = tl.load(
                        segm_max_ptr + fused_scalar_offset,
                        cache_modifier=".cg",
                    )
                    overall_max = tl.max(fused_max)
                    fused_expsum = tl.load(
                        segm_expsum_ptr + fused_scalar_offset,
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
    output_ptr,  # [num_tokens, num_query_heads, head_size_v]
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
    query_start_len_ptr,  # [num_seqs+1]
    BLOCK_Q: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    IS_DECODE: tl.constexpr,
):
    """Combine split-KV partials using the V head dimension."""
    query_token_idx = tl.program_id(0)
    query_head_idx = tl.program_id(1)

    if IS_DECODE:
        seq_idx = query_token_idx
    else:
        seq_idx = find_seq_idx(
            query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, False
        )
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    tiles_per_segment = tl.cdiv(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
    act_num_segments = tl.cdiv(seq_len, tiles_per_segment * TILE_SIZE)
    segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full(
        [NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32
    )
    dim_mask = tl.where(tl.arange(0, HEAD_SIZE_V_PADDED) < HEAD_SIZE_V, 1, 0).to(
        tl.int1
    )

    segm_offset = (
        query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
        + query_head_idx * NUM_SEGMENTS_PER_SEQ
        + tl.arange(0, NUM_SEGMENTS_PER_SEQ)
    )
    segm_max = tl.load(segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf"))
    overall_max = tl.max(segm_max)

    segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
    segm_expsum = segm_expsum * tl.exp(segm_max - overall_max)
    overall_expsum = tl.sum(segm_expsum)

    segm_output_offset = (
        query_token_idx.to(tl.int64)
        * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
        + query_head_idx * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
        + tl.arange(0, NUM_SEGMENTS_PER_SEQ)[:, None] * HEAD_SIZE_V_PADDED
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
    """Reduce split-KV partials using TLE loads."""
    query_token_idx = tl.program_id(0)
    query_head_idx = tl.program_id(1)

    if IS_DECODE:
        seq_idx = query_token_idx
    else:
        seq_idx = find_seq_idx(
            query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, False
        )
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    tiles_per_segment = tl.cdiv(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
    act_num_segments = tl.cdiv(seq_len, tiles_per_segment * TILE_SIZE)
    segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full(
        [NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32
    )
    dim_mask = tl.where(tl.arange(0, HEAD_SIZE_V_PADDED) < HEAD_SIZE_V, 1, 0).to(
        tl.int1
    )

    segm_offset = (
        query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
        + query_head_idx * NUM_SEGMENTS_PER_SEQ
        + tl.arange(0, NUM_SEGMENTS_PER_SEQ)
    )
    segm_output_offset = (
        query_token_idx.to(tl.int64)
        * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
        + query_head_idx * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
        + tl.arange(0, NUM_SEGMENTS_PER_SEQ)[:, None] * HEAD_SIZE_V_PADDED
        + tl.arange(0, HEAD_SIZE_V_PADDED)[None, :]
    )
    # Load reducer partials through TLE.
    segm_output = tle.load(
        segm_output_ptr + segm_output_offset,
        mask=segm_mask[:, None] & dim_mask[None, :],
        other=0.0,
        cache_modifier=".cg",
        eviction_policy="evict_first",
        is_async=True,
    )

    segm_max = tl.load(segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf"))
    overall_max = tl.max(segm_max)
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


@triton.heuristics(values=_HEAD_SIZE_HEURISTICS)
@triton.jit
def _fallback_kernel_unified_attention_diffkv(
    # 2D writes output; 3D writes segment buffers.


    output_ptr,
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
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
    HEAD_SIZE_V: tl.constexpr,
    HEAD_SIZE_V_PADDED: tl.constexpr,
    USE_ALIBI_SLOPES: tl.constexpr,
    USE_ALIBI_SQRT: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    USE_SINKS: tl.constexpr,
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
    # Map each decode query directly to its sequence.

    IS_DECODE: tl.constexpr,
    SPLIT_HEADS: tl.constexpr,
    DEDUP_BLOCK_TABLE: tl.constexpr,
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
        tiles_per_segment = tl.cdiv(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
        if segm_idx * tiles_per_segment * TILE_SIZE >= seq_len:
            return
    else:
        tiles_per_segment = 0

    offs_m = tl.arange(0, BLOCK_M)
    offs_d_qk = tl.arange(0, HEAD_SIZE_QK_PADDED)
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

    dim_mask_qk = tl.where(offs_d_qk < HEAD_SIZE_QK, 1, 0).to(tl.int1)
    dim_mask_v = tl.where(offs_d_v < HEAD_SIZE_V, 1, 0).to(tl.int1)
    query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
    query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)

    # Split the 192-wide query head into 128 and 64 columns.

    if USE_SPLIT_QK:
        offs_d_qk_lo = tl.arange(0, 128)
        offs_d_qk_hi = 128 + tl.arange(0, 64)
        Q_lo = tl.load(
            query_ptr + query_offset_base + offs_d_qk_lo[None, :],
            mask=(offs_d_qk_lo < HEAD_SIZE_QK)[None, :]
            & query_mask_0[:, None]
            & query_mask_1[:, None],
            other=0.0,
        )
        Q_hi = tl.load(
            query_ptr + query_offset_base + offs_d_qk_hi[None, :],
            mask=(offs_d_qk_hi < HEAD_SIZE_QK)[None, :]
            & query_mask_0[:, None]
            & query_mask_1[:, None],
            other=0.0,
        )
    else:
        query_offset = query_offset_base + offs_d_qk[None, :]
        Q = tl.load(
            query_ptr + query_offset,
            mask=dim_mask_qk[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
            other=0.0,
        )

    block_table_offset = seq_idx * block_table_stride

    M = init_softmax_M(
        sink_ptr, query_offset_1, query_mask_1, segm_idx, BLOCK_M, USE_SINKS, IS_3D
    )
    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)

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

    for j in range(loop_lo, loop_hi):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len

        if DEDUP_BLOCK_TABLE and TILE_SIZE == 2 * BLOCK_SIZE:
            # Broadcast physical page IDs for two-page tiles.

            table_idx = (j * TILE_SIZE) // BLOCK_SIZE
            block_idx_0 = tl.load(
                block_tables_ptr + block_table_offset + table_idx,
                mask=j * TILE_SIZE < max_seq_prefix_len,
                other=0,
                cache_modifier=".ca",
            ).to(tl.int64)
            block_idx_1 = tl.load(
                block_tables_ptr + block_table_offset + table_idx + 1,
                mask=j * TILE_SIZE + BLOCK_SIZE < max_seq_prefix_len,
                other=0,
                cache_modifier=".ca",
            ).to(tl.int64)
            physical_block_idx = tl.where(
                offs_t < BLOCK_SIZE, block_idx_0, block_idx_1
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
            k_offset = k_offset_base + offs_d_qk[:, None] * stride_k_cache_3

            K_load = tl.load(
                key_cache_ptr + k_offset,
                mask=dim_mask_qk[:, None] & tile_mask[None, :],
                other=0.0,
            )
            K = K_load.to(Q.dtype)

        V_load = tl.load(
            value_cache_ptr + v_offset,
            mask=dim_mask_v[None, :] & tile_mask[:, None],
            other=0.0,
        )
        V = V_load.to(Q_lo.dtype if USE_SPLIT_QK else Q.dtype)

        query_abs_pos = context_len + query_pos[:, None]
        seq_mask = compute_causal_kv_seq_mask(
            query_abs_pos,
            seq_offset,
            SLIDING_WINDOW,
        )


        S = tl.zeros(shape=(BLOCK_M, TILE_SIZE), dtype=tl.float32)
        if USE_SPLIT_QK:
            S += scale * tl.dot(Q_lo, K_lo)
            S += scale * tl.dot(Q_hi, K_hi)
        else:
            S += scale * tl.dot(Q, K)

        if USE_SOFTCAP:
            S = apply_softcap(S, softcap)

        S = tl.where(
            query_mask_1[:, None] & query_mask_0[:, None] & seq_mask, S, float("-inf")
        )

        if USE_ALIBI_SLOPES:
            S = apply_alibi_to_score(
                S, alibi_slope, seq_offset, context_len, query_pos, USE_ALIBI_SQRT
            )

        M, L, P, alpha = softmax_step(S, M, L)
        acc = acc * alpha[:, None]

        if SLIDING_WINDOW:
            qpos_lo = q_block_local_idx * BLOCK_Q
            V = tl.where(
                (context_len + qpos_lo - seq_offset[:, None]) < SLIDING_WINDOW,
                V,
                0.0,
            )
        acc += tl.dot(P.to(V.dtype), V)


    if IS_3D:
        # Store partials for the fallback reducer.
        segm_output_offset = (
            query_offset_0[:, None].to(tl.int64)
            * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
            + query_offset_1[:, None] * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
            + segm_idx * HEAD_SIZE_V_PADDED
            + tl.arange(0, HEAD_SIZE_V_PADDED)[None, :]
        )
        tl.store(
            segm_output_ptr + segm_output_offset,
            acc,
            mask=dim_mask_v[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
        )
        store_segm_reduce_scalars(
            segm_max_ptr,
            segm_expsum_ptr,
            query_offset_0,
            query_offset_1,
            segm_idx,
            M,
            L,
            query_mask_0,
            query_mask_1,
            num_query_heads,
            NUM_SEGMENTS_PER_SEQ,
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


@triton.heuristics(values=_REDUCER_HEURISTICS)
@triton.jit
def _fallback_kernel_reduce_segments_diffkv(
    output_ptr,  # [num_tokens, num_query_heads, head_size_v]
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
    query_start_len_ptr,  # [num_seqs+1]
    BLOCK_Q: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    IS_DECODE: tl.constexpr,
):
    """Combine split-KV partials using the V head dimension."""
    query_token_idx = tl.program_id(0)
    query_head_idx = tl.program_id(1)

    if IS_DECODE:
        seq_idx = query_token_idx
    else:
        seq_idx = find_seq_idx(
            query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, False
        )
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    tiles_per_segment = tl.cdiv(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
    act_num_segments = tl.cdiv(seq_len, tiles_per_segment * TILE_SIZE)
    segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full(
        [NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32
    )
    dim_mask = tl.where(tl.arange(0, HEAD_SIZE_V_PADDED) < HEAD_SIZE_V, 1, 0).to(
        tl.int1
    )

    segm_offset = (
        query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
        + query_head_idx * NUM_SEGMENTS_PER_SEQ
        + tl.arange(0, NUM_SEGMENTS_PER_SEQ)
    )
    segm_max = tl.load(segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf"))
    overall_max = tl.max(segm_max)

    segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
    segm_expsum = segm_expsum * tl.exp(segm_max - overall_max)
    overall_expsum = tl.sum(segm_expsum)

    segm_output_offset = (
        query_token_idx.to(tl.int64)
        * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
        + query_head_idx * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_V_PADDED)
        + tl.arange(0, NUM_SEGMENTS_PER_SEQ)[:, None] * HEAD_SIZE_V_PADDED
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


if _DIFFKV_AUTOTUNE:
    _kernel_diffkv_autotuned = triton.autotune(
        configs=_TLE_MAIN_AUTOTUNE_CONFIGS,
        key=[
            "HEAD_SIZE_QK",
            "HEAD_SIZE_V",
            "BLOCK_M",
            "NUM_SEGMENTS_PER_SEQ",
            "IS_3D",
            "SPLIT_HEADS",
            "FUSED_REDUCER",
        ],
        pre_hook=_reset_tle_autotune_state,
    )(kernel_unified_attention_diffkv)
    _kernel_reduce_autotuned = triton.autotune(
        configs=_TLE_REDUCER_AUTOTUNE_CONFIGS,
        key=["HEAD_SIZE_V", "NUM_SEGMENTS_PER_SEQ", "IS_DECODE"],
    )(kernel_reduce_segments_diffkv)
    _kernel_reduce_async_autotuned = triton.autotune(
        configs=_TLE_REDUCER_AUTOTUNE_CONFIGS,
        key=["HEAD_SIZE_V", "NUM_SEGMENTS_PER_SEQ", "IS_DECODE"],
    )(kernel_reduce_segments_diffkv_async)
    _fallback_kernel_autotuned = triton.autotune(
        configs=_FALLBACK_AUTOTUNE_CONFIGS,
        key=[
            "HEAD_SIZE_QK",
            "HEAD_SIZE_V",
            "BLOCK_M",
            "NUM_SEGMENTS_PER_SEQ",
            "IS_3D",
            "SPLIT_HEADS",
            "DEDUP_BLOCK_TABLE",
        ],
    )(_fallback_kernel_unified_attention_diffkv)
    _fallback_reduce_kernel_autotuned = triton.autotune(
        configs=_FALLBACK_REDUCER_AUTOTUNE_CONFIGS,
        key=["HEAD_SIZE_V", "NUM_SEGMENTS_PER_SEQ", "IS_DECODE"],
    )(_fallback_kernel_reduce_segments_diffkv)
else:
    _kernel_diffkv_autotuned = kernel_unified_attention_diffkv
    _kernel_reduce_autotuned = kernel_reduce_segments_diffkv
    _kernel_reduce_async_autotuned = kernel_reduce_segments_diffkv_async
    _fallback_kernel_autotuned = _fallback_kernel_unified_attention_diffkv
    _fallback_reduce_kernel_autotuned = _fallback_kernel_reduce_segments_diffkv


def should_use_split_qk_diffkv(
    head_size_qk: int,
    max_seqlen_q: int,
    max_seqlen_k: int | None,
    num_seqs: int,
    use_3d: bool,
) -> bool:
    workload = _tle_workload_class(max_seqlen_k)
    return (
        head_size_qk == _OPTIMIZED_HEAD_SIZE_QK
        and max_seqlen_q == 1
        and workload is not None
        and (not use_3d or num_seqs <= 8 or num_seqs >= 16)
    )


@dataclass(frozen=True)
class _DiffKVLaunchConfig:
    """Derived launch parameters for one invocation."""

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


# Cache launch parameters derived from scalar descriptors.

@lru_cache(maxsize=128)
def _select_tle_launch_config(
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
    workload = _tle_workload_class(max_seqlen_k)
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

    # Use the unsplit grid to derive head splitting without a policy cycle.


    base_total_num_q_blocks = num_query_tokens // block_q + num_seqs
    base_launch_num_q_blocks = (
        num_seqs
        if is_decode and base_total_num_q_blocks > num_seqs
        else base_total_num_q_blocks
    )
    base_tile_size = get_tle_tile_size(
        use_3d,
        num_seqs,
        max_seqlen_k,
        base_total_num_q_blocks,
        num_kv_heads,
        num_sms,
        num_query_heads,
    )
    fused_reducer = fused_reducer_available and should_use_tle_fused_reducer(
        head_size_qk,
        head_size_v,
        max_seqlen_q,
        max_seqlen_k,
        num_seqs,
        block_size,
        use_3d,
    )
    split_heads = is_decode and should_split_tle_decode_heads(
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
            block_m = get_tle_decode_split_block_m(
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
    use_decode_fastpath = is_decode and total_num_q_blocks > num_seqs
    launch_num_q_blocks = num_seqs if use_decode_fastpath else total_num_q_blocks
    tile_size = get_tle_tile_size(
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
        else get_tle_num_stages(
            max_seqlen_k,
            num_seqs,
            use_3d,
            num_segments=num_segments,
            tile_size=tile_size,
            num_kv_heads=num_kv_heads,
        )
    )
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


def _unified_attention_diffkv_fallback(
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
    # Required softmax workspace for the 3D path.
    num_par_softmax_segments: int | None = None,
    softmax_segm_output: torch.Tensor | None = None,
    softmax_segm_max: torch.Tensor | None = None,
    softmax_segm_expsum: torch.Tensor | None = None,
    max_seqlen_k: int | None = None,
    path: str = "2d",
):
    _validate_attention_inputs(q, causal, sinks)

    use_alibi_slopes = alibi_slopes is not None

    block_size = v.shape[1]
    num_seqs = len(seqused_k)
    num_query_heads = q.shape[1]
    num_kv_heads = k.shape[2]
    num_queries_per_kv = num_query_heads // num_kv_heads
    head_size_qk = q.shape[2]
    head_size_v = v.shape[3]
    workload = _tle_workload_class(max_seqlen_k)

    BLOCK_M = (
        _LAUNCH.query_block_m
        if num_queries_per_kv <= _LAUNCH.query_block_m
        else triton.next_power_of_2(num_queries_per_kv)
    )
    BLOCK_Q = BLOCK_M // num_queries_per_kv

    total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs
    is_decode = max_seqlen_q == 1 and q.shape[0] == num_seqs
    launch_num_q_blocks = num_seqs if is_decode else total_num_q_blocks

    sliding_window_val = 1 + window_size[0] if window_size[0] >= 0 else 0

    use_3d = _resolve_3d_path(
        path,
        max_seqlen_q=max_seqlen_q,
        num_par_softmax_segments=num_par_softmax_segments,
        has_softmax_buffers=_has_softmax_buffers(
            softmax_segm_output, softmax_segm_max, softmax_segm_expsum
        ),
    )


    tile_size = (
        _LAUNCH.default_tile
        if not use_3d
        else (_LAUNCH.short_3d_tile if q.element_size() >= 2 else _LAUNCH.default_tile)
    )
    if use_3d and workload == "medium" and num_seqs >= 8:
        tile_size = _LAUNCH.default_tile
    fallback_split_qk = (
        use_3d
        and num_seqs <= 8
        and workload == "medium"
        and _has_optimized_head_layout(head_size_qk, head_size_v)
    )
    fallback_num_segments = num_par_softmax_segments
    fallback_dedup_block_table = (
        fallback_split_qk and tile_size == 2 * block_size
    )

    segm_output_ptr, segm_max_ptr, segm_expsum_ptr = _segment_pointers(
        out,
        use_3d,
        softmax_segm_output,
        softmax_segm_max,
        softmax_segm_expsum,
    )
    grid: tuple[Any, ...]
    if use_3d:
        grid = (
            launch_num_q_blocks,
            num_kv_heads,
            fallback_num_segments,
        )
        num_segments = fallback_num_segments
    else:
        grid = (launch_num_q_blocks, num_kv_heads)
        num_segments = 1

    _fallback_kernel_autotuned[grid](
        output_ptr=out,
        segm_output_ptr=segm_output_ptr,
        segm_max_ptr=segm_max_ptr,
        segm_expsum_ptr=segm_expsum_ptr,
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
        block_table_stride=block_table.stride(0),
        query_stride_0=q.stride(0),
        query_stride_1=q.stride(1),
        output_stride_0=out.stride(0),
        output_stride_1=out.stride(1),
        BLOCK_SIZE=block_size,
        TILE_SIZE=tile_size,
        HEAD_SIZE_QK=head_size_qk,
        USE_SPLIT_QK=fallback_split_qk,
        HEAD_SIZE_V=head_size_v,
        USE_ALIBI_SLOPES=use_alibi_slopes,
        USE_ALIBI_SQRT=use_alibi_sqrt,
        USE_SOFTCAP=(softcap > 0),
        USE_SINKS=(sinks is not None),
        SLIDING_WINDOW=sliding_window_val,
        stride_k_cache_0=k.stride(0),
        stride_k_cache_1=k.stride(1),
        stride_k_cache_2=k.stride(2),
        stride_k_cache_3=k.stride(3),
        stride_v_cache_0=v.stride(0),
        stride_v_cache_1=v.stride(1),
        stride_v_cache_2=v.stride(2),
        stride_v_cache_3=v.stride(3),
        query_start_len_ptr=cu_seqlens_q,
        BLOCK_Q=BLOCK_Q,
        num_seqs=num_seqs,
        BLOCK_M=BLOCK_M,
        NUM_SEGMENTS_PER_SEQ=num_segments,
        IS_3D=use_3d,
        IS_DECODE=is_decode,
        SPLIT_HEADS=False,
        DEDUP_BLOCK_TABLE=fallback_dedup_block_table,
    )

    if use_3d:

        reduce_num_warps = (
            2 if workload == "medium" and num_seqs >= 8
            else 1 if workload == "short" and num_seqs >= 8
            else 4
        )
        reducer_kwargs = {}
        if not _DIFFKV_AUTOTUNE:
            reducer_kwargs["num_warps"] = reduce_num_warps
        _fallback_reduce_kernel_autotuned[(q.shape[0], num_query_heads)](
            output_ptr=out,
            segm_output_ptr=softmax_segm_output,
            segm_max_ptr=softmax_segm_max,
            segm_expsum_ptr=softmax_segm_expsum,
            seq_lens_ptr=seqused_k,
            num_seqs=num_seqs,
            num_query_heads=num_query_heads,
            output_stride_0=out.stride(0),
            output_stride_1=out.stride(1),
            TILE_SIZE=tile_size,
            HEAD_SIZE_V=head_size_v,
            query_start_len_ptr=cu_seqlens_q,
            BLOCK_Q=BLOCK_Q,
            NUM_SEGMENTS_PER_SEQ=num_segments,
            IS_DECODE=is_decode,
            **reducer_kwargs,
        )


def _unified_attention_diffkv_tle(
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
    # Required softmax workspace for the 3D path.
    num_par_softmax_segments: int | None = None,
    softmax_segm_output: torch.Tensor | None = None,
    softmax_segm_max: torch.Tensor | None = None,
    softmax_segm_expsum: torch.Tensor | None = None,
    max_seqlen_k: int | None = None,
    fused_reducer_counter: torch.Tensor | None = None,
    path: str = "2d",
):
    _validate_attention_inputs(q, causal, sinks)

    use_alibi_slopes = alibi_slopes is not None

    block_size = v.shape[1]
    num_seqs = len(seqused_k)
    num_query_heads = q.shape[1]
    num_kv_heads = k.shape[2]
    num_queries_per_kv = num_query_heads // num_kv_heads
    head_size_qk = q.shape[2]
    head_size_v = v.shape[3]
    head_size_qk_padded = triton.next_power_of_2(head_size_qk)
    head_size_v_padded = triton.next_power_of_2(head_size_v)
    is_decode = max_seqlen_q == 1 and q.shape[0] == num_seqs
    sliding_window_val = 1 + window_size[0] if window_size[0] >= 0 else 0
    num_sms = _device_num_sms(q.device)
    launch = _select_tle_launch_config(
        head_size_qk=head_size_qk,
        head_size_v=head_size_v,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        num_seqs=num_seqs,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        num_query_tokens=q.shape[0],
        is_decode=is_decode,
        path=path,
        num_par_softmax_segments=num_par_softmax_segments,
        has_softmax_buffers=_has_softmax_buffers(
            softmax_segm_output, softmax_segm_max, softmax_segm_expsum
        ),
        num_sms=num_sms,
        fused_reducer_available=fused_reducer_counter is not None,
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
    dedup_block_table = launch.dedup_block_table
    fuse_reducer = launch.fuse_reducer
    main_kernel_kwargs = {}
    if not _DIFFKV_AUTOTUNE:
        main_kernel_kwargs = {
            "num_warps": get_tle_main_num_warps(
                max_seqlen_k,
                num_seqs,
                use_3d,
                split_heads,
                fuse_reducer,
            ),
            "num_stages": launch.loop_num_stages,
        }
    segm_output_ptr, segm_max_ptr, segm_expsum_ptr = _segment_pointers(
        out,
        use_3d,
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
    _kernel_diffkv_autotuned[grid](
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
        block_table_stride=block_table.stride(0),
        query_stride_0=q.stride(0),
        query_stride_1=q.stride(1),
        output_stride_0=out.stride(0),
        output_stride_1=out.stride(1),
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
        stride_k_cache_0=k.stride(0),
        stride_k_cache_1=k.stride(1),
        stride_k_cache_2=k.stride(2),
        stride_k_cache_3=k.stride(3),
        stride_v_cache_0=v.stride(0),
        stride_v_cache_1=v.stride(1),
        stride_v_cache_2=v.stride(2),
        stride_v_cache_3=v.stride(3),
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

    if use_3d and not fuse_reducer:
        use_async_reducer = should_use_async_tle_reducer(
            max_seqlen_k,
            q.shape[0],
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
            reducer_kwargs["num_warps"] = get_tle_reduce_num_warps(
                q.shape[0], num_query_heads, num_sms
            )
        reduce_kernel[(q.shape[0], num_query_heads)](
            output_ptr=out,
            segm_output_ptr=softmax_segm_output,
            segm_max_ptr=softmax_segm_max,
            segm_expsum_ptr=softmax_segm_expsum,
            seq_lens_ptr=seqused_k,
            num_seqs=num_seqs,
            num_query_heads=num_query_heads,
            output_stride_0=out.stride(0),
            output_stride_1=out.stride(1),
            TILE_SIZE=tile_size,
            HEAD_SIZE_V=head_size_v,
            HEAD_SIZE_V_PADDED=head_size_v_padded,
            query_start_len_ptr=cu_seqlens_q,
            BLOCK_Q=BLOCK_Q,
            NUM_SEGMENTS_PER_SEQ=num_segments,
            IS_DECODE=use_decode_fastpath,
            **reducer_kwargs,
        )


__all__ = [
    "DiffKVBackend",
    "DiffKVPath",
    "HAS_TLE",
    "USE_TLE",
    "REQUESTED_BACKEND",
    "SELECTED_BACKEND",
    "is_tle_available",
    "tle_import_error",
    "get_diffkv_backend_info",
    "get_num_par_softmax_segments",
    "should_use_tle_fused_reducer",
    "_normalize_path",
    "_select_tle_launch_config",
    "_tle_env_enabled",
    "_tle_workload_class",
    "_unified_attention_diffkv_fallback",
    "_unified_attention_diffkv_tle",
]


# Hygon decode specializations.

try:
    from triton.runtime.jit import DistributedRtContext as _DistRtContext
except Exception:  # noqa: BLE001  # pragma: no cover - defensive import
    _DistRtContext = None


@triton.jit
def window_kernel(Q, K, V, LENS, BT, O, q0: tl.constexpr, q1: tl.constexpr, k0: tl.constexpr, k1: tl.constexpr, k2: tl.constexpr, v0: tl.constexpr, v1: tl.constexpr, v2: tl.constexpr, ls: tl.constexpr, bt0: tl.constexpr, bt1: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, GROUP: tl.constexpr, SCALE: tl.constexpr, WINDOW: tl.constexpr, BLOCK_SIZE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    batch = tl.program_id(0)
    head_block = tl.program_id(1)
    splits = HQ // HKV // GROUP
    kvhead = head_block // splits
    head_start = kvhead * (HQ // HKV) + head_block % splits * GROUP
    rows = tl.arange(0, BM)
    heads = head_start + rows
    d0 = tl.arange(0, 128)
    d1 = 128 + tl.arange(0, 64)
    dv = tl.arange(0, 128)
    n = tl.load(LENS + batch * ls)
    start = tl.maximum(n - WINDOW, 0)
    token = start + tl.arange(0, BN)
    valid = (token < n) & (token >= 0)
    pages = tl.load(BT + batch * bt0 + token // BLOCK_SIZE * bt1, mask=valid, other=0).to(tl.int64)
    offset = token % BLOCK_SIZE
    qa = tl.load(Q + batch * q0 + heads[:, None] * q1 + d0[None, :], mask=rows[:, None] < GROUP, other=0)
    qb = tl.load(Q + batch * q0 + heads[:, None] * q1 + d1[None, :], mask=rows[:, None] < GROUP, other=0)
    ka = tl.load(K + pages[None, :] * k0 + offset[None, :] * k1 + kvhead * k2 + d0[:, None], mask=valid[None, :], other=0)
    kb = tl.load(K + pages[None, :] * k0 + offset[None, :] * k1 + kvhead * k2 + d1[:, None], mask=valid[None, :], other=0)
    score = (tl.dot(tl.trans(ka), tl.trans(qa)) + tl.dot(tl.trans(kb), tl.trans(qb))) * (SCALE * 1.4426950408889634)
    score = tl.where(valid[:, None], score, float('-inf'))
    mx = tl.max(score, 0)
    mx = tl.where(n > 0, mx, 0.0)
    p = tl.exp2(score - mx[None, :])
    denom = tl.sum(p, 0)
    vv = tl.load(V + pages[:, None] * v0 + offset[:, None] * v1 + kvhead * v2 + dv[None, :], mask=valid[:, None], other=0)
    acc = tl.dot(tl.trans(vv), p.to(tl.bfloat16))
    inverse = 1.0 / tl.maximum(denom, 1.0)
    out = acc * inverse[None, :]
    tl.store(O + (batch * HQ + heads[:, None]) * 128 + dv[None, :], tl.trans(out), mask=rows[:, None] < GROUP)


_SWA_WINDOW_WARPS = 4
_SWA_WINDOW_STAGES = 1

_SWA_WINDOW_KW = dict(
    HQ=64, HKV=8, GROUP=8, SCALE=192 ** -0.5, WINDOW=128,
    BLOCK_SIZE=16, BM=16, BN=128,
    num_warps=_SWA_WINDOW_WARPS, num_stages=_SWA_WINDOW_STAGES,
)


def _dist_lite_mode_active() -> bool:
    """Check distributed lite mode; bypass cached plans if the probe fails."""
    if _DistRtContext is None:
        return False
    try:
        return bool(_DistRtContext().is_lite_mode)
    except Exception:  # noqa: BLE001
        return True


_BYPASS_PLAN_CACHE = _dist_lite_mode_active()

# Cache compiled handles and scalar argument tails; pass tensors and streams per call.


def _plan_tensor_specializations(kernel_fn, tensors):
    """Build HCU descriptors; defer custom tensor protocols to the backend."""
    use_buffer = knobs.hcu.use_buffer_ops
    custom_base = "ptr_range" in torch.Tensor.__dict__
    backend = None
    descriptors = []
    for tensor in tensors:
        if type(tensor) is not torch.Tensor or custom_base or "ptr_range" in tensor.__dict__:
            if backend is None:
                device = driver.active.get_current_device()
                _, _, _, backend, _ = kernel_fn.device_caches[device]
            descriptors.append(backend.get_tensor_specialization(tensor, align=True))
        else:
            desc = "D" if tensor.data_ptr() % 16 == 0 else ""
            if use_buffer and tensor.untyped_storage().size() <= 2147483647:
                desc += "S"
            descriptors.append(desc)
    return tuple(descriptors)


_PLAN_CACHE: dict = {}


def _standard_launch(query, key_cache, value_cache, context_lens,
                     block_tables, out, b, kernel_fn=None, options=None):
    """Launch SWA through Triton and return the compiled kernel."""
    kernel_fn = window_kernel if kernel_fn is None else kernel_fn
    options = _SWA_WINDOW_KW if options is None else options
    return kernel_fn[(b, 8)](
        query,
        key_cache,
        value_cache,
        context_lens,
        block_tables,
        out,
        query.stride(0),
        query.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        context_lens.stride(0),
        block_tables.stride(0),
        block_tables.stride(1),
        **options,
    )


def swa_window_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    descriptor=None,
) -> torch.Tensor:
    """Launch last-128-token SWA with fresh output on the current stream."""
    if descriptor is None:
        b = query.shape[0]
        device, dtype = query.device, query.dtype
        shapes = (query.shape, key_cache.shape, value_cache.shape,
                  context_lens.shape, block_tables.shape)
        layout = (query.stride(), key_cache.stride(), value_cache.stride(),
                  context_lens.stride(), block_tables.stride())
    else:
        (device, dtype, b, qs, ks, vs, ls, bs,
         qst, kst, vst, lst, bst) = descriptor
        shapes = (qs, ks, vs, ls, bs)
        layout = (qst, kst, vst, lst, bst)
    out = torch.empty((b, 64, 128), dtype=dtype, device=device)
    key = (
        device.index, dtype, *layout, shapes,
        query.data_ptr() % 16,
        key_cache.data_ptr() % 16,
        value_cache.data_ptr() % 16,
        context_lens.data_ptr() % 16,
        block_tables.data_ptr() % 16,
        out.data_ptr() % 16,
    )
    plan = None if _BYPASS_PLAN_CACHE else _PLAN_CACHE.get(key)

    if plan is None:
        key_span = sum((size - 1) * stride for size, stride in zip(shapes[1], layout[1]))
        value_span = sum((size - 1) * stride for size, stride in zip(shapes[2], layout[2]))
        large_view = (max(key_span, value_span) + 1) * query.element_size() > 2147483647
        kernel_fn = window_chunk64_kernel if large_view else window_kernel
        options = dict(_SWA_WINDOW_KW, BN=64) if large_view else dict(_SWA_WINDOW_KW, num_warps=8)
        kernel = _standard_launch(query, key_cache, value_cache,
                                   context_lens, block_tables, out, b,
                                   kernel_fn=kernel_fn, options=options)
        if _BYPASS_PLAN_CACHE:
            return out
        # The binder tail excludes the six call-time tensors.
        device = driver.active.get_current_device()
        _, _, _, _, binder = kernel_fn.device_caches[device]
        bound_args, _, _ = binder(
            query,
            key_cache,
            value_cache,
            context_lens,
            block_tables,
            out,
            query.stride(0),
            query.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            context_lens.stride(0),
            block_tables.stride(0),
            block_tables.stride(1),
            **options,
        )
        tail = tuple(bound_args.values())[6:]
        _PLAN_CACHE[key] = (kernel, tail)
        return out


    kernel, tail = plan
    device = driver.active.get_current_device()
    stream = driver.active.get_current_stream(device)
    enter_hook, exit_hook = _current_launch_hooks()
    launch_metadata = None if enter_hook is None else kernel.launch_metadata(
        (b, 8, 1), stream,
        query, key_cache, value_cache, context_lens, block_tables, out,
        *tail)
    _launch = _HCU_ENTRY_CACHE.get(kernel)
    if _launch is None:
        _launch = _make_hcu_entry(kernel)
    _launch(
        b, 8, 1, stream, _launch.function, None, _launch.packed_metadata, launch_metadata,
        enter_hook, exit_hook, query, key_cache, value_cache, context_lens, block_tables, out,
        *tail,
    )
    return out



__all__ += ["window_kernel", "swa_window_attention"]


@triton.jit
def full_vector_kernel(Q, K, V, LENS, BT, O, q0: tl.constexpr, q1: tl.constexpr, k0: tl.constexpr, k1: tl.constexpr, k2: tl.constexpr, v0: tl.constexpr, v1: tl.constexpr, v2: tl.constexpr, ls: tl.constexpr, bt0: tl.constexpr, bt1: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, SCALE: tl.constexpr, WINDOW: tl.constexpr, BS: tl.constexpr, NK: tl.constexpr, THREE_D: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    kvh = h // (HQ // HKV)
    n = tl.load(LENS + b * ls)
    start = tl.maximum(n - WINDOW, 0) if WINDOW > 0 else 0
    token = start + tl.arange(0, NK)
    valid = token < n
    if WINDOW > 0:
        pages = tl.load(BT + b * bt0 + token // BS * bt1, mask=valid, other=0).to(tl.int64)
        kbase = pages * k0
        vbase = pages * v0
        off = token % BS
    else:
        page_index = tl.arange(0, NK // BS)
        pages = tl.load(BT + b * bt0 + page_index * bt1, mask=page_index * BS < n, other=0).to(tl.int64)
        kbase = tl.reshape(tl.broadcast_to((pages * k0)[:, None], (NK // BS, BS)), (NK,))
        vbase = tl.reshape(tl.broadcast_to((pages * v0)[:, None], (NK // BS, BS)), (NK,))
        if k0 % 16 == 0:
            kbase = tl.multiple_of(kbase, 16)
        if v0 % 16 == 0:
            vbase = tl.multiple_of(vbase, 16)
        off = tl.arange(0, NK) % BS
    dd = tl.arange(0, 64)
    score = tl.full((NK,), 0.0, tl.float32)
    for part in tl.static_range(0, 3):
        d = dd + part * 64
        q = tl.load(Q + b * q0 + h * q1 + d).to(tl.float32)
        kk = tl.load(K + kbase[:, None] + off[:, None] * k1 + kvh * k2 + d[None, :], mask=valid[:, None], other=0).to(tl.float32)
        score += tl.sum(kk * q[None, :], 1)
    score = tl.where(valid, score * (SCALE * 1.4426950408889634), float('-inf'))
    if THREE_D:
        local = tl.reshape(score, (4, NK // 4))
        lm = tl.max(local, 1)
        safe_m = tl.where(lm == float('-inf'), 0.0, lm)
        pp = tl.exp2(local - safe_m[:, None])
        ll = tl.sum(pp, 1)
        top = tl.max(lm, 0)
        weight = tl.where(ll > 0, tl.exp2(lm - top), 0.0)
        denom = tl.maximum(tl.sum(ll * weight, 0), 1.0)
        inverse = 1.0 / denom
        for part in tl.static_range(0, 2):
            d = dd + part * 64
            val = tl.load(V + vbase[:, None] + off[:, None] * v1 + kvh * v2 + d[None, :], mask=valid[:, None], other=0).to(tl.float32)
            chunks = tl.reshape(val, (4, NK // 4, 64))
            sums = tl.sum(chunks * pp[:, :, None], 1)
            out = tl.sum(sums * weight[:, None], 0) * inverse
            tl.store(O + (b * HQ + h) * 128 + d, out)
    else:
        top = tl.max(score, 0)
        top = tl.where(n > 0, top, 0.0)
        pp = tl.exp2(score - top)
        denom = tl.maximum(tl.sum(pp, 0), 1.0)
        inverse = 1.0 / denom
        for part in tl.static_range(0, 2):
            d = dd + part * 64
            val = tl.load(V + vbase[:, None] + off[:, None] * v1 + kvh * v2 + d[None, :], mask=valid[:, None], other=0).to(tl.float32)
            out = tl.sum(val * pp[:, None], 0) * inverse
            tl.store(O + (b * HQ + h) * 128 + d, out)


_FULL_VECTOR_PLANS: dict = {}


def full_vector_attention(query, key_cache, value_cache, context_lens,
                          block_tables, capacity: int, path: str, descriptor=None):
    """Run Full B1 KV512/2048 with device-provided lengths."""
    if descriptor is None:
        b, device, dtype = query.shape[0], query.device, query.dtype
        layout = (query.stride(), key_cache.stride(), value_cache.stride(),
                  context_lens.stride(), block_tables.stride())
    else:
        device, dtype, b, capacity, layout = descriptor
    out = torch.empty((b, 64, 128), dtype=dtype, device=device)
    key = (capacity, path, device.index, dtype, *layout,
           _plan_tensor_specializations(full_vector_kernel,
               (query, key_cache, value_cache, context_lens, block_tables, out)))
    args = (query, key_cache, value_cache, context_lens, block_tables, out)
    plan = None if _BYPASS_PLAN_CACHE else _FULL_VECTOR_PLANS.get(key)
    if plan is None:
        strides = (layout[0][0], layout[0][1],
                   layout[1][0], layout[1][1], layout[1][2],
                   layout[2][0], layout[2][1], layout[2][2],
                   layout[3][0], layout[4][0], layout[4][1])
        config = dict(HQ=64, HKV=4, SCALE=192 ** -0.5, WINDOW=-1,
                      BS=16, NK=capacity, THREE_D=(path == "3d" and capacity > 512),
                      num_warps=4 if capacity == 512 else 16, num_stages=1)
        kernel = full_vector_kernel[(b, 64)](*args, *strides, **config)
        if not _BYPASS_PLAN_CACHE:
            device = driver.active.get_current_device()
            _, _, _, _, binder = full_vector_kernel.device_caches[device]
            bound_args, _, _ = binder(*args, *strides, **config)
            _FULL_VECTOR_PLANS[key] = (kernel, tuple(bound_args.values())[6:])
        return out
    kernel, tail = plan
    device = driver.active.get_current_device()
    stream = driver.active.get_current_stream(device)
    enter_hook, exit_hook = _current_launch_hooks()
    metadata = None if enter_hook is None else kernel.launch_metadata((b, 64, 1), stream, *args, *tail)
    _launch = _HCU_ENTRY_CACHE.get(kernel)
    if _launch is None:
        _launch = _make_hcu_entry(kernel)
    _launch(
        b, 64, 1, stream, _launch.function, None, _launch.packed_metadata, metadata, enter_hook,
        exit_hook, *args, *tail,
    )
    return out



__all__ += ["full_vector_kernel", "full_vector_attention"]


@triton.jit
def full_split_kernel(Q, K, V, LENS, BT, W, q0: tl.constexpr, q1: tl.constexpr, k0: tl.constexpr, k1: tl.constexpr, k2: tl.constexpr, v0: tl.constexpr, v1: tl.constexpr, v2: tl.constexpr, ls: tl.constexpr, bt0: tl.constexpr, bt1: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, GROUP: tl.constexpr, SCALE: tl.constexpr, BS: tl.constexpr, BN: tl.constexpr, SEGMENTS: tl.constexpr, BATCH: tl.constexpr, DIRECT: tl.constexpr = False):
    b = tl.program_id(0)
    head_block = tl.program_id(1)
    head_splits = HQ // HKV // GROUP
    kvh = head_block // head_splits
    rr = tl.arange(0, 16)
    hh = kvh * (HQ // HKV) + head_block % head_splits * GROUP + rr
    da = tl.arange(0, 128)
    db = 128 + tl.arange(0, 64)
    dv = tl.arange(0, 128)
    n = tl.load(LENS + b * ls)
    qa = tl.load(Q + b * q0 + hh[:, None] * q1 + da[None, :], mask=rr[:, None] < GROUP, other=0)
    qb = tl.load(Q + b * q0 + hh[:, None] * q1 + db[None, :], mask=rr[:, None] < GROUP, other=0)
    seg = tl.program_id(2)
    tiles = tl.cdiv(n, SEGMENTS * BN)
    begin = seg * tiles * BN
    end = tl.minimum(n, begin + tiles * BN)
    mx = tl.full((16,), float('-inf'), tl.float32)
    denom = tl.full((16,), 0.0, tl.float32)
    acc = tl.full((128, 16), 0.0, tl.float32)
    for cursor in range(begin, end, BN):
        token = cursor + tl.arange(0, BN)
        valid = token < n
        pages = tl.load(BT + b * bt0 + token // BS * bt1, mask=valid, other=0).to(tl.int64)
        off = token % BS
        ka = tl.load(K + pages[None, :] * k0 + off[None, :] * k1 + kvh * k2 + da[:, None], mask=valid[None, :], other=0)
        kb = tl.load(K + pages[None, :] * k0 + off[None, :] * k1 + kvh * k2 + db[:, None], mask=valid[None, :], other=0)
        score = (tl.dot(tl.trans(ka), tl.trans(qa)) + tl.dot(tl.trans(kb), tl.trans(qb))) * (SCALE * 1.4426950408889634)
        score = tl.where(valid[:, None], score, float('-inf'))
        new_m = tl.maximum(mx, tl.max(score, 0))
        alpha = tl.exp2(mx - new_m)
        prob = tl.exp2(score - new_m[None, :])
        vv = tl.load(V + pages[:, None] * v0 + off[:, None] * v1 + kvh * v2 + dv[None, :], mask=valid[:, None], other=0)
        acc = acc * alpha[None, :] + tl.dot(tl.trans(vv), prob.to(tl.bfloat16))
        denom = denom * alpha + tl.sum(prob, 0)
        mx = new_m
    if DIRECT:
        tl.static_assert(SEGMENTS == 1)
        inverse = 1.0 / tl.maximum(denom, 1.0)
        value = acc * inverse[None, :]
        tl.store(W + (b * HQ + hh[None, :]) * 128 + dv[:, None], value, mask=rr[None, :] < GROUP)
    else:
        total_b = BATCH
        A = W
        M = W + total_b * HQ * SEGMENTS * 128
        L = M + total_b * HQ * SEGMENTS
        tl.store(A + ((b * HQ + hh[:, None]) * SEGMENTS + seg) * 128 + dv[None, :], tl.trans(acc), mask=rr[:, None] < GROUP)
        tl.store(M + (b * HQ + hh) * SEGMENTS + seg, mx, mask=rr < GROUP)
        tl.store(L + (b * HQ + hh) * SEGMENTS + seg, denom, mask=rr < GROUP)

@triton.jit
def full_split_reduce_kernel(W, O, HQ: tl.constexpr, SEGMENTS: tl.constexpr, BATCH: tl.constexpr):
    total_b = BATCH
    A = W
    M = W + total_b * HQ * SEGMENTS * 128
    L = M + total_b * HQ * SEGMENTS
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.arange(0, SEGMENTS)
    d = tl.arange(0, 128)
    m = tl.load(M + (b * HQ + h) * SEGMENTS + s)
    l = tl.load(L + (b * HQ + h) * SEGMENTS + s)
    top = tl.max(m, 0)
    weight = tl.where(l > 0, tl.exp2(m - top), 0.0)
    a = tl.load(A + ((b * HQ + h) * SEGMENTS + s[:, None]) * 128 + d[None, :])
    inverse = 1.0 / tl.maximum(tl.sum(l * weight, 0), 1.0)
    value = tl.sum(a * weight[:, None], 0) * inverse
    tl.store(O + (b * HQ + h) * 128 + d, value)


_FULL_SPLIT_PLANS: dict = {}


def _full_split_segments(batch: int, capacity: int) -> int:
    """Choose the split count from batch and cache capacity."""
    if capacity <= 512:
        return 2 if batch == 32 else 4
    if capacity <= 2048:
        return 8 if batch <= 8 else 4
    if capacity <= 8192:
        return 32 if batch == 1 else (8 if batch == 32 else 16)
    return 32 if batch <= 8 else 16


def full_split_attention(query, key_cache, value_cache, context_lens,
                         block_tables, capacity: int, descriptor=None):
    """Run the default Full path with fresh output and workspace."""
    if descriptor is None:
        b, device, dtype = query.shape[0], query.device, query.dtype
        layout = (query.stride(), key_cache.stride(), value_cache.stride(),
                  context_lens.stride(), block_tables.stride())
    else:
        device, dtype, b, capacity, layout = descriptor
    if b >= 8 and capacity <= 512:
        return full_single_attention(query, key_cache, value_cache, context_lens,
                                     block_tables, (device, dtype, b, capacity, layout))
    segments = _full_split_segments(b, capacity)
    reduce_heads = 16 if b >= 8 else 64
    reducer = full_group_reduce_kernel if b >= 8 else full_split_reduce_kernel
    reduce_warps = 4 if b >= 8 else 2
    out = torch.empty((b, 64, 128), device=device, dtype=dtype)
    workspace = torch.empty((b * 64 * segments * 130,), device=device,
                            dtype=torch.float32)
    key = (b, capacity, segments, device.index, dtype, *layout,
           _plan_tensor_specializations(full_split_kernel,
               (query, key_cache, value_cache, context_lens, block_tables, workspace)),
           _plan_tensor_specializations(reducer, (workspace, out)))
    main_args = (query, key_cache, value_cache, context_lens, block_tables, workspace)
    reduce_args = (workspace, out)
    plan = None if _BYPASS_PLAN_CACHE else _FULL_SPLIT_PLANS.get(key)
    if plan is None:
        strides = (layout[0][0], layout[0][1],
                   layout[1][0], layout[1][1], layout[1][2],
                   layout[2][0], layout[2][1], layout[2][2],
                   layout[3][0], layout[4][0], layout[4][1])
        options = dict(HQ=64, HKV=4, GROUP=16, SCALE=192 ** -0.5,
                       BS=16, BN=64, SEGMENTS=segments, BATCH=b,
                       num_warps=4, num_stages=1)
        descriptors = key[10]
        buffer_kv = "S" in descriptors[1] and "S" in descriptors[2]
        kernel_fn = full_buffer_paged_kernel if buffer_kv else full_split_kernel
        mk = kernel_fn[(b, 4, segments)](*main_args, *strides, **options)
        rk = reducer[(b, reduce_heads)](
            *reduce_args, 64, segments, b, num_warps=reduce_warps, num_stages=1)
        if not _BYPASS_PLAN_CACHE:
            current_device = driver.active.get_current_device()
            _, _, _, _, main_binder = kernel_fn.device_caches[current_device]
            ma, _, _ = main_binder(*main_args, *strides, **options)
            _, _, _, _, reduce_binder = reducer.device_caches[current_device]
            ra, _, _ = reduce_binder(*reduce_args, 64, segments, b,
                                    num_warps=reduce_warps, num_stages=1)
            _FULL_SPLIT_PLANS[key] = (mk, tuple(ma.values())[6:],
                                     rk, tuple(ra.values())[2:])
        return out
    mk, mt, rk, rt = plan
    current_device = driver.active.get_current_device()
    stream = driver.active.get_current_stream(current_device)
    enter_hook, exit_hook = _current_launch_hooks()
    metadata = None if enter_hook is None else mk.launch_metadata((b, 4, segments), stream, *main_args, *mt)
    _launch = _HCU_ENTRY_CACHE.get(mk)
    if _launch is None:
        _launch = _make_hcu_entry(mk)
    _launch(
        b, 4, segments, stream, _launch.function, None, _launch.packed_metadata, metadata,
        enter_hook, exit_hook, *main_args, *mt,
    )
    stream = driver.active.get_current_stream(current_device)
    enter_hook, exit_hook = _current_launch_hooks()
    metadata = None if enter_hook is None else rk.launch_metadata((b, reduce_heads, 1), stream, *reduce_args, *rt)
    _launch = _HCU_ENTRY_CACHE.get(rk)
    if _launch is None:
        _launch = _make_hcu_entry(rk)
    _launch(
        b, reduce_heads, 1, stream, _launch.function, None, _launch.packed_metadata, metadata,
        enter_hook, exit_hook, *reduce_args, *rt,
    )
    return out



__all__ += ["full_split_kernel", "full_split_reduce_kernel", "full_split_attention"]


@triton.jit
def window_chunk64_kernel(Q, K, V, LENS, BT, O, q0: tl.constexpr, q1: tl.constexpr, k0: tl.constexpr, k1: tl.constexpr, k2: tl.constexpr, v0: tl.constexpr, v1: tl.constexpr, v2: tl.constexpr, ls: tl.constexpr, bt0: tl.constexpr, bt1: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, GROUP: tl.constexpr, SCALE: tl.constexpr, WINDOW: tl.constexpr, BLOCK_SIZE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    batch = tl.program_id(0)
    head_block = tl.program_id(1)
    splits = HQ // HKV // GROUP
    kvhead = head_block // splits
    rows = tl.arange(0, BM)
    heads = kvhead * (HQ // HKV) + head_block % splits * GROUP + rows
    d0 = tl.arange(0, 128)
    d1 = 128 + tl.arange(0, 64)
    dv = tl.arange(0, 128)
    n = tl.load(LENS + batch * ls)
    start = tl.maximum(n - WINDOW, 0)
    qa = tl.load(Q + batch * q0 + heads[:, None] * q1 + d0[None, :], mask=rows[:, None] < GROUP, other=0)
    qb = tl.load(Q + batch * q0 + heads[:, None] * q1 + d1[None, :], mask=rows[:, None] < GROUP, other=0)
    mx = tl.full((BM,), float('-inf'), tl.float32)
    denom = tl.full((BM,), 0.0, tl.float32)
    acc = tl.full((128, BM), 0.0, tl.float32)
    for chunk in tl.static_range(0, WINDOW // BN):
        token = start + chunk * BN + tl.arange(0, BN)
        valid = token < n
        pages = tl.load(BT + batch * bt0 + token // BLOCK_SIZE * bt1, mask=valid, other=0).to(tl.int64)
        offset = token % BLOCK_SIZE
        ka = tl.load(K + pages[None, :] * k0 + offset[None, :] * k1 + kvhead * k2 + d0[:, None], mask=valid[None, :], other=0)
        kb = tl.load(K + pages[None, :] * k0 + offset[None, :] * k1 + kvhead * k2 + d1[:, None], mask=valid[None, :], other=0)
        score = (tl.dot(tl.trans(ka), tl.trans(qa)) + tl.dot(tl.trans(kb), tl.trans(qb))) * (SCALE * 1.4426950408889634)
        score = tl.where(valid[:, None], score, float('-inf'))
        next_m = tl.maximum(mx, tl.max(score, 0))
        safe_m = tl.where(next_m == float('-inf'), 0.0, next_m)
        alpha = tl.exp2(mx - safe_m)
        prob = tl.exp2(score - safe_m[None, :])
        vv = tl.load(V + pages[:, None] * v0 + offset[:, None] * v1 + kvhead * v2 + dv[None, :], mask=valid[:, None], other=0)
        acc = tl.dot(tl.trans(vv), prob.to(tl.bfloat16), acc * alpha[None, :])
        denom = denom * alpha + tl.sum(prob, 0)
        mx = next_m
    inverse = 1.0 / tl.maximum(denom, 1.0)
    value = acc * inverse[None, :]
    tl.store(O + (batch * HQ + heads[:, None]) * 128 + dv[None, :], tl.trans(value), mask=rows[:, None] < GROUP)




@triton.jit
def full_buffer_paged_kernel(Q, K, V, LENS, BT, W, q0: tl.constexpr, q1: tl.constexpr, k0: tl.constexpr, k1: tl.constexpr, k2: tl.constexpr, v0: tl.constexpr, v1: tl.constexpr, v2: tl.constexpr, ls: tl.constexpr, bt0: tl.constexpr, bt1: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, GROUP: tl.constexpr, SCALE: tl.constexpr, BS: tl.constexpr, BN: tl.constexpr, SEGMENTS: tl.constexpr, BATCH: tl.constexpr, DIRECT: tl.constexpr = False):
    b = tl.program_id(0)
    head_block = tl.program_id(1)
    head_splits = HQ // HKV // GROUP
    kvh = head_block // head_splits
    rr = tl.arange(0, 16)
    hh = kvh * (HQ // HKV) + head_block % head_splits * GROUP + rr
    da = tl.arange(0, 128)
    db = 128 + tl.arange(0, 64)
    dv = tl.arange(0, 128)
    n = tl.load(LENS + b * ls)
    qa = tl.load(Q + b * q0 + hh[:, None] * q1 + da[None, :], mask=rr[:, None] < GROUP, other=0)
    qb = tl.load(Q + b * q0 + hh[:, None] * q1 + db[None, :], mask=rr[:, None] < GROUP, other=0)
    seg = tl.program_id(2)
    tiles = tl.cdiv(n, SEGMENTS * BN)
    begin = seg * tiles * BN
    end = tl.minimum(n, begin + tiles * BN)
    mx = tl.full((16,), float('-inf'), tl.float32)
    denom = tl.full((16,), 0.0, tl.float32)
    acc = tl.full((128, 16), 0.0, tl.float32)
    for cursor in range(begin, end, BN):
        token = cursor + tl.arange(0, BN)
        valid = token < n
        page_index = cursor // BS + tl.arange(0, BN // BS)
        pages = tl.load(BT + b * bt0 + page_index * bt1, mask=page_index * BS < n, other=0).to(tl.int64)
        kbase = tl.reshape(tl.broadcast_to((pages * k0)[:, None], (BN // BS, BS)), (BN,))
        vbase = tl.reshape(tl.broadcast_to((pages * v0)[:, None], (BN // BS, BS)), (BN,))
        if k0 % 16 == 0:
            kbase = tl.multiple_of(kbase, 16)
        if v0 % 16 == 0:
            vbase = tl.multiple_of(vbase, 16)
        off = tl.arange(0, BN) % BS
        ka = tl.load(K + kbase[None, :] + off[None, :] * k1 + kvh * k2 + da[:, None], mask=valid[None, :], other=0)
        kb = tl.load(K + kbase[None, :] + off[None, :] * k1 + kvh * k2 + db[:, None], mask=valid[None, :], other=0)
        score = (tl.dot(tl.trans(ka), tl.trans(qa)) + tl.dot(tl.trans(kb), tl.trans(qb))) * (SCALE * 1.4426950408889634)
        score = tl.where(valid[:, None], score, float('-inf'))
        new_m = tl.maximum(mx, tl.max(score, 0))
        alpha = tl.exp2(mx - new_m)
        prob = tl.exp2(score - new_m[None, :])
        vv = tl.load(V + vbase[:, None] + off[:, None] * v1 + kvh * v2 + dv[None, :], mask=valid[:, None], other=0)
        acc = acc * alpha[None, :] + tl.dot(tl.trans(vv), prob.to(tl.bfloat16))
        denom = denom * alpha + tl.sum(prob, 0)
        mx = new_m
    if DIRECT:
        tl.static_assert(SEGMENTS == 1)
        inverse = 1.0 / tl.maximum(denom, 1.0)
        value = acc * inverse[None, :]
        tl.store(W + (b * HQ + hh[None, :]) * 128 + dv[:, None], value, mask=rr[None, :] < GROUP)
    else:
        total_b = BATCH
        A = W
        M = W + total_b * HQ * SEGMENTS * 128
        L = M + total_b * HQ * SEGMENTS
        tl.store(A + ((b * HQ + hh[:, None]) * SEGMENTS + seg) * 128 + dv[None, :], tl.trans(acc), mask=rr[:, None] < GROUP)
        tl.store(M + (b * HQ + hh) * SEGMENTS + seg, mx, mask=rr < GROUP)
        tl.store(L + (b * HQ + hh) * SEGMENTS + seg, denom, mask=rr < GROUP)



__all__ += ["full_buffer_paged_kernel"]


@triton.jit
def full_group_reduce_kernel(W, O, HQ: tl.constexpr, SEGMENTS: tl.constexpr, BATCH: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1) * 4 + tl.arange(0, 4)
    s = tl.arange(0, SEGMENTS)
    d = tl.arange(0, 128)
    M = W + BATCH * HQ * SEGMENTS * 128
    L = M + BATCH * HQ * SEGMENTS
    offset = (b * HQ + h[:, None]) * SEGMENTS + s[None, :]
    m = tl.load(M + offset)
    l = tl.load(L + offset)
    top = tl.max(m, 1)
    weight = tl.where(l > 0, tl.exp2(m - top[:, None]), 0.0)
    a = tl.load(W + offset[:, :, None] * 128 + d[None, None, :])
    numerator = tl.sum(a * weight[:, :, None], 1)
    denominator = tl.maximum(tl.sum(l * weight, 1), 1.0)
    inverse = 1.0 / denominator
    value = numerator * inverse[:, None]
    tl.store(O + (b * HQ + h[:, None]) * 128 + d[None, :], value)

__all__ += ["full_group_reduce_kernel"]




_FULL_SINGLE_PLANS: dict = {}


def full_single_attention(query, key_cache, value_cache, context_lens,
                          block_tables, descriptor):
    """Run short Full in one launch with fresh output."""
    device, dtype, b, capacity, layout = descriptor
    out = torch.empty((b, 64, 128), device=device, dtype=dtype)
    args = (query, key_cache, value_cache, context_lens, block_tables, out)
    descriptors = _plan_tensor_specializations(full_split_kernel, args)
    group = 16
    head_blocks = 64 // group
    tile = 128
    key = (b, capacity, group, tile, device.index, dtype, *layout, descriptors)
    plan = None if _BYPASS_PLAN_CACHE else _FULL_SINGLE_PLANS.get(key)
    if plan is None:
        strides = (layout[0][0], layout[0][1],
                   layout[1][0], layout[1][1], layout[1][2],
                   layout[2][0], layout[2][1], layout[2][2],
                   layout[3][0], layout[4][0], layout[4][1])
        options = dict(HQ=64, HKV=4, GROUP=group, SCALE=192 ** -0.5,
                       BS=16, BN=tile, SEGMENTS=1, BATCH=b, DIRECT=True,
                       num_warps=4, num_stages=1)
        kernel_fn = full_buffer_paged_kernel if all("S" in descriptors[i] for i in (1, 2)) else full_split_kernel
        kernel = kernel_fn[(b, head_blocks)](*args, *strides, **options)
        if not _BYPASS_PLAN_CACHE:
            current_device = driver.active.get_current_device()
            _, _, _, _, binder = kernel_fn.device_caches[current_device]
            bound_args, _, _ = binder(*args, *strides, **options)
            _FULL_SINGLE_PLANS[key] = (kernel, tuple(bound_args.values())[6:])
        return out
    kernel, tail = plan
    current_device = driver.active.get_current_device()
    stream = driver.active.get_current_stream(current_device)
    enter_hook, exit_hook = _current_launch_hooks()
    metadata = None if enter_hook is None else kernel.launch_metadata((b, head_blocks, 1), stream, *args, *tail)
    _launch = _HCU_ENTRY_CACHE.get(kernel)
    if _launch is None:
        _launch = _make_hcu_entry(kernel)
    _launch(
        b, head_blocks, 1, stream, _launch.function, None, _launch.packed_metadata, metadata,
        enter_hook, exit_hook, *args, *tail,
    )
    return out


__all__ += ["full_single_attention"]


_TRITON_HOOK_CHAIN_TYPE = getattr(knobs, "HookChain", None)


def _current_launch_hooks():
    """Skip only two empty stock chains; preserve active or custom hooks."""
    enter = knobs.runtime.launch_enter_hook
    leave = knobs.runtime.launch_exit_hook
    for hook in (enter, leave):
        if hook is None:
            continue
        if type(hook) is not _TRITON_HOOK_CHAIN_TYPE:
            return enter, leave
        calls = getattr(hook, "calls", None)
        if type(calls) is not list or calls:
            return enter, leave
    return None, None


_HCU_ENTRY_CACHE: dict = {}


def _make_hcu_entry(kernel):
    """Bind the stock HCU launcher when profiling needs no scratch."""
    original = kernel.run
    raw = (type(original).__module__ == "triton.backends.hcu.driver"
           and type(original).__name__ == "HIPLauncher"
           and original.profile_scratch_size == 0)
    if raw:
        entry = _hcu_partial(original.launch, original.launch_cooperative_grid)
    else:
        # The standard wrapper handles scratch allocation.
        def entry(grid_x, grid_y, grid_z, stream, function, _unused_scratch, *args):
            original(grid_x, grid_y, grid_z, stream, function, *args)
    entry.function = kernel.function
    entry.packed_metadata = kernel.packed_metadata
    _HCU_ENTRY_CACHE[kernel] = entry
    return entry
