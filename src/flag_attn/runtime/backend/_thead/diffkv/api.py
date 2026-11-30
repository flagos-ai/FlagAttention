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

"""Public API and host launcher for T-Head PPU DiffKV Triton attention."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Final, Literal, cast

import torch
import triton

from .kernels import (
    diffkv_reduce_segments_kernel,
    diffkv_unified_attention_kernel,
)

OP_NAME: Final = "diffkv_attention"

DiffKVPath = Literal["2d", "3d"]
DiffKVBackend = Literal["auto", "triton"]

_SUPPORTED_PATHS: Final = frozenset(("2d", "3d"))
_SUPPORTED_BACKENDS: Final = frozenset(("auto", "triton"))

# Spec-decode verify split-KV grouping (matches vLLM DiffKV 3D spec path).
_SPEC_3D_MAX_Q: Final = 16
_SPEC_3D_BLOCK_M: Final = 128
_SPEC_3D_NUM_WARPS: Final = 8
_SPEC_3D_TILE: Final = 16
_DEFAULT_BLOCK_M: Final = 16
_DEFAULT_2D_TILE: Final = 32
_DEFAULT_3D_TILE: Final = 16
_MAX_SEGMENTS: Final = 128
_TARGET_CTA_WAVES_PER_SM: Final = 2


@lru_cache(maxsize=8)
def _get_num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _device_num_sms(device: torch.device) -> int:
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    return _get_num_sms(device_index)


def _normalize_path(path: DiffKVPath | str) -> DiffKVPath:
    normalized = path.strip().lower()
    if normalized not in _SUPPORTED_PATHS:
        raise ValueError(f"path must be '2d' or '3d', got {path!r}")
    return cast(DiffKVPath, normalized)


def _validate_backend(backend: DiffKVBackend | str | None) -> None:
    if backend is None:
        return
    normalized = backend.strip().lower()
    if normalized not in _SUPPORTED_BACKENDS:
        raise ValueError(
            f"T-Head DiffKV backend supports 'auto' or 'triton', got {backend!r}"
        )


def _compute_q_block_layout(
    num_tokens: int,
    num_seqs: int,
    num_queries_per_kv: int,
    block_m: int | None = None,
) -> tuple[int, int, int]:
    """Derive ``(block_m, block_q, total_num_q_blocks)`` for a batch."""
    if block_m is None:
        block_m = (
            _DEFAULT_BLOCK_M
            if num_queries_per_kv <= _DEFAULT_BLOCK_M
            else triton.next_power_of_2(num_queries_per_kv)
        )
    block_q = block_m // num_queries_per_kv
    total_num_q_blocks = num_tokens // block_q + num_seqs
    return block_m, block_q, total_num_q_blocks


def _select_num_segments(
    max_seqlen_k: int,
    total_num_q_blocks: int,
    num_kv_heads: int,
    num_sms: int,
    tile_size: int,
) -> int:
    """Choose a power-of-two split-KV segment count targeting ~2 CTA waves/SM."""
    if max_seqlen_k <= 0 or total_num_q_blocks <= 0 or num_kv_heads <= 0:
        return 1
    base_programs = total_num_q_blocks * num_kv_heads
    target_programs = max(base_programs, _TARGET_CTA_WAVES_PER_SM * max(num_sms, 1))
    desired = max(1, math.ceil(target_programs / base_programs))
    segments = 1
    while segments < desired:
        segments <<= 1
    segments = min(segments, _MAX_SEGMENTS)
    total_tiles = math.ceil(max_seqlen_k / max(tile_size, 1))
    max_useful = 1 << max(total_tiles.bit_length() - 1, 0)
    return min(segments, max_useful)


def _validate_public_inputs(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    window_size: int,
) -> tuple[int, int, int, int]:
    """Validate paged DiffKV attention inputs."""
    if query.ndim != 3 or key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError(
            "expected query [B, Hq, Dqk] and paged key/value "
            "[num_blocks, block_size, Hkv, D]"
        )
    if context_lens.ndim != 1 or block_tables.ndim != 2:
        raise ValueError(
            "context_lens must be [B] and block_tables must be [B, max_blocks]"
        )
    tensors = (query, key_cache, value_cache, context_lens, block_tables)
    if query.device.type != "cuda":
        raise ValueError("DiffKV requires all inputs on CUDA")
    if any(tensor.device != query.device for tensor in tensors):
        raise ValueError("all DiffKV inputs must be on the same CUDA device")
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("DiffKV supports float16 and bfloat16 query tensors")
    if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
        raise TypeError("query, key_cache, and value_cache must have the same dtype")

    batch, num_query_heads, head_size_qk = query.shape
    _, _, num_kv_heads, key_head_size = key_cache.shape
    if (
        value_cache.shape[:3] != key_cache.shape[:3]
        or key_head_size != head_size_qk
        or num_query_heads % num_kv_heads != 0
        or context_lens.numel() != batch
        or block_tables.shape[0] != batch
    ):
        raise ValueError("invalid DiffKV cache or batch layout")
    if window_size == 0 or window_size < -1:
        raise ValueError("window_size must be -1 or a positive token count")
    return batch, num_query_heads, head_size_qk, value_cache.shape[3]


def unified_attention_diffkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    window_size: tuple[int, int],
    block_table: torch.Tensor,
    softcap: float,
    max_seqlen_q: int = 1,
    alibi_slopes: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    use_alibi_sqrt: bool = False,
    seq_threshold_3D: int | None = None,
    num_par_softmax_segments: int | None = None,
    softmax_segm_output: torch.Tensor | None = None,
    softmax_segm_max: torch.Tensor | None = None,
    softmax_segm_expsum: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    q_descale: torch.Tensor | None = None,
    path: DiffKVPath | str | None = None,
) -> None:
    """Launch the vLLM-style unified 2D/3D Triton DiffKV attention kernels."""
    if not causal:
        raise ValueError("Only causal attention is supported")
    if sinks is not None and sinks.shape[0] != q.shape[1]:
        raise ValueError("sinks must have shape [num_query_heads]")
    if (k_descale is None) != (v_descale is None):
        raise ValueError("k_descale and v_descale must either both be set or both be None")

    use_alibi_slopes = alibi_slopes is not None
    block_size = v.shape[1]
    num_seqs = len(seqused_k)
    num_query_heads = q.shape[1]
    num_kv_heads = k.shape[2]
    num_queries_per_kv = num_query_heads // num_kv_heads
    head_size_qk = q.shape[2]
    head_size_v = v.shape[3]

    block_m, _, _ = _compute_q_block_layout(q.shape[0], num_seqs, num_queries_per_kv)
    launch_kw: dict[str, int] = {}
    sliding_window_val = 1 + window_size[0] if window_size[0] >= 0 else 0

    has_segm_buffers = (
        num_par_softmax_segments is not None
        and softmax_segm_output is not None
        and softmax_segm_max is not None
        and softmax_segm_expsum is not None
    )
    spec_3d = (
        1 < max_seqlen_q <= _SPEC_3D_MAX_Q
        and sliding_window_val == 0
        and softmax_segm_output is not None
        and q.shape[0] <= softmax_segm_output.shape[0]
    )

    if path is not None:
        normalized_path = _normalize_path(path)
        use_3d = normalized_path == "3d"
        if use_3d:
            if max_seqlen_q > 1 and not spec_3d:
                raise ValueError("3D path only supports decode or spec-decode verify workloads")
            if not has_segm_buffers:
                raise ValueError("3D path requires preallocated softmax segment buffers")
    else:
        use_3d = (
            seq_threshold_3D is not None
            and has_segm_buffers
            and (max_seqlen_q <= 1 or spec_3d)
            and num_seqs <= seq_threshold_3D
        )

    spec_tile: int | None = None
    if use_3d and spec_3d and _SPEC_3D_BLOCK_M > block_m:
        spec_bm = min(
            _SPEC_3D_BLOCK_M,
            triton.next_power_of_2(max_seqlen_q * num_queries_per_kv),
        )
        if spec_bm > block_m and spec_bm % num_queries_per_kv == 0:
            block_m = spec_bm
            launch_kw["num_warps"] = _SPEC_3D_NUM_WARPS if block_m >= 128 else 4
            spec_tile = _SPEC_3D_TILE

    block_m, block_q, total_num_q_blocks = _compute_q_block_layout(
        q.shape[0], num_seqs, num_queries_per_kv, block_m=block_m
    )

    tile_size = (
        _DEFAULT_2D_TILE
        if not use_3d
        else (_DEFAULT_3D_TILE if q.element_size() >= 2 else _DEFAULT_2D_TILE)
    )
    if spec_tile is not None:
        tile_size = spec_tile

    head_size_qk_padded = triton.next_power_of_2(head_size_qk)
    head_size_v_padded = triton.next_power_of_2(head_size_v)

    grid: tuple[int, ...]
    if use_3d:
        if (
            num_par_softmax_segments is None
            or softmax_segm_output is None
            or softmax_segm_max is None
            or softmax_segm_expsum is None
        ):
            raise ValueError("3D path requires preallocated softmax segment buffers")
        grid = (total_num_q_blocks, num_kv_heads, num_par_softmax_segments)
        segm_output_ptr = softmax_segm_output
        segm_max_ptr = softmax_segm_max
        segm_expsum_ptr = softmax_segm_expsum
        num_segments = num_par_softmax_segments
    else:
        grid = (total_num_q_blocks, num_kv_heads)
        # Unused in 2D mode; pass a valid non-null pointer for Triton.
        segm_output_ptr = out
        segm_max_ptr = out
        segm_expsum_ptr = out
        num_segments = 1

    diffkv_unified_attention_kernel[grid](
        output_ptr=out,
        segm_output_ptr=segm_output_ptr,
        segm_max_ptr=segm_max_ptr,
        segm_expsum_ptr=segm_expsum_ptr,
        query_ptr=q,
        key_cache_ptr=k,
        value_cache_ptr=v,
        q_descale_ptr=q_descale,
        k_descale_ptr=k_descale,
        v_descale_ptr=v_descale,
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
        HEAD_SIZE_QK_PADDED=head_size_qk_padded,
        HEAD_SIZE_V=head_size_v,
        HEAD_SIZE_V_PADDED=head_size_v_padded,
        USE_ALIBI_SLOPES=use_alibi_slopes,
        USE_ALIBI_SQRT=use_alibi_sqrt,
        USE_SOFTCAP=(softcap > 0.0),
        USE_SINKS=(sinks is not None),
        USE_Q_SCALE=(q_descale is not None),
        USE_KV_SCALES=(k_descale is not None),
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
        BLOCK_Q=block_q,
        num_seqs=num_seqs,
        BLOCK_M=block_m,
        NUM_SEGMENTS_PER_SEQ=num_segments,
        IS_3D=use_3d,
        **launch_kw,
    )

    if use_3d:
        diffkv_reduce_segments_kernel[(q.shape[0], num_query_heads)](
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
            BLOCK_Q=block_q,
            NUM_SEGMENTS_PER_SEQ=num_segments,
        )


@torch.no_grad()
def diffkv_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    attn_scale: float | None = None,
    window_size: int = -1,
    path: DiffKVPath = "2d",
    num_segments: int | None = None,
    backend: DiffKVBackend | None = None,
) -> torch.Tensor:
    """Run paged DiffKV attention for decode workloads.

    Args:
        query: Query tensor of shape ``[B, Hq, Dqk]``.
        key_cache: Paged key cache of shape ``[NB, BS, Hkv, Dqk]``.
        value_cache: Paged value cache of shape ``[NB, BS, Hkv, Dv]``.
        context_lens: Cached token count per sequence of shape ``[B]``.
        block_tables: Physical block indices of shape ``[B, max_blocks]``.
        attn_scale: Softmax scale; defaults to ``Dqk ** -0.5``.
        window_size: Sliding window size in tokens, or ``-1`` for full context.
        path: Execution path, either ``"2d"`` or ``"3d"``.
        num_segments: Optional split-KV segment count for the 3D path.
        backend: Optional backend selector (``None``, ``"auto"``, or ``"triton"``).

    Returns:
        Attention output tensor of shape ``[B, Hq, Dv]``.
    """
    _validate_backend(backend)
    normalized_path = _normalize_path(path)
    batch, num_query_heads, head_size_qk, head_size_v = _validate_public_inputs(
        query,
        key_cache,
        value_cache,
        context_lens,
        block_tables,
        window_size,
    )
    if attn_scale is None:
        attn_scale = head_size_qk**-0.5

    context_lens_i32 = (
        context_lens
        if context_lens.dtype == torch.int32
        else context_lens.to(dtype=torch.int32)
    )
    block_tables_i32 = (
        block_tables
        if block_tables.dtype == torch.int32
        else block_tables.to(dtype=torch.int32)
    )
    out = torch.empty(
        (batch, num_query_heads, head_size_v),
        device=query.device,
        dtype=query.dtype,
    )
    cu_seqlens_q = torch.arange(batch + 1, device=query.device, dtype=torch.int32)

    use_3d = normalized_path == "3d"
    if use_3d:
        if num_segments is None:
            num_kv_heads = key_cache.shape[2]
            _, _, total_num_q_blocks = _compute_q_block_layout(
                batch, batch, num_query_heads // num_kv_heads
            )
            max_seqlen_k = int(context_lens_i32.max().item())
            tile_size = _DEFAULT_3D_TILE if query.element_size() >= 2 else _DEFAULT_2D_TILE
            num_segments = _select_num_segments(
                max_seqlen_k=max_seqlen_k,
                total_num_q_blocks=total_num_q_blocks,
                num_kv_heads=num_kv_heads,
                num_sms=_device_num_sms(query.device),
                tile_size=tile_size,
            )
        elif num_segments <= 0 or (num_segments & (num_segments - 1)) != 0:
            raise ValueError(
                f"num_segments must be a positive power of two, got {num_segments!r}"
            )
        padded_v = triton.next_power_of_2(head_size_v)
        segm_output = torch.empty(
            (batch, num_query_heads, num_segments, padded_v),
            device=query.device,
            dtype=torch.float32,
        )
        segm_max = torch.empty(
            (batch, num_query_heads, num_segments),
            device=query.device,
            dtype=torch.float32,
        )
        segm_expsum = torch.empty_like(segm_max)
    else:
        num_segments = None
        segm_output = None
        segm_max = None
        segm_expsum = None

    triton_window = (window_size - 1, 0) if window_size > 0 else (-1, -1)
    unified_attention_diffkv(
        q=query,
        k=key_cache,
        v=value_cache,
        out=out,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=context_lens_i32,
        softmax_scale=float(attn_scale),
        causal=True,
        window_size=triton_window,
        block_table=block_tables_i32,
        softcap=0.0,
        max_seqlen_q=1,
        num_par_softmax_segments=num_segments,
        softmax_segm_output=segm_output,
        softmax_segm_max=segm_max,
        softmax_segm_expsum=segm_expsum,
        path=normalized_path,
    )
    return out
