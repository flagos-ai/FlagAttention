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
from typing import Final, Literal, cast

import torch
import triton

from flag_attn.runtime.backend._thead.diffkv.kernels import (
    diffkv_decode_page_kernel,
    diffkv_reduce_segments_kernel,
    diffkv_unified_attention_kernel,
)

OP_NAME: Final = "diffkv_attention"

DiffKVPath = Literal["2d", "3d"]
DiffKVBackend = Literal["auto", "triton"]

_SUPPORTED_PATHS: Final = frozenset(("2d", "3d"))
_SUPPORTED_BACKENDS: Final = frozenset(("auto", "triton"))

_SPEC_3D_MAX_Q: Final = 16
_SPEC_3D_BLOCK_M: Final = 128
_SPEC_3D_NUM_WARPS: Final = 8
_SPEC_3D_TILE: Final = 16
_LN2: Final = math.log(2.0)
_DEFAULT_BLOCK_M: Final = 16
_DEFAULT_2D_TILE: Final = 32
_DEFAULT_3D_TILE: Final = 16
_MAX_SEGMENTS: Final = 128
_TARGET_CTA_WAVES_PER_SM: Final = 2

# Cache device properties and compiled kernels per device. Sequence metadata and
# split-KV scratch are allocated per stream on first use and grow on demand.
_NUM_SMS_CACHE: dict[int, int] = {}
_CU_SEQLENS_Q_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_SEGM_OUT_CACHE: dict[tuple[int, int, torch.dtype], torch.Tensor] = {}
_SEGM_SCALAR_CACHE: dict[tuple[int, int, torch.dtype], torch.Tensor] = {}
_SEGM_VIEW_CACHE: dict[
    tuple[int, int, torch.dtype],
    dict[tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
] = {}
_UNIFIED_CK_CACHE: dict[tuple[object, ...], tuple[object, object, object]] = {}
_DECODE_PAGE_CK_CACHE: dict[tuple[object, ...], tuple[object, object, object]] = {}
_REDUCE_CK_CACHE: dict[tuple[object, ...], tuple[object, object, object]] = {}


def _device_num_sms(dev_idx: int) -> int:
    sms = _NUM_SMS_CACHE.get(dev_idx)
    if sms is None:
        sms = torch.cuda.get_device_properties(dev_idx).multi_processor_count
        _NUM_SMS_CACHE[dev_idx] = sms
    return sms


def _get_cu_seqlens_q(device: torch.device, batch: int, stream_key: tuple[int, int]) -> torch.Tensor:
    buf = _CU_SEQLENS_Q_CACHE.get(stream_key)
    need = batch + 1
    if buf is None or buf.numel() < need:
        buf = torch.arange(need, device=device, dtype=torch.int32)
        _CU_SEQLENS_Q_CACHE[stream_key] = buf
    return buf[:need]


def _get_3d_workspace(
    device: torch.device,
    dtype: torch.dtype,
    batch: int,
    num_query_heads: int,
    num_segments: int,
    head_size_v_padded: int,
    stream_key: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reuse scratch only within the stream that writes and reduces it."""
    owner = (*stream_key, dtype)
    view_key = (batch, num_query_heads, num_segments, head_size_v_padded)
    views = _SEGM_VIEW_CACHE.get(owner)
    if views is None:
        views = {}
        _SEGM_VIEW_CACHE[owner] = views
    cached = views.get(view_key)
    if cached is not None:
        return cached

    out_elems = batch * num_query_heads * num_segments * head_size_v_padded
    out_buf = _SEGM_OUT_CACHE.get(owner)
    if out_buf is None or out_buf.numel() < out_elems:
        out_buf = torch.empty(out_elems, device=device, dtype=dtype)
        _SEGM_OUT_CACHE[owner] = out_buf
        views.clear()
    segm_output = out_buf[:out_elems].view(
        batch, num_query_heads, num_segments, head_size_v_padded
    )

    sc_elems = batch * num_query_heads * num_segments
    sc_buf = _SEGM_SCALAR_CACHE.get(owner)
    if sc_buf is None or sc_buf.numel() < 2 * sc_elems:
        sc_buf = torch.empty(2 * sc_elems, device=device, dtype=torch.float32)
        _SEGM_SCALAR_CACHE[owner] = sc_buf
        views.clear()
    segm_max = sc_buf[:sc_elems].view(batch, num_query_heads, num_segments)
    segm_expsum = sc_buf[sc_elems : 2 * sc_elems].view(
        batch, num_query_heads, num_segments
    )
    result = (segm_output, segm_max, segm_expsum)
    views[view_key] = result
    return result


def _normalize_path(path: DiffKVPath | str) -> DiffKVPath:
    if path == "2d" or path == "3d":
        return cast(DiffKVPath, path)
    normalized = path.strip().lower()
    if normalized not in _SUPPORTED_PATHS:
        raise ValueError(f"path must be '2d' or '3d', got {path!r}")
    return cast(DiffKVPath, normalized)


def _validate_backend(backend: DiffKVBackend | str | None) -> None:
    if backend is None or backend == "auto" or backend == "triton":
        return
    normalized = backend.strip().lower()
    if normalized not in _SUPPORTED_BACKENDS:
        raise ValueError(
            f"T-Head DiffKV backend supports 'auto' or 'triton', got {backend!r}"
        )


def _default_block_m(num_queries_per_kv: int) -> int:
    if num_queries_per_kv <= _DEFAULT_BLOCK_M:
        return _DEFAULT_BLOCK_M
    return triton.next_power_of_2(num_queries_per_kv)


def _compute_q_block_layout(
    num_tokens: int,
    num_seqs: int,
    num_queries_per_kv: int,
    block_m: int | None = None,
) -> tuple[int, int, int]:
    """Derive ``(block_m, block_q, total_num_q_blocks)`` for a batch."""
    if block_m is None:
        block_m = _default_block_m(num_queries_per_kv)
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
    dev = query.device
    if dev.type != "cuda":
        raise ValueError("DiffKV requires all inputs on CUDA")
    if (
        key_cache.device != dev
        or value_cache.device != dev
        or context_lens.device != dev
        or block_tables.device != dev
    ):
        raise ValueError("all DiffKV inputs must be on the same CUDA device")
    q_dtype = query.dtype
    if q_dtype is not torch.float16 and q_dtype is not torch.bfloat16:
        raise TypeError("DiffKV supports float16 and bfloat16 query tensors")
    if key_cache.dtype is not q_dtype or value_cache.dtype is not q_dtype:
        raise TypeError("query, key_cache, and value_cache must have the same dtype")

    batch, num_query_heads, head_size_qk = query.shape
    k_shape = key_cache.shape
    v_shape = value_cache.shape
    if (
        v_shape[:3] != k_shape[:3]
        or k_shape[3] != head_size_qk
        or num_query_heads % k_shape[2] != 0
        or context_lens.numel() != batch
        or block_tables.shape[0] != batch
    ):
        raise ValueError("invalid DiffKV cache or batch layout")
    if window_size == 0 or window_size < -1:
        raise ValueError("window_size must be -1 or a positive token count")
    return batch, num_query_heads, head_size_qk, v_shape[3]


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
    q_shape = q.shape
    k_shape = k.shape
    v_shape = v.shape
    block_size = v_shape[1]
    num_seqs = seqused_k.shape[0]
    num_query_heads = q_shape[1]
    num_kv_heads = k_shape[2]
    num_queries_per_kv = num_query_heads // num_kv_heads
    head_size_qk = q_shape[2]
    head_size_v = v_shape[3]

    block_m = _default_block_m(num_queries_per_kv)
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
        and q_shape[0] <= softmax_segm_output.shape[0]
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
        q_shape[0], num_seqs, num_queries_per_kv, block_m=block_m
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
    head_size_qk_lo = 1 << (head_size_qk.bit_length() - 1) if head_size_qk > 0 else 16
    head_size_qk_hi = head_size_qk - head_size_qk_lo
    use_split_qk = (
        head_size_qk_hi >= 16 and (head_size_qk_hi & (head_size_qk_hi - 1)) == 0
    )
    if not use_split_qk:
        head_size_qk_lo = head_size_qk_padded
        head_size_qk_hi = 16

    if use_3d:
        if (
            num_par_softmax_segments is None
            or softmax_segm_output is None
            or softmax_segm_max is None
            or softmax_segm_expsum is None
        ):
            raise ValueError("3D path requires preallocated softmax segment buffers")
        gz = num_par_softmax_segments
        segm_output_ptr = softmax_segm_output
        segm_max_ptr = softmax_segm_max
        segm_expsum_ptr = softmax_segm_expsum
        num_segments = num_par_softmax_segments
    else:
        gz = 1
        # Unused in 2D mode; pass a valid non-null pointer for Triton.
        segm_output_ptr = out
        segm_max_ptr = out
        segm_expsum_ptr = out
        num_segments = 1

    qs = q.stride()
    os_ = out.stride()
    ks = k.stride()
    vs = v.stride()
    bt_s0 = block_table.stride(0)
    q_s0, q_s1 = qs[0], qs[1]
    o_s0, o_s1 = os_[0], os_[1]
    k_s0, k_s1, k_s2, k_s3 = ks[0], ks[1], ks[2], ks[3]
    v_s0, v_s1, v_s2, v_s3 = vs[0], vs[1], vs[2], vs[3]

    use_softcap = softcap > 0.0
    use_sinks = sinks is not None
    use_q_scale = q_descale is not None
    use_kv_scales = k_descale is not None

    # Aligned standard calls can reuse a compiled kernel and skip the Triton argument binder.
    can_direct = (
        not use_alibi_slopes
        and not use_sinks
        and not use_q_scale
        and not use_kv_scales
        and not launch_kw
        and (
            (
                q.data_ptr()
                | k.data_ptr()
                | v.data_ptr()
                | out.data_ptr()
                | block_table.data_ptr()
                | seqused_k.data_ptr()
                | cu_seqlens_q.data_ptr()
                | segm_output_ptr.data_ptr()
                | segm_max_ptr.data_ptr()
                | segm_expsum_ptr.data_ptr()
            )
            & 15
        )
        == 0
        and ((q_s0 | q_s1 | o_s0 | o_s1 | k_s0 | k_s1 | k_s2 | v_s0 | v_s1 | v_s2) & 15) == 0
        and q_s0 > 1
        and q_s1 > 1
        and o_s0 > 1
        and o_s1 > 1
        and k_s0 > 1
        and k_s1 > 1
        and k_s2 > 1
        and v_s0 > 1
        and v_s1 > 1
        and v_s2 > 1
    )

    if can_direct:
        dev = q.device
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        stream = torch.cuda.current_stream(dev_idx).cuda_stream
        u_key = (
            dev_idx,
            q.dtype,
            k.dtype,
            v.dtype,
            out.dtype,
            segm_output_ptr.dtype,
            num_query_heads,
            num_queries_per_kv,
            block_size,
            tile_size,
            head_size_qk,
            head_size_qk_padded,
            use_split_qk,
            head_size_qk_lo,
            head_size_qk_hi,
            head_size_v,
            head_size_v_padded,
            use_softcap,
            sliding_window_val,
            k_s3,
            v_s3,
            block_q,
            block_m,
            num_segments,
            use_3d,
            bt_s0 == 1,
            (bt_s0 & 15) == 0,
            num_seqs == 1,
            (num_seqs & 15) == 0,
        )
        u_handle = _UNIFIED_CK_CACHE.get(u_key)
        if u_handle is None:
            grid: tuple[int, ...] = (
                (total_num_q_blocks, num_kv_heads, gz)
                if use_3d
                else (total_num_q_blocks, num_kv_heads)
            )
            ck = diffkv_unified_attention_kernel[grid](
                out,
                segm_output_ptr,
                segm_max_ptr,
                segm_expsum_ptr,
                q,
                k,
                v,
                q_descale,
                k_descale,
                v_descale,
                sinks,
                block_table,
                seqused_k,
                alibi_slopes,
                softmax_scale,
                softcap,
                num_query_heads,
                num_queries_per_kv,
                bt_s0,
                q_s0,
                q_s1,
                o_s0,
                o_s1,
                block_size,
                tile_size,
                head_size_qk,
                head_size_qk_padded,
                use_split_qk,
                head_size_qk_lo,
                head_size_qk_hi,
                head_size_v,
                head_size_v_padded,
                False,
                use_alibi_sqrt,
                use_softcap,
                False,
                False,
                False,
                sliding_window_val,
                k_s0,
                k_s1,
                k_s2,
                k_s3,
                v_s0,
                v_s1,
                v_s2,
                v_s3,
                cu_seqlens_q,
                block_q,
                num_seqs,
                block_m,
                num_segments,
                use_3d,
            )
            _UNIFIED_CK_CACHE[u_key] = (ck.run, ck.function, ck.packed_metadata)
        else:
            u_run, u_fn, u_pm = u_handle
            u_run(
                total_num_q_blocks,
                num_kv_heads,
                gz,
                stream,
                u_fn,
                u_pm,
                None,
                None,
                None,
                out,
                segm_output_ptr,
                segm_max_ptr,
                segm_expsum_ptr,
                q,
                k,
                v,
                q_descale,
                k_descale,
                v_descale,
                sinks,
                block_table,
                seqused_k,
                alibi_slopes,
                softmax_scale,
                softcap,
                num_query_heads,
                num_queries_per_kv,
                bt_s0,
                q_s0,
                q_s1,
                o_s0,
                o_s1,
                block_size,
                tile_size,
                head_size_qk,
                head_size_qk_padded,
                use_split_qk,
                head_size_qk_lo,
                head_size_qk_hi,
                head_size_v,
                head_size_v_padded,
                False,
                use_alibi_sqrt,
                use_softcap,
                False,
                False,
                False,
                sliding_window_val,
                k_s0,
                k_s1,
                k_s2,
                k_s3,
                v_s0,
                v_s1,
                v_s2,
                v_s3,
                cu_seqlens_q,
                block_q,
                num_seqs,
                block_m,
                num_segments,
                use_3d,
            )

        if use_3d:
            r_key = (
                dev_idx,
                out.dtype,
                segm_output_ptr.dtype,
                num_query_heads,
                tile_size,
                head_size_v,
                head_size_v_padded,
                block_q,
                num_segments,
                num_seqs == 1,
                (num_seqs & 15) == 0,
            )
            r_handle = _REDUCE_CK_CACHE.get(r_key)
            if r_handle is None:
                rck = diffkv_reduce_segments_kernel[(q_shape[0], num_query_heads)](
                    out,
                    segm_output_ptr,
                    segm_max_ptr,
                    segm_expsum_ptr,
                    seqused_k,
                    num_seqs,
                    num_query_heads,
                    o_s0,
                    o_s1,
                    tile_size,
                    head_size_v,
                    head_size_v_padded,
                    cu_seqlens_q,
                    block_q,
                    num_segments,
                )
                _REDUCE_CK_CACHE[r_key] = (rck.run, rck.function, rck.packed_metadata)
            else:
                r_run, r_fn, r_pm = r_handle
                r_run(
                    q_shape[0],
                    num_query_heads,
                    1,
                    stream,
                    r_fn,
                    r_pm,
                    None,
                    None,
                    None,
                    out,
                    segm_output_ptr,
                    segm_max_ptr,
                    segm_expsum_ptr,
                    seqused_k,
                    num_seqs,
                    num_query_heads,
                    o_s0,
                    o_s1,
                    tile_size,
                    head_size_v,
                    head_size_v_padded,
                    cu_seqlens_q,
                    block_q,
                    num_segments,
                )
        return

    grid = (
        (total_num_q_blocks, num_kv_heads, gz)
        if use_3d
        else (total_num_q_blocks, num_kv_heads)
    )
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
        block_table_stride=bt_s0,
        query_stride_0=q_s0,
        query_stride_1=q_s1,
        output_stride_0=o_s0,
        output_stride_1=o_s1,
        BLOCK_SIZE=block_size,
        TILE_SIZE=tile_size,
        HEAD_SIZE_QK=head_size_qk,
        HEAD_SIZE_QK_PADDED=head_size_qk_padded,
        USE_SPLIT_QK=use_split_qk,
        HEAD_SIZE_QK_LO=head_size_qk_lo,
        HEAD_SIZE_QK_HI=head_size_qk_hi,
        HEAD_SIZE_V=head_size_v,
        HEAD_SIZE_V_PADDED=head_size_v_padded,
        USE_ALIBI_SLOPES=use_alibi_slopes,
        USE_ALIBI_SQRT=use_alibi_sqrt,
        USE_SOFTCAP=use_softcap,
        USE_SINKS=use_sinks,
        USE_Q_SCALE=use_q_scale,
        USE_KV_SCALES=use_kv_scales,
        SLIDING_WINDOW=sliding_window_val,
        stride_k_cache_0=k_s0,
        stride_k_cache_1=k_s1,
        stride_k_cache_2=k_s2,
        stride_k_cache_3=k_s3,
        stride_v_cache_0=v_s0,
        stride_v_cache_1=v_s1,
        stride_v_cache_2=v_s2,
        stride_v_cache_3=v_s3,
        query_start_len_ptr=cu_seqlens_q,
        BLOCK_Q=block_q,
        num_seqs=num_seqs,
        BLOCK_M=block_m,
        NUM_SEGMENTS_PER_SEQ=num_segments,
        IS_3D=use_3d,
        **launch_kw,
    )

    if use_3d:
        diffkv_reduce_segments_kernel[(q_shape[0], num_query_heads)](
            output_ptr=out,
            segm_output_ptr=segm_output_ptr,
            segm_max_ptr=segm_max_ptr,
            segm_expsum_ptr=segm_expsum_ptr,
            seq_lens_ptr=seqused_k,
            num_seqs=num_seqs,
            num_query_heads=num_query_heads,
            output_stride_0=o_s0,
            output_stride_1=o_s1,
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
    dev = query.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    out = torch.empty(
        (batch, num_query_heads, head_size_v),
        device=dev,
        dtype=query.dtype,
    )
    stream = torch.cuda.current_stream(dev_idx).cuda_stream
    stream_key = (dev_idx, stream)

    num_kv_heads = key_cache.shape[2]
    block_size = key_cache.shape[1]
    gqa_group = num_query_heads // num_kv_heads
    ks = key_cache.stride()
    vs = value_cache.stride()
    page_tile = block_size >= 16 and (block_size & (block_size - 1)) == 0 and gqa_group <= 16
    use_page_kernel = page_tile and ks[3] == 1 and vs[3] == 1
    use_3d = normalized_path == "3d"
    if use_3d or not use_page_kernel:
        cu_seqlens_q = _get_cu_seqlens_q(dev, batch, stream_key)
    if use_3d:
        if num_segments is None:
            # Use the page-table width to avoid synchronizing for the sequence lengths.
            num_pages = block_tables_i32.shape[1]
            num_sms = _device_num_sms(dev_idx)
            if use_page_kernel and window_size <= 0:
                # One CTA per (sequence, KV head, segment). Longer contexts
                # amortize more splits; bound both reduction cost and workspace.
                waves = min(32, max(4, num_pages // 32))
                base_ctas = batch * num_kv_heads
                desired = triton.cdiv(waves * num_sms, max(base_ctas, 1))
                limit = min(64, max(1, num_pages // 4))
                num_segments = min(triton.next_power_of_2(desired), 1 << (limit.bit_length() - 1))
            else:
                _, _, total_num_q_blocks = _compute_q_block_layout(batch, batch, gqa_group)
                tile_size = block_size if page_tile else (
                    _DEFAULT_3D_TILE if query.element_size() >= 2 else _DEFAULT_2D_TILE
                )
                num_segments = _select_num_segments(
                    max_seqlen_k=num_pages * block_size,
                    total_num_q_blocks=total_num_q_blocks,
                    num_kv_heads=num_kv_heads,
                    num_sms=num_sms,
                    tile_size=tile_size,
                )
        elif num_segments <= 0 or (num_segments & (num_segments - 1)) != 0:
            raise ValueError(
                f"num_segments must be a positive power of two, got {num_segments!r}"
            )
        padded_v = triton.next_power_of_2(head_size_v)
        chosen_segments = num_segments
        segm_out_arg, segm_max_arg, segm_exp_arg = _get_3d_workspace(
            dev, torch.float32, batch, num_query_heads, chosen_segments, padded_v, stream_key
        )
    else:
        num_segments = None
        chosen_segments = 1
        # The page kernel needs valid pointer arguments even when 2D ignores them.
        segm_out_arg = segm_max_arg = segm_exp_arg = out if use_page_kernel else None

    # General single-warp paged decode fast path for power-of-2 block_size >= 16,
    # GQA group <= 16, and contiguous last dim.
    if use_page_kernel:
        head_size_qk_padded = triton.next_power_of_2(head_size_qk)
        head_size_v_padded = triton.next_power_of_2(head_size_v)
        head_size_qk_lo = 1 << (head_size_qk.bit_length() - 1) if head_size_qk > 0 else 16
        head_size_qk_hi = head_size_qk - head_size_qk_lo
        use_split_qk = (
            head_size_qk_hi >= 16 and (head_size_qk_hi & (head_size_qk_hi - 1)) == 0
        )
        if not use_split_qk:
            head_size_qk_lo = head_size_qk_padded
            head_size_qk_hi = 16

        sliding_window_val = window_size if window_size > 0 else 0
        wide_tile = False
        if (
            not use_3d and sliding_window_val == 0 and block_size < 128
            and head_size_qk_padded <= 256 and head_size_v_padded <= 128
        ):
            num_sms = _device_num_sms(dev_idx)
            num_ctas = batch * num_kv_heads
            capacity_pages = block_tables_i32.shape[1]
            # Longer scans can amortize a wide tile at higher grid occupancy.
            # Allow up to half an extra wave in proportion to the page steps saved.
            wide_tile = num_ctas <= num_sms or (
                2 * num_ctas <= 3 * num_sms
                and 256 * (num_ctas - num_sms) <= num_sms * (
                    capacity_pages - triton.cdiv(capacity_pages, 128 // block_size)
                )
            )
        pages_per_tile = 128 // block_size if wide_tile else 1
        # With very few CTAs, amortize the serial softmax updates over more tokens.
        if (
            wide_tile and head_size_qk == 192 and head_size_v == 128 and block_size == 16
            and num_ctas * 8 <= num_sms and capacity_pages * block_size >= 2048
        ):
            pages_per_tile = 256 // block_size
        qs = query.stride()
        os_ = out.stride()
        bt_s0 = block_tables_i32.stride(0)
        q_s0, q_s1 = qs[0], qs[1]
        o_s0, o_s1 = os_[0], os_[1]
        k_s0, k_s1, k_s2 = ks[0], ks[1], ks[2]
        v_s0, v_s1, v_s2 = vs[0], vs[1], vs[2]
        scale_val = float(attn_scale)
        # Keep the base-2 score multiplier at most one in magnitude.
        use_log2 = sliding_window_val == 0 and abs(scale_val) <= _LN2

        aligned_fast = (
            (
                (
                    query.data_ptr()
                    | key_cache.data_ptr()
                    | value_cache.data_ptr()
                    | block_tables_i32.data_ptr()
                    | context_lens_i32.data_ptr()
                )
                & 15
            )
            == 0
            and ((q_s0 | q_s1 | o_s0 | o_s1 | k_s0 | k_s1 | k_s2 | v_s0 | v_s1 | v_s2) & 15) == 0
            and q_s0 > 1
            and q_s1 > 1
            and o_s0 > 1
            and o_s1 > 1
            and k_s0 > 1
            and k_s1 > 1
            and k_s2 > 1
            and v_s0 > 1
            and v_s1 > 1
            and v_s2 > 1
        )
        if aligned_fast:
            d_key = (
                dev_idx,
                query.dtype,
                num_query_heads,
                gqa_group,
                block_size,
                head_size_qk,
                head_size_qk_padded,
                use_split_qk,
                head_size_qk_lo,
                head_size_qk_hi,
                head_size_v,
                head_size_v_padded,
                sliding_window_val,
                chosen_segments,
                use_3d,
                pages_per_tile,
                use_log2,
                bt_s0 == 1,
                (bt_s0 & 15) == 0,
            )
            d_handle = _DECODE_PAGE_CK_CACHE.get(d_key)
            if d_handle is None:
                grid_d: tuple[int, ...] = (
                    (batch, num_kv_heads, chosen_segments) if use_3d else (batch, num_kv_heads)
                )
                dck = diffkv_decode_page_kernel[grid_d](
                    out,
                    segm_out_arg,
                    segm_max_arg,
                    segm_exp_arg,
                    query,
                    key_cache,
                    value_cache,
                    block_tables_i32,
                    context_lens_i32,
                    scale_val,
                    bt_s0,
                    q_s0,
                    q_s1,
                    o_s0,
                    o_s1,
                    k_s0,
                    k_s1,
                    k_s2,
                    v_s0,
                    v_s1,
                    v_s2,
                    num_query_heads,
                    gqa_group,
                    block_size,
                    head_size_qk,
                    head_size_qk_padded,
                    use_split_qk,
                    head_size_qk_lo,
                    head_size_qk_hi,
                    head_size_v,
                    head_size_v_padded,
                    sliding_window_val,
                    chosen_segments,
                    use_3d,
                    pages_per_tile,
                    use_log2,
                    num_warps=8 if wide_tile else 1,
                )
                _DECODE_PAGE_CK_CACHE[d_key] = (dck.run, dck.function, dck.packed_metadata)
            else:
                d_run, d_fn, d_pm = d_handle
                d_run(
                    batch,
                    num_kv_heads,
                    chosen_segments if use_3d else 1,
                    stream,
                    d_fn,
                    d_pm,
                    None,
                    None,
                    None,
                    out,
                    segm_out_arg,
                    segm_max_arg,
                    segm_exp_arg,
                    query,
                    key_cache,
                    value_cache,
                    block_tables_i32,
                    context_lens_i32,
                    scale_val,
                    bt_s0,
                    q_s0,
                    q_s1,
                    o_s0,
                    o_s1,
                    k_s0,
                    k_s1,
                    k_s2,
                    v_s0,
                    v_s1,
                    v_s2,
                    num_query_heads,
                    gqa_group,
                    block_size,
                    head_size_qk,
                    head_size_qk_padded,
                    use_split_qk,
                    head_size_qk_lo,
                    head_size_qk_hi,
                    head_size_v,
                    head_size_v_padded,
                    sliding_window_val,
                    chosen_segments,
                    use_3d,
                    pages_per_tile,
                    use_log2,
                )

            if use_3d:
                block_q = 16 // gqa_group
                r_key = (
                    dev_idx,
                    out.dtype,
                    segm_out_arg.dtype,
                    num_query_heads,
                    block_size,
                    head_size_v,
                    head_size_v_padded,
                    block_q,
                    chosen_segments,
                    batch == 1,
                    (batch & 15) == 0,
                )
                r_handle = _REDUCE_CK_CACHE.get(r_key)
                if r_handle is None:
                    rck = diffkv_reduce_segments_kernel[(batch, num_query_heads)](
                        out,
                        segm_out_arg,
                        segm_max_arg,
                        segm_exp_arg,
                        context_lens_i32,
                        batch,
                        num_query_heads,
                        o_s0,
                        o_s1,
                        block_size,
                        head_size_v,
                        head_size_v_padded,
                        cu_seqlens_q,
                        block_q,
                        chosen_segments,
                    )
                    _REDUCE_CK_CACHE[r_key] = (rck.run, rck.function, rck.packed_metadata)
                else:
                    r_run, r_fn, r_pm = r_handle
                    r_run(
                        batch,
                        num_query_heads,
                        1,
                        stream,
                        r_fn,
                        r_pm,
                        None,
                        None,
                        None,
                        out,
                        segm_out_arg,
                        segm_max_arg,
                        segm_exp_arg,
                        context_lens_i32,
                        batch,
                        num_query_heads,
                        o_s0,
                        o_s1,
                        block_size,
                        head_size_v,
                        head_size_v_padded,
                        cu_seqlens_q,
                        block_q,
                        chosen_segments,
                    )
            return out

        grid_d = (batch, num_kv_heads, chosen_segments) if use_3d else (batch, num_kv_heads)
        diffkv_decode_page_kernel[grid_d](
            out,
            segm_out_arg,
            segm_max_arg,
            segm_exp_arg,
            query,
            key_cache,
            value_cache,
            block_tables_i32,
            context_lens_i32,
            scale_val,
            bt_s0,
            q_s0,
            q_s1,
            o_s0,
            o_s1,
            k_s0,
            k_s1,
            k_s2,
            v_s0,
            v_s1,
            v_s2,
            num_query_heads,
            gqa_group,
            block_size,
            head_size_qk,
            head_size_qk_padded,
            use_split_qk,
            head_size_qk_lo,
            head_size_qk_hi,
            head_size_v,
            head_size_v_padded,
            sliding_window_val,
            chosen_segments,
            use_3d,
            pages_per_tile,
            use_log2,
            num_warps=8 if wide_tile else 1,
        )
        if use_3d:
            diffkv_reduce_segments_kernel[(batch, num_query_heads)](
                out,
                segm_out_arg,
                segm_max_arg,
                segm_exp_arg,
                context_lens_i32,
                batch,
                num_query_heads,
                o_s0,
                o_s1,
                block_size,
                head_size_v,
                head_size_v_padded,
                cu_seqlens_q,
                16 // gqa_group,
                chosen_segments,
            )
        return out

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
        softmax_segm_output=segm_out_arg,
        softmax_segm_max=segm_max_arg,
        softmax_segm_expsum=segm_exp_arg,
        path=normalized_path,
    )
    return out
