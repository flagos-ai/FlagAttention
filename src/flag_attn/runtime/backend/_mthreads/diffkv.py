# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Paged DiffKV decode on MUSA using the standard Triton kernels."""

import torch
import triton

from flag_attn.diffkv.api import DiffKVBackend, DiffKVPath, unified_attention_diffkv_fallback
from flag_attn.diffkv.diffkv import REQUESTED_BACKEND, _normalize_path, get_num_par_softmax_segments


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
    selected = backend.strip().lower() if backend is not None else "auto"
    if selected == "auto":
        selected = REQUESTED_BACKEND
    if selected == "tle":
        raise RuntimeError("MThreads DiffKV supports the standard Triton backend only")
    if selected not in {"auto", "triton"}:
        raise ValueError(f"unknown DiffKV backend: {backend!r}")
    path = _normalize_path(path)
    if query.device.type != "musa" or any(
        t.device != query.device for t in (key_cache, value_cache, context_lens, block_tables)
    ):
        raise ValueError("all DiffKV inputs must be on the same MUSA device")
    if query.ndim != 3 or key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError(
            "expected query [B,Hq,Dqk] and paged key/value [num_blocks,block_size,Hkv,D]"
        )
    if query.dtype not in (torch.float16, torch.bfloat16) or not (
        key_cache.dtype == value_cache.dtype == query.dtype
    ):
        raise TypeError("query, key_cache, and value_cache must share a float16 or bfloat16 dtype")
    batch, heads, dqk = query.shape
    kv_heads = key_cache.shape[2]
    if (
        key_cache.shape[:3] != value_cache.shape[:3]
        or key_cache.shape[-1] != dqk
        or kv_heads == 0
        or heads % kv_heads
        or context_lens.shape != (batch,)
        or block_tables.ndim != 2
        or block_tables.shape[0] != batch
    ):
        raise ValueError("invalid DiffKV cache or batch layout")
    if window_size == 0 or window_size < -1:
        raise ValueError("window_size must be -1 or a positive token count")

    device = query.device
    context_lens = context_lens.to(dtype=torch.int32)
    max_length = int(context_lens.max().item())
    dv = value_cache.shape[-1]
    out = query.new_empty((batch, heads, dv))
    partial = maxima = expsums = None
    if path == "3d":
        if num_segments is None:
            num_segments = get_num_par_softmax_segments(max_length, batch, True)
        if num_segments <= 0:
            raise ValueError("num_segments must be positive for the 3D path")
        shape = (batch, heads, num_segments)
        maxima = torch.empty(shape, device=device, dtype=torch.float32)
        expsums = torch.empty_like(maxima)
        partial = maxima.new_empty((*shape, triton.next_power_of_2(dv)))

    unified_attention_diffkv_fallback(
        q=query,
        k=key_cache,
        v=value_cache,
        out=out,
        cu_seqlens_q=torch.arange(batch + 1, device=device, dtype=torch.int32),
        seqused_k=context_lens,
        softmax_scale=dqk**-0.5 if attn_scale is None else float(attn_scale),
        causal=True,
        window_size=(window_size - 1, 0) if window_size > 0 else (-1, -1),
        block_table=block_tables.to(dtype=torch.int32),
        softcap=0.0,
        num_par_softmax_segments=num_segments,
        softmax_segm_output=partial,
        softmax_segm_max=maxima,
        softmax_segm_expsum=expsums,
        max_seqlen_k=max_length,
        path=path,
    )
    return out
