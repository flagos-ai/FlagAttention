# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Paged DiffKV decode on MUSA."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_attn.diffkv.api import DiffKVBackend, DiffKVPath, unified_attention_diffkv_fallback
from flag_attn.diffkv.diffkv import REQUESTED_BACKEND, _normalize_path, get_num_par_softmax_segments
from flag_attn.runtime.backend._mthreads.FLA.utils import backend_opt_kwargs


@triton.jit
def _paged_decode(
    Q, K, V, Lengths, Table, Out, Lse,
    SCALE, STRIDES: tl.constexpr, HEAD_LAYOUT: tl.constexpr, TILING: tl.constexpr,
):
    stride_q_batch, stride_q_head, stride_q_dim = STRIDES[0]
    stride_k_page, stride_k_token, stride_k_head, stride_k_dim = STRIDES[1]
    stride_v_page, stride_v_token, stride_v_head, stride_v_dim = STRIDES[2]
    stride_length = STRIDES[3]
    stride_table_batch, stride_table_page = STRIDES[4]
    HEADS: tl.constexpr = HEAD_LAYOUT[0]
    GROUP: tl.constexpr = HEAD_LAYOUT[1]
    PAGE: tl.constexpr = HEAD_LAYOUT[2]
    WINDOW: tl.constexpr = TILING[0]
    SPLITS: tl.constexpr = TILING[1]
    TILE: tl.constexpr = TILING[2]
    b, kv_head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    length = tl.load(Lengths + b * stride_length).to(tl.int32)
    start = tl.maximum(0, length - WINDOW) if WINDOW > 0 else 0
    tiles = tl.cdiv(length - start, TILE)
    per_split = tl.cdiv(tiles, SPLITS)
    h = tl.arange(0, 16)
    head = kv_head * GROUP + h
    d = tl.arange(0, 128)
    e = tl.arange(0, 64)
    q = Q + b.to(tl.int64) * stride_q_batch + head[:, None] * stride_q_head
    q_lo = tl.load(q + d[None, :] * stride_q_dim, h[:, None] < GROUP, 0)
    q_hi = tl.load(q + (128 + e[None, :]) * stride_q_dim, h[:, None] < GROUP, 0)
    m = tl.full((16,), -float("inf"), tl.float32)
    z = tl.full((16,), 0, tl.float32)
    acc = tl.full((16, 128), 0, tl.float32)
    first = split * per_split
    last = tl.minimum(first + per_split, tiles)
    # Full attention can read whole tiles without masks. Only its tail needs bounds checks.
    for phase in tl.static_range(2 if WINDOW < 0 else 1):
        if WINDOW < 0 and phase == 0:
            lo, hi = first, tl.minimum(last, length // TILE)
        elif WINDOW < 0:
            lo, hi = tl.maximum(first, length // TILE), last
        else:
            lo, hi = first, last
        for i in range(lo, hi):
            pos = start + i * TILE + tl.arange(0, TILE)
            valid = (WINDOW < 0 and phase == 0) | (pos < length)
            table_row = Table + b.to(tl.int64) * stride_table_batch
            if WINDOW < 0 and TILE % PAGE == 0:
                # Full-attention tiles start on a page boundary. Load each page ID once.
                pages_per_tile: tl.constexpr = TILE // PAGE
                logical_pages = i * pages_per_tile + tl.arange(0, pages_per_tile)
                page_valid = (phase == 0) | (logical_pages < tl.cdiv(length, PAGE))
                page_ids = tl.load(table_row + logical_pages * stride_table_page, page_valid, 0)
                page = tl.gather(page_ids, tl.arange(0, TILE) // PAGE, 0).to(tl.int64)
            else:
                page = tl.load(table_row + (pos // PAGE) * stride_table_page, valid, 0).to(tl.int64)
            k = K + (page * stride_k_page + (pos % PAGE) * stride_k_token + kv_head * stride_k_head)[:, None]
            k_lo = tl.load(k + d[None, :] * stride_k_dim, valid[:, None], 0)
            k_hi = tl.load(k + (128 + e[None, :]) * stride_k_dim, valid[:, None], 0)
            scores = tl.dot(q_lo, tl.trans(k_lo))
            scores = tl.dot(q_hi, tl.trans(k_hi), scores)
            scores = tl.where(valid[None, :], scores * (SCALE * 1.4426950408889634), -float("inf"))
            next_m = tl.maximum(m, tl.max(scores, 1))
            alpha = tl.exp2(m - next_m)
            prob = tl.exp2(scores - next_m[:, None])
            v = V + (page * stride_v_page + (pos % PAGE) * stride_v_token + kv_head * stride_v_head)[:, None]
            values = tl.load(v + d[None, :] * stride_v_dim, valid[:, None], 0)
            acc = tl.dot(prob.to(values.dtype), values, acc * alpha[:, None])
            z = z * alpha + tl.sum(prob, 1)
            m = next_m
    row = (b.to(tl.int64) * HEADS + head) * SPLITS + split
    normalized = acc / tl.where(z > 0, z, 1.0)[:, None]
    tl.store(Out + row[:, None] * 128 + d[None, :], normalized, h[:, None] < GROUP)
    if SPLITS > 1:
        tl.store(Lse + row, m + tl.log2(z), h < GROUP)


@triton.jit
def _merge_decode(Partial, Lse, Out, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    s = tl.arange(0, BLOCK)
    d = tl.arange(0, 128)
    lse = tl.load(Lse + row * SPLITS + s, s < SPLITS, -float("inf"))
    m = tl.max(lse, 0)
    w = tl.exp2(lse - tl.where(m == -float("inf"), 0., m))
    z = tl.sum(w, 0)
    offset = (row * SPLITS + s)[:, None] * 128 + d[None, :]
    partial = tl.load(Partial + offset, s[:, None] < SPLITS, 0)
    tl.store(Out + row * 128 + d, tl.sum(partial * w[:, None], 0) / tl.where(z > 0, z, 1.))


@lru_cache(maxsize=8)
def _decode_options(device):
    with torch.musa.device(device):
        return backend_opt_kwargs()


@lru_cache(maxsize=8)
def _mp_count(device):
    properties = getattr(torch.musa, "get_device_properties", None)
    return getattr(properties(device), "multi_processor_count", 1) if properties else 1


@lru_cache(maxsize=128)
def _auto_splits(device, groups, capacity, window, tile):
    active = min(window, capacity) if window > 0 else capacity
    tiles = max(1, triton.cdiv(active, tile))
    # For a short KV walk, another launch to merge partials costs more than splitting saves.
    if tiles <= 12:
        return 1
    mps = _mp_count(device)
    # Expose more work on sparse grids, but amortize each split over roughly four tiles.
    fill_grid = min(triton.cdiv(4 * mps, groups), triton.cdiv(tiles, 4))
    shorten_walk = triton.cdiv(tiles, 16)
    split_limit = triton.cdiv(32 * mps, groups)
    return min(tiles, split_limit, max(fill_grid, shorten_walk))


def _decode(query, key, value, lengths, table, scale, window, path, splits):
    batch, heads, _ = query.shape
    _, page, kv_heads, _ = key.shape
    tile = 64
    if path == "2d":
        splits = 1
    elif splits is None:
        splits = _auto_splits(query.device, batch * kv_heads, table.shape[1] * page, window, tile)
    elif splits <= 0:
        raise ValueError("num_segments must be positive for the 3D path")

    out = query.new_empty((batch, heads, 128))
    partial = out
    lse = None
    if splits > 1:
        partial = query.new_empty((batch, heads, splits, 128), dtype=torch.float32)
        lse = query.new_empty((batch, heads, splits), dtype=torch.float32)
    strides = (query.stride(), key.stride(), value.stride(), lengths.stride(0), table.stride())
    _paged_decode[(batch, kv_heads, splits)](
        query, key, value, lengths, table, partial, lse,
        scale, strides, (heads, heads // kv_heads, page), (window, splits, tile),
        num_stages=1, **_decode_options(query.device),
    )
    if splits > 1:
        _merge_decode[(batch * heads,)](partial, lse, out, splits, triton.next_power_of_2(splits))
    return out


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

    if context_lens.dtype != torch.int32:
        context_lens = context_lens.to(torch.int32)
    if block_tables.dtype != torch.int32:
        block_tables = block_tables.to(torch.int32)

    if dqk == 192 and value_cache.shape[-1] == 128 and heads // kv_heads <= 16:
        return _decode(
            query, key_cache, value_cache,
            context_lens, block_tables,
            dqk**-0.5 if attn_scale is None else float(attn_scale),
            window_size, path, num_segments,
        )

    device = query.device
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
        block_table=block_tables,
        softcap=0.0,
        num_par_softmax_segments=num_segments,
        softmax_segm_output=partial,
        softmax_segm_max=maxima,
        softmax_segm_expsum=expsums,
        max_seqlen_k=max_length,
        path=path,
    )
    return out
