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

"""Paged Inkling attention on MUSA, with FA4-style relative score modification."""

from __future__ import annotations

import math
import os
from collections.abc import Callable

import torch
import triton
import triton.language as tl

try:
    from triton.backends.mthreads.compiler import MUSAOptions
except ImportError:
    MUSAOptions = None

# Older FlagTree builds do not accept the paired EXP2 launch options.
_EXP2_OPTIONS = (
    {"exp2_vector_width": 2, "exp2_native": True}
    if hasattr(MUSAOptions, "exp2_vector_width") and hasattr(MUSAOptions, "exp2_native")
    else {}
)


@triton.jit
def _fa4_rel_attn_paged_kernel(
    Q,
    K,
    V,
    Table,
    Lengths,
    CuQ,
    Rel,
    Out,
    Partial,
    scale,
    table_stride,
    rows,
    Q_STRIDE: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    REL_STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    EXTENT: tl.constexpr,
    PAGE: tl.constexpr,
    LEFT: tl.constexpr,
    RIGHT: tl.constexpr,
    SPLITS: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    LARGE_KV: tl.constexpr,
):
    tile = tl.program_id(0) * M
    batch = tl.program_id(1) // KV_HEADS
    kv_head = tl.program_id(1) % KV_HEADS
    split = tl.program_id(2)
    start = tl.load(CuQ + batch)
    nq = tl.load(CuQ + batch + 1) - start
    if tile >= nq * GROUP:
        return

    # Group query heads by KV head. Positions align to the right edge of the cache.
    nk = tl.load(Lengths + batch)
    row = tile + tl.arange(0, M)
    valid = row < nq * GROUP
    token = (start + row // GROUP).to(tl.int64)
    head = kv_head * GROUP + row % GROUP
    pos = nk - nq + row // GROUP
    d = tl.arange(0, BD)
    dv = tl.arange(0, BV)
    q_base = token * Q_STRIDE[0] + head * Q_STRIDE[1]
    q = tl.load(Q + q_base[:, None] + d[None, :] * Q_STRIDE[2], valid[:, None] & (d[None, :] < D), 0.0)
    bias_base = token * REL_STRIDE[0] + head * REL_STRIDE[1]

    # Intersect the tile's visible keys with this split. Empty splits still
    # write neutral softmax statistics for the reduction.
    lo = 0
    end = nk
    if LEFT is not None:
        lo = tl.maximum(0, nk - nq + tile // GROUP - LEFT) // N
    if RIGHT is not None:
        last = nk - nq + (tile + M - 1) // GROUP
        end = tl.maximum(0, tl.minimum(nk, last + RIGHT + 1))
    hi = tl.cdiv(end, N)
    if SPLITS > 1:
        width = tl.cdiv(hi - lo, SPLITS)
        lo += split * width
        hi = tl.minimum(hi, lo + width)

    peak = tl.full((M,), -float("inf"), tl.float32)
    norm = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, BV), tl.float32)
    for block in range(lo, hi):
        col = block * N + tl.arange(0, N)
        page = tl.load(Table + batch * table_stride + (col // PAGE) * PAGE_STRIDE, col < end, 0)
        if LARGE_KV:
            page = page.to(tl.int64)
        k_base = page * K_STRIDE[0] + (col % PAGE) * K_STRIDE[1] + kv_head * K_STRIDE[2]
        v_base = page * V_STRIDE[0] + (col % PAGE) * V_STRIDE[1] + kv_head * V_STRIDE[2]
        k = tl.load(K + k_base[:, None] + d[None, :] * K_STRIDE[3], (col[:, None] < end) & (d[None, :] < D), 0.0)

        dist = pos[:, None] - col[None, :]
        keep = valid[:, None] & (col[None, :] < end)
        if LEFT is not None:
            keep &= dist <= LEFT
        if RIGHT is not None:
            keep &= dist >= -RIGHT
        bias = tl.load(Rel + bias_base[:, None] + dist * REL_STRIDE[2], keep & (dist >= 0) & (dist < EXTENT), 0.0)
        score = tl.dot(q, tl.trans(k)) * scale + bias.to(tl.float32)
        score = tl.where(keep, score * 1.4426950408889634, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(score, 1))
        safe = tl.where(new_peak == -float("inf"), 0.0, new_peak)
        alpha = tl.exp2(peak - safe)
        p = tl.exp2(score - safe[:, None])
        norm = norm * alpha + tl.sum(p, 1)
        v = tl.load(V + v_base[:, None] + dv[None, :] * V_STRIDE[3], (col[:, None] < end) & (dv[None, :] < DV), 0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        peak = new_peak

    mask = valid[:, None] & (dv[None, :] < DV)
    if SPLITS > 1:
        index = token * (KV_HEADS * GROUP) + head
        ptr = Partial + (split.to(tl.int64) * rows + index) * (DV + 2)
        tl.store(ptr[:, None] + dv[None, :], acc, mask)
        tl.store(ptr + DV, peak, valid)
        tl.store(ptr + DV + 1, norm, valid)
    else:
        out_base = token * OUT_STRIDE[0] + head * OUT_STRIDE[1]
        result = acc / tl.where(norm > 0, norm, 1.0)[:, None]
        tl.store(Out + out_base[:, None] + dv[None, :] * OUT_STRIDE[2], result, mask)


@triton.jit
def _combine_split_kv_kernel(
    Partial,
    Out,
    rows,
    HEADS: tl.constexpr,
    SPLITS: tl.constexpr,
    DV: tl.constexpr,
    BV: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    dv = tl.arange(0, BV)
    # Rescale each partial numerator and denominator to a common maximum.
    peak = -float("inf")
    for s in range(SPLITS):
        ptr = Partial + (s.to(tl.int64) * rows + row) * (DV + 2)
        peak = tl.maximum(peak, tl.load(ptr + DV))
    safe = tl.where(peak == -float("inf"), 0.0, peak)
    acc = tl.zeros((BV,), tl.float32)
    norm = 0.0
    for s in range(SPLITS):
        ptr = Partial + (s.to(tl.int64) * rows + row) * (DV + 2)
        weight = tl.exp2(tl.load(ptr + DV) - safe)
        norm += weight * tl.load(ptr + DV + 1)
        acc += weight * tl.load(ptr + dv, dv < DV, 0.0)
    offset = row // HEADS * OUT_STRIDE[0] + row % HEADS * OUT_STRIDE[1]
    tl.store(Out + offset + dv * OUT_STRIDE[2], acc / tl.where(norm > 0, norm, 1.0), dv < DV)


def inkling_fa4_rel_attention_triton(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int | None, int | None] = (None, None),
    rel_extent: int | None = None,
    rel_logits: torch.Tensor,
    num_splits: int = 1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Paged relative attention with TML-FA4 window semantics.

    None leaves a side open. After applying causality, two integer bounds
    with a negative sum disable the local window. num_splits < 1 selects automatically.
    """
    if num_splits > 256:
        raise ValueError("num_splits must not exceed 256")

    tokens, heads, dim = q.shape
    pages, page_size, kv_heads, key_dim = key_cache.shape
    value_dim = value_cache.shape[-1]
    batch, max_pages = block_table.shape

    inputs = (key_cache, value_cache, rel_logits, block_table, cache_seqlens, cu_seqlens_q)
    if q.device.type != "musa" or any(t.device != q.device for t in inputs):
        raise ValueError("inputs must share a MUSA device")
    if key_dim != dim or value_cache.shape != (pages, page_size, kv_heads, value_dim):
        raise ValueError("incompatible Q, K and V shapes")
    if not kv_heads or heads % kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    if (
        q.dtype not in (torch.float16, torch.bfloat16)
        or not q.dtype == key_cache.dtype == value_cache.dtype == rel_logits.dtype
    ):
        raise TypeError("Q, K, V and relative logits must share an FP16 or BF16 dtype")
    if not all(8 <= d <= 512 and d % 8 == 0 for d in (dim, value_dim)):
        raise ValueError("head dimensions must be multiples of 8 in [8, 512]")
    if rel_extent is None:
        rel_extent = rel_logits.shape[-1]
    if rel_logits.shape != (tokens, heads, rel_extent):
        raise ValueError("expected relative logits of shape [tokens, heads, rel_extent]")
    if cache_seqlens.shape != (batch,) or cu_seqlens_q.shape != (batch + 1,):
        raise ValueError("sequence metadata must match the page table batch size")
    if not block_table.dtype == cache_seqlens.dtype == cu_seqlens_q.dtype == torch.int32:
        raise TypeError("page table and sequence metadata must be int32")
    if cache_seqlens.stride(0) != 1 or cu_seqlens_q.stride(0) != 1:
        raise ValueError("sequence metadata must have unit stride")

    shape = (tokens, heads, value_dim)
    if out is None:
        out = q.new_empty(shape)
    elif out.shape != shape or out.dtype not in (q.dtype, torch.float32) or out.device != q.device:
        raise ValueError("incompatible output buffer")
    if not (out.numel() and batch and pages and max_pages):
        return out.zero_()
    if max_seqlen_q is None:
        max_seqlen_q = tokens
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(dim)
    if max_seqlen_q <= 0 or page_size == 0:
        raise ValueError("nonempty inputs require positive query and page sizes")

    left, right = window_size
    if causal:
        right = 0
    # TML-FA4 _resolve_causal_local_window: preserve signed bounds until the sum test.
    if left is not None and right is not None and left + right < 0:
        left, right = None, 0 if causal else None
    group = heads // kv_heads
    rows = tokens * heads
    block_q = 16
    block_d = max(16, triton.next_power_of_2(dim))
    block_v = max(16, triton.next_power_of_2(value_dim))
    block_k = 128 if max_seqlen_q == 1 and max(dim, value_dim) <= 128 else 64

    q_tiles = triton.cdiv(max_seqlen_q * group, block_q)
    if num_splits < 1:
        # TML-FA4 uses paged capacity, avoiding a device sync to read sequence lengths.
        kv_length = pages * page_size
        if left and right:
            kv_length = min(kv_length, left + right + 1 + block_q)
        kv_tiles = triton.cdiv(kv_length, block_k)
        num_splits = 1
        if kv_tiles > 4:
            processors = torch.musa.get_device_properties(q.device).multi_processor_count
            num_splits = max(1, min(processors // (batch * kv_heads * q_tiles), kv_tiles, 128))

    partial = None
    if num_splits > 1:
        partial = torch.empty((num_splits, rows, value_dim + 2), device=q.device, dtype=torch.float32)

    # Offsets are in elements. Non-contiguous caches can span more than numel().
    large_kv = any(t.untyped_storage().nbytes() >= 2**32 for t in (key_cache, value_cache))
    grid = (q_tiles, batch * kv_heads, num_splits)
    # Bound window offsets by the addressable span before int32 tile arithmetic.
    _fa4_rel_attn_paged_kernel[grid](
        q,
        key_cache,
        value_cache,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        rel_logits,
        out,
        partial,
        softmax_scale,
        block_table.stride(0),
        rows,
        q.stride(),
        key_cache.stride(),
        value_cache.stride(),
        rel_logits.stride(),
        out.stride(),
        block_table.stride(1),
        kv_heads,
        group,
        rel_extent,
        page_size,
        None if left is None else min(left, max_pages * page_size),
        None if right is None else min(right, max_seqlen_q),
        num_splits,
        dim,
        value_dim,
        block_d,
        block_v,
        block_q,
        block_k,
        large_kv,
        num_warps=4,
        num_stages=1,
        enable_llc_opt=True,
        **_EXP2_OPTIONS,
    )
    if num_splits > 1:
        _combine_split_kv_kernel[(rows,)](
            partial,
            out,
            rows,
            heads,
            num_splits,
            value_dim,
            block_v,
            out.stride(),
        )
    return out


def get_backend(name: str | None = None) -> Callable[..., torch.Tensor]:
    """Resolve Inkling aliases within the MThreads backend."""
    selected = (name or os.getenv("INKLING_FA4_BACKEND", "triton")).strip().lower()
    if selected in ("auto", "triton", "base"):
        return inkling_fa4_rel_attention_triton
    raise ValueError(f"unknown MThreads Inkling FA4 backend: {selected}")


def inkling_fa4_rel_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int | None, int | None] = (None, None),
    rel_extent: int | None = None,
    rel_logits: torch.Tensor,
    num_splits: int = 1,
    out: torch.Tensor | None = None,
    backend: str | None = None,
) -> torch.Tensor:
    """Run paged relative attention on MUSA with the selected Inkling backend."""
    return get_backend(backend)(
        q,
        key_cache,
        value_cache,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        rel_extent=rel_extent,
        rel_logits=rel_logits,
        num_splits=num_splits,
        out=out,
    )
