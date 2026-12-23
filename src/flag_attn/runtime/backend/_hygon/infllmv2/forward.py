# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""Packed InfLLM-V2 kernel overrides for Hygon."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.infllmv2.forward import (
    _check_contiguous,
    _compress_k_kernel,
    _sparse_attention_gqa_kernel,
    _stage1_kernel,
    select_blocks as portable_select_blocks,
    sparse_attention as portable_sparse_attention,
    stage1 as portable_stage1,
)


@triton.jit
def _compressed_offsets(cu_ptr, out_ptr, decode_cu_q, batch: tl.constexpr,
                        window: tl.constexpr, stride: tl.constexpr, tile: tl.constexpr,
                        write_decode_offsets: tl.constexpr):
    b = tl.arange(0, tile)
    start = tl.load(cu_ptr + b, b < batch, 0)
    end = tl.load(cu_ptr + b + 1, b < batch, 0)
    count = tl.maximum((end - start - window + stride) // stride, 0)
    tl.store(out_ptr, 0)
    tl.store(out_ptr + b + 1, tl.cumsum(count), b < batch)
    if write_decode_offsets:
        # Decode has one query token per sequence.
        tl.store(decode_cu_q, 0)
        tl.store(decode_cu_q + b + 1, b + 1, b < batch)


def _compress_k_with_bounds(k, cu_k, window, stride, max_k, *, decode_cu_q=None):
    batch = cu_k.numel() - 1
    length, heads, dim = k.shape
    # The short sparse path requires max_k to cover at least one window.
    chunks = (max_k - window) // stride + 1
    offsets = torch.empty_like(cu_k)
    # The two supported windows cover at least one stride. The packed
    # offsets give the valid prefix of this device-only capacity bound.
    out = torch.empty((length // stride, heads, dim), device=k.device, dtype=k.dtype)
    _compressed_offsets[(1,)](
        cu_k, offsets, decode_cu_q if decode_cu_q is not None else offsets,
        batch, window, stride, triton.next_power_of_2(batch),
        write_decode_offsets=decode_cu_q is not None, num_warps=1,
    )
    _compress_k_kernel[(chunks, heads, batch)](
        k, out, cu_k, offsets, heads, dim, window, stride,
        triton.next_power_of_2(window), dim, num_warps=4,
    )
    return out, offsets, chunks


def _short_stage1(q, k1, k2, cu_q, cu_k1, cu_k2, cu_k, max_q, max_k1, scale, *, k1_stride, k2_stride, causal):
    total_q, hq, dim = q.shape
    hkv = k1.shape[1]
    out = torch.zeros((hkv, total_q, max_k1), dtype=q.dtype, device=q.device)
    # This is the portable short-query schedule with the bound already
    # supplied by the packed API. The kernel reads each actual length.
    _stage1_kernel.fn[(max_q, hkv, cu_q.numel() - 1)](
        q, k1, k2, out, cu_q, cu_k1, cu_k2, cu_k,
        hq=hq, hkv=hkv, group=16, d=dim, total_q=total_q, max_k1=max_k1,
        scale=dim**-0.5 if scale is None else scale, k1_stride=k1_stride, k2_stride=k2_stride,
        causal=causal, tune_key=triton.next_power_of_2(max_q),
        block_q=1, block_g=16, block_d=dim, block_n=128, num_warps=4, num_stages=2,
    )
    return out


def _short_select_blocks(scores, cu_q, cu_k, max_q, *, block_size, topk):
    hkv, total_q, max_blocks = scores.shape
    out = torch.full((hkv, total_q, topk), -1, dtype=torch.int32, device=scores.device)
    tile = triton.next_power_of_2(max_blocks)
    _select_bf16_blocks_kernel[(max_q, hkv, cu_q.numel() - 1)](
        scores, out, cu_q, cu_k, total_q, max_blocks, block_size, topk, tile,
        num_warps=4 if tile <= 128 else 8, num_stages=2,
    )
    return out


@triton.jit
def _stage1_causal_kernel(
    q_ptr,
    k1_ptr,
    k2_ptr,
    out_ptr,
    cu_q_ptr,
    cu_k1_ptr,
    cu_k2_ptr,
    cu_k_ptr,
    hq: tl.constexpr,
    hkv: tl.constexpr,
    group: tl.constexpr,
    d: tl.constexpr,
    total_q,
    max_k1,
    scale,
    k1_stride: tl.constexpr,
    k2_stride: tl.constexpr,
    block_q: tl.constexpr,
    block_g: tl.constexpr,
    block_d: tl.constexpr,
    block_n: tl.constexpr,
):
    q_local_start = tl.program_id(0) * block_q
    hk = tl.program_id(1)
    batch = tl.program_id(2)
    q_start = tl.load(cu_q_ptr + batch)
    q_end = tl.load(cu_q_ptr + batch + 1)
    if q_start + q_local_start >= q_end:
        return
    k1_start = tl.load(cu_k1_ptr + batch)
    k1_end = tl.load(cu_k1_ptr + batch + 1)
    k2_start = tl.load(cu_k2_ptr + batch)
    k2_end = tl.load(cu_k2_ptr + batch + 1)
    k1_len = k1_end - k1_start
    k2_len = k2_end - k2_start
    q_len = q_end - q_start
    offs_q = tl.arange(0, block_q)
    q_local = q_local_start + offs_q
    q_index = q_start + q_local
    q_mask = q_index < q_end

    offs_g = tl.arange(0, block_g)
    offs_d = tl.arange(0, block_d)
    q_ptrs = (
        q_ptr
        + q_index[:, None, None] * hq * d
        + (hk * group + offs_g[None, :, None]) * d
        + offs_d[None, None, :]
    )
    q = tl.load(
        q_ptrs,
        mask=q_mask[:, None, None]
        & (offs_g[None, :, None] < group)
        & (offs_d[None, None, :] < d),
        other=0.0,
    )
    q = tl.reshape(q, [block_q * block_g, block_d])

    m = tl.full((block_q, block_g), float("-inf"), tl.float32)
    l = tl.zeros((block_q, block_g), tl.float32)
    # Align in COMPRESSED coordinates. Integer divisions here match positive
    # sequence lengths with C++ truncation toward zero, including Lq < stride.
    coarse_stride = tl.where(k1_len == k2_len, k1_stride, k2_stride)
    coarse_q_len = tl.maximum(0, q_len - coarse_stride + 1) // coarse_stride
    coarse_right = tl.maximum(0, (q_local + 1) // coarse_stride - 1 + k2_len - coarse_q_len)
    offs_n = tl.arange(0, block_n)
    # Both causal boundaries increase with the query position.
    q_last = tl.minimum(q_local_start + block_q, q_len)
    coarse_stop = tl.minimum(
        k2_len, tl.maximum(0, q_last // coarse_stride - 1 + k2_len - coarse_q_len)
    )
    for start_n in tl.range(0, coarse_stop, block_n):
        pos = start_n + offs_n
        k_ptrs = k2_ptr + (k2_start + pos[None, :]) * hkv * d + hk * d + offs_d[:, None]
        kval = tl.load(k_ptrs, mask=(offs_d[:, None] < d) & (pos[None, :] < k2_len), other=0.0)
        logits = tl.reshape(tl.dot(q, kval) * scale, [block_q, block_g, block_n])
        valid = (
            q_mask[:, None] & (pos[None, :] < k2_len) & (pos[None, :] < coarse_right[:, None])
        )
        logits = tl.where(
            valid[:, None, :] & (offs_g[None, :, None] < group),
            logits,
            float("-inf"),
        )
        tile_m = tl.max(logits, axis=2)
        new_m = tl.maximum(m, tile_m)
        alpha = tl.where(m == float("-inf"), 0.0, tl.exp(m - new_m))
        p = tl.where(
            valid[:, None, :] & (offs_g[None, :, None] < group),
            tl.exp(logits - new_m[:, :, None]),
            0.0,
        )
        l = l * alpha + tl.sum(p, axis=2)
        m = new_m
    lse = m + tl.log(l)

    fine_q_len = tl.maximum(0, q_len - k1_stride + 1) // k1_stride
    fine_right = tl.maximum(0, (q_local + 1) // k1_stride - 1 + k1_len - fine_q_len)
    # The caller zero-initializes scores for tiles beyond the causal bound.
    fine_stop = tl.minimum(
        k1_len, tl.maximum(0, q_last // k1_stride - 1 + k1_len - fine_q_len)
    )
    for start_n in tl.range(0, fine_stop, block_n):
        pos = start_n + offs_n
        k_ptrs = k1_ptr + (k1_start + pos[None, :]) * hkv * d + hk * d + offs_d[:, None]
        kval = tl.load(k_ptrs, mask=(offs_d[:, None] < d) & (pos[None, :] < k1_len), other=0.0)
        logits = tl.reshape(tl.dot(q, kval) * scale, [block_q, block_g, block_n])
        valid_n = (
            q_mask[:, None] & (pos[None, :] < k1_len) & (pos[None, :] < fine_right[:, None])
        )
        valid_g = offs_g < group
        probs = tl.where(
            valid_g[None, :, None] & valid_n[:, None, :] & (l[:, :, None] > 0.0),
            tl.exp(logits - lse[:, :, None]),
            0.0,
        )
        score = tl.sum(probs, axis=1).to(q_ptr.dtype.element_ty).to(tl.float32)
        out_ptrs = out_ptr + hk * total_q * max_k1 + q_index[:, None] * max_k1 + pos[None, :]
        tl.store(out_ptrs, score, mask=q_mask[:, None] & (pos[None, :] < k1_len))


def stage1(
    q: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k1: torch.Tensor,
    cu_seqlens_k2: torch.Tensor,
    max_seqlen_q: int,
    k1_stride: int = 16,
    k2_stride: int = 64,
    softmax_scale: float | None = None,
    causal: bool = True,
    cu_seqlens_k: torch.Tensor | None = None,
    *,
    _allow_tle: bool = True,
) -> torch.Tensor:
    if (
        not causal
        or max_seqlen_q < 8192
        or k1_stride != 16
        or k2_stride != 64
        or q.ndim != 3
        or k1.ndim != 3
        or k2.ndim != 3
        or q.shape[-1] not in (64, 128)
        or k1.shape[1:] != k2.shape[1:]
        or q.shape[-1] != k1.shape[-1]
        or q.shape[1] != 16 * k1.shape[1]
        or k1.shape[1] == 0
        or not q.dtype == k1.dtype == k2.dtype == torch.bfloat16
        or q.device.type != "cuda"
        or torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0] != "gfx936"
    ):
        return portable_stage1(
            q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, max_seqlen_q,
            k1_stride, k2_stride, softmax_scale, causal, cu_seqlens_k, _allow_tle=_allow_tle,
        )

    cu_seqlens_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    _check_contiguous(q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, cu_seqlens_k)
    total_q, hq, d = q.shape
    hkv = k1.shape[1]
    max_k1 = int(torch.max(cu_seqlens_k1[1:] - cu_seqlens_k1[:-1]).item())
    out = torch.zeros((hkv, total_q, max_k1), dtype=q.dtype, device=q.device)
    if max_k1 == 0:
        return out

    block_q = 8
    scale = softmax_scale if softmax_scale is not None else d**-0.5
    _stage1_causal_kernel[(triton.cdiv(max_seqlen_q, block_q), hkv, cu_seqlens_q.numel() - 1)](
        q,
        k1,
        k2,
        out,
        cu_seqlens_q,
        cu_seqlens_k1,
        cu_seqlens_k2,
        cu_seqlens_k,
        hq=hq,
        hkv=hkv,
        group=hq // hkv,
        d=d,
        total_q=total_q,
        max_k1=max_k1,
        scale=scale,
        k1_stride=k1_stride,
        k2_stride=k2_stride,
        block_q=block_q,
        block_g=16,
        block_d=d,
        block_n=64,
        num_warps=4,
        num_stages=1,
    )
    return out


@triton.jit
def _select_bf16_blocks_kernel(
    score_ptr, ids_ptr, cu_q_ptr, cu_k_ptr, total_q, max_blocks,
    block_size: tl.constexpr, topk: tl.constexpr, tile: tl.constexpr,
):
    query = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    q_start = tl.load(cu_q_ptr + batch)
    q_end = tl.load(cu_q_ptr + batch + 1)
    if q_start + query >= q_end:
        return
    k_len = tl.load(cu_k_ptr + batch + 1) - tl.load(cu_k_ptr + batch)
    q_pos = k_len - (q_end - q_start) + query
    count = tl.minimum(max_blocks, tl.minimum(tl.cdiv(k_len, block_size), tl.cdiv(q_pos + 1, block_size)))
    row = head * total_q + q_start + query
    offsets = tl.arange(0, topk)
    if count <= topk:
        tl.store(ids_ptr + row * topk + offsets, tl.where(offsets < count, offsets, -1))
    else:
        block = tl.arange(0, tile)
        valid = block < count
        scores = tl.load(score_ptr + row * max_blocks + block, mask=valid, other=0)
        score_bits = scores.to(tl.uint16, bitcast=True).to(tl.uint32)
        score_bits = tl.where((score_bits & 0x7FFF) > 0x7F80, 0xFF80, score_bits)
        ordered = score_bits ^ tl.where((score_bits & 0x8000) != 0, 0xFFFF, 0x8000).to(tl.uint32)
        # Reverse the index so equal scores prefer the smaller block ID.
        key = (ordered << 16) | (0xFFFF - block.to(tl.uint32))
        chosen = tl.topk(tl.where(valid, key, 0), topk)
        ids = (0xFFFF - (chosen & 0xFFFF)).to(tl.int32)
        tl.store(ids_ptr + row * topk + offsets, tl.sort(ids, descending=False))


def select_blocks(
    block_score, cu_seqlens_q, topk, block_size=64, cu_seqlens_k=None, *, _allow_tle=True,
):
    if (
        block_score.ndim != 3
        or block_score.dtype != torch.bfloat16
        or block_score.device.type != "cuda"
        or block_size != 64
        or topk != 64
        or block_score.shape[1] < 8192
        or not 64 < block_score.shape[-1] <= 1024
        or torch.cuda.get_device_properties(block_score.device).gcnArchName.split(":")[0] != "gfx936"
    ):
        return portable_select_blocks(block_score, cu_seqlens_q, topk, block_size, cu_seqlens_k,
                                      _allow_tle=_allow_tle)
    cu_seqlens_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    _check_contiguous(block_score, cu_seqlens_q, cu_seqlens_k)
    hkv, total_q, max_blocks = block_score.shape
    out = torch.full((hkv, total_q, topk), -1, dtype=torch.int32, device=block_score.device)
    max_q = int(torch.max(cu_seqlens_q[1:] - cu_seqlens_q[:-1]).item())
    tile = triton.next_power_of_2(max_blocks)
    _select_bf16_blocks_kernel[(max_q, hkv, cu_seqlens_q.numel() - 1)](
        block_score, out, cu_seqlens_q, cu_seqlens_k, total_q, max_blocks,
        block_size, topk, tile, num_warps=4 if tile <= 128 else 8, num_stages=2,
    )
    return out


@triton.jit
def _stage2_visible_tile_step(
    qv, k_ptr, v_ptr, k_start, hk, start, visible, offs_n, offs_d,
    m, lse_sum, acc, scale, d: tl.constexpr, hkv: tl.constexpr,
    full_tile,
):
    pos = start + offs_n
    kv_offset = (k_start + pos[:, None]) * hkv * d + hk * d + offs_d[None, :]
    if full_tile:
        kval = tl.load(k_ptr + kv_offset)
        vval = tl.load(v_ptr + kv_offset)
    else:
        kval = tl.load(k_ptr + kv_offset, mask=pos[:, None] < visible, other=0.0)
        vval = tl.load(v_ptr + kv_offset, mask=pos[:, None] < visible, other=0.0)
    logits = tl.dot(qv, tl.trans(kval), out_dtype=tl.float32) * scale
    if not full_tile:
        logits = tl.where(pos[None, :] < visible, logits, float("-inf"))
    new_m = tl.maximum(m, tl.max(logits, axis=1))
    alpha = tl.where(new_m == float("-inf"), 0.0, tl.exp(m - new_m))
    probs = tl.exp(logits - new_m[:, None])
    if not full_tile:
        probs = tl.where(pos[None, :] < visible, probs, 0.0)
    acc = acc * alpha[:, None] + tl.dot(probs.to(vval.dtype), vval, out_dtype=tl.float32)
    return new_m, lse_sum * alpha + tl.sum(probs, axis=1), acc


@triton.jit
def _stage2_tiled_kv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    selected_ptr,
    out_ptr,
    lse_ptr,
    cu_q_ptr,
    cu_k_ptr,
    hq: tl.constexpr,
    hkv: tl.constexpr,
    group: tl.constexpr,
    d: tl.constexpr,
    total_q,
    scale,
    topk: tl.constexpr,
    sparse_block: tl.constexpr,
    causal: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_d: tl.constexpr,
    store_lse: tl.constexpr,
):
    """Tensor-Core Stage-2: one query token and one complete GQA group."""
    q_local = tl.program_id(0)
    hk = tl.program_id(1)
    batch = tl.program_id(2)
    q_start = tl.load(cu_q_ptr + batch)
    q_end = tl.load(cu_q_ptr + batch + 1)
    if q_start + q_local >= q_end:
        return
    k_start = tl.load(cu_k_ptr + batch)
    k_end = tl.load(cu_k_ptr + batch + 1)
    q_len = q_end - q_start
    k_len = k_end - k_start
    q_index = q_start + q_local

    offs_m = tl.arange(0, block_m)
    offs_n = tl.arange(0, block_n)
    offs_d = tl.arange(0, block_d)
    heads = hk * group + offs_m
    m_mask = offs_m < group
    d_mask = offs_d < d
    q_ptrs = q_ptr + q_index * hq * d + heads[:, None] * d + offs_d[None, :]
    # The long-prefill launcher uses exact head and dimension tiles.
    qv = tl.load(q_ptrs)

    m_i = tl.full((block_m,), float("-inf"), tl.float32)
    l_i = tl.zeros((block_m,), tl.float32)
    acc = tl.zeros((block_m, block_d), tl.float32)
    causal_limit = k_len - q_len + q_local + 1
    visible = tl.minimum(k_len, causal_limit) if causal else k_len
    rank_count = topk
    if causal:
        # The selector emits every visible block followed by -1 padding while
        # fewer than TopK blocks exist. Avoid running Tensor-Core work on those
        # padded ranks (notably the first 4096 tokens of full prefill).
        rank_count = tl.minimum(topk, (causal_limit + sparse_block - 1) // sparse_block)

    # Use a regular loop rather than static_range: topk=64 should not be fully
    # unrolled into a huge, register-heavy program.
    tiles_per_block: tl.constexpr = sparse_block // block_n
    selected_row = selected_ptr + hk * total_q * topk + q_index * topk
    for tile in tl.range(0, rank_count * tiles_per_block):
        rank = tile // tiles_per_block
        block = tl.load(selected_row + rank)
        start = block * sparse_block + tile % tiles_per_block * block_n
        # An invisible tile contributes neither probability mass nor value.
        if block >= 0 and start < visible:
            m_i, l_i, acc = _stage2_visible_tile_step(
                qv, k_ptr, v_ptr, k_start, hk, start, visible, offs_n, offs_d,
                m_i, l_i, acc, scale, d, hkv, start + block_n <= visible,
            )

    result = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
    tl.store(out_ptr + q_index * hq * d + heads[:, None] * d + offs_d[None, :], result,
             mask=m_mask[:, None] & d_mask[None, :])
    if store_lse:
        tl.store(lse_ptr + q_index * hq + heads, tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf")),
                 mask=m_mask)


def sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    selected_blocks: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    block_size: int = 64,
    softmax_scale: float | None = None,
    causal: bool = True,
    *,
    _allow_tle: bool = True,
    _short_prefill: bool = False,
) -> torch.Tensor:
    total_q, hq, d = q.shape
    hkv = k.shape[1]
    short_query = d == 128 and 0 < max_seqlen_q < 128
    tiled_prefill = (
        (max_seqlen_q >= 8192 or _short_prefill) and d in (64, 128) and q.dtype == torch.bfloat16
        and hq == 16 * hkv
        and selected_blocks.ndim == 3 and selected_blocks.shape[-1] == 64
    )
    if (
        (short_query or tiled_prefill)
        and block_size == 64
        and 0 < hkv
        and hq <= 16 * hkv
        and hq % hkv == 0
        and q.device.type == "cuda"
        and q.dtype == k.dtype == v.dtype
        and q.dtype in (torch.float16, torch.bfloat16)
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)))
        and torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0] == "gfx936"
    ):
        _check_contiguous(q, k, v, selected_blocks, cu_seqlens_q, cu_seqlens_k)
        if selected_blocks.ndim != 3 or selected_blocks.shape[:2] != (hkv, total_q):
            raise ValueError(
                "selected_blocks must have [Hkv, total_q_tokens, topk] layout; "
                "all query heads in one GQA group share the per-token Hkv selection"
            )
        out = torch.empty_like(q)
        scale = softmax_scale if softmax_scale is not None else d**-0.5
        if short_query:
            # Three stages exceed the gfx936 LDS limit for the short launch.
            num_warps, num_stages = 8, 2
            kernel = _sparse_attention_gqa_kernel
            block_n = block_size
        else:
            num_warps, num_stages = 1, 1
            kernel = _stage2_tiled_kv_kernel
            block_n = 16 if d == 128 and not _short_prefill else 32
        kernel[(max_seqlen_q, hkv, cu_seqlens_q.numel() - 1)](
            q,
            k,
            v,
            selected_blocks,
            out,
            out,
            cu_seqlens_q,
            cu_seqlens_k,
            hq=hq,
            hkv=hkv,
            group=hq // hkv,
            d=d,
            total_q=total_q,
            scale=scale,
            topk=selected_blocks.shape[-1],
            sparse_block=block_size,
            causal=causal,
            block_m=16,
            block_n=block_n,
            block_d=d,
            store_lse=False,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out
    return portable_sparse_attention(
        q, k, v, selected_blocks, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
        block_size, softmax_scale, causal, _allow_tle=_allow_tle,
    )


@triton.jit
def _decode_rank_partials(
    q_ptr, k_ptr, v_ptr, selected_ptr, cu_k_ptr, values, stats,
    batch_count: tl.constexpr, hkv: tl.constexpr, dim: tl.constexpr, scale,
    split_count: tl.constexpr, block_size: tl.constexpr, topk: tl.constexpr,
):
    batch = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    k_start = tl.load(cu_k_ptr + batch)
    visible = tl.load(cu_k_ptr + batch + 1) - k_start
    h: tl.constexpr = hkv * 16
    head = kv_head * 16 + tl.arange(0, 16)
    d = tl.arange(0, dim)
    n = tl.arange(0, block_size)
    q = tl.load(q_ptr + (batch * h + head[:, None]) * dim + d[None, :])
    m = tl.full((16,), float('-inf'), tl.float32)
    normalizer = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, dim), tl.float32)
    selected_row = selected_ptr + (kv_head * batch_count + batch) * topk
    ranks_per_split: tl.constexpr = topk // split_count
    for i in range(ranks_per_split):
        rank = split * ranks_per_split + i
        block = tl.load(selected_row + rank)
        start = block * block_size
        if block >= 0 and start < visible:
            m, normalizer, acc = _stage2_visible_tile_step(
                q, k_ptr, v_ptr, k_start, kv_head, start, visible, n, d,
                m, normalizer, acc, scale, dim, hkv, start + block_size <= visible,
            )
    row = (batch * h + head) * split_count + split
    tl.store(values + row[:, None] * dim + d[None, :], acc)
    tl.store(stats + row * 2, m)
    tl.store(stats + row * 2 + 1, normalizer)


@triton.jit
def _decode_merge(values, stats, out, dim: tl.constexpr, split_count: tl.constexpr):
    row = tl.program_id(0)
    split = tl.arange(0, split_count)
    d = tl.arange(0, dim)
    partial = row * split_count + split
    m = tl.load(stats + partial * 2)
    normalizer = tl.load(stats + partial * 2 + 1)
    max_m = tl.max(m, axis=0)
    weight = tl.where(normalizer > 0.0, tl.exp(m - max_m), 0.0)
    denom = tl.sum(weight * normalizer, axis=0)
    acc = tl.load(values + partial[:, None] * dim + d[None, :])
    total = tl.sum(acc * weight[:, None], axis=0)
    tl.store(out + row * dim + d, tl.where(denom > 0.0, total / denom, 0.0))


def _split_decode_attention(q, k, v, selected, cu_k, scale, *, block_size):
    split_count = 8
    batch, heads, dim = q.shape
    kv_heads = k.shape[1]
    values = torch.empty((batch, heads, split_count, dim), device=q.device, dtype=torch.float32)
    stats = torch.empty((batch, heads, split_count, 2), device=q.device, dtype=torch.float32)
    out = torch.empty_like(q)
    _decode_rank_partials[(batch, kv_heads, split_count)](
        q, k, v, selected, cu_k, values, stats, batch, kv_heads, dim,
        dim**-0.5 if scale is None else scale, split_count, block_size, selected.shape[-1],
        num_warps=1, num_stages=1,
    )
    _decode_merge[(batch * heads,)](values, stats, out, dim, split_count, num_warps=4)
    return out
