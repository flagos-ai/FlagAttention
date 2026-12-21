# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""MetaX accepts _allow_tle for API compatibility only."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

import flag_attn


def compressed_lengths(
    cu_seqlens: torch.Tensor,
    kernel_size: int,
    stride: int,
) -> torch.Tensor:
    n = cu_seqlens.numel()
    if n > 1024 or not cu_seqlens.is_cuda:
        from flag_attn.infllmv2.forward import compressed_lengths as portable_lengths

        return portable_lengths(cu_seqlens, kernel_size, stride)
    cu_seqlens = cu_seqlens.contiguous()
    out = torch.empty_like(cu_seqlens)
    _compressed_lengths_kernel[(1,)](
        cu_seqlens, out, n, kernel_size, stride, BLOCK=triton.next_power_of_2(n), num_warps=1,
    )
    return out


@triton.jit
def _compressed_lengths_kernel(Cu, Out, n, window: tl.constexpr, stride: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    end = tl.load(Cu + i, i < n, 0)
    start = tl.load(Cu + i - 1, (i > 0) & (i < n), 0)
    count = tl.maximum(0, end - start - window + stride) // stride
    tl.store(Out + i, tl.cumsum(tl.where(i > 0, count, 0), axis=0), i < n)


def _check_contiguous(*tensors: torch.Tensor) -> None:
    for tensor in tensors:
        if not tensor.is_cuda:
            raise ValueError("InfLLM-V2 Triton kernels require accelerator tensors")
        if not tensor.is_contiguous():
            raise ValueError("InfLLM-V2 Triton kernels require contiguous tensors")


@triton.jit
def _compress_k_kernel(
    k_ptr,
    out_ptr,
    cu_in_ptr,
    cu_out_ptr,
    hkv: tl.constexpr,
    d: tl.constexpr,
    kernel_size: tl.constexpr,
    stride: tl.constexpr,
    block_window: tl.constexpr,
    block_d: tl.constexpr,
):
    chunk = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    in_start = tl.load(cu_in_ptr + batch)
    in_end = tl.load(cu_in_ptr + batch + 1)
    out_start = tl.load(cu_out_ptr + batch)
    out_end = tl.load(cu_out_ptr + batch + 1)
    if out_start + chunk >= out_end:
        return
    offs_w = tl.arange(0, block_window)
    offs_d = tl.arange(0, block_d)
    token = in_start + chunk * stride + offs_w
    ptrs = k_ptr + token[:, None] * hkv * d + head * d + offs_d[None, :]
    values = tl.load(
        ptrs,
        mask=(offs_w[:, None] < kernel_size) & (token[:, None] < in_end) & (offs_d[None, :] < d),
        other=0.0,
    ).to(tl.float32)
    mean = tl.sum(values, axis=0) / kernel_size
    out_ptrs = out_ptr + (out_start + chunk) * hkv * d + head * d + offs_d
    tl.store(out_ptrs, mean, mask=offs_d < d)


def compress_k(
    k: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    kernel_size: int,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return packed compressed keys and their cumulative lengths."""
    _check_contiguous(k, cu_seqlens_k)
    if cu_seqlens_k.dtype != torch.int32:
        raise TypeError("cu_seqlens_k must be int32")
    out, cu_out, _ = _compress_k(k, cu_seqlens_k, kernel_size, stride, None)
    return out, cu_out


def _compress_k(k, cu_seqlens_k, kernel_size, stride, max_seqlen_k):
    cu_out = compressed_lengths(cu_seqlens_k, kernel_size, stride)
    if max_seqlen_k is None:
        total_out = int(cu_out[-1].item())
        max_chunks = total_out if cu_out.numel() == 2 else int((cu_out[1:] - cu_out[:-1]).max().item())
    else:
        # Bound the workspace without synchronizing on cu_out[-1].
        max_chunks = max(0, (max_seqlen_k - kernel_size) // stride + 1)
        batch = cu_out.numel() - 1
        capacity = (k.shape[0] + batch * max(stride - kernel_size, 0)) // stride
        total_out = min(batch * max_chunks, capacity)
    out = k.new_empty((total_out, *k.shape[1:]))
    if not total_out:
        return out, cu_out, max_chunks
    block_window = triton.next_power_of_2(kernel_size)
    block_d = triton.next_power_of_2(k.shape[2])
    _compress_k_kernel[(max_chunks, k.shape[1], cu_seqlens_k.numel() - 1)](
        k,
        out,
        cu_seqlens_k,
        cu_out,
        hkv=k.shape[1],
        d=k.shape[2],
        kernel_size=kernel_size,
        stride=stride,
        block_window=block_window,
        block_d=block_d,
        num_warps=4,
    )
    return out, cu_out, max_chunks


@triton.jit
def _stage1_kernel(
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
    causal: tl.constexpr,
    block_q: tl.constexpr,
    block_g: tl.constexpr,
    block_d: tl.constexpr,
    block_n: tl.constexpr,
    fine_splits: tl.constexpr,
    select_size: tl.constexpr,
    select_topk: tl.constexpr,
    local_blocks: tl.constexpr,
):
    q_local_start = (tl.program_id(0) // fine_splits) * block_q
    fine_part = tl.program_id(0) % fine_splits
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
    if select_size:
        k_len = tl.load(cu_k_ptr + batch + 1) - tl.load(cu_k_ptr + batch)
        last_pos = k_len - q_len + tl.minimum(q_local_start + block_q, q_len) - 1
        if last_pos < select_topk * select_size:
            return
        unforced = last_pos // select_size - local_blocks
        if unforced <= 0:
            return
        pool_end = unforced * (select_size // k1_stride)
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
    offs_n = tl.arange(0, block_n)
    coarse_end = k2_len
    if causal:
        coarse_stride = tl.where(k1_len == k2_len, k1_stride, k2_stride)
        coarse_q_len = tl.maximum(0, q_len - coarse_stride + 1) // coarse_stride
        coarse_right = tl.maximum(0, (q_local + 1) // coarse_stride - 1 + k2_len - coarse_q_len)
        coarse_end = tl.minimum(k2_len, tl.max(coarse_right, axis=0))
    for start_n in tl.range(0, coarse_end, block_n):
        pos = start_n + offs_n
        k_ptrs = k2_ptr + (k2_start + pos[None, :]) * hkv * d + hk * d + offs_d[:, None]
        kval = tl.load(k_ptrs, mask=(offs_d[:, None] < d) & (pos[None, :] < k2_len), other=0.0)
        logits = tl.reshape(tl.dot(q, kval) * scale, [block_q, block_g, block_n])
        valid = q_mask[:, None] & (pos[None, :] < k2_len)
        if causal:
            valid = valid & (pos[None, :] < coarse_right[:, None])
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

    fine_end = k1_len
    if select_size:
        fine_end = tl.minimum(k1_len, pool_end)
    if causal:
        fine_q_len = tl.maximum(0, q_len - k1_stride + 1) // k1_stride
        fine_right = tl.maximum(0, (q_local + 1) // k1_stride - 1 + k1_len - fine_q_len)
        if not select_size:
            fine_end = tl.minimum(k1_len, tl.max(fine_right, axis=0))
        full = tl.minimum(fine_end, tl.min(fine_right, axis=0))
    else:
        full = fine_end
    full = full // block_n * block_n
    # Packed score offsets can exceed int32 even when sequence lengths fit.
    score_rows = (hk.to(tl.int64) * total_q + q_index) * max_k1
    for partial in tl.static_range(2):
        begin = full if partial else 0
        stop = fine_end if partial else full
        for start_n in tl.range(begin + fine_part * block_n, stop, fine_splits * block_n):
            pos = start_n + offs_n
            k_ptrs = k1_ptr + (k1_start + pos[None, :]) * hkv * d + hk * d + offs_d[:, None]
            mask = offs_d[:, None] < d
            valid = (offs_g[None, :, None] < group) & (l[:, :, None] > 0.0)
            if partial:
                mask = mask & (pos[None, :] < k1_len)
                if causal:
                    valid = valid & (pos[None, None, :] < fine_right[:, None, None])
            kval = tl.load(k_ptrs, mask=mask, other=0.0)
            logits = tl.reshape(tl.dot(q, kval) * scale, [block_q, block_g, block_n])
            probs = tl.where(valid, tl.exp(logits - lse[:, :, None]), 0.0)
            score = tl.sum(probs, axis=1)
            out_ptrs = out_ptr + score_rows[:, None] + pos[None, :]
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
    """Masked and padded keys receive zero scores."""
    cu_seqlens_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    _check_contiguous(q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, cu_seqlens_k)
    if q.shape[1] % k1.shape[1]:
        raise ValueError("number of query heads must be divisible by KV heads")
    max_k1 = int((cu_seqlens_k1[1:] - cu_seqlens_k1[:-1]).max().item())
    return _launch_stage1(
        q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, cu_seqlens_k, max_seqlen_q, max_k1,
        k1_stride, k2_stride, softmax_scale, causal, selection=None,
    )


def _launch_stage1(
    q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, cu_seqlens_k, max_seqlen_q, max_k1,
    k1_stride, k2_stride, softmax_scale, causal, selection: flag_attn.InfLLMV2Config | None,
):
    total_q, hq, d = q.shape
    hkv = k1.shape[1]
    group = hq // hkv
    # Fused TopK never reads unwritten scores.
    allocate = torch.empty if selection is not None else torch.zeros
    out = allocate((hkv, total_q, max_k1), dtype=q.dtype, device=q.device)
    if max_k1 == 0:
        return out
    scale = softmax_scale if softmax_scale is not None else d**-0.5
    block_q = 4 if max_seqlen_q >= 1024 else 1
    # Two 128 x 128 FP16 tiles would use all 64 KiB of shared memory on C550.
    block_n = 64 if d > 64 or block_q > 1 else 128
    fine_splits = 16 if total_q * hkv <= 32 and max_k1 > 16 * block_n else 1
    grid = (triton.cdiv(max_seqlen_q, block_q) * fine_splits, hkv, cu_seqlens_q.numel() - 1)
    _stage1_kernel[grid](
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
        group=group,
        d=d,
        total_q=total_q,
        max_k1=max_k1,
        scale=scale,
        k1_stride=k1_stride,
        k2_stride=k2_stride,
        causal=causal,
        block_q=block_q,
        block_g=max(16, triton.next_power_of_2(group)),
        block_d=triton.next_power_of_2(d),
        block_n=block_n,
        fine_splits=fine_splits,
        select_size=selection.block_size if selection else 0,
        select_topk=selection.topk if selection else 0,
        local_blocks=selection.local_blocks if selection else 0,
        num_warps=4,
        num_stages=1 if d > 64 or block_q > 1 else 2,
    )
    return out


@triton.jit
def _read_scores(row, ids, valid, q_block, k1_len, pooling: tl.constexpr):
    if pooling is None:
        return tl.load(row + ids, mask=valid, other=float("-inf"))
    else:
        stride: tl.constexpr = pooling[0]
        pad: tl.constexpr = pooling[1]
        forced = (ids < pooling[2]) | ((q_block >= ids) & (q_block <= ids + pooling[3]))
        pooled = tl.full(ids.shape, float("-inf"), tl.float32)
        for j in tl.static_range(0, pad + stride):
            fine = ids * stride - pad + j
            active = valid & (~forced) & (fine >= 0) & (fine < k1_len)
            pooled = tl.maximum(pooled, tl.load(row + fine, mask=active, other=float("-inf")))
        return tl.where(forced, float("inf"), pooled).to(row.dtype.element_ty)


@triton.jit
def _pack_score(score, index):
    idx = tl.full(index.shape, 0xFFFF, tl.uint32) - index.to(tl.uint32)
    clean = tl.where(score == score, score, float("-inf"))
    if score.dtype == tl.float16 or score.dtype == tl.bfloat16:
        bits = clean.to(score.dtype).to(tl.uint16, bitcast=True).to(tl.uint32)
        key = bits ^ tl.where((bits & 0x8000) != 0, 0xFFFF, 0x8000).to(tl.uint32)
        return (key << 16) | idx
    else:
        bits = clean.to(tl.float32).to(tl.uint32, bitcast=True)
        sign = tl.full(index.shape, 0x80000000, tl.uint32)
        mask = tl.full(index.shape, 0xFFFFFFFF, tl.uint32)
        key = bits ^ tl.where((bits & sign) != 0, mask, sign)
        return (key.to(tl.uint64) << 16) | idx.to(tl.uint64)


@triton.jit
def _tile_topk(packed, topk: tl.constexpr):
    if topk == 1:
        # C550 bitonic TopK cannot reshape a scalar for k=1.
        return tl.max(packed, axis=0, keep_dims=True)
    else:
        return tl.topk(packed, topk)


@triton.jit
def _select_blocks_streaming_kernel(
    score_ptr,
    out_ptr,
    cu_q_ptr,
    cu_k_ptr,
    cu_k1_ptr,
    total_q,
    row_width,
    max_blocks,
    pooling: tl.constexpr,
    block_size: tl.constexpr,
    topk: tl.constexpr,
    block_b: tl.constexpr,
):
    tl.static_assert(block_b >= topk)
    q_local = tl.program_id(0)
    hk = tl.program_id(1)
    batch = tl.program_id(2)
    q_start = tl.load(cu_q_ptr + batch)
    q_end = tl.load(cu_q_ptr + batch + 1)
    if q_start + q_local >= q_end:
        return

    q_len = q_end - q_start
    k_len = tl.load(cu_k_ptr + batch + 1) - tl.load(cu_k_ptr + batch)
    q_position = k_len - q_len + q_local
    valid_blocks = tl.minimum(
        max_blocks,
        tl.minimum(
            (k_len + block_size - 1) // block_size,
            (q_position + block_size) // block_size,
        ),
    )
    q_index = q_start + q_local
    offs_t = tl.arange(0, topk)
    out_ptrs = out_ptr + hk * total_q * topk + q_index * topk + offs_t

    if valid_blocks <= topk:
        selected = tl.where(offs_t < valid_blocks, offs_t, -1)
        tl.store(out_ptrs, selected)
        return

    offs_b = tl.arange(0, block_b)
    num_tiles = tl.cdiv(valid_blocks, block_b)
    tile_start = (num_tiles - 1) * block_b
    block_idx = tile_start + offs_b
    valid = block_idx < valid_blocks
    score_row = score_ptr + (hk.to(tl.int64) * total_q + q_index) * row_width
    k1_len = row_width
    if pooling is not None:
        k1_len = tl.load(cu_k1_ptr + batch + 1) - tl.load(cu_k1_ptr + batch)
    q_block = q_position // block_size
    score = _read_scores(score_row, block_idx, valid, q_block, k1_len, pooling)
    packed = _pack_score(score, block_idx)
    packed = tl.where(valid, packed, tl.zeros_like(packed))
    selected_keys = _tile_topk(packed, topk)

    # The pairwise maximum requires oppositely sorted top-k lists.
    for _ in tl.range(0, num_tiles - 1):
        if topk > 1:
            selected_keys = tl.bitonic_merge(selected_keys)
        tile_start -= block_b
        block_idx = tile_start + offs_b
        score = _read_scores(score_row, block_idx, block_idx < valid_blocks, q_block, k1_len, pooling)
        packed = _pack_score(score, block_idx)
        selected_keys = tl.maximum(selected_keys, _tile_topk(packed, topk))

    ids = selected_keys.to(tl.uint32) & 0xFFFF
    if topk > 1:
        ids = tl.sort(ids, descending=True)
    selected = (0xFFFF - ids).to(tl.int32)
    tl.store(out_ptrs, selected)


def _validate_selection(max_blocks: int, topk: int) -> None:
    if max_blocks > 4096:
        raise ValueError("TopK currently supports at most 4096 KV blocks")
    if topk <= 0 or topk > 2048 or (topk & (topk - 1)) != 0:
        raise ValueError("TopK must be a power of two no greater than 2048")


def select_blocks(
    block_score: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    topk: int,
    block_size: int = 64,
    cu_seqlens_k: torch.Tensor | None = None,
    *,
    _allow_tle: bool = True,
) -> torch.Tensor:
    """Return ascending block IDs, preferring smaller IDs on ties and padding with -1."""
    cu_seqlens_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    _check_contiguous(block_score, cu_seqlens_q, cu_seqlens_k)
    max_blocks = block_score.shape[-1]
    _validate_selection(max_blocks, topk)
    max_seqlen_q = int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item())
    return _launch_topk(
        block_score, cu_seqlens_q, cu_seqlens_k, None, max_seqlen_q, max_blocks, block_size, topk, None
    )


def _launch_topk(score, cu_q, cu_k, cu_k1, max_q, max_blocks, block_size, topk, pooling):
    hkv, total_q, row_width = score.shape
    out = torch.empty((hkv, total_q, topk), dtype=torch.int32, device=score.device)
    grid = (max_q, hkv, cu_q.numel() - 1)
    streaming = total_q >= 1024 and topk <= 64
    limit = 128 if streaming else 1024
    block_b = max(64, topk, triton.next_power_of_2(min(max_blocks, limit)))
    num_warps = 1 if streaming else min(8, block_b // 32)
    _select_blocks_streaming_kernel[grid](
        score, out, cu_q, cu_k, cu_k1, total_q, row_width, max_blocks,
        pooling=pooling,
        block_size=block_size,
        topk=topk,
        block_b=block_b,
        num_warps=num_warps,
        num_stages=2,
    )
    return out


def _select_attention_blocks(
    q: torch.Tensor,
    k: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    config: flag_attn.InfLLMV2Config,
    softmax_scale: float | None,
) -> torch.Tensor:
    k1, cu_k1, max_k1 = _compress_k(k, cu_seqlens_k, config.k1_kernel_size, config.k1_stride, max_seqlen_k)
    k2, cu_k2, _ = _compress_k(k, cu_seqlens_k, config.k2_kernel_size, config.k2_stride, max_seqlen_k)
    # Single-token batches skip causal masking only during block scoring.
    token_score = _launch_stage1(
        q, k1, k2, cu_seqlens_q, cu_k1, cu_k2, cu_seqlens_k, max_seqlen_q, max_k1,
        config.k1_stride, config.k2_stride, softmax_scale, causal=max_seqlen_q > 1, selection=config,
    )
    pooling = (
        config.block_size // config.k1_stride, config.k1_kernel_size // config.k1_stride - 1,
        config.init_blocks, config.local_blocks,
    )
    return _launch_topk(
        token_score, cu_seqlens_q, cu_seqlens_k, cu_k1, max_seqlen_q,
        triton.cdiv(max_seqlen_k, config.block_size), config.block_size, config.topk, pooling,
    )


@triton.jit
def _attention_step(q, k_ptr, v_ptr, kv, mask, visible, scale, maximum, denom, acc):
    """Accumulate softmax in base 2. Backward expects the LSE in natural logs."""
    k = tl.load(k_ptr + kv, mask=mask, other=0.0)
    logits = tl.trans(tl.dot(k, tl.trans(q))) * (scale * 1.4426950408889634)
    if visible is not None:
        logits = tl.where(visible, logits, float("-inf"))
    new_max = tl.maximum(maximum, tl.max(logits, axis=1))
    alpha = tl.exp2(maximum - new_max)
    probs = tl.exp2(logits - new_max[:, None])
    v = tl.load(v_ptr + kv, mask=mask, other=0.0)
    acc = tl.trans(tl.dot(tl.trans(v), tl.trans(probs.to(v.dtype)), tl.trans(acc * alpha[:, None])))
    return new_max, denom * alpha + tl.sum(probs, axis=1), acc


@triton.jit
def _sparse_attention_gqa_kernel(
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
    block_size: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_d: tl.constexpr,
    store_lse: tl.constexpr,
    splits: tl.constexpr,
):
    q_local = tl.num_programs(0) - 1 - tl.program_id(0)
    hk = tl.program_id(1)
    batch = tl.program_id(2) // splits
    part = tl.program_id(2) % splits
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
    qv = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0)

    m_i = tl.full((block_m,), float("-inf"), tl.float32)
    l_i = tl.zeros((block_m,), tl.float32)
    acc = tl.zeros((block_m, block_d), tl.float32)
    causal_limit = k_len - q_len + q_local + 1
    rank_count = tl.minimum(topk, tl.cdiv(causal_limit, block_size))
    tiles: tl.constexpr = block_size // block_n
    per_split: tl.constexpr = topk // splits
    first = part * per_split
    last = tl.maximum(first, tl.minimum(rank_count, first + per_split))
    # With sorted, unique IDs, only the last block can cross the causal boundary.
    stop = tl.where((last == rank_count) & (last > first), last - 1, last)
    for tail in tl.static_range(2):
        begin = stop if tail else first
        end = last if tail else stop
        for tile in tl.range(begin * tiles, end * tiles):
            rank = tile // tiles
            block = tl.load(selected_ptr + (hk * total_q + q_index) * topk + rank)
            pos = block * block_size + (tile % tiles) * block_n + offs_n
            kv = ((k_start + pos[:, None]) * hkv + hk) * d + offs_d[None, :]
            if tail:
                mask = (pos[:, None] < causal_limit) & d_mask[None, :]
                visible = pos[None, :] < causal_limit
            else:
                mask = d_mask[None, :]
                visible = None
            m_i, l_i, acc = _attention_step(qv, k_ptr, v_ptr, kv, mask, visible, scale, m_i, l_i, acc)

    out_row = (part * total_q + q_index) * hq
    if splits > 1:
        # For large logits, FP32 can round m_i + log2(l_i) back to m_i.
        result = acc
        tl.store(lse_ptr + out_row + heads, m_i, mask=m_mask)
        tl.store(lse_ptr + splits * total_q * hq + out_row + heads, l_i, mask=m_mask)
    else:
        result = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
    tl.store(
        out_ptr + out_row * d + heads[:, None] * d + offs_d[None, :],
        result,
        mask=m_mask[:, None] & d_mask[None, :],
    )
    if store_lse:
        log_z = tl.where(l_i > 0.0, m_i * 0.6931471805599453 + tl.log(l_i), float("-inf"))
        tl.store(lse_ptr + out_row + heads, log_z, mask=m_mask)


@triton.jit
def _merge_splits(Parts, Norms, Out, rows, D: tl.constexpr, BD: tl.constexpr, SPLITS: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.arange(0, SPLITS) * rows + row
    d = tl.arange(0, BD)
    maxima = tl.load(Norms + idx)
    sums = tl.load(Norms + SPLITS * rows + idx)
    peak = tl.max(maxima, axis=0)
    weights = tl.where(sums > 0.0, tl.exp2(maxima - peak), 0.0)
    denom = tl.sum(sums * weights, axis=0)
    x = tl.load(Parts + idx[:, None] * D + d[None, :], d[None, :] < D, 0)
    acc = tl.sum(x * weights[:, None], axis=0)
    tl.store(Out + row * D + d, tl.where(denom > 0.0, acc / denom, 0.0), d < D)


@triton.jit
def _dense_attention_kernel(
    Q, K, V, Out, LSE, CuQ, CuK, scale,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr, STORE_LSE: tl.constexpr,
):
    head = tl.program_id(0) % HQ
    tile = (tl.num_programs(0) - 1 - tl.program_id(0)) // HQ
    batch = tl.program_id(1)
    qs, qe = tl.load(CuQ + batch), tl.load(CuQ + batch + 1)
    ks, ke = tl.load(CuK + batch), tl.load(CuK + batch + 1)
    if qs + tile * BM >= qe:
        return
    m = tile * BM + tl.arange(0, BM)
    n = tl.arange(0, BN)
    d = tl.arange(0, BD)
    qmask = (qs + m[:, None] < qe) & (d[None, :] < D)
    qo = ((qs + m[:, None]) * HQ + head) * D + d[None, :]
    q = tl.load(Q + qo, mask=qmask, other=0.0)
    hk = head // (HQ // HKV)
    prefix = (ke - ks) - (qe - qs)
    end = tl.minimum(ke - ks, prefix + (tile + 1) * BM)
    maximum = tl.full((BM,), float("-inf"), tl.float32)
    denom = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, BD), tl.float32)
    stop = tl.maximum(0, prefix + tile * BM) // BN * BN
    for tail in tl.static_range(2):
        begin = stop if tail else 0
        limit = end if tail else stop
        for start in tl.range(begin, limit, BN):
            pos = start + n
            kv = ((ks + pos[:, None]) * HKV + hk) * D + d[None, :]
            if tail:
                mask = (pos[:, None] < end) & (d[None, :] < D)
                visible = (pos[None, :] <= prefix + m[:, None]) & (pos[None, :] < end)
            else:
                mask = d[None, :] < D
                visible = None
            maximum, denom, acc = _attention_step(q, K, V, kv, mask, visible, scale, maximum, denom, acc)
    result = tl.where(denom[:, None] > 0, acc / denom[:, None], 0.0)
    tl.store(Out + qo, result, mask=qmask)
    if STORE_LSE:
        tl.store(LSE + (qs + m) * HQ + head, maximum * 0.6931471805599453 + tl.log(denom), mask=qs + m < qe)


def _forward(q, k, v, selected, cu_q, cu_k, max_q, block_size, scale, store_lse):
    total_q, hq, d = q.shape
    hkv = k.shape[1]
    batch = cu_q.numel() - 1
    out = torch.empty_like(q)
    lse = torch.empty((total_q, hq), dtype=torch.float32, device=q.device) if store_lse else out
    bd = max(16, triton.next_power_of_2(d))
    if selected is None:
        bm = 16 if max_q <= 16 else 32
        _dense_attention_kernel[(triton.cdiv(max_q, bm) * hq, batch)](
            q, k, v, out, lse, cu_q, cu_k, scale,
            HQ=hq, HKV=hkv, D=d, BM=bm, BN=32 if d > 64 else 64, BD=bd,
            STORE_LSE=store_lse, num_warps=bm // 16, num_stages=1,
        )
    else:
        # Wider KV tiles risk register spills on C550.
        block_n = min(block_size, 32)
        block_m = max(16, triton.next_power_of_2(hq // hkv))
        splits = 1
        programs = total_q * hkv
        topk = selected.shape[-1]
        if not store_lse and programs <= 256 and topk >= 16:
            target = 64 if programs <= 4 else (16 if programs <= 32 else 8)
            splits = min(topk, target)
        parts, norms = out, lse
        if splits > 1:
            parts = torch.empty((splits, total_q, hq, d), device=q.device, dtype=torch.float32)
            norms = torch.empty((2, splits, total_q, hq), device=q.device, dtype=torch.float32)
        _sparse_attention_gqa_kernel[(max_q, hkv, batch * splits)](
            q, k, v, selected, parts, norms, cu_q, cu_k,
            hq=hq, hkv=hkv, group=hq // hkv, d=d, total_q=total_q, scale=scale,
            topk=topk, block_size=block_size,
            block_m=block_m, block_n=block_n, block_d=bd, store_lse=store_lse, splits=splits,
            num_warps=min(4, block_m // 16), num_stages=1, pipeline="cpasync",
        )
        if splits > 1:
            rows = total_q * hq
            _merge_splits[(rows,)](parts, norms, out, rows, D=d, BD=bd, SPLITS=splits, num_warps=1)
    return out, lse


class _AttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, selected, cu_q, cu_k, max_q, block_size, scale, max_k):
        out, lse = _forward(q, k, v, selected, cu_q, cu_k, max_q, block_size, scale, True)
        ctx.save_for_backward(q, k, v, selected, out, lse, cu_q, cu_k)
        ctx.max_q, ctx.max_k = max_q, max_k
        ctx.block_size, ctx.scale = block_size, scale
        return out

    @staticmethod
    def backward(ctx, dout):
        from .backward import attention_backward

        q, k, v, selected, out, lse, cu_q, cu_k = ctx.saved_tensors
        dq, dk, dv = attention_backward(
            q, k, v, out, dout.contiguous(), lse, selected, cu_q, cu_k,
            ctx.max_q, ctx.max_k, ctx.block_size, ctx.scale,
        )
        return dq, dk, dv, None, None, None, None, None, None, None


def attention(q, k, v, cu_q, cu_k, max_q, max_k, config: flag_attn.InfLLMV2Config, softmax_scale):
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    selected = None
    block_size = 64
    if max_k >= config.dense_len:
        if min(config.k1_kernel_size, config.k1_stride, config.k2_kernel_size, config.k2_stride) <= 0:
            raise ValueError("compression kernel sizes and strides must be positive")
        if config.block_size <= 0:
            raise ValueError("block_size must be positive")
        max_blocks = triton.cdiv(max_k, config.block_size)
        _validate_selection(max_blocks, config.topk)
        if max_blocks > config.topk:
            block_size = config.block_size
            if block_size < 16 or block_size & (block_size - 1):
                raise ValueError("sparse block_size must be a power of two of at least 16")
            with torch.no_grad():
                selected = _select_attention_blocks(q, k, cu_q, cu_k, max_q, max_k, config, scale)
    args = (q, k, v, selected, cu_q, cu_k, max_q, block_size, scale)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        return _AttentionFunction.apply(*args, max_k)
    return _forward(*args, store_lse=False)[0]
