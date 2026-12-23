# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""Hopper BF16 inference using standard Triton, independent of optional TLE."""

import torch
import triton
import triton.language as tl

from flag_attn.flash import _fwd_kernel
from flag_attn.infllmv2 import forward as generic


def dense_single(q, k, v, softmax_scale):
    """Launch the existing FlashAttention forward kernel on a single packed sequence."""
    m, heads, dim = q.shape
    n, kv_heads, _ = k.shape
    scale = dim**-0.5 if softmax_scale is None else softmax_scale
    # A single sequence needs no cu_seqlens readback, slicing or concatenation.
    q = q.transpose(0, 1).unsqueeze(0)
    k = k.transpose(0, 1).unsqueeze(0)
    v = v.transpose(0, 1).unsqueeze(0)
    out = torch.empty_like(q)
    lse = torch.empty((1, heads, m), device=q.device, dtype=torch.float32)
    block = 64
    with torch.cuda.device(q.device):
        _fwd_kernel[((m + block - 1) // block, heads, 1)](
            q, k, v, scale, 0.0, 0, 0, lse, out,
            *q.stride(), *k.stride(), *v.stride(), *out.stride(),
            1, heads, m, n, n - m, heads // kv_heads,
            BLOCK_M=block, BLOCK_N=block, BLOCK_DMODEL=dim,
            IS_CAUSAL=True, IS_DROPOUT=False, LARGER_M=False,
            DIVISIBLE_M=m % block == 0, DIVISIBLE_N=n % block == 0,
            num_warps=4, num_stages=3,
        )
    return out.squeeze(0).transpose(0, 1)


@triton.jit
def _decode_offsets_kernel(
    cu_k, cu_q, cu_k1, cu_k2, batch, max_k,
    stride1: tl.constexpr, stride2: tl.constexpr, block: tl.constexpr,
):
    # Include the leading zero in each scan. Both windows span two strides.
    i = tl.arange(0, block)
    end = tl.load(cu_k + i, mask=i <= batch, other=0)
    start = tl.load(cu_k + i - 1, mask=(i > 0) & (i <= batch), other=0)
    length = tl.minimum(end - start, max_k)
    count1 = tl.maximum(length // stride1 - 1, 0)
    count2 = tl.maximum(length // stride2 - 1, 0)
    tl.store(cu_q + i, i, mask=i <= batch)
    tl.store(cu_k1 + i, tl.cumsum(count1, axis=0), mask=i <= batch)
    tl.store(cu_k2 + i, tl.cumsum(count2, axis=0), mask=i <= batch)


def _compress_decode(k, cu_k, cu_out, max_k, window, stride):
    batch = cu_k.numel() - 1
    total, hkv, dim = k.shape
    # Both windows span two strides. A sequence of length L contributes
    # max(0, L // stride - 1) windows, bounded by the declared KV limit.
    max_chunks = max_k // stride - 1
    # Bound storage by packed tokens even for highly skewed sequence lengths.
    out = k.new_empty((total // stride, hkv, dim))
    generic._compress_k_kernel[(max_chunks, hkv, batch)](
        k, out, cu_k, cu_out, hkv=hkv, d=dim, kernel_size=window, stride=stride,
        block_window=window, block_d=dim, num_warps=4,
    )
    return out, max_chunks


def decode_blocks(q, k, offsets, cu_k, max_k, config, softmax_scale):
    """Use the known Q length and KV bound for launches; kernels read actual lengths on device."""
    batch, hq, dim = q.shape
    hkv = k.shape[1]
    cu_q, cu_k1, cu_k2 = offsets
    _decode_offsets_kernel[(1,)](
        cu_k, cu_q, cu_k1, cu_k2, batch, max_k, config.k1_stride, config.k2_stride,
        block=triton.next_power_of_2(batch + 1), num_warps=1 if batch < 32 else 4,
    )
    k1, max_k1 = _compress_decode(k, cu_k, cu_k1, max_k, config.k1_kernel_size, config.k1_stride)
    k2, _ = _compress_decode(k, cu_k, cu_k2, max_k, config.k2_kernel_size, config.k2_stride)
    scale = dim**-0.5 if softmax_scale is None else softmax_scale
    grid = (1, hkv, batch)
    # Pooling only reads valid fine positions written by Stage 1.
    scores = q.new_empty((hkv, batch, max_k1))
    # Same short-query configuration as generic.stage1. Each query sees its entire KV history.
    generic._stage1_kernel.fn[grid](
        q, k1, k2, scores, cu_q, cu_k1, cu_k2, cu_k,
        hq=hq, hkv=hkv, group=hq // hkv, d=dim, total_q=batch, max_k1=max_k1,
        scale=scale, k1_stride=config.k1_stride, k2_stride=config.k2_stride,
        causal=False, tune_key=1, block_q=1, block_g=16, block_d=dim,
        block_n=128, num_warps=4, num_stages=2,
    )
    pooled = generic.pool_scores(
        scores, cu_q, cu_k1, 1, config.k1_kernel_size, config.k1_stride,
        config.block_size, config.init_blocks, config.local_blocks, cu_k, max_k,
        _valid_only=True,
    )
    max_blocks = pooled.shape[-1]
    block_b = max(64, triton.next_power_of_2(min(max_blocks, 1024)))
    selected = torch.empty((hkv, batch, config.topk), device=q.device, dtype=torch.int32)
    generic._select_blocks_streaming_kernel[grid](
        pooled, selected, cu_q, cu_k, batch, max_blocks, hkv=hkv,
        block_size=config.block_size, topk=config.topk, block_b=block_b,
        num_warps=2 if block_b <= 64 else (4 if block_b <= 128 else 8), num_stages=2,
    )
    return selected
