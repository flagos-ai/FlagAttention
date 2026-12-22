# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""NVIDIA policy for InfLLM-V2; unsupported shapes use standard Triton."""

from functools import lru_cache
import os

import torch


def _force_generic():
    return os.getenv("FLAG_ATTN_FORCE_GENERIC", "0").lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def _hopper_kernels():
    # Stock Triton and older TLE installations retain the complete fallback.
    try:
        import triton.experimental.tle.language as tle
        from triton.tools.tensor_descriptor import TensorDescriptor  # noqa: F401
    except (ImportError, AttributeError):
        return None
    gpu = getattr(tle, "gpu", None)
    if not all(hasattr(gpu, name) for name in (
        "alloc", "local_ptr", "alloc_barriers", "barrier_wait", "barrier_arrive",
        "copy", "wgmma", "wgmma_wait", "smem", "READY",
    )):
        return None
    from .hopper.infllmv2 import forward

    return forward


def _use_hopper(tensor):
    return (
        not _force_generic()
        and tensor.is_cuda
        and torch.cuda.get_device_capability(tensor.device) == (9, 0)
        and _hopper_kernels() is not None
    )


def stage1(
    q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, max_seqlen_q,
    k1_stride=16, k2_stride=64, softmax_scale=None, causal=True, cu_seqlens_k=None,
    *, _allow_tle=True,
):
    # Import lazily: the public infllmv2 package resolves decode during its initialization.
    from flag_attn.infllmv2 import forward as generic

    implementation = generic.stage1
    # H100 only amortizes the double-buffered TMA/WGMMA setup at long prefill.
    if (
        _allow_tle and max_seqlen_q >= 65536
        and q.dtype == k1.dtype == k2.dtype == torch.bfloat16
        and q.shape[1] == 16 * k1.shape[1] and q.shape[2] in (64, 128)
        # Empty compressed K2 cannot be described by a CUDA TensorMap.
        and k1.shape[0] > 0 and k2.shape[0] > 0 and _use_hopper(q)
    ):
        implementation = _hopper_kernels().stage1_tle_hopper
    return implementation(
        q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, max_seqlen_q,
        k1_stride, k2_stride, softmax_scale, causal, cu_seqlens_k,
    )


def select_blocks(
    block_score, cu_seqlens_q, topk, block_size=64, cu_seqlens_k=None,
    *, _allow_tle=True,
):
    from flag_attn.infllmv2 import forward as generic

    if topk <= 0 or topk > 2048 or topk & (topk - 1):
        raise ValueError("TopK must be a power of two no greater than 2048")
    implementation = generic.select_blocks
    if (
        _allow_tle and block_score.shape[1] >= 1024
        and 256 < block_score.shape[-1] <= 4096 and topk <= 64
        and block_score.dtype == torch.bfloat16 and _use_hopper(block_score)
        and int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item()) >= 1024
    ):
        implementation = _hopper_kernels().select_blocks_tle_radix
    return implementation(block_score, cu_seqlens_q, topk, block_size, cu_seqlens_k)


def sparse_attention(
    q, k, v, selected_blocks, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
    block_size=64, softmax_scale=None, causal=True, *, _allow_tle=True,
):
    from flag_attn.infllmv2 import forward as generic

    implementation = generic.sparse_attention
    if (
        _allow_tle and (not torch.is_grad_enabled() or not any(t.requires_grad for t in (q, k, v)))
        and max_seqlen_q >= 1024 and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.shape[1] == 16 * k.shape[1] and q.shape[2] == 128 and block_size == 64
        and _use_hopper(q)
    ):
        implementation = _hopper_kernels().sparse_attention_tle_hopper
    return implementation(
        q, k, v, selected_blocks, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
        block_size, softmax_scale, causal,
    )


def _hopper_inference(q, k, v):
    return (
        q.is_cuda and q.dtype == torch.bfloat16 and q.shape[-1] in (64, 128)
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)))
        and torch.cuda.get_device_capability(q.device) == (9, 0)
    )


def _dense_single(q, k, v, softmax_scale):
    """Launch the existing FlashAttention forward kernel on a single packed sequence."""
    from flag_attn.flash import _fwd_kernel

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


def _dense_packed(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale):
    if _force_generic():
        from flag_attn.infllmv2.operator import _dense_packed as portable

        return portable(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale)
    if cu_seqlens_q.numel() == 2 and 64 <= q.shape[0] <= k.shape[0] and _hopper_inference(q, k, v):
        return _dense_single(q, k, v, softmax_scale)

    from flag_attn.flash import attention as flash_attention

    chunks = []
    q_cu = cu_seqlens_q.detach().cpu().tolist()
    k_cu = cu_seqlens_k.detach().cpu().tolist()
    for qs, qe, ks, ke in zip(q_cu[:-1], q_cu[1:], k_cu[:-1], k_cu[1:]):
        q_seq = q[qs:qe].transpose(0, 1).unsqueeze(0)
        k_seq = k[ks:ke].transpose(0, 1).unsqueeze(0)
        v_seq = v[ks:ke].transpose(0, 1).unsqueeze(0)
        out = flash_attention(q_seq, k_seq, v_seq, causal=True, sm_scale=softmax_scale)
        chunks.append(out.squeeze(0).transpose(0, 1))
    return torch.cat(chunks, dim=0)


def _compress_decode(k, cu_k, lengths, max_k, window, stride):
    from flag_attn.infllmv2 import forward as generic

    batch = cu_k.numel() - 1
    total, hkv, dim = k.shape
    # Both windows span two strides. A sequence of length L contributes
    # max(0, L // stride - 1) windows, bounded by the declared KV limit.
    max_chunks = max_k // stride - 1
    counts = (lengths // stride).sub_(1).clamp_(0, max_chunks)
    cu_out = torch.zeros_like(cu_k)
    torch.cumsum(counts, dim=0, dtype=torch.int32, out=cu_out[1:])
    # Bound storage by packed tokens even for highly skewed sequence lengths.
    out = k.new_empty((total // stride, hkv, dim))
    generic._compress_k_kernel[(max_chunks, hkv, batch)](
        k, out, cu_k, cu_out, hkv=hkv, d=dim, kernel_size=window, stride=stride,
        block_window=window, block_d=dim, num_warps=4,
    )
    return out, cu_out, max_chunks


def _decode_blocks(q, k, cu_q, cu_k, max_k, config, softmax_scale):
    """Use the known Q length and KV bound for launches; kernels read actual lengths on device."""
    import triton
    from flag_attn.infllmv2 import forward as generic

    batch, hq, dim = q.shape
    hkv = k.shape[1]
    lengths = cu_k[1:] - cu_k[:-1]
    k1, cu_k1, max_k1 = _compress_decode(k, cu_k, lengths, max_k, config.k1_kernel_size, config.k1_stride)
    k2, cu_k2, _ = _compress_decode(k, cu_k, lengths, max_k, config.k2_kernel_size, config.k2_stride)
    scale = dim**-0.5 if softmax_scale is None else softmax_scale
    grid = (1, hkv, batch)
    scores = q.new_zeros((hkv, batch, max_k1))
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


def infllmv2_decode(
    q, k_cache, v_cache, cu_seqlens_k, max_seqlen_k, *, config=None, softmax_scale=None,
):
    """Single-token Hopper inference with device-resident packed lengths."""
    from flag_attn.infllmv2 import operator

    config = config or operator.InfLLMV2Config()
    use_fast_path = (
        not _force_generic()
        and q.ndim == k_cache.ndim == 3 and cu_seqlens_k.ndim == 1
        and 0 < q.shape[0] == cu_seqlens_k.numel() - 1
        and max_seqlen_k >= config.dense_len
        and 128 <= max_seqlen_k <= 4096 * 64
        and q.shape[1] == 16 * k_cache.shape[1]
        and (config.k1_kernel_size, config.k1_stride) == (32, 16)
        and (config.k2_kernel_size, config.k2_stride) == (128, 64)
        and config.block_size == 64 and config.topk == 64
        and _hopper_inference(q, k_cache, v_cache)
    )
    if not use_fast_path:
        return operator.infllmv2_decode(
            q, k_cache, v_cache, cu_seqlens_k, max_seqlen_k, config=config, softmax_scale=softmax_scale,
        )

    config.validate()
    cu_q = torch.arange(q.shape[0] + 1, dtype=torch.int32, device=q.device)
    operator._validate_packed_inputs(q, k_cache, v_cache, cu_q, cu_seqlens_k, 1, max_seqlen_k)
    q, k, v = q.contiguous(), k_cache.contiguous(), v_cache.contiguous()
    cu_k = cu_seqlens_k.contiguous()
    with torch.cuda.device(q.device):
        selected = _decode_blocks(q, k, cu_q, cu_k, max_seqlen_k, config, softmax_scale)
        return sparse_attention(q, k, v, selected, cu_q, cu_k, 1, config.block_size, softmax_scale, config.causal)
