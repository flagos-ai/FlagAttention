# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""NVIDIA policy for InfLLM-V2; unsupported shapes use standard Triton."""

from functools import lru_cache
import os

import torch

from flag_attn.flash import attention as flash_attention


def _force_generic():
    return os.getenv("FLAG_ATTN_FORCE_GENERIC", "0").lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def _hopper_kernels():
    # Stock Triton and older TLE installations retain the complete fallback.
    try:
        import triton.experimental.tle.language as tle
        from triton.tools import tensor_descriptor
    except ImportError as exc:
        if exc.name not in {
            "triton.experimental", "triton.experimental.tle", "triton.experimental.tle.language",
            "triton.tools", "triton.tools.tensor_descriptor",
        }:
            raise
        return None
    if not hasattr(tensor_descriptor, "TensorDescriptor"):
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


def _generic_forward():
    # The public package resolves this module while initializing infllmv2_decode.
    from flag_attn.infllmv2 import forward

    return forward


def stage1(
    q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, max_seqlen_q,
    k1_stride=16, k2_stride=64, softmax_scale=None, causal=True, cu_seqlens_k=None,
    *, _allow_tle=True,
):
    implementation = _generic_forward().stage1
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
    if topk <= 0 or topk > 2048 or topk & (topk - 1):
        raise ValueError("TopK must be a power of two no greater than 2048")
    if block_score.shape[-1] > 4096:
        raise NotImplementedError("TopK currently supports at most 4096 KV blocks")
    if (
        _allow_tle and block_score.shape[1] >= 1024
        and block_score.shape[-1] > 256 and topk <= 64
        and block_score.dtype == torch.bfloat16 and _use_hopper(block_score)
    ):
        hopper = _hopper_kernels()
        max_q = hopper.max_packed_length(cu_seqlens_q, block_score.shape[1])
        if max_q >= 1024:
            return hopper.select_blocks_tle_radix(
                block_score, cu_seqlens_q, topk, block_size, cu_seqlens_k, max_q=max_q,
            )
    return _generic_forward().select_blocks(block_score, cu_seqlens_q, topk, block_size, cu_seqlens_k)


def sparse_attention(
    q, k, v, selected_blocks, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
    block_size=64, softmax_scale=None, causal=True, *, _allow_tle=True,
):
    implementation = _generic_forward().sparse_attention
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


def _dense_packed(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale):
    # Flash masks logits before scaling, so nonpositive scales invalidate masked entries.
    if _force_generic() or (softmax_scale is not None and softmax_scale <= 0):
        from flag_attn.infllmv2.operator import _dense_packed as portable

        return portable(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale)
    # Require at least one full query tile for single sequences. Keep the split-KV heuristic for short Q.
    if cu_seqlens_q.numel() == 2 and 64 <= q.shape[0] <= k.shape[0] and _hopper_inference(q, k, v):
        from .hopper.infllmv2.inference import dense_single

        return dense_single(q, k, v, softmax_scale)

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
        # K2 needs a full window and the selector accepts at most 4096 blocks.
        and config.k2_kernel_size <= max_seqlen_k <= 4096 * config.block_size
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

    from .hopper.infllmv2.inference import decode_blocks

    config.validate()
    offsets = torch.empty((3, q.shape[0] + 1), dtype=torch.int32, device=q.device).unbind()
    cu_q = offsets[0]
    operator._validate_packed_inputs(q, k_cache, v_cache, cu_q, cu_seqlens_k, 1, max_seqlen_k)
    q, k, v = q.contiguous(), k_cache.contiguous(), v_cache.contiguous()
    cu_k = cu_seqlens_k.contiguous()
    with torch.cuda.device(q.device):
        selected = decode_blocks(q, k, offsets, cu_k, max_seqlen_k, config, softmax_scale)
        return sparse_attention(q, k, v, selected, cu_q, cu_k, 1, config.block_size, softmax_scale, config.causal)
