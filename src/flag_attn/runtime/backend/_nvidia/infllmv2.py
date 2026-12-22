# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""NVIDIA policy for InfLLM-V2; unsupported shapes use standard Triton."""

from functools import lru_cache
import os

import torch

from flag_attn.infllmv2 import forward as generic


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


def _hopper_backend(tensor, allow_tle=True):
    if (
        allow_tle and not _force_generic() and tensor.is_cuda
        and torch.cuda.get_device_capability(tensor.device) == (9, 0)
    ):
        return _hopper_kernels()
    return None


def stage1(
    q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, max_seqlen_q,
    k1_stride=16, k2_stride=64, softmax_scale=None, causal=True, cu_seqlens_k=None,
    *, _allow_tle=True,
):
    return (_hopper_backend(q, _allow_tle) or generic).stage1(
        q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, max_seqlen_q,
        k1_stride, k2_stride, softmax_scale, causal, cu_seqlens_k,
    )


def select_blocks(
    block_score, cu_seqlens_q, topk, block_size=64, cu_seqlens_k=None,
    *, _allow_tle=True,
):
    backend = _hopper_backend(block_score, _allow_tle) or generic
    return backend.select_blocks(block_score, cu_seqlens_q, topk, block_size, cu_seqlens_k)


def sparse_attention(
    q, k, v, selected_blocks, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
    block_size=64, softmax_scale=None, causal=True, *, _allow_tle=True,
):
    return (_hopper_backend(q, _allow_tle) or generic).sparse_attention(
        q, k, v, selected_blocks, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
        block_size, softmax_scale, causal,
    )


def _dense_packed(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale):
    if _force_generic():
        from flag_attn.infllmv2.operator import _dense_packed as portable

        return portable(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale)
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


def _attention_backend(q, k, v, cu_seqlens_k, max_seqlen_k, config):
    from flag_attn.infllmv2 import operator

    config = config or operator.InfLLMV2Config()
    batch = cu_seqlens_k.numel() - 1
    # Keep unsupported dense inputs on the original packed attention path.
    if q.ndim == 3 and max_seqlen_k < config.dense_len and (
        q.dtype not in (torch.float16, torch.bfloat16) or q.shape[-1] not in (64, 128)
        or (torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)))
        or max(q.numel(), k.numel()) > 2**31 - 1
    ):
        return operator, config
    # The fused compression scan handles one tile of up to 1024 sequences.
    if 0 < batch <= 1024:
        return _hopper_backend(q) or operator, config
    return operator, config


def infllmv2_attention(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *, config=None, softmax_scale=None,
):
    backend, config = _attention_backend(q, k, v, cu_seqlens_k, max_seqlen_k, config)
    return backend.infllmv2_attention(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        config=config, softmax_scale=softmax_scale,
    )


def infllmv2_decode(q, k_cache, v_cache, cu_seqlens_k, max_seqlen_k, *, config=None, softmax_scale=None):
    backend, config = _attention_backend(q, k_cache, v_cache, cu_seqlens_k, max_seqlen_k, config)
    return backend.infllmv2_decode(
        q, k_cache, v_cache, cu_seqlens_k, max_seqlen_k, config=config, softmax_scale=softmax_scale,
    )
