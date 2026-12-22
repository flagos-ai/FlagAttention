# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""NVIDIA policy for InfLLM-V2; unsupported shapes use standard Triton."""

from functools import lru_cache
import os

import torch
import triton
import triton.language as tl

from flag_attn.runtime import torch_device_fn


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


@triton.jit
def _max_sequence_length_kernel(cu, result, batch, tile: tl.constexpr):
    longest = tl.full((), 0, cu.dtype.element_ty)
    for start in range(0, batch, tile):
        i = start + tl.arange(0, tile)
        left = tl.load(cu + i, i < batch, 0)
        right = tl.load(cu + i + 1, i < batch, 0)
        longest = tl.maximum(longest, tl.max(right - left, 0))
    tl.store(result, longest)


def _max_sequence_length(cu):
    """Reduce actual packed lengths, including batches larger than one tile."""
    batch = cu.numel() - 1
    if batch < 1:
        raise ValueError("expected at least one sequence")
    with torch_device_fn.device(cu.device):
        longest = cu.new_empty(())
        tile = min(1024, triton.next_power_of_2(batch))
        _max_sequence_length_kernel[(1,)](cu, longest, batch, tile)
        return int(longest.item())


@triton.jit
def _decode_offsets_kernel(cu_q, size, tile: tl.constexpr):
    i = tl.program_id(0) * tile + tl.arange(0, tile)
    tl.store(cu_q + i, i, i < size)


def _stage1_triton(
    q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, max_seqlen_q,
    k1_stride, k2_stride, softmax_scale, causal, cu_seqlens_k, *, max_k1=None,
):
    from flag_attn.infllmv2 import forward as generic

    if max_k1 is None:
        cu_seqlens_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
        generic._check_contiguous(q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, cu_seqlens_k)
        if q.shape[1] % k1.shape[1]:
            raise ValueError("number of query heads must be divisible by KV heads")
        max_k1 = _max_sequence_length(cu_seqlens_k1)

    total_q, hq, dim = q.shape
    hkv = k1.shape[1]
    group = hq // hkv
    out = q.new_zeros((hkv, total_q, max_k1))
    if max_k1 == 0:
        return out
    batch = cu_seqlens_q.numel() - 1
    kernel = generic._stage1_kernel
    options = {}
    if max_seqlen_q < 1024:
        # Match the generic single-query tile for decode and short chunks.
        kernel = kernel.fn
        options = dict(block_q=1, block_n=128, num_warps=4, num_stages=2)

    def grid(meta):
        return (triton.cdiv(max_seqlen_q, meta["block_q"]), hkv, batch)

    kernel[grid](
        q, k1, k2, out, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, cu_seqlens_k,
        hq=hq, hkv=hkv, group=group, d=dim, total_q=total_q, max_k1=max_k1,
        scale=dim**-0.5 if softmax_scale is None else softmax_scale,
        k1_stride=k1_stride, k2_stride=k2_stride, causal=causal,
        tune_key=triton.next_power_of_2(max_seqlen_q),
        block_g=max(16, triton.next_power_of_2(group)), block_d=triton.next_power_of_2(dim),
        **options,
    )
    return out


def _select_blocks_triton(block_score, cu_q, topk, block_size, cu_k, *, max_q=None):
    """Use the portable streaming kernel with NVIDIA-computed sequence lengths."""
    from flag_attn.infllmv2 import forward as generic

    cu_k = cu_q if cu_k is None else cu_k
    generic._check_contiguous(block_score, cu_q, cu_k)
    hkv, total_q, max_blocks = block_score.shape
    if max_blocks > 4096:
        raise ValueError("TopK currently supports at most 4096 KV blocks")
    if topk <= 0 or topk > 2048 or topk & (topk - 1):
        raise ValueError("TopK must be a power of two no greater than 2048")
    out = torch.full((hkv, total_q, topk), -1, dtype=torch.int32, device=block_score.device)
    if max_blocks == 0:
        return out
    if max_q is None:
        max_q = _max_sequence_length(cu_q)
    block_b = max(64, topk, triton.next_power_of_2(min(max_blocks, 1024)))
    num_warps = 2 if block_b <= 64 else (4 if block_b <= 128 else 8)
    generic._select_blocks_streaming_kernel[(max_q, hkv, cu_q.numel() - 1)](
        block_score, out, cu_q, cu_k, total_q, max_blocks,
        hkv=hkv, block_size=block_size, topk=topk, block_b=block_b,
        num_warps=num_warps, num_stages=2,
    )
    return out


def stage1(
    q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, max_seqlen_q,
    k1_stride=16, k2_stride=64, softmax_scale=None, causal=True, cu_seqlens_k=None,
    *, _allow_tle=True,
):
    backend = _hopper_backend(q, _allow_tle)
    implementation = backend.stage1 if backend is not None else _stage1_triton
    return implementation(
        q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, max_seqlen_q,
        k1_stride, k2_stride, softmax_scale, causal, cu_seqlens_k,
    )


def select_blocks(
    block_score, cu_seqlens_q, topk, block_size=64, cu_seqlens_k=None,
    *, _allow_tle=True,
):
    backend = _hopper_backend(block_score, _allow_tle)
    implementation = backend.select_blocks if backend is not None else _select_blocks_triton
    return implementation(block_score, cu_seqlens_q, topk, block_size, cu_seqlens_k)


def sparse_attention(
    q, k, v, selected_blocks, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
    block_size=64, softmax_scale=None, causal=True, *, _allow_tle=True,
):
    from flag_attn.infllmv2 import forward as generic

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
    from flag_attn.infllmv2 import operator

    batch = cu_seqlens_k.numel() - 1
    if q.ndim != 3 or q.shape[0] != batch:
        raise ValueError("decode q must have [batch, Hq, D] layout")
    cu_q = torch.empty(batch + 1, dtype=torch.int32, device=q.device)
    fuse_offsets = backend is not operator and max_seqlen_k >= config.dense_len
    if not fuse_offsets:
        # Dense and portable paths have no Hopper K1 scan to fill these offsets.
        with torch_device_fn.device(q.device):
            _decode_offsets_kernel[(triton.cdiv(batch + 1, 256),)](cu_q, batch + 1, 256)
    kwargs = {"_decode": True} if fuse_offsets else {}
    return backend.infllmv2_attention(
        q, k_cache, v_cache, cu_q, cu_seqlens_k, 1, max_seqlen_k,
        config=config, softmax_scale=softmax_scale, **kwargs,
    )
