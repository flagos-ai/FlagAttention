# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

from __future__ import annotations

import torch


def _use_short_sparse(q, k, v, cu_k, max_q, max_k, config):
    return (
        q.ndim == k.ndim == v.ndim == 3
        and q.device.type == "cuda"
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.shape[-1] in (64, 128)
        and k.shape[1] > 0 and q.shape[1] == 16 * k.shape[1]
        and 0 < max_q <= 128 and max(config.dense_len, 8192) <= max_k <= 65536
        and 2 <= cu_k.numel() <= 17
        and (config.k1_kernel_size, config.k1_stride, config.k2_kernel_size, config.k2_stride)
        == (32, 16, 128, 64)
        and config.block_size == config.topk == 64
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)))
        and torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0] == "gfx936"
    )


def _short_sparse(q, k, v, cu_q, cu_k, max_q, max_k, config, scale, *, decode=False):
    from flag_attn.infllmv2.forward import pool_scores
    from flag_attn.infllmv2.operator import _validate_packed_inputs

    from .forward import (
        _compress_k_with_bounds,
        _short_select_blocks,
        _short_stage1,
        _split_decode_attention,
        sparse_attention,
    )

    config.validate()
    _validate_packed_inputs(q, k, v, cu_q, cu_k, max_q, max_k)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    cu_q, cu_k = cu_q.contiguous(), cu_k.contiguous()
    with torch.no_grad():
        k1, cu_k1, max_k1 = _compress_k_with_bounds(
            k, cu_k, config.k1_kernel_size, config.k1_stride, max_k,
            decode_cu_q=cu_q if decode else None,
        )
        k2, cu_k2, _ = _compress_k_with_bounds(k, cu_k, config.k2_kernel_size, config.k2_stride, max_k)
        token_score = _short_stage1(
            q, k1, k2, cu_q, cu_k1, cu_k2, cu_k, max_q, max_k1, scale,
            k1_stride=config.k1_stride, k2_stride=config.k2_stride,
            causal=config.causal and max_q > 1,
        )
        block_score = pool_scores(
            token_score, cu_q, cu_k1, max_q, config.k1_kernel_size,
            config.k1_stride, config.block_size, config.init_blocks,
            config.local_blocks, cu_k, max_k, _valid_only=True,
        )
        selected = _short_select_blocks(
            block_score, cu_q, cu_k, max_q, block_size=config.block_size, topk=config.topk,
        )
    if decode:
        return _split_decode_attention(q, k, v, selected, cu_k, scale, block_size=config.block_size)
    return sparse_attention(
        q, k, v, selected, cu_q, cu_k, max_q, config.block_size, scale, config.causal,
        _short_prefill=max_q == 128,
    )


def infllmv2_attention(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                       *, config=None, softmax_scale=None):
    # The public facade resolves decode during import.
    from flag_attn.infllmv2.operator import InfLLMV2Config, infllmv2_attention as portable_prefill

    config = config or InfLLMV2Config()
    if _use_short_sparse(q, k, v, cu_seqlens_k, max_seqlen_q, max_seqlen_k, config):
        return _short_sparse(q, k, v, cu_seqlens_q, cu_seqlens_k,
                             max_seqlen_q, max_seqlen_k, config, softmax_scale)
    return portable_prefill(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                            config=config, softmax_scale=softmax_scale)


def infllmv2_decode(q, k_cache, v_cache, cu_seqlens_k, max_seqlen_k, *, config=None, softmax_scale=None):
    from flag_attn.infllmv2.operator import InfLLMV2Config, infllmv2_decode as portable_decode

    config = config or InfLLMV2Config()
    if (_use_short_sparse(q, k_cache, v_cache, cu_seqlens_k, 1, max_seqlen_k, config)
            and q.shape[0] == cu_seqlens_k.numel() - 1):
        cu_q = torch.empty((q.shape[0] + 1,), dtype=torch.int32, device=q.device)
        return _short_sparse(q, k_cache, v_cache, cu_q, cu_seqlens_k, 1, max_seqlen_k,
                             config, softmax_scale, decode=True)
    return portable_decode(q, k_cache, v_cache, cu_seqlens_k, max_seqlen_k,
                           config=config, softmax_scale=softmax_scale)


def _dense_packed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    softmax_scale: float | None,
) -> torch.Tensor:
    """Dense causal attention over packed query and KV sequences."""
    total_q, hq, head_dim = q.shape
    hkv = k.shape[1]
    if (
        q.device.type == "cuda"
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and head_dim in (64, 128)
        and hkv > 0
        and hq == 16 * hkv
        and 128 <= total_q <= 2048
        and k.shape[0] == total_q
        and cu_seqlens_q.numel() == cu_seqlens_k.numel() == 2
        and softmax_scale is None
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)))
        and torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0] == "gfx936"
    ):
        from flag_attn.runtime.backend._hygon.FLA.moba.attention import _triton_varlen_forward

        # For one packed sequence, tensor lengths give both launch bounds.
        out, _ = _triton_varlen_forward(
            q, k, v, cu_seqlens_q, cu_seqlens_k, total_q, total_q, head_dim**-0.5, True
        )
        return out

    max_q = int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item())
    max_k = int((cu_seqlens_k[1:] - cu_seqlens_k[:-1]).max().item())
    block_size = 64
    blocks = (max_k + block_size - 1) // block_size
    selected = torch.arange(blocks, device=q.device, dtype=torch.int32)
    selected = selected.view(1, 1, blocks).expand(k.shape[1], q.shape[0], blocks).contiguous()
    from .forward import sparse_attention

    return sparse_attention(
        q, k, v, selected, cu_seqlens_q, cu_seqlens_k, max_q,
        block_size, softmax_scale, True,
    )
