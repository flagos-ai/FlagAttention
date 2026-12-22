# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

from __future__ import annotations

import torch

import flag_attn

from .forward import attention


def infllmv2_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    config: flag_attn.InfLLMV2Config | None = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Causal prefill aligns each Q sequence to the end of its KV sequence."""
    from flag_attn.infllmv2.operator import InfLLMV2Config, _validate_packed_inputs

    config = config or InfLLMV2Config()
    config.validate()
    _validate_packed_inputs(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
    if not q.is_cuda:
        raise ValueError("InfLLM-V2 Triton kernels require accelerator tensors")
    return attention(
        q.contiguous(), k.contiguous(), v.contiguous(), cu_seqlens_q.contiguous(), cu_seqlens_k.contiguous(),
        max_seqlen_q, max_seqlen_k, config, softmax_scale,
    )


def infllmv2_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_k: int,
    *,
    config: flag_attn.InfLLMV2Config | None = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Each KV cache must already include the current token."""
    batch = cu_seqlens_k.numel() - 1
    if q.ndim != 3 or q.shape[0] != batch:
        raise ValueError("decode q must have [batch, Hq, D] layout")
    cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=q.device)
    return infllmv2_attention(
        q, k_cache, v_cache, cu_seqlens_q, cu_seqlens_k, 1, max_seqlen_k,
        config=config, softmax_scale=softmax_scale,
    )
