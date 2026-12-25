# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Packed Ascend prefill/decode with an exact all-block dense fallback."""

import math

import torch
import triton

from flag_attn.infllmv2.operator import InfLLMV2Config, _validate_packed_inputs

from . import forward
from .compression import compress_pair
from .forward import sparse_attention
from .fused_stage1_pool import stage1_pool


def _validate_lengths(q, k, cu_q, cu_k, max_q, max_k, dense_len, *, decode):
    if forward._capturing(q.device):
        if (cu_q.numel() != 2 or max_q != q.shape[0] or max_k != k.shape[0]
                or not 0 < max_q <= max_k < dense_len):
            raise ValueError("NPU graph capture requires a single dense sequence with exact lengths")
        # Replay cannot revalidate host metadata. Use shape-derived bounds for
        # all addresses and flag invalid device bounds in the captured output.
        valid = (cu_q[0] == 0) & (cu_q[1] == max_q) & (cu_k[0] == 0) & (cu_k[1] == max_k)
        return None, valid
    k_lengths = forward._lengths(cu_k, k.shape[0], max_k)
    if decode:
        invalid_suffix = any(k_len == 0 for k_len in k_lengths)
    elif cu_q is cu_k and q.shape[0] == k.shape[0] and max_q == max_k:
        invalid_suffix = False
    else:
        q_lengths = forward._lengths(cu_q, q.shape[0], max_q)
        invalid_suffix = any(q_len > k_len for q_len, k_len in zip(q_lengths, k_lengths))
    if invalid_suffix:
        raise ValueError("each query sequence must be a suffix of its KV sequence")
    return k_lengths, None


def _can_use_paged_inference(q, k, v, max_q, config):
    if not (
        config.causal
        and config.block_size == 64
        and min(q.shape[0], max_q) >= 128
        and k.shape[1] <= 2
        and q.shape[1] // k.shape[1] <= 16
        and q.shape[-1] in (64, 128)
        and q.dtype in (torch.float16, torch.bfloat16)
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)))
    ):
        return False

    import torch_npu

    return hasattr(torch_npu, "npu_fused_infer_attention_score") and "910B" in torch.npu.get_device_name(q.device)


def _sparse_pipeline(q, k, v, cu_q, cu_k, max_q, config, scale, kv_lengths):
    max_k = max(kv_lengths)
    forward._check_sparse_head_dim(q.shape[-1])
    if config.topk > 2048 or config.topk & (config.topk - 1):
        raise ValueError("TopK must be a power of two no greater than 2048")
    if triton.cdiv(max_k, config.block_size) > 4096:
        raise ValueError("TopK currently supports at most 4096 KV blocks")
    with torch.no_grad():
        geometry = (config.k1_kernel_size, config.k1_stride, config.k2_kernel_size, config.k2_stride)
        fast = geometry == (32, 16, 128, 64)
        if fast:
            k1, cu1, k2, cu2 = compress_pair(k, cu_k, kv_lengths)
        else:
            k1, cu1 = forward.compress_k(k, cu_k, config.k1_kernel_size, config.k1_stride, _lengths_k=kv_lengths)
            k2, cu2 = forward.compress_k(k, cu_k, config.k2_kernel_size, config.k2_stride, _lengths_k=kv_lengths)
        if (
            fast
            and config.block_size == 64
            and q.shape[1] // k.shape[1] <= 16
            and q.shape[-1] in (64, 128)
            and q.dtype in (torch.bfloat16, torch.float16)
        ):
            pooled = stage1_pool(
                q,
                k1,
                k2,
                cu_q,
                cu1,
                cu2,
                cu_k,
                max_q,
                max_k,
                scale,
                config.causal,
                config.init_blocks,
                config.local_blocks,
            )
        else:
            max_k1 = max(0, (max_k - config.k1_kernel_size) // config.k1_stride + 1)
            score = forward.stage1(
                q,
                k1,
                k2,
                cu_q,
                cu1,
                cu2,
                max_q,
                config.k1_stride,
                config.k2_stride,
                scale,
                config.causal,
                cu_k,
                _max_k1=max_k1,
            )
            pooled = forward.pool_scores(
                score,
                cu_q,
                cu1,
                max_q,
                config.k1_kernel_size,
                config.k1_stride,
                config.block_size,
                config.init_blocks,
                config.local_blocks,
                cu_k,
                max_k,
                _valid_only=True,
            )
        selected = forward.select_blocks(pooled, cu_q, config.topk, config.block_size, cu_k, _max_q=max_q)
    # The selector produces increasing distinct IDs with padding at the end.
    if config.topk == 64 and max_k >= 4096 and _can_use_paged_inference(q, k, v, max_q, config):
        from .paged import paged_inference

        del pooled
        local = config.local_blocks + 1
        return paged_inference(
            q, k, v, selected, cu_q, cu_k, max_q, scale, kv_lengths,
            share_local=config.topk // 2 <= local <= config.topk - config.init_blocks,
        )
    return sparse_attention(
        q, k, v, selected, cu_q, cu_k, max_q, config.block_size, scale, config.causal,
        selection_is_compact=True, _validated_max_k=max_k,
    )


def infllmv2_attention(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *, config=None, softmax_scale=None,
):
    return _attention(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, config, softmax_scale, decode=False,
    )


def _attention(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, config, softmax_scale, *, decode,
):
    config = config or InfLLMV2Config()
    config.validate()
    forward._check_block_size(config.block_size)
    forward._check_key_tile(config.block_size, q.shape[-1])
    if softmax_scale is not None and not math.isfinite(softmax_scale):
        raise ValueError("Ascend InfLLM-V2 requires a finite softmax_scale")
    forward._check_heads(q, k)
    _validate_packed_inputs(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
    forward._check_query_tile(q.shape[1], k.shape[1], q.shape[-1])
    forward._positive_ints(max_seqlen_q, max_seqlen_k, config.block_size, config.k1_kernel_size,
                           config.k2_kernel_size, config.k1_stride, config.k2_stride, config.topk)
    if config.block_size % config.k1_stride:
        raise ValueError("block_size must be a multiple of k1_stride")
    training = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))
    if training:
        if forward._capturing(q.device):
            raise ValueError("Ascend InfLLM-V2 training cannot be graph-captured")
        from .backward import _check_backward_tile

        _check_backward_tile(config.block_size, q.shape[-1])
    kv_lengths, graph_valid = _validate_lengths(
        q,
        k,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        config.dense_len,
        decode=decode,
    )
    if not q.numel():
        return forward.empty_attention(q, k, v)
    if graph_valid is not None:
        cu_seqlens_q = torch.arange(2, device=q.device, dtype=torch.int32) * max_seqlen_q
        cu_seqlens_k = torch.arange(2, device=q.device, dtype=torch.int32) * max_seqlen_k
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    cu_seqlens_q, cu_seqlens_k = cu_seqlens_q.contiguous(), cu_seqlens_k.contiguous()
    if max_seqlen_k < config.dense_len:
        blocks = triton.cdiv(max_seqlen_k, config.block_size)
        paged = graph_valid is None and blocks <= 64 and _can_use_paged_inference(
            q, k, v, max_seqlen_q, config
        )
        if paged:
            from .paged import paged_inference

            return paged_inference(
                q, k, v, None, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, softmax_scale, kv_lengths,
                dense_blocks=blocks,
            )
        if not training:
            result, _ = forward.sparse_attention_forward(
                q, k, v, None, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, config.block_size, softmax_scale,
                config.causal, store_lse=False, dense=True, dense_blocks=blocks,
                selection_is_compact=True, _validated=True,
            )
            return result if graph_valid is None else torch.where(graph_valid, result, float("nan"))
        selected = torch.arange(blocks, dtype=torch.int32, device=q.device)
        selected = selected.view(1, 1, blocks).expand(k.shape[1], q.shape[0], blocks).contiguous()
        return sparse_attention(
            q, k, v, selected, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, config.block_size, softmax_scale,
            config.causal, dense=True, selection_is_compact=True,
            _validated_max_k=max(kv_lengths) if kv_lengths is not None else max_seqlen_k,
        )
    return _sparse_pipeline(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, config, softmax_scale, kv_lengths,
    )


def infllmv2_decode(q, k_cache, v_cache, cu_seqlens_k, max_seqlen_k, *, config=None, softmax_scale=None):
    if q.ndim != 3 or q.shape[0] != cu_seqlens_k.numel() - 1:
        raise ValueError("decode q must have [batch, Hq, D] layout")
    batch = cu_seqlens_k.numel() - 1
    cu_q = torch.arange(batch + 1, device=q.device, dtype=torch.int32)
    return _attention(
        q, k_cache, v_cache, cu_q, cu_seqlens_k, 1, max_seqlen_k, config, softmax_scale, decode=True,
    )
