# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Grouped block-sparse attention for packed MUSA tensors."""

from itertools import pairwise

import torch
import triton

from .backward import (
    _accumulate_page_kernel,
    _cast_kv_gradients_kernel,
    _infllmv2_attn_bwd_kernel,
    _varlen_bwd_kernel,
)
from .forward import (
    _cache_transfer_kernel,
    _compressed_scores_kernel,
    _infllmv2_attn_fwd_kernel,
    _merge_kv_splits_kernel,
    _rotary_kernel,
    _varlen_fwd_kernel,
    blockmask_to_uint64,
    max_pooling_1d,
    max_pooling_1d_varlen,
    select_kv_blocks,
    topk_to_uint64,
    uint64_to_bool,
)


def _cast_kv_gradients(dk, dv, dtype):
    grad_k = torch.empty_like(dk, dtype=dtype)
    grad_v = torch.empty_like(dv, dtype=dtype)
    if dk.numel():
        with torch.musa.device(dk.device):
            _cast_kv_gradients_kernel[(triton.cdiv(dk.numel(), 256),)](
                dk, dv, grad_k, grad_v, dk.numel(),
            )
    return grad_k, grad_v


class InfLLMV2AttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q, k, v, cu_seqlens_q, cu_seqlens_k, selected_blocks, max_seqlen_q, block_size,
        softmax_scale, causal, max_seqlen_k,
    ):
        num_kv_heads, head_dim = k.shape[1:]
        group_size = q.size(1) // num_kv_heads
        grid = (max_seqlen_q, num_kv_heads, cu_seqlens_q.numel() - 1)
        wide_offsets = True
        kernel_args = (
            softmax_scale, num_kv_heads, group_size, head_dim, block_size,
            0 if selected_blocks is None else selected_blocks.size(-1),
            max(16, triton.next_power_of_2(group_size)), max(16, triton.next_power_of_2(head_dim)),
            min(64, max(16, triton.next_power_of_2(block_size))), wide_offsets, causal,
        )
        out = torch.empty_like(q)
        lse = q.new_empty(q.shape[:2], dtype=torch.float32)
        packed = None
        if selected_blocks is not None:
            packed = topk_to_uint64(selected_blocks, max_seqlen_k, block_size)[0]
        _infllmv2_attn_fwd_kernel[grid](
            q, k, v, cu_seqlens_q, cu_seqlens_k, out, lse, *kernel_args,
            packed, 0 if packed is None else packed.size(-1), num_warps=4, num_stages=1,
        )
        ctx.save_for_backward(q, k, v, cu_seqlens_q, cu_seqlens_k, selected_blocks, out, lse)
        ctx.grid, ctx.kernel_args = grid, kernel_args
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, cu_seqlens_q, cu_seqlens_k, selected_blocks, out, lse = ctx.saved_tensors
        dq = torch.empty_like(q)
        dk = torch.zeros_like(k, dtype=torch.float32)
        dv = torch.zeros_like(v, dtype=torch.float32)
        _infllmv2_attn_bwd_kernel[ctx.grid](
            q, k, v, cu_seqlens_q, cu_seqlens_k, selected_blocks, out, lse,
            grad_out.contiguous(), dq, dk, dv,
            *ctx.kernel_args, num_stages=1,
        )
        grad_k, grad_v = _cast_kv_gradients(dk, dv, k.dtype)
        return dq, grad_k, grad_v, None, None, None, None, None, None, None, None


__all__ = [
    "infllmv2_attention", "infllmv2_decode",
    "infllmv2_attn_stage1", "infllmv2_attn_varlen_func", "infllmv2_attn_with_kvcache",
    "max_pooling_1d", "max_pooling_1d_varlen",
    "blockmask_to_uint64", "topk_to_uint64", "uint64_to_bool",
]


def infllmv2_attention(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *, config=None,
    softmax_scale=None,
):
    """Run packed attention with each Q sequence aligned to its KV suffix."""
    from flag_attn.infllmv2.operator import InfLLMV2Config, _validate_packed_inputs

    config = config or InfLLMV2Config()
    # The shared validator currently rejects noncausal mode on other backends.
    if config.causal:
        config.validate()
    _validate_packed_inputs(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError("MUSA InfLLM-V2 supports BF16 and FP16")
    if min(
        config.block_size, config.k1_stride, config.k2_stride,
        config.k1_kernel_size, config.k2_kernel_size,
    ) <= 0:
        raise ValueError("Block size, window sizes and strides must be positive")
    if min(config.init_blocks, config.local_blocks) < 0:
        raise ValueError("Initial and local block counts cannot be negative")
    with torch.musa.device(q.device):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        cu_seqlens_q, cu_seqlens_k = cu_seqlens_q.contiguous(), cu_seqlens_k.contiguous()
        softmax_scale = q.size(-1) ** -0.5 if softmax_scale is None else softmax_scale
        selected_blocks = None
        if max_seqlen_k >= config.dense_len:
            # Selection is discrete. Only attention over the selected KV is differentiable.
            with torch.no_grad():
                selected_blocks = select_kv_blocks(
                    q, k, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, config,
                    softmax_scale,
                )
        return InfLLMV2AttentionFunction.apply(
            q, k, v, cu_seqlens_q, cu_seqlens_k, selected_blocks, max_seqlen_q,
            config.block_size, softmax_scale, config.causal, max_seqlen_k,
        )


def infllmv2_decode(
    q, k_cache, v_cache, cu_seqlens_k, max_seqlen_k, *, config=None, softmax_scale=None,
):
    """Decode one query per sequence, with the current token already in KV."""
    batch_size = cu_seqlens_k.numel() - 1
    if q.ndim != 3 or q.size(0) != batch_size:
        raise ValueError("decode q must have [batch, Hq, D] layout")
    cu_seqlens_q = torch.arange(batch_size + 1, device=q.device, dtype=torch.int32)
    return infllmv2_attention(
        q, k_cache, v_cache, cu_seqlens_q, cu_seqlens_k, 1, max_seqlen_k,
        config=config, softmax_scale=softmax_scale,
    )


# OpenBMB-compatible entry points. Only sequence/page metadata is inspected
# on the host. Activations and all attention arithmetic stay on MUSA.
def _offsets(cu, total=None):
    offsets = cu.tolist()
    if not offsets or offsets[0] != 0 or any(a > b for a, b in pairwise(offsets)):
        raise ValueError("Expected nondecreasing cumulative lengths starting at zero")
    if total is not None and offsets[-1] != total:
        raise ValueError("Packed tensor and cumulative lengths disagree")
    return offsets


def _check_pages(table, page_size, num_pages, start, stop):
    if stop > table.numel() * page_size or start < 0:
        raise ValueError("Page table too small")
    pages = table[start // page_size:triton.cdiv(stop, page_size)].tolist()
    if any(p < 0 or p >= num_pages for p in pages):
        raise ValueError("Invalid physical page")
    return pages


def _transfer(cache, table, start, length, write=None):
    page, heads, dim = cache.shape[-3:]
    if cache.stride(-1) != 1:
        raise ValueError("Cache head dimensions must be contiguous")
    linear = cache.new_empty((length, heads, dim)) if write is None else write.contiguous()
    if length:
        _cache_transfer_kernel[(length, heads)](
            cache, linear, table, start, cache.stride(0), cache.stride(-3), cache.stride(-2),
            page, heads, dim, triton.next_power_of_2(dim), write is not None,
        )
    return linear


def _sequence(x, offsets, batch, table):
    start, end = offsets[batch:batch + 2]
    if table is None:
        return x[start:end]
    _check_pages(table[batch], x.size(1), len(x), 0, end - start)
    return _transfer(x, table[batch], 0, end - start)


def _batch_slopes(slopes, batch, heads):
    if slopes is None:
        return None
    s = slopes[batch] if slopes.ndim == 2 else slopes
    if s.shape != (heads,):
        raise ValueError("Expected one ALiBi slope per query head")
    return s.contiguous()


def _mask(indices, nq, heads, nk):
    if indices is None:
        return None, 0
    if indices.ndim != 3 or indices.size(1) != nq or not indices.size(0) or heads % indices.size(0):
        raise ValueError("Invalid per-head block selection")
    return topk_to_uint64(indices, nk, 64)[0], indices.size(0)


def _attention_sequence(
    q, k, v, out, lse, mask, bias, params, probs=None, num_splits=0,
):
    nq, heads, dim = q.shape
    if not nq:
        return
    splits = max(1, min(num_splits, triton.cdiv(len(k), 32)))
    grid = (triton.cdiv(nq, 16), heads, splits)
    partial = out if splits == 1 else q.new_empty((splits, *q.shape), dtype=torch.float32)
    stats = lse if splits == 1 else q.new_empty((splits, nq, heads), dtype=torch.float32)
    _varlen_fwd_kernel[grid](
        q, k, v, mask, bias, partial, stats, None, nq, len(k), *params,
        splits, False, 0, 0, num_stages=1,
    )
    if splits > 1:
        _merge_kv_splits_kernel[(nq, heads)](
            partial, stats, out, lse, nq, heads, dim, triton.next_power_of_2(dim), splits,
        )
    if probs is not None:
        _varlen_fwd_kernel[(grid[0], heads, 1)](
            q, k, v, mask, bias, out, lse, probs, nq, len(k), *params,
            1, True, probs.size(1), probs.size(2), num_stages=1,
        )


def _seed(dropout):
    # Only reserve a seed here. Triton generates the mask and replays it in backward.
    return torch.randint(0, 2**31 - 1, (), device="cpu").item() if dropout else 0


def _validate_extended_inputs(q, k, v, table, slopes, ids=None):
    expected_rank = 3 if table is None else 4
    if q.ndim != 3 or k.ndim != expected_rank or v.ndim != expected_rank:
        raise ValueError("Expected packed Q and packed or paged KV")
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("Q, K and V must have matching FP16 or BF16 dtypes")
    if any(x is not None and x.device != q.device for x in (k, v, table, slopes, ids)):
        raise ValueError("Extended attention tensors must be on the same device")
    if table is not None and (table.ndim != 2 or table.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Expected an integer page table of shape [batch, pages]")


def _attention_parameters(q, k, mask_heads, scale, cap, dropout, causal, window):
    heads, dim = q.shape[-2:]
    if not 0 <= dropout < 1 or not k.size(-2) or heads % k.size(-2) or k.size(-1) != dim:
        raise ValueError("Invalid dropout or head dimensions")
    seed = _seed(dropout)
    return (
        scale, cap, dropout, seed, heads, k.size(-2), dim, max(16, triton.next_power_of_2(dim)),
        mask_heads, window[0], 0 if causal else window[1], cap > 0, dropout > 0,
    )


def _accumulate_pages(grad, target, pages):
    # Ordered launches also handle duplicate pages within a single request.
    size = target.size(1)
    for i, page in enumerate(pages):
        piece = grad[i * size:(i + 1) * size]
        _accumulate_page_kernel[(triton.cdiv(piece.numel(), 256),)](
            piece, target[page], piece.numel(),
        )


class _VarlenAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cq, ck, table, slopes, ids, options):
        max_q, max_k, scale, cap, dropout, causal, window, export = options
        out = torch.empty_like(q)
        stats = q.new_empty(q.shape[:2], dtype=torch.float32)
        probs = q.new_zeros((len(cq) - 1, q.size(1), max_q, max_k)) if export else None
        configs = []
        for b, (start, end) in enumerate(pairwise(cq)):
            keys = _sequence(k, ck, b, table)
            values = _sequence(v, ck, b, table)
            if end - start > max_q or len(keys) > max_k:
                raise ValueError("Sequence exceeds declared maximum")
            mask, count = _mask(None if ids is None else ids[:, start:end], end-start, q.size(1), len(keys))
            params = _attention_parameters(q, k, count, scale, cap, dropout, causal, window)
            configs.append(params)
            _attention_sequence(
                q[start:end], keys, values, out[start:end], stats[start:end], mask,
                _batch_slopes(slopes, b, q.size(1)), params, probs[b] if export else None,
            )
        ctx.save_for_backward(q, k, v, table, slopes, ids, out, stats)
        ctx.packed_metadata = cq, ck, configs
        if export:
            lse = stats.transpose(0, 1)
            ctx.mark_non_differentiable(lse, probs)
            return out, lse, probs
        return out

    @staticmethod
    def backward(ctx, dout, *_unused):
        q, k, v, table, slopes, ids, out, stats = ctx.saved_tensors
        cq, ck, configs = ctx.packed_metadata
        dq = torch.empty_like(q)
        dk = torch.zeros_like(k, dtype=torch.float32)
        dv = torch.zeros_like(v, dtype=torch.float32)
        grad = dout.contiguous()
        with torch.musa.device(q.device):
            for b, (start, end) in enumerate(pairwise(cq)):
                if end == start:
                    continue
                keys = _sequence(k, ck, b, table)
                values = _sequence(v, ck, b, table)
                nq, nk = end - start, len(keys)
                mask, _ = _mask(None if ids is None else ids[:, start:end], nq, q.size(1), nk)
                if table is None:
                    gk, gv = dk[ck[b]:ck[b+1]], dv[ck[b]:ck[b+1]]
                else:
                    gk = torch.empty_like(keys, dtype=torch.float32)
                    gv = torch.empty_like(values, dtype=torch.float32)
                args = (
                    q[start:end], keys, values, mask, _batch_slopes(slopes, b, q.size(1)),
                    out[start:end], stats[start:end], grad[start:end], dq[start:end], gk, gv,
                    nq, nk, *configs[b],
                )
                _varlen_bwd_kernel[(triton.cdiv(nq, 16), q.size(1))](*args, False, num_stages=1)
                if nk:
                    _varlen_bwd_kernel[(triton.cdiv(nk, 32), keys.size(1))](*args, True, num_stages=1)
                    if table is not None:
                        pages = table[b, :triton.cdiv(nk, k.size(1))].tolist()
                        _accumulate_pages(gk, dk, pages)
                        _accumulate_pages(gv, dv, pages)
        grad_k, grad_v = _cast_kv_gradients(dk, dv, k.dtype)
        return dq, grad_k, grad_v, None, None, None, None, None, None


def infllmv2_attn_varlen_func(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
    dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1),
    softcap=0.0, alibi_slopes=None, deterministic=False, return_attn_probs=False,
    block_table=None, topk_idx=None,
):
    """Both values of deterministic use fixed-order, per-owner backward reductions."""
    del deterministic
    _validate_extended_inputs(q, k, v, block_table, alibi_slopes, topk_idx)
    cq = _offsets(cu_seqlens_q, len(q))
    ck = _offsets(cu_seqlens_k, len(k) if block_table is None else None)
    if len(cq) != len(ck) or k.shape != v.shape:
        raise ValueError("Inconsistent KV layout or batch count")
    scale = q.size(-1) ** -0.5 if softmax_scale is None else softmax_scale
    options = max_seqlen_q, max_seqlen_k, scale, softcap, dropout_p, causal, window_size, return_attn_probs
    table = block_table.contiguous() if block_table is not None else None
    with torch.musa.device(q.device):
        return _VarlenAttention.apply(
            q.contiguous(), k.contiguous(), v.contiguous(), cq, ck, table, alibi_slopes, topk_idx, options,
        )


def infllmv2_attn_stage1(
    q, k, v, cu_seqlens_q, cu_seqlens_k, cu_seqlens_v, max_seqlen_q, max_seqlen_k,
    dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1),
    softcap=0.0, alibi_slopes=None, deterministic=False, return_attn_probs=True,
    block_table=None,
):
    """Compute fine-key scores using the coarse-key log partition.

    Like the OpenBMB CUDA wrapper, Stage 1 always returns scores for TopK,
    even when return_attn_probs=False. This forward-only operation has no
    backward algorithm to select with deterministic.
    """
    del deterministic, return_attn_probs
    _validate_extended_inputs(q, k, v, block_table, alibi_slopes)
    scale = q.size(-1) ** -0.5 if softmax_scale is None else softmax_scale
    cq = _offsets(cu_seqlens_q, len(q))
    ck = _offsets(cu_seqlens_k, len(k) if block_table is None else None)
    cv = _offsets(cu_seqlens_v, len(v) if block_table is None else None)
    if len(cq) != len(ck) or len(ck) != len(cv) or k.shape[-2:] != v.shape[-2:]:
        raise ValueError("Inconsistent stage 1 dimensions")
    total, heads, dim = q.shape
    hk = k.size(-2)
    if heads % hk or dim != k.size(-1) or not 0 <= dropout_p < 1:
        raise ValueError("Invalid stage 1 group or dropout")
    table = block_table.contiguous() if block_table is not None else None
    scores = q.new_zeros((hk, total, max_seqlen_k))
    with torch.musa.device(q.device):
        for b, (start, end) in enumerate(pairwise(cq)):
            fine = _sequence(k, ck, b, table)
            coarse = _sequence(v, cv, b, table)
            if end - start > max_seqlen_q or len(fine) > max_seqlen_k:
                raise ValueError("Stage 1 maximum too small")
            if start == end or not len(fine):
                continue
            _compressed_scores_kernel[(end-start, hk)](
                q[start:end].contiguous(), fine.contiguous(), coarse.contiguous(),
                _batch_slopes(alibi_slopes, b, heads), scores[:, start:], end-start,
                len(fine), len(coarse), scale, softcap, dropout_p, _seed(dropout_p),
                total, max_seqlen_k, heads, hk, dim, max(16, triton.next_power_of_2(dim)),
                max(16, triton.next_power_of_2(heads // hk)), causal, *window_size,
                softcap > 0, dropout_p > 0, num_stages=1,
            )
    return scores


def _rotate(x, cos, sin, start, interleaved, advance):
    n, heads, dim = x.shape
    half = cos.size(1)
    if not half or 2 * half > dim or cos.shape != sin.shape or start + (n if advance else 1) > len(cos):
        raise ValueError("Invalid rotary table dimensions")
    out = x.new_empty(x.shape)
    if n:
        _rotary_kernel[(n, heads)](
            x.contiguous(), cos.contiguous(), sin.contiguous(), out, start,
            heads, dim, triton.next_power_of_2(dim), half, interleaved, advance,
        )
    return out


@torch.no_grad()
def infllmv2_attn_with_kvcache(
    q, k_cache, v_cache, k=None, v=None, rotary_cos=None, rotary_sin=None,
    cache_seqlens=None, cache_batch_idx=None, cache_leftpad=None, block_table=None,
    softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0,
    rotary_interleaved=True, alibi_slopes=None, num_splits=0,
    return_softmax_lse=False, topk_idx=None,
):
    """Append optional K/V in place. Cache lengths are owned by the caller."""
    if (k is None) != (v is None) or (rotary_cos is None) != (rotary_sin is None):
        raise ValueError("Pass K/V and rotary cos/sin in pairs")
    if k_cache.shape != v_cache.shape or q.ndim != 4 or k_cache.ndim != 4:
        raise ValueError("Expected matching rank-four KV caches and rank-four Q")
    if any(x is not None and x.device != q.device for x in (
        k_cache, v_cache, k, v, block_table, rotary_cos, rotary_sin, alibi_slopes, topk_idx,
    )):
        raise ValueError("Cache operands must be on the query device")
    if any(x is not None and x.dtype != q.dtype for x in (k_cache, v_cache, k, v)):
        raise TypeError("Query and KV dtypes must match")
    if block_table is not None and block_table.dtype not in (torch.int32, torch.int64):
        raise ValueError("Page indices must be integers")
    batch, nq, heads, dim = q.shape
    if heads % k_cache.size(2) or dim != k_cache.size(-1):
        raise ValueError("Incompatible cache and query heads")
    if k is not None and (k.shape != v.shape or k.shape[0] != batch or k.shape[2:] != k_cache.shape[2:]):
        raise ValueError("Invalid cache append shape")
    if num_splits < 0:
        raise ValueError("num_splits must be nonnegative")
    page_size = k_cache.size(1)
    capacity = page_size if block_table is None else block_table.size(1) * page_size
    slots = list(range(batch)) if cache_batch_idx is None else cache_batch_idx.tolist()
    left = [0] * batch if cache_leftpad is None else cache_leftpad.tolist()
    if cache_seqlens is None:
        cache_seqlens = capacity
    lengths = ([cache_seqlens] * batch if isinstance(cache_seqlens, int)
               else cache_seqlens.tolist())
    if not len(slots) == len(left) == len(lengths) == batch:
        raise ValueError("Expected one cache index and length per request")
    scale = dim ** -0.5 if softmax_scale is None else softmax_scale
    append = 0 if k is None else k.size(1)
    # Validate both destinations before the first in-place write.
    if (append or block_table is not None) and (k_cache.stride(-1) != 1 or v_cache.stride(-1) != 1):
        raise ValueError("Cache head dimensions must be contiguous")
    with torch.musa.device(q.device):
        plans = []
        # Validate all cache bounds and prepare rotary inputs before mutating any slot.
        for b, slot in enumerate(slots):
            begin, end = lengths[b], lengths[b] + append
            if not 0 <= left[b] <= begin <= end <= capacity:
                raise ValueError("Invalid cache length or insufficient capacity")
            table = None
            if block_table is None:
                if not 0 <= slot < len(k_cache):
                    raise ValueError("Cache index out of range")
            else:
                if not 0 <= slot < len(block_table):
                    raise ValueError("Page table index out of range")
                table = block_table[slot].contiguous()
                _check_pages(table, page_size, len(k_cache), left[b], end)
            query, keys = q[b], None if k is None else k[b]
            if rotary_cos is not None:
                query = _rotate(query, rotary_cos, rotary_sin, begin, rotary_interleaved,
                                causal or window_size != (-1, -1))
                if append:
                    keys = _rotate(keys, rotary_cos, rotary_sin, begin, rotary_interleaved, True)
            ids = None
            if topk_idx is not None:
                ids = topk_idx[b] if topk_idx.ndim == 4 else topk_idx[:, b * nq:(b + 1) * nq]
            mask, count = _mask(ids, nq, heads, end - left[b])
            params = _attention_parameters(query, k_cache, count, scale, softcap, 0., causal, window_size)
            plans.append((query.contiguous(), keys, table, mask, params, _batch_slopes(alibi_slopes, b, heads)))

        result = q.new_empty(q.shape)
        stats = q.new_empty((batch, nq, heads), dtype=torch.float32)
        for b, (query, keys, table, mask, params, bias) in enumerate(plans):
            slot = slots[b]
            kc = k_cache if table is not None else k_cache[slot]
            vc = v_cache if table is not None else v_cache[slot]
            begin, end = lengths[b], lengths[b] + append
            if append:
                _transfer(kc, table, begin, append, keys)
                _transfer(vc, table, begin, append, v[b])
            if table is None:
                read_k, read_v = kc[left[b]:end].contiguous(), vc[left[b]:end].contiguous()
            else:
                read_k = _transfer(kc, table, left[b], end - left[b])
                read_v = _transfer(vc, table, left[b], end - left[b])
            _attention_sequence(
                query, read_k, read_v, result[b], stats[b], mask, bias, params, num_splits=num_splits,
            )
        return (result, stats.transpose(1, 2)) if return_softmax_lse else result
