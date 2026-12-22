# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Grouped block-sparse attention for packed MUSA tensors."""

from itertools import pairwise
from operator import index
from typing import TYPE_CHECKING

import torch
import triton

from .backward import (
    _infllmv2_accumulate_page_kernel,
    _infllmv2_attn_bwd_kernel,
    _infllmv2_cast_kv_gradients_kernel,
    _infllmv2_varlen_bwd_kernel,
)
from .forward import (
    _infllmv2_apply_rotary_embedding_kernel,
    _infllmv2_attn_fwd_kernel,
    _infllmv2_cache_transfer_kernel,
    _infllmv2_compressed_scores_kernel,
    _infllmv2_merge_kv_splits_kernel,
    _infllmv2_packed_window_fwd_kernel,
    _infllmv2_shared_window_fwd_kernel,
    _infllmv2_varlen_fwd_kernel,
    blockmask_to_uint64,
    max_pooling_1d,
    max_pooling_1d_varlen,
    select_kv_blocks,
    topk_to_uint64,
    uint64_to_bool,
)

if TYPE_CHECKING:
    from flag_attn.infllmv2.operator import InfLLMV2Config

# Measured dispatch thresholds in row programs per compute unit on MTT S5000.
_SPARSE_ROWS_PER_UNIT = 10
_DENSE_ROWS_PER_UNIT = 16
_WIDE_MASKED_ROWS_PER_UNIT = 4


def _cast_kv_gradients(dk, dv, dtype):
    grad_k = torch.empty_like(dk, dtype=dtype)
    grad_v = torch.empty_like(dv, dtype=dtype)
    if dk.numel():
        with torch.musa.device(dk.device):
            _infllmv2_cast_kv_gradients_kernel[(triton.cdiv(dk.numel(), 256),)](
                dk, dv, grad_k, grad_v, dk.numel(),
            )
    return grad_k, grad_v


def _attention_schedule(
    q, k, batch, max_seqlen_q, block_size, group_size, block_d, block_n,
    sparse, window_blocks, causal, save_lse, wide_offsets,
):
    """Choose row, packed window or aligned window without reading device lengths."""
    single_aligned = batch == 1 and k.size(0) % block_size == 0
    full_tile = block_size % block_n == 0 and q.size(-1) == block_d
    if max_seqlen_q <= 1 or (sparse and not window_blocks):
        return False, False, single_aligned and full_tile

    # The aligned kernel processes two 16-head queries inside one 64-token block.
    aligned_window = (
        causal and single_aligned and block_size == 64 and q.size(-1) in (64, 128)
        and group_size == 16 and not save_lse and not wide_offsets
        and q.size(0) % 64 == 0 and 64 <= q.size(0) <= k.size(0)
    )
    # S5000 sweeps: small grids lose more parallelism than they save in KV
    # traffic. Count useful row programs, excluding padding in ragged batches.
    units = torch.musa.get_device_properties(q.device).multi_processor_count
    row_programs = q.size(0) * k.size(1)
    min_programs = _SPARSE_ROWS_PER_UNIT if sparse else _DENSE_ROWS_PER_UNIT
    # Wide masked loads make the packed path profitable at lower occupancy.
    if sparse and not single_aligned and full_tile and block_d > 64:
        min_programs = _WIDE_MASKED_ROWS_PER_UNIT
    share = row_programs >= min_programs * units
    # A shared causal suffix consumes the current (possibly partial) block.
    # Every remaining block is complete, even across packed sequence tails.
    aligned_kv = full_tile and (single_aligned or (share and sparse))
    return share, share and aligned_window, aligned_kv


class InfLLMV2AttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q, k, v, cu_seqlens_q, cu_seqlens_k, selected_blocks, max_seqlen_q, block_size,
        softmax_scale, window_blocks, causal,
    ):
        num_kv_heads, head_dim = k.shape[1:]
        group_size = q.size(1) // num_kv_heads
        grid = (max_seqlen_q, num_kv_heads, cu_seqlens_q.numel() - 1)
        wide_offsets = max(
            q.numel(), k.numel(), 0 if selected_blocks is None else selected_blocks.numel(),
        ) >= 2**31
        block_d = max(16, triton.next_power_of_2(head_dim))
        block_n = min(64, max(16, triton.next_power_of_2(block_size)))
        kernel_args = (
            softmax_scale, num_kv_heads, group_size, head_dim, block_size,
            0 if selected_blocks is None else selected_blocks.size(-1),
            max(16, triton.next_power_of_2(group_size)), block_d, block_n, wide_offsets, causal,
        )
        save_lse = any(ctx.needs_input_grad[:3])
        out = torch.empty_like(q)
        lse = q.new_empty(q.shape[:2], dtype=torch.float32) if save_lse else None
        share, aligned_window, aligned_kv = _attention_schedule(
            q, k, grid[2], max_seqlen_q, block_size, group_size, block_d, block_n,
            selected_blocks is not None, window_blocks, causal, save_lse, wide_offsets,
        )
        window_out = window_log2sumexp = None
        if not share:
            window_blocks = 0
        else:
            window_out = torch.empty_like(q, dtype=torch.float32) if window_blocks else out
            window_log2sumexp = q.new_empty(q.shape[:2], dtype=torch.float32) if window_blocks else None
            if aligned_window:
                prefix_len = k.size(0) - q.size(0)
                if selected_blocks is None:
                    k = k.transpose(0, 1).contiguous()
                    v = v.transpose(0, 1).contiguous()
                _infllmv2_shared_window_fwd_kernel[(q.size(0) // 2, num_kv_heads)](
                    q, k, v, window_out, window_log2sumexp, prefix_len, softmax_scale,
                    num_kv_heads, head_dim, 32, 32 if window_blocks else 64,
                    window_blocks, num_warps=4, num_stages=1,
                )
            else:
                tile_g = min(16, triton.next_power_of_2(group_size))
                window_grid = (
                    triton.cdiv(max_seqlen_q, 32 // tile_g), num_kv_heads * triton.cdiv(group_size, tile_g), grid[2],
                )
                _infllmv2_packed_window_fwd_kernel[window_grid](
                    q, k, v, cu_seqlens_q, cu_seqlens_k, window_out,
                    window_log2sumexp if window_blocks else lse, softmax_scale,
                    num_kv_heads, group_size, head_dim, block_size, window_blocks, causal, save_lse,
                    wide_offsets, tile_g, block_d, 32,
                    num_warps=4, num_stages=1,
                )
        if selected_blocks is not None or not share:
            _infllmv2_attn_fwd_kernel[grid](
                q, k, v, cu_seqlens_q, cu_seqlens_k, selected_blocks, out, lse, window_out,
                window_log2sumexp, *kernel_args,
                save_lse, aligned_kv, window_blocks, num_warps=4, num_stages=1,
            )
        if save_lse:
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
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    config: "InfLLMV2Config | None" = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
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
        # The sorted selection ends in the full local window only if all
        # mandatory blocks fit. Otherwise tie-breaking may omit local blocks.
        window_blocks = 0
        if (
            config.causal and selected_blocks is not None
            and config.local_blocks + 1 + config.init_blocks <= config.topk
        ):
            window_blocks = config.local_blocks + 1
        return InfLLMV2AttentionFunction.apply(
            q, k, v, cu_seqlens_q, cu_seqlens_k, selected_blocks, max_seqlen_q,
            config.block_size, softmax_scale, window_blocks, config.causal,
        )


def infllmv2_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_k: int,
    *,
    config: "InfLLMV2Config | None" = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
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
def _validate_sequence_offsets(cu, total=None):
    if cu.dtype != torch.int32 or cu.ndim != 1 or cu.numel() < 2:
        raise ValueError("Expected an int32 vector of cumulative lengths for a nonempty batch")
    offsets = cu.tolist()
    if offsets[0] != 0 or any(a > b for a, b in pairwise(offsets)):
        raise ValueError("Expected nondecreasing cumulative lengths starting at zero")
    if total is not None and offsets[-1] != total:
        raise ValueError("Packed tensor and cumulative lengths disagree")
    return offsets


def _validate_cache_pages(table, page_size, num_pages, start, stop):
    if stop > table.numel() * page_size or start < 0:
        raise ValueError("Page table too small")
    pages = table[start // page_size:triton.cdiv(stop, page_size)].tolist()
    if any(p < 0 or p >= num_pages for p in pages):
        raise ValueError("Invalid physical page")
    return pages


def _transfer_kv_cache(cache, table, start, length, write=None):
    page, heads, dim = cache.shape[-3:]
    if cache.stride(-1) != 1:
        raise ValueError("Cache head dimensions must be contiguous")
    linear = cache.new_empty((length, heads, dim)) if write is None else write.contiguous()
    if length:
        _infllmv2_cache_transfer_kernel[(length, heads)](
            cache, linear, table, start, cache.stride(0), cache.stride(-3), cache.stride(-2),
            page, heads, dim, triton.next_power_of_2(dim), write is not None,
        )
    return linear


def _load_kv_sequence(x, offsets, batch, table):
    start, end = offsets[batch:batch + 2]
    if table is None:
        return x[start:end]
    _validate_cache_pages(table[batch], x.size(1), len(x), 0, end - start)
    return _transfer_kv_cache(x, table[batch], 0, end - start)


def _validate_alibi_slopes(slopes, batch_size, heads):
    if slopes is None:
        return
    if slopes.ndim not in (1, 2) or slopes.dtype != torch.float32 or slopes.stride(-1) != 1:
        raise ValueError("ALiBi slopes must be FP32 with a contiguous last dimension")
    if slopes.shape not in ((heads,), (batch_size, heads)):
        raise ValueError("Expected ALiBi slopes of shape [heads] or [batch, heads]")


def _get_alibi_slopes(slopes, batch):
    return slopes[batch] if slopes is not None and slopes.ndim == 2 else slopes


def _validate_page_table(table, cache, batch_size):
    if table is None:
        return
    if table.dtype != torch.int32 or table.ndim != 2 or table.size(0) != batch_size:
        raise ValueError("Expected an int32 page table of shape [batch, pages]")
    if cache.size(1) % 256:
        raise ValueError("Paged KV cache block size must be divisible by 256")


def _window_bounds(window):
    # Resolve integer arguments before issuing any cache writes, as pybind does.
    return index(window[0]), index(window[1])


def _pack_topk_mask(indices, nq, heads, nk):
    if indices is None:
        return None, 0
    if indices.ndim != 3 or indices.size(1) != nq or not indices.size(0) or heads % indices.size(0):
        raise ValueError("Invalid per-head block selection")
    return topk_to_uint64(indices, nk, 64)[0], indices.size(0)


def _run_sequence_attention(
    q, k, v, out, lse, mask, bias, params, probs=None, num_splits=0,
):
    nq, heads, dim = q.shape
    if not nq:
        return
    splits = max(1, min(num_splits, triton.cdiv(len(k), 32)))
    grid = (triton.cdiv(nq, 16), heads, splits)
    partial = out if splits == 1 else q.new_empty((splits, *q.shape), dtype=torch.float32)
    stats = lse if splits == 1 else q.new_empty((splits, nq, heads), dtype=torch.float32)
    _infllmv2_varlen_fwd_kernel[grid](
        q, k, v, mask, bias, partial, stats, None, nq, len(k), *params,
        splits, False, 0, 0, num_stages=1,
    )
    if splits > 1:
        _infllmv2_merge_kv_splits_kernel[(nq, heads)](
            partial, stats, out, lse, nq, heads, dim, triton.next_power_of_2(dim), splits,
        )
    if probs is not None:
        _infllmv2_varlen_fwd_kernel[(grid[0], heads, 1)](
            q, k, v, mask, bias, out, lse, probs, nq, len(k), *params,
            1, True, probs.size(1), probs.size(2), num_stages=1,
        )


def _sample_dropout_seed(dropout):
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
    if q.size(-1) > 256 or not k.size(-2) or q.size(1) % k.size(-2) or q.size(-1) != k.size(-1):
        raise ValueError("Invalid grouped attention dimensions")


def _build_attention_parameters(q, k, mask_heads, scale, cap, dropout, causal, window, pack_group=1):
    heads, dim = q.shape[-2:]
    if not 0 <= dropout < 1:
        raise ValueError("Invalid dropout probability")
    seed = _sample_dropout_seed(dropout)
    return (
        scale, cap, dropout, seed, heads, k.size(-2), dim, max(16, triton.next_power_of_2(dim)),
        mask_heads, pack_group, window[0], 0 if causal else window[1], cap > 0, dropout > 0,
    )


def _accumulate_page_gradients(grad, target, pages):
    # Ordered launches also handle duplicate pages within a single request.
    size = target.size(1)
    for i, page in enumerate(pages):
        piece = grad[i * size:(i + 1) * size]
        _infllmv2_accumulate_page_kernel[(triton.cdiv(piece.numel(), 256),)](
            piece, target[page], piece.numel(),
        )


class _VarlenAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, query_offsets, key_offsets, table, slopes, ids, options):
        max_q, max_k, scale, cap, dropout, causal, window, export = options
        out = torch.empty_like(q)
        stats = q.new_empty(q.shape[:2], dtype=torch.float32)
        group = q.size(1) // k.size(-2) if ids is not None else 1
        packed_heads = q.size(1) // group
        # CUDA exports S_dmask only with dropout, with both axes padded to 128.
        probs = None
        if export and dropout > 0:
            padded_q = triton.cdiv(max_q * group, 128) * 128
            padded_k = triton.cdiv(max_k, 128) * 128
            probs = q.new_zeros((len(query_offsets) - 1, packed_heads, padded_q, padded_k))
        configs = []
        for b, (start, end) in enumerate(pairwise(query_offsets)):
            keys = _load_kv_sequence(k, key_offsets, b, table)
            values = _load_kv_sequence(v, key_offsets, b, table)
            if end - start > max_q or len(keys) > max_k:
                raise ValueError("Sequence exceeds declared maximum")
            selected = None if ids is None else ids[:, start:end]
            mask, count = _pack_topk_mask(selected, end - start, q.size(1), len(keys))
            params = _build_attention_parameters(q, k, count, scale, cap, dropout, causal, window, group)
            configs.append(params)
            _run_sequence_attention(
                q[start:end], keys, values, out[start:end], stats[start:end], mask,
                _get_alibi_slopes(slopes, b), params, probs[b] if probs is not None else None,
            )
        ctx.save_for_backward(q, k, v, table, slopes, ids, out, stats)
        ctx.packed_metadata = query_offsets, key_offsets, configs
        if export:
            lse = stats.view(len(q), packed_heads, group).transpose(0, 1).reshape(packed_heads, len(q) * group)
            if probs is None:
                probs = q.new_empty((0,))
            ctx.mark_non_differentiable(lse, probs)
            return out, lse, probs
        return out

    @staticmethod
    def backward(ctx, dout, *_unused):
        q, k, v, table, slopes, ids, out, stats = ctx.saved_tensors
        query_offsets, key_offsets, configs = ctx.packed_metadata
        dq = torch.empty_like(q)
        dk = torch.zeros_like(k, dtype=torch.float32)
        dv = torch.zeros_like(v, dtype=torch.float32)
        grad = dout.contiguous()
        with torch.musa.device(q.device):
            for b, (start, end) in enumerate(pairwise(query_offsets)):
                if end == start:
                    continue
                keys = _load_kv_sequence(k, key_offsets, b, table)
                values = _load_kv_sequence(v, key_offsets, b, table)
                nq, nk = end - start, len(keys)
                mask, _ = _pack_topk_mask(None if ids is None else ids[:, start:end], nq, q.size(1), nk)
                if table is None:
                    kv_slice = slice(key_offsets[b], key_offsets[b + 1])
                    sequence_dk, sequence_dv = dk[kv_slice], dv[kv_slice]
                else:
                    sequence_dk = torch.empty_like(keys, dtype=torch.float32)
                    sequence_dv = torch.empty_like(values, dtype=torch.float32)
                args = (
                    q[start:end], keys, values, mask, _get_alibi_slopes(slopes, b),
                    out[start:end], stats[start:end], grad[start:end], dq[start:end], sequence_dk, sequence_dv,
                    nq, nk, *configs[b],
                )
                _infllmv2_varlen_bwd_kernel[(triton.cdiv(nq, 16), q.size(1))](*args, False, num_stages=1)
                if nk:
                    _infllmv2_varlen_bwd_kernel[(triton.cdiv(nk, 32), keys.size(1))](*args, True, num_stages=1)
                    if table is not None:
                        pages = table[b, :triton.cdiv(nk, k.size(1))].tolist()
                        _accumulate_page_gradients(sequence_dk, dk, pages)
                        _accumulate_page_gradients(sequence_dv, dv, pages)
        grad_k, grad_v = _cast_kv_gradients(dk, dv, k.dtype)
        return dq, grad_k, grad_v, None, None, None, None, None, None


def infllmv2_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    block_table: torch.Tensor | None = None,
    topk_idx: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Both values of deterministic use fixed-order, per-owner backward reductions."""
    del deterministic
    _validate_extended_inputs(q, k, v, block_table, alibi_slopes, topk_idx)
    if any(t.device != q.device for t in (cu_seqlens_q, cu_seqlens_k)):
        raise ValueError("Sequence lengths must be on the query device")
    if softcap > 0 and dropout_p != 0:
        raise ValueError("Softcapping is incompatible with dropout")
    window_size = _window_bounds(window_size)
    _validate_page_table(block_table, k, cu_seqlens_q.numel() - 1)
    query_offsets = _validate_sequence_offsets(cu_seqlens_q, len(q))
    key_offsets = _validate_sequence_offsets(cu_seqlens_k, len(k) if block_table is None else None)
    if len(query_offsets) != len(key_offsets) or k.shape != v.shape:
        raise ValueError("Inconsistent KV layout or batch count")
    scale = q.size(-1) ** -0.5 if softmax_scale is None else softmax_scale
    # Sparse CUDA folds each query group into the sequence dimension.
    slope_heads = q.size(1) if topk_idx is None else k.size(-2)
    _validate_alibi_slopes(alibi_slopes, len(query_offsets) - 1, slope_heads)
    options = max_seqlen_q, max_seqlen_k, scale, softcap, dropout_p, causal, window_size, return_attn_probs
    table = block_table.contiguous() if block_table is not None else None
    with torch.musa.device(q.device):
        return _VarlenAttention.apply(
            q.contiguous(), k.contiguous(), v.contiguous(), query_offsets, key_offsets,
            table, alibi_slopes, topk_idx, options,
        )


def infllmv2_attn_stage1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    cu_seqlens_v: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    deterministic: bool = False,
    return_attn_probs: bool = True,
    block_table: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute fine-key scores using the coarse-key log partition.

    Like the OpenBMB CUDA wrapper, Stage 1 always returns scores for TopK,
    even when return_attn_probs=False. This forward-only operation has no
    backward algorithm to select with deterministic.
    """
    del deterministic, return_attn_probs
    _validate_extended_inputs(q, k, v, block_table, alibi_slopes)
    scale = q.size(-1) ** -0.5 if softmax_scale is None else softmax_scale
    if any(t.device != q.device for t in (cu_seqlens_q, cu_seqlens_k)):
        raise ValueError("Sequence lengths must be on the query device")
    if softcap > 0 and dropout_p != 0:
        raise ValueError("Softcapping is incompatible with dropout")
    window_size = _window_bounds(window_size)
    _validate_page_table(block_table, k, cu_seqlens_q.numel() - 1)
    query_offsets = _validate_sequence_offsets(cu_seqlens_q, len(q))
    key_offsets = _validate_sequence_offsets(cu_seqlens_k, len(k) if block_table is None else None)
    if cu_seqlens_v.device != q.device:
        raise ValueError("Coarse sequence lengths must be on the query device")
    coarse_offsets = _validate_sequence_offsets(cu_seqlens_v, len(v) if block_table is None else None)
    if not len(query_offsets) == len(key_offsets) == len(coarse_offsets) or k.shape[-2:] != v.shape[-2:]:
        raise ValueError("Inconsistent stage 1 dimensions")
    total, heads, dim = q.shape
    num_kv_heads = k.size(-2)
    _validate_alibi_slopes(alibi_slopes, len(query_offsets) - 1, num_kv_heads)
    if dim % 8 or not 0 <= dropout_p < 1:
        raise ValueError("Invalid stage 1 group or dropout")
    table = block_table.contiguous() if block_table is not None else None
    scores = q.new_zeros((num_kv_heads, total, max_seqlen_k))
    with torch.musa.device(q.device):
        for b, (start, end) in enumerate(pairwise(query_offsets)):
            fine = _load_kv_sequence(k, key_offsets, b, table)
            coarse = _load_kv_sequence(v, coarse_offsets, b, table)
            if end - start > max_seqlen_q or len(fine) > max_seqlen_k:
                raise ValueError("Stage 1 maximum too small")
            if start == end or not len(fine):
                continue
            _infllmv2_compressed_scores_kernel[(end - start, num_kv_heads)](
                q[start:end].contiguous(), fine.contiguous(), coarse.contiguous(),
                _get_alibi_slopes(alibi_slopes, b), scores[:, start:], end - start,
                len(fine), len(coarse), scale, softcap,
                total, max_seqlen_k, heads, num_kv_heads, dim, max(16, triton.next_power_of_2(dim)),
                max(16, triton.next_power_of_2(heads // num_kv_heads)), causal, *window_size,
                softcap > 0, num_stages=1,
            )
    return scores


def _apply_rotary_embedding(x, cos, sin, start, interleaved, advance):
    n, heads, dim = x.shape
    half = cos.size(1)
    if not half or 2 * half > dim or cos.shape != sin.shape or start + (n if advance else 1) > len(cos):
        raise ValueError("Invalid rotary table dimensions")
    out = x.new_empty(x.shape)
    if n:
        _infllmv2_apply_rotary_embedding_kernel[(n, heads)](
            x.contiguous(), cos.contiguous(), sin.contiguous(), out, start,
            heads, dim, triton.next_power_of_2(dim), half, interleaved, advance,
        )
    return out


@torch.no_grad()
def infllmv2_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    rotary_cos: torch.Tensor | None = None,
    rotary_sin: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | int | None = None,
    cache_batch_idx: torch.Tensor | None = None,
    cache_leftpad: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    rotary_interleaved: bool = True,
    alibi_slopes: torch.Tensor | None = None,
    num_splits: int = 0,
    return_softmax_lse: bool = False,
    topk_idx: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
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
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("Expected FP16 or BF16 cache operands")
    if k_cache.stride(-1) != 1 or v_cache.stride(-1) != 1:
        raise ValueError("Cache head dimensions must be contiguous")
    batch, nq, heads, dim = q.shape
    if not batch or dim > 256 or not k_cache.size(2) or heads % k_cache.size(2) or dim != k_cache.size(-1):
        raise ValueError("Incompatible cache and query heads")
    if k is not None and (
        k.ndim != 4 or k.shape != v.shape or k.shape[0] != batch or k.shape[2:] != k_cache.shape[2:]
    ):
        raise ValueError("Invalid cache append shape")
    window_size = _window_bounds(window_size)
    num_splits = index(num_splits)
    if not 0 <= num_splits <= 128:
        raise ValueError("Expected num_splits between 0 and 128")
    _validate_alibi_slopes(alibi_slopes, batch, heads)
    _validate_page_table(block_table, k_cache, batch)
    if block_table is not None and (cache_batch_idx is not None or cache_leftpad is not None):
        raise ValueError("Paged KV does not support cache_batch_idx or cache_leftpad")
    page_size = k_cache.size(1)
    capacity = page_size if block_table is None else block_table.size(1) * page_size
    if k is not None and (cache_seqlens is None or nq > capacity):
        raise ValueError("Cache append requires cache lengths and sufficient capacity for Q")
    if rotary_cos is not None:
        if k is None or rotary_cos.ndim != 2 or rotary_cos.shape != rotary_sin.shape:
            raise ValueError("Rotary embeddings require new KV and matching two-dimensional tables")
        if rotary_cos.size(1) % 8 or len(rotary_cos) < capacity:
            raise ValueError("Rotary dimension must be divisible by 16 and tables must cover the cache")
        if any(t.dtype != q.dtype or not t.is_contiguous() for t in (rotary_cos, rotary_sin)):
            raise ValueError("Rotary tables must be contiguous and match the query dtype")
    length_tensor = None if isinstance(cache_seqlens, int) else cache_seqlens
    for meta in (cache_batch_idx, cache_leftpad, length_tensor):
        if meta is None:
            continue
        if (
            not isinstance(meta, torch.Tensor) or meta.device != q.device
            or meta.dtype != torch.int32 or meta.shape != (batch,)
        ):
            raise ValueError("Cache lengths, padding and indices must be int32 vectors on the query device")
    slots = list(range(batch)) if cache_batch_idx is None else cache_batch_idx.tolist()
    left = [0] * batch if cache_leftpad is None else cache_leftpad.tolist()
    if cache_seqlens is None:
        cache_seqlens = capacity
    lengths = ([cache_seqlens] * batch if isinstance(cache_seqlens, int)
               else cache_seqlens.tolist())
    scale = dim ** -0.5 if softmax_scale is None else float(softmax_scale)
    softcap = float(softcap)
    append = 0 if k is None else k.size(1)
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
                _validate_cache_pages(table, page_size, len(k_cache), left[b], end)
            query, keys = q[b], None if k is None else k[b]
            if rotary_cos is not None:
                query = _apply_rotary_embedding(
                    query, rotary_cos, rotary_sin, begin, rotary_interleaved,
                    advance=causal or window_size != (-1, -1),
                )
                if append:
                    keys = _apply_rotary_embedding(
                        keys, rotary_cos, rotary_sin, begin, rotary_interleaved, advance=True,
                    )
            ids = None
            if topk_idx is not None:
                ids = topk_idx[b] if topk_idx.ndim == 4 else topk_idx[:, b * nq:(b + 1) * nq]
            mask, count = _pack_topk_mask(ids, nq, heads, end - left[b])
            params = _build_attention_parameters(query, k_cache, count, scale, softcap, 0., causal, window_size)
            plans.append((query.contiguous(), keys, table, mask, params, _get_alibi_slopes(alibi_slopes, b)))

        result = q.new_empty(q.shape)
        stats = q.new_empty((batch, nq, heads), dtype=torch.float32)
        for b, (query, keys, table, mask, params, bias) in enumerate(plans):
            slot = slots[b]
            key_cache = k_cache if table is not None else k_cache[slot]
            value_cache = v_cache if table is not None else v_cache[slot]
            begin, end = lengths[b], lengths[b] + append
            if append:
                _transfer_kv_cache(key_cache, table, begin, append, keys)
                _transfer_kv_cache(value_cache, table, begin, append, v[b])
            if table is None:
                read_k, read_v = key_cache[left[b]:end].contiguous(), value_cache[left[b]:end].contiguous()
            else:
                read_k = _transfer_kv_cache(key_cache, table, left[b], end - left[b])
                read_v = _transfer_kv_cache(value_cache, table, left[b], end - left[b])
            _run_sequence_attention(
                query, read_k, read_v, result[b], stats[b], mask, bias, params, num_splits=num_splits,
            )
        return (result, stats.transpose(1, 2)) if return_softmax_lse else result
