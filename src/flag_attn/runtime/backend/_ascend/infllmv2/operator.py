# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Packed Ascend prefill/decode with an exact all-block dense fallback."""

import math
from functools import lru_cache

import torch
import triton

from flag_attn.infllmv2.operator import InfLLMV2Config, _validate_packed_inputs

from . import forward
from .compression import (
    compress_pair,
    compress_pair_batch1,
    compress_pair_chunk,
    compress_pair_chunk_offsets,
    compress_pair_decode,
    snapshot_lengths_kernel,
)
from .forward import sparse_attention
from .fused_stage1_pool import (
    _stage1_decode_select_compact,
    stage1_pool,
    stage1_pool_cann,
    stage1_pool_select_cann,
    stage1_pool_select_chunk_bmm,
)


def _check_length_bounds(q, k, batch, max_q, max_k):
    total_q, total_k = q.shape[0], k.shape[0]
    if batch <= 0 or total_q > total_k or total_k > 2**31 - 1:
        raise ValueError("packed metadata requires a nonempty batch and bounded suffix lengths")
    if (total_q and not max_q <= total_q <= batch * max_q
            or total_k and not max_k <= total_k <= batch * max_k):
        raise ValueError("maximum sequence lengths must cover each sequence and fit the packed total")


def _launch_lengths_snapshot(q, k, cu_q, cu_k, max_q, max_k, *, decode, compression_offsets, geometry):
    batch = cu_q.numel() - 1
    safe_q, safe_k = torch.empty_like(cu_q), torch.empty_like(cu_k)
    valid = torch.empty((), dtype=torch.uint8, device=q.device)
    cu1, cu2 = compression_offsets if compression_offsets is not None else (None, None)
    snapshot_lengths_kernel[(1,)](
        None if decode else cu_q, cu_k, safe_q, safe_k, valid, cu1, cu2, q.shape[0], k.shape[0], max_q, max_k,
        BATCH=batch, BLOCK=max(8, triton.next_power_of_2(batch + 1)),
        WINDOW1=geometry[0], STRIDE1=geometry[1], WINDOW2=geometry[2], STRIDE2=geometry[3], num_warps=4,
    )
    return safe_q, safe_k, valid


def _validate_lengths(q, k, cu_q, cu_k, max_q, max_k, *, decode, compression_offsets, geometry=(32, 16, 128, 64)):
    safe_q, safe_k, valid = _launch_lengths_snapshot(
        q, k, cu_q, cu_k, max_q, max_k, decode=decode,
        compression_offsets=compression_offsets, geometry=geometry,
    )
    # Eager callers require a synchronous ValueError. Read one predicate
    # before launching consumers, never a cached or separately read Q/K pair.
    if not valid.item():
        raise ValueError("invalid cumulative lengths, maximum lengths or query suffix")
    return safe_q, safe_k


def _finish_lengths_validation(pending):
    # The pinned host flag starts at 2 and is replaced asynchronously by the
    # device predicate. Polling it keeps the consumer launch path free of a
    # stream synchronize while still raising ValueError before returning.
    host_valid = pending[1]
    spins = 0
    while host_valid.item() == 2:
        spins += 1
        if spins > 1_000_000:
            torch.npu.synchronize()
            break
    return bool(host_valid.item())


def _wait_lengths_validation(pending):
    if pending is not None:
        _finish_lengths_validation(pending)


@lru_cache(maxsize=32)
def _has_npu_op(device, name):
    import torch_npu

    return hasattr(torch_npu, name) and "910B" in torch.npu.get_device_name(device)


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

    return _has_npu_op(q.device, "npu_fused_infer_attention_score")


def _short_chunk_pipeline(q, k, v, cu_q, cu_k, max_q, max_k, scale):
    if q.shape[-1] == 128:
        scratch = torch.empty((16,), dtype=torch.int32, device=q.device)
        valid = torch.empty((), dtype=torch.uint8, device=q.device)
        safe_q, safe_k = scratch[0:2], scratch[4:6]
        cu1, cu2 = scratch[8:10], scratch[12:14]
        snapshot_lengths_kernel[(1,)](
            cu_q, cu_k, safe_q, safe_k, valid, cu1, cu2, q.shape[0], k.shape[0], max_q, max_k,
            BATCH=1, BLOCK=8, WINDOW1=32, STRIDE1=16, WINDOW2=128, STRIDE2=64, num_warps=4,
        )
        if not valid.item():
            raise ValueError("invalid cumulative lengths, maximum lengths or query suffix")
        k1, cu1, k2, cu2 = compress_pair_chunk_offsets(k, safe_k, max_k, (cu1, cu2))
        with torch.no_grad():
            selected = stage1_pool_select_chunk_bmm(q, k1, k2, max_q, max_k, scale, 1, 32)
    else:
        k1, k2, meta = compress_pair_chunk(k, cu_q, cu_k, max_q, max_k)
        if meta[16].item() != 1:
            raise ValueError("invalid cumulative lengths, maximum lengths or query suffix")
        safe_q, safe_k = meta[0:2], meta[4:6]
        cu1, cu2 = meta[8:10], meta[12:14]
        with torch.no_grad():
            pooled = stage1_pool(
                q, k1, k2, safe_q, cu1, cu2, safe_k, max_q, max_k, scale, True, 1, 32,
            )
            selected = forward.select_blocks(pooled, safe_q, 64, 64, safe_k, _max_q=max_q)
    from .paged import paged_inference_chunk

    return paged_inference_chunk(q, k, v, selected, max_q, max_k, scale)


def _sparse_pipeline(q, k, v, cu_q, cu_k, max_q, max_k, config, scale, compression_offsets, paired, precompressed=None):
    forward._check_sparse_head_dim(q.shape[-1])
    if config.topk > 2048 or config.topk & (config.topk - 1):
        raise ValueError("TopK must be a power of two no greater than 2048")
    paged = config.topk == 64 and max_k >= 4096 and _can_use_paged_inference(q, k, v, max_q, config)
    with torch.no_grad():
        # One pair of 2048-query chunks beyond the identity prefix
        # amortizes setup. The encoder reserves ten bits for block IDs.
        cann_topk = (
            paged and paired and cu_q.numel() == 2 and q.dtype == torch.bfloat16
            and max_q == max_k == q.shape[0] == k.shape[0]
            and 8192 <= max_q <= 65536 and max_q % 2048 == 0
        )
        split = (
            cann_topk and config.init_blocks == 1 and config.local_blocks == 32
            and q.shape[1] // k.shape[1] == 16
        )
        cann_stage = split and scale is None
        local_scale = q.shape[-1] ** -0.5 if scale is None else scale
        split_local = None
        if (
            split and q.shape[0] <= 8192 and -1.0 <= local_scale <= 1.0
            and not torch.npu.is_current_stream_capturing()
        ):
            # The shape-only local paged pass does not consume Stage 1
            # selection. On short sequences its device work hides the
            # following Stage 1/TopK host launches; the retained local
            # outputs stay small, while longer sequences were measured
            # slightly slower from the lifetime increase.
            from .paged import _split_local_stage

            split_local = _split_local_stage(q, k, v, local_scale)
        fused_decode = (
            paired
            and config.topk == 64
            and max_q == 1
            and config.block_size == 64
            and config.causal
            and q.dtype == torch.bfloat16
            and q.shape[0] == 1
            and q.shape[0] == cu_q.numel() - 1
            and q.shape[1] // k.shape[1] <= 16
            and q.shape[-1] in (64, 128)
            and 4096 <= max_k <= 65536
        )
        stage1_flags = None
        if fused_decode:
            if precompressed is not None:
                keys, coarse_extent = precompressed
            else:
                keys, coarse_extent = compress_pair_decode(k, cu_k, max_k, compression_offsets)
        elif precompressed is not None:
            k1, cu1, k2, cu2 = precompressed
        elif paired:
            k1, cu1, k2, cu2 = compress_pair(k, cu_k, max_k, compression_offsets)
        else:
            k1, cu1 = forward.compress_k(
                k, cu_k, config.k1_kernel_size, config.k1_stride, _max_k=max_k, _offsets=compression_offsets[0],
            )
            k2, cu2 = forward.compress_k(
                k, cu_k, config.k2_kernel_size, config.k2_stride, _max_k=max_k, _offsets=compression_offsets[1],
            )
        if cann_stage:
            if max_q <= 8192:
                # A single 4096-query chunk has no later chunk to overlap.
                pooled, stage1_flags = stage1_pool_cann(q, k1, k2, cu_q, cu1, cu2, cu_k, return_flags=True)
                selected = forward.select_blocks_cann(pooled, force_window=True)
            else:
                selected, stage1_flags = stage1_pool_select_cann(
                    q, k1, k2, cu_q, cu1, cu2, cu_k, force_window=True,
                )
        elif fused_decode:
            selected = _stage1_decode_select_compact(
                q, keys, coarse_extent, cu_q, cu_k, max_k, scale,
                config.init_blocks, config.local_blocks,
            )
        elif (
            paired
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
        if not fused_decode:
            if cann_topk:
                if not cann_stage:
                    selected = forward.select_blocks_cann(pooled, force_window=cann_stage)
            else:
                selected = forward.select_blocks(pooled, cu_q, config.topk, config.block_size, cu_k, _max_q=max_q)
    # The selector produces increasing distinct IDs with padding at the end.
    if paged:
        from .paged import paged_inference

        return paged_inference(
            q, k, v, selected, cu_q, cu_k, max_q, scale, split=split, q_flags=stage1_flags,
            _local=split_local,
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
    forward._check_heads(q, k)
    forward._check_block_size(config.block_size)
    forward._check_key_tile(config.block_size, q.shape[-1])
    if softmax_scale is not None and not math.isfinite(softmax_scale):
        raise ValueError("Ascend InfLLM-V2 requires a finite softmax_scale")
    _validate_packed_inputs(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
    forward._check_query_tile(q.shape[1], k.shape[1], q.shape[-1])
    forward._positive_ints(max_seqlen_q, max_seqlen_k, config.block_size, config.k1_kernel_size,
                           config.k2_kernel_size, config.k1_stride, config.k2_stride, config.topk)
    if config.block_size % config.k1_stride:
        raise ValueError("block_size must be a multiple of k1_stride")
    training = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))
    capturing = forward._capturing(q.device)
    if training:
        if capturing:
            raise ValueError("Ascend InfLLM-V2 training cannot be graph-captured")
        from .backward import _check_backward_tile

        _check_backward_tile(config.block_size, q.shape[-1])
    if capturing and (
        cu_seqlens_q.numel() != 2 or max_seqlen_q != q.shape[0] or max_seqlen_k != k.shape[0]
        or not 0 < max_seqlen_q <= max_seqlen_k < config.dense_len
    ):
        raise ValueError("NPU graph capture requires a single dense sequence with exact lengths")
    batch = cu_seqlens_q.numel() - 1
    _check_length_bounds(q, k, batch, max_seqlen_q, max_seqlen_k)
    dense = max_seqlen_k < config.dense_len
    if not dense:
        # A loose maximum can exceed the selector limit even if every real
        # sequence fits. The device check rejects only actual oversize rows.
        max_seqlen_k = min(max_seqlen_k, 4096 * config.block_size)
    compression_offsets = None
    geometry = (config.k1_kernel_size, config.k1_stride, config.k2_kernel_size, config.k2_stride)
    paired = not dense and geometry == (32, 16, 128, 64)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    cu_seqlens_q, cu_seqlens_k = cu_seqlens_q.contiguous(), cu_seqlens_k.contiguous()
    blocks = triton.cdiv(max_seqlen_k, config.block_size)
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    if capturing:
        # Capture is limited to a single dense suffix. Keep all addresses
        # shape-derived and recheck the supplied offsets on every replay.
        valid = (cu_seqlens_k[0] == 0) & (cu_seqlens_k[1] == max_seqlen_k)
        if not decode:
            valid &= (cu_seqlens_q[0] == 0) & (cu_seqlens_q[1] == max_seqlen_q)
        safe_q = torch.arange(2, device=q.device, dtype=torch.int32) * max_seqlen_q
        safe_k = torch.arange(2, device=q.device, dtype=torch.int32) * max_seqlen_k
        out, _ = forward.sparse_attention_forward(
            q, k, v, None, safe_q, safe_k, max_seqlen_q, config.block_size, softmax_scale,
            config.causal, store_lse=False, dense=True, dense_blocks=blocks,
            selection_is_compact=True, _validated=True,
        )
        return torch.where(valid, out, float("nan"))
    if (
        dense and not training and config.causal and config.block_size == 64 and batch == 1
        and max_seqlen_q == q.shape[0] >= 128 and max_seqlen_k == k.shape[0]
        and k.shape[1] <= 2 and q.shape[1] // k.shape[1] <= 16
        and q.shape[-1] in (64, 128) and q.dtype in (torch.float16, torch.bfloat16)
        and blocks <= 32 and -1.0 <= scale <= 1.0 and _has_npu_op(q.device, "npu_fusion_attention")
    ):
        from .paged import dense_inference

        return dense_inference(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, scale, config.block_size, blocks)
    # Short suffix chunks repeat Stage1/Pool over a tiny query block. Use a
    # compact single-sequence route (shape-derived bounds after validation,
    # fused compression/page preparation, BMM Stage1 for D128 and a host-gated
    # native retry for exceptional BF16 values) and keep every other shape on
    # the general path.
    short_chunk = (
        not dense and not training and not decode and not capturing
        and paired and batch == 1
        and max_seqlen_q == q.shape[0] == 128 and max_seqlen_k == k.shape[0]
        and config.block_size == 64 and config.causal and config.topk == 64
        and config.init_blocks == 1 and config.local_blocks == 32
        and q.dtype == torch.bfloat16 and q.shape[1] == 32 and k.shape[1] == 2
        and q.shape[-1] in (64, 128)
        and max_seqlen_k % 64 == 0 and (max_seqlen_k - q.shape[0]) % 64 == 0
        and 4096 <= max_seqlen_k <= 65536
        and max_seqlen_k - q.shape[0] >= 4096
        and -1.0 <= scale <= 1.0
        and _can_use_paged_inference(q, k, v, max_seqlen_q, config)
    )
    if short_chunk:
        return _short_chunk_pipeline(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale,
        )
    if not dense:
        compression_offsets = tuple(torch.empty(cu_seqlens_k.shape, dtype=torch.int32, device=k.device) for _ in range(2))
    deferred = None
    precompressed = None
    if paired and not training and decode and batch == 1 and 32 <= max_seqlen_k == k.shape[0]:
        # Single-sequence decode validates its bounds inside the first
        # compression launch and publishes the safe offsets for consumers.
        safe_q = torch.empty_like(cu_seqlens_k)
        safe_k = torch.empty_like(cu_seqlens_k)
        valid = torch.empty((), dtype=torch.uint8, device=q.device)
        host_valid = torch.full((), 2, dtype=torch.uint8, pin_memory=True)
        fused_decode = (
            config.topk == 64
            and max_seqlen_q == 1
            and config.block_size == 64
            and config.causal
            and q.dtype == torch.bfloat16
            and q.shape[0] == 1
            and q.shape[0] == cu_seqlens_q.numel() - 1
            and q.shape[1] // k.shape[1] <= 16
            and q.shape[-1] in (64, 128)
            and 4096 <= max_seqlen_k <= 65536
        )
        precompressed = compress_pair_batch1(
            k, cu_seqlens_k, max_seqlen_k, compression_offsets, safe_q, safe_k, valid,
            head_major=fused_decode,
        )
        host_valid.copy_(valid, non_blocking=True)
        deferred = (valid, host_valid)
        cu_seqlens_q, cu_seqlens_k = safe_q, safe_k
    elif decode or training:
        host_valid = torch.full((), 2, dtype=torch.uint8, pin_memory=True)
        cu_seqlens_q, cu_seqlens_k, valid = _launch_lengths_snapshot(
            q, k, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, decode=decode,
            compression_offsets=compression_offsets, geometry=geometry,
        )
        host_valid.copy_(valid, non_blocking=True)
        deferred = (valid, host_valid)
    else:
        cu_seqlens_q, cu_seqlens_k = _validate_lengths(
            q,
            k,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            decode=decode,
            compression_offsets=compression_offsets,
            geometry=geometry,
        )
    try:
        if not q.numel():
            result = forward.empty_attention(q, k, v)
        elif dense:
            if blocks <= 64 and _can_use_paged_inference(q, k, v, max_seqlen_q, config):
                from .paged import paged_inference

                result = paged_inference(
                    q, k, v, None, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, softmax_scale,
                    dense_blocks=blocks,
                )
            elif not training:
                result, _ = forward.sparse_attention_forward(
                    q, k, v, None, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, config.block_size, softmax_scale,
                    config.causal, store_lse=False, dense=True, dense_blocks=blocks,
                    selection_is_compact=True, _validated=True,
                )
            else:
                selected = torch.arange(blocks, dtype=torch.int32, device=q.device)
                selected = selected.view(1, 1, blocks).expand(k.shape[1], q.shape[0], blocks).contiguous()
                result = sparse_attention(
                    q, k, v, selected, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, config.block_size, softmax_scale,
                    config.causal, dense=True, selection_is_compact=True,
                    _validated_max_k=max_seqlen_k,
                )
        else:
            result = _sparse_pipeline(
                q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, config, softmax_scale,
                compression_offsets, paired, precompressed=precompressed,
            )
    except BaseException:
        _wait_lengths_validation(deferred)
        raise
    if deferred is not None and not _finish_lengths_validation(deferred):
        raise ValueError("invalid cumulative lengths, maximum lengths or query suffix")
    return result


def infllmv2_decode(q, k_cache, v_cache, cu_seqlens_k, max_seqlen_k, *, config=None, softmax_scale=None):
    if q.ndim != 3 or q.shape[0] != cu_seqlens_k.numel() - 1:
        raise ValueError("decode q must have [batch, Hq, D] layout")
    # Decode derives Q offsets on device. The KV tensor also supplies their
    # structural shape, dtype and device to the shared dispatcher.
    return _attention(
        q, k_cache, v_cache, cu_seqlens_k, cu_seqlens_k, 1, max_seqlen_k, config, softmax_scale, decode=True,
    )
