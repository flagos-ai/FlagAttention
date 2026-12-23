# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""Ascend launchers for packed InfLLM-V2."""

import math
import threading
from itertools import accumulate, pairwise

import torch
import triton

from .compression import compress_k_kernel, compression_capacity
from .kernels import (
    attention_kernel,
    encode_cann_topk_kernel,
    paged_retry_attention_kernel,
    pool_scores_kernel,
    select_blocks_persistent_kernel,
    stage1_kernel,
)

# Explicit paged-retry workspace is owned by Python per device, stream and
# shape. Same-stream launches execute in order, so a buffer cannot be reused
# while its previous kernel is still running; other streams get separate
# buffers and no allocator-owned temporary crosses an asynchronous launch.
_PAGED_WORKSPACE_CACHE = {}
_PAGED_WORKSPACE_LOCK = threading.Lock()


def _paged_workspace(device, dtype, store_numel, control_numel):
    stream_id = torch.npu.current_stream(device).npu_stream
    key = (device.index, stream_id, dtype, store_numel, control_numel)
    with _PAGED_WORKSPACE_LOCK:
        workspace = _PAGED_WORKSPACE_CACHE.get(key)
        if workspace is None:
            workspace = (
                torch.empty(store_numel, dtype=dtype, device=device),
                torch.empty(control_numel, dtype=torch.float32, device=device),
            )
            _PAGED_WORKSPACE_CACHE[key] = workspace
        return workspace


def _check(*tensors):
    for tensor in tensors:
        if tensor.device.type != "npu" or tensor.device != tensors[0].device:
            raise ValueError("Ascend InfLLM-V2 requires NPU tensors")
        if not tensor.is_contiguous():
            raise ValueError("InfLLM-V2 Triton kernels require contiguous tensors")


def _capturing(device):
    if device.type != "npu" or device.index != torch.npu.current_device():
        raise ValueError("Ascend InfLLM-V2 requires inputs on the current NPU")
    return torch.npu.is_current_stream_capturing()


def _positive_ints(*values):
    if any(value.__class__ is not int or not 0 < value <= 2**31 - 1 for value in values):
        raise ValueError("lengths, windows, strides and block sizes must be positive int32 values")


def _check_heads(q, k):
    if q.ndim != 3 or k.ndim != 3 or min(*q.shape[1:], *k.shape[1:]) <= 0:
        raise ValueError("packed inputs require positive head counts and head dimensions")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("attention requires floating-point inputs")


# A query tile is padded to at least 16 rows and to the GQA group size. A
# larger tile overflows the AIV UB during compilation (64x128 and 32x256 were
# measured) and traps the AICore in the backward kernels, so reject the
# unsupported envelope before any launch.
_MAX_QUERY_TILE = 32
_MAX_QUERY_TILE_ELEMS = 4096
_MAX_SPARSE_HEAD_DIM = 128
# The forward K/V tile is block_size x next_pow2(head_dim); the gather tile is
# batched to at most this many elements in sparse_attention_forward.
_MAX_KEY_TILE_ELEMS = 16384


def _check_query_tile(hq, hkv, d):
    block_m = max(16, triton.next_power_of_2(hq // hkv))
    block_d = triton.next_power_of_2(d)
    if block_m > _MAX_QUERY_TILE or block_m * block_d > _MAX_QUERY_TILE_ELEMS:
        raise ValueError(
            "Ascend InfLLM-V2 supports at most a 32-row query tile and 4096 "
            f"query-tile elements: Hq={hq}, Hkv={hkv}, D={d} needs {block_m}x{block_d}. "
            "Use Hq/Hkv<=32 with D<=128, or Hq/Hkv<=16 with D<=256."
        )


def _check_sparse_head_dim(d):
    if d > _MAX_SPARSE_HEAD_DIM:
        raise ValueError(
            "Ascend InfLLM-V2 sparse selection supports head dimensions up to "
            f"128; got D={d}. Use the dense path for larger head dimensions."
        )


def _check_block_size(block_size):
    _positive_ints(block_size)
    if block_size & (block_size - 1):
        raise ValueError("block_size must be a positive power of two")


def _check_key_tile(block_size, d):
    # ranks_per_tile can only batch ranks when the base tile already fits; a
    # base tile above the budget cannot be shrunk by lowering ranks_per_tile.
    block_d = triton.next_power_of_2(d)
    if block_size * block_d > _MAX_KEY_TILE_ELEMS:
        raise ValueError(
            "Ascend InfLLM-V2 forward supports K/V tiles up to 16384 elements: "
            f"block_size={block_size} with head_dim={d} needs {block_size}x{block_d}. "
            "Use block_size=64 with head_dim<=256, or block_size=128 with head_dim<=128."
        )


def _lengths(cu, total, maximum=None):
    if cu.dtype != torch.int32:
        raise TypeError("cumulative lengths must be int32")
    if cu.ndim != 1 or cu.numel() < 2:
        raise ValueError("cu_seqlens must be a one-dimensional batch + 1 tensor")
    if _capturing(cu.device):
        raise ValueError("packed metadata cannot be read during NPU graph capture")
    # Graph replay and writes through separate storage aliases can update
    # these bounds without incrementing the tensor's version counter.
    bounds = cu.detach().cpu().tolist()
    if bounds[0] != 0 or bounds[-1] != total:
        raise ValueError(f"cu_seqlens must start at zero and end at the packed token count {total}")
    lengths = [end - start for start, end in pairwise(bounds)]
    if min(lengths) < 0:
        raise ValueError("cu_seqlens must be non-decreasing")
    if maximum is not None and total and not max(lengths) <= maximum <= total:
        raise ValueError("maximum sequence lengths must cover each sequence and fit the packed total")
    return lengths


def _packed_lengths(q, k, cu_q, cu_k, max_q, max_k=None):
    q_lengths = _lengths(cu_q, q.shape[0], max_q)
    if cu_q is cu_k and q.shape[0] == k.shape[0] and max_q == max_k:
        return max(q_lengths)
    k_lengths = _lengths(cu_k, k.shape[0], max_k)
    if len(q_lengths) != len(k_lengths) or any(a > b for a, b in zip(q_lengths, k_lengths)):
        raise ValueError("each query sequence must be a suffix of its KV sequence")
    return max(k_lengths)


def _check_sparse(q, k, v, selected, cu_q, cu_k, max_q, block_size):
    from flag_attn.infllmv2.operator import _validate_packed_inputs

    _check(q, k, v, selected, cu_q, cu_k)
    _check_heads(q, k)
    _positive_ints(max_q, block_size)
    _validate_packed_inputs(q, k, v, cu_q, cu_k, max_q, max(1, k.shape[0]))
    if selected.ndim != 3 or selected.shape[:2] != (k.shape[1], q.shape[0]) or not selected.shape[2]:
        raise ValueError("selected_blocks must have [Hkv, total_q_tokens, topk] layout with positive topk")
    if selected.dtype != torch.int32:
        raise TypeError("selected_blocks must be int32")
    if block_size * selected.shape[2] > 2**31 - 1:
        raise ValueError("selection exceeds the 32-bit token range")


def _query_grid(max_q, heads, batch, vector=False):
    utility = triton.runtime.driver.active.utils
    cores = utility.get_aivector_core_num() if vector else utility.get_aicore_num()
    return max(1, min(max_q, cores // (heads * batch))), heads, batch


def compress_k(k, cu_seqlens_k, kernel_size, stride, *, _lengths_k=None, _max_k=None, _offsets=None):
    _check(k, cu_seqlens_k)
    _positive_ints(kernel_size, stride)
    if k.ndim != 3 or min(k.shape[1:]) <= 0 or not k.is_floating_point():
        raise ValueError("compress_k requires floating-point [tokens, heads, head_dim] keys")
    if k.numel() > 2**31 - 1:
        raise ValueError("Ascend InfLLM-V2 generic compression requires 32-bit element offsets")
    batch = cu_seqlens_k.numel() - 1
    if _offsets is None:
        lengths = _lengths(cu_seqlens_k, k.shape[0]) if _lengths_k is None else _lengths_k
        counts = [max(0, (length - kernel_size) // stride + 1) for length in lengths]
        count, total = max(counts), sum(counts)
        cu_out = torch.tensor([0, *accumulate(counts)], dtype=torch.int32, device=k.device)
    else:
        cu_out = _offsets
        count, total = compression_capacity(k.shape[0], _max_k, batch, kernel_size, stride)
    if count * batch * k.shape[1] > 2**31 - 1:
        raise ValueError("compression grid exceeds 32-bit indexing")
    out = torch.empty((total, k.shape[1], k.shape[2]), dtype=k.dtype, device=k.device)
    if total:
        compress_k_kernel[count, k.shape[1], cu_seqlens_k.numel() - 1](
            k,
            out,
            cu_seqlens_k,
            cu_out,
            hkv=k.shape[1],
            d=k.shape[2],
            kernel_size=kernel_size,
            stride=stride,
            block_window=triton.next_power_of_2(kernel_size),
            block_d=triton.next_power_of_2(k.shape[2]),
            num_warps=4,
        )
    return out, cu_out


def stage1(
    q,
    k1,
    k2,
    cu_seqlens_q,
    cu_seqlens_k1,
    cu_seqlens_k2,
    max_seqlen_q,
    k1_stride=16,
    k2_stride=64,
    softmax_scale=None,
    causal=True,
    cu_seqlens_k=None,
    *,
    _max_k1=None,
):
    cu_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    _check(q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, cu_k)
    total_q, hq, d = q.shape
    hkv = k1.shape[1]
    if not hkv or hq % hkv or k1.shape[1:] != k2.shape[1:] or d != k1.shape[2]:
        raise ValueError("number of query heads must be divisible by KV heads")
    if _capturing(q.device):
        raise ValueError("stage1 does not support graph capture")
    if _max_k1 is None:
        _lengths(cu_seqlens_q, total_q, max_seqlen_q)
        _lengths(cu_seqlens_k1, k1.shape[0])
        _lengths(cu_seqlens_k2, k2.shape[0])
        if any(cu.numel() != cu_seqlens_q.numel() for cu in (cu_seqlens_k1, cu_seqlens_k2)):
            raise ValueError("compression metadata must match the query batch")
    n1 = int((cu_seqlens_k1[1:] - cu_seqlens_k1[:-1]).max().item()) if _max_k1 is None else _max_k1
    out = torch.zeros((hkv, total_q, n1), dtype=q.dtype, device=q.device)
    if n1:
        grid = _query_grid(max_seqlen_q, hkv, cu_seqlens_q.numel() - 1)
        stage1_kernel[grid](
            q,
            k1,
            k2,
            out,
            cu_seqlens_q,
            cu_seqlens_k1,
            cu_seqlens_k2,
            hq=hq,
            hkv=hkv,
            group=hq // hkv,
            d=d,
            total_q=total_q,
            max_k1=n1,
            scale=d ** (-0.5) if softmax_scale is None else softmax_scale,
            k1_stride=k1_stride,
            k2_stride=k2_stride,
            causal=causal,
            block_q=1,
            block_g=max(16, triton.next_power_of_2(hq // hkv)),
            block_d=triton.next_power_of_2(d),
            block_n=128,
            num_warps=4,
            num_stages=2,
            max_q=max_seqlen_q,
        )
    return out


def pool_scores(
    score,
    cu_seqlens_q,
    cu_seqlens_k1,
    max_seqlen_q,
    kernel_size=32,
    kernel_stride=16,
    block_size=64,
    init_blocks=1,
    local_blocks=32,
    cu_seqlens_k=None,
    max_seqlen_k=None,
    *,
    _valid_only=False,
):
    cu_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    max_k = max_seqlen_q if max_seqlen_k is None else max_seqlen_k
    _check(score, cu_seqlens_q, cu_seqlens_k1, cu_k)
    hkv, total_q, n1 = score.shape
    if not _valid_only:
        _lengths(cu_seqlens_q, total_q, max_seqlen_q)
        for cu in (cu_k, cu_seqlens_k1):
            if cu.ndim != 1 or cu.numel() != cu_seqlens_q.numel() or cu.dtype != torch.int32:
                raise ValueError("KV metadata must match the query batch")
        lengths = _lengths(cu_seqlens_k1, int(cu_seqlens_k1[-1].item()))
        if max(lengths) > n1:
            raise ValueError("compressed sequence exceeds the score width")
    nb = math.ceil(max_k / block_size)
    out = torch.empty((hkv, total_q, nb), dtype=score.dtype, device=score.device)
    if nb:
        grid = _query_grid(max_seqlen_q, hkv, cu_seqlens_q.numel() - 1, vector=True)
        pool_scores_kernel[grid](
            score,
            out,
            cu_seqlens_q,
            cu_seqlens_k1,
            cu_k,
            total_q,
            n1,
            nb,
            block_size=block_size,
            block_stride=block_size // kernel_stride,
            pool_window=kernel_size // kernel_stride + block_size // kernel_stride - 1,
            pad=kernel_size // kernel_stride - 1,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            block_b=triton.next_power_of_2(nb),
            valid_only=_valid_only,
            num_warps=4,
            max_q=max_seqlen_q,
        )
    return out


def select_blocks(block_score, cu_seqlens_q, topk, block_size=64, cu_seqlens_k=None, *, _max_q=None):
    cu_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    _check(block_score, cu_seqlens_q, cu_k)
    hkv, total_q, nb = block_score.shape
    if _capturing(block_score.device):
        raise ValueError("selection does not support graph capture")
    if _max_q is None:
        _max_q = max(_lengths(cu_seqlens_q, total_q))
        if cu_k.numel() != cu_seqlens_q.numel() or cu_k.ndim != 1 or cu_k.dtype != torch.int32:
            raise ValueError("KV metadata must match the query batch")
    if nb > 4096:
        raise ValueError("TopK currently supports at most 4096 KV blocks")
    if topk <= 0 or topk > 2048 or topk & topk - 1 != 0:
        raise ValueError("TopK must be a power of two no greater than 2048")
    shape = (hkv, total_q, topk)
    if not nb:
        return torch.full(shape, -1, dtype=torch.int32, device=block_score.device)
    # Each packed query row is produced by exactly one program, including
    # the rows that contain only padding.
    out = torch.empty(shape, dtype=torch.int32, device=block_score.device)
    max_q = _max_q
    grid = _query_grid(max_q, hkv, cu_seqlens_q.numel() - 1, vector=True)
    select_blocks_persistent_kernel[grid](
        block_score, out, cu_seqlens_q, cu_k, total_q, nb,
        block_size=block_size, topk=topk, block_b=max(64, triton.next_power_of_2(nb)),
        max_q=max_q, num_warps=4, num_stages=2,
    )
    return out


def select_blocks_cann(scores, *, force_window=False):
    hkv, total_q, width = scores.shape
    prefix = 64 * 64
    rows = total_q - prefix
    cores = triton.runtime.driver.active.utils.get_aivector_core_num()
    rank = torch.arange(64, device=scores.device, dtype=torch.int32)
    visible = torch.arange(prefix, device=scores.device, dtype=torch.int32) // 64 + 1
    identity = torch.where(rank < visible[:, None], rank, -1)
    if rows > 0 and total_q % 64 == 0 and width <= 1024 and total_q <= 65536:
        # Rows are ordered by causal position, so keys for early queries need
        # only a narrow width. Encoding and selecting each width band avoids
        # sorting mostly-zero padded columns.
        parts = [identity.expand(hkv, -1, -1)]
        start = prefix
        for band_width in (128, 192, 256, 384, 512, 768, 1024):
            if start >= total_q:
                break
            stop = min(total_q, band_width * 64)
            band_rows = stop - start
            keys = torch.empty((hkv, band_rows, band_width), device=scores.device, dtype=torch.float32)
            encode_cann_topk_kernel[(cores,)](
                scores, keys, total_q, start, band_rows, width, band_width, hkv, 4, force_window, num_warps=4,
            )
            # IDs are at most 1023, so FP32 ascending sort preserves them exactly.
            indices = keys.topk(64, sorted=False).indices.to(torch.float32).sort().values.to(torch.int32)
            parts.append(indices)
            start = stop
        return torch.cat(parts, dim=1)
    keys = torch.empty((hkv, rows, width), device=scores.device, dtype=torch.float32)
    encode_cann_topk_kernel[(cores,)](
        scores, keys, total_q, prefix, rows, width, width, hkv, 4, force_window, num_warps=4,
    )
    # IDs are at most 1023, so FP32 ascending sort preserves them exactly.
    indices = keys.topk(64, sorted=False).indices.to(torch.float32).sort().values.to(torch.int32)
    return torch.cat((identity.expand(hkv, -1, -1), indices), dim=1)


def sparse_attention_forward(
    q,
    k,
    v,
    selected_blocks,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    block_size=64,
    softmax_scale=None,
    causal=True,
    store_lse=True,
    *,
    dense=False,
    dense_blocks=None,
    out=None,
    exception_flags=None,
    exception_pages=None,
    exception_page_offsets=None,
    selection_is_compact=False,
    _validated=False,
):
    # Internal callers validate once at the public entry before dispatch.
    if not _validated:
        _check_block_size(block_size)
        _check_key_tile(block_size, q.shape[-1])
    if dense_blocks is None:
        if not _validated:
            _check_sparse(q, k, v, selected_blocks, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, block_size)
        topk = selected_blocks.shape[-1]
        selection_size = selected_blocks.numel()
    else:
        # The dense callers already validated the input and create block IDs
        # inside the kernel from the contiguous visible interval.
        topk = dense_blocks
        selection_size = 0
    total_q, hq, d = q.shape
    hkv = k.shape[1]
    if not _validated:
        _check_query_tile(hq, hkv, d)
        if dense_blocks is None and not dense:
            _check_sparse_head_dim(d)
    if out is not None:
        _check(q, out)
        if out.shape != q.shape or out.dtype != q.dtype:
            raise ValueError("output must match q")
    if not _validated:
        _packed_lengths(q, k, cu_seqlens_q, cu_seqlens_k, max_seqlen_q)
    if not q.numel() or not k.numel():
        if out is None:
            out = torch.zeros_like(q)
        else:
            out.zero_()
        lse = torch.full((total_q, hq), -torch.inf, dtype=torch.float32, device=q.device) if store_lse else out
        return out, lse
    if out is None:
        out = torch.empty_like(q)
    lse = torch.empty((total_q, hq), dtype=torch.float32, device=q.device) if store_lse else out
    # Batch selected ranks from the SAME query. Bound each K/V tile at 16K
    # elements so the enlarged Cube tile fits the local-memory budget.
    ranks_per_tile = 1
    # Short selections do not amortize the batched gather's wider vectors.
    if topk >= 64 and hq // hkv <= 16:
        ranks_per_tile = max(1, min(4 if d <= 64 else 2, 16384 // (block_size * triton.next_power_of_2(d))))
    value_scale = triton.next_power_of_2(max(1, block_size * topk)) if v.dtype == torch.bfloat16 else 1
    # For compact decode and the paged fallback, retry nonfinite BF16 output
    # inside the same program and preserve the finite channels.
    compact_decode = max_seqlen_q == 1 and selection_is_compact and not dense
    inline_retry = (exception_flags is not None or compact_decode) and value_scale > 1 and not store_lse
    if inline_retry:
        passes = ((value_scale, False),)
    else:
        passes = ((1, False), (value_scale, True)) if value_scale > 1 else ((1, False),)
    group = hq // hkv
    block_m = max(16, triton.next_power_of_2(group))
    block_d = triton.next_power_of_2(d)
    wide_offsets = max(q.numel(), k.numel(), selection_size) > 2**31 - 1
    scale = d ** (-0.5) if softmax_scale is None else softmax_scale
    batches = cu_seqlens_q.numel() - 1
    block_n = block_size * ranks_per_tile
    grid = _query_grid(max_seqlen_q, hkv, batches)
    # The paged exception retry is an explicit Cube/Vector kernel. Its
    # temporary buffers are passed as tensors and kept alive until the launch
    # event completes, so no implicit cross-core workspace is needed.
    explicit_paged = (
        exception_pages is not None and not store_lse and causal and not _capturing(q.device)
    )
    if explicit_paged:
        total_programs = grid[0] * grid[1] * grid[2]
        store, control = _paged_workspace(
            q.device,
            q.dtype,
            total_programs * ((block_m + 2 * block_n) * block_d + block_m * block_n),
            total_programs * (1 + block_m * (block_n + block_d)),
        )
    for scale_v, replay in passes:
        if explicit_paged and not replay:
            paged_retry_attention_kernel[grid](
                q,
                k,
                v,
                selected_blocks,
                out,
                lse,
                cu_seqlens_q,
                cu_seqlens_k,
                store,
                control,
                hq=hq,
                hkv=hkv,
                group=group,
                d=d,
                total_q=total_q,
                scale=scale,
                topk=topk,
                sparse_block=block_size,
                causal=causal,
                block_m=block_m,
                block_n=block_n,
                block_d=block_d,
                store_lse=False,
                ranks_per_tile=ranks_per_tile,
                dense=dense,
                selection_is_compact=selection_is_compact,
                wide_offsets=wide_offsets,
                exception_flags=exception_flags,
                flag_count=0 if exception_flags is None else exception_flags.numel(),
                exception_pages=exception_pages,
                exception_page_offsets=exception_page_offsets,
                value_scale=scale_v,
                replay=False,
                inline_retry=inline_retry,
                num_warps=4,
                num_stages=2,
                max_q=max_seqlen_q,
                disable_auto_inject_block_sync=True,
                disable_auto_cv_work_space_manage=True,
            )
        else:
            attention_kernel[grid](
                q,
                k,
                v,
                selected_blocks,
                out,
                lse,
                cu_seqlens_q,
                cu_seqlens_k,
                hq=hq,
                hkv=hkv,
                group=group,
                d=d,
                total_q=total_q,
                scale=scale,
                topk=topk,
                sparse_block=block_size,
                causal=causal,
                block_m=block_m,
                block_n=block_n,
                block_d=block_d,
                store_lse=store_lse and not replay,
                ranks_per_tile=ranks_per_tile,
                dense=dense,
                selection_is_compact=selection_is_compact,
                wide_offsets=wide_offsets,
                exception_flags=exception_flags,
                flag_count=0 if exception_flags is None else exception_flags.numel(),
                exception_pages=exception_pages,
                exception_page_offsets=exception_page_offsets,
                value_scale=scale_v,
                replay=replay,
                inline_retry=inline_retry,
                num_warps=4,
                num_stages=2,
                max_q=max_seqlen_q,
            )
    return out, lse


def _attached_forward(ctx, q, k, v, selected, cu_q, cu_k, max_q, block_size, scale, causal, max_k, **options):
    out, lse = sparse_attention_forward(
        q, k, v, selected, cu_q, cu_k, max_q, block_size, scale, causal, _validated=True, **options
    )
    ctx.save_for_backward(q, k, v, selected, out, lse, cu_q, cu_k)
    ctx.max_seqlen_q = max_q
    ctx.max_seqlen_k = max_k
    ctx.block_size = block_size
    ctx.softmax_scale = scale
    ctx.causal = causal
    return out


class _AscendSparseAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, selected, cu_q, cu_k, max_q, block_size, scale, causal, max_k):
        return _attached_forward(ctx, q, k, v, selected, cu_q, cu_k, max_q, block_size, scale, causal, max_k)

    @staticmethod
    def backward(ctx, dout):
        q, k, v, selected, out, lse, cu_q, cu_k = ctx.saved_tensors
        from .backward import sparse_backward

        dq, dk, dv = sparse_backward(
            q, k, v, out, dout.contiguous(), lse, selected, cu_q, cu_k,
            ctx.max_seqlen_q, ctx.block_size, ctx.softmax_scale, ctx.causal, _max_k=ctx.max_seqlen_k,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None


class _DenseAttentionFunction(_AscendSparseAttentionFunction):
    @staticmethod
    def forward(ctx, q, k, v, selected, cu_q, cu_k, max_q, block_size, scale, causal, max_k):
        return _attached_forward(
            ctx, q, k, v, selected, cu_q, cu_k, max_q, block_size, scale, causal, max_k,
            dense=True, selection_is_compact=True,
        )


class _CompactAttentionFunction(_AscendSparseAttentionFunction):
    @staticmethod
    def forward(ctx, q, k, v, selected, cu_q, cu_k, max_q, block_size, scale, causal, max_k):
        return _attached_forward(
            ctx, q, k, v, selected, cu_q, cu_k, max_q, block_size, scale, causal, max_k, selection_is_compact=True
        )


def sparse_attention(
    q,
    k,
    v,
    selected_blocks,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    block_size=64,
    softmax_scale=None,
    causal=True,
    *,
    dense=False,
    selection_is_compact=False,
    _validated_max_k=None,
):
    # The packed operator validates layouts and bounds before passing the
    # resolved maximum KV length here.
    if _validated_max_k is None:
        _check_block_size(block_size)
        _check_key_tile(block_size, q.shape[-1])
        _check_sparse(q, k, v, selected_blocks, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, block_size)
        _validated_max_k = _packed_lengths(q, k, cu_seqlens_q, cu_seqlens_k, max_seqlen_q)
        _check_query_tile(q.shape[1], k.shape[1], q.shape[-1])
        if not dense:
            _check_sparse_head_dim(q.shape[-1])
    if not q.numel():
        return empty_attention(q, k, v)
    args = (q, k, v, selected_blocks, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, block_size, softmax_scale, causal)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        from .backward import _check_backward_tile

        _check_backward_tile(block_size, q.shape[-1])
        if _capturing(q.device):
            raise ValueError("Ascend InfLLM-V2 training cannot be graph-captured")
        if max(q.numel(), k.numel(), selected_blocks.numel()) > 2**31 - 1:
            raise ValueError("Ascend InfLLM-V2 backward requires 32-bit element offsets")
        if dense:
            function = _DenseAttentionFunction
        elif selection_is_compact:
            function = _CompactAttentionFunction
        else:
            function = _AscendSparseAttentionFunction
        return function.apply(*args, _validated_max_k)
    return sparse_attention_forward(
        *args, store_lse=False, dense=dense, selection_is_compact=selection_is_compact, _validated=True
    )[0]


def empty_attention(q, k, v):
    out = torch.zeros_like(q)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        # Empty reductions preserve zero gradients without reading padded data.
        return out + q[:0].sum() + k[:0].sum() + v[:0].sum()
    return out
