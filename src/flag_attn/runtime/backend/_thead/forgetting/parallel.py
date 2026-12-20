# Copyright 2026 FlagOS Contributors
# Copyright 2023 BAAI
# SPDX-License-Identifier: Apache-2.0

"""T-Head inference-only ACP Forgetting Attention."""

import math
from functools import lru_cache
from typing import Literal, Optional, Union

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from flag_attn.forgetting.launch import record_launch
from flag_attn.forgetting.parallel import get_fwd_config


def maybe_contiguous(x):
    return x.contiguous() if x.stride(-1) != 1 else x


@lru_cache(maxsize=128, typed=True)
def _scalar_threshold(device_index, stream_id, batch, heads, value):
    """Reuse immutable scalar parameters; never retain caller tensors.

    The stream identity is part of the key so a cached allocation is only
    consumed on the stream that initialized it, without cross-stream waits.
    """
    scalar = torch.tensor(value, dtype=torch.float32, device=torch.device("cuda", device_index))
    return scalar.broadcast_to((batch, heads))


def _validate_inputs(q, k, v, log_fgate, head_first, sm_scale, adaptive_threshold):
    if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError("q/k/v must be rank four and K/V shapes must match")
    device, dtype = q.device, q.dtype
    if device.type == "cpu" or dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError("require accelerator BF16/FP16 inputs")
    if k.device != device or v.device != device or k.dtype != dtype or v.dtype != dtype:
        raise ValueError("q/k/v must have the same dtype and device")

    if head_first:
        batch, heads, query_len, dim = q.shape
        kv_batch, kv_heads, kv_len, kv_dim = k.shape
        expected_gate = (batch, heads, kv_len)
    else:
        batch, query_len, heads, dim = q.shape
        kv_batch, kv_len, kv_heads, kv_dim = k.shape
        expected_gate = (batch, kv_len, heads)
    if dim not in (16, 32, 60, 64, 100, 128) or kv_dim != dim:
        raise ValueError("require matching supported q/k/v head dimensions")
    if kv_heads <= 0 or heads % kv_heads:
        raise ValueError("query heads must be a positive multiple of key/value heads")
    if batch <= 0 or heads <= 0 or kv_batch != batch or not 0 < query_len <= kv_len:
        raise ValueError("require 0 < M <= N and matching positive batch/head sizes")
    if log_fgate.shape != expected_gate or log_fgate.dtype != torch.float32 or log_fgate.device != device:
        raise ValueError("gate must have the matching FP32 shape and device")
    if sm_scale is not None and (not isinstance(sm_scale, (int, float)) or not math.isfinite(sm_scale)):
        raise ValueError("scale must be a finite scalar")
    if isinstance(adaptive_threshold, (int, float)) and (
        not math.isfinite(adaptive_threshold) or adaptive_threshold > 0
    ):
        raise ValueError("require a finite nonpositive scalar ACP threshold")
    return batch, heads, query_len, kv_len, dim, kv_heads


@torch.no_grad()
def forgetting_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_fgate: torch.Tensor,
    *,
    head_first: bool = False,
    seq_start: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    adaptive_threshold: Optional[Union[Literal["auto"], float, torch.Tensor]] = None,
):
    """Causal ACP forward with optional pruning and left padding.

    Inputs use BTHD (BHTD when head_first=True), FP16/BF16 Q/K/V and
    FP32 log gates. Query heads may group KV heads, D is one of
    16/32/60/64/100/128 and 0 < M <= N. Threshold accepts None
    (no pruning), "auto", or a value broadcastable to (batch, heads).
    Default scaling is 1/sqrt(D). Returns only the attention output.
    """
    b, h, m, n, d, kv_heads = _validate_inputs(q, k, v, log_fgate, head_first, sm_scale, adaptive_threshold)
    if not head_first:
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        log_fgate = log_fgate.transpose(1, 2)
    scale = 1.0 / math.sqrt(d) if sm_scale is None else sm_scale

    with torch.cuda.device(q.device):
        # Preserve scale and zero-pad feature lanes within kernel loads.
        original_d = d
        d = 1 << (d - 1).bit_length()
        # Decode reduces across the feature axis. Preserve its original lane
        # reduction layout for non-power-of-two D to keep bitwise semantics.
        padded_decode = m == 1 and d != original_d
        kernel_d = d if padded_decode else original_d
        if padded_decode:
            q, k, v = (F.pad(t, (0, d - original_d)) for t in (q, k, v))
        # Consecutive query heads address the same original KV head in the kernel.
        groups = h // kv_heads

        if adaptive_threshold is not None:
            if isinstance(adaptive_threshold, str):
                if adaptive_threshold != "auto":
                    raise ValueError('string threshold must be "auto"')
                max_q = torch.linalg.vector_norm(q, dim=-1).max(dim=-1).values
                max_k = torch.linalg.vector_norm(k, dim=-1).max(dim=-1).values
                if groups != 1:
                    # Expand only B x Hkv norms, never the full K/V tensors.
                    max_k = max_k.repeat_interleave(groups, dim=1)
                logit_upper_bound = max_q * max_k * scale
                adaptive_threshold = -(2 * logit_upper_bound + math.log(n)) - 10
            if isinstance(adaptive_threshold, (int, float)):
                stream_id = torch.cuda.current_stream(q.device).cuda_stream
                adaptive_threshold = _scalar_threshold(q.device.index, stream_id, b, h, adaptive_threshold)
            else:
                adaptive_threshold = torch.as_tensor(adaptive_threshold, dtype=torch.float32, device=q.device)
                adaptive_threshold = torch.broadcast_to(adaptive_threshold, (b, h))
                valid = torch.isfinite(adaptive_threshold) & (adaptive_threshold <= 0)
                if not valid.all().item():
                    raise ValueError("ACP thresholds must be finite and nonpositive")

        has_seq_start = seq_start is not None
        if has_seq_start:
            if seq_start.shape != (b,):
                raise ValueError("seq_start must have shape (batch,)")
            log_fgate = log_fgate.clone()
            mask = torch.arange(n, device=q.device)[None, None, :] < seq_start[:, None, None]
            log_fgate.masked_fill_(mask, 0.0)
        prefix = torch.cumsum(log_fgate, dim=-1, dtype=torch.float32)
        q, k, v = (maybe_contiguous(t) for t in (q, k, v))

        if m == 1:
            bm, bn, stages = 1, min(128, max(16, 1 << (n - 1).bit_length())), 1
            warps = 4
        else:
            # Match the reference tile boundaries for pruning and online softmax.
            bm, bn, stages, warps = get_fwd_config(b, h, m, n, d, True)
        grid = ((m + bm - 1) // bm, h, b)
        divisible_m, divisible_n = m % bm == 0, n % bn == 0
        prefix_strides = prefix.stride()
        threshold_strides = (0, 0) if adaptive_threshold is None else adaptive_threshold.stride()
        out = torch.empty_like(q)
        config = dict(
            PIPELINED=m > 1 and n > 128,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_DMODEL=d,
            ACTUAL_D=kernel_d,
            STAGES=stages,
            PRUNE_BLOCKS=1 << (((n + bn - 1) // bn - 1).bit_length()),
            HAS_SEQ_START=has_seq_start,
            SEQ_START_STRIDE=seq_start.stride(0) if has_seq_start else 0,
            IS_ADAPTIVE=adaptive_threshold is not None,
            DIVISIBLE_M=divisible_m,
            DIVISIBLE_N=divisible_n,
            num_warps=warps,
            num_stages=stages,
        )
        compiled = _fwd_kernel[grid](
            q,
            k,
            v,
            prefix,
            seq_start,
            adaptive_threshold,
            scale,
            out,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *prefix_strides,
            *threshold_strides,
            *out.stride(),
            m,
            n,
            n - m,
            groups,
            **config,
        )
        record_launch(_fwd_kernel, compiled, grid, config)
    if not head_first:
        out = out.transpose(1, 2)
    return out[..., :original_d].contiguous() if padded_decode else out


parallel_forgetting_attn = forgetting_attention


@triton.jit
def _load_gate_bits(ptr, valid):
    bits_ptr = ptr.to(tl.pointer_type(tl.uint16))
    low = tl.load(bits_ptr, mask=valid, other=0, cache_modifier=".ca").to(tl.uint32)
    high = tl.load(bits_ptr + 1, mask=valid, other=0, cache_modifier=".ca").to(tl.uint32)
    bits = low | (high << 16)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _fwd_kernel(
    Q,
    K,
    V,
    LOG_LAMBDA,
    SEQ_START,
    THRESHOLD,
    sm_scale,
    O,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qk,
    stride_kz,
    stride_kh,
    stride_kn,
    stride_kk,
    stride_vz,
    stride_vh,
    stride_vn,
    stride_vk,
    stride_log_lambda_z,
    stride_log_lambda_h,
    stride_log_lambda_n,
    stride_threshold_z,
    stride_threshold_h,
    stride_oz,
    stride_oh,
    stride_om,
    stride_ok,
    M,
    N,
    P_SEQ,
    num_groups,
    PIPELINED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    PRUNE_BLOCKS: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    ACTUAL_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGES: tl.constexpr,
    HAS_SEQ_START: tl.constexpr,
    SEQ_START_STRIDE: tl.constexpr,
    IS_ADAPTIVE: tl.constexpr,
    DIVISIBLE_M: tl.constexpr,
    DIVISIBLE_N: tl.constexpr,
):
    input_dtype = Q.dtype.element_ty
    start_m = tl.program_id(0)
    off_h = tl.program_id(1)
    off_z = tl.program_id(2)
    log2e: tl.constexpr = 1.4426950408889634
    qk_scale = sm_scale * log2e
    off_hk = off_h // num_groups
    Q += off_z * stride_qz + off_h * stride_qh
    K += off_z * stride_kz + off_hk * stride_kh
    V += off_z * stride_vz + off_hk * stride_vh
    LOG_LAMBDA += off_z * stride_log_lambda_z + off_h * stride_log_lambda_h
    O += off_z * stride_oz + off_h * stride_oh
    offs_m_base = tl.arange(0, BLOCK_M)
    offs_m = start_m * BLOCK_M + offs_m_base
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_DMODEL)
    q_ptrs = Q + (offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk)
    log_lambda_out_ptrs = LOG_LAMBDA + (P_SEQ + offs_m) * stride_log_lambda_n
    o_ptrs = O + (offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok)
    m_i = tl.full([BLOCK_M], value=-float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)
    if DIVISIBLE_M:
        log_lambda_out = tl.load(log_lambda_out_ptrs, cache_modifier=".ca")
    else:
        mask_m = offs_m < M
        log_lambda_out = tl.load(log_lambda_out_ptrs, mask=mask_m, cache_modifier=".ca")
    hi = tl.minimum(N, P_SEQ + (start_m + 1) * BLOCK_M)
    offs_n_init = offs_n_base
    if HAS_SEQ_START:
        SEQ_START += off_z * SEQ_START_STRIDE
        seq_start = tl.load(SEQ_START)
        lo = tl.minimum(seq_start, hi)
    else:
        lo = 0
        seq_start = 0
    if IS_ADAPTIVE:
        threshold = tl.load(THRESHOLD + off_z * stride_threshold_z + off_h * stride_threshold_h)
        anchor = tl.load(LOG_LAMBDA + (P_SEQ + start_m * BLOCK_M) * stride_log_lambda_n)
        if BLOCK_M == 1:
            # Preserve the original decode search order while fusing its
            # result into attention instead of passing a scratch tensor.
            scan_start = 0
            scan_end = tl.minimum(BLOCK_N - 1, N - 1)
            endpoint = tl.load(LOG_LAMBDA + scan_end * stride_log_lambda_n)
            while (scan_start + BLOCK_N < N) & (anchor - endpoint < threshold):
                scan_start += BLOCK_N
                scan_end = tl.minimum(scan_start + BLOCK_N - 1, N - 1)
                endpoint = tl.load(LOG_LAMBDA + scan_end * stride_log_lambda_n)
            lo = tl.maximum(scan_start, lo)
        else:
            # Compare block endpoints in parallel; only nonpositive log gates are
            # valid, so the retained region is contiguous in prefix order.
            block_ids = tl.arange(0, PRUNE_BLOCKS)
            valid_blocks = block_ids < (N + BLOCK_N - 1) // BLOCK_N
            key_pos = tl.minimum((block_ids + 1) * BLOCK_N - 1, N - 1)
            endpoints = tl.load(LOG_LAMBDA + key_pos * stride_log_lambda_n, mask=valid_blocks, other=0)
            first = tl.sum((valid_blocks & (anchor - endpoints < threshold)).to(tl.int32), 0)
            lo = tl.maximum(first * BLOCK_N, lo)
    lo = lo // BLOCK_N * BLOCK_N
    offs_n_init += lo
    k_ptrs = K + (offs_k[:, None] * stride_kk + offs_n_init[None, :] * stride_kn)
    v_ptrs = V + (offs_n_init[:, None] * stride_vn + offs_k[None, :] * stride_vk)
    log_lambda_in_ptrs = LOG_LAMBDA + offs_n_init * stride_log_lambda_n
    for start_n in tl.range(lo, hi, BLOCK_N, num_stages=STAGES, disable_licm=True):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_n = start_n + offs_n_base
        mask_q = offs_k[None, :] < ACTUAL_D
        if not DIVISIBLE_M:
            mask_q = mask_q & mask_m[:, None]
        if PIPELINED and ACTUAL_D == BLOCK_DMODEL:
            mask_q = mask_q & (P_SEQ + offs_m[:, None] >= start_n)
        q = tl.load(q_ptrs, mask=mask_q, other=0, cache_modifier=".ca")
        valid_n = tl.full((BLOCK_N,), True, tl.int1) if DIVISIBLE_N else offs_n < N
        k = tl.load(k_ptrs, mask=(offs_k[:, None] < ACTUAL_D) & valid_n[None, :], other=0, cache_modifier=".ca")
        mask_v = valid_n[:, None] & (offs_k[None, :] < ACTUAL_D)
        if PIPELINED:
            log_lambda_in = _load_gate_bits(log_lambda_in_ptrs, valid_n)
        else:
            v = tl.load(v_ptrs, mask=mask_v, other=0, cache_modifier=".ca")
            log_lambda_in = tl.load(log_lambda_in_ptrs, mask=valid_n, other=0, cache_modifier=".ca")
        if BLOCK_M > 1:
            s = tl.dot(q, k, input_precision="ieee") * qk_scale
        else:
            qk = q.T.to(tl.float32) * k.to(tl.float32)
            s = tl.sum(qk, axis=0, keep_dims=True) * qk_scale
        decay_bias = log_lambda_out[:, None] - log_lambda_in[None, :]
        if PIPELINED:
            s = tl.fma(decay_bias, log2e, s)
        else:
            s += decay_bias * log2e
        if not DIVISIBLE_N:
            s = tl.where(valid_n[None, :], s, float("-inf"))
        causal_mask = P_SEQ + offs_m[:, None] >= offs_n[None, :]
        s = tl.where(causal_mask, s, float("-inf"))
        if HAS_SEQ_START:
            s = tl.where(offs_n[None, :] >= seq_start, s, float("-inf"))
        m_i_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2(m_i - m_i_new)
        p = tl.math.exp2(s - m_i_new[:, None])
        p_sum = tl.sum(p, 1)
        if PIPELINED:
            v = tl.load(v_ptrs, mask=mask_v, other=0, cache_modifier=".ca")
        acc *= alpha[:, None]
        if BLOCK_M > 1:
            acc += tl.dot(p.to(input_dtype), v, input_precision="ieee")
        else:
            acc += tl.sum(p.T * v, axis=0, keep_dims=True)
        l_i = l_i * alpha + p_sum
        m_i = m_i_new
        k_ptrs += BLOCK_N * stride_kn
        v_ptrs += BLOCK_N * stride_vn
        log_lambda_in_ptrs += BLOCK_N * stride_log_lambda_n
    if HAS_SEQ_START:
        is_empty_line = offs_m + P_SEQ < seq_start
        acc = tl.where(is_empty_line[:, None], 0.0, acc * (1.0 / l_i[:, None]))
    else:
        acc = acc * (1.0 / l_i[:, None])
    if DIVISIBLE_M:
        tl.store(o_ptrs, acc.to(input_dtype), mask=offs_k[None, :] < ACTUAL_D, cache_modifier=".cg")
    else:
        tl.store(o_ptrs, acc.to(input_dtype), mask=mask_m[:, None] & (offs_k[None, :] < ACTUAL_D), cache_modifier=".cg")
