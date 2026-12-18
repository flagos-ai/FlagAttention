# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import math

import torch
import triton
import triton.language as tl

from flag_attn.forgetting.launch import record_launch


@triton.jit
def _fwd_kernel(
    Q, K, V, LOG_LAMBDA, SEQ_START, START_INDEX, sm_scale, threshold,
    O,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_log_lambda_z, stride_log_lambda_h, stride_log_lambda_n,
    stride_start_index_z, stride_start_index_h, stride_start_index_mb,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, M, N, P_SEQ,
    num_groups,
    BLOCK_M: tl.constexpr, BLOCK_DMODEL: tl.constexpr, BLOCK_N: tl.constexpr, REAL_D: tl.constexpr,
    ACP_BLOCK_M: tl.constexpr, ACP_BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr, LARGER_M: tl.constexpr, HAS_SEQ_START: tl.constexpr,
    HEAD_MINOR: tl.constexpr, IS_ADAPTIVE: tl.constexpr, Q_TILES: tl.constexpr, K_TILES: tl.constexpr,
    DIVISIBLE_M: tl.constexpr, DIVISIBLE_N: tl.constexpr,
):
    input_dtype = Q.dtype.element_ty
    if HEAD_MINOR:
        off_h, start_m = tl.program_id(0), tl.program_id(1)
    else:
        start_m, off_h = tl.program_id(0), tl.program_id(1)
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
        # .ca also supports 4- and 8-byte async loads; .cg requires 16 bytes.
        q = tl.load(q_ptrs, mask=offs_k[None, :] < REAL_D, other=0, cache_modifier=".ca")
        log_lambda_out = tl.load(log_lambda_out_ptrs, cache_modifier=".ca")
    else:
        mask_m = offs_m < M
        q = tl.load(q_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < REAL_D), other=0, cache_modifier=".ca")
        log_lambda_out = tl.load(log_lambda_out_ptrs, mask=mask_m, cache_modifier=".ca")

    if IS_CAUSAL:
        hi = tl.minimum(N, P_SEQ + (start_m + 1) * BLOCK_M)
        if LARGER_M:
            hi = tl.maximum(0, hi)
    else:
        hi = N

    offs_n_init = offs_n_base

    if HAS_SEQ_START:
        SEQ_START += off_z
        seq_start = tl.load(SEQ_START)
        lo = tl.minimum(seq_start, hi)
    else:
        lo = 0
        seq_start = 0

    if K_TILES:
        # The serial ACP cursor never rewinds: use the smallest anchor seen so far.
        query_tiles = tl.arange(0, Q_TILES)
        anchor_group = start_m * BLOCK_M // ACP_BLOCK_M
        anchors = tl.load(
            LOG_LAMBDA + (P_SEQ + query_tiles * ACP_BLOCK_M) * stride_log_lambda_n,
            mask=query_tiles <= anchor_group, other=float("inf"),
        )
        anchor = tl.min(tl.where(anchors == anchors, anchors, float("inf")), 0)
        key_tiles = tl.arange(0, K_TILES)
        ends = tl.minimum((key_tiles + 1) * ACP_BLOCK_N, N) - 1
        end_values = tl.load(LOG_LAMBDA + ends * stride_log_lambda_n)
        skipped = anchor - end_values < threshold
        first = tl.min(tl.where(skipped, K_TILES, key_tiles), 0)
        start_index = first * ACP_BLOCK_N
        lo = tl.maximum(lo, start_index)
    elif IS_ADAPTIVE:
        START_INDEX += off_z * stride_start_index_z + off_h * stride_start_index_h + start_m * stride_start_index_mb
        start_index = tl.load(START_INDEX)
        lo = tl.maximum(start_index, lo)
    lo = (lo // BLOCK_N) * BLOCK_N
    offs_n_init += lo

    k_ptrs = K + (offs_k[:, None] * stride_kk + offs_n_init[None, :] * stride_kn)
    v_ptrs = V + (offs_n_init[:, None] * stride_vn + offs_k[None, :] * stride_vk)
    log_lambda_in_ptrs = LOG_LAMBDA + (offs_n_init * stride_log_lambda_n)
    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_n = start_n + offs_n_base

        if DIVISIBLE_N:
            k = tl.load(k_ptrs, mask=offs_k[:, None] < REAL_D, other=0, cache_modifier=".ca")
            v = tl.load(v_ptrs, mask=offs_k[None, :] < REAL_D, other=0, cache_modifier=".ca")
            log_lambda_in = tl.load(log_lambda_in_ptrs, cache_modifier=".ca")
        else:
            mask_n = offs_n < N
            k = tl.load(k_ptrs, mask=mask_n[None, :] & (offs_k[:, None] < REAL_D), other=0, cache_modifier=".ca")
            v = tl.load(v_ptrs, mask=mask_n[:, None] & (offs_k[None, :] < REAL_D), other=0, cache_modifier=".ca")
            log_lambda_in = tl.load(log_lambda_in_ptrs, mask=mask_n, cache_modifier=".ca")

        if BLOCK_M > 1:
            s = tl.dot(q, k, input_precision="ieee") * qk_scale
        else:
            s = tl.sum(q.T.to(tl.float32) * k.to(tl.float32), axis=0, keep_dims=True) * qk_scale
        decay_bias = log_lambda_out[:, None] - log_lambda_in[None, :]
        s += decay_bias * log2e

        if not DIVISIBLE_N:
            s = tl.where(mask_n[None, :], s, float("-inf"))
        if IS_ADAPTIVE and ACP_BLOCK_N < BLOCK_N:
            s = tl.where(offs_n[None, :] >= start_index, s, float("-inf"))
        if IS_CAUSAL:
            causal_mask = (P_SEQ + offs_m[:, None]) >= offs_n[None, :]
            s = tl.where(causal_mask, s, float("-inf"))
        if HAS_SEQ_START:
            s = tl.where(offs_n[None, :] >= seq_start, s, float("-inf"))

        m_i_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2((m_i - m_i_new))
        p = tl.math.exp2(s - m_i_new[:, None])

        p_sum = tl.sum(p, 1)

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

    if IS_CAUSAL and (LARGER_M or HAS_SEQ_START):
        is_empty_line = (offs_m + P_SEQ) < seq_start
        acc = tl.where(is_empty_line[:, None], 0.0, acc * (1.0 / l_i[:, None]))
    else:
        acc = acc * (1.0 / l_i[:, None])

    if DIVISIBLE_M:
        tl.store(o_ptrs, acc.to(input_dtype), mask=offs_k[None, :] < REAL_D, cache_modifier=".cg")
    else:
        tl.store(o_ptrs, acc.to(input_dtype), mask=mask_m[:, None] & (offs_k[None, :] < REAL_D), cache_modifier=".cg")


@triton.jit
def _find_start_index_kernel(
    LOG_LAMBDA,
    START_INDEX,
    THRESHOLD,
    stride_log_lambda_z, stride_log_lambda_h, stride_log_lambda_n,
    stride_start_index_z, stride_start_index_h, stride_start_index_mb,
    Z, H, M, N, P_SEQ,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ACP_BLOCK_M: tl.constexpr, ACP_BLOCK_N: tl.constexpr,
    DIVISIBLE_M: tl.constexpr, DIVISIBLE_N: tl.constexpr,
):
    off_h = tl.program_id(0)
    off_z = tl.program_id(1)

    LOG_LAMBDA += off_z * stride_log_lambda_z + off_h * stride_log_lambda_h
    START_INDEX += off_z * stride_start_index_z + off_h * stride_start_index_h
    start_index = 0

    start_index_ptr = START_INDEX

    threshold = THRESHOLD
    for start_m in range(0, M, BLOCK_M):
        start_m = tl.multiple_of(start_m, BLOCK_M)

        anchor_m = (start_m // ACP_BLOCK_M) * ACP_BLOCK_M
        log_lambda_out = tl.load(LOG_LAMBDA + (P_SEQ + anchor_m) * stride_log_lambda_n)

        offset_n = tl.minimum(N - 1, start_index + ACP_BLOCK_N - 1)
        log_lambda_in = tl.load(LOG_LAMBDA + offset_n * stride_log_lambda_n)
        decay = log_lambda_out - log_lambda_in

        while decay < threshold:
            start_index += ACP_BLOCK_N

            offset_n = tl.minimum(N - 1, start_index + ACP_BLOCK_N - 1)
            log_lambda_in = tl.load(LOG_LAMBDA + offset_n * stride_log_lambda_n)
            decay = log_lambda_out - log_lambda_in

        tl.store(start_index_ptr, start_index.to(START_INDEX.dtype.element_ty))
        start_index_ptr += stride_start_index_mb


def get_fwd_config(B, H, M, N, D, causal):
    """Share ACP groups between the MetaX kernel and its Triton reference."""
    assert causal, "Only causal attention is supported"
    if M == 1:
        return 1, min(128, max(16, triton.next_power_of_2(N))), 1, 4
    if D <= 64:
        return 64, 32, 1, 4
    return 128, 32, 1, 8


def parallel_forgetting_attn(
    q, k, v, log_fgate, *, head_first=False, seq_start=None,
    sm_scale=None, adaptive_threshold=None,
):
    """Forward causal gated attention; no automatic or tensor ACP thresholds."""
    if seq_start is not None:
        raise NotImplementedError("MetaX Forgetting Attention does not support seq_start")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, log_fgate)):
        raise NotImplementedError("MetaX Forgetting Attention is forward-only")
    if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError("require rank-four Q/K/V and identical K/V shapes")
    if not head_first:
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        if log_fgate.ndim != 3:
            raise ValueError("log_fgate must have rank three")
        log_fgate = log_fgate.transpose(1, 2)
    b, h, m, d = q.shape
    n, hk = k.shape[2], k.shape[1]
    if d not in (16, 32, 60, 64, 100, 128):
        raise ValueError("supported head dimensions are 16, 32, 60, 64, 100, 128")
    if b <= 0 or h <= 0 or hk <= 0 or h % hk or not 0 < m <= n or k.shape != (b, hk, n, d):
        raise ValueError("invalid batch, sequence, head grouping or feature dimensions")
    if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError("require C550 CUDA-compatible FP16/BF16 tensors")
    if any(x.device != q.device or x.dtype != q.dtype for x in (k, v)):
        raise ValueError("Q/K/V must share device and dtype")
    if log_fgate.shape != (b, h, n) or log_fgate.dtype != torch.float32 or log_fgate.device != q.device:
        raise ValueError("log_fgate must be same-device FP32 with matching batch, query heads and KV length")
    scale = 1.0 / math.sqrt(d) if sm_scale is None else sm_scale
    if not isinstance(scale, (float, int)) or not math.isfinite(scale):
        raise ValueError("sm_scale must be finite")
    if adaptive_threshold is not None and (
        not isinstance(adaptive_threshold, (float, int))
        or not math.isfinite(adaptive_threshold) or adaptive_threshold > 0
    ):
        raise NotImplementedError("adaptive_threshold must be None or a finite nonpositive scalar")
    block_d = triton.next_power_of_2(d)
    bm, bn, num_stages, num_warps = get_fwd_config(b, h, m, n, d, True)
    acp_bm = 1 if m == 1 else 128
    acp_bn = 16 if m == 1 else (64 if d <= 64 else 128)
    with torch.cuda.device(q.device):
        query_tiles = triton.cdiv(m, bm)
        key_tiles = triton.cdiv(n, bn)
        # Bound the fused search's vector width.
        fused_acp = adaptive_threshold is not None and max(query_tiles, key_tiles) <= 256
        starts = None
        start_strides = (0, 0, 0)
        prefix = torch.cumsum(log_fgate, dim=-1, dtype=torch.float32)
        if adaptive_threshold is not None and not fused_acp:
            starts = torch.empty((b, h, query_tiles), device=q.device, dtype=torch.int32)
            start_strides = starts.stride()
            _find_start_index_kernel[(h, b)](
                prefix, starts, float(adaptive_threshold), *prefix.stride(), *start_strides,
                b, h, m, n, n - m, BLOCK_M=bm, BLOCK_N=bn,
                ACP_BLOCK_M=acp_bm, ACP_BLOCK_N=acp_bn,
                DIVISIBLE_M=m % bm == 0, DIVISIBLE_N=n % bn == 0, num_warps=1,
            )
        out = torch.empty((b, h, m, d), device=q.device, dtype=q.dtype)
        head_minor = fused_acp and m >= 2048 and h >= 8 and k.stride(1) == d
        grid = (h, query_tiles, b) if head_minor else (query_tiles, h, b)
        compiled = _fwd_kernel[grid](
            q, k, v, prefix, None, starts, float(scale), float(adaptive_threshold or 0.0), out,
            *q.stride(), *k.stride(), *v.stride(), *prefix.stride(), *start_strides, *out.stride(),
            b, h, m, n, n - m, h // hk,
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_DMODEL=block_d, REAL_D=d,
            ACP_BLOCK_M=acp_bm, ACP_BLOCK_N=acp_bn,
            IS_CAUSAL=True, LARGER_M=False, HAS_SEQ_START=False,
            HEAD_MINOR=head_minor, IS_ADAPTIVE=adaptive_threshold is not None,
            Q_TILES=triton.next_power_of_2(triton.cdiv(m, acp_bm)) if fused_acp else 0,
            K_TILES=triton.next_power_of_2(triton.cdiv(n, acp_bn)) if fused_acp else 0,
            DIVISIBLE_M=m % bm == 0, DIVISIBLE_N=n % bn == 0,
            num_warps=num_warps, num_stages=num_stages,
        )
        record_launch(_fwd_kernel, compiled, grid,
                      dict(BLOCK_M=bm, BLOCK_N=bn,
                           num_warps=num_warps, num_stages=num_stages))
    return out if head_first else out.transpose(1, 2)


forgetting_attention = parallel_forgetting_attn
