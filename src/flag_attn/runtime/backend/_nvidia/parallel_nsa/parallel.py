# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0.
# NVIDIA NSA kernels derived from flash-linear-attention (MIT); see LICENSE.fla.
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import os
import warnings

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from flag_attn.parallel_nsa.bwd_preprocess import parallel_attn_bwd_preprocess
from .compression import parallel_nsa_compression
from .utils import (
    _env_flag,
    LN2,
    NSA_RESCALE_THRESHOLD,
    RCP_LN2,
    SUPPORTS_NSA_COND_RESCALE,
    SUPPORTS_NSA_WARP_SPEC,
    _HAS_NATIVE_TOPK,
    _bitonic_merge,
    can_use_tma,
    ensure_triton_allocator,
    nsa_exp2,
    nsa_num_warps,
    scalar_max_1d,
    select_nsa_exp2_mode,
)
from .csr import prepare_block_csr
from flag_attn.parallel_nsa.index import prepare_chunk_indices, prepare_chunk_offsets, prepare_lens, prepare_token_indices
from ._compat import exp2, log2, make_tensor_descriptor, unflatten_program_id
from flag_attn.parallel_nsa.mean_pooling import mean_pooling
from ._compat import (
    IS_NVIDIA_BLACKWELL,
    autocast_custom_bwd,
    autocast_custom_fwd,
    autotune_cache_kwargs,
    check_shared_mem,
    contiguous,
    get_multiprocessor_count,
    maxnreg_kwargs,
)

try:
    from flash_attn import flash_attn_func, flash_attn_varlen_func
except ImportError:
    warnings.warn(
        "Flash Attention is not installed. Please install it via `pip install flash-attn --no-build-isolation`",
        category=ImportWarning,
    )
    flash_attn_func = flash_attn_varlen_func = None


def _prune_tma_warp_spec(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    use_tma = args.get('USE_TMA', False)
    G = args.get('G', 16)
    kept = []
    for c in configs:
        ws = c.kwargs.get('WARP_SPECIALIZE', False)
        if ws and (not use_tma or G <= 16):
            # For G=16, low-warp high-CTA-occupancy (matching NVIDIA's 1-warp HMMA design)
            # outperforms heavy warp-specialized CTAs; reserve warp_specialize for G>=32.
            continue
        if G <= 16 and c.num_warps >= 8:
            continue
        kept.append(c)
    return kept or configs[:1]


def _select_topk_bq(G: int, TQ: int, BS: int, is_decode: bool, use_native_topk: bool = False) -> int:
    """Pack multiple queries per CTA in top-k so Q@K_cmp^T hits M=128 (SM100) / M=64 Tensor Core tiles."""
    if is_decode or TQ <= 1:
        return 1
    # With native tl.topk (zero 27-stage bitonic overhead), M=128 (BQ=8 for G=16) hits peak SM100 tcgen05!
    target_m = 128 if (IS_NVIDIA_BLACKWELL and use_native_topk) else 64
    max_bq = 8 if use_native_topk else 4
    bq = max(1, target_m // G)
    bq = min(bq, max_bq, BS, triton.next_power_of_2(TQ))
    return 1 << (bq.bit_length() - 1)


def _build_selected_configs():
    warps = nsa_num_warps((1, 2, 4, 8))
    stages = [1, 2, 3, 4] if IS_NVIDIA_BLACKWELL else [1, 2, 3]
    configs = [
        triton.Config({'WARP_SPECIALIZE': False}, num_warps=w, num_stages=s, **maxnreg_kwargs)
        for w in warps
        for s in stages
    ]
    if SUPPORTS_NSA_WARP_SPEC:
        ws_warps = [w for w in warps if w >= 4]
        configs += [
            triton.Config({'WARP_SPECIALIZE': True}, num_warps=w, num_stages=s, **maxnreg_kwargs)
            for w in ws_warps
            for s in [2, 3, 4]
        ]
    return configs


def _build_topk_score_configs():
    warps = nsa_num_warps((2, 4, 8) if IS_NVIDIA_BLACKWELL else (1, 2, 4))
    stages = [2, 3, 4] if IS_NVIDIA_BLACKWELL else [2]
    configs = [
        triton.Config({'WARP_SPECIALIZE': False}, num_warps=w, num_stages=s, **maxnreg_kwargs)
        for w in warps
        for s in stages
    ]
    if SUPPORTS_NSA_WARP_SPEC:
        ws_warps = [w for w in warps if w >= 4]
        configs += [
            triton.Config({'WARP_SPECIALIZE': True}, num_warps=w, num_stages=s, **maxnreg_kwargs)
            for w in ws_warps
            for s in [2, 3, 4]
        ]
    return configs


def _prune_topk_score_ws(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    use_tma = args.get('USE_TMA', False)
    m_tile = args.get('BQ', 1) * args.get('G', 16)
    return [c for c in configs if not c.kwargs.get('WARP_SPECIALIZE', False) or (use_tma and m_tile >= 64)]


@triton.autotune(
    configs=_build_topk_score_configs(),
    key=['BC', 'BS', 'BK', 'G', 'BQ', 'SPLIT_K', 'USE_TMA'],
    prune_configs_by={'early_config_prune': _prune_topk_score_ws},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['TQ_CHUNK', 'TC', 'Q_OFFSET', 'NTQ'])
def parallel_nsa_topk_scores_kernel(
    q,
    k,
    lse,
    scores,
    scale,
    TQ_CHUNK,
    TC,
    Q_OFFSET,
    NTQ,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    BC: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BQ: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_TMA: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
):
    """Stage 1 of B200 Two-Stage Top-K: pure tcgen05+TMA+WS score reduction Q@K_cmp^T -> FP16 scores[B, TQ, H, TC]."""
    pid_t = tl.program_id(0).to(tl.int64)
    num_pid_t = tl.num_programs(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    scale_log2 = scale * RCP_LN2
    TQ_i32 = TQ_CHUNK.to(tl.int32)
    TC_i32 = TC.to(tl.int32)
    Q_OFF = Q_OFFSET.to(tl.int32)

    bos_q = i_b * TQ_i32.to(tl.int64)
    boc = i_b * TC_i32.to(tl.int64)
    k_base = k + (boc * H + i_h) * K

    o_qg = tl.arange(0, BQ * G)
    o_g = i_h * G + o_qg % G
    if SPLIT_K:
        o_d1 = tl.arange(0, 128)
        o_d2 = 128 + tl.arange(0, 64)
    else:
        o_d = tl.arange(0, BK)

    if USE_TMA:
        if SPLIT_K:
            k_desc1 = make_tensor_descriptor(base=k_base, shape=[TC_i32, K], strides=[H * K, 1], block_shape=[BC, 128])
            k_desc2 = make_tensor_descriptor(base=k_base, shape=[TC_i32, K], strides=[H * K, 1], block_shape=[BC, 64])
        else:
            k_desc = make_tensor_descriptor(base=k_base, shape=[TC_i32, K], strides=[H * K, 1], block_shape=[BC, BK])

    NTQ64 = NTQ.to(tl.int64)
    for i_iter in range(pid_t, NTQ64, num_pid_t):
        i_tb = NTQ64 - 1 - i_iter
        t_first = (i_tb * BQ).to(tl.int32)
        t_last = tl.minimum(t_first + BQ - 1, TQ_i32 - 1)
        o_q = t_first + o_qg // G
        m_row = (o_q < TQ_i32) & (o_g < HQ)

        q_row_base = q + (bos_q + o_q[:, None].to(tl.int64)) * (HQ * K) + o_g[:, None].to(tl.int64) * K
        if SPLIT_K:
            b_q1 = tl.load(q_row_base + o_d1[None, :], mask=m_row[:, None], other=0.0)
            b_q2 = tl.load(q_row_base + o_d2[None, :], mask=m_row[:, None] & (o_d2[None, :] < K), other=0.0)
        else:
            b_q = tl.load(q_row_base + o_d[None, :], mask=m_row[:, None] & (o_d[None, :] < K), other=0.0)

        p_lse = lse + (bos_q + o_q.to(tl.int64)) * HQ + o_g.to(tl.int64)
        b_lse_3d = tl.reshape(tl.load(p_lse, mask=m_row, other=0.0).to(tl.float32) * RCP_LN2, [BQ, G])

        o_q_tok = t_first + tl.arange(0, BQ)
        m_q_tok = o_q_tok < TQ_i32
        ic_r = tl.where(m_q_tok, (o_q_tok + Q_OFF) // BS, 0)
        IC_max = (t_last + Q_OFF) // BS
        scores_row_base = scores + ((bos_q + o_q_tok[:, None].to(tl.int64)) * H + i_h) * TC_i32.to(tl.int64)

        if WARP_SPECIALIZE:
            for i_c in tl.range(0, IC_max, BC, warp_specialize=True):
                o_c = i_c + tl.arange(0, BC)
                if SPLIT_K:
                    b_k1 = k_desc1.load([i_c, 0])
                    b_k2 = k_desc2.load([i_c, 128])
                    b_s2 = tl.dot(b_q1, tl.trans(b_k1))
                    b_s2 = tl.dot(b_q2, tl.trans(b_k2), b_s2) * scale_log2
                else:
                    b_k = k_desc.load([i_c, 0])
                    b_s2 = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                b_s3 = tl.reshape(b_s2, [BQ, G, BC])
                b_p = tl.sum(exp2(b_s3 - b_lse_3d[:, :, None]), 1)
                m_st = m_q_tok[:, None] & (o_c[None, :] < ic_r[:, None])
                tl.store(scores_row_base + o_c[None, :], tl.minimum(b_p, 65504.0).to(tl.float16), mask=m_st)
        else:
            for i_c in range(0, IC_max, BC):
                o_c = i_c + tl.arange(0, BC)
                if USE_TMA:
                    if SPLIT_K:
                        b_k1 = k_desc1.load([i_c, 0])
                        b_k2 = k_desc2.load([i_c, 128])
                        b_s2 = tl.dot(b_q1, tl.trans(b_k1))
                        b_s2 = tl.dot(b_q2, tl.trans(b_k2), b_s2) * scale_log2
                    else:
                        b_k = k_desc.load([i_c, 0])
                        b_s2 = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                else:
                    m_c_load = o_c < TC_i32
                    o_c64 = o_c.to(tl.int64)
                    if SPLIT_K:
                        b_k1 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d1[None, :], mask=m_c_load[:, None], other=0.0)
                        b_k2 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d2[None, :], mask=m_c_load[:, None] & (o_d2[None, :] < K), other=0.0)
                        b_s2 = tl.dot(b_q1, tl.trans(b_k1))
                        b_s2 = tl.dot(b_q2, tl.trans(b_k2), b_s2) * scale_log2
                    else:
                        b_k = tl.load(k_base + o_c64[:, None] * (H * K) + o_d[None, :], mask=m_c_load[:, None] & (o_d[None, :] < K), other=0.0)
                        b_s2 = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                b_s3 = tl.reshape(b_s2, [BQ, G, BC])
                b_p = tl.sum(exp2(b_s3 - b_lse_3d[:, :, None]), 1)
                m_st = m_q_tok[:, None] & (o_c[None, :] < ic_r[:, None])
                tl.store(scores_row_base + o_c[None, :], tl.minimum(b_p, 65504.0).to(tl.float16), mask=m_st)


@triton.jit(do_not_specialize=['N_ROWS', 'TQ_CHUNK', 'TQ_TOTAL', 'Q_START', 'TC', 'Q_OFFSET'])
def parallel_nsa_topk_select_kernel(
    scores,
    block_indices,
    N_ROWS,
    TQ_CHUNK,
    TQ_TOTAL,
    Q_START,
    TC,
    Q_OFFSET,
    H: tl.constexpr,
    BS: tl.constexpr,
    S: tl.constexpr,
    TC_PAD: tl.constexpr,
):
    """Stage 2 of B200 Two-Stage Top-K: 1-warp pure shuffle native tl.topk on packed int32 (0.3ms@32K, 1.2ms@64K)."""
    pid = tl.program_id(0).to(tl.int64)
    if pid >= N_ROWS.to(tl.int64):
        return
    tq_c64 = TQ_CHUNK.to(tl.int64)
    i_b = pid // (tq_c64 * H)
    rem = pid % (tq_c64 * H)
    t_local = (rem // H).to(tl.int32)
    i_h = rem % H
    ic = (t_local + Q_OFFSET.to(tl.int32)) // BS

    o_c = tl.arange(0, TC_PAD)[None, :]
    m_load = o_c < ic
    s_fp16 = tl.load(scores + pid * TC.to(tl.int64) + o_c, mask=m_load, other=0.0).to(tl.float16)
    s_u16 = s_fp16.to(tl.uint16, bitcast=True).to(tl.int32)

    forced = (o_c == 0) | (o_c == ic - 1) | (o_c == ic)
    in_range = o_c <= ic
    key = tl.where(forced, 0x7FFF, s_u16 + 1)
    packed = tl.where(in_range, (key << 16) | (0xFFFF - o_c), 0)
    top_packed = tl.topk(packed, S, dim=1)
    top_idx = tl.where(top_packed > 0, 0xFFFF - (top_packed & 0xFFFF), -1)
    out_row = (i_b * TQ_TOTAL.to(tl.int64) + Q_START.to(tl.int64) + t_local.to(tl.int64)) * H + i_h
    tl.store(block_indices + out_row * S + tl.arange(0, S)[None, :], top_idx.to(block_indices.dtype.element_ty))


def _build_topk_configs():
    warps = nsa_num_warps((2, 4, 8) if IS_NVIDIA_BLACKWELL else (1, 2, 4))
    stages = [2, 3, 4] if IS_NVIDIA_BLACKWELL else [2]
    return [
        triton.Config({}, num_warps=w, num_stages=s, **maxnreg_kwargs)
        for w in warps
        for s in stages
    ]


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens_q'] is not None,
})
@triton.autotune(
    configs=_build_topk_configs(),
    key=['BC', 'BS', 'BK', 'G', 'BQ', 'S', 'SPLIT_K', 'USE_TMA', 'USE_NATIVE_TOPK', 'EXP2_MODE'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['TQ', 'TK', 'TC_TOTAL', 'NTQ'])
def parallel_nsa_kernel_topk(
    q,
    k,
    lse,
    scale,
    block_indices,
    cu_seqlens_q,
    cu_seqlens_k,
    chunk_indices_q,
    chunk_offsets,
    TQ,
    TK,
    TC_TOTAL,
    NTQ,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    BC: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BQ: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_TMA: tl.constexpr,
    USE_NATIVE_TOPK: tl.constexpr,
    EXP2_MODE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    num_pid_t = tl.num_programs(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    scale_log2 = scale * RCP_LN2
    o_qg = tl.arange(0, BQ * G)
    o_g = i_h * G + o_qg % G
    if SPLIT_K:
        o_d1 = tl.arange(0, 128)
        o_d2 = 128 + tl.arange(0, 64)
    else:
        o_d = tl.arange(0, BK)

    if IS_VARLEN:
        k_base_global = k + i_h * K
        if USE_TMA:
            TC_all = TC_TOTAL.to(tl.int32)
            if SPLIT_K:
                k_desc1 = make_tensor_descriptor(base=k_base_global, shape=[TC_all, K], strides=[H * K, 1], block_shape=[BC, 128])
                k_desc2 = make_tensor_descriptor(base=k_base_global, shape=[TC_all, K], strides=[H * K, 1], block_shape=[BC, 64])
            else:
                k_desc = make_tensor_descriptor(base=k_base_global, shape=[TC_all, K], strides=[H * K, 1], block_shape=[BC, BK])
    else:
        TQ_seq = TQ.to(tl.int32)
        TK_seq = TK.to(tl.int32)
        TC_seq = tl.cdiv(TK_seq, BS).to(tl.int32)
        bos_q = i_b * TQ_seq.to(tl.int64)
        boc = i_b * TC_seq.to(tl.int64)
        k_base_seq = k + (boc * H + i_h) * K
        if USE_TMA:
            if SPLIT_K:
                k_desc1 = make_tensor_descriptor(base=k_base_seq, shape=[TC_seq, K], strides=[H * K, 1], block_shape=[BC, 128])
                k_desc2 = make_tensor_descriptor(base=k_base_seq, shape=[TC_seq, K], strides=[H * K, 1], block_shape=[BC, 64])
            else:
                k_desc = make_tensor_descriptor(base=k_base_seq, shape=[TC_seq, K], strides=[H * K, 1], block_shape=[BC, BK])

    m_i = tl.arange(0, BC) < (BC // 2)
    m_top = tl.arange(0, BC // S) == 0

    # FlashAttention-4 LPT strided persistent loop: schedule heaviest causal tiles first
    # while keeping a strictly positive scf.for step.
    NTQ64 = NTQ.to(tl.int64)
    for i_iter in range(pid_t, NTQ64, num_pid_t):
        i_tb_flat = NTQ64 - 1 - i_iter
        if IS_VARLEN:
            i_n = tl.load(chunk_indices_q + i_tb_flat * 2).to(tl.int32)
            i_tb = tl.load(chunk_indices_q + i_tb_flat * 2 + 1).to(tl.int64)
            bos_q, eos_q = tl.load(cu_seqlens_q + i_n).to(tl.int64), tl.load(cu_seqlens_q + i_n + 1).to(tl.int64)
            bos_k, eos_k = tl.load(cu_seqlens_k + i_n).to(tl.int64), tl.load(cu_seqlens_k + i_n + 1).to(tl.int64)
            TQ_seq = (eos_q - bos_q).to(tl.int32)
            TK_seq = (eos_k - bos_k).to(tl.int32)
            TC_seq = tl.cdiv(TK_seq, BS).to(tl.int32)
            boc = tl.load(chunk_offsets + i_n).to(tl.int64)
            boc_tma = boc.to(tl.int32)
            k_base = k + (boc * H + i_h) * K
        else:
            i_tb = i_tb_flat
            boc_tma = tl.zeros([], dtype=tl.int32)
            k_base = k_base_seq

        Q_OFFSET = (TK_seq - TQ_seq).to(tl.int32)
        t_first = (i_tb * BQ).to(tl.int32)
        t_last = tl.minimum(t_first + BQ - 1, TQ_seq - 1)
        o_q = t_first + o_qg // G
        m_row = (o_q < TQ_seq) & (o_g < HQ)

        q_row_base = q + (bos_q + o_q[:, None].to(tl.int64)) * (HQ * K) + o_g[:, None].to(tl.int64) * K
        # [BQ*G, BK]
        if SPLIT_K:
            b_q1 = tl.load(q_row_base + o_d1[None, :], mask=m_row[:, None], other=0.0)
            b_q2 = tl.load(q_row_base + o_d2[None, :], mask=m_row[:, None] & (o_d2[None, :] < K), other=0.0)
        else:
            b_q = tl.load(q_row_base + o_d[None, :], mask=m_row[:, None] & (o_d[None, :] < K), other=0.0)

        ################################
        # 1. lse computation (internal base-2 for hardware exp2)
        ################################
        if lse is not None:
            p_lse = lse + (bos_q + o_q.to(tl.int64)) * HQ + o_g.to(tl.int64)
            b_lse_log2 = tl.load(p_lse, mask=m_row, other=0.0).to(tl.float32) * RCP_LN2
        else:
            nc_r = tl.where(m_row, (o_q + Q_OFFSET + 1) // BS, 0)
            NC_max = (t_last + Q_OFFSET + 1) // BS
            b_m = tl.full([BQ * G], float('-inf'), dtype=tl.float32)
            b_acc = tl.zeros([BQ * G], dtype=tl.float32)
            for i_c in range(0, NC_max, BC):
                o_c = i_c + tl.arange(0, BC)
                if USE_TMA:
                    if SPLIT_K:
                        b_k1 = k_desc1.load([boc_tma + i_c, 0])
                        b_k2 = k_desc2.load([boc_tma + i_c, 128])
                        b_s = tl.dot(b_q1, tl.trans(b_k1))
                        b_s = tl.dot(b_q2, tl.trans(b_k2), b_s) * scale_log2
                    else:
                        b_k = k_desc.load([boc_tma + i_c, 0])
                        b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                else:
                    m_c_load = o_c < TC_seq
                    o_c64 = o_c.to(tl.int64)
                    if SPLIT_K:
                        b_k1 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d1[None, :], mask=m_c_load[:, None], other=0.0)
                        b_k2 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d2[None, :], mask=m_c_load[:, None] & (o_d2[None, :] < K), other=0.0)
                        b_s = tl.dot(b_q1, tl.trans(b_k1))
                        b_s = tl.dot(b_q2, tl.trans(b_k2), b_s) * scale_log2
                    else:
                        b_k = tl.load(k_base + o_c64[:, None] * (H * K) + o_d[None, :], mask=m_c_load[:, None] & (o_d[None, :] < K), other=0.0)
                        b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2

                b_s = tl.where(o_c[None, :] < nc_r[:, None], b_s, float('-inf'))

                b_m, b_mp = tl.maximum(b_m, tl.max(b_s, 1)), b_m
                b_mw = tl.where(b_m == float('-inf'), 0.0, b_m)
                b_r = exp2(b_mp - b_mw)
                b_p = nsa_exp2(b_s - b_mw[:, None], EXP2_MODE)
                b_acc = b_acc * b_r + tl.sum(b_p, 1)
            has_valid = nc_r > 0
            b_acc_safe = tl.where(has_valid, b_acc, 1.0)
            b_lse_log2 = tl.where(has_valid, b_m + log2(b_acc_safe), 0.0)

        ################################
        # 2. batched 2D [BQ, BC] topk selection
        ################################
        b_lse_3d = tl.reshape(b_lse_log2, [BQ, G])
        o_q_tok = t_first + tl.arange(0, BQ)
        m_q_tok = o_q_tok < TQ_seq
        ic_r = tl.where(m_q_tok, (o_q_tok + Q_OFFSET) // BS, -1)
        IC_max = (t_last + Q_OFFSET) // BS

        if USE_NATIVE_TOPK:
            # Fast streaming native tl.topk on packed int32:
            # pack (fp16_score_u16 + 1) in high 16 bits and (0xFFFF - block_idx) in low 16 bits
            # (forced blocks 0, ic-1, ic get 0x7FFF; out-of-range gets 0). Eliminates the 27-stage
            # emulated bitonic merge for >10x speedup on Blackwell SM100.
            acc_top = tl.zeros([BQ, S], dtype=tl.int32)
            for i_c in range(0, IC_max + 1, BC):
                o_c = i_c + tl.arange(0, BC)
                if USE_TMA:
                    if SPLIT_K:
                        b_k1 = k_desc1.load([boc_tma + i_c, 0])
                        b_k2 = k_desc2.load([boc_tma + i_c, 128])
                        b_s2 = tl.dot(b_q1, tl.trans(b_k1))
                        b_s2 = tl.dot(b_q2, tl.trans(b_k2), b_s2) * scale_log2
                    else:
                        b_k = k_desc.load([boc_tma + i_c, 0])
                        b_s2 = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                else:
                    m_c_load = o_c < TC_seq
                    o_c64 = o_c.to(tl.int64)
                    if SPLIT_K:
                        b_k1 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d1[None, :], mask=m_c_load[:, None], other=0.0)
                        b_k2 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d2[None, :], mask=m_c_load[:, None] & (o_d2[None, :] < K), other=0.0)
                        b_s2 = tl.dot(b_q1, tl.trans(b_k1))
                        b_s2 = tl.dot(b_q2, tl.trans(b_k2), b_s2) * scale_log2
                    else:
                        b_k = tl.load(k_base + o_c64[:, None] * (H * K) + o_d[None, :], mask=m_c_load[:, None] & (o_d[None, :] < K), other=0.0)
                        b_s2 = tl.dot(b_q, tl.trans(b_k)) * scale_log2

                b_s3 = tl.reshape(b_s2, [BQ, G, BC])
                b_s3 = tl.where(o_c[None, None, :] < ic_r[:, None, None], b_s3, float('-inf'))
                p_sum = tl.sum(nsa_exp2(b_s3 - b_lse_3d[:, :, None], EXP2_MODE), 1)
                forced = (o_c[None, :] == 0) | (o_c[None, :] == ic_r[:, None] - 1) | (o_c[None, :] == ic_r[:, None])
                in_range = o_c[None, :] <= ic_r[:, None]
                p_u16 = tl.minimum(p_sum, 65504.0).to(tl.float16).to(tl.uint16, bitcast=True).to(tl.int32)
                key = tl.where(forced, 0x7FFF, p_u16 + 1)
                packed = tl.where(in_range, (key << 16) | (0xFFFF - o_c[None, :]), 0)
                cur_top = tl.topk(packed, S, dim=1)
                if i_c == 0:
                    acc_top = cur_top
                else:
                    merged = tl.reshape(tl.join(acc_top, cur_top), [BQ, 2 * S])
                    acc_top = tl.topk(merged, S, dim=1)
            b_top = tl.where(acc_top > 0, 0xFFFF - (acc_top & 0xFFFF), -1)
        else:
            b_i = tl.full([BQ, BC], -1.0, dtype=tl.float32)
            o_i = tl.full([BQ, BC], -1, dtype=tl.int32)

            for i_c in range(0, IC_max + 1, BC):
                o_c = i_c + tl.arange(0, BC)
                if USE_TMA:
                    if SPLIT_K:
                        b_k1 = k_desc1.load([boc_tma + i_c, 0])
                        b_k2 = k_desc2.load([boc_tma + i_c, 128])
                        b_s2 = tl.dot(b_q1, tl.trans(b_k1))
                        b_s2 = tl.dot(b_q2, tl.trans(b_k2), b_s2) * scale_log2
                    else:
                        b_k = k_desc.load([boc_tma + i_c, 0])
                        b_s2 = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                else:
                    m_c_load = o_c < TC_seq
                    o_c64 = o_c.to(tl.int64)
                    if SPLIT_K:
                        b_k1 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d1[None, :], mask=m_c_load[:, None], other=0.0)
                        b_k2 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d2[None, :], mask=m_c_load[:, None] & (o_d2[None, :] < K), other=0.0)
                        b_s2 = tl.dot(b_q1, tl.trans(b_k1))
                        b_s2 = tl.dot(b_q2, tl.trans(b_k2), b_s2) * scale_log2
                    else:
                        b_k = tl.load(k_base + o_c64[:, None] * (H * K) + o_d[None, :], mask=m_c_load[:, None] & (o_d[None, :] < K), other=0.0)
                        b_s2 = tl.dot(b_q, tl.trans(b_k)) * scale_log2

                b_s3 = tl.reshape(b_s2, [BQ, G, BC])
                b_s3 = tl.where(o_c[None, None, :] < ic_r[:, None, None], b_s3, float('-inf'))
                forced = (o_c[None, :] == 0) | (o_c[None, :] == ic_r[:, None] - 1) | (o_c[None, :] == ic_r[:, None])
                b_p3 = tl.where(forced[:, None, :], 1.0, nsa_exp2(b_s3 - b_lse_3d[:, :, None], EXP2_MODE))

                in_range = o_c[None, :] <= ic_r[:, None]
                b_i, b_ip = tl.where(in_range, tl.sum(b_p3, 1), -1.0), b_i
                o_i, o_ip = tl.where(in_range, o_c[None, :], -1), o_i

                n_dims: tl.constexpr = tl.standard._log2(BC)
                for s_i in tl.static_range(1, n_dims):
                    b_i, o_i = _bitonic_merge(b_i, o_i.to(tl.int32), s_i, 2, n_dims)

                if i_c != 0:
                    b_i, o_i = _bitonic_merge(b_i, o_i.to(tl.int32), n_dims, False, n_dims)
                    b_i_new = tl.where(m_i[None, :], b_ip, b_i)
                    o_i_new = tl.where(m_i[None, :], o_ip, o_i)
                    b_i, o_i = _bitonic_merge(b_i_new, o_i_new.to(tl.int32), n_dims, True, n_dims)
                else:
                    b_i, o_i = _bitonic_merge(b_i, o_i.to(tl.int32), n_dims, True, n_dims)

            b_top = tl.sum(m_top[None, :, None] * tl.reshape(o_i, [BQ, BC // S, S]), 1)

        p_b = block_indices + (bos_q + o_q_tok[:, None].to(tl.int64)) * (H * S) + i_h * S + tl.arange(0, S)[None, :]
        tl.store(p_b, b_top.to(p_b.dtype.element_ty), mask=m_q_tok[:, None])


@triton.jit
def _selected_fwd_softmax_update(
    b_s,
    b_v,
    b_o,
    b_m,
    b_acc,
    o_s,
    q_pos,
    TK,
    valid,
    v_dtype,
    COND_RESCALE: tl.constexpr,
    EXP2_MODE: tl.constexpr,
):
    m_causal = valid & (q_pos >= o_s) & (o_s < TK)
    b_s = tl.where(m_causal[None, :], b_s, float('-inf'))
    m_new = tl.maximum(b_m, tl.max(b_s, 1))
    if COND_RESCALE:
        # FlashAttention-4 conditional online softmax rescaling:
        # delta = 0 when m_new == -inf (all-masked block), +inf on first valid block (triggers rescale),
        # or m_new - b_m on subsequent valid blocks (skips b_o rescale when <= 8.0).
        delta = tl.where(m_new > float('-inf'), m_new - b_m, 0.0)
        if scalar_max_1d(delta) > NSA_RESCALE_THRESHOLD:
            b_mp = b_m
            b_m = m_new
            b_mw = tl.where(b_m == float('-inf'), 0.0, b_m)
            b_r = exp2(b_mp - b_mw)
            b_acc = b_acc * b_r
            b_o = b_o * b_r[:, None]
        b_mw_cur = tl.where(b_m == float('-inf'), 0.0, b_m)
        b_p = nsa_exp2(b_s - b_mw_cur[:, None], EXP2_MODE)
        b_acc = b_acc + tl.sum(b_p, 1)
    else:
        b_mp = b_m
        b_m = m_new
        b_mw = tl.where(b_m == float('-inf'), 0.0, b_m)
        b_r = exp2(b_mp - b_mw)
        b_p = nsa_exp2(b_s - b_mw[:, None], EXP2_MODE)
        b_acc = b_acc * b_r + tl.sum(b_p, 1)
        b_o = b_o * b_r[:, None]
    b_o = tl.dot(b_p.to(v_dtype), b_v, b_o)
    return b_o, b_m, b_acc


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens_q'] is not None,
    'USE_BLOCK_COUNTS': lambda args: isinstance(args['block_counts'], torch.Tensor),
})
@triton.autotune(
    configs=_build_selected_configs(),
    key=['BS', 'BK', 'BV', 'G', 'SPLIT_K', 'USE_TMA', 'COND_RESCALE', 'EXP2_MODE'],
    prune_configs_by={'early_config_prune': _prune_tma_warp_spec},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['TQ', 'TK'])
def parallel_nsa_fwd_kernel(
    q,
    k,
    v,
    o,
    lse,
    scale,
    block_indices,
    block_counts,
    cu_seqlens_q,
    cu_seqlens_k,
    token_indices_q,
    TQ,
    TK,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    S: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_TMA: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
    COND_RESCALE: tl.constexpr,
    EXP2_MODE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_BLOCK_COUNTS: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    num_pid_t = tl.num_programs(0).to(tl.int64)
    i_v = tl.program_id(1).to(tl.int64)
    i_bh = tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    # k/v: [B, TK, H, *], q: [B, TQ, HQ, K], block_indices: [B, TQ, H, S], lse: [B, TQ, HQ]; G = HQ // H

    scale_log2 = scale * RCP_LN2
    o_g = i_h * G + tl.arange(0, G)
    o_v = (i_v * BV).to(tl.int32) + tl.arange(0, BV)
    i_v_off = (i_v * BV).to(tl.int32)
    m_o = (o_g[:, None] < HQ) & (o_v[None, :] < V)
    if SPLIT_K:
        o_d1 = tl.arange(0, 128)
        o_d2 = 128 + tl.arange(0, 64)
    else:
        o_d = tl.arange(0, BK)

    # Hoist TMA descriptors outside the persistent token loop so tensormaps are built ONCE per CTA.
    if IS_VARLEN:
        if USE_TMA:
            tk_all = TK.to(tl.int32)
            k_base_global = k + i_h * K
            v_base_global = v + i_h * V
            if SPLIT_K:
                k_desc1 = make_tensor_descriptor(base=k_base_global, shape=[tk_all, K], strides=[H * K, 1], block_shape=[BS, 128])
                k_desc2 = make_tensor_descriptor(base=k_base_global, shape=[tk_all, K], strides=[H * K, 1], block_shape=[BS, 64])
            else:
                k_desc = make_tensor_descriptor(base=k_base_global, shape=[tk_all, K], strides=[H * K, 1], block_shape=[BS, BK])
            v_desc = make_tensor_descriptor(base=v_base_global, shape=[tk_all, V], strides=[H * V, 1], block_shape=[BS, BV])
    else:
        TQ_seq = TQ.to(tl.int32)
        TK_seq = TK.to(tl.int32)
        bos_q = i_b * TQ_seq.to(tl.int64)
        bos_k = i_b * TK_seq.to(tl.int64)
        k_base_seq = k + (bos_k * H + i_h) * K
        v_base_seq = v + (bos_k * H + i_h) * V
        if USE_TMA:
            if SPLIT_K:
                k_desc1 = make_tensor_descriptor(base=k_base_seq, shape=[TK_seq, K], strides=[H * K, 1], block_shape=[BS, 128])
                k_desc2 = make_tensor_descriptor(base=k_base_seq, shape=[TK_seq, K], strides=[H * K, 1], block_shape=[BS, 64])
            else:
                k_desc = make_tensor_descriptor(base=k_base_seq, shape=[TK_seq, K], strides=[H * K, 1], block_shape=[BS, BK])
            v_desc = make_tensor_descriptor(base=v_base_seq, shape=[TK_seq, V], strides=[H * V, 1], block_shape=[BS, BV])

    # Contiguous persistent token slice per CTA: maximizes L1/L2 reuse of shared/hot KV blocks on the same SM.
    tq_total = TQ.to(tl.int64)
    base_cnt = tq_total // num_pid_t
    rem = tq_total % num_pid_t
    t_start = pid_t * base_cnt + tl.minimum(pid_t, rem)
    t_end = t_start + base_cnt + tl.where(pid_t < rem, 1, 0)

    for i_t_flat in range(t_start, t_end):
        if IS_VARLEN:
            i_n = tl.load(token_indices_q + i_t_flat * 2).to(tl.int32)
            i_t = tl.load(token_indices_q + i_t_flat * 2 + 1).to(tl.int64)
            bos_q, eos_q = tl.load(cu_seqlens_q + i_n).to(tl.int64), tl.load(cu_seqlens_q + i_n + 1).to(tl.int64)
            bos_k, eos_k = tl.load(cu_seqlens_k + i_n).to(tl.int64), tl.load(cu_seqlens_k + i_n + 1).to(tl.int64)
            TQ_seq = (eos_q - bos_q).to(tl.int32)
            TK_seq = (eos_k - bos_k).to(tl.int32)
            bos_k_tma = bos_k.to(tl.int32)
            k_base = k + (bos_k * H + i_h) * K
            v_base = v + (bos_k * H + i_h) * V
        else:
            i_t = i_t_flat
            bos_k_tma = tl.zeros([], dtype=tl.int32)
            k_base = k_base_seq
            v_base = v_base_seq

        # q tokens are assumed to be the last TQ_seq tokens of the sequence (cached decoding)
        q_pos = (TK_seq - TQ_seq + i_t.to(tl.int32)).to(tl.int32)
        p_bi = block_indices + (bos_q + i_t) * (H * S) + i_h * S

        if USE_BLOCK_COUNTS:
            NS = tl.minimum(S, tl.load(block_counts + (bos_q + i_t) * H + i_h).to(tl.int32))
        else:
            NS = tl.minimum(S, block_counts)

        q_base = q + (bos_q + i_t) * (HQ * K)
        if SPLIT_K:
            # Avoid padding 128 < K <= 192 up to 256 (saves 25% compute and SMEM for DeepSeek NSA K=192).
            b_q1 = tl.load(q_base + o_g[:, None] * K + o_d1[None, :], mask=(o_g[:, None] < HQ), other=0.0)
            b_q2 = tl.load(q_base + o_g[:, None] * K + o_d2[None, :], mask=(o_g[:, None] < HQ) & (o_d2[None, :] < K), other=0.0)
        else:
            b_q = tl.load(q_base + o_g[:, None] * K + o_d[None, :], mask=(o_g[:, None] < HQ) & (o_d[None, :] < K), other=0.0)

        p_o = o + (bos_q + i_t) * (HQ * V) + o_g[:, None] * V + o_v[None, :]
        p_lse = lse + (bos_q + i_t) * HQ + o_g

        b_o = tl.zeros([G, BV], dtype=tl.float32)
        b_m = tl.full([G], float('-inf'), dtype=tl.float32)
        b_acc = tl.zeros([G], dtype=tl.float32)

        # Branch-free inner loop enables multi-stage TMA prefetching and SM100 warp specialization.
        # Keep WARP_SPECIALIZE branchless (COND_RESCALE=False) to avoid SM100 TMEM+if hoisting hazards.
        if WARP_SPECIALIZE:
            for i in tl.range(0, NS, warp_specialize=True):
                i_blk = tl.load(p_bi + i).to(tl.int32)
                i_s = i_blk * BS
                valid = (i_blk >= 0) & (i_blk < tl.cdiv(TK_seq, BS)) & (i_s <= q_pos)
                i_s_load = tl.where(valid, i_s, 0)
                o_s = i_s_load + tl.arange(0, BS)
                tma_row = bos_k_tma + i_s_load
                if SPLIT_K:
                    b_k1 = k_desc1.load([tma_row, 0])
                    b_k2 = k_desc2.load([tma_row, 128])
                    b_v = v_desc.load([tma_row, i_v_off])
                    b_s = tl.dot(b_q1, tl.trans(b_k1))
                    b_s = tl.dot(b_q2, tl.trans(b_k2), b_s) * scale_log2
                else:
                    b_k = k_desc.load([tma_row, 0])
                    b_v = v_desc.load([tma_row, i_v_off])
                    b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                b_o, b_m, b_acc = _selected_fwd_softmax_update(
                    b_s, b_v, b_o, b_m, b_acc, o_s, q_pos, TK_seq, valid, b_v.dtype, False, EXP2_MODE,
                )
        else:
            for i in range(0, NS):
                i_blk = tl.load(p_bi + i).to(tl.int32)
                i_s = i_blk * BS
                valid = (i_blk >= 0) & (i_blk < tl.cdiv(TK_seq, BS)) & (i_s <= q_pos)
                i_s_load = tl.where(valid, i_s, 0)
                o_s = i_s_load + tl.arange(0, BS)
                if USE_TMA:
                    tma_row = bos_k_tma + i_s_load
                    if SPLIT_K:
                        b_k1 = k_desc1.load([tma_row, 0])
                        b_k2 = k_desc2.load([tma_row, 128])
                        b_v = v_desc.load([tma_row, i_v_off])
                        b_s = tl.dot(b_q1, tl.trans(b_k1))
                        b_s = tl.dot(b_q2, tl.trans(b_k2), b_s) * scale_log2
                    else:
                        b_k = k_desc.load([tma_row, 0])
                        b_v = v_desc.load([tma_row, i_v_off])
                        b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                else:
                    m_s = o_s < TK_seq
                    o_s64 = o_s.to(tl.int64)
                    b_v = tl.load(v_base + o_s64[:, None] * (H * V) + o_v[None, :], mask=m_s[:, None] & (o_v[None, :] < V), other=0.0)
                    if SPLIT_K:
                        b_k1 = tl.load(k_base + o_s64[:, None] * (H * K) + o_d1[None, :], mask=m_s[:, None], other=0.0)
                        b_k2 = tl.load(k_base + o_s64[:, None] * (H * K) + o_d2[None, :], mask=m_s[:, None] & (o_d2[None, :] < K), other=0.0)
                        b_s = tl.dot(b_q1, tl.trans(b_k1))
                        b_s = tl.dot(b_q2, tl.trans(b_k2), b_s) * scale_log2
                    else:
                        b_k = tl.load(k_base + o_s64[:, None] * (H * K) + o_d[None, :], mask=m_s[:, None] & (o_d[None, :] < K), other=0.0)
                        b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                b_o, b_m, b_acc = _selected_fwd_softmax_update(
                    b_s, b_v, b_o, b_m, b_acc, o_s, q_pos, TK_seq, valid, b_v.dtype, COND_RESCALE, EXP2_MODE,
                )

        b_acc_safe = tl.where(b_acc > 0.0, b_acc, 1.0)
        b_o = b_o / b_acc_safe[:, None]
        b_lse = tl.where(b_acc > 0.0, (b_m + log2(b_acc_safe)) * LN2, 0.0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_o)
        if i_v == 0:
            tl.store(p_lse, b_lse.to(p_lse.dtype.element_ty), mask=(o_g < HQ))


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_BLOCK_COUNTS': lambda args: isinstance(args['block_counts'], torch.Tensor),
})
@triton.autotune(
    configs=_build_selected_configs(),
    key=['BS', 'BK', 'BV', 'G', 'SPLIT_K', 'USE_TMA'],
    prune_configs_by={'early_config_prune': _prune_tma_warp_spec},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def parallel_nsa_bwd_kernel_dq(
    q,
    k,
    v,
    lse,
    delta,
    do,
    dq,
    scale,
    block_indices,
    block_counts,
    cu_seqlens,
    token_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    S: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_TMA: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_BLOCK_COUNTS: tl.constexpr,
):
    i_t, i_v, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    all = B * T.to(tl.int64)
    if IS_VARLEN:
        i_n, i_t = tl.load(token_indices + i_t * 2).to(tl.int32), tl.load(token_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        T = T.to(tl.int32)
        bos = i_b * T.to(tl.int64)

    q_pos = i_t.to(tl.int32)
    scale_log2 = scale * RCP_LN2

    q_base = q + (bos + i_t) * (HQ * K)
    do_base = do + (bos + i_t) * (HQ * V)
    lse_base = lse + (bos + i_t) * HQ
    delta_base = delta + (bos + i_t) * HQ
    dq_base = dq + (i_v * all + bos + i_t) * (HQ * K)
    block_indices += (bos + i_t) * (H * S) + i_h * S

    if USE_BLOCK_COUNTS:
        NS = tl.minimum(S, tl.load(block_counts + (bos + i_t) * H + i_h).to(tl.int32))
    else:
        NS = tl.minimum(S, block_counts)

    k_base = k + (bos * H + i_h) * K
    v_base = v + (bos * H + i_h) * V

    o_g = i_h * G + tl.arange(0, G)
    if SPLIT_K:
        o_d1 = tl.arange(0, 128)
        o_d2 = 128 + tl.arange(0, 64)
        b_q1 = tl.load(q_base + o_g[:, None] * K + o_d1[None, :], mask=(o_g[:, None] < HQ), other=0.0)
        b_q2 = tl.load(q_base + o_g[:, None] * K + o_d2[None, :], mask=(o_g[:, None] < HQ) & (o_d2[None, :] < K), other=0.0)
        b_dq1 = tl.zeros([G, 128], dtype=tl.float32)
        b_dq2 = tl.zeros([G, 64], dtype=tl.float32)
    else:
        o_d = tl.arange(0, BK)
        b_q = tl.load(q_base + o_g[:, None] * K + o_d[None, :], mask=(o_g[:, None] < HQ) & (o_d[None, :] < K), other=0.0)
        b_dq = tl.zeros([G, BK], dtype=tl.float32)

    o_v = (i_v * BV).to(tl.int32) + tl.arange(0, BV)
    m_o = (o_g[:, None] < HQ) & (o_v[None, :] < V)
    b_do = tl.load(do_base + o_g[:, None] * V + o_v[None, :], mask=m_o, other=0.0)
    b_lse_log2 = tl.load(lse_base + o_g, mask=(o_g < HQ), other=0.0).to(tl.float32) * RCP_LN2
    b_delta = tl.load(delta_base + o_g, mask=(o_g < HQ), other=0.0).to(tl.float32)

    if USE_TMA:
        if SPLIT_K:
            k_desc1 = make_tensor_descriptor(base=k_base, shape=[T, K], strides=[H * K, 1], block_shape=[BS, 128])
            k_desc2 = make_tensor_descriptor(base=k_base, shape=[T, K], strides=[H * K, 1], block_shape=[BS, 64])
        else:
            k_desc = make_tensor_descriptor(base=k_base, shape=[T, K], strides=[H * K, 1], block_shape=[BS, BK])
        v_desc = make_tensor_descriptor(base=v_base, shape=[T, V], strides=[H * V, 1], block_shape=[BS, BV])
        i_v_off = (i_v * BV).to(tl.int32)

    if WARP_SPECIALIZE:
        for i in tl.range(0, NS, warp_specialize=True):
            i_blk = tl.load(block_indices + i).to(tl.int32)
            i_s = i_blk * BS
            valid = (i_blk >= 0) & (i_blk < tl.cdiv(T, BS)) & (i_s <= q_pos)
            i_s_load = tl.where(valid, i_s, 0)
            o_s = i_s_load + tl.arange(0, BS)
            m_causal = valid & (q_pos >= o_s) & (o_s < T)
            if SPLIT_K:
                b_k1 = k_desc1.load([i_s_load, 0])
                b_k2 = k_desc2.load([i_s_load, 128])
                b_v = v_desc.load([i_s_load, i_v_off])
                b_s = tl.dot(b_q1, tl.trans(b_k1))
                b_s = tl.dot(b_q2, tl.trans(b_k2), b_s) * scale_log2
                b_p = tl.where(m_causal[None, :], exp2(b_s - b_lse_log2[:, None]), 0.0)
                b_dp = tl.dot(b_do, tl.trans(b_v))
                b_ds = (b_p * (b_dp.to(tl.float32) - b_delta[:, None])).to(b_k1.dtype)
                b_dq1 = tl.dot(b_ds, b_k1, b_dq1)
                b_dq2 = tl.dot(b_ds, b_k2, b_dq2)
            else:
                b_k = k_desc.load([i_s_load, 0])
                b_v = v_desc.load([i_s_load, i_v_off])
                b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                b_p = tl.where(m_causal[None, :], exp2(b_s - b_lse_log2[:, None]), 0.0)
                b_dp = tl.dot(b_do, tl.trans(b_v))
                b_ds = b_p * (b_dp.to(tl.float32) - b_delta[:, None])
                b_dq = tl.dot(b_ds.to(b_k.dtype), b_k, b_dq)
    else:
        for i in range(0, NS):
            i_blk = tl.load(block_indices + i).to(tl.int32)
            i_s = i_blk * BS
            valid = (i_blk >= 0) & (i_blk < tl.cdiv(T, BS)) & (i_s <= q_pos)
            i_s_load = tl.where(valid, i_s, 0)
            o_s = i_s_load + tl.arange(0, BS)
            m_causal = valid & (q_pos >= o_s) & (o_s < T)
            if USE_TMA:
                if SPLIT_K:
                    b_k1 = k_desc1.load([i_s_load, 0])
                    b_k2 = k_desc2.load([i_s_load, 128])
                    b_v = v_desc.load([i_s_load, i_v_off])
                    b_s = tl.dot(b_q1, tl.trans(b_k1))
                    b_s = tl.dot(b_q2, tl.trans(b_k2), b_s) * scale_log2
                    b_p = tl.where(m_causal[None, :], exp2(b_s - b_lse_log2[:, None]), 0.0)
                    b_dp = tl.dot(b_do, tl.trans(b_v))
                    b_ds = (b_p * (b_dp.to(tl.float32) - b_delta[:, None])).to(b_k1.dtype)
                    b_dq1 = tl.dot(b_ds, b_k1, b_dq1)
                    b_dq2 = tl.dot(b_ds, b_k2, b_dq2)
                else:
                    b_k = k_desc.load([i_s_load, 0])
                    b_v = v_desc.load([i_s_load, i_v_off])
                    b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                    b_p = tl.where(m_causal[None, :], exp2(b_s - b_lse_log2[:, None]), 0.0)
                    b_dp = tl.dot(b_do, tl.trans(b_v))
                    b_ds = b_p * (b_dp.to(tl.float32) - b_delta[:, None])
                    b_dq = tl.dot(b_ds.to(b_k.dtype), b_k, b_dq)
            else:
                m_s = o_s < T
                o_s64 = o_s.to(tl.int64)
                b_v = tl.load(v_base + o_s64[:, None] * (H * V) + o_v[None, :], mask=m_s[:, None] & (o_v[None, :] < V), other=0.0)
                if SPLIT_K:
                    b_k1 = tl.load(k_base + o_s64[:, None] * (H * K) + o_d1[None, :], mask=m_s[:, None], other=0.0)
                    b_k2 = tl.load(k_base + o_s64[:, None] * (H * K) + o_d2[None, :], mask=m_s[:, None] & (o_d2[None, :] < K), other=0.0)
                    b_s = tl.dot(b_q1, tl.trans(b_k1))
                    b_s = tl.dot(b_q2, tl.trans(b_k2), b_s) * scale_log2
                    b_p = tl.where(m_causal[None, :], exp2(b_s - b_lse_log2[:, None]), 0.0)
                    b_dp = tl.dot(b_do, tl.trans(b_v))
                    b_ds = (b_p * (b_dp.to(tl.float32) - b_delta[:, None])).to(b_k1.dtype)
                    b_dq1 = tl.dot(b_ds, b_k1, b_dq1)
                    b_dq2 = tl.dot(b_ds, b_k2, b_dq2)
                else:
                    b_k = tl.load(k_base + o_s64[:, None] * (H * K) + o_d[None, :], mask=m_s[:, None] & (o_d[None, :] < K), other=0.0)
                    b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                    b_p = tl.where(m_causal[None, :], exp2(b_s - b_lse_log2[:, None]), 0.0)
                    b_dp = tl.dot(b_do, tl.trans(b_v))
                    b_ds = b_p * (b_dp.to(tl.float32) - b_delta[:, None])
                    b_dq = tl.dot(b_ds.to(b_k.dtype), b_k, b_dq)

    if SPLIT_K:
        b_dq1 *= scale
        b_dq2 *= scale
        tl.store(dq_base + o_g[:, None] * K + o_d1[None, :], b_dq1.to(dq.dtype.element_ty), mask=(o_g[:, None] < HQ))
        tl.store(dq_base + o_g[:, None] * K + o_d2[None, :], b_dq2.to(dq.dtype.element_ty), mask=(o_g[:, None] < HQ) & (o_d2[None, :] < K))
    else:
        b_dq *= scale
        tl.store(dq_base + o_g[:, None] * K + o_d[None, :], b_dq.to(dq.dtype.element_ty), mask=(o_g[:, None] < HQ) & (o_d[None, :] < K))


def _prune_dkv_bq(configs, nargs, **kwargs):
    # the gather stacks BQ queries x G group heads into a [BQ*G]-wide tile; past ~256 columns the
    # register/SMEM footprint balloons, so cap BQ*G here. Always keep BQ=1.
    G = {**(nargs or {}), **kwargs}.get('G', 1)
    return [c for c in configs if c.kwargs['BQ'] == 1 or c.kwargs['BQ'] * G <= 256]


def _build_dkv_configs():
    warps = nsa_num_warps((4, 8))
    stages = [1, 2, 3, 4] if IS_NVIDIA_BLACKWELL else [1, 2]
    return [
        triton.Config({'BQ': bq}, num_warps=w, num_stages=s, **maxnreg_kwargs)
        for bq in [1, 2, 4, 8]
        for w in warps
        for s in stages
    ]


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_SPLIT_Q': lambda args: args['task_offsets'] is not None,
})
@triton.autotune(
    configs=_build_dkv_configs(),
    key=['BS', 'BK', 'BV', 'G', 'USE_SPLIT_Q'],
    prune_configs_by={'early_config_prune': _prune_dkv_bq},
    reset_to_zero=['dk', 'dv'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'TC', 'NB', 'Q_SPLIT'])
def parallel_nsa_bwd_kernel_dkv(
    q,
    k,
    v,
    lse,
    delta,
    do,
    dk,
    dv,
    scale,
    csr_indices,
    csr_offsets,
    task_offsets,
    cu_seqlens,
    chunk_indices,
    T,
    NB,
    Q_SPLIT,
    B: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    TC,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BQ: tl.constexpr,
    LOG_NB: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_SPLIT_Q: tl.constexpr,
):
    i_v, i_task = unflatten_program_id(tl.cdiv(V, BV))
    all = B * T.to(tl.int64)

    if USE_SPLIT_Q:
        # Map flat task id -> (kv block id `i_blk`, split index `i_split`) via O(log NB) search over `task_offsets`.
        NB_i32 = NB.to(tl.int32)
        i_task_i32 = i_task.to(tl.int32)
        lo = tl.zeros([], dtype=tl.int32)
        hi = NB_i32
        for _ in tl.static_range(LOG_NB):
            mid = (lo + hi) // 2
            mid_safe = tl.minimum(mid, NB_i32 - 1)
            go = tl.load(task_offsets + mid_safe + 1) <= i_task_i32
            lo = tl.where(go, mid + 1, lo)
            hi = tl.where(go, hi, mid)
        i_blk = lo.to(tl.int64)
        t0 = tl.load(task_offsets + i_blk).to(tl.int64)
        t1 = tl.load(task_offsets + i_blk + 1).to(tl.int64)
        num_splits = t1 - t0
        i_split = i_task - t0
    else:
        i_blk = i_task
        num_splits = tl.full([], 1, dtype=tl.int64)
        i_split = tl.zeros([], dtype=tl.int64)

    if IS_VARLEN:
        i_c, i_h = i_blk // H, i_blk % H
        i_n = tl.load(chunk_indices + i_c * 2).to(tl.int32)
        i_s = tl.load(chunk_indices + i_c * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        TC64 = TC.to(tl.int64)
        i_s = i_blk % TC64
        i_b, i_h = (i_blk // TC64) // H, (i_blk // TC64) % H
        bos = i_b * T.to(tl.int64)
        eos = bos + T.to(tl.int64)

    scale_log2 = scale * RCP_LN2
    o_t = bos + i_s * BS + tl.arange(0, BS)
    o_d = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    o_h = tl.arange(0, BQ * G) % G
    m_t, m_d, m_v = o_t < eos, o_d < K, o_v < V

    # this block's CSR slice: the queries that selected it (optionally partitioned across Split-Q CTAs)
    i_q0 = tl.load(csr_offsets + i_blk).to(tl.int64)
    i_q1 = tl.load(csr_offsets + i_blk + 1).to(tl.int64)
    if USE_SPLIT_Q:
        q_start = i_q0 + i_split * Q_SPLIT.to(tl.int64)
        q_end = tl.minimum(i_q1, q_start + Q_SPLIT.to(tl.int64))
    else:
        q_start = i_q0
        q_end = i_q1
    NQ = q_end - q_start

    q += i_h * (G * K)
    k += i_h * K
    v += i_h * V
    lse += i_h * G
    delta += i_h * G
    do += i_h * (G * V)
    dk += i_h * K
    dv += i_h * V

    # [BS, BK] / [BS, BV] k/v tile for this kv block
    b_k = tl.load(k + o_t[:, None] * (H * K) + o_d[None, :], mask=m_t[:, None] & m_d[None, :], other=0.0)
    b_v = tl.load(v + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
    b_dk = tl.zeros([BS, BK], dtype=tl.float32)
    b_dv = tl.zeros([BS, BV], dtype=tl.float32)

    for i in range(tl.cdiv(NQ, BQ)):
        # BQ queries x G group heads flattened to [BQ*G] columns; row r -> query slot i*BQ + r//G, head o_h[r]
        o_q = i * BQ + tl.arange(0, BQ * G) // G
        m_q = o_q < NQ
        o_q = tl.load(csr_indices + q_start + o_q, mask=m_q, other=0).to(tl.int64)

        # gather q/do/lse/delta for the [BQ*G] (query, group-head) columns
        # [BQ*G, BK]
        b_q = tl.load(q + o_q[:, None] * (HQ * K) + o_h[:, None] * K + o_d[None, :], mask=m_q[:, None] & m_d[None, :], other=0.0)
        # [BQ*G, BV]
        b_do = tl.load(do + o_q[:, None] * (HQ * V) + o_h[:, None] * V + o_v[None, :], mask=m_q[:, None] & m_v[None, :], other=0.0)
        # [BQ*G]
        b_lse_log2 = tl.load(lse + o_q * HQ + o_h, mask=m_q, other=0.0).to(tl.float32) * RCP_LN2
        b_delta = tl.load(delta + o_q * HQ + o_h, mask=m_q, other=0.0).to(tl.float32)

        # [BS, BK] @ [BK, BQ*G] -> [BS, BQ*G]
        b_s = tl.dot(b_k, tl.trans(b_q)) * scale_log2
        b_p = exp2(b_s - b_lse_log2[None, :])
        # causal: a key contributes only to queries at or after its position
        b_p = tl.where((o_q[None, :] >= o_t[:, None]) & m_q[None, :], b_p, 0.0)

        # [BS, BQ*G] @ [BQ*G, BV] -> [BS, BV]
        b_dv = tl.dot(b_p.to(b_do.dtype), b_do, b_dv)
        # [BS, BV] @ [BV, BQ*G] -> [BS, BQ*G]
        b_dp = tl.dot(b_v, tl.trans(b_do))
        b_ds = b_p * (b_dp.to(tl.float32) - b_delta[None, :])
        # [BS, BQ*G] @ [BQ*G, BK] -> [BS, BK]
        b_dk = tl.dot(b_ds.to(b_q.dtype), b_q, b_dk)

    b_dk *= scale
    o_dk = (i_v * all + o_t)[:, None] * (H * K) + o_d[None, :]
    o_dv = o_t[:, None] * (H * V) + o_v[None, :]
    if USE_SPLIT_Q:
        if num_splits == 1:
            tl.store(dk + o_dk, b_dk.to(dk.dtype.element_ty), mask=m_t[:, None] & m_d[None, :])
            tl.store(dv + o_dv, b_dv.to(dv.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])
        else:
            tl.atomic_add(dk + o_dk, b_dk, mask=m_t[:, None] & m_d[None, :])
            tl.atomic_add(dv + o_dv, b_dv, mask=m_t[:, None] & m_v[None, :])
    else:
        tl.store(dk + o_dk, b_dk.to(dk.dtype.element_ty), mask=m_t[:, None] & m_d[None, :])
        tl.store(dv + o_dv, b_dv.to(dv.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])


@triton.autotune(
    configs=[
        triton.Config({'BN': bn}, num_warps=w)
        for bn in [4, 8, 16, 32]
        for w in nsa_num_warps((2, 4, 8))
    ],
    key=['V', 'HAS_G_SLC', 'HAS_CMP', 'HAS_SWA'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['N'])
def fused_nsa_gate_combine_fwd_kernel(
    o_slc,
    g_slc,
    o_cmp,
    g_cmp,
    o_swa,
    g_swa,
    o_out,
    N,
    V: tl.constexpr,
    BN: tl.constexpr,
    BV: tl.constexpr,
    HAS_G_SLC: tl.constexpr,
    HAS_CMP: tl.constexpr,
    HAS_SWA: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    o_n = i_n * BN + tl.arange(0, BN)
    o_v = tl.arange(0, BV)
    m_n = o_n < N
    m_nv = m_n[:, None] & (o_v[None, :] < V)
    offs = o_n[:, None] * V + o_v[None, :]

    acc = tl.load(o_slc + offs, mask=m_nv, other=0.0).to(tl.float32)
    if HAS_G_SLC:
        gs = tl.load(g_slc + o_n, mask=m_n, other=0.0).to(tl.float32)
        acc = acc * gs[:, None]
    if HAS_CMP:
        oc = tl.load(o_cmp + offs, mask=m_nv, other=0.0).to(tl.float32)
        gc = tl.load(g_cmp + o_n, mask=m_n, other=0.0).to(tl.float32)
        acc += oc * gc[:, None]
    if HAS_SWA:
        ow = tl.load(o_swa + offs, mask=m_nv, other=0.0).to(tl.float32)
        gw = tl.load(g_swa + o_n, mask=m_n, other=0.0).to(tl.float32)
        acc += ow * gw[:, None]

    tl.store(o_out + offs, acc.to(o_out.dtype.element_ty), mask=m_nv)


@triton.autotune(
    configs=[
        triton.Config({'BN': bn}, num_warps=w)
        for bn in [4, 8, 16, 32]
        for w in nsa_num_warps((2, 4, 8))
    ],
    key=['V', 'HAS_G_SLC', 'HAS_CMP', 'HAS_SWA', 'NEED_DG_SLC', 'NEED_DG_CMP', 'NEED_DG_SWA'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['N'])
def fused_nsa_gate_combine_bwd_kernel(
    do,
    o_slc,
    g_slc,
    o_cmp,
    g_cmp,
    o_swa,
    g_swa,
    do_slc,
    dg_slc,
    do_cmp,
    dg_cmp,
    do_swa,
    dg_swa,
    N,
    V: tl.constexpr,
    BN: tl.constexpr,
    BV: tl.constexpr,
    HAS_G_SLC: tl.constexpr,
    HAS_CMP: tl.constexpr,
    HAS_SWA: tl.constexpr,
    NEED_DG_SLC: tl.constexpr,
    NEED_DG_CMP: tl.constexpr,
    NEED_DG_SWA: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    o_n = i_n * BN + tl.arange(0, BN)
    o_v = tl.arange(0, BV)
    m_n = o_n < N
    m_nv = m_n[:, None] & (o_v[None, :] < V)
    offs = o_n[:, None] * V + o_v[None, :]

    b_do = tl.load(do + offs, mask=m_nv, other=0.0).to(tl.float32)

    if HAS_G_SLC:
        b_gs = tl.load(g_slc + o_n, mask=m_n, other=0.0).to(tl.float32)
        tl.store(do_slc + offs, (b_do * b_gs[:, None]).to(do_slc.dtype.element_ty), mask=m_nv)
        if NEED_DG_SLC:
            b_os = tl.load(o_slc + offs, mask=m_nv, other=0.0).to(tl.float32)
            tl.store(dg_slc + o_n, tl.sum(b_do * b_os, axis=1).to(dg_slc.dtype.element_ty), mask=m_n)
    else:
        tl.store(do_slc + offs, b_do.to(do_slc.dtype.element_ty), mask=m_nv)

    if HAS_CMP:
        b_gc = tl.load(g_cmp + o_n, mask=m_n, other=0.0).to(tl.float32)
        tl.store(do_cmp + offs, (b_do * b_gc[:, None]).to(do_cmp.dtype.element_ty), mask=m_nv)
        if NEED_DG_CMP:
            b_oc = tl.load(o_cmp + offs, mask=m_nv, other=0.0).to(tl.float32)
            tl.store(dg_cmp + o_n, tl.sum(b_do * b_oc, axis=1).to(dg_cmp.dtype.element_ty), mask=m_n)

    if HAS_SWA:
        b_gw = tl.load(g_swa + o_n, mask=m_n, other=0.0).to(tl.float32)
        tl.store(do_swa + offs, (b_do * b_gw[:, None]).to(do_swa.dtype.element_ty), mask=m_nv)
        if NEED_DG_SWA:
            b_ow = tl.load(o_swa + offs, mask=m_nv, other=0.0).to(tl.float32)
            tl.store(dg_swa + o_n, tl.sum(b_do * b_ow, axis=1).to(dg_swa.dtype.element_ty), mask=m_n)


class FusedNSAGateCombineFunction(torch.autograd.Function):

    @staticmethod
    @contiguous
    @autocast_custom_fwd
    def forward(ctx, o_slc, g_slc, o_cmp, g_cmp, o_swa, g_swa):
        N = o_slc.shape[0] * o_slc.shape[1] * o_slc.shape[2]
        V = o_slc.shape[-1]
        BV = max(16, triton.next_power_of_2(V))
        o_out = torch.empty_like(o_slc)

        has_g_slc = g_slc is not None
        has_cmp = o_cmp is not None
        has_swa = o_swa is not None

        def grid(meta):
            return (triton.cdiv(N, meta['BN']),)

        fused_nsa_gate_combine_fwd_kernel[grid](
            o_slc=o_slc,
            g_slc=g_slc if has_g_slc else o_slc,
            o_cmp=o_cmp if has_cmp else o_slc,
            g_cmp=g_cmp if has_cmp else o_slc,
            o_swa=o_swa if has_swa else o_slc,
            g_swa=g_swa if has_swa else o_slc,
            o_out=o_out,
            N=N,
            V=V,
            BV=BV,
            HAS_G_SLC=has_g_slc,
            HAS_CMP=has_cmp,
            HAS_SWA=has_swa,
        )
        ctx.save_for_backward(o_slc, g_slc, o_cmp, g_cmp, o_swa, g_swa)
        return o_out

    @staticmethod
    @contiguous
    @autocast_custom_bwd
    def backward(ctx, do):
        ensure_triton_allocator()
        o_slc, g_slc, o_cmp, g_cmp, o_swa, g_swa = ctx.saved_tensors
        N = o_slc.shape[0] * o_slc.shape[1] * o_slc.shape[2]
        V = o_slc.shape[-1]
        BV = max(16, triton.next_power_of_2(V))

        has_g_slc = g_slc is not None
        has_cmp = o_cmp is not None
        has_swa = o_swa is not None
        need_dg_slc = has_g_slc and ctx.needs_input_grad[1]
        need_dg_cmp = has_cmp and ctx.needs_input_grad[3]
        need_dg_swa = has_swa and ctx.needs_input_grad[5]

        do_slc = torch.empty_like(o_slc)
        dg_slc = torch.empty_like(g_slc) if need_dg_slc else None
        do_cmp = torch.empty_like(o_cmp) if has_cmp else None
        dg_cmp = torch.empty_like(g_cmp) if need_dg_cmp else None
        do_swa = torch.empty_like(o_swa) if has_swa else None
        dg_swa = torch.empty_like(g_swa) if need_dg_swa else None

        def grid(meta):
            return (triton.cdiv(N, meta['BN']),)

        fused_nsa_gate_combine_bwd_kernel[grid](
            do=do,
            o_slc=o_slc,
            g_slc=g_slc if has_g_slc else o_slc,
            o_cmp=o_cmp if has_cmp else o_slc,
            g_cmp=g_cmp if has_cmp else o_slc,
            o_swa=o_swa if has_swa else o_slc,
            g_swa=g_swa if has_swa else o_slc,
            do_slc=do_slc,
            dg_slc=dg_slc if need_dg_slc else o_slc,
            do_cmp=do_cmp if has_cmp else o_slc,
            dg_cmp=dg_cmp if need_dg_cmp else o_slc,
            do_swa=do_swa if has_swa else o_slc,
            dg_swa=dg_swa if need_dg_swa else o_slc,
            N=N,
            V=V,
            BV=BV,
            HAS_G_SLC=has_g_slc,
            HAS_CMP=has_cmp,
            HAS_SWA=has_swa,
            NEED_DG_SLC=need_dg_slc,
            NEED_DG_CMP=need_dg_cmp,
            NEED_DG_SWA=need_dg_swa,
        )
        return do_slc, dg_slc, do_cmp, dg_cmp, do_swa, dg_swa


def fused_nsa_gate_combine(
    o_slc: torch.Tensor,
    g_slc: torch.Tensor | None = None,
    o_cmp: torch.Tensor | None = None,
    g_cmp: torch.Tensor | None = None,
    o_swa: torch.Tensor | None = None,
    g_swa: torch.Tensor | None = None,
) -> torch.Tensor:
    if g_slc is None and o_cmp is None and o_swa is None:
        return o_slc
    if o_slc.is_cuda and o_slc.shape[-1] <= 512:
        return FusedNSAGateCombineFunction.apply(o_slc, g_slc, o_cmp, g_cmp, o_swa, g_swa)
    o = o_slc * g_slc.unsqueeze(-1) if g_slc is not None else o_slc
    if o_cmp is not None:
        o = torch.addcmul(o, o_cmp, g_cmp.unsqueeze(-1))
    if o_swa is not None:
        o = torch.addcmul(o, o_swa, g_swa.unsqueeze(-1))
    return o


@contiguous
def parallel_nsa_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    TK: int,
    lse: torch.Tensor | None,
    block_counts: torch.LongTensor | int,
    block_size: int = 64,
    scale: float = None,
    cu_seqlens: torch.LongTensor | tuple[torch.LongTensor, torch.LongTensor] | None = None,
) -> torch.LongTensor:
    B, TQ, HQ, K, H = *q.shape, k.shape[2]

    assert k.shape[0] == q.shape[0] and k.shape[-1] == q.shape[-1], "The last dimension of k and q must match"
    assert lse is None or lse.shape == (B, TQ, HQ), "The shape of lse must be (B, TQ, HQ)"
    if H == 0 or HQ % H != 0:
        raise ValueError(f"The number of query heads ({HQ}) must be divisible by the number of key/value heads ({H}).")
    G = HQ // H

    if cu_seqlens is not None:
        if isinstance(cu_seqlens, tuple):
            cu_seqlens_q, cu_seqlens_k = cu_seqlens
        else:
            cu_seqlens_q = cu_seqlens_k = cu_seqlens
    else:
        cu_seqlens_q = cu_seqlens_k = None

    # the number of selected blocks for each token
    S = block_counts if isinstance(block_counts, int) else block_counts.max().item()
    S = triton.next_power_of_2(S)
    BS = block_size
    TC = k.shape[1]
    split_k = 128 < K <= 192
    BK = 192 if split_k else max(triton.next_power_of_2(K), 16)
    use_native_topk = (
        _HAS_NATIVE_TOPK
        and TC < 65535
        and _env_flag('FLAG_ATTN_NSA_NATIVE_TOPK', 'FLA_NSA_NATIVE_TOPK', '1') != '0'
    )

    # Fast B200 Two-Stage Top-K (Stage 1: pure tcgen05+TMA+WS score GEMM -> FP16 scores;
    # Stage 2: 1-warp warp-shuffle native tl.topk on packed int32). ~6-9x faster than streaming sort!
    use_two_stage = (
        cu_seqlens_q is None
        and lse is not None
        and use_native_topk
        and 64 <= TC <= 2048
        and TQ >= 64
        and _env_flag('FLAG_ATTN_NSA_TWO_STAGE_TOPK', 'FLA_NSA_TWO_STAGE_TOPK', '1') != '0'
    )
    if use_two_stage:
        BC_s1 = BS
        target_m = 128 if (IS_NVIDIA_BLACKWELL and BK <= 128) else 64
        BQ_s1 = min(max(1, target_m // G), 8, BS, triton.next_power_of_2(TQ))
        BQ_s1 = 1 << (BQ_s1.bit_length() - 1)
        use_tma = can_use_tma(k, max_block_dim=max(BC_s1, 128 if split_k else BK))
        if use_tma:
            ensure_triton_allocator()
        TC_PAD = max(S, triton.next_power_of_2(TC))
        # Cap temporary FP16 score scratch buffer at <= 512 MB (256M FP16 elems) via Q-chunking.
        max_elems = 256 * 1024 * 1024
        q_chunk_size = max(BQ_s1, min(TQ, max_elems // max(1, B * H * TC)))
        q_chunk_size = (q_chunk_size // BQ_s1) * BQ_s1 if q_chunk_size < TQ else TQ
        block_indices = torch.empty(B, TQ, H, S, dtype=torch.int32, device=q.device)
        scores_flat = torch.empty(B * min(TQ, q_chunk_size) * H * TC, dtype=torch.float16, device=q.device)
        num_sms = get_multiprocessor_count(q.device.index) if use_tma else 0
        q_offset_base = TK - TQ
        for q_start in range(0, TQ, q_chunk_size):
            q_end = min(TQ, q_start + q_chunk_size)
            tq_c = q_end - q_start
            q_c = q[:, q_start:q_end].contiguous() if q_chunk_size < TQ else q
            lse_c = lse[:, q_start:q_end].contiguous() if q_chunk_size < TQ else lse
            sc_c = scores_flat[:B * tq_c * H * TC].view(B, tq_c, H, TC)
            ntq_c = triton.cdiv(tq_c, BQ_s1)
            if use_tma and ntq_c > 0:
                grid_t = min(ntq_c, max(1, triton.cdiv(num_sms * 4, max(1, B * H))))
            else:
                grid_t = ntq_c
            parallel_nsa_topk_scores_kernel[(grid_t, B * H)](
                q=q_c,
                k=k,
                lse=lse_c,
                scores=sc_c,
                scale=scale,
                TQ_CHUNK=tq_c,
                TC=TC,
                Q_OFFSET=q_offset_base + q_start,
                NTQ=ntq_c,
                H=H,
                HQ=HQ,
                G=G,
                K=K,
                BC=BC_s1,
                BS=BS,
                BK=BK,
                BQ=BQ_s1,
                SPLIT_K=split_k,
                USE_TMA=use_tma,
            )
            n_rows = B * tq_c * H
            parallel_nsa_topk_select_kernel[(n_rows,)](
                scores=sc_c,
                block_indices=block_indices,
                N_ROWS=n_rows,
                TQ_CHUNK=tq_c,
                TQ_TOTAL=TQ,
                Q_START=q_start,
                TC=TC,
                Q_OFFSET=q_offset_base + q_start,
                H=H,
                BS=BS,
                S=S,
                TC_PAD=TC_PAD,
                num_warps=1,
            )
        return block_indices

    BC = BS
    assert BC >= 2 * S, f"BC ({BC}) must be greater than or equal to 2 * S ({S})"

    is_decode = (cu_seqlens_q is not cu_seqlens_k) or (cu_seqlens_q is None and TQ < TK)
    BQ = _select_topk_bq(G=G, TQ=TQ, BS=BS, is_decode=is_decode, use_native_topk=use_native_topk)
    if cu_seqlens_q is not None:
        chunk_indices_q = prepare_chunk_indices(cu_seqlens_q, BQ) if BQ > 1 else prepare_token_indices(cu_seqlens_q)
        NTQ = len(chunk_indices_q)
    else:
        chunk_indices_q = None
        NTQ = triton.cdiv(TQ, BQ)

    block_indices = torch.zeros(B, TQ, H, S, dtype=torch.int32, device=q.device)
    chunk_offsets = prepare_chunk_offsets(cu_seqlens_k, BS) if cu_seqlens_k is not None else None
    use_tma = can_use_tma(k, max_block_dim=max(BC, 128 if split_k else BK))
    if use_tma:
        ensure_triton_allocator()
    exp2_mode = select_nsa_exp2_mode(use_tma=use_tma, tile_elems=BQ * G * BC)

    if use_tma and NTQ > 0:
        num_sms = get_multiprocessor_count(q.device.index)
        target_ctas = max(1, num_sms * 4)
        grid_t = min(NTQ, max(1, triton.cdiv(target_ctas, max(1, B * H))))
    else:
        grid_t = NTQ
    grid = (grid_t, B * H)
    # the 1st and the last 2 blocks are always selected
    parallel_nsa_kernel_topk[grid](
        q=q,
        k=k,
        lse=lse,
        scale=scale,
        block_indices=block_indices,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        chunk_indices_q=chunk_indices_q,
        chunk_offsets=chunk_offsets,
        TQ=TQ,
        TK=TK,
        TC_TOTAL=k.shape[1],
        NTQ=NTQ,
        H=H,
        HQ=HQ,
        G=G,
        K=K,
        S=S,
        BC=BC,
        BS=BS,
        BK=BK,
        BQ=BQ,
        SPLIT_K=split_k,
        USE_TMA=use_tma,
        USE_NATIVE_TOPK=use_native_topk,
        EXP2_MODE=exp2_mode,
    )
    return block_indices


@contiguous
def parallel_nsa_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.LongTensor,
    block_counts: torch.LongTensor | int,
    block_size: int,
    scale: float,
    cu_seqlens_q: torch.LongTensor | None = None,
    cu_seqlens_k: torch.LongTensor | None = None,
    token_indices_q: torch.LongTensor | None = None,
):
    B, TK, H, K, V, S = *k.shape, v.shape[-1], block_indices.shape[-1]
    _, TQ, HQ, _ = q.shape
    G = HQ // H
    BS = block_size
    split_k = 128 < K <= 192
    if check_shared_mem('hopper', q.device.index):
        BK = 192 if split_k else min(256, max(16, triton.next_power_of_2(K)))
        BV = min(256, max(16, triton.next_power_of_2(V)))
    else:
        BK = 192 if split_k else min(128, max(16, triton.next_power_of_2(K)))
        BV = min(128, max(16, triton.next_power_of_2(V)))
    NK = 1 if split_k else triton.cdiv(K, BK)
    NV = triton.cdiv(V, BV)
    assert NK == 1, "The key dimension can not be larger than 256"

    if cu_seqlens_q is not None and token_indices_q is None:
        token_indices_q = prepare_token_indices(cu_seqlens_q)

    use_tma = can_use_tma(k, v, max_block_dim=max(BS, 128 if split_k else BK, BV))
    if use_tma:
        ensure_triton_allocator()
    exp2_mode = select_nsa_exp2_mode(use_tma=use_tma, tile_elems=G * BS)
    cond_rescale = SUPPORTS_NSA_COND_RESCALE
    # Persistent grid: build TMA descriptors once per CTA and process contiguous tokens per SM for L1/L2 reuse.
    # B200 sweep: for G<=16 (low-warp high-occupancy regime), 16 CTAs/SM maximizes L2/TMA latency hiding.
    if TQ > 0 and (use_tma or TQ >= 8192):
        num_sms = get_multiprocessor_count(q.device.index)
        ctas_per_sm = 16 if G <= 16 else 4
        target_ctas = max(1, num_sms * ctas_per_sm)
        grid_t = min(TQ, max(1, triton.cdiv(target_ctas, max(1, B * H * NV))))
    else:
        grid_t = TQ

    grid = (grid_t, NV, B * H)
    o = torch.empty(B, TQ, HQ, V, dtype=v.dtype, device=q.device)
    lse = torch.empty(B, TQ, HQ, dtype=torch.float, device=q.device)

    parallel_nsa_fwd_kernel[grid](
        q=q,
        k=k,
        v=v,
        o=o,
        lse=lse,
        scale=scale,
        block_indices=block_indices,
        block_counts=block_counts,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        token_indices_q=token_indices_q,
        TQ=TQ,
        TK=TK,
        H=H,
        HQ=HQ,
        G=G,
        K=K,
        V=V,
        S=S,
        BS=BS,
        BK=BK,
        BV=BV,
        SPLIT_K=split_k,
        USE_TMA=use_tma,
        COND_RESCALE=cond_rescale,
        EXP2_MODE=exp2_mode,
    )
    return o, lse


def _bucket_log2(n: int) -> int:
    bits = max(1, n.bit_length())
    for b in (4, 8, 12, 16, 20, 24, 32):
        if bits <= b:
            return b
    return 32


def parallel_nsa_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.LongTensor | int,
    block_size: int = 64,
    scale: float = None,
    cu_seqlens: torch.LongTensor | None = None,
    token_indices: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
):
    B, T, H, K, V, S = *k.shape, v.shape[-1], block_indices.shape[-1]
    HQ = q.shape[2]
    G = HQ // H
    BS = block_size
    split_k = 128 < K <= 192
    BK = 192 if split_k else max(triton.next_power_of_2(K), 16)
    # dq/dk accumulate softmax deltas reduced over the full value dim (delta from
    # parallel_attn_bwd_preprocess spans all of V), so BV must span all of V (NV == 1)
    # to avoid cross-program over-subtraction — same contract as fla/ops/attn/parallel bwd.
    BV = max(triton.next_power_of_2(v.shape[-1]), 16)
    NV = triton.cdiv(V, BV)

    delta = parallel_attn_bwd_preprocess(o, do)

    if cu_seqlens is not None and token_indices is None:
        token_indices = prepare_token_indices(cu_seqlens)

    use_tma = can_use_tma(k, v, max_block_dim=max(BS, BK, BV))
    if use_tma:
        ensure_triton_allocator()
    dq = torch.empty(NV, *q.shape, dtype=q.dtype if NV == 1 else torch.float, device=q.device)
    grid = (T, NV, B * H)
    parallel_nsa_bwd_kernel_dq[grid](
        q=q,
        k=k,
        v=v,
        lse=lse,
        delta=delta,
        do=do,
        dq=dq,
        block_indices=block_indices,
        block_counts=block_counts,
        cu_seqlens=cu_seqlens,
        token_indices=token_indices,
        scale=scale,
        T=T,
        B=B,
        H=H,
        HQ=HQ,
        G=G,
        K=K,
        V=V,
        S=S,
        BS=BS,
        BK=BK,
        BV=BV,
        SPLIT_K=split_k,
        USE_TMA=use_tma,
    )
    dq = dq.squeeze(0) if NV == 1 else dq.sum(0)

    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BS)

    M = triton.cdiv(T, BS) if cu_seqlens is None else triton.cdiv(prepare_lens(cu_seqlens).max().item(), BS)

    # invert the selection into the per-block list of selecting queries (CSR), so the kernel
    # gathers and batches them into one MMA instead of scanning every query tile.
    csr_indices, csr_offsets = prepare_block_csr(
        block_indices=block_indices,
        block_counts=block_counts,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        num_blocks=M,
        block_size=block_size,
    )
    NB = chunk_indices.shape[0] * H if cu_seqlens is not None else B * H * M

    # Split-Q load balancing: NSA always selects block 0 for every query (NQ = T), causing a severe
    # straggler on wide GPUs like B200 (148 SMs). Partition hot blocks into Q_SPLIT chunks so all SMs
    # stay saturated; blocks with 1 split still store directly without atomics.
    use_split_q = (
        NV == 1
        and NB > 0
        and T >= 1024
        and _env_flag('FLAG_ATTN_NSA_SPLIT_Q', 'FLA_NSA_SPLIT_Q', '1') != '0'
    )
    BK_dkv = max(triton.next_power_of_2(K), 16)

    if use_split_q:
        q_split = int(_env_flag('FLAG_ATTN_NSA_DKV_Q_SPLIT', 'FLA_NSA_DKV_Q_SPLIT', '0'))
        if q_split <= 0:
            q_split = max(512, min(2048, S * BS))
        counts = csr_offsets[1:] - csr_offsets[:-1]
        n_splits = (counts + (q_split - 1)) // q_split
        task_offsets = F.pad(n_splits.cumsum(0, dtype=torch.int32), (1, 0))
        total_tasks = int(task_offsets[-1].item())
        if total_tasks == 0:
            return dq, torch.zeros_like(k), torch.zeros_like(v)
        dk_acc = torch.zeros(k.shape, dtype=torch.float32, device=q.device)
        dv_acc = torch.zeros(v.shape, dtype=torch.float32, device=q.device)
        grid = (NV * total_tasks,)
        parallel_nsa_bwd_kernel_dkv[grid](
            q=q,
            k=k,
            v=v,
            lse=lse,
            delta=delta,
            do=do,
            dk=dk_acc,
            dv=dv_acc,
            scale=scale,
            csr_indices=csr_indices,
            csr_offsets=csr_offsets,
            task_offsets=task_offsets,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            NB=NB,
            Q_SPLIT=q_split,
            B=B,
            H=H,
            HQ=HQ,
            G=G,
            K=K,
            V=V,
            TC=M,
            BS=BS,
            BK=BK_dkv,
            BV=BV,
            LOG_NB=_bucket_log2(NB),
        )
        dk = dk_acc.to(k.dtype)
        dv = dv_acc.to(v.dtype)
        return dq, dk, dv

    dk = torch.empty(NV, *k.shape, dtype=k.dtype if NV == 1 else torch.float, device=q.device)
    dv = torch.empty(v.shape, dtype=v.dtype, device=q.device)
    grid = (NV * NB,)
    parallel_nsa_bwd_kernel_dkv[grid](
        q=q,
        k=k,
        v=v,
        lse=lse,
        delta=delta,
        do=do,
        dk=dk,
        dv=dv,
        scale=scale,
        csr_indices=csr_indices,
        csr_offsets=csr_offsets,
        task_offsets=None,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        NB=NB,
        Q_SPLIT=T,
        B=B,
        H=H,
        HQ=HQ,
        G=G,
        K=K,
        V=V,
        TC=M,
        BS=BS,
        BK=BK_dkv,
        BV=BV,
        LOG_NB=1,
    )
    dk = dk.squeeze(0) if NV == 1 else dk.sum(0)
    return dq, dk, dv


class ParallelNSAFunction(torch.autograd.Function):

    @staticmethod
    @contiguous
    @autocast_custom_fwd
    def forward(ctx, q, k, v, block_indices, block_counts, block_size, scale, cu_seqlens):
        ensure_triton_allocator()
        ctx.dtype = q.dtype

        # 2-d sequence indices denoting the cu_seqlens of tokens in each sequence
        # for example, if the passed `cu_seqlens` is [0, 2, 6],
        # then there are 2 and 4 tokens in the 1st and 2nd sequences respectively, and `token_indices` will be
        # [[0, 0], [0, 1], [1, 0], [1, 1], [1, 2], [1, 3]]
        if cu_seqlens is not None:
            if isinstance(cu_seqlens, tuple):
                cu_seqlens_q, cu_seqlens_k = cu_seqlens
            else:
                cu_seqlens_q = cu_seqlens_k = cu_seqlens
            token_indices_q = prepare_token_indices(cu_seqlens_q)
        else:
            cu_seqlens_q = cu_seqlens_k = token_indices_q = None

        o, lse = parallel_nsa_fwd(
            q=q,
            k=k,
            v=v,
            block_indices=block_indices,
            block_counts=block_counts,
            block_size=block_size,
            scale=scale,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            token_indices_q=token_indices_q,
        )
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.block_indices = block_indices
        ctx.block_counts = block_counts
        # Use cu_seqlens of q in backward, as cu_seqlens for q & k are different only for inference
        ctx.cu_seqlens = cu_seqlens_q
        ctx.token_indices = token_indices_q
        ctx.block_size = block_size
        ctx.scale = scale
        # q/k cu_seqlens differ only in cached inference (TQ != TK), where backward is not supported
        ctx.tq_ne_tk = isinstance(cu_seqlens, tuple)
        return o.to(q.dtype)

    @staticmethod
    @contiguous
    @autocast_custom_bwd
    def backward(ctx, do):
        ensure_triton_allocator()
        if ctx.tq_ne_tk:
            raise NotImplementedError(
                "Backward is not supported when `cu_seqlens` differs for queries and keys (cached inference). "
                "Run the forward under `torch.no_grad()`."
            )
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv = parallel_nsa_bwd(
            q=q,
            k=k,
            v=v,
            o=o,
            lse=lse,
            do=do,
            block_indices=ctx.block_indices,
            block_counts=ctx.block_counts,
            block_size=ctx.block_size,
            scale=ctx.scale,
            cu_seqlens=ctx.cu_seqlens,
            token_indices=ctx.token_indices,
        )
        return dq.to(q), dk.to(k), dv.to(v), None, None, None, None, None


@contiguous
def parallel_nsa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_cmp: torch.Tensor | None = None,
    g_slc: torch.Tensor | None = None,
    g_swa: torch.Tensor | None = None,
    block_indices: torch.LongTensor | None = None,
    block_counts: torch.LongTensor | int = 16,
    block_size: int = 64,
    window_size: int = 0,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | tuple[torch.LongTensor, torch.LongTensor] | None = None,
) -> torch.Tensor:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, TQ, HQ, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
            GQA is enforced here: the ratio of query heads (HQ) to key/value heads (H) must be a power of 2 and >= 16.
            This is a kernel tile dimension, which Triton requires to be a power-of-2 block shape.
        v (torch.Tensor):
            values of shape `[B, T, H, V]`.
        g_cmp (torch.Tensor):
            Gate score for compressed attention of shape `[B, TQ, HQ]`.
        g_slc (torch.Tensor):
            Gate score for selected attention of shape `[B, TQ, HQ]`.
        g_swa (torch.Tensor):
            Gate score for sliding attention of shape `[B, TQ, HQ]`.
        block_indices (torch.LongTensor):
            Block indices of shape `[B, TQ, H, S]`.
            `S` is the number of selected blocks for each query token, which is set to 16 in the paper.
            Will override the computed block indices from compression if provided.
        block_counts (Optional[Union[torch.LongTensor, int]]):
            Number of selected blocks for each query.
            If a tensor is provided, with shape `[B, TQ, H]`,
            each query can select the same number of blocks.
            If not provided, it will default to 16.
        block_size (int):
            Selected block size. Default: 64.
        window_size (int):
            Sliding window size. Default: 0.
        scale (Optional[float]):
            Scale factor for attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        cu_seqlens (torch.LongTensor, Tuple[torch.LongTensor, torch.LongTensor] or None):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
            When a tuple is provided, it should contain two tensors: `(cu_seqlens_q, cu_seqlens_k)`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, HQ, V]`.
    """
    assert block_counts is not None, "block counts must be provided for selection"
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(
            f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`. "
            f"Please flatten variable-length inputs before processing.",
        )
    HQ, H = q.shape[2], k.shape[2]
    if H == 0 or HQ % H != 0:
        raise ValueError(f"The number of query heads ({HQ}) must be divisible by the number of key/value heads ({H}).")
    G = HQ // H
    assert G >= 16 and (G & (G - 1)) == 0, "Group size (HQ/H) must be a power of 2 and >= 16 in NSA"

    if cu_seqlens is not None:
        if isinstance(cu_seqlens, tuple):
            cu_seqlens_q, cu_seqlens_k = cu_seqlens
        else:
            cu_seqlens_q = cu_seqlens_k = cu_seqlens
    else:
        cu_seqlens_q = cu_seqlens_k = None
    o_cmp, lse_cmp = None, None
    if g_cmp is not None:
        k_cmp, v_cmp = mean_pooling(k, block_size, cu_seqlens_k), mean_pooling(v, block_size, cu_seqlens_k)
        if block_indices is None:
            o_cmp, lse_cmp, block_indices = parallel_nsa_compression(
                q=q,
                k=k_cmp,
                v=v_cmp,
                TK=k.shape[1],
                block_size=block_size,
                scale=scale,
                cu_seqlens=cu_seqlens,
                block_counts=block_counts,
            )
            if block_indices is None:
                block_indices = parallel_nsa_topk(
                    q=q,
                    k=k_cmp,
                    lse=lse_cmp,
                    TK=k.shape[1],
                    block_counts=block_counts,
                    block_size=block_size,
                    scale=scale,
                    cu_seqlens=cu_seqlens,
                )
        else:
            o_cmp, lse_cmp = parallel_nsa_compression(
                q=q,
                k=k_cmp,
                v=v_cmp,
                TK=k.shape[1],
                block_size=block_size,
                scale=scale,
                cu_seqlens=cu_seqlens,
            )
            warnings.warn("`block_indices` is provided, overriding the selection computed from compression")
    o_slc = ParallelNSAFunction.apply(q, k, v, block_indices, block_counts, block_size, scale, cu_seqlens)
    o_swa = None
    if window_size > 0:
        if cu_seqlens is not None:
            o_swa = flash_attn_varlen_func(
                q.squeeze(0), k.squeeze(0), v.squeeze(0),
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=q.shape[1],
                max_seqlen_k=k.shape[1],
                causal=True,
                window_size=(window_size - 1, 0),
            ).unsqueeze(0)
        else:
            o_swa = flash_attn_func(
                q, k, v,
                causal=True,
                window_size=(window_size - 1, 0),
            )
    return fused_nsa_gate_combine(
        o_slc=o_slc,
        g_slc=g_slc,
        o_cmp=o_cmp,
        g_cmp=g_cmp,
        o_swa=o_swa,
        g_swa=g_swa,
    )
