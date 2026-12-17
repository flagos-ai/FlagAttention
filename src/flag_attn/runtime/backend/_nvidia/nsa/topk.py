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

import torch
import triton
import triton.language as tl

from flag_attn.nsa.index import prepare_chunk_indices, prepare_chunk_offsets, prepare_token_indices
from ._compat import (
    IS_NVIDIA_BLACKWELL,
    autotune_cache_kwargs,
    contiguous,
    exp2,
    get_multiprocessor_count,
    log2,
    make_tensor_descriptor,
    maxnreg_kwargs,
)
from .utils import (
    RCP_LN2,
    SUPPORTS_NSA_WARP_SPEC,
    _HAS_NATIVE_TOPK,
    _bitonic_merge,
    _env_flag,
    can_use_tma,
    ensure_triton_allocator,
    nsa_exp2,
    nsa_num_warps,
    select_nsa_exp2_mode,
    validate_compressed_layout,
)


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


def _build_topk_score_configs():
    warps = nsa_num_warps((2, 4, 8) if IS_NVIDIA_BLACKWELL else (1, 2, 4))
    stages = [2, 3, 4] if IS_NVIDIA_BLACKWELL else [2]
    configs = [
        triton.Config({"WARP_SPECIALIZE": False}, num_warps=w, num_stages=s, **regs)
        for w in warps
        for s in stages
        for regs in ({}, maxnreg_kwargs)
    ]
    if SUPPORTS_NSA_WARP_SPEC:
        ws_warps = [w for w in warps if w >= 4]
        configs += [
            triton.Config({"WARP_SPECIALIZE": True}, num_warps=w, num_stages=s) for w in ws_warps for s in [2, 3, 4]
        ]
    return configs


def _prune_non_tensor_core_configs(configs, args):
    """Keep IEEE/SIMT compilation small without changing fp16/bf16 tuning."""
    q = args.get("q")
    if q is None or q.dtype in (torch.float16, torch.bfloat16):
        return None
    ordinary = [c for c in configs if not c.kwargs.get("WARP_SPECIALIZE", False)]
    if not ordinary:
        return []
    warps = min(4, max(c.num_warps for c in ordinary))
    candidates = [c for c in ordinary if c.num_warps == warps]
    return [
        min(
            candidates,
            key=lambda c: (
                c.kwargs.get("BQ", 1),
                c.num_stages,
                c.maxnreg is not None,
            ),
        )
    ]


def _prune_topk_score_ws(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    use_tma = args.get("USE_TMA", False)
    m_tile = args.get("BQ", 1) * args.get("G", 16)
    if (
        use_tma
        and args.get("G") == 16
        and args.get("BQ") == 8
        and args.get("BK") in (128, 192)
        and args.get("BC") in (32, 64)
    ):
        # B200 sweeps favor four ordinary warps and two pipeline stages.
        # Keep both register policies; WS remains available for other shapes.
        kept = [
            c for c in configs if not c.kwargs.get("WARP_SPECIALIZE", False) and c.num_warps == 4 and c.num_stages == 2
        ]
    else:
        kept = [c for c in configs if not c.kwargs.get("WARP_SPECIALIZE", False) or (use_tma and m_tile >= 64)]
    simt_configs = _prune_non_tensor_core_configs(kept, args)
    return kept if simt_configs is None else simt_configs


@triton.autotune(
    configs=_build_topk_score_configs(),
    key=["BC", "BS", "BK", "G", "BQ", "SPLIT_K", "USE_TMA", "T_BUCKET", "Q_TMA"],
    prune_configs_by={"early_config_prune": _prune_topk_score_ws},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["TQ_CHUNK", "TQ_TOTAL", "Q_START", "TC", "TC_TOTAL", "Q_OFFSET", "NTQ"])
def parallel_nsa_topk_scores_kernel(
    q,
    k,
    lse,
    scores,
    scale,
    TQ_CHUNK,
    TQ_TOTAL,
    Q_START,
    TC,
    TC_TOTAL,
    T_BUCKET: tl.constexpr,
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
    Q_TMA: tl.constexpr = False,
):
    """Stage 1 of B200 Two-Stage Top-K: pure tcgen05+TMA+WS score reduction Q@K_cmp^T -> FP16 scores[B, TQ, H, TC]."""
    pid_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    scale_log2 = scale * RCP_LN2
    TQ_i32 = TQ_CHUNK.to(tl.int32)
    TC_i32 = TC.to(tl.int32)
    Q_OFF = Q_OFFSET.to(tl.int32)

    bos_q = i_b * TQ_TOTAL.to(tl.int64) + Q_START.to(tl.int64)
    boc = i_b * TC_TOTAL.to(tl.int64)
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
    i_tb = NTQ64 - 1 - pid_t
    t_first = (i_tb * BQ).to(tl.int32)
    t_last = tl.minimum(t_first + BQ - 1, TQ_i32 - 1)
    o_q = t_first + o_qg // G
    m_row = (o_q < TQ_i32) & (o_g < HQ)

    if USE_TMA and Q_TMA:
        q_base = q + bos_q * (HQ * K) + i_h * G * K
        if SPLIT_K:
            q_desc1 = make_tensor_descriptor(
                base=q_base, shape=[TQ_i32, G, K], strides=[HQ * K, K, 1], block_shape=[BQ, G, 128]
            )
            q_desc2 = make_tensor_descriptor(
                base=q_base, shape=[TQ_i32, G, K], strides=[HQ * K, K, 1], block_shape=[BQ, G, 64]
            )
            b_q1 = tl.reshape(q_desc1.load([t_first, 0, 0]), [BQ * G, 128])
            b_q2 = tl.reshape(q_desc2.load([t_first, 0, 128]), [BQ * G, 64])
        else:
            q_desc = make_tensor_descriptor(
                base=q_base, shape=[TQ_i32, G, K], strides=[HQ * K, K, 1], block_shape=[BQ, G, BK]
            )
            b_q = tl.reshape(q_desc.load([t_first, 0, 0]), [BQ * G, BK])
    else:
        q_row_base = q + (bos_q + o_q[:, None].to(tl.int64)) * (HQ * K) + o_g[:, None].to(tl.int64) * K
        if SPLIT_K:
            b_q1 = tl.load(q_row_base + o_d1[None, :], mask=m_row[:, None], other=0.0)
            b_q2 = tl.load(q_row_base + o_d2[None, :], mask=m_row[:, None] & (o_d2[None, :] < K), other=0.0)
        else:
            b_q = tl.load(q_row_base + o_d[None, :], mask=m_row[:, None] & (o_d[None, :] < K), other=0.0)

    if lse is None:
        nc_r = tl.minimum(tl.where(m_row, (o_q + Q_OFF + 1) // BS, 0), TC_i32)
        nc_max = tl.minimum((t_last + Q_OFF + 1) // BS, TC_i32)
        b_m = tl.full((BQ * G,), float("-inf"), tl.float32)
        b_acc = tl.full((BQ * G,), 0, tl.float32)
        for i_c in range(0, nc_max, BC):
            o_c = i_c + tl.arange(0, BC)
            if USE_TMA:
                if SPLIT_K:
                    b_k1 = k_desc1.load([i_c, 0])
                    b_k2 = k_desc2.load([i_c, 128])
                else:
                    b_k = k_desc.load([i_c, 0])
            else:
                if SPLIT_K:
                    b_k1 = tl.load(
                        k_base + o_c[:, None].to(tl.int64) * H * K + o_d1[None, :],
                        mask=(o_c[:, None] < TC_i32),
                        other=0.0,
                    )
                    b_k2 = tl.load(
                        k_base + o_c[:, None].to(tl.int64) * H * K + o_d2[None, :],
                        mask=(o_c[:, None] < TC_i32) & (o_d2[None, :] < K),
                        other=0.0,
                    )
                else:
                    b_k = tl.load(
                        k_base + o_c[:, None].to(tl.int64) * H * K + o_d[None, :],
                        mask=(o_c[:, None] < TC_i32) & (o_d[None, :] < K),
                        other=0.0,
                    )
            if SPLIT_K:
                logits = tl.dot(b_q1, tl.trans(b_k1), tl.full((BQ * G, BC), 0, tl.float32))
                logits = tl.dot(b_q2, tl.trans(b_k2), logits)
            else:
                logits = tl.dot(b_q, tl.trans(b_k))
            logits = tl.where(o_c[None, :] < nc_r[:, None], logits * scale_log2, float("-inf"))
            m_new = tl.maximum(b_m, tl.max(logits, 1))
            safe_m = tl.where(m_new == float("-inf"), 0.0, m_new)
            b_acc = b_acc * exp2(b_m - safe_m) + tl.sum(exp2(logits - safe_m[:, None]), 1)
            b_m = m_new
        lse_log2 = tl.where(nc_r > 0, b_m + log2(tl.maximum(b_acc, 1.0e-30)), 0.0)
        b_lse_3d = tl.reshape(lse_log2, (BQ, G))
    else:
        p_lse = lse + (bos_q + o_q.to(tl.int64)) * HQ + o_g.to(tl.int64)
        b_lse_3d = tl.reshape(tl.load(p_lse, mask=m_row, other=0.0).to(tl.float32) * RCP_LN2, [BQ, G])

    o_q_tok = t_first + tl.arange(0, BQ)
    m_q_tok = o_q_tok < TQ_i32
    ic_r = tl.where(m_q_tok, (o_q_tok + Q_OFF) // BS, -1)
    IC_max = tl.minimum((t_last + Q_OFF) // BS, TC_i32)
    scores_row_base = scores + ((i_b * TQ_CHUNK.to(tl.int64) + o_q_tok[:, None].to(tl.int64)) * H + i_h) * TC_i32.to(
        tl.int64
    )

    if WARP_SPECIALIZE:
        for i_c in tl.range(0, IC_max, BC, warp_specialize=True):
            o_c = i_c + tl.arange(0, BC)
            if SPLIT_K:
                b_k1 = k_desc1.load([i_c, 0])
                b_k2 = k_desc2.load([i_c, 128])
                b_s2 = tl.dot(b_q1, tl.trans(b_k1), tl.full((BQ * G, BC), 0, tl.float32))
                b_s2 = tl.dot(b_q2, tl.trans(b_k2), b_s2)
            else:
                b_k = k_desc.load([i_c, 0])
                b_s2 = tl.dot(b_q, tl.trans(b_k))
            b_s3 = tl.reshape(b_s2, [BQ, G, BC])
            b_p = tl.sum(exp2(b_s3 * scale_log2 - b_lse_3d[:, :, None]), 1)
            m_st = m_q_tok[:, None] & (o_c[None, :] < ic_r[:, None]) & (o_c[None, :] < TC_i32)
            tl.store(scores_row_base + o_c[None, :], tl.minimum(b_p, 65504.0).to(scores.dtype.element_ty), mask=m_st)
    else:
        for i_c in range(0, IC_max, BC):
            o_c = i_c + tl.arange(0, BC)
            if USE_TMA:
                if SPLIT_K:
                    b_k1 = k_desc1.load([i_c, 0])
                    b_k2 = k_desc2.load([i_c, 128])
                    b_s2 = tl.dot(b_q1, tl.trans(b_k1), tl.full((BQ * G, BC), 0, tl.float32))
                    b_s2 = tl.dot(b_q2, tl.trans(b_k2), b_s2)
                else:
                    b_k = k_desc.load([i_c, 0])
                    b_s2 = tl.dot(b_q, tl.trans(b_k))
            else:
                m_c_load = o_c < TC_i32
                o_c64 = o_c.to(tl.int64)
                if SPLIT_K:
                    b_k1 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d1[None, :], mask=m_c_load[:, None], other=0.0)
                    b_k2 = tl.load(
                        k_base + o_c64[:, None] * (H * K) + o_d2[None, :],
                        mask=m_c_load[:, None] & (o_d2[None, :] < K),
                        other=0.0,
                    )
                    b_s2 = tl.dot(b_q1, tl.trans(b_k1), tl.full((BQ * G, BC), 0, tl.float32))
                    b_s2 = tl.dot(b_q2, tl.trans(b_k2), b_s2)
                else:
                    b_k = tl.load(
                        k_base + o_c64[:, None] * (H * K) + o_d[None, :],
                        mask=m_c_load[:, None] & (o_d[None, :] < K),
                        other=0.0,
                    )
                    b_s2 = tl.dot(b_q, tl.trans(b_k))
            b_s3 = tl.reshape(b_s2, [BQ, G, BC])
            b_p = tl.sum(exp2(b_s3 * scale_log2 - b_lse_3d[:, :, None]), 1)
            m_st = m_q_tok[:, None] & (o_c[None, :] < ic_r[:, None]) & (o_c[None, :] < TC_i32)
            tl.store(scores_row_base + o_c[None, :], tl.minimum(b_p, 65504.0).to(scores.dtype.element_ty), mask=m_st)


@triton.jit
def _pack_topk_scores(value, o_c, ic):
    # Positive float bits rank by score. Invert the low 16 bits so smaller indices win ties.
    forced = (o_c == 0) | (o_c == ic - 1) | (o_c == ic)
    if value.dtype == tl.float32:
        bits = value.to(tl.uint32, bitcast=True).to(tl.int64)
        key = tl.where(forced, 0x7FFFFFFF, bits + 1)
    else:
        bits = value.to(tl.uint16, bitcast=True).to(tl.int32)
        key = tl.where(forced, 0x7FFF, bits + 1)
    return tl.where(o_c <= ic, (key << 16) | (0xFFFF - o_c), 0)


@triton.jit(do_not_specialize=["N_ROWS", "TQ_CHUNK", "TQ_TOTAL", "Q_START", "TC", "Q_OFFSET"])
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
    ROWS: tl.constexpr,
):
    """Select several rows per CTA with deterministic score/index packing."""
    pid = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    valid = pid < N_ROWS
    tq_c64 = TQ_CHUNK.to(tl.int64)
    i_b = pid // (tq_c64 * H)
    rem = pid % (tq_c64 * H)
    t_local = (rem // H).to(tl.int32)
    i_h = rem % H
    ic = ((t_local + Q_OFFSET.to(tl.int32)) // BS)[:, None]

    out_row = (i_b * TQ_TOTAL.to(tl.int64) + Q_START.to(tl.int64) + t_local.to(tl.int64)) * H + i_h
    # Only ic <= 2 makes every available block a forced block.
    if tl.max(tl.where(valid[:, None], ic, 0)) <= 2:
        idx = tl.arange(0, S)[None, :]
        tl.store(
            block_indices + out_row[:, None] * S + idx,
            tl.where(idx <= ic, idx, -1).to(block_indices.dtype.element_ty),
            mask=valid[:, None],
        )
    else:
        o_c = tl.arange(0, TC_PAD)[None, :]
        m_load = (o_c < ic) & (o_c < TC.to(tl.int32))
        value = tl.load(scores + pid[:, None] * TC.to(tl.int64) + o_c, mask=m_load & valid[:, None], other=0.0)
        packed = _pack_topk_scores(value, o_c, ic)
        top_packed = tl.topk(packed, S, dim=1)
        top_idx = tl.where(top_packed > 0, 0xFFFF - (top_packed & 0xFFFF), -1)
        tl.store(
            block_indices + out_row[:, None] * S + tl.arange(0, S)[None, :],
            top_idx.to(block_indices.dtype.element_ty),
            mask=valid[:, None],
        )


def _build_topk_configs():
    warps = nsa_num_warps((2, 4, 8) if IS_NVIDIA_BLACKWELL else (1, 2, 4))
    stages = [2, 3, 4] if IS_NVIDIA_BLACKWELL else [2]
    return [triton.Config({}, num_warps=w, num_stages=s, **maxnreg_kwargs) for w in warps for s in stages]


def _prune_topk_configs(configs, nargs, **kwargs):
    simt_configs = _prune_non_tensor_core_configs(configs, {**(nargs or {}), **kwargs})
    return configs if simt_configs is None else simt_configs


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens_q"] is not None,
    }
)
@triton.autotune(
    configs=_build_topk_configs(),
    key=["BC", "BS", "BK", "G", "BQ", "S", "SPLIT_K", "USE_TMA", "USE_NATIVE_TOPK", "FP32_QUERY", "EXP2_MODE"],
    prune_configs_by={"early_config_prune": _prune_topk_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["TQ", "TK", "TC_TOTAL", "NTQ"])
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
    FP32_QUERY: tl.constexpr,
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
                k_desc1 = make_tensor_descriptor(
                    base=k_base_global, shape=[TC_all, K], strides=[H * K, 1], block_shape=[BC, 128]
                )
                k_desc2 = make_tensor_descriptor(
                    base=k_base_global, shape=[TC_all, K], strides=[H * K, 1], block_shape=[BC, 64]
                )
            else:
                k_desc = make_tensor_descriptor(
                    base=k_base_global, shape=[TC_all, K], strides=[H * K, 1], block_shape=[BC, BK]
                )
    else:
        TQ_seq = TQ.to(tl.int32)
        TK_seq = TK.to(tl.int32)
        TC_seq = TC_TOTAL.to(tl.int32)
        bos_q = i_b * TQ_seq.to(tl.int64)
        boc = i_b * TC_seq.to(tl.int64)
        k_base_seq = k + (boc * H + i_h) * K
        if USE_TMA:
            if SPLIT_K:
                k_desc1 = make_tensor_descriptor(
                    base=k_base_seq, shape=[TC_seq, K], strides=[H * K, 1], block_shape=[BC, 128]
                )
                k_desc2 = make_tensor_descriptor(
                    base=k_base_seq, shape=[TC_seq, K], strides=[H * K, 1], block_shape=[BC, 64]
                )
            else:
                k_desc = make_tensor_descriptor(
                    base=k_base_seq, shape=[TC_seq, K], strides=[H * K, 1], block_shape=[BC, BK]
                )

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
            boc = tl.load(chunk_offsets + i_n).to(tl.int64)
            # Bound every local tile by the remaining packed allocation without a host sync.
            remaining = tl.maximum(TC_TOTAL.to(tl.int64) - boc, 0)
            TC_seq = tl.minimum(tl.cdiv(TK_seq, BS), remaining).to(tl.int32)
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
            nc_r = tl.minimum(tl.where(m_row, (o_q + Q_OFFSET + 1) // BS, 0), TC_seq)
            NC_max = tl.minimum((t_last + Q_OFFSET + 1) // BS, TC_seq)
            b_m = tl.full([BQ * G], float("-inf"), dtype=tl.float32)
            b_acc = tl.zeros([BQ * G], dtype=tl.float32)
            for i_c in range(0, NC_max, BC):
                o_c = i_c + tl.arange(0, BC)
                if USE_TMA:
                    if SPLIT_K:
                        b_k1 = k_desc1.load([boc_tma + i_c, 0])
                        b_k2 = k_desc2.load([boc_tma + i_c, 128])
                        b_s = tl.dot(b_q1, tl.trans(b_k1), tl.full((BQ * G, BC), 0, tl.float32))
                        b_s = tl.dot(b_q2, tl.trans(b_k2), b_s) * scale_log2
                    else:
                        b_k = k_desc.load([boc_tma + i_c, 0])
                        b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                else:
                    m_c_load = o_c < TC_seq
                    o_c64 = o_c.to(tl.int64)
                    if SPLIT_K:
                        b_k1 = tl.load(
                            k_base + o_c64[:, None] * (H * K) + o_d1[None, :], mask=m_c_load[:, None], other=0.0
                        )
                        b_k2 = tl.load(
                            k_base + o_c64[:, None] * (H * K) + o_d2[None, :],
                            mask=m_c_load[:, None] & (o_d2[None, :] < K),
                            other=0.0,
                        )
                        b_s = tl.dot(b_q1, tl.trans(b_k1), tl.full((BQ * G, BC), 0, tl.float32))
                        b_s = tl.dot(b_q2, tl.trans(b_k2), b_s) * scale_log2
                    else:
                        b_k = tl.load(
                            k_base + o_c64[:, None] * (H * K) + o_d[None, :],
                            mask=m_c_load[:, None] & (o_d[None, :] < K),
                            other=0.0,
                        )
                        b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2

                b_s = tl.where(o_c[None, :] < nc_r[:, None], b_s, float("-inf"))

                b_m, b_mp = tl.maximum(b_m, tl.max(b_s, 1)), b_m
                b_mw = tl.where(b_m == float("-inf"), 0.0, b_m)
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
            acc_top = tl.zeros([BQ, S], dtype=tl.int64)
            use_fp32_seq = FP32_QUERY or (TC_seq <= 256)
            for i_c in range(0, IC_max + 1, BC):
                o_c = i_c + tl.arange(0, BC)
                if USE_TMA:
                    if i_c < TC_seq:
                        if SPLIT_K:
                            b_k1 = k_desc1.load([boc_tma + i_c, 0])
                            b_k2 = k_desc2.load([boc_tma + i_c, 128])
                            b_s2 = tl.dot(b_q1, tl.trans(b_k1), tl.full((BQ * G, BC), 0, tl.float32))
                            b_s2 = tl.dot(b_q2, tl.trans(b_k2), b_s2) * scale_log2
                        else:
                            b_k = k_desc.load([boc_tma + i_c, 0])
                            b_s2 = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                    else:
                        b_s2 = tl.full([BQ * G, BC], float("-inf"), tl.float32)
                else:
                    m_c_load = o_c < TC_seq
                    o_c64 = o_c.to(tl.int64)
                    if SPLIT_K:
                        b_k1 = tl.load(
                            k_base + o_c64[:, None] * (H * K) + o_d1[None, :], mask=m_c_load[:, None], other=0.0
                        )
                        b_k2 = tl.load(
                            k_base + o_c64[:, None] * (H * K) + o_d2[None, :],
                            mask=m_c_load[:, None] & (o_d2[None, :] < K),
                            other=0.0,
                        )
                        b_s2 = tl.dot(b_q1, tl.trans(b_k1), tl.full((BQ * G, BC), 0, tl.float32))
                        b_s2 = tl.dot(b_q2, tl.trans(b_k2), b_s2) * scale_log2
                    else:
                        b_k = tl.load(
                            k_base + o_c64[:, None] * (H * K) + o_d[None, :],
                            mask=m_c_load[:, None] & (o_d[None, :] < K),
                            other=0.0,
                        )
                        b_s2 = tl.dot(b_q, tl.trans(b_k)) * scale_log2

                b_s3 = tl.reshape(b_s2, [BQ, G, BC])
                valid_score = (o_c[None, :] < ic_r[:, None]) & (o_c[None, :] < TC_seq)
                b_s3 = tl.where(valid_score[:, None, :], b_s3, float("-inf"))
                p_sum = tl.sum(nsa_exp2(b_s3 - b_lse_3d[:, :, None], EXP2_MODE), 1)
                forced = (o_c[None, :] == 0) | (o_c[None, :] == ic_r[:, None] - 1) | (o_c[None, :] == ic_r[:, None])
                in_range = o_c[None, :] <= ic_r[:, None]
                if use_fp32_seq:
                    p_u32 = tl.maximum(p_sum, 0.0).to(tl.uint32, bitcast=True).to(tl.int64)
                    key = tl.where(forced, 0x7FFFFFFF, p_u32 + 1)
                else:
                    p_u16 = tl.minimum(tl.maximum(p_sum, 0.0), 65504.0).to(tl.float16)
                    p_u16 = p_u16.to(tl.uint16, bitcast=True).to(tl.int64)
                    key = tl.where(forced, 0x7FFF, p_u16 + 1)
                packed = tl.where(
                    in_range,
                    (key << 16) | (0xFFFF - o_c[None, :]).to(tl.int64),
                    tl.zeros([BQ, BC], dtype=tl.int64),
                )
                cur_top = tl.topk(packed, S, dim=1)
                if i_c == 0:
                    acc_top = cur_top
                else:
                    merged = tl.reshape(tl.join(acc_top, cur_top), [BQ, 2 * S])
                    acc_top = tl.topk(merged, S, dim=1)
            b_top = tl.where(acc_top > 0, (0xFFFF - (acc_top & 0xFFFF)).to(tl.int32), -1)
        else:
            b_i = tl.full([BQ, BC], -1.0, dtype=tl.float32)
            o_i = tl.full([BQ, BC], -1, dtype=tl.int32)

            for i_c in range(0, IC_max + 1, BC):
                o_c = i_c + tl.arange(0, BC)
                if USE_TMA:
                    if i_c < TC_seq:
                        if SPLIT_K:
                            b_k1 = k_desc1.load([boc_tma + i_c, 0])
                            b_k2 = k_desc2.load([boc_tma + i_c, 128])
                            b_s2 = tl.dot(b_q1, tl.trans(b_k1), tl.full((BQ * G, BC), 0, tl.float32))
                            b_s2 = tl.dot(b_q2, tl.trans(b_k2), b_s2) * scale_log2
                        else:
                            b_k = k_desc.load([boc_tma + i_c, 0])
                            b_s2 = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                    else:
                        b_s2 = tl.full([BQ * G, BC], float("-inf"), tl.float32)
                else:
                    m_c_load = o_c < TC_seq
                    o_c64 = o_c.to(tl.int64)
                    if SPLIT_K:
                        b_k1 = tl.load(
                            k_base + o_c64[:, None] * (H * K) + o_d1[None, :], mask=m_c_load[:, None], other=0.0
                        )
                        b_k2 = tl.load(
                            k_base + o_c64[:, None] * (H * K) + o_d2[None, :],
                            mask=m_c_load[:, None] & (o_d2[None, :] < K),
                            other=0.0,
                        )
                        b_s2 = tl.dot(b_q1, tl.trans(b_k1), tl.full((BQ * G, BC), 0, tl.float32))
                        b_s2 = tl.dot(b_q2, tl.trans(b_k2), b_s2) * scale_log2
                    else:
                        b_k = tl.load(
                            k_base + o_c64[:, None] * (H * K) + o_d[None, :],
                            mask=m_c_load[:, None] & (o_d[None, :] < K),
                            other=0.0,
                        )
                        b_s2 = tl.dot(b_q, tl.trans(b_k)) * scale_log2

                b_s3 = tl.reshape(b_s2, [BQ, G, BC])
                valid_score = (o_c[None, :] < ic_r[:, None]) & (o_c[None, :] < TC_seq)
                b_s3 = tl.where(valid_score[:, None, :], b_s3, float("-inf"))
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
    token_indices: torch.LongTensor | None = None,
) -> torch.LongTensor:
    B, TQ, HQ, K, H = *q.shape, k.shape[2]
    if scale is None:
        scale = K**-0.5

    assert k.shape[-1] == q.shape[-1], "The last dimension of k and q must match"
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

    validate_compressed_layout(q, k, TK, block_size, cu_seqlens_q, cu_seqlens_k)

    # Both kernels select a common width. Attention masks per-token counts.
    count_max = (
        block_counts
        if isinstance(block_counts, int)
        else (int(block_counts.max().item()) if block_counts.numel() else 0)
    )
    S = max(1, triton.next_power_of_2(count_max))
    if count_max <= 0 or TQ == 0:
        return torch.full((B, TQ, H, S), -1, dtype=torch.int32, device=q.device)
    BS = block_size
    TC = k.shape[1]
    split_k = 128 < K <= 192
    BK = 192 if split_k else max(triton.next_power_of_2(K), 16)
    use_native_topk = (
        _HAS_NATIVE_TOPK and TC < 65535 and _env_flag("FLAG_ATTN_NSA_NATIVE_TOPK", "FLA_NSA_NATIVE_TOPK", "1") != "0"
    )

    # Only unpack when the streaming merge cannot fit two sets of S candidates.
    if cu_seqlens_q is not None and use_native_topk and BS < 2 * S:
        bounds_q = cu_seqlens_q.tolist()
        bounds_k = cu_seqlens_k.tolist()
        selections = []
        k_start = 0
        for qa, qb, ka, kb in zip(bounds_q[:-1], bounds_q[1:], bounds_k[:-1], bounds_k[1:]):
            kc = triton.cdiv(kb - ka, block_size)
            selections.append(
                parallel_nsa_topk(
                    q[:, qa:qb],
                    k[:, k_start : k_start + kc],
                    kb - ka,
                    lse[:, qa:qb] if lse is not None else None,
                    block_counts[:, qa:qb] if torch.is_tensor(block_counts) else block_counts,
                    block_size,
                    scale,
                )
            )
            k_start += kc
        if selections:
            selections = [torch.nn.functional.pad(x, (0, S - x.shape[-1]), value=-1) for x in selections]
            return torch.cat(selections, dim=1)
        return torch.empty(B, TQ, H, S, dtype=torch.int32, device=q.device)

    fp32_query = q.dtype == torch.float32
    use_two_stage = (
        cu_seqlens_q is None
        and use_native_topk
        and 1 <= TC <= 4096
        and TQ >= 1
        and _env_flag("FLAG_ATTN_NSA_TWO_STAGE_TOPK", "FLA_NSA_TWO_STAGE_TOPK", "1") != "0"
    )
    if use_two_stage:
        # GPU 1 B200 sweep: BC=32 for K=128/192; query TMA wins only at K<=128.
        BC_s1 = int(os.environ.get("FLAG_ATTN_NSA_TOPK_BC", str(32 if K <= 192 and IS_NVIDIA_BLACKWELL else BS)))
        target_m = 128 if IS_NVIDIA_BLACKWELL else 64
        BQ_s1 = min(max(1, target_m // G), 8, BS)
        BQ_s1 = int(os.environ.get("FLAG_ATTN_NSA_TOPK_BQ", str(1 << (BQ_s1.bit_length() - 1))))
        use_tma = can_use_tma(k, max_block_dim=max(BC_s1, 128 if split_k else BK))
        if use_tma:
            ensure_triton_allocator()
        # Keep score scratch below L2 capacity, including multi-batch workloads.
        q_chunk_size = min(TQ, int(os.environ.get("FLAG_ATTN_NSA_TOPK_CHUNK", "16384")))
        q_chunk_size = min(q_chunk_size, max(BQ_s1, (128 * 1024 * 1024) // (2 * B * H * TC)))
        q_chunk_size = max(BQ_s1, q_chunk_size // BQ_s1 * BQ_s1)
        block_indices = torch.empty(B, TQ, H, S, dtype=torch.int32, device=q.device)
        # Full and cached queries must use the same score precision.
        # Keep FP16 scratch for large fp16/bf16 compressed sequences.
        score_dtype = torch.float32 if fp32_query or TC <= 256 else torch.float16
        scores_flat = torch.empty(B * min(TQ, q_chunk_size) * H * TC, dtype=score_dtype, device=q.device)
        q_offset_base = TK - TQ
        for q_start in range(0, TQ, q_chunk_size):
            q_end = min(TQ, q_start + q_chunk_size)
            tq_c = q_end - q_start
            # Selection includes the current block even when it has no compressed key.
            logical_blocks = (q_end - 1 + q_offset_base) // BS + 1
            tc_chunk = min(TC, max(16, triton.cdiv(logical_blocks, 16) * 16))
            tc_pad = max(S, triton.next_power_of_2(max(tc_chunk, logical_blocks)))
            sc_c = scores_flat[: B * tq_c * H * tc_chunk].view(B, tq_c, H, tc_chunk)
            ntq_c = triton.cdiv(tq_c, BQ_s1)
            grid_t = ntq_c
            parallel_nsa_topk_scores_kernel[(grid_t, B * H)](
                q=q,
                k=k,
                lse=lse,
                scores=sc_c,
                scale=scale,
                TQ_CHUNK=tq_c,
                TQ_TOTAL=TQ,
                Q_START=q_start,
                TC=tc_chunk,
                TC_TOTAL=TC,
                T_BUCKET=tc_pad,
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
                Q_TMA=(
                    os.environ.get("FLAG_ATTN_NSA_TOPK_Q_TMA", "1" if K <= 128 else "0") == "1"
                    and can_use_tma(q, max_block_dim=max(128 if split_k else BK, G, BQ_s1))
                ),
            )
            n_rows = B * tq_c * H
            rows_default = 4 if TC <= 128 else (2 if TC <= 512 else 1)
            rows_s2 = int(os.environ.get("FLAG_ATTN_NSA_TOPK_ROWS", str(rows_default)))
            warps_s2 = int(os.environ.get("FLAG_ATTN_NSA_TOPK_SELECT_WARPS", "1"))
            if warps_s2 not in nsa_num_warps((1, 2, 4)):
                raise ValueError("Unsafe Top-K selection warp count")
            parallel_nsa_topk_select_kernel[(triton.cdiv(n_rows, rows_s2),)](
                scores=sc_c,
                block_indices=block_indices,
                N_ROWS=n_rows,
                TQ_CHUNK=tq_c,
                TQ_TOTAL=TQ,
                Q_START=q_start,
                TC=tc_chunk,
                Q_OFFSET=q_offset_base + q_start,
                H=H,
                BS=BS,
                S=S,
                TC_PAD=tc_pad,
                ROWS=rows_s2,
                num_warps=warps_s2,
            )
        return block_indices

    BC = BS
    assert BC >= 2 * S, f"BC ({BC}) must be greater than or equal to 2 * S ({S})"

    is_decode = (cu_seqlens_q is not cu_seqlens_k) or (cu_seqlens_q is None and TQ < TK)
    BQ = _select_topk_bq(G=G, TQ=TQ, BS=BS, is_decode=is_decode, use_native_topk=use_native_topk)
    if cu_seqlens_q is not None:
        chunk_indices_q = (
            prepare_chunk_indices(cu_seqlens_q, BQ)
            if BQ > 1
            else (token_indices if token_indices is not None else prepare_token_indices(cu_seqlens_q))
        )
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
        FP32_QUERY=fp32_query,
        EXP2_MODE=exp2_mode,
    )
    return block_indices
