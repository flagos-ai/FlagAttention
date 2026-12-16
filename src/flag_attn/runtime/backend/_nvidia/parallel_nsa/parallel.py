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

from .ops import (
    fused_nsa_gate_combine,
    nvidia_mean_pooling_kv,
    parallel_attn_bwd_preprocess,
    nvidia_mean_pooling_kv_fwd,
    nvidia_mean_pooling_kv_bwd,
    fused_nsa_gate_combine_backward_with_delta,
)
from .compression import parallel_nsa_compression, parallel_nsa_compression_fwd, parallel_nsa_compression_bwd
from .utils import (
    _env_flag,
    LN2,
    NSA_RESCALE_THRESHOLD,
    RCP_LN2,
    SUPPORTS_NSA_COND_RESCALE,
    SUPPORTS_NSA_WARP_SPEC,
    can_use_tma,
    ensure_triton_allocator,
    nsa_exp2,
    nsa_num_warps,
    scalar_max_1d,
    select_nsa_exp2_mode,
)
from .csr import prepare_block_csr
from flag_attn.parallel_nsa.index import prepare_chunk_indices, prepare_token_indices
from ._compat import exp2, log2, make_tensor_descriptor
from .topk import parallel_nsa_topk
from ._compat import (
    IS_NVIDIA_BLACKWELL,
    autocast_custom_bwd,
    autocast_custom_fwd,
    autotune_cache_kwargs,
    check_shared_mem,
    contiguous,
    get_multiprocessor_count,
)

try:
    from flash_attn import flash_attn_func, flash_attn_varlen_func
except ImportError:
    warnings.warn(
        "Flash Attention is not installed. Please install it via `pip install flash-attn --no-build-isolation`",
        category=ImportWarning,
    )
    flash_attn_func = flash_attn_varlen_func = None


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


def _prune_tma_warp_spec(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    use_tma = args.get("USE_TMA", False)
    G = args.get("G", 16)
    kept = []
    for c in configs:
        ws = c.kwargs.get("WARP_SPECIALIZE", False)
        if ws and "TILE_T" in args and IS_NVIDIA_BLACKWELL and triton.__version__.startswith("3.7."):
            # Triton 3.7 warp specialization stalls compiling the persistent selected loop.
            continue
        if ws and (not use_tma or G <= 16):
            # For G=16, low-warp high-CTA-occupancy (matching NVIDIA's 1-warp HMMA design)
            # outperforms heavy warp-specialized CTAs; reserve warp_specialize for G>=32.
            continue
        if G <= 16 and c.num_warps >= 8:
            continue
        kept.append(c)
    simt_configs = _prune_non_tensor_core_configs(kept, args)
    return kept if simt_configs is None else simt_configs


def _build_selected_configs(tune_registers=False):
    warps = nsa_num_warps((1, 2, 4, 8))
    stages = [1, 2, 3, 4] if IS_NVIDIA_BLACKWELL else [1, 2, 3]
    registers = [None, 96, 128, 168, 255] if IS_NVIDIA_BLACKWELL and tune_registers else [255]
    configs = [
        triton.Config({"WARP_SPECIALIZE": False}, num_warps=w, num_stages=s, **({} if r is None else {"maxnreg": r}))
        for w in warps
        for s in stages
        for r in registers
    ]
    if SUPPORTS_NSA_WARP_SPEC:
        configs += [
            triton.Config({"WARP_SPECIALIZE": True}, num_warps=w, num_stages=s)
            for w in warps
            if w >= 4
            for s in [2, 3, 4]
        ]
    return configs


@triton.jit
def _selected_fwd_softmax_update(
    b_s,
    b_o,
    b_m,
    b_acc,
    o_s,
    q_pos,
    TK,
    valid,
    COND_RESCALE: tl.constexpr,
    EXP2_MODE: tl.constexpr,
):
    m_causal = valid & (q_pos >= o_s) & (o_s < TK)
    b_s = tl.where(m_causal[None, :], b_s, float("-inf"))
    m_new = tl.maximum(b_m, tl.max(b_s, 1))
    if COND_RESCALE:
        # FlashAttention-4 conditional online softmax rescaling:
        # delta = 0 when m_new == -inf (all-masked block), +inf on first valid block (triggers rescale),
        # or m_new - b_m on subsequent valid blocks (skips b_o rescale when <= 8.0).
        delta = tl.where(m_new > float("-inf"), m_new - b_m, 0.0)
        if scalar_max_1d(delta) > NSA_RESCALE_THRESHOLD:
            b_mp = b_m
            b_m = m_new
            b_mw = tl.where(b_m == float("-inf"), 0.0, b_m)
            b_r = exp2(b_mp - b_mw)
            b_acc = b_acc * b_r
            b_o = b_o * b_r[:, None]
        b_mw_cur = tl.where(b_m == float("-inf"), 0.0, b_m)
        b_p = nsa_exp2(b_s - b_mw_cur[:, None], EXP2_MODE)
        b_acc = b_acc + tl.sum(b_p, 1)
    else:
        b_mp = b_m
        b_m = m_new
        b_mw = tl.where(b_m == float("-inf"), 0.0, b_m)
        b_r = exp2(b_mp - b_mw)
        b_p = nsa_exp2(b_s - b_mw[:, None], EXP2_MODE)
        b_acc = b_acc * b_r + tl.sum(b_p, 1)
        b_o = b_o * b_r[:, None]
    return b_o, b_m, b_acc, b_p


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens_q"] is not None,
        "USE_BLOCK_COUNTS": lambda args: isinstance(args["block_counts"], torch.Tensor),
    }
)
@triton.autotune(
    configs=_build_selected_configs(tune_registers=True),
    key=["BS", "BK", "BV", "G", "SPLIT_K", "USE_TMA", "COND_RESCALE", "EXP2_MODE", "TILE_T", "T_BUCKET"],
    prune_configs_by={"early_config_prune": _prune_tma_warp_spec},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["TQ", "TK"])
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
    T_BUCKET: tl.constexpr,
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
    TILE_T: tl.constexpr,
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
                k_desc1 = make_tensor_descriptor(
                    base=k_base_global, shape=[tk_all, K], strides=[H * K, 1], block_shape=[BS, 128]
                )
                k_desc2 = make_tensor_descriptor(
                    base=k_base_global, shape=[tk_all, K], strides=[H * K, 1], block_shape=[BS, 64]
                )
            else:
                k_desc = make_tensor_descriptor(
                    base=k_base_global, shape=[tk_all, K], strides=[H * K, 1], block_shape=[BS, BK]
                )
            v_desc = make_tensor_descriptor(
                base=v_base_global, shape=[tk_all, V], strides=[H * V, 1], block_shape=[BS, BV]
            )
    else:
        TQ_seq = TQ.to(tl.int32)
        TK_seq = TK.to(tl.int32)
        bos_q = i_b * TQ_seq.to(tl.int64)
        bos_k = i_b * TK_seq.to(tl.int64)
        k_base_seq = k + (bos_k * H + i_h) * K
        v_base_seq = v + (bos_k * H + i_h) * V
        if USE_TMA:
            if SPLIT_K:
                k_desc1 = make_tensor_descriptor(
                    base=k_base_seq, shape=[TK_seq, K], strides=[H * K, 1], block_shape=[BS, 128]
                )
                k_desc2 = make_tensor_descriptor(
                    base=k_base_seq, shape=[TK_seq, K], strides=[H * K, 1], block_shape=[BS, 64]
                )
            else:
                k_desc = make_tensor_descriptor(
                    base=k_base_seq, shape=[TK_seq, K], strides=[H * K, 1], block_shape=[BS, BK]
                )
            v_desc = make_tensor_descriptor(
                base=v_base_seq, shape=[TK_seq, V], strides=[H * V, 1], block_shape=[BS, BV]
            )

    # TILE_T=0 partitions contiguous slices; positive tiles sweep adjacent tokens in L2 waves.
    tq_total = TQ.to(tl.int64)
    base_cnt = tq_total // num_pid_t
    rem = tq_total % num_pid_t
    t_start = pid_t * base_cnt + tl.minimum(pid_t, rem)
    t_end = t_start + base_cnt + tl.where(pid_t < rem, 1, 0)

    if TILE_T == 1:
        t_start = pid_t
        t_end = tq_total
        t_step = num_pid_t
    elif TILE_T > 1:
        t_start = tl.full([], 0, tl.int64)
        t_end = tl.maximum(tl.cdiv(tq_total - pid_t * TILE_T, num_pid_t * TILE_T), 0) * TILE_T
        t_step = tl.full([], 1, tl.int64)
    else:
        t_step = tl.full([], 1, tl.int64)
    for t_iter in range(t_start, t_end, t_step):
        if TILE_T > 1:
            i_t_flat = (t_iter // TILE_T * num_pid_t + pid_t) * TILE_T + t_iter % TILE_T
        else:
            i_t_flat = t_iter
        if TILE_T <= 1 or i_t_flat < tq_total:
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
                b_q2 = tl.load(
                    q_base + o_g[:, None] * K + o_d2[None, :], mask=(o_g[:, None] < HQ) & (o_d2[None, :] < K), other=0.0
                )
            else:
                b_q = tl.load(
                    q_base + o_g[:, None] * K + o_d[None, :], mask=(o_g[:, None] < HQ) & (o_d[None, :] < K), other=0.0
                )

            p_o = o + (bos_q + i_t) * (HQ * V) + o_g[:, None] * V + o_v[None, :]
            p_lse = lse + (bos_q + i_t) * HQ + o_g

            b_o = tl.zeros([G, BV], dtype=tl.float32)
            b_m = tl.full([G], float("-inf"), dtype=tl.float32)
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
                        b_s = tl.dot(b_q1, tl.trans(b_k1), tl.full([G, BS], 0.0, tl.float32))
                        b_s = tl.dot(b_q2, tl.trans(b_k2), b_s) * scale_log2
                    else:
                        b_k = k_desc.load([tma_row, 0])
                        b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                    b_o, b_m, b_acc, b_p = _selected_fwd_softmax_update(
                        b_s,
                        b_o,
                        b_m,
                        b_acc,
                        o_s,
                        q_pos,
                        TK_seq,
                        valid,
                        False,
                        EXP2_MODE,
                    )
                    b_v = v_desc.load([tma_row, i_v_off])
                    b_o = tl.dot(b_p.to(v.dtype.element_ty), b_v, b_o)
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
                            b_s = tl.dot(b_q1, tl.trans(b_k1), tl.full([G, BS], 0.0, tl.float32))
                            b_s = tl.dot(b_q2, tl.trans(b_k2), b_s) * scale_log2
                        else:
                            b_k = k_desc.load([tma_row, 0])
                            b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                    else:
                        m_s = o_s < TK_seq
                        o_s64 = o_s.to(tl.int64)
                        b_v = tl.load(
                            v_base + o_s64[:, None] * (H * V) + o_v[None, :],
                            mask=m_s[:, None] & (o_v[None, :] < V),
                            other=0.0,
                        )
                        if SPLIT_K:
                            b_k1 = tl.load(
                                k_base + o_s64[:, None] * (H * K) + o_d1[None, :], mask=m_s[:, None], other=0.0
                            )
                            b_k2 = tl.load(
                                k_base + o_s64[:, None] * (H * K) + o_d2[None, :],
                                mask=m_s[:, None] & (o_d2[None, :] < K),
                                other=0.0,
                            )
                            b_s = tl.dot(b_q1, tl.trans(b_k1), tl.full([G, BS], 0.0, tl.float32))
                            b_s = tl.dot(b_q2, tl.trans(b_k2), b_s) * scale_log2
                        else:
                            b_k = tl.load(
                                k_base + o_s64[:, None] * (H * K) + o_d[None, :],
                                mask=m_s[:, None] & (o_d[None, :] < K),
                                other=0.0,
                            )
                            b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
                    b_o, b_m, b_acc, b_p = _selected_fwd_softmax_update(
                        b_s,
                        b_o,
                        b_m,
                        b_acc,
                        o_s,
                        q_pos,
                        TK_seq,
                        valid,
                        COND_RESCALE,
                        EXP2_MODE,
                    )
                    if USE_TMA:
                        b_v = v_desc.load([tma_row, i_v_off])
                    b_o = tl.dot(b_p.to(v.dtype.element_ty), b_v, b_o)

            b_acc_safe = tl.where(b_acc > 0.0, b_acc, 1.0)
            b_o = b_o / b_acc_safe[:, None]
            b_lse = tl.where(b_acc > 0.0, (b_m + log2(b_acc_safe)) * LN2, 0.0)
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_o)
            if i_v == 0:
                tl.store(p_lse, b_lse.to(p_lse.dtype.element_ty), mask=(o_g < HQ))


def _build_dq_configs():
    configs = [
        triton.Config(
            {"WARP_SPECIALIZE": False, "V_FIRST": vf, "SKIP_INVALID": skip},
            num_warps=w,
            num_stages=s,
            **({} if r is None else {"maxnreg": r}),
        )
        for vf, skip in ((True, True), (False, False))
        for w in (1, 2, 4)
        for s in (1, 2, 3)
        for r in (None, 128, 168, 255)
    ]
    configs += [
        triton.Config({"WARP_SPECIALIZE": False, "V_FIRST": vf, "SKIP_INVALID": skip}, num_warps=w, num_stages=1)
        for vf, skip in ((True, False), (False, True))
        for w in (1, 2, 4)
    ]
    if SUPPORTS_NSA_WARP_SPEC:
        configs += [
            triton.Config({"WARP_SPECIALIZE": True, "V_FIRST": True, "SKIP_INVALID": False}, num_warps=4, num_stages=s)
            for s in (1, 2, 3)
        ]
    return configs


def _prune_dq_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    if IS_NVIDIA_BLACKWELL and triton.__version__.startswith("3.7."):
        configs = [c for c in configs if not c.kwargs["WARP_SPECIALIZE"]]
    # The V-first schedule wins for unsplit K; split K benefits from pipelining
    # the branchless standard order as well. Keep the full register/stage sweep.
    if not args.get("SPLIT_K", False):
        configs = [c for c in configs if c.kwargs["V_FIRST"] and c.kwargs["SKIP_INVALID"]]
    return _prune_tma_warp_spec(configs, nargs, **kwargs)


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "USE_BLOCK_COUNTS": lambda args: isinstance(args["block_counts"], torch.Tensor),
    }
)
@triton.autotune(
    configs=_build_dq_configs(),
    key=["BS", "BK", "BV", "G", "SPLIT_K", "USE_TMA", "T_BUCKET", "ACCUM_DQ"],
    prune_configs_by={"early_config_prune": _prune_dq_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def parallel_nsa_bwd_kernel_dq(
    q,
    k,
    v,
    lse,
    delta,
    do,
    dq,
    dq_add,
    scale,
    block_indices,
    block_counts,
    cu_seqlens,
    token_indices,
    T,
    T_BUCKET: tl.constexpr,
    ACCUM_DQ: tl.constexpr,
    V_FIRST: tl.constexpr,
    SKIP_INVALID: tl.constexpr,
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
    pid_t = tl.program_id(0).to(tl.int64)
    i_v, i_bh = tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    T_TOTAL = T
    all = B * T_TOTAL.to(tl.int64)
    i_v_off = (i_v * BV).to(tl.int32)
    if IS_VARLEN:
        T_desc = (B * T_TOTAL).to(tl.int32)
        desc_bos = 0
    else:
        T_desc = T_TOTAL.to(tl.int32)
        desc_bos = i_b * T_TOTAL.to(tl.int64)
    if USE_TMA:
        k_desc_base = k + (desc_bos * H + i_h) * K
        v_desc_base = v + (desc_bos * H + i_h) * V
        if SPLIT_K:
            k_desc1 = make_tensor_descriptor(
                base=k_desc_base, shape=[T_desc, K], strides=[H * K, 1], block_shape=[BS, 128]
            )
            k_desc2 = make_tensor_descriptor(
                base=k_desc_base, shape=[T_desc, K], strides=[H * K, 1], block_shape=[BS, 64]
            )
        else:
            k_desc = make_tensor_descriptor(
                base=k_desc_base, shape=[T_desc, K], strides=[H * K, 1], block_shape=[BS, BK]
            )
        v_desc = make_tensor_descriptor(base=v_desc_base, shape=[T_desc, V], strides=[H * V, 1], block_shape=[BS, BV])
    # Each CTA advances through strided token waves at the same causal horizon.
    for i_t_flat in range(pid_t, T_TOTAL, tl.num_programs(0)):
        if IS_VARLEN:
            i_n = tl.load(token_indices + i_t_flat * 2).to(tl.int32)
            i_t = tl.load(token_indices + i_t_flat * 2 + 1).to(tl.int64)
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = (eos - bos).to(tl.int32)
        else:
            i_t = i_t_flat
            T = T_TOTAL.to(tl.int32)
            bos = i_b * T_TOTAL.to(tl.int64)
        q_pos = i_t.to(tl.int32)
        scale_log2 = scale * RCP_LN2

        q_base = q + (bos + i_t) * (HQ * K)
        do_base = do + (bos + i_t) * (HQ * V)
        lse_base = lse + (bos + i_t) * HQ
        delta_base = delta + (bos + i_t) * HQ
        dq_base = dq + (i_v * all + bos + i_t) * (HQ * K)
        indices_base = block_indices + (bos + i_t) * (H * S) + i_h * S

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
            b_q2 = tl.load(
                q_base + o_g[:, None] * K + o_d2[None, :], mask=(o_g[:, None] < HQ) & (o_d2[None, :] < K), other=0.0
            )
            b_dq1 = tl.zeros([G, 128], dtype=tl.float32)
            b_dq2 = tl.zeros([G, 64], dtype=tl.float32)
        else:
            o_d = tl.arange(0, BK)
            b_q = tl.load(
                q_base + o_g[:, None] * K + o_d[None, :], mask=(o_g[:, None] < HQ) & (o_d[None, :] < K), other=0.0
            )
            b_dq = tl.zeros([G, BK], dtype=tl.float32)

        o_v = (i_v * BV).to(tl.int32) + tl.arange(0, BV)
        m_o = (o_g[:, None] < HQ) & (o_v[None, :] < V)
        b_do = tl.load(do_base + o_g[:, None] * V + o_v[None, :], mask=m_o, other=0.0)
        b_lse_log2 = tl.load(lse_base + o_g, mask=(o_g < HQ), other=0.0).to(tl.float32) * RCP_LN2
        b_delta = tl.load(delta_base + o_g, mask=(o_g < HQ), other=0.0).to(tl.float32)

        # Delta spans all V: subtract it once when value tiles are reduced.
        b_delta = tl.where(i_v == 0, b_delta, 0.0)
        for i in tl.range(0, NS, warp_specialize=WARP_SPECIALIZE):
            i_blk = tl.load(indices_base + i).to(tl.int32)
            i_s = i_blk * BS
            valid = (i_blk >= 0) & (i_blk < tl.cdiv(T, BS)) & (i_s <= q_pos)
            if not SKIP_INVALID or valid:
                i_s_load = tl.where(valid, i_s, 0)
                o_s = i_s_load + tl.arange(0, BS)
                m_causal = valid & (q_pos >= o_s) & (o_s < T)
                tma_row = (bos.to(tl.int32) + i_s_load) if IS_VARLEN else i_s_load
                # Consume V before loading K so its shared storage can be reused.
                if V_FIRST:
                    if USE_TMA:
                        b_v = v_desc.load([tma_row, i_v_off])
                    else:
                        b_v = tl.load(
                            v_base + o_s.to(tl.int64)[:, None] * (H * V) + o_v[None, :],
                            mask=(o_s[:, None] < T) & (o_v[None, :] < V),
                            other=0.0,
                        )
                    b_dp = tl.dot(b_do, tl.trans(b_v))
                if USE_TMA:
                    if SPLIT_K:
                        b_k1 = k_desc1.load([tma_row, 0])
                        b_k2 = k_desc2.load([tma_row, 128])
                    else:
                        b_k = k_desc.load([tma_row, 0])
                else:
                    if SPLIT_K:
                        b_k1 = tl.load(
                            k_base + o_s.to(tl.int64)[:, None] * (H * K) + o_d1[None, :],
                            mask=(o_s[:, None] < T),
                            other=0.0,
                        )
                        b_k2 = tl.load(
                            k_base + o_s.to(tl.int64)[:, None] * (H * K) + o_d2[None, :],
                            mask=(o_s[:, None] < T) & (o_d2[None, :] < K),
                            other=0.0,
                        )
                    else:
                        b_k = tl.load(
                            k_base + o_s.to(tl.int64)[:, None] * (H * K) + o_d[None, :],
                            mask=(o_s[:, None] < T) & (o_d[None, :] < K),
                            other=0.0,
                        )
                if SPLIT_K:
                    b_s = tl.dot(b_q1, tl.trans(b_k1))
                    b_s = tl.dot(b_q2, tl.trans(b_k2), b_s)
                else:
                    b_s = tl.dot(b_q, tl.trans(b_k))
                b_p = tl.where(m_causal[None, :], exp2(b_s * scale_log2 - b_lse_log2[:, None]), 0.0)
                if not V_FIRST:
                    if USE_TMA:
                        b_v = v_desc.load([tma_row, i_v_off])
                    else:
                        b_v = tl.load(
                            v_base + o_s.to(tl.int64)[:, None] * (H * V) + o_v[None, :],
                            mask=(o_s[:, None] < T) & (o_v[None, :] < V),
                            other=0.0,
                        )
                    b_dp = tl.dot(b_do, tl.trans(b_v))
                b_ds = b_p * (b_dp.to(tl.float32) - b_delta[:, None])
                if SPLIT_K:
                    b_ds = b_ds.to(b_k1.dtype)
                    b_dq1 = tl.dot(b_ds, b_k1, b_dq1)
                    b_dq2 = tl.dot(b_ds, b_k2, b_dq2)
                else:
                    b_dq = tl.dot(b_ds.to(b_k.dtype), b_k, b_dq)
        if SPLIT_K:
            b_dq1 *= scale
            b_dq2 *= scale
            if ACCUM_DQ:
                add_base = dq_add + (bos + i_t) * HQ * K
                b_dq1 += tl.load(add_base + o_g[:, None] * K + o_d1[None, :], mask=o_g[:, None] < HQ, other=0).to(
                    tl.float32
                )
                b_dq2 += tl.load(
                    add_base + o_g[:, None] * K + o_d2[None, :], mask=(o_g[:, None] < HQ) & (o_d2[None, :] < K), other=0
                ).to(tl.float32)
            tl.store(
                dq_base + o_g[:, None] * K + o_d1[None, :], b_dq1.to(dq.dtype.element_ty), mask=(o_g[:, None] < HQ)
            )
            tl.store(
                dq_base + o_g[:, None] * K + o_d2[None, :],
                b_dq2.to(dq.dtype.element_ty),
                mask=(o_g[:, None] < HQ) & (o_d2[None, :] < K),
            )
        else:
            b_dq *= scale
            if ACCUM_DQ:
                add_base = dq_add + (bos + i_t) * HQ * K
                b_dq += tl.load(
                    add_base + o_g[:, None] * K + o_d[None, :], mask=(o_g[:, None] < HQ) & (o_d[None, :] < K), other=0
                ).to(tl.float32)
            tl.store(
                dq_base + o_g[:, None] * K + o_d[None, :],
                b_dq.to(dq.dtype.element_ty),
                mask=(o_g[:, None] < HQ) & (o_d[None, :] < K),
            )


def _prune_dkv_bq(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    G = args.get("G", 1)
    # Two-warp Blackwell dKV spills the live K/V and gradient tiles heavily.
    # Retain it for small groups, where the gather/accumulator footprint is smaller.
    kept = [
        c
        for c in configs
        if c.kwargs["BQ"] * G >= 16
        and c.kwargs["BQ"] * G <= 256
        and not (IS_NVIDIA_BLACKWELL and G >= 16 and c.num_warps == 2)
    ]
    simt_configs = _prune_non_tensor_core_configs(kept, args)
    return kept if simt_configs is None else simt_configs


def _build_dkv_configs():
    return [
        triton.Config({"BQ": bq}, num_warps=w, num_stages=st, **({} if reg is None else {"maxnreg": reg}))
        for bq in (2, 4, 8)
        for w in (2, 4)
        for st in (1, 2, 3)
        for reg in (None, 168, 255)
    ]


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "USE_SPLIT_Q": lambda args: args["task_offsets"] is not None,
    }
)
@triton.autotune(
    configs=_build_dkv_configs(),
    key=["T_BUCKET", "BS", "BK", "BV", "G", "USE_SPLIT_Q", "SPLIT_K", "Q_SPLIT"],
    prune_configs_by={"early_config_prune": _prune_dkv_bq},
    reset_to_zero=["dk", "dv"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T", "TC", "NB", "Q_SPLIT"])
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
    T_BUCKET: tl.constexpr,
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
    SPLIT_K: tl.constexpr,
    CAUSAL_FAST: tl.constexpr = True,
    LATE_DO: tl.constexpr = True,
    TASK_INTERLEAVE: tl.constexpr = False,
):
    NV: tl.constexpr = tl.cdiv(V, BV)
    if USE_SPLIT_Q:
        total_tasks = tl.load(task_offsets + NB).to(tl.int64)
    else:
        total_tasks = NB
    for i_raw in range(tl.program_id(0).to(tl.int64), total_tasks * NV, tl.num_programs(0)):
        i_v = i_raw % NV
        i_task = i_raw // NV
        if TASK_INTERLEAVE:
            # Transpose 32 ragged columns without padding or dropping any task.
            rows = total_tasks // 32
            extra = total_tasks % 32
            cutoff = extra * (rows + 1)
            short_rows = tl.maximum(rows, 1)
            col = tl.where(i_task < cutoff, i_task // (rows + 1), extra + (i_task - cutoff) // short_rows)
            row = tl.where(i_task < cutoff, i_task % (rows + 1), (i_task - cutoff) % short_rows)
            i_task = row * 32 + col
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
        o_d2 = 128 + tl.arange(0, 64)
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

        q_head = q + i_h * (G * K)
        k_head = k + i_h * K
        v_head = v + i_h * V
        lse_head = lse + i_h * G
        delta_head = delta + i_h * G
        do_head = do + i_h * (G * V)
        dk_head = dk + i_h * K
        dv_head = dv + i_h * V

        # [BS, BK] / [BS, BV] k/v tile for this kv block
        b_k = tl.load(k_head + o_t[:, None] * (H * K) + o_d[None, :], mask=m_t[:, None] & m_d[None, :], other=0.0)
        b_v = tl.load(v_head + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
        b_dk = tl.zeros([BS, BK], dtype=tl.float32)
        b_dv = tl.zeros([BS, BV], dtype=tl.float32)
        if SPLIT_K:
            b_k2 = tl.load(
                k_head + o_t[:, None] * (H * K) + o_d2[None, :], mask=m_t[:, None] & (o_d2[None, :] < K), other=0.0
            )
            b_dk2 = tl.zeros([BS, 64], dtype=tl.float32)

        for i in range(tl.cdiv(NQ, BQ)):
            # BQ queries x G group heads flattened to [BQ*G] columns; row r -> query slot i*BQ + r//G, head o_h[r]
            o_q = i * BQ + tl.arange(0, BQ * G) // G
            m_q = o_q < NQ
            o_q = tl.load(csr_indices + q_start + o_q, mask=m_q, other=0).to(tl.int64)

            # gather q/do/lse/delta for the [BQ*G] (query, group-head) columns
            # [BQ*G, BK]
            b_q = tl.load(
                q_head + o_q[:, None] * (HQ * K) + o_h[:, None] * K + o_d[None, :],
                mask=m_q[:, None] & m_d[None, :],
                other=0.0,
            )
            # [BQ*G, BV]
            if not LATE_DO:
                b_do = tl.load(
                    do_head + o_q[:, None] * (HQ * V) + o_h[:, None] * V + o_v[None, :],
                    mask=m_q[:, None] & m_v[None, :],
                    other=0.0,
                )
            # [BQ*G]
            b_lse_log2 = tl.load(lse_head + o_q * HQ + o_h, mask=m_q, other=0.0).to(tl.float32) * RCP_LN2
            b_delta = tl.where(i_v == 0, tl.load(delta_head + o_q * HQ + o_h, mask=m_q, other=0.0).to(tl.float32), 0.0)

            # [BS, BK] @ [BK, BQ*G] -> [BS, BQ*G]
            b_s = tl.dot(b_k, tl.trans(b_q))
            if SPLIT_K:
                b_q2 = tl.load(
                    q_head + o_q[:, None] * (HQ * K) + o_h[:, None] * K + o_d2[None, :],
                    mask=m_q[:, None] & (o_d2[None, :] < K),
                    other=0.0,
                )
                b_s = tl.dot(b_k2, tl.trans(b_q2), b_s)
            b_p = exp2(b_s * scale_log2 - b_lse_log2[None, :])
            # causal: a key contributes only to queries at or after its position
            if CAUSAL_FAST:
                if tl.min(tl.where(m_q, o_q, 0x7FFFFFFF)) >= bos + (i_s + 1) * BS - 1:
                    b_p = tl.where(m_q[None, :], b_p, 0.0)
                else:
                    b_p = tl.where((o_q[None, :] >= o_t[:, None]) & m_q[None, :], b_p, 0.0)
            else:
                b_p = tl.where((o_q[None, :] >= o_t[:, None]) & m_q[None, :], b_p, 0.0)

            if LATE_DO:
                b_do = tl.load(
                    do_head + o_q[:, None] * (HQ * V) + o_h[:, None] * V + o_v[None, :],
                    mask=m_q[:, None] & m_v[None, :],
                    other=0.0,
                )
            # [BS, BQ*G] @ [BQ*G, BV] -> [BS, BV]
            b_dv = tl.dot(b_p.to(b_do.dtype), b_do, b_dv)
            # [BS, BV] @ [BV, BQ*G] -> [BS, BQ*G]
            b_dp = tl.dot(b_v, tl.trans(b_do))
            b_ds = b_p * (b_dp.to(tl.float32) - b_delta[None, :])
            # [BS, BQ*G] @ [BQ*G, BK] -> [BS, BK]
            b_dk = tl.dot(b_ds.to(b_q.dtype), b_q, b_dk)
            if SPLIT_K:
                b_dk2 = tl.dot(b_ds.to(b_q2.dtype), b_q2, b_dk2)

        b_dk *= scale
        o_dk = (i_v * all + o_t)[:, None] * (H * K) + o_d[None, :]
        o_dv = o_t[:, None] * (H * V) + o_v[None, :]
        # Outputs are consumed after kernel completion; accumulations need no acquire/release fence.
        if USE_SPLIT_Q:
            if num_splits == 1:
                tl.store(dk_head + o_dk, b_dk.to(dk.dtype.element_ty), mask=m_t[:, None] & m_d[None, :])
                tl.store(dv_head + o_dv, b_dv.to(dv.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])
            else:
                tl.atomic_add(dk_head + o_dk, b_dk, mask=m_t[:, None] & m_d[None, :], sem="relaxed")
                tl.atomic_add(dv_head + o_dv, b_dv, mask=m_t[:, None] & m_v[None, :], sem="relaxed")
        else:
            tl.store(dk_head + o_dk, b_dk.to(dk.dtype.element_ty), mask=m_t[:, None] & m_d[None, :])
            tl.store(dv_head + o_dv, b_dv.to(dv.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

        if SPLIT_K:
            o_dk2 = (i_v * all + o_t)[:, None] * (H * K) + o_d2[None, :]
            if USE_SPLIT_Q and num_splits > 1:
                tl.atomic_add(dk_head + o_dk2, b_dk2 * scale, mask=m_t[:, None] & (o_d2[None, :] < K), sem="relaxed")
            else:
                tl.store(
                    dk_head + o_dk2, (b_dk2 * scale).to(dk.dtype.element_ty), mask=m_t[:, None] & (o_d2[None, :] < K)
                )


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
    if check_shared_mem("hopper", q.device.index):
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
    # Keep enough CTAs queued to hide TMA latency; strided waves improve KV cache locality.
    # Overrides allow comparing contiguous slices, micro-tiles, and a non-persistent grid.
    if TQ > 0 and (use_tma or TQ >= 8192):
        num_sms = get_multiprocessor_count(q.device.index)
        ctas_per_sm = int(os.environ.get("FLAG_ATTN_SELECTED_CTAS", "32" if G <= 16 else "4"))
        target_ctas = max(1, num_sms * ctas_per_sm)
        grid_t = min(TQ, max(1, triton.cdiv(target_ctas, max(1, B * H * NV))))
    else:
        grid_t = TQ

    if os.environ.get("FLAG_ATTN_SELECTED_CTAS") == "0":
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
        T_BUCKET=0 if TQ <= 2048 else 1 if TQ <= 16384 else 2,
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
        TILE_T=int(os.environ.get("FLAG_ATTN_SELECTED_TILE_T", "1")),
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
    delta: torch.Tensor | None = None,
    dq_accum: torch.Tensor | None = None,
    need_dq: bool = True,
    need_dkv: bool = True,
):
    B, T, H, K, V, S = *k.shape, v.shape[-1], block_indices.shape[-1]
    HQ = q.shape[2]
    G = HQ // H
    BS = block_size
    split_k = 128 < K <= 192
    BK = 192 if split_k else max(triton.next_power_of_2(K), 16)
    BV = min(256, max(triton.next_power_of_2(V), 16))
    NV = triton.cdiv(V, BV)

    if delta is None:
        delta = parallel_attn_bwd_preprocess(o, do)

    if cu_seqlens is not None and token_indices is None:
        token_indices = prepare_token_indices(cu_seqlens)

    use_tma = can_use_tma(k, v, max_block_dim=max(BS, BK, BV))
    if use_tma:
        ensure_triton_allocator()
    dq = None
    if need_dq:
        # Separate read-only addend and output make accumulation idempotent during autotuning.
        dq = torch.empty(NV, *q.shape, dtype=q.dtype if NV == 1 else torch.float, device=q.device)
        ctas_per_sm = int(os.environ.get("FLAG_ATTN_SELECTED_DQ_CTAS", "32" if G <= 16 else "8"))
        target_ctas = get_multiprocessor_count(q.device.index) * ctas_per_sm
        grid_t = min(T, max(1, triton.cdiv(target_ctas, B * H * NV))) if ctas_per_sm > 0 else T
        grid = (grid_t, NV, B * H)
        parallel_nsa_bwd_kernel_dq[grid](
            q=q,
            k=k,
            v=v,
            lse=lse,
            delta=delta,
            do=do,
            dq=dq,
            dq_add=dq_accum if dq_accum is not None else q,
            ACCUM_DQ=dq_accum is not None and NV == 1,
            T_BUCKET=0 if T <= 2048 else 1 if T <= 16384 else 2,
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
        if dq_accum is not None and NV > 1:
            dq = dq + dq_accum

    if not need_dkv:
        return dq, None, None

    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BS)

    M = triton.cdiv(T, BS) if cu_seqlens is None else triton.cdiv(T, BS)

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
    use_split_q = NV == 1 and NB > 0 and T >= 1024 and _env_flag("FLAG_ATTN_NSA_SPLIT_Q", "FLA_NSA_SPLIT_Q", "1") != "0"
    BK_dkv = 128 if split_k else max(triton.next_power_of_2(K), 16)

    if use_split_q:
        q_split = int(_env_flag("FLAG_ATTN_NSA_DKV_Q_SPLIT", "FLA_NSA_DKV_Q_SPLIT", "0"))
        if q_split <= 0:
            q_split = 512 if T <= 8192 else 1024
        counts = csr_offsets[1:] - csr_offsets[:-1]
        n_splits = (counts + (q_split - 1)) // q_split
        task_offsets = F.pad(n_splits.cumsum(0, dtype=torch.int32), (1, 0))
        dk_acc = torch.zeros(k.shape, dtype=torch.float32, device=q.device)
        dv_acc = torch.zeros(v.shape, dtype=torch.float32, device=q.device)
        grid_mult = int(_env_flag("FLAG_ATTN_NSA_DKV_GRID_MULT", "FLA_NSA_DKV_GRID_MULT", "24"))
        grid = (min(NB * 8, get_multiprocessor_count(q.device.index) * max(1, grid_mult)) * NV,)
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
            T_BUCKET=0 if T <= 2048 else 1 if T <= 16384 else 2,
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
            SPLIT_K=split_k,
            BV=BV,
            LOG_NB=_bucket_log2(NB),
            LATE_DO=split_k,
            TASK_INTERLEAVE=_env_flag("FLAG_ATTN_NSA_DKV_INTERLEAVE", "FLA_NSA_DKV_INTERLEAVE", "0") != "0",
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
        T_BUCKET=0 if T <= 2048 else 1 if T <= 16384 else 2,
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
        SPLIT_K=split_k,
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
        o = o.to(q.dtype)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.block_indices = block_indices
        ctx.block_counts = block_counts
        # Use cu_seqlens of q in backward, as cu_seqlens for q & k are different only for inference
        ctx.cu_seqlens = cu_seqlens_q
        ctx.token_indices = token_indices_q
        ctx.block_size = block_size
        ctx.scale = scale
        # q/k cu_seqlens differ only in cached inference (TQ != TK), where backward is not supported
        ctx.tq_ne_tk = q.shape[1] != k.shape[1] or (
            cu_seqlens_q is not cu_seqlens_k and not torch.equal(cu_seqlens_q, cu_seqlens_k)
        )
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
            need_dq=ctx.needs_input_grad[0],
            need_dkv=any(ctx.needs_input_grad[1:3]),
        )
        return (
            dq.to(q) if ctx.needs_input_grad[0] else None,
            dk.to(k) if ctx.needs_input_grad[1] else None,
            dv.to(v) if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
            None,
            None,
        )


def _combined_forward(ctx, q, k, v, g_cmp, g_slc, block_indices, block_counts, block_size, scale, cu_seqlens):
    ensure_triton_allocator()
    if isinstance(cu_seqlens, tuple):
        cu_q, cu_k = cu_seqlens
    else:
        cu_q = cu_k = cu_seqlens
    ti = prepare_token_indices(cu_q) if cu_q is not None else None
    ci = prepare_chunk_indices(cu_k, block_size) if cu_k is not None else None
    kc = vc = oc = lc = None
    if g_cmp is not None:
        kc, vc = nvidia_mean_pooling_kv_fwd(k, v, block_size, cu_k, ci)
        compressed = parallel_nsa_compression_fwd(
            q, kc, vc, k.shape[1], block_size, scale, cu_q, cu_k, ti, block_counts if block_indices is None else None
        )
        oc, lc = compressed[:2]
        computed = compressed[2] if len(compressed) == 3 else None
        if block_indices is None:
            block_indices = computed
            if block_indices is None:
                block_indices = parallel_nsa_topk(
                    q=q,
                    k=kc,
                    lse=lc,
                    TK=k.shape[1],
                    block_counts=block_counts,
                    block_size=block_size,
                    scale=scale,
                    cu_seqlens=cu_seqlens,
                    token_indices=ti,
                )
        elif g_cmp is not None:
            warnings.warn("`block_indices` is provided, overriding the selection computed from compression")
    if block_indices is None:
        kc, _ = nvidia_mean_pooling_kv_fwd(k, v, block_size, cu_k, ci)
        block_indices = parallel_nsa_topk(
            q=q,
            k=kc,
            lse=None,
            TK=k.shape[1],
            block_counts=block_counts,
            block_size=block_size,
            scale=scale,
            cu_seqlens=cu_seqlens,
            token_indices=ti,
        )
    oslc, ls = parallel_nsa_fwd(q, k, v, block_indices, block_counts, block_size, scale, cu_q, cu_k, ti)
    oslc = oslc.to(q.dtype)
    oc = oc.to(q.dtype) if g_cmp is not None else None
    out = fused_nsa_gate_combine(oslc, g_slc, oc, g_cmp)
    if ctx is None:
        return out
    ctx.save_for_backward(q, k, v, kc, vc, oslc, ls, oc, lc, g_cmp, g_slc)
    ctx.block_indices = block_indices
    ctx.block_counts = block_counts
    ctx.block_size = block_size
    ctx.scale = scale
    ctx.cu_seqlens = cu_q
    ctx.cu_seqlens_q = cu_q
    ctx.cu_seqlens_k = cu_k
    ctx.token_indices = ti
    ctx.chunk_indices = ci
    ctx.tq_ne_tk = q.shape[1] != k.shape[1] or (
        cu_q is not cu_k and (cu_q is None or cu_k is None or not torch.equal(cu_q, cu_k))
    )
    return out


class FusedParallelNSACombinedFunction(torch.autograd.Function):
    """Share metadata and rounded branch deltas for compression and selection."""

    @staticmethod
    @contiguous
    @autocast_custom_fwd
    def forward(ctx, q, k, v, g_cmp, g_slc, block_indices, block_counts, block_size, scale, cu_seqlens):
        return _combined_forward(ctx, q, k, v, g_cmp, g_slc, block_indices, block_counts, block_size, scale, cu_seqlens)

    @staticmethod
    @contiguous
    @autocast_custom_bwd
    def backward(ctx, do):
        q, k, v, kc, vc, oslc, ls, oc, lc, gc, gs = ctx.saved_tensors
        indices, counts, bs, scale = ctx.block_indices, ctx.block_counts, ctx.block_size, ctx.scale
        cu_q, cu_k = ctx.cu_seqlens_q, ctx.cu_seqlens_k
        ti, ci = ctx.token_indices, ctx.chunk_indices
        if ctx.tq_ne_tk:
            raise NotImplementedError("Backward is not supported when TQ != TK (cached inference).")
        grads, dgs, deltas = fused_nsa_gate_combine_backward_with_delta(do, oslc, gs, oc, gc, rounded_delta=True)
        dq = dk = dv = None
        if any(ctx.needs_input_grad[:3]):
            dqc = dkc = dvc = None
            if gc is not None:
                # Compression KV tiles index the pooled sequence, unlike pooling CI.
                dqc, dkc, dvc = parallel_nsa_compression_bwd(
                    q,
                    kc,
                    vc,
                    oc,
                    lc,
                    grads[1],
                    bs,
                    scale,
                    cu_q,
                    token_indices=ti,
                    delta=deltas[1],
                    need_dq=ctx.needs_input_grad[0],
                    need_dkv=any(ctx.needs_input_grad[1:3]),
                )
            dq, dk, dv = parallel_nsa_bwd(
                q,
                k,
                v,
                oslc,
                ls,
                grads[0],
                indices,
                counts,
                bs,
                scale,
                cu_q,
                ti,
                ci,
                delta=deltas[0],
                dq_accum=dqc,
                need_dq=ctx.needs_input_grad[0],
                need_dkv=any(ctx.needs_input_grad[1:3]),
            )
            if gc is not None and any(ctx.needs_input_grad[1:3]):
                dk, dv = nvidia_mean_pooling_kv_bwd(
                    dkc,
                    dvc,
                    k.shape[0],
                    k.shape[1],
                    bs,
                    cu_k,
                    ci,
                    out_dxk=dk.contiguous(),
                    out_dxv=dv.contiguous(),
                    accum=True,
                )
        needs = ctx.needs_input_grad
        return (
            dq.to(q) if needs[0] else None,
            dk.to(k) if needs[1] else None,
            dv.to(v) if needs[2] else None,
            dgs[1] if needs[3] else None,
            dgs[0] if needs[4] else None,
            None,
            None,
            None,
            None,
            None,
        )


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
    # Tensor Core dot operands must share a dtype; casts retain input gradients.
    if k.dtype != q.dtype:
        k = k.to(q.dtype)
    if v.dtype != q.dtype:
        v = v.to(q.dtype)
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
    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, g_cmp, g_slc, g_swa)
    )
    if window_size == 0 and (g_cmp is not None or g_slc is not None):
        if not needs_grad:
            return _combined_forward(
                None, q, k, v, g_cmp, g_slc, block_indices, block_counts, block_size, scale, cu_seqlens
            )
        return FusedParallelNSACombinedFunction.apply(
            q, k, v, g_cmp, g_slc, block_indices, block_counts, block_size, scale, cu_seqlens
        )
    o_cmp, lse_cmp = None, None
    if g_cmp is not None:
        k_cmp, v_cmp = nvidia_mean_pooling_kv(k, v, block_size, cu_seqlens_k)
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
    if block_indices is None:
        k_select, _ = nvidia_mean_pooling_kv_fwd(k, v, block_size, cu_seqlens_k)
        block_indices = parallel_nsa_topk(
            q=q,
            k=k_select,
            TK=k.shape[1],
            lse=None,
            block_counts=block_counts,
            block_size=block_size,
            scale=scale,
            cu_seqlens=cu_seqlens,
        )
    if needs_grad:
        o_slc = ParallelNSAFunction.apply(q, k, v, block_indices, block_counts, block_size, scale, cu_seqlens)
    else:
        o_slc, _ = parallel_nsa_fwd(q, k, v, block_indices, block_counts, block_size, scale, cu_seqlens_q, cu_seqlens_k)
        o_slc = o_slc.to(q.dtype)
    o_swa = None
    if window_size > 0:
        if cu_seqlens is not None:
            o_swa = flash_attn_varlen_func(
                q.squeeze(0),
                k.squeeze(0),
                v.squeeze(0),
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=q.shape[1],
                max_seqlen_k=k.shape[1],
                causal=True,
                window_size=(window_size - 1, 0),
            ).unsqueeze(0)
        else:
            o_swa = flash_attn_func(
                q,
                k,
                v,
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
