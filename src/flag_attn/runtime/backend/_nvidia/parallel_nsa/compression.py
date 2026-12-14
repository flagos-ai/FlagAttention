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

from flag_attn.parallel_nsa.bwd_preprocess import parallel_attn_bwd_preprocess
from .utils import (
    _env_flag,
    LN2,
    NSA_RESCALE_THRESHOLD,
    RCP_LN2,
    SUPPORTS_NSA_COND_RESCALE,
    SUPPORTS_NSA_WARP_SPEC,
    _bitonic_merge,
    can_use_tma,
    ensure_triton_allocator,
    nsa_exp2,
    nsa_num_warps,
    scalar_max_1d,
    select_nsa_exp2_mode,
)
from flag_attn.parallel_nsa.index import prepare_chunk_indices, prepare_chunk_offsets, prepare_token_indices
from ._compat import exp2, log2, make_tensor_descriptor, unflatten_program_id
from ._compat import (
    IS_NVIDIA_BLACKWELL,
    IS_NVIDIA_SM100,
    autocast_custom_bwd,
    autocast_custom_fwd,
    autotune_cache_kwargs,
    check_shared_mem,
    contiguous,
    get_multiprocessor_count,
    maxnreg_kwargs,
)


def _select_compression_bq(
    G: int,
    TQ: int,
    BS: int,
    BK: int,
    BV: int,
    is_decode: bool,
    fused_topk: bool = False,
) -> int:
    """Choose query tile size `BQ` so `M = BQ * G` aligns with Tensor Core MMA tiles (128 on SM100)."""
    if is_decode or TQ <= 1:
        return max(1, triton.cdiv(16, G))
    # When fused with top-k, cap M at 64 so the [BQ, BC] sort stays register-friendly.
    if fused_topk:
        target_m = 64
    else:
        # B200 profiling: M=128 (BQ=8) is optimal for BK<=128, while K=192 (SPLIT_K) runs
        # 1.61x faster at M=64 (BQ=4, BC=64) by avoiding register/SMEM spills (395+ TFLOPS).
        target_m = 128 if (IS_NVIDIA_SM100 and BK <= 128 and BV <= 128) else 64
    bq = max(1, target_m // G)
    bq = min(bq, 8, BS, triton.next_power_of_2(TQ))
    return max(triton.cdiv(16, G), 1 << (bq.bit_length() - 1))


def _prune_warp_spec_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    use_tma = args.get('USE_TMA', False)
    fused_topk = args.get('FUSED_TOPK', False)
    m_tile = args.get('BQ', 1) * args.get('G', 16)
    kept = []
    for c in configs:
        if c.kwargs.get('WARP_SPECIALIZE', False) and (not use_tma or fused_topk or m_tile < 64):
            # SM100 NVWS warp_specialize requires tcgen05 consumers (M = BQ*G >= 64);
            # decode tiles (BQ=1, G=16 -> M=16) crash NVWSInsertAref otherwise.
            continue
        if fused_topk and c.num_stages > 2:
            continue
        kept.append(c)
    return kept or configs[:1]


def _build_fwd_dq_configs():
    warps = nsa_num_warps((2, 4, 8) if IS_NVIDIA_BLACKWELL else (1, 2, 4))
    stages = [2, 3, 4] if IS_NVIDIA_BLACKWELL else [2, 3]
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


def _build_pingpong_configs():
    warps = nsa_num_warps((4, 8) if IS_NVIDIA_BLACKWELL else (4,))
    stages = [2, 3]
    configs = [
        triton.Config({'WARP_SPECIALIZE': False}, num_warps=w, num_stages=s, **maxnreg_kwargs)
        for w in warps
        for s in stages
    ]
    if SUPPORTS_NSA_WARP_SPEC:
        configs += [
            triton.Config({'WARP_SPECIALIZE': True}, num_warps=w, num_stages=s, **maxnreg_kwargs)
            for w in warps
            for s in stages
        ]
    return configs


def _prune_pingpong_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    use_tma = args.get('USE_TMA', False)
    m_tile = args.get('BQ', 1) * args.get('G', 16)
    return [c for c in configs if not c.kwargs.get('WARP_SPECIALIZE', False) or (use_tma and m_tile >= 64)]


@triton.jit
def _compression_fwd_softmax_update(
    b_s_raw,
    b_v,
    b_o,
    b_m,
    b_acc,
    scale_log2,
    COND_RESCALE: tl.constexpr,
    EXP2_MODE: tl.constexpr,
):
    # Fused-FFMA online softmax (ported from NVIDIA SM100 FMHA / FA4):
    # keep running row max `b_m` unscaled (valid for scale_log2 > 0) so `b_s_raw * scale_log2 - b_m_s`
    # contracts into a single FFMA instruction instead of a full-tile FMUL + FSUB.
    m_new = tl.maximum(b_m, tl.max(b_s_raw, 1))
    if COND_RESCALE:
        if scalar_max_1d((m_new - b_m) * scale_log2) > NSA_RESCALE_THRESHOLD:
            b_mp = b_m
            b_m = m_new
            b_r = exp2((b_mp - b_m) * scale_log2)
            b_acc = b_acc * b_r
            b_o = b_o * b_r[:, None]
        b_m_s = b_m * scale_log2
        b_p = nsa_exp2(b_s_raw * scale_log2 - b_m_s[:, None], EXP2_MODE)
        b_acc = b_acc + tl.sum(b_p, 1)
    else:
        b_mp = b_m
        b_m = m_new
        b_m_s = b_m * scale_log2
        b_r = exp2(b_mp * scale_log2 - b_m_s)
        b_p = nsa_exp2(b_s_raw * scale_log2 - b_m_s[:, None], EXP2_MODE)
        b_acc = b_acc * b_r + tl.sum(b_p, 1)
        b_o = b_o * b_r[:, None]
    b_o = tl.dot(b_p.to(b_v.dtype), b_v, b_o)
    return b_o, b_m, b_acc


@triton.autotune(
    configs=_build_pingpong_configs(),
    key=['BC', 'BS', 'BK', 'BV', 'G', 'BQ', 'SPLIT_K', 'USE_TMA', 'EXP2_MODE'],
    prune_configs_by={'early_config_prune': _prune_pingpong_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['TQ', 'TK', 'NPQ'])
def parallel_nsa_compression_fwd_pingpong_kernel(
    q,
    k,
    v,
    o,
    lse,
    scale,
    TQ,
    TK,
    NPQ,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BC: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BQ: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_TMA: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
    EXP2_MODE: tl.constexpr,
):
    """Blackwell SM100 Dual-Q-Tile Ping-Pong Compression Forward (ported from NVIDIA SM100 FMHA).

    Each persistent CTA owns two consecutive query tiles Q0, Q1 (each M_q = BQ * G = 64 -> 128 rows/CTA):
      1. Cuts K/V TMA traffic in half by sharing every (K, V) load across Q0 and Q1.
      2. Interleaves QK0 -> QK1 -> Softmax0 -> PV0 -> Softmax1 -> PV1 so tcgen05 PV0 MMA overlaps
         with Softmax1 vector/SFU execution, and QK1 overlaps with Softmax0.
      3. Uses fused-FFMA online softmax (`b_s * scale_log2 - b_m_s`) and LPT descending persistent scheduling.
      4. Supports both K=V=128 (BC=128, 512/512 TMEM cols) and DeepSeek paper K=192, V=128 (SPLIT_K, BC=64).
    """
    pid_t = tl.program_id(0).to(tl.int64)
    num_pid_t = tl.num_programs(0).to(tl.int64)
    i_v = tl.program_id(1).to(tl.int64)
    i_bh = tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    scale_log2 = scale * RCP_LN2
    TQ_seq = TQ.to(tl.int32)
    TK_seq = TK.to(tl.int32)
    TC_seq = tl.cdiv(TK_seq, BS).to(tl.int32)
    Q_OFFSET = (TK_seq - TQ_seq).to(tl.int32)

    bos_q = i_b * TQ_seq.to(tl.int64)
    boc = i_b * TC_seq.to(tl.int64)
    k_base = k + (boc * H + i_h) * K
    v_base = v + (boc * H + i_h) * V

    o_qg = tl.arange(0, BQ * G)
    o_g = i_h * G + o_qg % G
    o_q_local = o_qg // G
    if SPLIT_K:
        o_d1 = tl.arange(0, 128)
        o_d2 = 128 + tl.arange(0, 64)
    else:
        o_d = tl.arange(0, BK)
    o_v = (i_v * BV).to(tl.int32) + tl.arange(0, BV)
    i_v_off = (i_v * BV).to(tl.int32)

    if USE_TMA:
        if SPLIT_K:
            k_desc1 = make_tensor_descriptor(base=k_base, shape=[TC_seq, K], strides=[H * K, 1], block_shape=[BC, 128])
            k_desc2 = make_tensor_descriptor(base=k_base, shape=[TC_seq, K], strides=[H * K, 1], block_shape=[BC, 64])
        else:
            k_desc = make_tensor_descriptor(base=k_base, shape=[TC_seq, K], strides=[H * K, 1], block_shape=[BC, BK])
        v_desc = make_tensor_descriptor(base=v_base, shape=[TC_seq, V], strides=[H * V, 1], block_shape=[BC, BV])

    # LPT descending persistent loop with strictly positive scf.for step.
    NPQ64 = NPQ.to(tl.int64)
    for i_iter in range(pid_t, NPQ64, num_pid_t):
        i_pair = NPQ64 - 1 - i_iter
        t_first0 = (i_pair * (2 * BQ)).to(tl.int32)
        t_first1 = t_first0 + BQ
        t_last1 = tl.minimum(t_first1 + BQ - 1, TQ_seq - 1)

        o_q0 = t_first0 + o_q_local
        o_q1 = t_first1 + o_q_local
        m_row0 = (o_q0 < TQ_seq) & (o_g < HQ)
        m_row1 = (o_q1 < TQ_seq) & (o_g < HQ)

        q_base0 = q + (bos_q + o_q0[:, None].to(tl.int64)) * (HQ * K) + o_g[:, None].to(tl.int64) * K
        q_base1 = q + (bos_q + o_q1[:, None].to(tl.int64)) * (HQ * K) + o_g[:, None].to(tl.int64) * K
        if SPLIT_K:
            b_q0_1 = tl.load(q_base0 + o_d1[None, :], mask=m_row0[:, None], other=0.0)
            b_q0_2 = tl.load(q_base0 + o_d2[None, :], mask=m_row0[:, None] & (o_d2[None, :] < K), other=0.0)
            b_q1_1 = tl.load(q_base1 + o_d1[None, :], mask=m_row1[:, None], other=0.0)
            b_q1_2 = tl.load(q_base1 + o_d2[None, :], mask=m_row1[:, None] & (o_d2[None, :] < K), other=0.0)
        else:
            b_q0 = tl.load(q_base0 + o_d[None, :], mask=m_row0[:, None] & (o_d[None, :] < K), other=0.0)
            b_q1 = tl.load(q_base1 + o_d[None, :], mask=m_row1[:, None] & (o_d[None, :] < K), other=0.0)

        nc_r0 = tl.where(m_row0, (o_q0 + Q_OFFSET + 1) // BS, 0)
        nc_r1 = tl.where(m_row1, (o_q1 + Q_OFFSET + 1) // BS, 0)
        NC_min0 = (t_first0 + Q_OFFSET + 1) // BS
        NC_max1 = (t_last1 + Q_OFFSET + 1) // BS
        nc_full_end = (NC_min0 // BC) * BC

        b_o0 = tl.zeros([BQ * G, BV], dtype=tl.float32)
        b_m0 = tl.full([BQ * G], float('-inf'), dtype=tl.float32)
        b_acc0 = tl.zeros([BQ * G], dtype=tl.float32)

        b_o1 = tl.zeros([BQ * G, BV], dtype=tl.float32)
        b_m1 = tl.full([BQ * G], float('-inf'), dtype=tl.float32)
        b_acc1 = tl.zeros([BQ * G], dtype=tl.float32)

        # 1. Shared full-visibility ping-pong main loop (zero causal mask, 2x K/V reuse).
        if WARP_SPECIALIZE:
            for i_c in tl.range(0, nc_full_end, BC, warp_specialize=True):
                if SPLIT_K:
                    b_k1 = k_desc1.load([i_c, 0])
                    b_k2 = k_desc2.load([i_c, 128])
                    b_v = v_desc.load([i_c, i_v_off])
                    b_s0 = tl.dot(b_q0_1, tl.trans(b_k1))
                    b_s0 = tl.dot(b_q0_2, tl.trans(b_k2), b_s0)
                    b_s1 = tl.dot(b_q1_1, tl.trans(b_k1))
                    b_s1 = tl.dot(b_q1_2, tl.trans(b_k2), b_s1)
                else:
                    b_k = k_desc.load([i_c, 0])
                    b_v = v_desc.load([i_c, i_v_off])
                    b_s0 = tl.dot(b_q0, tl.trans(b_k))
                    b_s1 = tl.dot(b_q1, tl.trans(b_k))

                # Softmax0 + PV0 (overlaps with QK1 completion and then Softmax1)
                b_m0, b_mp0 = tl.maximum(b_m0, tl.max(b_s0, 1)), b_m0
                b_m0_s = b_m0 * scale_log2
                b_r0 = exp2(b_mp0 * scale_log2 - b_m0_s)
                b_p0 = nsa_exp2(b_s0 * scale_log2 - b_m0_s[:, None], EXP2_MODE)
                b_acc0 = b_acc0 * b_r0 + tl.sum(b_p0, 1)
                b_o0 = b_o0 * b_r0[:, None]
                b_o0 = tl.dot(b_p0.to(b_v.dtype), b_v, b_o0)

                # Softmax1 + PV1 (overlaps with PV0 executing on tcgen05)
                b_m1, b_mp1 = tl.maximum(b_m1, tl.max(b_s1, 1)), b_m1
                b_m1_s = b_m1 * scale_log2
                b_r1 = exp2(b_mp1 * scale_log2 - b_m1_s)
                b_p1 = nsa_exp2(b_s1 * scale_log2 - b_m1_s[:, None], EXP2_MODE)
                b_acc1 = b_acc1 * b_r1 + tl.sum(b_p1, 1)
                b_o1 = b_o1 * b_r1[:, None]
                b_o1 = tl.dot(b_p1.to(b_v.dtype), b_v, b_o1)
        else:
            for i_c in range(0, nc_full_end, BC):
                if USE_TMA:
                    if SPLIT_K:
                        b_k1 = k_desc1.load([i_c, 0])
                        b_k2 = k_desc2.load([i_c, 128])
                        b_v = v_desc.load([i_c, i_v_off])
                        b_s0 = tl.dot(b_q0_1, tl.trans(b_k1))
                        b_s0 = tl.dot(b_q0_2, tl.trans(b_k2), b_s0)
                        b_s1 = tl.dot(b_q1_1, tl.trans(b_k1))
                        b_s1 = tl.dot(b_q1_2, tl.trans(b_k2), b_s1)
                    else:
                        b_k = k_desc.load([i_c, 0])
                        b_v = v_desc.load([i_c, i_v_off])
                        b_s0 = tl.dot(b_q0, tl.trans(b_k))
                        b_s1 = tl.dot(b_q1, tl.trans(b_k))
                else:
                    o_c64 = (i_c + tl.arange(0, BC)).to(tl.int64)
                    b_v = tl.load(v_base + o_c64[:, None] * (H * V) + o_v[None, :], mask=(o_v[None, :] < V), other=0.0)
                    if SPLIT_K:
                        b_k1 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d1[None, :])
                        b_k2 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d2[None, :], mask=(o_d2[None, :] < K), other=0.0)
                        b_s0 = tl.dot(b_q0_1, tl.trans(b_k1))
                        b_s0 = tl.dot(b_q0_2, tl.trans(b_k2), b_s0)
                        b_s1 = tl.dot(b_q1_1, tl.trans(b_k1))
                        b_s1 = tl.dot(b_q1_2, tl.trans(b_k2), b_s1)
                    else:
                        b_k = tl.load(k_base + o_c64[:, None] * (H * K) + o_d[None, :], mask=(o_d[None, :] < K), other=0.0)
                        b_s0 = tl.dot(b_q0, tl.trans(b_k))
                        b_s1 = tl.dot(b_q1, tl.trans(b_k))

                b_m0, b_mp0 = tl.maximum(b_m0, tl.max(b_s0, 1)), b_m0
                b_m0_s = b_m0 * scale_log2
                b_r0 = exp2(b_mp0 * scale_log2 - b_m0_s)
                b_p0 = nsa_exp2(b_s0 * scale_log2 - b_m0_s[:, None], EXP2_MODE)
                b_acc0 = b_acc0 * b_r0 + tl.sum(b_p0, 1)
                b_o0 = b_o0 * b_r0[:, None]
                b_o0 = tl.dot(b_p0.to(b_v.dtype), b_v, b_o0)

                b_m1, b_mp1 = tl.maximum(b_m1, tl.max(b_s1, 1)), b_m1
                b_m1_s = b_m1 * scale_log2
                b_r1 = exp2(b_mp1 * scale_log2 - b_m1_s)
                b_p1 = nsa_exp2(b_s1 * scale_log2 - b_m1_s[:, None], EXP2_MODE)
                b_acc1 = b_acc1 * b_r1 + tl.sum(b_p1, 1)
                b_o1 = b_o1 * b_r1[:, None]
                b_o1 = tl.dot(b_p1.to(b_v.dtype), b_v, b_o1)

        # 2. Shared boundary tail (0, 1, or 2 iterations): per-row causal visibility masks.
        for i_c in range(nc_full_end, NC_max1, BC):
            o_c = i_c + tl.arange(0, BC)
            if USE_TMA:
                if SPLIT_K:
                    b_k1 = k_desc1.load([i_c, 0])
                    b_k2 = k_desc2.load([i_c, 128])
                    b_v = v_desc.load([i_c, i_v_off])
                    b_s0 = tl.dot(b_q0_1, tl.trans(b_k1))
                    b_s0 = tl.dot(b_q0_2, tl.trans(b_k2), b_s0)
                    b_s1 = tl.dot(b_q1_1, tl.trans(b_k1))
                    b_s1 = tl.dot(b_q1_2, tl.trans(b_k2), b_s1)
                else:
                    b_k = k_desc.load([i_c, 0])
                    b_v = v_desc.load([i_c, i_v_off])
                    b_s0 = tl.dot(b_q0, tl.trans(b_k))
                    b_s1 = tl.dot(b_q1, tl.trans(b_k))
            else:
                m_c_load = o_c < TC_seq
                o_c64 = o_c.to(tl.int64)
                b_v = tl.load(v_base + o_c64[:, None] * (H * V) + o_v[None, :], mask=m_c_load[:, None] & (o_v[None, :] < V), other=0.0)
                if SPLIT_K:
                    b_k1 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d1[None, :], mask=m_c_load[:, None], other=0.0)
                    b_k2 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d2[None, :], mask=m_c_load[:, None] & (o_d2[None, :] < K), other=0.0)
                    b_s0 = tl.dot(b_q0_1, tl.trans(b_k1))
                    b_s0 = tl.dot(b_q0_2, tl.trans(b_k2), b_s0)
                    b_s1 = tl.dot(b_q1_1, tl.trans(b_k1))
                    b_s1 = tl.dot(b_q1_2, tl.trans(b_k2), b_s1)
                else:
                    b_k = tl.load(k_base + o_c64[:, None] * (H * K) + o_d[None, :], mask=m_c_load[:, None] & (o_d[None, :] < K), other=0.0)
                    b_s0 = tl.dot(b_q0, tl.trans(b_k))
                    b_s1 = tl.dot(b_q1, tl.trans(b_k))

            b_s0 = tl.where(o_c[None, :] < nc_r0[:, None], b_s0, float('-inf'))
            b_m0, b_mp0 = tl.maximum(b_m0, tl.max(b_s0, 1)), b_m0
            b_mw0_s = tl.where(b_m0 == float('-inf'), 0.0, b_m0 * scale_log2)
            b_mp0_s = tl.where(b_mp0 == float('-inf'), float('-inf'), b_mp0 * scale_log2)
            b_r0 = exp2(b_mp0_s - b_mw0_s)
            b_p0 = nsa_exp2(b_s0 * scale_log2 - b_mw0_s[:, None], EXP2_MODE)
            b_acc0 = b_acc0 * b_r0 + tl.sum(b_p0, 1)
            b_o0 = b_o0 * b_r0[:, None]
            b_o0 = tl.dot(b_p0.to(b_v.dtype), b_v, b_o0)

            b_s1 = tl.where(o_c[None, :] < nc_r1[:, None], b_s1, float('-inf'))
            b_m1, b_mp1 = tl.maximum(b_m1, tl.max(b_s1, 1)), b_m1
            b_mw1_s = tl.where(b_m1 == float('-inf'), 0.0, b_m1 * scale_log2)
            b_mp1_s = tl.where(b_mp1 == float('-inf'), float('-inf'), b_mp1 * scale_log2)
            b_r1 = exp2(b_mp1_s - b_mw1_s)
            b_p1 = nsa_exp2(b_s1 * scale_log2 - b_mw1_s[:, None], EXP2_MODE)
            b_acc1 = b_acc1 * b_r1 + tl.sum(b_p1, 1)
            b_o1 = b_o1 * b_r1[:, None]
            b_o1 = tl.dot(b_p1.to(b_v.dtype), b_v, b_o1)

        # 3. Epilogue for Q0 and Q1
        has_valid0 = nc_r0 > 0
        b_acc0_safe = tl.where(has_valid0, b_acc0, 1.0)
        b_o0 = tl.where(has_valid0[:, None], b_o0 / b_acc0_safe[:, None], 0.0)
        b_lse0 = tl.where(has_valid0, (b_m0 * scale_log2 + log2(b_acc0_safe)) * LN2, 0.0)

        m_o0 = m_row0[:, None] & (o_v[None, :] < V)
        p_o0 = o + (bos_q + o_q0[:, None].to(tl.int64)) * (HQ * V) + o_g[:, None].to(tl.int64) * V + o_v[None, :]
        tl.store(p_o0, b_o0.to(p_o0.dtype.element_ty), mask=m_o0)
        if i_v == 0:
            p_lse0 = lse + (bos_q + o_q0.to(tl.int64)) * HQ + o_g.to(tl.int64)
            tl.store(p_lse0, b_lse0.to(p_lse0.dtype.element_ty), mask=m_row0)

        has_valid1 = nc_r1 > 0
        b_acc1_safe = tl.where(has_valid1, b_acc1, 1.0)
        b_o1 = tl.where(has_valid1[:, None], b_o1 / b_acc1_safe[:, None], 0.0)
        b_lse1 = tl.where(has_valid1, (b_m1 * scale_log2 + log2(b_acc1_safe)) * LN2, 0.0)

        m_o1 = m_row1[:, None] & (o_v[None, :] < V)
        p_o1 = o + (bos_q + o_q1[:, None].to(tl.int64)) * (HQ * V) + o_g[:, None].to(tl.int64) * V + o_v[None, :]
        tl.store(p_o1, b_o1.to(p_o1.dtype.element_ty), mask=m_o1)
        if i_v == 0:
            p_lse1 = lse + (bos_q + o_q1.to(tl.int64)) * HQ + o_g.to(tl.int64)
            tl.store(p_lse1, b_lse1.to(p_lse1.dtype.element_ty), mask=m_row1)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens_q'] is not None,
    'FUSED_TOPK': lambda args: args['block_indices'] is not None,
})
@triton.autotune(
    configs=_build_fwd_dq_configs(),
    key=['BC', 'BS', 'BK', 'BV', 'G', 'BQ', 'S', 'SPLIT_K', 'USE_TMA', 'FUSED_TOPK', 'COND_RESCALE', 'EXP2_MODE'],
    prune_configs_by={'early_config_prune': _prune_warp_spec_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['TQ', 'TK', 'TC_TOTAL', 'NTQ'])
def parallel_nsa_compression_fwd_kernel(
    q,
    k,
    v,
    o,
    lse,
    block_indices,
    scale,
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
    V: tl.constexpr,
    S: tl.constexpr,
    BC: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BQ: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_TMA: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
    FUSED_TOPK: tl.constexpr,
    COND_RESCALE: tl.constexpr,
    EXP2_MODE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    num_pid_t = tl.num_programs(0).to(tl.int64)
    i_v = tl.program_id(1).to(tl.int64)
    i_bh = tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    scale_log2 = scale * RCP_LN2
    o_qg = tl.arange(0, BQ * G)
    o_g = i_h * G + o_qg % G
    if SPLIT_K:
        o_d1 = tl.arange(0, 128)
        o_d2 = 128 + tl.arange(0, 64)
    else:
        o_d = tl.arange(0, BK)
    o_v = (i_v * BV).to(tl.int32) + tl.arange(0, BV)
    i_v_off = (i_v * BV).to(tl.int32)

    # Hoist TMA descriptors outside the persistent loop so each CTA builds tensormaps once.
    if IS_VARLEN:
        k_base_global = k + i_h * K
        v_base_global = v + i_h * V
        if USE_TMA:
            TC_all = TC_TOTAL.to(tl.int32)
            if SPLIT_K:
                k_desc1 = make_tensor_descriptor(base=k_base_global, shape=[TC_all, K], strides=[H * K, 1], block_shape=[BC, 128])
                k_desc2 = make_tensor_descriptor(base=k_base_global, shape=[TC_all, K], strides=[H * K, 1], block_shape=[BC, 64])
            else:
                k_desc = make_tensor_descriptor(base=k_base_global, shape=[TC_all, K], strides=[H * K, 1], block_shape=[BC, BK])
            v_desc = make_tensor_descriptor(base=v_base_global, shape=[TC_all, V], strides=[H * V, 1], block_shape=[BC, BV])
    else:
        TQ_seq = TQ.to(tl.int32)
        TK_seq = TK.to(tl.int32)
        TC_seq = tl.cdiv(TK_seq, BS).to(tl.int32)
        bos_q = i_b * TQ_seq.to(tl.int64)
        boc = i_b * TC_seq.to(tl.int64)
        k_base_seq = k + (boc * H + i_h) * K
        v_base_seq = v + (boc * H + i_h) * V
        if USE_TMA:
            if SPLIT_K:
                k_desc1 = make_tensor_descriptor(base=k_base_seq, shape=[TC_seq, K], strides=[H * K, 1], block_shape=[BC, 128])
                k_desc2 = make_tensor_descriptor(base=k_base_seq, shape=[TC_seq, K], strides=[H * K, 1], block_shape=[BC, 64])
            else:
                k_desc = make_tensor_descriptor(base=k_base_seq, shape=[TC_seq, K], strides=[H * K, 1], block_shape=[BC, BK])
            v_desc = make_tensor_descriptor(base=v_base_seq, shape=[TC_seq, V], strides=[H * V, 1], block_shape=[BC, BV])

    # FlashAttention-4 LPT (Longest-Processing-Time-First) strided persistent loop:
    # schedule the heaviest causal tiles (largest i_tb) first while keeping a strictly positive scf.for step.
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
            v_base = v + (boc * H + i_h) * V
        else:
            i_tb = i_tb_flat
            boc_tma = tl.zeros([], dtype=tl.int32)
            k_base = k_base_seq
            v_base = v_base_seq

        Q_OFFSET = (TK_seq - TQ_seq).to(tl.int32)
        t_first = (i_tb * BQ).to(tl.int32)
        t_last = tl.minimum(t_first + BQ - 1, TQ_seq - 1)
        o_q = t_first + o_qg // G

        m_row = (o_q < TQ_seq) & (o_g < HQ)
        q_row_base = q + (bos_q + o_q[:, None].to(tl.int64)) * (HQ * K) + o_g[:, None].to(tl.int64) * K
        # [BQ*G, BK] — stays resident across both compression fwd and optional fused top-k!
        if SPLIT_K:
            b_q1 = tl.load(q_row_base + o_d1[None, :], mask=m_row[:, None], other=0.0)
            b_q2 = tl.load(q_row_base + o_d2[None, :], mask=m_row[:, None] & (o_d2[None, :] < K), other=0.0)
        else:
            b_q = tl.load(q_row_base + o_d[None, :], mask=m_row[:, None] & (o_d[None, :] < K), other=0.0)

        m_o = m_row[:, None] & (o_v[None, :] < V)
        p_o = o + (bos_q + o_q[:, None].to(tl.int64)) * (HQ * V) + o_g[:, None].to(tl.int64) * V + o_v[None, :]
        p_lse = lse + (bos_q + o_q.to(tl.int64)) * HQ + o_g.to(tl.int64)

        # Number of complete compression blocks visible to each query row in the tile.
        nc_r = tl.where(m_row, (o_q + Q_OFFSET + 1) // BS, 0)
        NC_min = (t_first + Q_OFFSET + 1) // BS
        NC_max = (t_last + Q_OFFSET + 1) // BS
        nc_full_end = (NC_min // BC) * BC

        b_o = tl.zeros([BQ * G, BV], dtype=tl.float32)
        b_m = tl.full([BQ * G], float('-inf'), dtype=tl.float32)
        b_acc = tl.zeros([BQ * G], dtype=tl.float32)

        # 1. Full-visibility main loop: zero causal/bounds mask, TMA + SM100 warp specialization.
        # Keep WARP_SPECIALIZE branchless (COND_RESCALE=False) to avoid SM100 TMEM+if hoisting hazards.
        if WARP_SPECIALIZE:
            for i_c in tl.range(0, nc_full_end, BC, warp_specialize=True):
                if SPLIT_K:
                    b_k1 = k_desc1.load([boc_tma + i_c, 0])
                    b_k2 = k_desc2.load([boc_tma + i_c, 128])
                    b_v = v_desc.load([boc_tma + i_c, i_v_off])
                    b_s = tl.dot(b_q1, tl.trans(b_k1))
                    b_s = tl.dot(b_q2, tl.trans(b_k2), b_s)
                else:
                    b_k = k_desc.load([boc_tma + i_c, 0])
                    b_v = v_desc.load([boc_tma + i_c, i_v_off])
                    b_s = tl.dot(b_q, tl.trans(b_k))
                b_o, b_m, b_acc = _compression_fwd_softmax_update(b_s, b_v, b_o, b_m, b_acc, scale_log2, False, EXP2_MODE)
        else:
            for i_c in range(0, nc_full_end, BC):
                if USE_TMA:
                    if SPLIT_K:
                        b_k1 = k_desc1.load([boc_tma + i_c, 0])
                        b_k2 = k_desc2.load([boc_tma + i_c, 128])
                        b_v = v_desc.load([boc_tma + i_c, i_v_off])
                        b_s = tl.dot(b_q1, tl.trans(b_k1))
                        b_s = tl.dot(b_q2, tl.trans(b_k2), b_s)
                    else:
                        b_k = k_desc.load([boc_tma + i_c, 0])
                        b_v = v_desc.load([boc_tma + i_c, i_v_off])
                        b_s = tl.dot(b_q, tl.trans(b_k))
                else:
                    o_c = i_c + tl.arange(0, BC)
                    o_c64 = o_c.to(tl.int64)
                    b_v = tl.load(v_base + o_c64[:, None] * (H * V) + o_v[None, :], mask=(o_v[None, :] < V), other=0.0)
                    if SPLIT_K:
                        b_k1 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d1[None, :])
                        b_k2 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d2[None, :], mask=(o_d2[None, :] < K), other=0.0)
                        b_s = tl.dot(b_q1, tl.trans(b_k1))
                        b_s = tl.dot(b_q2, tl.trans(b_k2), b_s)
                    else:
                        b_k = tl.load(k_base + o_c64[:, None] * (H * K) + o_d[None, :], mask=(o_d[None, :] < K), other=0.0)
                        b_s = tl.dot(b_q, tl.trans(b_k))
                b_o, b_m, b_acc = _compression_fwd_softmax_update(b_s, b_v, b_o, b_m, b_acc, scale_log2, COND_RESCALE, EXP2_MODE)

        # 2. Boundary tail (0 or 1 iteration): per-row causal visibility mask `o_c < nc_r`.
        for i_c in range(nc_full_end, NC_max, BC):
            o_c = i_c + tl.arange(0, BC)
            if USE_TMA:
                if SPLIT_K:
                    b_k1 = k_desc1.load([boc_tma + i_c, 0])
                    b_k2 = k_desc2.load([boc_tma + i_c, 128])
                    b_v = v_desc.load([boc_tma + i_c, i_v_off])
                    b_s = tl.dot(b_q1, tl.trans(b_k1))
                    b_s = tl.dot(b_q2, tl.trans(b_k2), b_s)
                else:
                    b_k = k_desc.load([boc_tma + i_c, 0])
                    b_v = v_desc.load([boc_tma + i_c, i_v_off])
                    b_s = tl.dot(b_q, tl.trans(b_k))
            else:
                m_c_load = o_c < TC_seq
                o_c64 = o_c.to(tl.int64)
                b_v = tl.load(v_base + o_c64[:, None] * (H * V) + o_v[None, :], mask=m_c_load[:, None] & (o_v[None, :] < V), other=0.0)
                if SPLIT_K:
                    b_k1 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d1[None, :], mask=m_c_load[:, None], other=0.0)
                    b_k2 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d2[None, :], mask=m_c_load[:, None] & (o_d2[None, :] < K), other=0.0)
                    b_s = tl.dot(b_q1, tl.trans(b_k1))
                    b_s = tl.dot(b_q2, tl.trans(b_k2), b_s)
                else:
                    b_k = tl.load(k_base + o_c64[:, None] * (H * K) + o_d[None, :], mask=m_c_load[:, None] & (o_d[None, :] < K), other=0.0)
                    b_s = tl.dot(b_q, tl.trans(b_k))

            b_s = tl.where(o_c[None, :] < nc_r[:, None], b_s, float('-inf'))

            b_m, b_mp = tl.maximum(b_m, tl.max(b_s, 1)), b_m
            b_mw_s = tl.where(b_m == float('-inf'), 0.0, b_m * scale_log2)
            b_mp_s = tl.where(b_mp == float('-inf'), float('-inf'), b_mp * scale_log2)
            b_r = exp2(b_mp_s - b_mw_s)
            b_p = nsa_exp2(b_s * scale_log2 - b_mw_s[:, None], EXP2_MODE)
            b_acc = b_acc * b_r + tl.sum(b_p, 1)
            b_o = b_o * b_r[:, None]
            b_o = tl.dot(b_p.to(b_v.dtype), b_v, b_o)

        has_valid = nc_r > 0
        b_acc_safe = tl.where(has_valid, b_acc, 1.0)
        b_o = tl.where(has_valid[:, None], b_o / b_acc_safe[:, None], 0.0)
        b_lse_log2 = tl.where(has_valid, b_m * scale_log2 + log2(b_acc_safe), 0.0)

        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_o)
        if i_v == 0:
            tl.store(p_lse, (b_lse_log2 * LN2).to(p_lse.dtype.element_ty), mask=m_row)

        # 3. Optional Fused Top-K Selection (reuses register-resident b_q, b_lse_log2, and L2-hot k_desc).
        if FUSED_TOPK:
            b_lse_3d = tl.reshape(b_lse_log2, [BQ, G])
            o_q_tok = t_first + tl.arange(0, BQ)
            m_q_tok = o_q_tok < TQ_seq
            ic_r = tl.where(m_q_tok, (o_q_tok + Q_OFFSET) // BS, -1)
            IC_max = (t_last + Q_OFFSET) // BS

            b_i = tl.full([BQ, BC], -1.0, dtype=tl.float32)
            o_i = tl.full([BQ, BC], -1, dtype=tl.int32)
            m_i = tl.arange(0, BC) < (BC // 2)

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

            m_top = tl.arange(0, BC // S) == 0
            b_top = tl.sum(m_top[None, :, None] * tl.reshape(o_i, [BQ, BC // S, S]), 1)
            p_b = block_indices + (bos_q + o_q_tok[:, None].to(tl.int64)) * (H * S) + i_h * S + tl.arange(0, S)[None, :]
            tl.store(p_b, b_top.to(p_b.dtype.element_ty), mask=m_q_tok[:, None])


@triton.jit
def _compression_bwd_dq_update(b_q, b_k, b_v, b_do, b_lse_log2, b_delta, b_dq, scale_log2):
    # [BQ*G, BK] @ [BK, BC] -> [BQ*G, BC]
    b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
    b_p = exp2(b_s - b_lse_log2[:, None])
    # [BQ*G, BV] @ [BV, BC] -> [BQ*G, BC]
    b_dp = tl.dot(b_do, tl.trans(b_v))
    b_ds = b_p * (b_dp.to(tl.float32) - b_delta[:, None])
    # [BQ*G, BC] @ [BC, BK] -> [BQ*G, BK]
    b_dq = tl.dot(b_ds.to(b_k.dtype), b_k, b_dq)
    return b_dq


def _build_bwd_dq_configs():
    warps = nsa_num_warps((2, 4, 8) if IS_NVIDIA_BLACKWELL else (1, 2, 4))
    stages = [2, 3, 4] if IS_NVIDIA_BLACKWELL else [2, 3]
    return [
        triton.Config({'WARP_SPECIALIZE': False}, num_warps=w, num_stages=s, **maxnreg_kwargs)
        for w in warps
        for s in stages
    ]


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=_build_bwd_dq_configs(),
    key=['BS', 'BK', 'BV', 'G', 'BQ', 'USE_TMA'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def parallel_nsa_compression_bwd_kernel_dq(
    q,
    k,
    v,
    lse,
    delta,
    do,
    dq,
    scale,
    cu_seqlens,
    chunk_indices_q,
    chunk_offsets,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BC: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BQ: tl.constexpr,
    USE_TMA: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_tb, i_v, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    all = B * T.to(tl.int64)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices_q + i_tb * 2).to(tl.int32)
        i_tb = tl.load(chunk_indices_q + i_tb * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        boc = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        T = T.to(tl.int32)
        bos = i_b * T.to(tl.int64)
        boc = i_b * tl.cdiv(T, BS).to(tl.int64)

    TC = tl.cdiv(T, BS).to(tl.int32)
    scale_log2 = scale * RCP_LN2

    o_qg = tl.arange(0, BQ * G)
    o_q = (i_tb * BQ).to(tl.int32) + o_qg // G
    o_g = i_h * G + o_qg % G
    o_d = tl.arange(0, BK)
    o_v = (i_v * BV).to(tl.int32) + tl.arange(0, BV)

    m_row = (o_q < T) & (o_g < HQ)
    m_q = m_row[:, None] & (o_d[None, :] < K)
    m_o = m_row[:, None] & (o_v[None, :] < V)

    q_row = bos + o_q.to(tl.int64)
    p_q = q + q_row[:, None] * (HQ * K) + o_g[:, None].to(tl.int64) * K + o_d[None, :]
    p_dq = dq + (i_v * all + q_row[:, None]) * (HQ * K) + o_g[:, None].to(tl.int64) * K + o_d[None, :]
    p_do = do + q_row[:, None] * (HQ * V) + o_g[:, None].to(tl.int64) * V + o_v[None, :]
    p_lse = lse + q_row * HQ + o_g.to(tl.int64)
    p_delta = delta + q_row * HQ + o_g.to(tl.int64)

    b_q = tl.load(p_q, mask=m_q, other=0.0)
    b_do = tl.load(p_do, mask=m_o, other=0.0)
    b_lse_log2 = tl.load(p_lse, mask=m_row, other=0.0).to(tl.float32) * RCP_LN2
    b_delta = tl.load(p_delta, mask=m_row, other=0.0).to(tl.float32)
    b_delta = tl.where(i_v == 0, b_delta, 0.0)

    nc_r = tl.where(m_row, (o_q + 1) // BS, 0)
    t_first = (i_tb * BQ).to(tl.int32)
    t_last = tl.minimum(t_first + BQ - 1, T - 1)
    NC_min = (t_first + 1) // BS
    NC_max = (t_last + 1) // BS
    nc_full_end = (NC_min // BC) * BC

    k_base = k + (boc * H + i_h) * K
    v_base = v + (boc * H + i_h) * V
    if USE_TMA:
        k_desc = make_tensor_descriptor(
            base=k_base,
            shape=[TC, K],
            strides=[H * K, 1],
            block_shape=[BC, BK],
        )
        v_desc = make_tensor_descriptor(
            base=v_base,
            shape=[TC, V],
            strides=[H * V, 1],
            block_shape=[BC, BV],
        )
        i_v_off = (i_v * BV).to(tl.int32)

    b_dq = tl.zeros([BQ * G, BK], dtype=tl.float32)

    # 1. Full-visibility loop (no causal or bounds mask needed).
    if WARP_SPECIALIZE:
        for i_c in tl.range(0, nc_full_end, BC, warp_specialize=True):
            b_k = k_desc.load([i_c, 0])
            b_v = v_desc.load([i_c, i_v_off])
            b_dq = _compression_bwd_dq_update(b_q, b_k, b_v, b_do, b_lse_log2, b_delta, b_dq, scale_log2)
    else:
        for i_c in range(0, nc_full_end, BC):
            if USE_TMA:
                b_k = k_desc.load([i_c, 0])
                b_v = v_desc.load([i_c, i_v_off])
            else:
                o_c = i_c + tl.arange(0, BC)
                p_k = k_base + o_c[:, None].to(tl.int64) * (H * K) + o_d[None, :]
                p_v = v_base + o_c[:, None].to(tl.int64) * (H * V) + o_v[None, :]
                b_k = tl.load(p_k, mask=(o_d[None, :] < K), other=0.0)
                b_v = tl.load(p_v, mask=(o_v[None, :] < V), other=0.0)
            b_dq = _compression_bwd_dq_update(b_q, b_k, b_v, b_do, b_lse_log2, b_delta, b_dq, scale_log2)

    # 2. Boundary tail (0 or 1 iteration): mask `o_c < nc_r`.
    for i_c in range(nc_full_end, NC_max, BC):
        o_c = i_c + tl.arange(0, BC)
        if USE_TMA:
            b_k = k_desc.load([i_c, 0])
            b_v = v_desc.load([i_c, i_v_off])
        else:
            m_c_load = o_c < TC
            p_k = k_base + o_c[:, None].to(tl.int64) * (H * K) + o_d[None, :]
            p_v = v_base + o_c[:, None].to(tl.int64) * (H * V) + o_v[None, :]
            b_k = tl.load(p_k, mask=m_c_load[:, None] & (o_d[None, :] < K), other=0.0)
            b_v = tl.load(p_v, mask=m_c_load[:, None] & (o_v[None, :] < V), other=0.0)

        b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
        b_p = exp2(b_s - b_lse_log2[:, None])
        b_p = tl.where(o_c[None, :] < nc_r[:, None], b_p, 0.0)
        b_dp = tl.dot(b_do, tl.trans(b_v))
        b_ds = b_p * (b_dp.to(tl.float32) - b_delta[:, None])
        b_dq = tl.dot(b_ds.to(b_k.dtype), b_k, b_dq)

    b_dq *= scale
    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_q)


def _prune_compression_dkv_bq(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    G = args.get('G', 1)
    BK = args.get('BK', 0)
    BV = args.get('BV', 0)
    max_n = 256 if (IS_NVIDIA_BLACKWELL and BK <= 128 and BV <= 128) else 128
    kept = [
        c for c in configs
        if c.kwargs['BQ'] * G >= 16
        and (c.kwargs['BQ'] == max(1, triton.cdiv(16, G))
             or (c.kwargs['BQ'] * G <= max_n and BK <= 128 and BV <= 128))
    ]
    return kept


def _build_compression_dkv_configs():
    warps = nsa_num_warps((2, 4, 8) if IS_NVIDIA_BLACKWELL else (1, 2, 4))
    stages = [2, 3, 4] if IS_NVIDIA_BLACKWELL else [2, 3]
    bqs = [1, 2, 4, 8] if IS_NVIDIA_BLACKWELL else [1, 2, 4]
    return [
        triton.Config({'BQ': bq}, num_warps=w, num_stages=s, **maxnreg_kwargs)
        for bq in bqs
        for w in warps
        for s in stages
    ]


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=_build_compression_dkv_configs(),
    key=['BS', 'BK', 'BV', 'G', 'T_BUCKET', 'LAYOUT'],
    prune_configs_by={'early_config_prune': _prune_compression_dkv_bq},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'TC'])
def parallel_nsa_compression_bwd_kernel_dkv(
    q,
    k,
    v,
    lse,
    delta,
    do,
    dk,
    dv,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    scale,
    T,
    TC,
    B: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BC: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    T_BUCKET: tl.constexpr,
    LAYOUT: tl.constexpr,
    BQ: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_c = unflatten_program_id(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    T, TC = T.to(tl.int64), TC.to(tl.int64)
    all = B * TC

    if IS_VARLEN:
        i_n, i_c = tl.load(chunk_indices + i_c * 2).to(tl.int64), tl.load(chunk_indices + i_c * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        TC = tl.cdiv(T, BS)
        boc = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos = (i_b * T).to(tl.int64)
        boc = i_b * tl.cdiv(T, BS)

    scale_log2 = scale * RCP_LN2
    o_c = i_c * BC + tl.arange(0, BC)
    o_d = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = (o_c[:, None] < TC) & (o_d[None, :] < K)
    m_v = (o_c[:, None] < TC) & (o_v[None, :] < V)
    p_k = k + (boc * H + i_h) * K + o_c[:, None] * (H * K) + o_d[None, :]
    p_v = v + (boc * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]
    p_dk = dk + (i_v * all * H + boc * H + i_h) * K + o_c[:, None] * (H * K) + o_d[None, :]
    p_dv = dv + (boc * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]

    # [BC, BK] / [BC, BV]
    b_k = tl.load(p_k, mask=m_k, other=0.0)
    b_v = tl.load(p_v, mask=m_v, other=0.0)
    b_dk = tl.zeros([BC, BK], dtype=tl.float32)
    b_dv = tl.zeros([BC, BV], dtype=tl.float32)

    o_qg = tl.arange(0, BQ * G)
    o_g = i_h * G + o_qg % G
    o_c_end = (o_c + 1) * BS - 1  # earliest query position that can see compressed block o_c

    # Earliest query that can see at least the first block `i_c * BC` in this tile.
    q_start = (i_c * BC + 1) * BS - 1
    # First query from which all BC blocks in this tile are causally visible.
    q_full = (i_c * BC + BC) * BS - 1
    q_diag_end = tl.minimum(T, q_full)
    q_main_start = q_start + tl.cdiv(tl.maximum(0, q_diag_end - q_start), BQ) * BQ
    q_main_end = q_main_start + (tl.maximum(0, T - q_main_start) // BQ) * BQ

    # 1. Diagonal prefix: causal visibility varies across o_c.
    for i in range(q_start, q_main_start, BQ):
        o_q = i + o_qg // G
        m_q = o_q < T
        p_q = q + (bos + o_q[:, None]) * (HQ * K) + o_g[:, None] * K + o_d[None, :]
        p_do = do + (bos + o_q[:, None]) * (HQ * V) + o_g[:, None] * V + o_v[None, :]
        p_lse = lse + (bos + o_q) * HQ + o_g
        p_delta = delta + (bos + o_q) * HQ + o_g

        b_q = tl.load(p_q, mask=m_q[:, None] & (o_d[None, :] < K), other=0.0)
        b_do = tl.load(p_do, mask=m_q[:, None] & (o_v[None, :] < V), other=0.0)
        b_lse_log2 = tl.load(p_lse, mask=m_q, other=0.0).to(tl.float32) * RCP_LN2
        b_delta = tl.load(p_delta, mask=m_q, other=0.0).to(tl.float32)
        b_delta = tl.where(i_v == 0, b_delta, 0.0)

        b_s = tl.dot(b_k, tl.trans(b_q)) * scale_log2
        b_p = exp2(b_s - b_lse_log2[None, :])
        b_p = tl.where(m_q[None, :] & (o_q[None, :] >= o_c_end[:, None]), b_p, 0.0)

        b_dv = tl.dot(b_p.to(b_do.dtype), b_do, b_dv)
        b_dp = tl.dot(b_v, tl.trans(b_do))
        b_ds = b_p * (b_dp.to(tl.float32) - b_delta[None, :])
        b_dk = tl.dot(b_ds.to(b_q.dtype), b_q, b_dk)

    # 2. Steady-state bulk loop: all BC blocks are causally visible and all BQ queries are in-bounds.
    for i in range(q_main_start, q_main_end, BQ):
        o_q = i + o_qg // G
        p_q = q + (bos + o_q[:, None]) * (HQ * K) + o_g[:, None] * K + o_d[None, :]
        p_do = do + (bos + o_q[:, None]) * (HQ * V) + o_g[:, None] * V + o_v[None, :]
        p_lse = lse + (bos + o_q) * HQ + o_g
        p_delta = delta + (bos + o_q) * HQ + o_g

        b_q = tl.load(p_q, mask=(o_d[None, :] < K), other=0.0)
        b_do = tl.load(p_do, mask=(o_v[None, :] < V), other=0.0)
        b_lse_log2 = tl.load(p_lse).to(tl.float32) * RCP_LN2
        b_delta = tl.load(p_delta).to(tl.float32)
        b_delta = tl.where(i_v == 0, b_delta, 0.0)

        b_s = tl.dot(b_k, tl.trans(b_q)) * scale_log2
        b_p = exp2(b_s - b_lse_log2[None, :])

        b_dv = tl.dot(b_p.to(b_do.dtype), b_do, b_dv)
        b_dp = tl.dot(b_v, tl.trans(b_do))
        b_ds = b_p * (b_dp.to(tl.float32) - b_delta[None, :])
        b_dk = tl.dot(b_ds.to(b_q.dtype), b_q, b_dk)

    # 3. Tail (0 or 1 iteration): mask `o_q < T`.
    for i in range(q_main_end, T, BQ):
        o_q = i + o_qg // G
        m_q = o_q < T
        p_q = q + (bos + o_q[:, None]) * (HQ * K) + o_g[:, None] * K + o_d[None, :]
        p_do = do + (bos + o_q[:, None]) * (HQ * V) + o_g[:, None] * V + o_v[None, :]
        p_lse = lse + (bos + o_q) * HQ + o_g
        p_delta = delta + (bos + o_q) * HQ + o_g

        b_q = tl.load(p_q, mask=m_q[:, None] & (o_d[None, :] < K), other=0.0)
        b_do = tl.load(p_do, mask=m_q[:, None] & (o_v[None, :] < V), other=0.0)
        b_lse_log2 = tl.load(p_lse, mask=m_q, other=0.0).to(tl.float32) * RCP_LN2
        b_delta = tl.load(p_delta, mask=m_q, other=0.0).to(tl.float32)
        b_delta = tl.where(i_v == 0, b_delta, 0.0)

        b_s = tl.dot(b_k, tl.trans(b_q)) * scale_log2
        b_p = tl.where(m_q[None, :], exp2(b_s - b_lse_log2[None, :]), 0.0)

        b_dv = tl.dot(b_p.to(b_do.dtype), b_do, b_dv)
        b_dp = tl.dot(b_v, tl.trans(b_do))
        b_ds = b_p * (b_dp.to(tl.float32) - b_delta[None, :])
        b_dk = tl.dot(b_ds.to(b_q.dtype), b_q, b_dk)

    b_dk *= scale
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_k)
    tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_v)


def parallel_nsa_compression_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    TK: int,
    block_size: int,
    scale: float,
    cu_seqlens_q: torch.LongTensor | None = None,
    cu_seqlens_k: torch.LongTensor | None = None,
    token_indices_q: torch.LongTensor | None = None,
    block_counts: torch.LongTensor | int | None = None,
):
    B, TQ, HQ, K, V = *q.shape, v.shape[-1]
    H = k.shape[2]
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

    # B200 profiling showed unfused lean compression_fwd (WARP_SPECIALIZE + 128x128 tcgen05) +
    # native tl.topk beats fused compression+bitonic-topk by >5x. Default off ('0'), toggleable via FLA_NSA_FUSED_TOPK=1.
    fused_topk = False
    S = 1
    block_indices = None
    if block_counts is not None and NV == 1 and _env_flag('FLAG_ATTN_NSA_FUSED_TOPK', 'FLA_NSA_FUSED_TOPK', '0') == '1':
        S_raw = block_counts if isinstance(block_counts, int) else int(block_counts.max().item())
        S_pow2 = max(1, triton.next_power_of_2(S_raw))
        if BS >= 2 * S_pow2:
            fused_topk = True
            S = S_pow2
            block_indices = torch.empty(B, TQ, H, S, dtype=torch.int32, device=q.device)

    # On SM100 (B200) for K<=128 & V<=128, widen KV tile BC to 128 (matches NVIDIA SM100 FMHA 128x128);
    # for K=192 (SPLIT_K), keep BC=64 to stay comfortably within SMEM/register budgets.
    if IS_NVIDIA_SM100 and not fused_topk and BK <= 128 and BV <= 128 and BS < 128 and k.shape[1] >= 128:
        BC = 128
    else:
        BC = BS

    is_decode = (cu_seqlens_q is not cu_seqlens_k) or (cu_seqlens_q is None and TQ < TK)
    use_tma = can_use_tma(k, v, max_block_dim=max(BC, 128 if split_k else BK, BV))
    if use_tma:
        ensure_triton_allocator()

    # Blackwell SM100 Dual-Q-Tile Ping-Pong dispatch (ported from NVIDIA SM100 FMHA):
    # 2 x (M_q=64) query tiles per CTA share 1 K/V TMA stream and overlap PV0 MMA with Softmax1.
    # Set FLA_NSA_CMP_PINGPONG=0 to disable for A/B benchmarking.
    bq_pp = min(max(1, 64 // G), BS)
    bq_pp = 1 << (bq_pp.bit_length() - 1)
    use_pingpong = (
        IS_NVIDIA_SM100
        and cu_seqlens_q is None
        and not is_decode
        and not fused_topk
        and use_tma
        and scale > 0
        and G <= 64
        and BK <= 192
        and BV <= 128
        and (bq_pp * G == 64)
        and TQ >= 2 * bq_pp
        and _env_flag('FLAG_ATTN_NSA_CMP_PINGPONG', 'FLA_NSA_CMP_PINGPONG', '1') != '0'
    )
    if use_pingpong:
        NPQ = triton.cdiv(TQ, 2 * bq_pp)
        num_sms = get_multiprocessor_count(q.device.index)
        target_ctas = max(1, num_sms * 4)
        grid_t = min(NPQ, max(1, triton.cdiv(target_ctas, max(1, B * H * NV))))
        o = torch.empty(B, TQ, HQ, V, dtype=v.dtype, device=q.device)
        lse = torch.empty(B, TQ, HQ, dtype=torch.float, device=q.device)
        exp2_mode = select_nsa_exp2_mode(use_tma=use_tma, tile_elems=bq_pp * G * BC)
        parallel_nsa_compression_fwd_pingpong_kernel[(grid_t, NV, B * H)](
            q=q,
            k=k,
            v=v,
            o=o,
            lse=lse,
            scale=scale,
            TQ=TQ,
            TK=TK,
            NPQ=NPQ,
            H=H,
            HQ=HQ,
            G=G,
            K=K,
            V=V,
            BC=BC,
            BS=BS,
            BK=BK,
            BV=BV,
            BQ=bq_pp,
            SPLIT_K=split_k,
            USE_TMA=use_tma,
            EXP2_MODE=exp2_mode,
        )
        if block_counts is not None:
            return o, lse, block_indices
        return o, lse

    BQ = _select_compression_bq(
        G=G, TQ=TQ, BS=BS, BK=BK, BV=BV, is_decode=is_decode, fused_topk=fused_topk,
    )
    exp2_mode = select_nsa_exp2_mode(use_tma=use_tma, tile_elems=BQ * G * BC)
    cond_rescale = SUPPORTS_NSA_COND_RESCALE

    chunk_offsets = prepare_chunk_offsets(cu_seqlens_k, BS) if cu_seqlens_k is not None else None
    if cu_seqlens_q is not None:
        chunk_indices_q = prepare_chunk_indices(cu_seqlens_q, BQ) if BQ > 1 else (
            token_indices_q if token_indices_q is not None else prepare_token_indices(cu_seqlens_q)
        )
        NTQ = len(chunk_indices_q)
    else:
        chunk_indices_q = None
        NTQ = triton.cdiv(TQ, BQ)

    # Cap persistent CTA count to saturate SMs while minimizing TMA descriptor scratch & setup cost.
    if use_tma and NTQ > 0:
        num_sms = get_multiprocessor_count(q.device.index)
        target_ctas = max(1, num_sms * 4)
        grid_t = min(NTQ, max(1, triton.cdiv(target_ctas, max(1, B * H * NV))))
    else:
        grid_t = NTQ

    grid = (grid_t, NV, B * H)
    o = torch.empty(B, TQ, HQ, V, dtype=v.dtype, device=q.device)
    lse = torch.empty(B, TQ, HQ, dtype=torch.float, device=q.device)

    parallel_nsa_compression_fwd_kernel[grid](
        q=q,
        k=k,
        v=v,
        o=o,
        lse=lse,
        block_indices=block_indices,
        scale=scale,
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
        V=V,
        S=S,
        BC=BC,
        BS=BS,
        BK=BK,
        BV=BV,
        BQ=BQ,
        SPLIT_K=split_k,
        USE_TMA=use_tma,
        COND_RESCALE=cond_rescale,
        EXP2_MODE=exp2_mode,
    )
    if block_counts is not None:
        return o, lse, block_indices
    return o, lse


def parallel_nsa_compression_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    block_size: int = 64,
    scale: float = None,
    cu_seqlens: torch.LongTensor | None = None,
    token_indices: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
):
    B, T, HQ, K, V = *q.shape, v.shape[-1]
    TC = k.shape[1]
    H = k.shape[2]
    G = HQ // H
    BC = BS = block_size
    BK = max(triton.next_power_of_2(K), 16)
    BV = min(128, max(triton.next_power_of_2(v.shape[-1]), 16))
    NV = triton.cdiv(V, BV)
    T_BUCKET = 0 if T < 8192 else 1 if T < 32768 else 2
    LAYOUT = int(cu_seqlens is not None)
    if cu_seqlens is not None:
        chunk_offsets = prepare_chunk_offsets(cu_seqlens, BS)
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(chunk_offsets, BC)
        NC = len(chunk_indices)
    else:
        chunk_indices, chunk_offsets = None, None
        NC = triton.cdiv(triton.cdiv(T, BS), BC)

    delta = parallel_attn_bwd_preprocess(o, do)

    BQ_dq = _select_compression_bq(G=G, TQ=T, BS=BS, BK=BK, BV=BV, is_decode=False)
    use_tma = can_use_tma(k, v, max_block_dim=max(BC, BK, BV))
    if use_tma:
        ensure_triton_allocator()
    if cu_seqlens is not None:
        chunk_indices_q = prepare_chunk_indices(cu_seqlens, BQ_dq) if BQ_dq > 1 else (
            token_indices if token_indices is not None else prepare_token_indices(cu_seqlens)
        )
        NTQ = len(chunk_indices_q)
    else:
        chunk_indices_q = None
        NTQ = triton.cdiv(T, BQ_dq)

    dq = torch.empty(NV, *q.shape, dtype=q.dtype if NV == 1 else torch.float, device=q.device)
    grid = (NTQ, NV, B * H)
    parallel_nsa_compression_bwd_kernel_dq[grid](
        q=q,
        k=k,
        v=v,
        lse=lse,
        delta=delta,
        do=do,
        dq=dq,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices_q=chunk_indices_q,
        chunk_offsets=chunk_offsets,
        T=T,
        B=B,
        H=H,
        HQ=HQ,
        G=G,
        K=K,
        V=V,
        BC=BC,
        BS=BS,
        BK=BK,
        BV=BV,
        BQ=BQ_dq,
        USE_TMA=use_tma,
    )
    dq = dq.squeeze(0) if NV == 1 else dq.sum(0)

    dk = torch.empty(NV, *k.shape, dtype=k.dtype if NV == 1 else torch.float, device=q.device)
    dv = torch.empty(v.shape, dtype=v.dtype, device=q.device)

    grid = (NV * NC, B * H)
    parallel_nsa_compression_bwd_kernel_dkv[grid](
        q=q,
        k=k,
        v=v,
        lse=lse,
        delta=delta,
        do=do,
        dk=dk,
        dv=dv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        TC=TC,
        B=B,
        H=H,
        HQ=HQ,
        G=G,
        K=K,
        V=V,
        BC=BC,
        BS=BS,
        BK=BK,
        BV=BV,
        T_BUCKET=T_BUCKET,
        LAYOUT=LAYOUT,
    )
    dk = dk.squeeze(0) if NV == 1 else dk.sum(0)
    return dq, dk, dv


class ParallelNSACompressionFunction(torch.autograd.Function):

    @staticmethod
    @contiguous
    @autocast_custom_fwd
    def forward(
        ctx,
        q,
        k,
        v,
        TK,
        block_size,
        scale,
        cu_seqlens,
        block_counts=None,
    ):
        ensure_triton_allocator()
        ctx.dtype = q.dtype

        if cu_seqlens is not None:
            if isinstance(cu_seqlens, tuple):
                cu_seqlens_q, cu_seqlens_k = cu_seqlens
            else:
                cu_seqlens_q = cu_seqlens_k = cu_seqlens
            token_indices_q = prepare_token_indices(cu_seqlens_q)
        else:
            cu_seqlens_q = cu_seqlens_k = token_indices_q = None

        res = parallel_nsa_compression_fwd(
            q=q,
            k=k,
            v=v,
            TK=TK,
            block_size=block_size,
            scale=scale,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            token_indices_q=token_indices_q,
            block_counts=block_counts,
        )
        if block_counts is not None:
            o, lse, block_indices = res
        else:
            o, lse = res
            block_indices = None

        ctx.save_for_backward(q, k, v, o, lse)
        ctx.cu_seqlens = cu_seqlens_q
        ctx.token_indices = token_indices_q
        ctx.block_size = block_size
        ctx.scale = scale
        ctx.tq_ne_tk = isinstance(cu_seqlens, tuple)
        ctx.has_block_counts = block_counts is not None
        if block_counts is not None:
            if block_indices is not None:
                ctx.mark_non_differentiable(block_indices)
            return o.to(q.dtype), lse, block_indices
        return o.to(q.dtype), lse

    @staticmethod
    @contiguous
    @autocast_custom_bwd
    def backward(ctx, do, *args):
        ensure_triton_allocator()
        if ctx.tq_ne_tk:
            raise NotImplementedError(
                "Backward is not supported when `cu_seqlens` differs for queries and keys (cached inference). "
                "Run the forward under `torch.no_grad()`."
            )
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv = parallel_nsa_compression_bwd(
            q=q,
            k=k,
            v=v,
            o=o,
            lse=lse,
            do=do,
            block_size=ctx.block_size,
            scale=ctx.scale,
            cu_seqlens=ctx.cu_seqlens,
            token_indices=ctx.token_indices,
        )
        return dq.to(q), dk.to(k), dv.to(v), None, None, None, None, None


def parallel_nsa_compression(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_size: int = 64,
    scale: float = None,
    cu_seqlens: torch.LongTensor | tuple[torch.LongTensor, torch.LongTensor] | None = None,
    *,
    TK: int | None = None,
    block_counts: torch.LongTensor | int | None = None,
):
    if TK is None:
        TK = q.shape[1]
    HQ, H = q.shape[2], k.shape[2]
    if H == 0 or HQ % H != 0:
        raise ValueError(f"The number of query heads ({HQ}) must be divisible by the number of key/value heads ({H}).")
    G = HQ // H
    if G & (G - 1):
        raise ValueError("Compression group size must be a power of two.")
    if scale is None:
        scale = k.shape[-1] ** -0.5
    return ParallelNSACompressionFunction.apply(
        q,
        k,
        v,
        TK,
        block_size,
        scale,
        cu_seqlens,
        block_counts,
    )
