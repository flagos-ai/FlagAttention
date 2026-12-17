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

from .ops import parallel_attn_bwd_preprocess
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
    validate_compressed_layout,
)
from flag_attn.nsa.index import prepare_chunk_indices, prepare_chunk_offsets, prepare_token_indices
from ._compat import exp2, log2, make_tensor_descriptor, unflatten_program_id
from ._compat import (
    IS_NVIDIA_BLACKWELL,
    IS_NVIDIA_SM100,
    TRITON_ABOVE_3_8_0,
    autocast_custom_bwd,
    autocast_custom_fwd,
    autotune_cache_kwargs,
    check_shared_mem,
    contiguous,
    get_multiprocessor_count,
    maxnreg_kwargs,
)

try:
    from .compression_gluon import can_use_compression_gluon, compression_gluon_fwd
except ImportError:
    # Older Triton releases lack Gluon or its Blackwell bindings.
    def can_use_compression_gluon(*args, **kwargs):
        return False

    def compression_gluon_fwd(*args, **kwargs):
        raise ImportError("Gluon compression requires Triton with Blackwell support")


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
        # SM100 profiling favors M=128 for BK<=128. K=192 still favors M=64
        # after late-V staging: BQ=8 increases register pressure and remains slower.
        target_m = 128 if (IS_NVIDIA_SM100 and BK <= 128 and BV <= 128) else 64
    bq = max(1, target_m // G)
    bq = min(bq, 8, BS, triton.next_power_of_2(TQ))
    return max(triton.cdiv(16, G), 1 << (bq.bit_length() - 1))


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


def _prune_warp_spec_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    use_tma = args.get("USE_TMA", False)
    fused_topk = args.get("FUSED_TOPK", False)
    m_tile = args.get("BQ", 1) * args.get("G", 16)
    kept = []
    for c in configs:
        if c.kwargs.get("WARP_SPECIALIZE", False) and (not use_tma or fused_topk or m_tile < 64):
            # SM100 NVWS warp_specialize requires tcgen05 consumers (M = BQ*G >= 64);
            # decode tiles (BQ=1, G=16 -> M=16) crash NVWSInsertAref otherwise.
            continue
        if fused_topk and c.num_stages > 2:
            continue
        kept.append(c)
    simt_configs = _prune_non_tensor_core_configs(kept, args)
    return kept if simt_configs is None else simt_configs


def _prune_compression_fwd_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    if (
        IS_NVIDIA_SM100
        and args.get("G") == 16
        and args.get("K") in (128, 192)
        and args.get("V") == 128
        and args.get("BV") == 128
        and args.get("BS") == 64
        and args.get("TQ", 0) >= (32768 if args.get("K") == 128 else 8192)
        and args["q"].shape[0] * args.get("H", 0) * args.get("TQ", 0) >= (131072 if args.get("K") == 128 else 32768)
        and args.get("BQ") == (8 if args.get("K") == 128 else 4)
        and args.get("T_BUCKET", 0) > 0
        and args.get("USE_TMA", False)
        and not args.get("IS_VARLEN", False)
        and not args.get("FUSED_TOPK", False)
        and not args.get("USE_QO_TMA", False)
    ):
        # GPU 0 sweeps favor four warps and two stages; two warps spill heavily.
        configs = [
            c for c in configs if c.num_warps == 4 and c.num_stages == 2 and not c.kwargs.get("WARP_SPECIALIZE", False)
        ]
    return _prune_warp_spec_configs(configs, nargs, **kwargs)


def _build_fwd_dq_configs():
    warps = nsa_num_warps((2, 4, 8) if IS_NVIDIA_BLACKWELL else (1, 2, 4))
    stages = [2, 3, 4] if IS_NVIDIA_BLACKWELL else [2, 3]
    configs = [
        triton.Config({"WARP_SPECIALIZE": False}, num_warps=w, num_stages=s, **regs)
        for w in warps
        for s in stages
        for regs in ({}, maxnreg_kwargs)
    ]
    if SUPPORTS_NSA_WARP_SPEC and os.environ.get("FLAG_ATTN_NSA_CMP_WARP_SPEC", "0") == "1":
        ws_warps = [w for w in warps if w >= 4]
        configs += [
            triton.Config({"WARP_SPECIALIZE": True}, num_warps=w, num_stages=s) for w in ws_warps for s in [2, 3, 4]
        ]
    return configs


def _build_pingpong_configs():
    warps = nsa_num_warps((4, 8) if IS_NVIDIA_BLACKWELL else (4,))
    stages = [2, 3]
    configs = [
        triton.Config({"WARP_SPECIALIZE": False}, num_warps=w, num_stages=s, **regs)
        for w in warps
        for s in stages
        for regs in ({}, maxnreg_kwargs)
    ]
    if SUPPORTS_NSA_WARP_SPEC:
        configs += [triton.Config({"WARP_SPECIALIZE": True}, num_warps=w, num_stages=s) for w in warps for s in stages]
    return configs


def _prune_pingpong_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    use_tma = args.get("USE_TMA", False)
    m_tile = args.get("BQ", 1) * args.get("G", 16)
    kept = [c for c in configs if not c.kwargs.get("WARP_SPECIALIZE", False) or (use_tma and m_tile >= 64)]
    simt_configs = _prune_non_tensor_core_configs(kept, args)
    return kept if simt_configs is None else simt_configs


@triton.jit
def _compression_fwd_softmax_prepare(
    b_s_raw,
    b_o,
    b_m,
    b_acc,
    b_m_s,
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
            b_m = m_new
            b_mp_s = b_m_s
            b_m_s = b_m * scale_log2
            b_r = exp2(b_mp_s - b_m_s)
            b_acc = b_acc * b_r
            b_o = b_o * b_r[:, None]
        b_p = nsa_exp2(b_s_raw * scale_log2 - b_m_s[:, None], EXP2_MODE)
        b_acc = b_acc + tl.sum(b_p, 1)
    else:
        b_mp_s = b_m_s
        b_m = m_new
        b_m_s = b_m * scale_log2
        b_r = exp2(b_mp_s - b_m_s)
        b_p = nsa_exp2(b_s_raw * scale_log2 - b_m_s[:, None], EXP2_MODE)
        b_acc = b_acc * b_r + tl.sum(b_p, 1)
        b_o = b_o * b_r[:, None]
    return b_p, b_o, b_m, b_acc, b_m_s


@triton.autotune(
    configs=_build_pingpong_configs(),
    key=["BC", "BS", "BK", "BV", "G", "BQ", "SPLIT_K", "USE_TMA", "EXP2_MODE"],
    prune_configs_by={"early_config_prune": _prune_pingpong_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["TQ", "TK", "NPQ"])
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
        b_m0 = tl.full([BQ * G], float("-inf"), dtype=tl.float32)
        b_acc0 = tl.zeros([BQ * G], dtype=tl.float32)

        b_o1 = tl.zeros([BQ * G, BV], dtype=tl.float32)
        b_m1 = tl.full([BQ * G], float("-inf"), dtype=tl.float32)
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
                        b_k2 = tl.load(
                            k_base + o_c64[:, None] * (H * K) + o_d2[None, :], mask=(o_d2[None, :] < K), other=0.0
                        )
                        b_s0 = tl.dot(b_q0_1, tl.trans(b_k1))
                        b_s0 = tl.dot(b_q0_2, tl.trans(b_k2), b_s0)
                        b_s1 = tl.dot(b_q1_1, tl.trans(b_k1))
                        b_s1 = tl.dot(b_q1_2, tl.trans(b_k2), b_s1)
                    else:
                        b_k = tl.load(
                            k_base + o_c64[:, None] * (H * K) + o_d[None, :], mask=(o_d[None, :] < K), other=0.0
                        )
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
                b_v = tl.load(
                    v_base + o_c64[:, None] * (H * V) + o_v[None, :],
                    mask=m_c_load[:, None] & (o_v[None, :] < V),
                    other=0.0,
                )
                if SPLIT_K:
                    b_k1 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d1[None, :], mask=m_c_load[:, None], other=0.0)
                    b_k2 = tl.load(
                        k_base + o_c64[:, None] * (H * K) + o_d2[None, :],
                        mask=m_c_load[:, None] & (o_d2[None, :] < K),
                        other=0.0,
                    )
                    b_s0 = tl.dot(b_q0_1, tl.trans(b_k1))
                    b_s0 = tl.dot(b_q0_2, tl.trans(b_k2), b_s0)
                    b_s1 = tl.dot(b_q1_1, tl.trans(b_k1))
                    b_s1 = tl.dot(b_q1_2, tl.trans(b_k2), b_s1)
                else:
                    b_k = tl.load(
                        k_base + o_c64[:, None] * (H * K) + o_d[None, :],
                        mask=m_c_load[:, None] & (o_d[None, :] < K),
                        other=0.0,
                    )
                    b_s0 = tl.dot(b_q0, tl.trans(b_k))
                    b_s1 = tl.dot(b_q1, tl.trans(b_k))

            b_s0 = tl.where(o_c[None, :] < nc_r0[:, None], b_s0, float("-inf"))
            b_m0, b_mp0 = tl.maximum(b_m0, tl.max(b_s0, 1)), b_m0
            b_mw0_s = tl.where(b_m0 == float("-inf"), 0.0, b_m0 * scale_log2)
            b_mp0_s = tl.where(b_mp0 == float("-inf"), float("-inf"), b_mp0 * scale_log2)
            b_r0 = exp2(b_mp0_s - b_mw0_s)
            b_p0 = nsa_exp2(b_s0 * scale_log2 - b_mw0_s[:, None], EXP2_MODE)
            b_acc0 = b_acc0 * b_r0 + tl.sum(b_p0, 1)
            b_o0 = b_o0 * b_r0[:, None]
            b_o0 = tl.dot(b_p0.to(b_v.dtype), b_v, b_o0)

            b_s1 = tl.where(o_c[None, :] < nc_r1[:, None], b_s1, float("-inf"))
            b_m1, b_mp1 = tl.maximum(b_m1, tl.max(b_s1, 1)), b_m1
            b_mw1_s = tl.where(b_m1 == float("-inf"), 0.0, b_m1 * scale_log2)
            b_mp1_s = tl.where(b_mp1 == float("-inf"), float("-inf"), b_mp1 * scale_log2)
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


@triton.jit
def _compression_fwd_masked_step(
    i_c,
    b_m_s,
    b_acc,
    b_o,
    query,
    kv,
    descs,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BC: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_TMA: tl.constexpr,
    LATE_V: tl.constexpr,
    EXP2_MODE: tl.constexpr,
):
    b_q, b_q2, nc_r, scale_log2 = query
    k_base, v_base, TC_seq, o_d, o_d2, o_v = kv
    k_desc, k_desc2, v_desc, boc_tma, i_v_off = descs
    o_c = i_c + tl.arange(0, BC)
    if USE_TMA:
        if SPLIT_K:
            b_k1 = k_desc.load([boc_tma + i_c, 0])
            b_k2 = k_desc2.load([boc_tma + i_c, 128])
            if not LATE_V:
                b_v = v_desc.load([boc_tma + i_c, i_v_off])
            b_s = tl.dot(b_q, tl.trans(b_k1))
            b_s = tl.dot(b_q2, tl.trans(b_k2), b_s)
        else:
            b_k = k_desc.load([boc_tma + i_c, 0])
            if not LATE_V:
                b_v = v_desc.load([boc_tma + i_c, i_v_off])
            b_s = tl.dot(b_q, tl.trans(b_k))
    else:
        m_c_load = o_c < TC_seq
        o_c64 = o_c.to(tl.int64)
        b_v = tl.load(
            v_base + o_c64[:, None] * (H * V) + o_v[None, :],
            mask=m_c_load[:, None] & (o_v[None, :] < V),
            other=0.0,
        )
        if SPLIT_K:
            b_k1 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d[None, :], mask=m_c_load[:, None], other=0.0)
            b_k2 = tl.load(
                k_base + o_c64[:, None] * (H * K) + o_d2[None, :],
                mask=m_c_load[:, None] & (o_d2[None, :] < K),
                other=0.0,
            )
            b_s = tl.dot(b_q, tl.trans(b_k1))
            b_s = tl.dot(b_q2, tl.trans(b_k2), b_s)
        else:
            b_k = tl.load(
                k_base + o_c64[:, None] * (H * K) + o_d[None, :],
                mask=m_c_load[:, None] & (o_d[None, :] < K),
                other=0.0,
            )
            b_s = tl.dot(b_q, tl.trans(b_k))

    b_s = b_s * scale_log2
    b_s = tl.where(o_c[None, :] < nc_r[:, None], b_s, float("-inf"))

    b_mp_s = b_m_s
    b_m_s = tl.maximum(b_m_s, tl.max(b_s, 1))
    b_mw_s = tl.where(b_m_s == float("-inf"), 0.0, b_m_s)
    b_r = exp2(b_mp_s - b_mw_s)
    b_p = nsa_exp2(b_s - b_mw_s[:, None], EXP2_MODE)
    b_acc = b_acc * b_r + tl.sum(b_p, 1)
    b_o = b_o * b_r[:, None]
    if USE_TMA and LATE_V:
        b_v = v_desc.load([boc_tma + i_c, i_v_off])
    b_o = tl.dot(b_p.to(b_v.dtype), b_v, b_o)
    return b_m_s, b_acc, b_o


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens_q"] is not None,
        "FUSED_TOPK": lambda args: args["block_indices"] is not None,
    }
)
@triton.autotune(
    configs=_build_fwd_dq_configs(),
    key=[
        "BC",
        "BS",
        "BK",
        "BV",
        "G",
        "BQ",
        "S",
        "SPLIT_K",
        "USE_TMA",
        "FUSED_TOPK",
        "COND_RESCALE",
        "EXP2_MODE",
        "T_BUCKET",
        "DIRECT_GRID",
        "USE_QO_TMA",
        "UNIFIED_LOOP",
        "LATE_V",
    ],
    prune_configs_by={"early_config_prune": _prune_compression_fwd_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["TQ", "TK", "TC_TOTAL", "NTQ"])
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
    T_BUCKET: tl.constexpr,
    DIRECT_GRID: tl.constexpr,
    USE_QO_TMA: tl.constexpr,
    UNIFIED_LOOP: tl.constexpr,
    LATE_V: tl.constexpr,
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
        o_d = tl.arange(0, 128)
        o_d2 = 128 + tl.arange(0, 64)
    else:
        o_d = tl.arange(0, BK)
    o_v = (i_v * BV).to(tl.int32) + tl.arange(0, BV)
    i_v_off = (i_v * BV).to(tl.int32)

    if USE_QO_TMA:
        tq_all = (TQ * tl.num_programs(2) // H).to(tl.int32)
        qd = make_tensor_descriptor(q + i_h * G * K, [tq_all, G, K], [HQ * K, K, 1], [BQ, G, 128 if SPLIT_K else BK])
        if SPLIT_K:
            qd2 = make_tensor_descriptor(q + i_h * G * K, [tq_all, G, K], [HQ * K, K, 1], [BQ, G, 64])
        od = make_tensor_descriptor(o + i_h * G * V, [tq_all, G, V], [HQ * V, V, 1], [BQ, G, BV])

    # Hoist TMA descriptors outside the persistent loop so each CTA builds tensormaps once.
    if IS_VARLEN:
        k_base_global = k + i_h * K
        v_base_global = v + i_h * V
        if USE_TMA:
            TC_all = TC_TOTAL.to(tl.int32)
            if SPLIT_K:
                k_desc = make_tensor_descriptor(
                    base=k_base_global, shape=[TC_all, K], strides=[H * K, 1], block_shape=[BC, 128]
                )
                k_desc2 = make_tensor_descriptor(
                    base=k_base_global, shape=[TC_all, K], strides=[H * K, 1], block_shape=[BC, 64]
                )
            else:
                k_desc = make_tensor_descriptor(
                    base=k_base_global, shape=[TC_all, K], strides=[H * K, 1], block_shape=[BC, BK]
                )
            v_desc = make_tensor_descriptor(
                base=v_base_global, shape=[TC_all, V], strides=[H * V, 1], block_shape=[BC, BV]
            )
    else:
        TQ_seq = TQ.to(tl.int32)
        TK_seq = TK.to(tl.int32)
        TC_seq = TC_TOTAL.to(tl.int32)
        bos_q = i_b * TQ_seq.to(tl.int64)
        boc = i_b * TC_seq.to(tl.int64)
        k_base_seq = k + (boc * H + i_h) * K
        v_base_seq = v + (boc * H + i_h) * V
        if USE_TMA:
            if SPLIT_K:
                k_desc = make_tensor_descriptor(
                    base=k_base_seq, shape=[TC_seq, K], strides=[H * K, 1], block_shape=[BC, 128]
                )
                k_desc2 = make_tensor_descriptor(
                    base=k_base_seq, shape=[TC_seq, K], strides=[H * K, 1], block_shape=[BC, 64]
                )
            else:
                k_desc = make_tensor_descriptor(
                    base=k_base_seq, shape=[TC_seq, K], strides=[H * K, 1], block_shape=[BC, BK]
                )
            v_desc = make_tensor_descriptor(
                base=v_base_seq, shape=[TC_seq, V], strides=[H * V, 1], block_shape=[BC, BV]
            )

    # FlashAttention-4 LPT (Longest-Processing-Time-First) strided persistent loop:
    # schedule the heaviest causal tiles (largest i_tb) first while keeping a strictly positive scf.for step.
    NTQ64 = NTQ.to(tl.int64)
    for i_step in range(1 if DIRECT_GRID else tl.cdiv(NTQ64 - pid_t, num_pid_t)):
        i_iter = pid_t + i_step * num_pid_t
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
        if USE_QO_TMA:
            b_q = qd.load([(bos_q + t_first).to(tl.int32), 0, 0]).reshape([BQ * G, 128 if SPLIT_K else BK])
            if SPLIT_K:
                b_q2 = qd2.load([(bos_q + t_first).to(tl.int32), 0, 128]).reshape([BQ * G, 64])
        else:
            if SPLIT_K:
                b_q = tl.load(q_row_base + o_d[None, :], mask=m_row[:, None], other=0.0)
                b_q2 = tl.load(q_row_base + o_d2[None, :], mask=m_row[:, None] & (o_d2[None, :] < K), other=0.0)
            else:
                b_q = tl.load(q_row_base + o_d[None, :], mask=m_row[:, None] & (o_d[None, :] < K), other=0.0)

        m_o = m_row[:, None] & (o_v[None, :] < V)
        p_o = o + (bos_q + o_q[:, None].to(tl.int64)) * (HQ * V) + o_g[:, None].to(tl.int64) * V + o_v[None, :]
        p_lse = lse + (bos_q + o_q.to(tl.int64)) * HQ + o_g.to(tl.int64)

        # Number of complete compression blocks visible to each query row in the tile.
        nc_r = tl.minimum(tl.where(m_row, (o_q + Q_OFFSET + 1) // BS, 0), TC_seq)
        NC_min = tl.minimum((t_first + Q_OFFSET + 1) // BS, TC_seq)
        NC_max = tl.minimum((t_last + Q_OFFSET + 1) // BS, TC_seq)
        nc_full_end = (NC_min // BC) * BC

        b_o = tl.zeros([BQ * G, BV], dtype=tl.float32)
        b_m = tl.full([BQ * G], float("-inf"), dtype=tl.float32)
        b_m_s = tl.full([BQ * G], float("-inf"), dtype=tl.float32)
        b_acc = tl.zeros([BQ * G], dtype=tl.float32)

        # 1. Full-visibility main loop: zero causal/bounds mask, TMA + SM100 warp specialization.
        # Keep WARP_SPECIALIZE branchless (COND_RESCALE=False) to avoid SM100 TMEM+if hoisting hazards.
        if not WARP_SPECIALIZE and not UNIFIED_LOOP:
            for i_c in range(0, nc_full_end, BC):
                if USE_TMA:
                    if SPLIT_K:
                        b_k1 = k_desc.load([boc_tma + i_c, 0])
                        b_k2 = k_desc2.load([boc_tma + i_c, 128])
                        if not LATE_V:
                            b_v = v_desc.load([boc_tma + i_c, i_v_off])
                        b_s = tl.dot(b_q, tl.trans(b_k1))
                        b_s = tl.dot(b_q2, tl.trans(b_k2), b_s)
                    else:
                        b_k = k_desc.load([boc_tma + i_c, 0])
                        if not LATE_V:
                            b_v = v_desc.load([boc_tma + i_c, i_v_off])
                        b_s = tl.dot(b_q, tl.trans(b_k))
                else:
                    o_c = i_c + tl.arange(0, BC)
                    o_c64 = o_c.to(tl.int64)
                    b_v = tl.load(v_base + o_c64[:, None] * (H * V) + o_v[None, :], mask=(o_v[None, :] < V), other=0.0)
                    if SPLIT_K:
                        b_k1 = tl.load(k_base + o_c64[:, None] * (H * K) + o_d[None, :])
                        b_k2 = tl.load(
                            k_base + o_c64[:, None] * (H * K) + o_d2[None, :], mask=(o_d2[None, :] < K), other=0.0
                        )
                        b_s = tl.dot(b_q, tl.trans(b_k1))
                        b_s = tl.dot(b_q2, tl.trans(b_k2), b_s)
                    else:
                        b_k = tl.load(
                            k_base + o_c64[:, None] * (H * K) + o_d[None, :], mask=(o_d[None, :] < K), other=0.0
                        )
                        b_s = tl.dot(b_q, tl.trans(b_k))
                b_p, b_o, b_m, b_acc, b_m_s = _compression_fwd_softmax_prepare(
                    b_s, b_o, b_m, b_acc, b_m_s, scale_log2, COND_RESCALE, EXP2_MODE
                )
                # Stage V after QK and softmax, once the K tiles are no longer live.
                if USE_TMA and LATE_V:
                    b_v = v_desc.load([boc_tma + i_c, i_v_off])
                b_o = tl.dot(b_p.to(b_v.dtype), b_v, b_o)

        # Masked loop: one boundary tile after the full loop, or all tiles when unified.
        query = (b_q, b_q2 if SPLIT_K else None, nc_r, scale_log2)
        kv = (k_base, v_base, TC_seq, o_d, o_d2 if SPLIT_K else None, o_v)
        descs = (
            k_desc if USE_TMA else None,
            k_desc2 if USE_TMA and SPLIT_K else None,
            v_desc if USE_TMA else None,
            boc_tma,
            i_v_off,
        )
        if WARP_SPECIALIZE:
            for i_c in tl.range(0, NC_max, BC, warp_specialize=True):
                b_m_s, b_acc, b_o = _compression_fwd_masked_step(
                    i_c, b_m_s, b_acc, b_o, query, kv, descs, H, K, V, BC, SPLIT_K, USE_TMA, LATE_V, EXP2_MODE
                )
        else:
            for i_c in range(0 if UNIFIED_LOOP else nc_full_end, NC_max, BC):
                b_m_s, b_acc, b_o = _compression_fwd_masked_step(
                    i_c, b_m_s, b_acc, b_o, query, kv, descs, H, K, V, BC, SPLIT_K, USE_TMA, LATE_V, EXP2_MODE
                )

        has_valid = nc_r > 0
        b_acc_safe = tl.where(has_valid, b_acc, 1.0)
        b_o = tl.where(has_valid[:, None], b_o / b_acc_safe[:, None], 0.0)
        b_lse_log2 = tl.where(has_valid, b_m_s + log2(b_acc_safe), 0.0)

        if USE_QO_TMA and t_first + BQ <= TQ_seq:
            od.store([(bos_q + t_first).to(tl.int32), 0, i_v_off], b_o.to(o.dtype.element_ty).reshape([BQ, G, BV]))
        else:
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
                    if i_c < TC_seq:
                        if SPLIT_K:
                            b_k1 = k_desc.load([boc_tma + i_c, 0])
                            b_k2 = k_desc2.load([boc_tma + i_c, 128])
                            b_s2 = tl.dot(b_q, tl.trans(b_k1))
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
                            k_base + o_c64[:, None] * (H * K) + o_d[None, :], mask=m_c_load[:, None], other=0.0
                        )
                        b_k2 = tl.load(
                            k_base + o_c64[:, None] * (H * K) + o_d2[None, :],
                            mask=m_c_load[:, None] & (o_d2[None, :] < K),
                            other=0.0,
                        )
                        b_s2 = tl.dot(b_q, tl.trans(b_k1))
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
    configs = [
        triton.Config({"WARP_SPECIALIZE": False}, num_warps=w, num_stages=s, **regs)
        for w in warps
        for s in stages
        for regs in ({}, maxnreg_kwargs)
    ]
    if SUPPORTS_NSA_WARP_SPEC and os.environ.get("FLAG_ATTN_NSA_CMP_WARP_SPEC", "0") == "1":
        configs += [triton.Config({"WARP_SPECIALIZE": True}, num_warps=4, num_stages=st) for st in stages]
    return configs


@triton.jit
def _compression_bwd_dq_step(
    i_c,
    b_dq,
    b_dq2,
    query,
    kv,
    descs,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_TMA: tl.constexpr,
):
    b_q, b_q2, b_do, b_lse, b_delta, nc_r, scale_log2 = query
    k_base, v_base, TC, o_d, o_d2, o_v = kv
    kd, kd2, vd, i_v = descs
    o_c = i_c + tl.arange(0, BC)
    if USE_TMA:
        b_k = kd.load([i_c, 0])
        b_v = vd.load([i_c, (i_v * BV).to(tl.int32)])
        if SPLIT_K:
            b_k2 = kd2.load([i_c, 128])
    else:
        b_k = tl.load(k_base + o_c[:, None] * H * K + o_d[None, :], (o_c[:, None] < TC) & (o_d[None, :] < K), 0)
        b_v = tl.load(v_base + o_c[:, None] * H * V + o_v[None, :], (o_c[:, None] < TC) & (o_v[None, :] < V), 0)
        if SPLIT_K:
            b_k2 = tl.load(k_base + o_c[:, None] * H * K + o_d2[None, :], (o_c[:, None] < TC) & (o_d2[None, :] < K), 0)
    b_s = tl.dot(b_q, tl.trans(b_k))
    if SPLIT_K:
        b_s = tl.dot(b_q2, tl.trans(b_k2), b_s)
    b_p = tl.where(o_c[None, :] < nc_r[:, None], exp2(b_s * scale_log2 - b_lse[:, None]), 0.0)
    b_dp = tl.dot(b_do, tl.trans(b_v))
    b_ds = (b_p * (b_dp - b_delta[:, None])).to(b_k.dtype)
    b_dq = tl.dot(b_ds, b_k, b_dq)
    if SPLIT_K:
        b_dq2 = tl.dot(b_ds, b_k2, b_dq2)
    return b_dq, b_dq2


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=_build_bwd_dq_configs(),
    key=["BC", "BS", "BK", "BV", "G", "BQ", "USE_TMA", "SPLIT_K", "T_BUCKET", "USE_Q_TMA"],
    prune_configs_by={"early_config_prune": _prune_warp_spec_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T", "TC_TOTAL"])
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
    TC_TOTAL,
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
    SPLIT_K: tl.constexpr,
    T_BUCKET: tl.constexpr,
    USE_Q_TMA: tl.constexpr,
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
        boc = i_b * TC_TOTAL.to(tl.int64)

    if not IS_VARLEN:
        i_tb = tl.cdiv(T, BQ) - 1 - i_tb

    TC = TC_TOTAL.to(tl.int32)
    if IS_VARLEN:
        remaining = tl.maximum(TC_TOTAL.to(tl.int64) - boc, 0)
        TC = tl.minimum(tl.cdiv(T, BS), remaining).to(tl.int32)
    scale_log2 = scale * RCP_LN2

    o_qg = tl.arange(0, BQ * G)
    o_q = (i_tb * BQ).to(tl.int32) + o_qg // G
    o_g = i_h * G + o_qg % G
    if SPLIT_K:
        o_d = tl.arange(0, 128)
        o_d2 = 128 + tl.arange(0, 64)
    else:
        o_d = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_row = o_q < T
    q_row = bos + o_q.to(tl.int64)
    q_base = q + q_row[:, None] * (HQ * K) + o_g[:, None] * K
    dq_base = dq + (i_v * all + q_row[:, None]) * (HQ * K) + o_g[:, None] * K
    if USE_Q_TMA:
        qd = make_tensor_descriptor(
            q + i_h * G * K, [all.to(tl.int32), G, K], [HQ * K, K, 1], [BQ, G, 128 if SPLIT_K else BK]
        )
        b_q = qd.load([(bos + i_tb * BQ).to(tl.int32), 0, 0]).reshape([BQ * G, 128 if SPLIT_K else BK])
    else:
        b_q = tl.load(q_base + o_d[None, :], m_row[:, None] & (o_d[None, :] < K), 0)
    if SPLIT_K:
        if USE_Q_TMA:
            qd2 = make_tensor_descriptor(q + i_h * G * K, [all.to(tl.int32), G, K], [HQ * K, K, 1], [BQ, G, 64])
            b_q2 = qd2.load([(bos + i_tb * BQ).to(tl.int32), 0, 128]).reshape([BQ * G, 64])
        else:
            b_q2 = tl.load(q_base + o_d2[None, :], m_row[:, None] & (o_d2[None, :] < K), 0)
        b_dq2 = tl.zeros([BQ * G, 64], tl.float32)
    if USE_Q_TMA:
        dod = make_tensor_descriptor(do + i_h * G * V, [all.to(tl.int32), G, V], [HQ * V, V, 1], [BQ, G, BV])
        b_do = dod.load([(bos + i_tb * BQ).to(tl.int32), 0, (i_v * BV).to(tl.int32)]).reshape([BQ * G, BV])
    else:
        b_do = tl.load(
            do + q_row[:, None] * (HQ * V) + o_g[:, None] * V + o_v[None, :], m_row[:, None] & (o_v[None, :] < V), 0
        )
    b_lse = tl.load(lse + q_row * HQ + o_g, m_row, 0) * RCP_LN2
    b_delta = tl.load(delta + q_row * HQ + o_g, m_row, 0)
    b_delta = tl.where(i_v == 0, b_delta, 0.0)
    nc_r = tl.minimum(tl.where(m_row, (o_q + 1) // BS, 0), TC)
    nc_max = tl.minimum(tl.minimum(i_tb * BQ + BQ, T).to(tl.int32) // BS, TC)
    k_base = k + (boc * H + i_h) * K
    v_base = v + (boc * H + i_h) * V
    if USE_TMA:
        kd = make_tensor_descriptor(k_base, [TC, K], [H * K, 1], [BC, 128 if SPLIT_K else BK])
        if SPLIT_K:
            kd2 = make_tensor_descriptor(k_base, [TC, K], [H * K, 1], [BC, 64])
        vd = make_tensor_descriptor(v_base, [TC, V], [H * V, 1], [BC, BV])
    b_dq = tl.zeros([BQ * G, 128 if SPLIT_K else BK], tl.float32)
    if not SPLIT_K:
        b_dq2 = tl.full((), 0, tl.float32)  # Loop-carried values cannot be None.
    query = (b_q, b_q2 if SPLIT_K else None, b_do, b_lse, b_delta, nc_r, scale_log2)
    kv = (k_base, v_base, TC, o_d, o_d2 if SPLIT_K else None, o_v)
    descs = (kd if USE_TMA else None, kd2 if USE_TMA and SPLIT_K else None, vd if USE_TMA else None, i_v)
    if WARP_SPECIALIZE:
        for i_c in tl.range(0, nc_max, BC, warp_specialize=True):
            b_dq, b_dq2 = _compression_bwd_dq_step(
                i_c, b_dq, b_dq2, query, kv, descs, H, K, V, BC, BV, SPLIT_K, USE_TMA
            )
    else:
        for i_c in range(0, nc_max, BC):
            b_dq, b_dq2 = _compression_bwd_dq_step(
                i_c, b_dq, b_dq2, query, kv, descs, H, K, V, BC, BV, SPLIT_K, USE_TMA
            )

    tl.store(dq_base + o_d[None, :], (b_dq * scale).to(dq.dtype.element_ty), m_row[:, None] & (o_d[None, :] < K))
    if SPLIT_K:
        tl.store(dq_base + o_d2[None, :], (b_dq2 * scale).to(dq.dtype.element_ty), m_row[:, None] & (o_d2[None, :] < K))


def _prune_compression_dkv_bq(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    G = args.get("G", 1)
    BK = args.get("BK", 0)
    BV = args.get("BV", 0)
    # Round up to the smallest available tile when ceil(16 / G) is not a power of two.
    min_bq = triton.next_power_of_2(max(1, triton.cdiv(16, G)))
    max_n = 256 if (IS_NVIDIA_BLACKWELL and (BK <= 128 or args.get("SPLIT_K", False)) and BV <= 128) else 128
    kept = [
        c
        for c in configs
        if (not c.kwargs.get("WARP_SPECIALIZE", False) or (args.get("USE_TMA", False) and c.kwargs["BQ"] * G >= 64))
        and c.kwargs["BQ"] * G >= 16
        and (
            c.kwargs["BQ"] == min_bq
            or (c.kwargs["BQ"] * G <= max_n and (BK <= 128 or args.get("SPLIT_K", False)) and BV <= 128)
        )
    ]
    if args.get("T", 0) >= 2048 and G >= 16:
        filtered = [c for c in kept if c.num_warps >= 4 and c.kwargs["BQ"] >= 4]
        if filtered:
            kept = filtered
    simt_configs = _prune_non_tensor_core_configs(kept, args)
    return kept if simt_configs is None else simt_configs


def _build_compression_dkv_configs():
    warps = nsa_num_warps((2, 4, 8) if IS_NVIDIA_BLACKWELL else (1, 2, 4))
    stages = [2, 3, 4] if IS_NVIDIA_BLACKWELL else [2, 3]
    bqs = [1, 2, 4, 8, 16]
    configs = [
        triton.Config({"BQ": bq, "WARP_SPECIALIZE": False}, num_warps=w, num_stages=s, **regs)
        for bq in bqs
        for w in warps
        for s in stages
        for regs in ({}, maxnreg_kwargs)
    ]
    # Triton 3.7 dKV specialization failed HoistTMEMAlloc with split loops,
    # and stalled compilation with the unified loop. Keep it off on that release.
    if SUPPORTS_NSA_WARP_SPEC and TRITON_ABOVE_3_8_0:
        configs += [
            triton.Config({"BQ": bq, "WARP_SPECIALIZE": True}, num_warps=4, num_stages=st)
            for bq in bqs
            for st in stages
        ]
    return configs


@triton.jit
def _compression_bwd_dkv_step(
    i,
    b_dk,
    b_dk2,
    b_dv,
    query,
    kv,
    descs,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_TMA: tl.constexpr,
):
    q, do, lse, delta, bos, T, o_qg, o_g, o_d, o_d2, o_v = query
    b_k, b_k2, b_v, o_c_end, scale_log2 = kv
    qd, qd2, dod, i_v = descs
    o_q = i + o_qg // G
    m_q = o_q < T
    if USE_TMA:
        b_q = qd.load([(bos + i).to(tl.int32), 0, 0]).reshape([BQ * G, 128 if SPLIT_K else BK])
        if SPLIT_K:
            b_q2 = qd2.load([(bos + i).to(tl.int32), 0, 128]).reshape([BQ * G, 64])
        b_do = dod.load([(bos + i).to(tl.int32), 0, (i_v * BV).to(tl.int32)]).reshape([BQ * G, BV])
    else:
        p_q = q + (bos + o_q[:, None]) * HQ * K + o_g[:, None] * K
        b_q = tl.load(p_q + o_d[None, :], m_q[:, None] & (o_d[None, :] < K), 0.0)
        if SPLIT_K:
            b_q2 = tl.load(p_q + o_d2[None, :], m_q[:, None] & (o_d2[None, :] < K), 0.0)
        b_do = tl.load(
            do + (bos + o_q[:, None]) * HQ * V + o_g[:, None] * V + o_v[None, :],
            m_q[:, None] & (o_v[None, :] < V),
            0.0,
        )
    b_lse = tl.load(lse + (bos + o_q) * HQ + o_g, m_q, 0.0).to(tl.float32) * RCP_LN2
    b_delta = tl.load(delta + (bos + o_q) * HQ + o_g, m_q, 0.0).to(tl.float32)
    b_delta = tl.where(i_v == 0, b_delta, 0.0)
    b_s = tl.dot(b_k, tl.trans(b_q))
    if SPLIT_K:
        b_s = tl.dot(b_k2, tl.trans(b_q2), b_s)
    b_p = exp2(b_s * scale_log2 - b_lse[None, :])
    b_p = tl.where(m_q[None, :] & (o_q[None, :] >= o_c_end[:, None]), b_p, 0.0)
    b_dv = tl.dot(b_p.to(b_do.dtype), b_do, b_dv)
    b_dp = tl.dot(b_v, tl.trans(b_do))
    b_ds = (b_p * (b_dp - b_delta[None, :])).to(b_q.dtype)
    b_dk = tl.dot(b_ds, b_q, b_dk)
    if SPLIT_K:
        b_dk2 = tl.dot(b_ds, b_q2, b_dk2)
    return b_dk, b_dk2, b_dv


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=_build_compression_dkv_configs(),
    key=["BS", "BK", "BV", "G", "T_BUCKET", "LAYOUT", "SPLIT_K", "Q_CHUNK", "USE_TMA", "ATOMIC"],
    reset_to_zero=["dk", "dv"],
    prune_configs_by={"early_config_prune": _prune_compression_dkv_bq},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T", "TC"])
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
    SPLIT_K: tl.constexpr,
    Q_CHUNK: tl.constexpr,
    NSPLIT_Q: tl.constexpr,
    ATOMIC: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
    USE_TMA: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_sq = tl.program_id(2).to(tl.int64)
    i_out = 0 if ATOMIC else i_sq
    i_v, i_c = unflatten_program_id(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    T, TC = T.to(tl.int64), TC.to(tl.int64)
    all = B * TC
    all_q = (B * T).to(tl.int32)

    if IS_VARLEN:
        i_n, i_c = tl.load(chunk_indices + i_c * 2).to(tl.int64), tl.load(chunk_indices + i_c * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        boc = tl.load(chunk_offsets + i_n).to(tl.int64)
        TC = tl.minimum(tl.cdiv(T, BS), tl.maximum(TC - boc, 0))
    else:
        bos = (i_b * T).to(tl.int64)
        boc = i_b * TC

    scale_log2 = scale * RCP_LN2
    o_c = i_c * BC + tl.arange(0, BC)
    o_d = tl.arange(0, 128 if SPLIT_K else BK)
    if SPLIT_K:
        o_d2 = 128 + tl.arange(0, 64)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = (o_c[:, None] < TC) & (o_d[None, :] < K)
    m_v = (o_c[:, None] < TC) & (o_v[None, :] < V)
    p_k = k + (boc * H + i_h) * K + o_c[:, None] * (H * K) + o_d[None, :]
    p_v = v + (boc * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]
    p_dk = dk + ((i_out * tl.cdiv(V, BV) + i_v) * all * H + boc * H + i_h) * K + o_c[:, None] * (H * K) + o_d[None, :]
    p_dv = dv + (i_out * all * H + boc * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]

    # [BC, BK] / [BC, BV]
    b_k = tl.load(p_k, mask=m_k, other=0.0)
    b_v = tl.load(p_v, mask=m_v, other=0.0)
    b_dk = tl.zeros([BC, 128 if SPLIT_K else BK], dtype=tl.float32)
    if SPLIT_K:
        b_k2 = tl.load(
            k + (boc * H + i_h) * K + o_c[:, None] * H * K + o_d2[None, :],
            mask=(o_c[:, None] < TC) & (o_d2[None, :] < K),
            other=0.0,
        )
        b_dk2 = tl.zeros([BC, 64], tl.float32)
    b_dv = tl.zeros([BC, BV], dtype=tl.float32)

    o_qg = tl.arange(0, BQ * G)
    o_g = i_h * G + o_qg % G
    o_c_end = (o_c + 1) * BS - 1  # earliest query position that can see compressed block o_c

    # Earliest query that can see at least the first block `i_c * BC` in this tile.
    q_start = (i_c * BC + 1) * BS - 1
    # First query from which all BC blocks in this tile are causally visible.
    q_start = tl.maximum(q_start, i_sq * Q_CHUNK)
    T = tl.minimum(T, (i_sq + 1) * Q_CHUNK)
    q_start = tl.minimum(q_start, T)
    if USE_TMA:
        # Use global query extents so varlen sequence starts need not be aligned.
        qd = make_tensor_descriptor(q + i_h * G * K, [all_q, G, K], [HQ * K, K, 1], [BQ, G, 128 if SPLIT_K else BK])
        if SPLIT_K:
            qd2 = make_tensor_descriptor(q + i_h * G * K, [all_q, G, K], [HQ * K, K, 1], [BQ, G, 64])
        dod = make_tensor_descriptor(do + i_h * G * V, [all_q, G, V], [HQ * V, V, 1], [BQ, G, BV])

    # One streaming loop shares staging buffers across diagonal, bulk, and tail.
    if not SPLIT_K:
        b_dk2 = tl.full((), 0, tl.float32)  # Loop-carried values cannot be None.
    query = (q, do, lse, delta, bos, T, o_qg, o_g, o_d, o_d2 if SPLIT_K else None, o_v)
    kv = (b_k, b_k2 if SPLIT_K else None, b_v, o_c_end, scale_log2)
    descs = (qd if USE_TMA else None, qd2 if USE_TMA and SPLIT_K else None, dod if USE_TMA else None, i_v)
    if WARP_SPECIALIZE:
        for i in tl.range(q_start, T, BQ, warp_specialize=True):
            b_dk, b_dk2, b_dv = _compression_bwd_dkv_step(
                i, b_dk, b_dk2, b_dv, query, kv, descs, HQ, G, K, V, BQ, BK, BV, SPLIT_K, USE_TMA
            )
    else:
        for i in range(q_start, T, BQ):
            b_dk, b_dk2, b_dv = _compression_bwd_dkv_step(
                i, b_dk, b_dk2, b_dv, query, kv, descs, HQ, G, K, V, BQ, BK, BV, SPLIT_K, USE_TMA
            )

    b_dk *= scale
    if ATOMIC:
        tl.atomic_add(p_dk, b_dk, mask=m_k, sem="relaxed")
    else:
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_k)
    if SPLIT_K:
        p_dk2 = (
            dk + ((i_out * tl.cdiv(V, BV) + i_v) * all * H + boc * H + i_h) * K + o_c[:, None] * H * K + o_d2[None, :]
        )
        if ATOMIC:
            tl.atomic_add(p_dk2, b_dk2 * scale, (o_c[:, None] < TC) & (o_d2[None, :] < K), sem="relaxed")
        else:
            tl.store(p_dk2, (b_dk2 * scale).to(p_dk2.dtype.element_ty), (o_c[:, None] < TC) & (o_d2[None, :] < K))
    if ATOMIC:
        tl.atomic_add(p_dv, b_dv, mask=m_v, sem="relaxed")
    else:
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_v)


@contiguous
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
    validate_compressed_layout(q, k, TK, block_size, cu_seqlens_q, cu_seqlens_k, v)
    B, TQ, HQ, K, V = *q.shape, v.shape[-1]
    H = k.shape[2]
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

    # B200 profiling showed unfused lean compression_fwd (WARP_SPECIALIZE + 128x128 tcgen05) +
    # native tl.topk beats fused compression+bitonic-topk by >5x. Default off ('0'), toggleable via FLA_NSA_FUSED_TOPK=1.
    fused_topk = False
    S = 1
    block_indices = None
    if block_counts is not None and NV == 1 and _env_flag("FLAG_ATTN_NSA_FUSED_TOPK", "FLA_NSA_FUSED_TOPK", "0") == "1":
        S_raw = block_counts if isinstance(block_counts, int) else int(block_counts.max().item())
        S_pow2 = max(1, triton.next_power_of_2(S_raw))
        if BS >= 2 * S_pow2:
            fused_topk = True
            S = S_pow2
            block_indices = torch.empty(B, TQ, H, S, dtype=torch.int32, device=q.device)

    if can_use_compression_gluon(q, k, v, TK, block_size, scale, cu_seqlens_q, cu_seqlens_k, fused_topk):
        o, lse = compression_gluon_fwd(q, k, v, TK, block_size, scale)
        if block_counts is not None:
            return o, lse, None
        return o, lse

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
        and k.shape[1] == triton.cdiv(TK, BS)
        and not is_decode
        and not fused_topk
        and use_tma
        and scale > 0
        and G <= 64
        and BK <= 192
        and BV <= 128
        and (bq_pp * G == 64)
        and TQ >= 2 * bq_pp
        and _env_flag("FLAG_ATTN_NSA_CMP_PINGPONG", "FLA_NSA_CMP_PINGPONG", "0") != "0"
    )
    if use_pingpong:
        NPQ = triton.cdiv(TQ, 2 * bq_pp)
        num_sms = get_multiprocessor_count(q.device.index)
        target_ctas = max(1, num_sms * int(os.environ.get("FLAG_ATTN_NSA_CMP_GRID", "8") or "4"))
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
        G=G,
        TQ=TQ,
        BS=BS,
        BK=BK,
        BV=BV,
        is_decode=is_decode,
        fused_topk=fused_topk,
    )
    BQ = int(os.environ.get("FLAG_ATTN_NSA_CMP_BQ", BQ))
    if q.dtype == torch.float32:
        BQ = max(triton.cdiv(16, G), min(BQ, max(triton.cdiv(16, G), 32 // G)))
    exp2_mode = select_nsa_exp2_mode(use_tma=use_tma, tile_elems=BQ * G * BC)
    cond_rescale = SUPPORTS_NSA_COND_RESCALE

    chunk_offsets = prepare_chunk_offsets(cu_seqlens_k, BS) if cu_seqlens_k is not None else None
    if cu_seqlens_q is not None:
        chunk_indices_q = (
            prepare_chunk_indices(cu_seqlens_q, BQ)
            if BQ > 1
            else (token_indices_q if token_indices_q is not None else prepare_token_indices(cu_seqlens_q))
        )
        NTQ = len(chunk_indices_q)
    else:
        chunk_indices_q = None
        NTQ = triton.cdiv(TQ, BQ)

    # K=192 benefits from one masked loop and a larger persistent grid on SM100.
    unified_loop = (
        IS_NVIDIA_SM100
        and split_k
        and G == 16
        and V == 128
        and BV == 128
        and BS == 64
        and TQ >= 8192
        and B * H * TQ >= 32768
        and not is_decode
        and cu_seqlens_q is None
        and not fused_topk
        and use_tma
    )
    # The full-tile loop tracks unscaled maxima and requires a positive scale.
    unified_loop = unified_loop or q.dtype == torch.float32 or scale <= 0
    grid_multiplier = os.environ.get("FLAG_ATTN_NSA_CMP_GRID", "16" if unified_loop else "8")
    direct_grid = grid_multiplier == "0"
    # Cap persistent CTA count to saturate SMs while minimizing TMA descriptor scratch & setup cost.
    if use_tma and NTQ > 0 and not direct_grid:
        num_sms = get_multiprocessor_count(q.device.index)
        target_ctas = max(1, num_sms * int(grid_multiplier or "4"))
        grid_t = min(NTQ, max(1, triton.cdiv(target_ctas, max(1, B * H * NV))))
    else:
        grid_t = NTQ

    grid = (grid_t, NV, B * H)
    o = torch.empty(B, TQ, HQ, V, dtype=v.dtype, device=q.device)
    lse = torch.empty(B, TQ, HQ, dtype=torch.float, device=q.device)

    use_qo_tma = can_use_tma(q, o) and os.environ.get("FLAG_ATTN_NSA_CMP_QO_TMA", "0") == "1"
    if use_qo_tma and not use_tma:
        ensure_triton_allocator()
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
        T_BUCKET=0 if TQ <= 2048 else 1 if TQ <= 16384 else 2,
        DIRECT_GRID=direct_grid,
        UNIFIED_LOOP=unified_loop,
        LATE_V=unified_loop
        or (
            IS_NVIDIA_SM100
            and K == 128
            and V == 128
            and G == 16
            and BV == 128
            and BS == 64
            and TQ >= 32768
            and B * H * TQ >= 131072
            and not is_decode
            and cu_seqlens_q is None
            and not fused_topk
            and use_tma
        ),
        USE_QO_TMA=use_qo_tma,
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
    delta: torch.Tensor | None = None,
    need_dq: bool = True,
    need_dkv: bool = True,
):
    validate_compressed_layout(q, k, q.shape[1], block_size, cu_seqlens, cu_seqlens, v)
    B, T, HQ, K, V = *q.shape, v.shape[-1]
    TC = k.shape[1]
    H = k.shape[2]
    G = HQ // H
    BC = BS = block_size
    split_k = 128 < K <= 192
    BK = 192 if split_k else max(triton.next_power_of_2(K), 16)
    BV = min(128, max(triton.next_power_of_2(v.shape[-1]), 16))
    NV = triton.cdiv(V, BV)
    T_BUCKET = 0 if T <= 2048 else 1 if T <= 16384 else 2
    LAYOUT = int(cu_seqlens is not None)
    if cu_seqlens is not None:
        chunk_offsets = prepare_chunk_offsets(cu_seqlens, BS)
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(chunk_offsets, BC)
        NC = len(chunk_indices)
    else:
        chunk_indices, chunk_offsets = None, None
        NC = triton.cdiv(TC, BC)

    if delta is None:
        delta = parallel_attn_bwd_preprocess(o, do)

    dq = None
    if need_dq:
        BQ_dq = _select_compression_bq(G=G, TQ=T, BS=BS, BK=BK, BV=BV, is_decode=False)
        if IS_NVIDIA_SM100 and G == 16 and V <= 128 and T >= 2048:
            BQ_dq = 8 if split_k else 4
        BQ_dq = int(os.environ.get("FLAG_ATTN_NSA_CMP_DQ_BQ", BQ_dq))
        use_tma = can_use_tma(k, v, max_block_dim=max(BC, 128 if split_k else BK, BV))
        use_q_tma = can_use_tma(q, do) and os.environ.get("FLAG_ATTN_NSA_CMP_DQ_Q_TMA", "0") == "1"
        if use_tma or use_q_tma:
            ensure_triton_allocator()
        if cu_seqlens is not None:
            chunk_indices_q = (
                prepare_chunk_indices(cu_seqlens, BQ_dq)
                if BQ_dq > 1
                else (token_indices if token_indices is not None else prepare_token_indices(cu_seqlens))
            )
            NTQ = len(chunk_indices_q)
        else:
            chunk_indices_q = None
            NTQ = triton.cdiv(T, BQ_dq)

        dq = torch.empty(
            q.shape if NV == 1 else (NV, *q.shape), dtype=q.dtype if NV == 1 else torch.float, device=q.device
        )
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
            TC_TOTAL=TC,
            B=B,
            H=H,
            HQ=HQ,
            G=G,
            K=K,
            V=V,
            BC=int(os.environ.get("FLAG_ATTN_NSA_CMP_DQ_BC", BS)),
            BS=BS,
            BK=BK,
            BV=BV,
            BQ=BQ_dq,
            USE_Q_TMA=use_q_tma,
            SPLIT_K=split_k,
            T_BUCKET=T_BUCKET,
            USE_TMA=use_tma,
        )
        dq = dq if NV == 1 else dq.sum(0)

    if not need_dkv:
        return dq, None, None
    if TC == 0:
        return dq, torch.zeros_like(k), torch.zeros_like(v)

    # Short sequences have only a few KV tiles; use more query partitions to fill SMs.
    default_q_chunk = "128" if 4096 <= T <= 8192 else "2048"
    Q_CHUNK = (
        int(_env_flag("FLAG_ATTN_NSA_CMP_Q_CHUNK", "FLA_NSA_CMP_Q_CHUNK", default_q_chunk))
        if cu_seqlens is None and T >= 2048
        else T
    )
    NSPLIT_Q = triton.cdiv(T, Q_CHUNK)
    atomic = NSPLIT_Q > 1 and os.environ.get("FLAG_ATTN_NSA_CMP_ATOMIC", "1") == "1"
    n_out = 1 if atomic else NSPLIT_Q
    dk = torch.empty((n_out, NV, *k.shape), dtype=torch.float if NSPLIT_Q * NV > 1 else k.dtype, device=q.device)
    dv = torch.empty((n_out, *v.shape), dtype=torch.float if NSPLIT_Q > 1 else v.dtype, device=q.device)

    if atomic:
        dk.zero_()
        dv.zero_()
    grid = (NV * NC, B * H, NSPLIT_Q)
    use_dkv_tma = (
        can_use_tma(q, do, max_block_dim=max(128 if split_k else BK, BV))
        and os.environ.get("FLAG_ATTN_NSA_CMP_BWD_Q_TMA", "1") == "1"
    )
    if use_dkv_tma:
        ensure_triton_allocator()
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
        SPLIT_K=split_k,
        Q_CHUNK=Q_CHUNK,
        NSPLIT_Q=NSPLIT_Q,
        ATOMIC=atomic,
        USE_TMA=use_dkv_tma,
    )
    dk = dk.reshape(n_out * NV, *k.shape)
    dk = dk[0].to(k.dtype) if n_out * NV == 1 else dk.sum(0).to(k.dtype)
    dv = dv[0].to(v.dtype) if n_out == 1 else dv.sum(0).to(v.dtype)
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
        ctx.tq_ne_tk = q.shape[1] != TK or (
            cu_seqlens_q is not cu_seqlens_k
            and (cu_seqlens_q is None or cu_seqlens_k is None or not torch.equal(cu_seqlens_q, cu_seqlens_k))
        )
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


@contiguous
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
    # Tensor Core dot operands must share a dtype; casts retain input gradients.
    if k.dtype != q.dtype:
        k = k.to(q.dtype)
    if v.dtype != q.dtype:
        v = v.to(q.dtype)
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
    if not torch.is_grad_enabled() or not any(t.requires_grad for t in (q, k, v)):
        cu_q, cu_k = cu_seqlens if isinstance(cu_seqlens, tuple) else (cu_seqlens, cu_seqlens)
        result = parallel_nsa_compression_fwd(q, k, v, TK, block_size, scale, cu_q, cu_k, block_counts=block_counts)
        return (result[0].to(q.dtype), *result[1:])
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
