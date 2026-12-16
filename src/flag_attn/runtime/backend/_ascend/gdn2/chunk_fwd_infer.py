# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# Licensed under the MIT license (upstream flash-linear-attention).
# Ascend inference kernels for GDN-2.
# It follows the PR915 / FlashKDA-style two-kernel split:
#   K1: intra-chunk scores, finite lower-triangular inverse and WY auxiliaries
#   K2: sequential state recurrence + output projection
#
# Public entry: chunk_gdn2_fwd_infer(...)
#
# Notes:
# - Inference forward only; no autograd backward.
# - C32 assembles 16-token inverses. C64 squares the strictly lower triangular part five times.
# - GDN-2 differs from KDA by using vector erase b[..., K] and vector write
#   w_gate[..., V].  The erase vector is folded into Akk and w_wy; the write
#   vector is folded into u_wy.
#flashKDA的triton实现，改成了GDN-2的版本，主要是把erase gate和write gate都做了融合，减少了内存访问和计算量。
from __future__ import annotations


import torch
import triton
import triton.language as tl
import triton.experimental.tle as tle

from triton import autotune as fla_cache_autotune

from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets
from flag_attn.FLA.utils import exp2
from ..ops.softplus import softplus
from flag_attn.FLA.utils import autotune_cache_kwargs
# Keep the Struct implementation usable with installations without TLE-Raw.
try:
    from triton.experimental.tle.raw import dialect as _raw_dialect
except ImportError:
    _wide = None
else:
    from . import _wide

RCP_LN2 = 1.4426950408889634


# =============================================================================
# K1: fused intra-chunk kernel, parallel over (chunk, batch*head)
# =============================================================================


@triton.jit
def _inverse_diagonal16(block):
    rows = tl.arange(0, 16)
    lower = tl.where(rows[:, None] > rows[None, :], block, 0).to(tl.float16)
    inverse = (rows[:, None] == rows[None, :]).to(tl.float16) - lower
    power = tl.dot(lower, lower, out_dtype=tl.float16)
    inverse += tl.dot(inverse, power, out_dtype=tl.float16)
    power = tl.dot(power, power, out_dtype=tl.float16)
    inverse += tl.dot(inverse, power, out_dtype=tl.float16)
    power = tl.dot(power, power, out_dtype=tl.float16)
    inverse += tl.dot(inverse, power, out_dtype=tl.float16)
    return inverse.to(tl.float32)


@triton.jit
def _inverse_blocks(lower, BT: tl.constexpr):
    # Block forward substitution for (I+lower) @ inverse = I.
    inv = tl.zeros([BT, BT], dtype=tl.float32)
    for row in tl.static_range(BT // 16):
        d = tle.dsa.extract_slice(lower, [row * 16, row * 16], [16, 16], [1, 1])
        diag = _inverse_diagonal16(d)
        inv = tle.dsa.insert_slice(inv, diag, [row * 16, row * 16], [16, 16], [1, 1])
        for col in tl.static_range(row):
            accum = tl.zeros([16, 16], dtype=tl.float32)
            for inner in tl.static_range(col, row):
                a = tle.dsa.extract_slice(lower, [row*16, inner*16], [16,16], [1,1])
                b = tle.dsa.extract_slice(inv, [inner*16, col*16], [16,16], [1,1])
                accum += tl.dot(a, b)
            block = -tl.dot(diag, accum)
            inv = tle.dsa.insert_slice(inv, block, [row*16, col*16], [16,16], [1,1])
    return inv


@triton.jit
def _chunk_score_terms(q, k, erase, gate, BT: tl.constexpr, BK: tl.constexpr):
    scores_q = tl.zeros([BT, BT], dtype=tl.float32)
    scores_k = tl.zeros([BT, BT], dtype=tl.float32)
    for row in tl.static_range(BT // 16):
        for col in tl.static_range(row + 1):
            # A common reference cancels in the product. For a strictly lower
            # tile and nonpositive g, both exponents are nonpositive.
            point = (col + 1) * 16 - 1 if row > col else col * 16
            ref = tl.reshape(tle.dsa.extract_slice(gate, [point,0], [1,BK], [1,1]), [BK])
            gr = tle.dsa.extract_slice(gate, [row*16, 0], [16,BK], [1,1])
            gc = tle.dsa.extract_slice(gate, [col*16, 0], [16,BK], [1,1])
            qr = tle.dsa.extract_slice(q, [row*16, 0], [16,BK], [1,1])
            kr = tle.dsa.extract_slice(k, [row*16, 0], [16,BK], [1,1])
            kc = tle.dsa.extract_slice(k, [col*16, 0], [16,BK], [1,1])
            er = tle.dsa.extract_slice(erase, [row*16, 0], [16,BK], [1,1])
            row_decay = exp2(gr - ref[None, :])
            col_decay = exp2(ref[None, :] - gc)
            right = tl.trans(kc * col_decay)
            blk_q = tl.dot(qr * row_decay, right)
            blk_k = tl.dot(kr * er * row_decay, right)
            scores_q = tle.dsa.insert_slice(scores_q, blk_q, [row*16, col*16], [16,16], [1,1])
            scores_k = tle.dsa.insert_slice(scores_k, blk_k, [row*16, col*16], [16,16], [1,1])
    return scores_q, scores_k


def _value_tile(k, v):
    """Select by the number of whole K and V panels, independent of B/T/H."""
    return 128 if k >= 192 and v >= 256 and v % 128 == 0 else 64


def _prune_intra_configs(configs, named_args, **kwargs):
    bt = kwargs.get("BT", named_args.get("BT"))
    if bt == 16:
        return [c for c in configs if c.kwargs["BV"] <= 32 and c.kwargs["BK"] <= 32]
    k = kwargs.get("K", named_args.get("K"))
    v = kwargs.get("V", named_args.get("V"))
    bk, bv = 64, _value_tile(k, v)
    return [c for c in configs if c.kwargs == {"BK": bk, "BV": bv}
            and c.num_warps == 2 and c.num_stages == 2]


def _prune_state_configs(configs, named_args, **kwargs):
    if kwargs.get("BT", named_args.get("BT")) == 16:
        return configs
    return [c for c in configs if c.kwargs["BV"] == 64 and c.num_warps == 4]


@triton.jit(do_not_specialize=["T", "chunk_start", "head_start"])
def _chunk_gdn2_fwd_intra_infer_kernel(
    q,              # [B, T, H, K]
    k,              # [B, T, H, K]
    v,              # [B, T, H, V]
    g,              # [B, T, H, K], raw gate if USE_GATE_IN_KERNEL else log-decay
    b,              # [B, T, H, K], GDN-2 erase gate on K axis
    write_w_gate,   # [B, T, H, V], GDN-2 write gate on V axis
    w_wy,           # [B, T, H, K], WY erase auxiliary
    u_wy,           # [B, T, H, V], WY write/value auxiliary
    qg,             # [B, T, H, K]
    kg,             # [B, T, H, K]
    Aqk,            # [B, T, H, BT]
    Akk,            # [B, T, H, BT]
    g_out,          # [B, T, H, K], base-2 local cumsum(g)
    A_log,          # [H], optional if gate-in-kernel
    dt_bias,        # [H*K], optional if gate-in-kernel
    lower_bound,    # optional safe lower bound in log space, e.g. -5.0
    scale: float,
    g_scale: float,
    l2norm_eps: float,
    use_qk_l2norm: tl.constexpr,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    T,
    chunk_start,
    head_start,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STORE_QG: tl.constexpr,
    STORE_KG: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    SCALE_QG: tl.constexpr,
    MIDPOINT: tl.constexpr,
):
    i_t = tl.program_id(0) + chunk_start
    i_bh = tl.program_id(1) + head_start
    i_b = i_bh // H
    i_h = i_bh % H

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        if BT > 16:
            chunk_base = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        if BT > 16:
            chunk_base = i_b * tl.cdiv(T, BT)
        bos = i_b * T
        eos = i_b * T + T

    if i_t * BT >= T:
        return

    q += (bos * H + i_h).to(tl.int64) * K
    k += (bos * H + i_h).to(tl.int64) * K
    g += (bos * H + i_h).to(tl.int64) * K
    b += (bos * H + i_h).to(tl.int64) * K
    if BT > 16:
        g_out += ((chunk_base + i_t) * H + i_h).to(tl.int64) * K
    else:
        g_out += (bos * H + i_h).to(tl.int64) * K
    v += (bos * H + i_h).to(tl.int64) * V
    write_w_gate += (bos * H + i_h).to(tl.int64) * V
    Aqk += (bos * H + i_h).to(tl.int64) * BT
    if BT == 16:
        Akk += (bos * H + i_h).to(tl.int64) * BT
    if BT == 64 and K >= 128 and not IS_VARLEN:
        pair_bos = (bos // T) * tl.cdiv(T, BT) * (2 * BT)
        w_wy += (pair_bos * H + i_h).to(tl.int64) * K
    else:
        w_wy += (bos * H + i_h).to(tl.int64) * K
    u_wy += (bos * H + i_h).to(tl.int64) * V

    if STORE_QG:
        if BT == 64 and K >= 128 and not IS_VARLEN:
            qg += (pair_bos * H + i_h).to(tl.int64) * K
        else:
            qg += (bos * H + i_h).to(tl.int64) * K
    if STORE_KG:
        kg += (bos * H + i_h).to(tl.int64) * K

    o_i = tl.arange(0, BT)
    o_c = i_t * BT + o_i
    m_c = o_c < T

    # Phase 0: optional L2 norm of q/k inside the kernel.
    if USE_QK_L2NORM:
        b_q_ss = tl.zeros([BT], dtype=tl.float32)
        b_k_ss = tl.zeros([BT], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            p_q = tl.make_block_ptr(
                q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            p_k = tl.make_block_ptr(
                k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            b_q_blk = tl.load(p_q, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32)
            b_k_blk = tl.load(p_k, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32)
            b_q_ss += tl.sum(b_q_blk * b_q_blk, 1)
            b_k_ss += tl.sum(b_k_blk * b_k_blk, 1)
        b_q_rstd = 1.0 / tl.sqrt(b_q_ss + l2norm_eps)
        b_k_rstd = 1.0 / tl.sqrt(b_k_ss + l2norm_eps)
    else:
        b_q_rstd = tl.full([BT], 1.0, dtype=tl.float32)
        b_k_rstd = tl.full([BT], 1.0, dtype=tl.float32)

    if BT == 64 and K > 64:
        # Phase 1: base-2 gate cumsum and intra-chunk score matrices.
        b_Aqk = tl.zeros([BT, BT], dtype=tl.float32)
        b_Akk = tl.zeros([BT, BT], dtype=tl.float32)

        if USE_GATE_IN_KERNEL:
            # exp(A_log) in base 2: exp(A_log) = exp2(A_log / ln(2))
            b_A = exp2(tl.load(A_log + i_h).to(tl.float32) * g_scale)

        if BT == 64 and MIDPOINT:
            scores = tl.full([128,64],0.,tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            p_q = tl.make_block_ptr(
                q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            p_k = tl.make_block_ptr(
                k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            p_g = tl.make_block_ptr(
                g, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            p_b = tl.make_block_ptr(
                b, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )

            b_q_blk = tl.load(p_q, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32) * b_q_rstd[:, None]
            b_k_blk = tl.load(p_k, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32) * b_k_rstd[:, None]
            b_g_blk = tl.load(p_g, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32)
            b_erase_blk = tl.load(p_b, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32)

            if USE_GATE_IN_KERNEL:
                if HAS_DT_BIAS:
                    p_dt = tl.make_block_ptr(
                        dt_bias + i_h * K, (K,), (1,), (i_k * BK,), (BK,), (0,)
                    )
                    b_bias = tl.load(p_dt, boundary_check=(0,)).to(tl.float32)
                    b_g_blk += b_bias[None, :]
                if USE_LOWER_BOUND:
                    b_g_blk = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g_blk)
                else:
                    b_g_blk = -b_A * softplus(b_g_blk) * g_scale
            else:
                b_g_blk *= g_scale

            if BT > 16:
                b_g_blk = tl.cumsum(tl.where(m_c[:,None], b_g_blk, 0.0), axis=0)
                k_offsets = i_k * BK + tl.arange(0, BK)
                g_last = tl.reshape(tle.dsa.extract_slice(b_g_blk, [BT-1,0], [1,BK], [1,1]), [BK])
                tl.store(g_out + k_offsets, g_last, mask=k_offsets < K)
                g_exp = exp2(b_g_blk)
                if STORE_QG:
                    q_exp = b_q_blk * g_exp
                    if BT == 64 and K >= 128 and not IS_VARLEN:
                        p_qg = tl.make_block_ptr(qg, (tl.cdiv(T,BT)*2*BT, K), (H*K,1), (i_t*2*BT, i_k*BK), (BT,BK), (1,0))
                    else:
                        p_qg = tl.make_block_ptr(qg, (T, K), (H*K, 1), (i_t*BT, i_k*BK), (BT,BK), (1,0))
                    if SCALE_QG:
                        q_exp *= scale
                    tl.store(p_qg, q_exp.to(qg.dtype.element_ty), boundary_check=(0,1))
                if STORE_KG:
                    k_exp = b_k_blk * exp2(g_last[None,:] - b_g_blk)
                    p_kg = tl.make_block_ptr(kg, (T, K), (H*K, 1), (i_t*BT, i_k*BK), (BT,BK), (1,0))
                    tl.store(p_kg, k_exp.to(kg.dtype.element_ty), boundary_check=(0,1))
                q_safe = tl.where(m_c[:, None], b_q_blk, 0.0)
                k_safe = tl.where(m_c[:, None], b_k_blk, 0.0)
                if BT == 64 and MIDPOINT:
                    g_first = tl.load(g + i_t*BT*H*K + k_offsets, mask=k_offsets<K, other=0.).to(tl.float32)*g_scale
                    ref = (g_first + g_last) * 0.5
                    row_decay = exp2(b_g_blk - ref[None,:])
                    right = tl.trans(k_safe * exp2(ref[None,:] - b_g_blk))
                    ql = q_safe * row_decay
                    el = k_safe * b_erase_blk * row_decay
                    lhs = tl.full([128,BK],0.,tl.float32)
                    lhs = tle.dsa.insert_slice(lhs, ql, [0,0], [64,BK], [1,1])
                    lhs = tle.dsa.insert_slice(lhs, el, [64,0], [64,BK], [1,1])
                    scores = tl.dot(lhs, right, acc=scores, out_dtype=tl.float32)
                else:
                    q_score, k_score = _chunk_score_terms(q_safe, k_safe, b_erase_blk, b_g_blk, BT, BK)
                    b_Aqk += q_score
                    b_Akk += k_score

            else:
                b_g_blk = tl.cumsum(b_g_blk, axis=0)
                p_g_out = tl.make_block_ptr(
                    g_out, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
                )
                tl.store(p_g_out, b_g_blk.to(g_out.dtype.element_ty), boundary_check=(0, 1))

                b_gq = tl.where(m_c[:, None], exp2(b_g_blk), 0.0)
                b_gk = tl.where(m_c[:, None], exp2(-b_g_blk), 0.0)

                b_kgt = tl.trans(b_k_blk * b_gk)
                b_Aqk += tl.dot(b_q_blk * b_gq, b_kgt)
                # GDN-2 erase gate is vector-valued on K; fold it into the current-row
                # key factor before the dot instead of applying a scalar beta afterwards.
                b_Akk += tl.dot(b_k_blk * b_erase_blk * b_gq, b_kgt)

        if BT == 64 and MIDPOINT:
            b_Aqk = tle.dsa.extract_slice(scores,[0,0],[64,64],[1,1])
            b_Akk = tle.dsa.extract_slice(scores,[64,0],[64,64],[1,1])
    else:
        # Phase 1: base-2 gate cumsum and intra-chunk score matrices.
        b_Aqk = tl.zeros([BT, BT], dtype=tl.float32)
        b_Akk = tl.zeros([BT, BT], dtype=tl.float32)

        if USE_GATE_IN_KERNEL:
            # exp(A_log) in base 2: exp(A_log) = exp2(A_log / ln(2))
            b_A = exp2(tl.load(A_log + i_h).to(tl.float32) * g_scale)

        if BT == 64:
            if K > BK:
                # Derive one predicate per (batch, head, chunk), including all K columns.
                # Only nonpositive log gates have their extrema at the endpoints.
                weakest = 0.
                positive = 0.
                for ci in range(tl.cdiv(K, BK)):
                    pg = tl.make_block_ptr(g,(T,K),(H*K,1),(i_t*BT,ci*BK),(BT,BK),(1,0))
                    gl = tl.load(pg,boundary_check=(0,1),padding_option="zero").to(tl.float32)
                    weakest = tl.minimum(weakest, tl.min(tl.sum(gl * g_scale, 0),0))
                    positive = tl.maximum(positive, tl.max(tl.max(gl,0),0))
                fast = (weakest > -179.99) & (positive <= 0.)
        if BT == 64:
            scores = tl.full([128,64],0.,tl.float32)
        if BT == 64 and K <= BK:
            k_decay = tl.full([BT,BK],0.,tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            p_q = tl.make_block_ptr(
                q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            p_k = tl.make_block_ptr(
                k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            p_g = tl.make_block_ptr(
                g, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            p_b = tl.make_block_ptr(
                b, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )

            b_q_blk = tl.load(p_q, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32) * b_q_rstd[:, None]
            b_k_blk = tl.load(p_k, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32) * b_k_rstd[:, None]
            b_g_blk = tl.load(p_g, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32)
            b_erase_blk = tl.load(p_b, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32)

            if USE_GATE_IN_KERNEL:
                if HAS_DT_BIAS:
                    p_dt = tl.make_block_ptr(
                        dt_bias + i_h * K, (K,), (1,), (i_k * BK,), (BK,), (0,)
                    )
                    b_bias = tl.load(p_dt, boundary_check=(0,)).to(tl.float32)
                    b_g_blk += b_bias[None, :]
                if USE_LOWER_BOUND:
                    b_g_blk = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g_blk)
                else:
                    b_g_blk = -b_A * softplus(b_g_blk) * g_scale
            else:
                b_g_blk *= g_scale

            if BT > 16:
                if BT == 64 and K <= BK:
                    log_max = tl.max(tl.max(b_g_blk,0),0)
                b_g_blk = tl.cumsum(tl.where(m_c[:,None], b_g_blk, 0.0), axis=0)
                k_offsets = i_k * BK + tl.arange(0, BK)
                g_last = tl.reshape(tle.dsa.extract_slice(b_g_blk, [BT-1,0], [1,BK], [1,1]), [BK])
                tl.store(g_out + k_offsets, g_last, mask=k_offsets < K)
                g_exp = exp2(b_g_blk)
                if BT == 64 and K <= BK:
                    k_decay = (b_k_blk * b_erase_blk) * g_exp
                if STORE_QG:
                    q_exp = b_q_blk * g_exp
                    if BT == 64 and K >= 128 and not IS_VARLEN:
                        p_qg = tl.make_block_ptr(qg, (tl.cdiv(T,BT)*2*BT, K), (H*K,1), (i_t*2*BT, i_k*BK), (BT,BK), (1,0))
                    else:
                        p_qg = tl.make_block_ptr(qg, (T, K), (H*K, 1), (i_t*BT, i_k*BK), (BT,BK), (1,0))
                    if SCALE_QG:
                        q_exp *= scale
                    tl.store(p_qg, q_exp.to(qg.dtype.element_ty), boundary_check=(0,1))
                if STORE_KG:
                    k_exp = b_k_blk * exp2(g_last[None,:] - b_g_blk)
                    p_kg = tl.make_block_ptr(kg, (T, K), (H*K, 1), (i_t*BT, i_k*BK), (BT,BK), (1,0))
                    tl.store(p_kg, k_exp.to(kg.dtype.element_ty), boundary_check=(0,1))
                q_safe = tl.where(m_c[:, None], b_q_blk, 0.0)
                k_safe = tl.where(m_c[:, None], b_k_blk, 0.0)
                if BT == 64:
                    if K <= BK:
                        use_full = (tl.min(g_last,0) > -180.) & (log_max <= 0.)
                    else:
                        use_full = fast
                    if use_full:
                        g_first = tl.load(g + i_t*BT*H*K + k_offsets, mask=k_offsets<K, other=0.).to(tl.float32)*g_scale
                        ref = (g_first + g_last) * 0.5
                        row_decay = exp2(b_g_blk - ref[None,:])
                        right = tl.trans(k_safe * exp2(ref[None,:] - b_g_blk))
                        ql = q_safe * row_decay
                        el = k_safe * b_erase_blk * row_decay
                        lhs = tl.full([128,BK],0.,tl.float32)
                        lhs = tle.dsa.insert_slice(lhs, ql, [0,0], [64,BK], [1,1])
                        lhs = tle.dsa.insert_slice(lhs, el, [64,0], [64,BK], [1,1])
                        scores = tl.dot(lhs, right, acc=scores, out_dtype=tl.float32)
                    else:
                        sq, sk = _chunk_score_terms(q_safe, k_safe, b_erase_blk, b_g_blk, BT, BK)
                        tmp = tl.full([128,64],0.,tl.float32)
                        tmp = tle.dsa.insert_slice(tmp,sq,[0,0],[64,64],[1,1])
                        tmp = tle.dsa.insert_slice(tmp,sk,[64,0],[64,64],[1,1])
                        scores = scores + tmp
                else:
                    q_score, k_score = _chunk_score_terms(q_safe, k_safe, b_erase_blk, b_g_blk, BT, BK)
                    b_Aqk += q_score
                    b_Akk += k_score

            else:
                b_g_blk = tl.cumsum(b_g_blk, axis=0)
                p_g_out = tl.make_block_ptr(
                    g_out, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
                )
                tl.store(p_g_out, b_g_blk.to(g_out.dtype.element_ty), boundary_check=(0, 1))

                b_gq = tl.where(m_c[:, None], exp2(b_g_blk), 0.0)
                b_gk = tl.where(m_c[:, None], exp2(-b_g_blk), 0.0)

                b_kgt = tl.trans(b_k_blk * b_gk)
                b_Aqk += tl.dot(b_q_blk * b_gq, b_kgt)
                # GDN-2 erase gate is vector-valued on K; fold it into the current-row
                # key factor before the dot instead of applying a scalar beta afterwards.
                b_Akk += tl.dot(b_k_blk * b_erase_blk * b_gq, b_kgt)

        if BT == 64:
            b_Aqk = tle.dsa.extract_slice(scores,[0,0],[64,64],[1,1])
            b_Akk = tle.dsa.extract_slice(scores,[64,0],[64,64],[1,1])
    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    b_Aqk = tl.where(m_Aqk, b_Aqk, 0.0) * scale
    b_Akk = tl.where(m_Akk, b_Akk, 0.0)

    p_Aqk = tl.make_block_ptr(
        Aqk, (T, BT), (H * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0)
    )
    tl.store(p_Aqk, b_Aqk.to(Aqk.dtype.element_ty), boundary_check=(0, 1))

    if BT > 16:
        if BT == 64:
            # L is strictly lower. Build powers 2,4,8,16,32 in order.
            power = b_Akk
            b_Ai = tl.where(m_I, 1.0, -b_Akk)
            for step in tl.static_range(5):
                power = tl.dot(power, power, out_dtype=tl.float32)
                b_Ai = b_Ai + tl.dot(b_Ai, power, out_dtype=tl.float32)
        else:
            b_Ai = _inverse_blocks(b_Akk, BT)
    else:
        # Phase 2: 16x16 Neumann-series inverse, same structural trick as FlashKDA.
        b_L = b_Akk.to(tl.float16)
        b_Ai = m_I.to(tl.float16) - b_L
        b_L2 = tl.dot(b_L, b_L, out_dtype=tl.float16)
        b_Ai += tl.dot(b_Ai, b_L2, out_dtype=tl.float16)
        b_L4 = tl.dot(b_L2, b_L2, out_dtype=tl.float16)
        b_Ai += tl.dot(b_Ai, b_L4, out_dtype=tl.float16)
        b_L8 = tl.dot(b_L4, b_L4, out_dtype=tl.float16)
        b_Ai += tl.dot(b_Ai, b_L8, out_dtype=tl.float16)

        p_Akk = tl.make_block_ptr(
            Akk, (T, BT), (H * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0)
        )
        tl.store(p_Akk, b_Ai.to(Akk.dtype.element_ty), boundary_check=(0, 1))

    # Phase 3a: u_wy = inv(Akk) @ (write_w_gate * v)
    for i_v in range(tl.cdiv(V, BV)):
        p_v = tl.make_block_ptr(
            v, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        p_write = tl.make_block_ptr(
            write_w_gate, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        p_u = tl.make_block_ptr(
            u_wy, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        b_v_blk = tl.load(p_v, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '')
        b_write_blk = tl.load(p_write, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32)
        b_v_write = b_v_blk.to(tl.float32) * b_write_blk
        if BT != 64:
            b_v_write = b_v_write.to(b_v_blk.dtype)
        b_u_blk = tl.dot(b_Ai.to(b_v_write.dtype), b_v_write)
        tl.store(p_u, b_u_blk.to(u_wy.dtype.element_ty), boundary_check=(0, 1))

    if BT == 64 and K <= BK:
        tile_w = tl.dot(b_Ai,k_decay,out_dtype=tl.float32)
        p_fastw = tl.make_block_ptr(w_wy,(T,K),(H*K,1),(i_t*BT,0),(BT,BK),(1,0))
        tl.store(p_fastw,tile_w.to(w_wy.dtype.element_ty),boundary_check=(0,1))
    elif BT > 16:
        BW: tl.constexpr = 128 if BT == 64 else BK
        # w_wy uses original FP32 exponent values, recomputed after inverse construction.
        for i_k in range(tl.cdiv(K, BW)):
            p_k = tl.make_block_ptr(k, (T,K), (H*K,1), (i_t*BT,i_k*BW), (BT,BW), (1,0))
            p_b = tl.make_block_ptr(b, (T,K), (H*K,1), (i_t*BT,i_k*BW), (BT,BW), (1,0))
            p_g = tl.make_block_ptr(g, (T,K), (H*K,1), (i_t*BT,i_k*BW), (BT,BW), (1,0))
            b_k_blk = tl.load(p_k, boundary_check=(0,1), padding_option="zero").to(tl.float32) * b_k_rstd[:, None]
            b_erase_blk = tl.load(p_b, boundary_check=(0,1), padding_option="zero").to(tl.float32)
            b_g_blk = tl.load(p_g, boundary_check=(0,1), padding_option="zero").to(tl.float32)
            if USE_GATE_IN_KERNEL:
                if HAS_DT_BIAS:
                    p_dt = tl.make_block_ptr(
                        dt_bias + i_h * K, (K,), (1,), (i_k * BW,), (BW,), (0,)
                    )
                    b_bias = tl.load(p_dt, boundary_check=(0,)).to(tl.float32)
                    b_g_blk += b_bias[None, :]
                if USE_LOWER_BOUND:
                    b_g_blk = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g_blk)
                else:
                    b_g_blk = -b_A * softplus(b_g_blk) * g_scale
            else:
                b_g_blk *= g_scale

            b_k_erase = b_k_blk * b_erase_blk * exp2(tl.cumsum(b_g_blk, axis=0))
            if BT == 64 and K >= 128 and not IS_VARLEN:
                p_w = tl.make_block_ptr(w_wy, (tl.cdiv(T,BT)*2*BT, K), (H*K,1), (i_t*2*BT, i_k*BW), (BT,BW), (1,0))
            else:
                p_w = tl.make_block_ptr(w_wy, (T, K), (H*K,1), (i_t*BT, i_k*BW), (BT,BW), (1,0))
            b_w_blk = tl.dot(b_Ai.to(b_k_erase.dtype), b_k_erase)
            tl.store(p_w, b_w_blk.to(w_wy.dtype.element_ty), boundary_check=(0, 1))


    else:
        # Phase 3b: qg, kg and w_wy = inv(Akk) @ (erase_b * k * exp2(g_cumsum)).
        for i_k in range(tl.cdiv(K, BK)):
            p_k = tl.make_block_ptr(
                k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            p_b = tl.make_block_ptr(
                b, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            p_gk = tl.make_block_ptr(
                g_out, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )

            b_k_blk = tl.load(p_k, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32) * b_k_rstd[:, None]
            b_erase_blk = tl.load(p_b, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32)
            b_gk_blk = tl.load(p_gk, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32)
            b_k_erase = b_k_blk * b_erase_blk * exp2(b_gk_blk)

            if STORE_QG:
                p_q = tl.make_block_ptr(
                    q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
                )
                p_qg = tl.make_block_ptr(
                    qg, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
                )
                b_q_blk = tl.load(p_q, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32) * b_q_rstd[:, None]
                b_qg_val = b_q_blk * exp2(b_gk_blk)
                if SCALE_QG:
                    b_qg_val *= scale
                tl.store(p_qg, b_qg_val.to(qg.dtype.element_ty), boundary_check=(0, 1))

            if STORE_KG:
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                last_idx = tl.minimum(i_t * BT + BT, T) - 1
                b_gn = tl.load(g_out + last_idx * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_kg_val = b_k_blk * tl.where(m_c[:, None], exp2(b_gn[None, :] - b_gk_blk), 0.0)
                p_kg = tl.make_block_ptr(
                    kg, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
                )
                tl.store(p_kg, b_kg_val.to(kg.dtype.element_ty), boundary_check=(0, 1))

            p_w = tl.make_block_ptr(
                w_wy, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            b_w_blk = tl.dot(b_Ai.to(b_k_erase.dtype), b_k_erase)
            tl.store(p_w, b_w_blk.to(w_wy.dtype.element_ty), boundary_check=(0, 1))


_chunk_gdn2_fwd_intra_infer_kernel_tuned = triton.heuristics({
    "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    "STORE_QG": lambda args: args["qg"] is not None,
    "STORE_KG": lambda args: args["kg"] is not None,
    "USE_GATE_IN_KERNEL": lambda args: args["A_log"] is not None,
    "USE_QK_L2NORM": lambda args: args["use_qk_l2norm"],
    "USE_LOWER_BOUND": lambda args: args["lower_bound"] is not None,
    "HAS_DT_BIAS": lambda args: args["dt_bias"] is not None,
})(
    fla_cache_autotune(
        configs=[
            triton.Config({"BK": BK, "BV": BV}, num_warps=num_warps, num_stages=num_stages)
            for BK in [16, 32, 64]
            for BV in [16, 32, 64, 128]
            for num_warps in [1, 2]
            for num_stages in [1, 2]
        ],
        key=["H", "K", "V", "BT"],
        prune_configs_by={"early_config_prune": _prune_intra_configs},
        **autotune_cache_kwargs,
    )(_chunk_gdn2_fwd_intra_infer_kernel)
)


def chunk_gdn2_fwd_intra_infer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w_gate: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 16,
    lower_bound: float | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    use_qk_l2norm: bool = True,
    scale_qg: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused intra-chunk preprocessing for GDN-2 inference.

    Returns: (w_wy, u_wy, qg, kg, Aqk, Akk_inv, g_cumsum_base2)
    """
    B, T_len, H, K = q.shape
    V = v.shape[-1]
    BT = chunk_size

    if BT not in (16, 32, 64):
        raise ValueError(f"Flash-style GDN-2 fused inference requires chunk_size in (16, 32, 64), got {BT}.")

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT, cu_seqlens_cpu=cu_seqlens_cpu)

    midpoint = False
    if BT == 64 and K > 64:
        # Check all channels and rows, including the final partial chunk.
        # A bound in natural log space keeps the full chunk above -180 in log2.
        lo, hi = torch.stack(torch.aminmax(g)).cpu().tolist()
        if scale_qg and lo > -1.0 and hi <= 0.0:
            return _wide.prepare(q, k, v, g, b, w_gate)
        midpoint = lo > -1.94 and hi <= 0.0

    NT = triton.cdiv(T_len, BT) if cu_seqlens is None else len(chunk_indices)
    is_long_chunk = BT > 16
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT) if is_long_chunk and cu_seqlens is not None else None
    if is_long_chunk:
        chunks = NT * B if cu_seqlens is None else NT
        g_out = torch.empty((chunks, H, K), device=q.device, dtype=torch.float32)
    else:
        g_out = torch.empty(B, T_len, H, K, device=q.device, dtype=torch.float32)
    pack = BT == 64 and K >= 128 and cu_seqlens is None
    if pack:
        # Dimension 2 places the two operands in adjacent token ranges.
        pair = torch.empty((B, NT, 2, BT, H, K), device=q.device, dtype=q.dtype)
        w_wy, qg = pair.unbind(2)
    else:
        w_wy = torch.empty(B, T_len, H, K, device=q.device, dtype=q.dtype)
    u_wy = torch.empty(B, T_len, H, V, device=q.device, dtype=torch.float32 if is_long_chunk else v.dtype)
    if not pack:
        qg = torch.empty(B, T_len, H, K, device=q.device, dtype=q.dtype)
    # Padded K at the default scale. Keep update operands in FP32 on this path.
    accurate_update = BT == 64 and scale != K ** -0.5
    kg = torch.empty(B, T_len, H, K, device=q.device, dtype=torch.float32 if accurate_update else k.dtype)
    Aqk = torch.empty(B, T_len, H, BT, device=q.device, dtype=q.dtype)
    Akk = None if is_long_chunk else torch.empty(B, T_len, H, BT, device=q.device, dtype=q.dtype)

    # A mixed launch starts two vector blocks for each cube block. Keep
    # each logical slice within the runtime's uint16 coreDim limit.
    # Only dense C64 reaches this fixed set of predicates (checked at the entry point).
    kernel = _chunk_gdn2_fwd_intra_infer_kernel_tuned
    fixed = {}
    if BT == 64:
        kernel = _chunk_gdn2_fwd_intra_infer_kernel
        fixed = dict(
            BK=64, BV=_value_tile(K, V), num_warps=2, num_stages=2,
            IS_VARLEN=False, STORE_QG=True, STORE_KG=True, USE_GATE_IN_KERNEL=False,
            USE_QK_L2NORM=False, USE_LOWER_BOUND=False, HAS_DT_BIAS=False,
        )
    max_mixed_blocks = 65535 // 2
    for head_start in range(0, B * H, max_mixed_blocks):
        heads = min(max_mixed_blocks, B * H - head_start)
        chunks_per_launch = max_mixed_blocks // heads
        for chunk_start in range(0, NT, chunks_per_launch):
            grid = (min(chunks_per_launch, NT - chunk_start), heads)
            kernel[grid](
                q=q,
                k=k,
                v=v,
                g=g,
                b=b,
                write_w_gate=w_gate,
                w_wy=w_wy,
                u_wy=u_wy,
                qg=qg,
                kg=kg,
                Aqk=Aqk,
                Akk=Akk,
                g_out=g_out,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                scale=scale,
                g_scale=RCP_LN2,
                l2norm_eps=1e-12,
                use_qk_l2norm=use_qk_l2norm,
                SCALE_QG=scale_qg,
                MIDPOINT=midpoint,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
                multibuffer=False if BT == 32 else None,
                tile_mix_cube_loop=1 if is_long_chunk else None,
                tile_mix_vector_loop=1 if is_long_chunk else None,
                T=T_len,
                chunk_start=chunk_start,
                head_start=head_start,
                **fixed,
                H=H,
                K=K,
                V=V,
                BT=BT,
            )
    return w_wy, u_wy, qg, kg, Aqk, Akk, g_out


# =============================================================================
# K2: fused state propagation + output, sequential over chunks per (batch, head, V-tile)
# =============================================================================


@triton.jit(do_not_specialize=["T"])
def _chunk_gdn2_fwd_h_o_infer_kernel(
    kg,          # [B, T, H, K]
    w_wy,        # [B, T, H, K]
    u_wy,        # [B, T, H, V]
    gk,          # [B, T, H, K] base-2 local cumsum
    qg,          # [B, T, H, K]
    Aqk,         # [B, T, H, BT]
    o,           # [B, T, H, V]
    h,           # optional [N, NT, H, K, V] or [N, NT, H, V, K]
    h0,          # optional initial state
    ht,          # optional final state
    cu_seqlens,
    chunk_offsets,
    scale: float,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    SCALE_QG: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    STORE_H: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)

    if IS_VARLEN:
        i_n = i_nh // H
        i_h = i_nh % H
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        i_n = i_nh // H
        i_h = i_nh % H
        bos = i_n * T
        eos = i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    kg += (bos * H + i_h).to(tl.int64) * K
    if BT == 64 and K >= 128 and not IS_VARLEN:
        pair_bos = (bos // T) * tl.cdiv(T, BT) * (2 * BT)
        w_wy += (pair_bos * H + i_h).to(tl.int64) * K
    else:
        w_wy += (bos * H + i_h).to(tl.int64) * K
    u_wy += (bos * H + i_h).to(tl.int64) * V
    if BT > 16:
        gk += (boh * H + i_h).to(tl.int64) * K
    else:
        gk += (bos * H + i_h).to(tl.int64) * K
    qg += (bos * H + i_h).to(tl.int64) * K
    Aqk += (bos * H + i_h).to(tl.int64) * BT
    o += (bos * H + i_h).to(tl.int64) * V

    if BT == 64 and K > 256:
        # Each (batch, head, V tile) owns its entire FP32 state slice.
        # Pass one reduces both projections before any row of state changes.
        state_base = ht + i_nh.to(tl.int64)*K*V
        for t in range(NT):
            z = tl.full([2*BT,BV],0.,tl.float32)
            for j in range(tl.cdiv(K,64)):
                pz = tl.make_block_ptr(w_wy,(2*NT*BT,K),(H*K,1),(2*t*BT,j*64),(2*BT,64),(1,0))
                ps = tl.make_block_ptr(state_base,(K,V),(V,1),(j*64,i_v*BV),(64,BV),(1,0))
                left = tl.load(pz,boundary_check=(0,1),padding_option='zero')
                operand = tl.load(ps,boundary_check=(0,1),padding_option='zero').to(left.dtype)
                z += tl.dot(left,operand,out_dtype=tl.float32)
            pu = tl.make_block_ptr(u_wy,(T,V),(H*V,1),(t*BT,i_v*BV),(BT,BV),(1,0))
            r = tl.load(pu,boundary_check=(0,1),padding_option='zero') - tle.dsa.extract_slice(z,[0,0],[BT,BV],[1,1])
            projection = tle.dsa.extract_slice(z,[BT,0],[BT,BV],[1,1])
            pa = tl.make_block_ptr(Aqk,(T,BT),(H*BT,1),(t*BT,0),(BT,BT),(1,0))
            score = tl.load(pa,boundary_check=(0,1),padding_option='zero').to(tl.float32)
            result = projection*scale + tl.dot(score,r,out_dtype=tl.float32)
            dst = tl.make_block_ptr(o,(T,V),(H*V,1),(t*BT,i_v*BV),(BT,BV),(1,0))
            tl.store(dst,result.to(o.dtype.element_ty),boundary_check=(0,1))
            # Pass two reuses one residual across every K panel.
            rr = r.to(kg.dtype.element_ty)
            for j in range(tl.cdiv(K,64)):
                cols = j*64+tl.arange(0,64)
                decay = exp2(tl.load(gk+t*H*K+cols, mask=cols<K, other=0.))
                pk = tl.make_block_ptr(kg,(K,T),(1,H*K),(j*64,t*BT),(64,BT),(0,1))
                ps = tl.make_block_ptr(state_base,(K,V),(V,1),(j*64,i_v*BV),(64,BV),(1,0))
                kgp = tl.load(pk,boundary_check=(0,1),padding_option='zero')
                prev = tl.load(ps,boundary_check=(0,1),padding_option='zero')
                tl.store(ps,prev*decay[:,None]+tl.dot(kgp,rr),boundary_check=(0,1))
        return

    if STATE_V_FIRST:
        b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 128:
            b_h3 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 192:
            b_h4 = tl.zeros([BV, 64], dtype=tl.float32)
    else:
        b_h1 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 128:
            b_h3 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 192:
            b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_h0_1 = tl.make_block_ptr(
                h0 + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
            )
        else:
            p_h0_1 = tl.make_block_ptr(
                h0 + i_nh * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
            )
        b_h1 += tl.load(p_h0_1, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32)

        if K > 64:
            if STATE_V_FIRST:
                p_h0_2 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
                )
            else:
                p_h0_2 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                )
            b_h2 += tl.load(p_h0_2, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32)

        if K > 128:
            if STATE_V_FIRST:
                p_h0_3 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
                )
            else:
                p_h0_3 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                )
            b_h3 += tl.load(p_h0_3, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32)

        if K > 192:
            if STATE_V_FIRST:
                p_h0_4 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
                )
            else:
                p_h0_4 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                )
            b_h4 += tl.load(p_h0_4, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '').to(tl.float32)

    if STORE_H:
        h += (boh * H + i_h).to(tl.int64) * K * V

    for i_t in range(NT):
        # Optional: store the pre-chunk state.
        if STORE_H:
            i_t64 = i_t.to(tl.int64)
            if STATE_V_FIRST:
                p_h1 = tl.make_block_ptr(
                    h + i_t64 * H * K * V, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
                )
            else:
                p_h1 = tl.make_block_ptr(
                    h + i_t64 * H * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), boundary_check=(0, 1))

            if K > 64:
                if STATE_V_FIRST:
                    p_h2 = tl.make_block_ptr(
                        h + i_t64 * H * K * V, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
                    )
                else:
                    p_h2 = tl.make_block_ptr(
                        h + i_t64 * H * K * V, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                    )
                tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), boundary_check=(0, 1))

            if K > 128:
                if STATE_V_FIRST:
                    p_h3 = tl.make_block_ptr(
                        h + i_t64 * H * K * V, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
                    )
                else:
                    p_h3 = tl.make_block_ptr(
                        h + i_t64 * H * K * V, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                    )
                tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), boundary_check=(0, 1))

            if K > 192:
                if STATE_V_FIRST:
                    p_h4 = tl.make_block_ptr(
                        h + i_t64 * H * K * V, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
                    )
                else:
                    p_h4 = tl.make_block_ptr(
                        h + i_t64 * H * K * V, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                    )
                tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), boundary_check=(0, 1))

        if BT == 64 and K >= 128 and not IS_VARLEN:
            # The two M tiles are already adjacent in GM. No vector join.
            p_pair = tl.make_block_ptr(w_wy, (NT*2*BT, K), (H*K, 1), (i_t*2*BT, 0), (2*BT, 64), (1, 0))
            packed = tl.load(p_pair, boundary_check=(0, 1), padding_option="zero")
            if STATE_V_FIRST:
                state_tile = tl.trans(b_h1).to(packed.dtype)
            else:
                state_tile = b_h1.to(packed.dtype)
            packed_acc = tl.dot(packed, state_tile)
            if K > 64:
                p_pair = tl.make_block_ptr(w_wy, (NT*2*BT, K), (H*K, 1), (i_t*2*BT, 64), (2*BT, 64), (1, 0))
                packed = tl.load(p_pair, boundary_check=(0, 1), padding_option="zero")
                if STATE_V_FIRST:
                    state_tile = tl.trans(b_h2).to(packed.dtype)
                else:
                    state_tile = b_h2.to(packed.dtype)
                packed_acc += tl.dot(packed, state_tile)
            if K > 128:
                p_pair = tl.make_block_ptr(w_wy, (NT*2*BT, K), (H*K, 1), (i_t*2*BT, 128), (2*BT, 64), (1, 0))
                packed = tl.load(p_pair, boundary_check=(0, 1), padding_option="zero")
                if STATE_V_FIRST:
                    state_tile = tl.trans(b_h3).to(packed.dtype)
                else:
                    state_tile = b_h3.to(packed.dtype)
                packed_acc += tl.dot(packed, state_tile)
            if K > 192:
                p_pair = tl.make_block_ptr(w_wy, (NT*2*BT, K), (H*K, 1), (i_t*2*BT, 192), (2*BT, 64), (1, 0))
                packed = tl.load(p_pair, boundary_check=(0, 1), padding_option="zero")
                if STATE_V_FIRST:
                    state_tile = tl.trans(b_h4).to(packed.dtype)
                else:
                    state_tile = b_h4.to(packed.dtype)
                packed_acc += tl.dot(packed, state_tile)
            b_v_new = tle.dsa.extract_slice(packed_acc, [0, 0], [BT, BV], [1, 1])
            b_o = tle.dsa.extract_slice(packed_acc, [BT, 0], [BT, BV], [1, 1])
            p_u = tl.make_block_ptr(u_wy, (T, V), (H*V, 1), (i_t*BT, i_v*BV), (BT, BV), (1, 0))
            b_v_new = tl.load(p_u, boundary_check=(0, 1), padding_option='zero') - b_v_new
        elif BT > 16:
            p_w = tl.make_block_ptr(w_wy, (T, K), (H*K, 1), (i_t*BT, 0), (BT, 64), (1, 0))
            w_tile = tl.load(p_w, boundary_check=(0, 1), padding_option='zero')
            p_qg = tl.make_block_ptr(qg, (T, K), (H*K, 1), (i_t*BT, 0), (BT, 64), (1, 0))
            qg_tile = tl.load(p_qg, boundary_check=(0, 1), padding_option='zero')
            if STATE_V_FIRST:
                state_tile = tl.trans(b_h1).to(w_tile.dtype)
            else:
                state_tile = b_h1.to(w_tile.dtype)
            b_v_new = tl.dot(w_tile, state_tile)
            b_o = tl.dot(qg_tile, state_tile)
            if K > 64:
                p_w = tl.make_block_ptr(w_wy, (T, K), (H*K, 1), (i_t*BT, 64), (BT, 64), (1, 0))
                w_tile = tl.load(p_w, boundary_check=(0, 1), padding_option='zero')
                p_qg = tl.make_block_ptr(qg, (T, K), (H*K, 1), (i_t*BT, 64), (BT, 64), (1, 0))
                qg_tile = tl.load(p_qg, boundary_check=(0, 1), padding_option='zero')
                if STATE_V_FIRST:
                    state_tile = tl.trans(b_h2).to(w_tile.dtype)
                else:
                    state_tile = b_h2.to(w_tile.dtype)
                b_v_new += tl.dot(w_tile, state_tile)
                b_o += tl.dot(qg_tile, state_tile)
            if K > 128:
                p_w = tl.make_block_ptr(w_wy, (T, K), (H*K, 1), (i_t*BT, 128), (BT, 64), (1, 0))
                w_tile = tl.load(p_w, boundary_check=(0, 1), padding_option='zero')
                p_qg = tl.make_block_ptr(qg, (T, K), (H*K, 1), (i_t*BT, 128), (BT, 64), (1, 0))
                qg_tile = tl.load(p_qg, boundary_check=(0, 1), padding_option='zero')
                if STATE_V_FIRST:
                    state_tile = tl.trans(b_h3).to(w_tile.dtype)
                else:
                    state_tile = b_h3.to(w_tile.dtype)
                b_v_new += tl.dot(w_tile, state_tile)
                b_o += tl.dot(qg_tile, state_tile)
            if K > 192:
                p_w = tl.make_block_ptr(w_wy, (T, K), (H*K, 1), (i_t*BT, 192), (BT, 64), (1, 0))
                w_tile = tl.load(p_w, boundary_check=(0, 1), padding_option='zero')
                p_qg = tl.make_block_ptr(qg, (T, K), (H*K, 1), (i_t*BT, 192), (BT, 64), (1, 0))
                qg_tile = tl.load(p_qg, boundary_check=(0, 1), padding_option='zero')
                if STATE_V_FIRST:
                    state_tile = tl.trans(b_h4).to(w_tile.dtype)
                else:
                    state_tile = b_h4.to(w_tile.dtype)
                b_v_new += tl.dot(w_tile, state_tile)
                b_o += tl.dot(qg_tile, state_tile)
            p_u = tl.make_block_ptr(u_wy, (T, V), (H*V, 1), (i_t*BT, i_v*BV), (BT, BV), (1, 0))
            b_v_new = tl.load(p_u, boundary_check=(0, 1), padding_option='zero') - b_v_new
        else:
            # v_new = u_wy - w_wy @ h
            p_w = tl.make_block_ptr(w_wy, (T, K), (H * K, 1), (i_t * BT, 0), (BT, 64), (1, 0))
            b_w_blk = tl.load(p_w, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '')
            if STATE_V_FIRST:
                b_v_new = tl.dot(b_w_blk, tl.trans(b_h1).to(b_w_blk.dtype))
            else:
                b_v_new = tl.dot(b_w_blk, b_h1.to(b_w_blk.dtype))

            if K > 64:
                p_w = tl.make_block_ptr(w_wy, (T, K), (H * K, 1), (i_t * BT, 64), (BT, 64), (1, 0))
                b_w_blk = tl.load(p_w, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '')
                if STATE_V_FIRST:
                    b_v_new += tl.dot(b_w_blk, tl.trans(b_h2).to(b_w_blk.dtype))
                else:
                    b_v_new += tl.dot(b_w_blk, b_h2.to(b_w_blk.dtype))

            if K > 128:
                p_w = tl.make_block_ptr(w_wy, (T, K), (H * K, 1), (i_t * BT, 128), (BT, 64), (1, 0))
                b_w_blk = tl.load(p_w, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '')
                if STATE_V_FIRST:
                    b_v_new += tl.dot(b_w_blk, tl.trans(b_h3).to(b_w_blk.dtype))
                else:
                    b_v_new += tl.dot(b_w_blk, b_h3.to(b_w_blk.dtype))

            if K > 192:
                p_w = tl.make_block_ptr(w_wy, (T, K), (H * K, 1), (i_t * BT, 192), (BT, 64), (1, 0))
                b_w_blk = tl.load(p_w, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '')
                if STATE_V_FIRST:
                    b_v_new += tl.dot(b_w_blk, tl.trans(b_h4).to(b_w_blk.dtype))
                else:
                    b_v_new += tl.dot(b_w_blk, b_h4.to(b_w_blk.dtype))

            p_u = tl.make_block_ptr(u_wy, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
            b_v_new = tl.load(p_u, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '') - b_v_new

            # o = scale * qg @ h + Aqk @ v_new
            p_qg = tl.make_block_ptr(qg, (T, K), (H * K, 1), (i_t * BT, 0), (BT, 64), (1, 0))
            b_qg_blk = tl.load(p_qg, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '')
            if STATE_V_FIRST:
                b_o = tl.dot(b_qg_blk, tl.trans(b_h1).to(b_qg_blk.dtype))
            else:
                b_o = tl.dot(b_qg_blk, b_h1.to(b_qg_blk.dtype))

            if K > 64:
                p_qg = tl.make_block_ptr(qg, (T, K), (H * K, 1), (i_t * BT, 64), (BT, 64), (1, 0))
                b_qg_blk = tl.load(p_qg, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '')
                if STATE_V_FIRST:
                    b_o += tl.dot(b_qg_blk, tl.trans(b_h2).to(b_qg_blk.dtype))
                else:
                    b_o += tl.dot(b_qg_blk, b_h2.to(b_qg_blk.dtype))

            if K > 128:
                p_qg = tl.make_block_ptr(qg, (T, K), (H * K, 1), (i_t * BT, 128), (BT, 64), (1, 0))
                b_qg_blk = tl.load(p_qg, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '')
                if STATE_V_FIRST:
                    b_o += tl.dot(b_qg_blk, tl.trans(b_h3).to(b_qg_blk.dtype))
                else:
                    b_o += tl.dot(b_qg_blk, b_h3.to(b_qg_blk.dtype))

            if K > 192:
                p_qg = tl.make_block_ptr(qg, (T, K), (H * K, 1), (i_t * BT, 192), (BT, 64), (1, 0))
                b_qg_blk = tl.load(p_qg, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '')
                if STATE_V_FIRST:
                    b_o += tl.dot(b_qg_blk, tl.trans(b_h4).to(b_qg_blk.dtype))
                else:
                    b_o += tl.dot(b_qg_blk, b_h4.to(b_qg_blk.dtype))

        if not SCALE_QG:
            b_o *= scale
        p_Aqk = tl.make_block_ptr(Aqk, (T, BT), (H * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
        b_Aqk = tl.load(p_Aqk, boundary_check=(0, 1))
        b_o += tl.dot(b_Aqk.to(b_v_new.dtype), b_v_new)

        p_o = tl.make_block_ptr(o, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))

        # State decay: h *= exp2(g_last) per K channel.
        if BT > 16:
            last_idx = i_t
        else:
            last_idx = tl.minimum(i_t * BT + BT, T) - 1
        o_k = tl.arange(0, 64)
        b_g_last1 = tl.load(gk + last_idx * H * K + o_k, mask=o_k < K, other=0.0).to(tl.float32)
        if STATE_V_FIRST:
            b_h1 *= exp2(b_g_last1)[None, :]
        else:
            b_h1 *= exp2(b_g_last1)[:, None]

        if K > 64:
            o_k2 = 64 + o_k
            b_g_last2 = tl.load(gk + last_idx * H * K + o_k2, mask=o_k2 < K, other=0.0).to(tl.float32)
            if STATE_V_FIRST:
                b_h2 *= exp2(b_g_last2)[None, :]
            else:
                b_h2 *= exp2(b_g_last2)[:, None]

        if K > 128:
            o_k3 = 128 + o_k
            b_g_last3 = tl.load(gk + last_idx * H * K + o_k3, mask=o_k3 < K, other=0.0).to(tl.float32)
            if STATE_V_FIRST:
                b_h3 *= exp2(b_g_last3)[None, :]
            else:
                b_h3 *= exp2(b_g_last3)[:, None]

        if K > 192:
            o_k4 = 192 + o_k
            b_g_last4 = tl.load(gk + last_idx * H * K + o_k4, mask=o_k4 < K, other=0.0).to(tl.float32)
            if STATE_V_FIRST:
                b_h4 *= exp2(b_g_last4)[None, :]
            else:
                b_h4 *= exp2(b_g_last4)[:, None]

        # State update: h += kg^T @ v_new.  The GDN-2 write gate has already
        # been folded into u_wy and therefore into v_new.
        b_v_cast = b_v_new.to(kg.dtype.element_ty)
        p_kg = tl.make_block_ptr(kg, (K, T), (1, H * K), (0, i_t * BT), (64, BT), (0, 1))
        b_kg_blk = tl.load(p_kg, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '')
        if STATE_V_FIRST:
            b_h1 += tl.trans(tl.dot(b_kg_blk, b_v_cast))
        else:
            b_h1 += tl.dot(b_kg_blk, b_v_cast)

        if K > 64:
            p_kg = tl.make_block_ptr(kg, (K, T), (1, H * K), (64, i_t * BT), (64, BT), (0, 1))
            b_kg_blk = tl.load(p_kg, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '')
            if STATE_V_FIRST:
                b_h2 += tl.trans(tl.dot(b_kg_blk, b_v_cast))
            else:
                b_h2 += tl.dot(b_kg_blk, b_v_cast)

        if K > 128:
            p_kg = tl.make_block_ptr(kg, (K, T), (1, H * K), (128, i_t * BT), (64, BT), (0, 1))
            b_kg_blk = tl.load(p_kg, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '')
            if STATE_V_FIRST:
                b_h3 += tl.trans(tl.dot(b_kg_blk, b_v_cast))
            else:
                b_h3 += tl.dot(b_kg_blk, b_v_cast)

        if K > 192:
            p_kg = tl.make_block_ptr(kg, (K, T), (1, H * K), (192, i_t * BT), (64, BT), (0, 1))
            b_kg_blk = tl.load(p_kg, boundary_check=(0, 1), padding_option='zero' if BT > 16 else '')
            if STATE_V_FIRST:
                b_h4 += tl.trans(tl.dot(b_kg_blk, b_v_cast))
            else:
                b_h4 += tl.dot(b_kg_blk, b_v_cast)

    if STORE_FINAL_STATE:
        if STATE_V_FIRST:
            p_ht = tl.make_block_ptr(
                ht + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
            )
        else:
            p_ht = tl.make_block_ptr(
                ht + i_nh * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
            )
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), boundary_check=(0, 1))

        if K > 64:
            if STATE_V_FIRST:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
                )
            else:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), boundary_check=(0, 1))

        if K > 128:
            if STATE_V_FIRST:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
                )
            else:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), boundary_check=(0, 1))

        if K > 192:
            if STATE_V_FIRST:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
                )
            else:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), boundary_check=(0, 1))


_chunk_gdn2_fwd_h_o_infer_kernel_tuned = triton.heuristics({
    "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
    "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
    "STORE_H": lambda args: args["h"] is not None,
    "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
})(
    triton.autotune(
        configs=[
            triton.Config({"BV": BV}, num_warps=num_warps)
            for BV in [32, 64]
            for num_warps in [2, 4]
        ],
        key=["H", "K", "V", "BT"],
        prune_configs_by={"early_config_prune": _prune_state_configs},
    )(_chunk_gdn2_fwd_h_o_infer_kernel)
)


def chunk_gdn2_fwd_h_o_infer(
    kg: torch.Tensor,
    w_wy: torch.Tensor,
    u_wy: torch.Tensor,
    gk: torch.Tensor,
    qg: torch.Tensor,
    Aqk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    return_intermediate_states: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 16,
    scale_qg: bool = False,
    output_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Fused GDN-2 state propagation and output."""
    B, T, H, K = kg.shape
    V = u_wy.shape[-1]
    BT = chunk_size

    if BT not in (16, 32, 64):
        raise ValueError(f"Flash-style GDN-2 fused inference requires chunk_size in (16, 32, 64), got {BT}.")

    if cu_seqlens is None:
        N = B
        NT = triton.cdiv(T, BT)
        chunk_offsets = None
    else:
        N = len(cu_seqlens) - 1
        NT = len(chunk_indices) if chunk_indices is not None else None
        chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
        if NT is None:
            # This is only used for h allocation.  If the caller needs h in
            # varlen mode, pass chunk_indices from prepare_chunk_indices.
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
            NT = len(chunk_indices)

    if BT == 64 and scale_qg:
        return _wide.scan(w_wy, kg, u_wy, Aqk, gk, initial_state)

    final_state = None
    if K > 256:
        if BT != 64 or initial_state is None or not output_final_state or state_v_first or return_intermediate_states or cu_seqlens is not None:
            raise ValueError("Streaming K requires dense C64 and initial and final state")
        final_state = initial_state.clone()
    elif output_final_state:
        if state_v_first:
            final_state = kg.new_empty(N, H, V, K, dtype=torch.float32)
        else:
            final_state = kg.new_empty(N, H, K, V, dtype=torch.float32)

    h = None
    if return_intermediate_states:
        if state_v_first:
            h = kg.new_empty(N, NT, H, V, K, dtype=torch.bfloat16)
        else:
            h = kg.new_empty(N, NT, H, K, V, dtype=torch.bfloat16)

    o = torch.empty(B, T, H, V, device=kg.device, dtype=output_dtype or u_wy.dtype)

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), N * H)

    kernel = _chunk_gdn2_fwd_h_o_infer_kernel_tuned
    fixed = {}
    if BT == 64:
        kernel = _chunk_gdn2_fwd_h_o_infer_kernel
        grid = (triton.cdiv(V, 64), N * H)
        fixed = dict(
            BV=64, num_warps=4, num_stages=3,
            USE_INITIAL_STATE=True, STORE_FINAL_STATE=True, STORE_H=False, IS_VARLEN=False,
        )
    kernel[grid](
        kg=kg,
        w_wy=w_wy,
        u_wy=u_wy,
        gk=gk,
        qg=qg,
        Aqk=Aqk,
        o=o,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        SCALE_QG=scale_qg,
        **fixed,
    )

    if return_intermediate_states:
        return o, final_state, h
    return o, final_state


@triton.jit
def _one_channel(q,k,v,g,b,w,h,o,ht,scale,T:tl.constexpr,H:tl.constexpr,V:tl.constexpr):
    nh = tl.program_id(0)
    cols = tl.program_id(1)*64 + tl.arange(0,64)
    mask = cols < V
    s = tl.load(h + nh*V + cols, mask=mask, other=0.).to(tl.float32)
    for t in range(T):
        p = (nh//H*T+t)*H + nh%H
        j = p*V + cols
        ki = tl.load(k+p).to(tl.float32)
        qi = tl.load(q+p).to(tl.float32)
        bi = tl.load(b+p).to(tl.float32)
        s = s * tl.exp(tl.load(g+p).to(tl.float32))
        val = tl.load(v+j,mask=mask,other=0.).to(tl.float32)
        gain = tl.load(w+j,mask=mask,other=0.).to(tl.float32)
        s = s + ki*(val*gain-(ki*bi)*s)
        tl.store(o+j,(qi*s*scale).to(o.dtype.element_ty),mask=mask)
    tl.store(ht+nh*V+cols,s,mask=mask)


def _eligible_64(q, k, v, g, b, w, initial_state, scale):
    return (
        min(*q.shape, v.shape[-1]) > 0
        and q.dtype in (torch.bfloat16, torch.float16)
        and all(x.dtype == q.dtype and x.is_contiguous() and x.device == q.device for x in (q, k, v, g, b, w))
        and initial_state is not None
        and initial_state.dtype == torch.float32
        and initial_state.device == q.device
        and initial_state.shape == (q.shape[0], q.shape[2], q.shape[-1], v.shape[-1])
        and initial_state.is_contiguous()
        and triton.runtime.driver.active.get_current_target().arch == 'Ascend910B4-1'
    )


def chunk_gdn2_fwd_infer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    chunk_size: int = 16,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
    state_v_first: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    cp_context = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """FlashKDA-style fused inference forward for GDN-2.

    Args follow ``fla.ops.gdn2.chunk_gdn2`` where possible.

    Important differences from the training path:
    - Only inference forward is implemented.
    - ``chunk_size`` defaults to 16; 64 supports dense inputs with initial and final FP32 state.
    - ``b`` is the post-activation erase gate [B,T,H,K].
    - ``w`` is the post-activation write gate [B,T,H,V].
    - ``safe_gate`` only affects validation; the actual gated activation path
      is selected by passing ``lower_bound`` with ``use_gate_in_kernel=True``.
    """
    if cp_context is not None:
        raise NotImplementedError("chunk_gdn2_fwd_infer currently does not support context parallelism.")
    if disable_recompute:
        # Kept for signature compatibility; inference does not use recompute.
        pass
    if chunk_size not in (16, 32, 64):
        raise ValueError(f"Flash-style GDN-2 fused inference requires chunk_size in (16, 32, 64), got {chunk_size}.")
    if chunk_size == 64 and not (
        cu_seqlens is None and chunk_indices is None
        and not use_qk_l2norm_in_kernel and not use_gate_in_kernel
        and not state_v_first and not return_intermediate_states
        and output_final_state
        and _eligible_64(q, k, v, g, b, w, initial_state, scale)
    ):
        chunk_size = 16
    if chunk_size == 32 and not (
        cu_seqlens is None and chunk_indices is None and output_final_state
        and not (use_qk_l2norm_in_kernel or use_gate_in_kernel or state_v_first or return_intermediate_states)
        and q.dtype == torch.bfloat16 and q.shape[-1] == 256 and q.shape[1] % 32 == 0
        and v.shape[-1] % 128 == 0 and scale in (None, 0.0625)
        and _eligible_64(q, k, v, g, b, w, initial_state, scale)
    ):
        raise NotImplementedError(
            "C32 requires dense BF16, whole 32-token and 128-value panels, K=256, "
            "default scale and FP32 initial and final states."
        )

    if q.shape != k.shape or q.shape != g.shape or q.shape != b.shape:
        raise ValueError(
            f"q, k, g, b must all have shape [B,T,H,K]; got "
            f"q={tuple(q.shape)}, k={tuple(k.shape)}, g={tuple(g.shape)}, b={tuple(b.shape)}."
        )
    if v.shape != w.shape:
        raise ValueError(f"v and w must both have shape [B,T,H,V]; got v={tuple(v.shape)}, w={tuple(w.shape)}.")
    if q.shape[:3] != v.shape[:3]:
        raise ValueError(f"q/k/g/b and v/w must match on [B,T,H]; got q={tuple(q.shape)}, v={tuple(v.shape)}.")
    if chunk_size == 64:
        # Preserve the unpadded channel count in scale and expose no padded rows.
        _, ts, _, ks = q.shape
        vs = v.shape[-1]
        if ks == 1:
            # Rank-one scalar recurrence avoids ill-conditioned triangular inversion.
            out, end = torch.empty_like(v), torch.empty_like(initial_state)
            _one_channel[(q.shape[0]*q.shape[2],triton.cdiv(vs,64))](
                q,k,v,g,b,w,initial_state,out,end,1. if scale is None else scale,ts,q.shape[2],vs)
            return out,end
        if ts%64 or ks%64 or vs%64:
            def aligned(x):
                return torch.nn.functional.pad(x,(0, -x.shape[-1]%64, 0, 0, 0, -ts%64))
            state = torch.nn.functional.pad(initial_state, (0,-vs%64,0,-ks%64))
            out, end = chunk_gdn2_fwd_infer(
                *map(aligned, (q,k,v,g,b,w)), initial_state=state, output_final_state=True,
                scale=ks ** -0.5 if scale is None else scale, chunk_size=64,
            )
            return out[:,:ts,:,:vs].contiguous(), end[:,:,:ks,:vs].contiguous()
    if q.shape[-1] > 256 and chunk_size != 64:
        raise ValueError(f"K > 256 requires dense chunk_size=64 with FP32 initial and final state, got K={q.shape[-1]}.")
    if initial_state is not None and initial_state.dtype != torch.float32:
        raise ValueError("initial_state must be float32.")
    if use_gate_in_kernel and A_log is None:
        raise ValueError("A_log must be provided when use_gate_in_kernel=True.")
    if safe_gate and use_gate_in_kernel:
        if lower_bound is None:
            raise ValueError("lower_bound must be set when safe_gate=True and use_gate_in_kernel=True.")
        if not (-5 <= lower_bound < 0):
            raise ValueError(f"lower_bound must be in [-5, 0), got {lower_bound}.")

    if scale is None:
        scale = q.shape[-1] ** -0.5

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)

    use_wide = chunk_size == 64 and _wide is not None and _wide.supports(q, v, scale)
    if use_wide and q.shape[-1] == 64:
        # The single-panel Struct fallback stores W and QG separately.
        lo, hi = torch.stack(torch.aminmax(g)).cpu().tolist()
        if lo > -1.0 and hi <= 0.0:
            ww, u, _, kg, aq, _, last = _wide.prepare(q, k, v, g, b, w)
            return _wide.scan(ww, kg, u, aq, last, initial_state)
        use_wide = False

    # The packed scan expects QG to include the default query scale.
    scale_qg = (
        chunk_size == 16
        and q.dtype == torch.bfloat16
        and q.shape[-1] == 256
        and scale == 0.0625
        and cu_seqlens is None
        and not use_qk_l2norm_in_kernel
        and not use_gate_in_kernel
    ) or use_wide
    w_wy, u_wy, qg, kg, Aqk, _Akk, g_cumsum = chunk_gdn2_fwd_intra_infer(
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        w_gate=w,
        scale=scale,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        lower_bound=lower_bound if use_gate_in_kernel else None,
        A_log=A_log if use_gate_in_kernel else None,
        dt_bias=dt_bias if use_gate_in_kernel else None,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        scale_qg=scale_qg,
    )

    return chunk_gdn2_fwd_h_o_infer(
        kg=kg,
        w_wy=w_wy,
        u_wy=u_wy,
        gk=g_cumsum,
        qg=qg,
        Aqk=Aqk,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        return_intermediate_states=return_intermediate_states,
        state_v_first=state_v_first,
        scale_qg=scale_qg,
        output_dtype=v.dtype,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )


# Backward-compatible alias if you register it as an op directly.
chunk_gdn2_flashKDA = chunk_gdn2_fwd_infer
