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

"""Ascend 910B UB-safe chunked MesaNet (`chunk_mesa_net`) with panel-tiled backward kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices
from flag_attn.FLA.mesa_net.chunk import _rescale, _upstream_grad_scale, check_mesa_net_inputs
from flag_attn.FLA.mesa_net.chunk_h import chunk_mesa_bwd_dh, chunk_mesa_fwd_h
from flag_attn.FLA.mesa_net.l2norm import l2norm_bwd, l2norm_fwd
from flag_attn.FLA.mesa_net.utils import RCP_LN2, mesa_chunk_local_cumsum as chunk_local_cumsum
from flag_attn.FLA.utils import exp2
from flag_attn.utils import input_guard


@triton.jit
def _as_lhs(tile):
    # Prevent Ascend UB aliasing when reusing a dot's left operand.
    return tile + 0


@triton.jit
def _ascend_chunk_update_once(
    b_p,
    b_k,
    b_v,
    b_m,
    b_g_exp_q,
    b_h,
    b_lamb,
):
    b_s = tl.dot(_as_lhs(b_p.to(b_k.dtype)), tl.trans(b_k))
    b_o = tl.dot(_as_lhs((b_s * b_m).to(b_v.dtype)), b_v)
    b_o = b_o + tl.dot(_as_lhs((b_p * b_g_exp_q).to(b_h.dtype)), b_h)
    if b_lamb is not None:
        b_o += b_lamb[None, :] * b_p
    return b_o


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "STORE_Q_FINAL": lambda args: args["q_final"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def _ascend_chunk_fwd_mesa_cg_kernel(
    q,
    q_final,
    k,
    h,
    o,
    v,
    h_kv,
    g,
    beta,
    lamb,
    cu_seqlens,
    chunk_indices,
    T,
    max_CG_iteration: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STORE_Q_FINAL: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    h += (i_tg * H + i_h).to(tl.int64) * (K * K)
    g += bos * H + i_h
    beta += bos * H + i_h
    lamb += i_h * K
    o += (bos * H + i_h) * K
    v += (bos * H + i_h) * K
    h_kv += (i_tg * H + i_h).to(tl.int64) * (K * K)

    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_tk = m_t[:, None] & m_k[None, :]
    m_kk = m_k[:, None] & m_k[None, :]

    b_h = tl.load(h + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0)
    b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)

    b_g = tl.load(g + o_t * H, mask=m_t, other=0.0).to(tl.float32)
    b_beta = tl.load(beta + o_t * H, mask=m_t, other=0.0).to(tl.float32)
    b_lamb = tl.load(lamb + o_k, mask=m_k, other=0.0).to(tl.float32)

    m_s = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_m = tl.where(m_s, exp2(tl.where(m_s, b_g[:, None] - b_g[None, :], 0.0)) * b_beta[None, :], 0.0)
    b_g_exp_q = tl.where(m_t, exp2(b_g), 0.0)[:, None]

    b_x = tl.zeros([BT, BK], dtype=tl.float32)
    b_r = tl.zeros([BT, BK], dtype=tl.float32) + b_q
    b_p = tl.zeros([BT, BK], dtype=tl.float32) + b_q
    b_delta_old = tl.sum(b_r * b_r, axis=1)

    for _ in range(max_CG_iteration):
        b_o = _ascend_chunk_update_once(b_p, b_k, b_k, b_m, b_g_exp_q, b_h, b_lamb)
        alpha = b_delta_old / (tl.sum(b_p * b_o, axis=1) + 1e-5)
        b_x += alpha[:, None] * b_p
        b_r = b_r - alpha[:, None] * b_o
        b_delta_new = tl.sum(b_r * b_r, axis=1)
        b_p = b_r + (b_delta_new / (b_delta_old + 1e-5))[:, None] * b_p
        b_delta_old = b_delta_new

    if STORE_Q_FINAL:
        q_final += (bos * H + i_h) * K
        p_q_final = q_final + o_t[:, None] * (H * K) + o_k[None, :]
        tl.store(p_q_final, b_x.to(p_q_final.dtype.element_ty), mask=m_tk)

    b_h_kv = tl.load(h_kv + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0)
    b_v = tl.load(v + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_o = _ascend_chunk_update_once(b_x, b_k, b_v, b_m, b_g_exp_q, b_h_kv, None)
    p_o = o + o_t[:, None] * (H * K) + o_k[None, :]
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_tk)


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def _ascend_chunk_bwd_mesa_cg_kernel(
    dq,
    dq_final,
    k,
    h,
    g,
    beta,
    lamb,
    cu_seqlens,
    chunk_indices,
    T,
    max_CG_iteration: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T

    dq += (bos * H + i_h) * K
    dq_final += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    h += (i_tg * H + i_h).to(tl.int64) * (K * K)
    g += bos * H + i_h
    beta += bos * H + i_h
    lamb += i_h * K

    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_tk = m_t[:, None] & m_k[None, :]
    m_kk = m_k[:, None] & m_k[None, :]

    b_h = tl.load(h + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0)
    b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_q = tl.load(dq + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)

    b_g = tl.load(g + o_t * H, mask=m_t, other=0.0).to(tl.float32)
    b_beta = tl.load(beta + o_t * H, mask=m_t, other=0.0).to(tl.float32)
    b_lamb = tl.load(lamb + o_k, mask=m_k, other=0.0).to(tl.float32)

    m_s = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_m = tl.where(m_s, exp2(tl.where(m_s, b_g[:, None] - b_g[None, :], 0.0)) * b_beta[None, :], 0.0)
    b_g_exp_q = tl.where(m_t, exp2(b_g), 0.0)[:, None]

    b_x = tl.zeros([BT, BK], dtype=tl.float32)
    b_r = tl.zeros([BT, BK], dtype=tl.float32) + b_q
    b_p = tl.zeros([BT, BK], dtype=tl.float32) + b_q
    b_delta_old = tl.sum(b_r * b_r, axis=1)

    for _ in range(max_CG_iteration):
        b_o = _ascend_chunk_update_once(b_p, b_k, b_k, b_m, b_g_exp_q, b_h, b_lamb)
        alpha = b_delta_old / (tl.sum(b_p * b_o, axis=1) + 1e-5)
        b_x += alpha[:, None] * b_p
        b_r = b_r - alpha[:, None] * b_o
        b_delta_new = tl.sum(b_r * b_r, axis=1)
        b_p = b_r + (b_delta_new / (b_delta_old + 1e-5))[:, None] * b_p
        b_delta_old = b_delta_new

    p_q_final = dq_final + o_t[:, None] * (H * K) + o_k[None, :]
    tl.store(p_q_final, b_x.to(p_q_final.dtype.element_ty), mask=m_tk)


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def _ascend_h_kv_bwd_intra_dkv_kernel(
    q_star,
    k,
    v,
    beta,
    h_kv,
    g,
    do,
    dh_kv,
    dk_beta,
    dg,
    dv,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BS: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Panel-tiled intra-chunk dkv/dg kernel fitting comfortably in 192 KB Ascend UB."""
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T

    v += (bos * H + i_h) * V
    do += (bos * H + i_h) * V
    h_kv += (i_tg * H + i_h).to(tl.int64) * (K * V)
    dh_kv += (i_tg * H + i_h).to(tl.int64) * (K * V)
    q_star += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    beta += bos * H + i_h
    g += bos * H + i_h
    dg += bos * H + i_h
    dk_beta += (bos * H + i_h) * K
    dv += (bos * H + i_h) * V

    b_beta = tl.load(beta + o_t * H, mask=m_t, other=0.0)
    b_g = tl.load(g + o_t * H, mask=m_t, other=0.0).to(tl.float32)
    last_idx = tl.minimum(i_t * BT + BT, T) - 1
    b_g_last = tl.load(g + last_idx * H).to(tl.float32)

    m_s = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_m = tl.where(m_s, exp2(tl.where(m_s, b_g[:, None] - b_g[None, :], 0.0)), 0.0)

    b_s = tl.zeros([BT, BT], dtype=tl.float32)
    for kp in tl.static_range(BK // BS):
        o_kp = kp * BS + tl.arange(0, BS)
        m_kp = m_t[:, None] & (o_kp[None, :] < K)
        b_q_p = tl.load(q_star + o_t[:, None] * (H * K) + o_kp[None, :], mask=m_kp, other=0.0)
        b_k_p = tl.load(k + o_t[:, None] * (H * K) + o_kp[None, :], mask=m_kp, other=0.0)
        b_k_p = (b_k_p * b_beta[:, None]).to(b_k_p.dtype)
        b_s += tl.dot(_as_lhs(b_q_p), tl.trans(b_k_p))
    b_s = b_s * b_m

    b_ds = tl.zeros([BT, BT], dtype=tl.float32)
    for vp in tl.static_range(BV // BS):
        o_vp = vp * BS + tl.arange(0, BS)
        m_vp = m_t[:, None] & (o_vp[None, :] < V)
        b_v_p = tl.load(v + o_t[:, None] * (H * V) + o_vp[None, :], mask=m_vp, other=0.0)
        b_do_p = tl.load(do + o_t[:, None] * (H * V) + o_vp[None, :], mask=m_vp, other=0.0)
        b_ds += tl.dot(_as_lhs(b_do_p.to(b_v_p.dtype)), tl.trans(b_v_p))

    b_dm = tl.where(tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :], b_s * b_ds, 0.0)
    b_dg = tl.sum(b_dm, axis=1) - tl.sum(b_dm, axis=0)

    b_h_dh_sum = tl.zeros([1], dtype=tl.float32)
    for kp in tl.static_range(BK // BS):
        o_kp = kp * BS + tl.arange(0, BS)
        for vp in tl.static_range(BV // BS):
            o_vp = vp * BS + tl.arange(0, BS)
            m_h_p = (o_vp[:, None] < V) & (o_kp[None, :] < K)
            b_h_p = tl.load(h_kv + o_vp[:, None] + o_kp[None, :] * V, mask=m_h_p, other=0.0).to(tl.float32)
            b_dh_p = tl.load(dh_kv + o_vp[:, None] + o_kp[None, :] * V, mask=m_h_p, other=0.0).to(tl.float32)
            b_h_dh_sum += tl.sum(b_h_p * b_dh_p)
    b_dg_last = b_h_dh_sum * exp2(b_g_last)

    b_g_exp_k = tl.where(m_t, exp2(-b_g + b_g_last), 0.0)
    b_ds_m = b_ds * b_m
    b_ds_t = tl.trans(b_ds_m.to(q_star.dtype.element_ty))
    b_s_t = tl.trans(b_s.to(do.dtype.element_ty))

    for kp in tl.static_range(BK // BS):
        o_kp = kp * BS + tl.arange(0, BS)
        m_kp = m_t[:, None] & (o_kp[None, :] < K)
        b_dk_p = tl.zeros([BT, BS], dtype=tl.float32)
        for vp in tl.static_range(BV // BS):
            o_vp = vp * BS + tl.arange(0, BS)
            m_vp = m_t[:, None] & (o_vp[None, :] < V)
            m_h_p = (o_vp[:, None] < V) & (o_kp[None, :] < K)
            b_v_p = tl.load(v + o_t[:, None] * (H * V) + o_vp[None, :], mask=m_vp, other=0.0)
            b_dh_p = tl.load(dh_kv + o_vp[:, None] + o_kp[None, :] * V, mask=m_h_p, other=0.0)
            b_dk_p += tl.dot(_as_lhs(b_v_p), b_dh_p.to(b_v_p.dtype))
        b_dk_p = b_dk_p * b_g_exp_k[:, None]

        b_k_p = tl.load(k + o_t[:, None] * (H * K) + o_kp[None, :], mask=m_kp, other=0.0)
        b_k_p = (b_k_p * b_beta[:, None]).to(b_k_p.dtype)
        b_dg_last += tl.sum(b_dk_p * b_k_p)
        b_dg -= tl.sum(b_dk_p * b_k_p, axis=1)

        b_q_p = tl.load(q_star + o_t[:, None] * (H * K) + o_kp[None, :], mask=m_kp, other=0.0)
        b_dk_p += tl.dot(_as_lhs(b_ds_t), b_q_p)
        p_dk = dk_beta + o_t[:, None] * (H * K) + o_kp[None, :]
        tl.store(p_dk, b_dk_p.to(p_dk.dtype.element_ty), mask=m_kp)

    for vp in tl.static_range(BV // BS):
        o_vp = vp * BS + tl.arange(0, BS)
        m_vp = m_t[:, None] & (o_vp[None, :] < V)
        b_dv_p = tl.zeros([BT, BS], dtype=tl.float32)
        for kp in tl.static_range(BK // BS):
            o_kp = kp * BS + tl.arange(0, BS)
            m_kp = m_t[:, None] & (o_kp[None, :] < K)
            m_h_p = (o_vp[:, None] < V) & (o_kp[None, :] < K)
            b_k_p = tl.load(k + o_t[:, None] * (H * K) + o_kp[None, :], mask=m_kp, other=0.0)
            b_k_p = (b_k_p * b_beta[:, None]).to(b_k_p.dtype)
            b_dh_p = tl.load(dh_kv + o_vp[:, None] + o_kp[None, :] * V, mask=m_h_p, other=0.0)
            b_dv_p += tl.dot(_as_lhs(b_k_p), tl.trans(b_dh_p).to(b_k_p.dtype))
        b_dv_p = b_dv_p * b_g_exp_k[:, None]
        b_do_p = tl.load(do + o_t[:, None] * (H * V) + o_vp[None, :], mask=m_vp, other=0.0)
        b_dv_p += tl.dot(_as_lhs(b_s_t), b_do_p)
        p_dv = dv + o_t[:, None] * (H * V) + o_vp[None, :]
        tl.store(p_dv, b_dv_p.to(p_dv.dtype.element_ty), mask=m_vp)

    b_dg = tl.where(o_t < last_idx, b_dg, b_dg + b_dg_last)
    tl.store(dg + o_t * H, b_dg.to(dg.dtype.element_ty), mask=m_t)


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def _ascend_h_kv_bwd_intra_dq_kernel(
    q_star,
    k,
    v,
    beta,
    h_kv,
    g,
    do,
    dq,
    dg_prev,
    dg,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BS: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Panel-tiled intra-chunk dq/dg kernel fitting comfortably in 192 KB Ascend UB."""
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T

    v += (bos * H + i_h) * V
    do += (bos * H + i_h) * V
    h_kv += (i_tg * H + i_h).to(tl.int64) * (K * V)
    q_star += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    beta += bos * H + i_h
    g += bos * H + i_h
    dg_prev += bos * H + i_h
    dg += bos * H + i_h
    dq += (bos * H + i_h) * K

    b_beta = tl.load(beta + o_t * H, mask=m_t, other=0.0)
    b_g = tl.load(g + o_t * H, mask=m_t, other=0.0).to(tl.float32)

    m_s = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_m = tl.where(m_s, exp2(tl.where(m_s, b_g[:, None] - b_g[None, :], 0.0)), 0.0)

    b_ds = tl.zeros([BT, BT], dtype=tl.float32)
    for vp in tl.static_range(BV // BS):
        o_vp = vp * BS + tl.arange(0, BS)
        m_vp = m_t[:, None] & (o_vp[None, :] < V)
        b_v_p = tl.load(v + o_t[:, None] * (H * V) + o_vp[None, :], mask=m_vp, other=0.0)
        b_do_p = tl.load(do + o_t[:, None] * (H * V) + o_vp[None, :], mask=m_vp, other=0.0)
        b_ds += tl.dot(_as_lhs(b_do_p.to(b_v_p.dtype)), tl.trans(b_v_p))
    b_ds_m = (b_ds * b_m).to(k.dtype.element_ty)

    b_g_exp_q = tl.where(m_t, exp2(b_g), 0.0)
    b_dg = tl.load(dg_prev + o_t * H, mask=m_t, other=0.0).to(tl.float32)

    for kp in tl.static_range(BK // BS):
        o_kp = kp * BS + tl.arange(0, BS)
        m_kp = m_t[:, None] & (o_kp[None, :] < K)
        b_dq_p = tl.zeros([BT, BS], dtype=tl.float32)
        for vp in tl.static_range(BV // BS):
            o_vp = vp * BS + tl.arange(0, BS)
            m_vp = m_t[:, None] & (o_vp[None, :] < V)
            m_h_p = (o_vp[:, None] < V) & (o_kp[None, :] < K)
            b_do_p = tl.load(do + o_t[:, None] * (H * V) + o_vp[None, :], mask=m_vp, other=0.0)
            b_h_p = tl.load(h_kv + o_vp[:, None] + o_kp[None, :] * V, mask=m_h_p, other=0.0)
            b_dq_p += tl.dot(_as_lhs(b_do_p), b_h_p.to(b_do_p.dtype))
        b_dq_p = b_dq_p * b_g_exp_q[:, None]

        b_q_p = tl.load(q_star + o_t[:, None] * (H * K) + o_kp[None, :], mask=m_kp, other=0.0)
        b_dg += tl.sum(b_dq_p * b_q_p, axis=1)

        b_k_p = tl.load(k + o_t[:, None] * (H * K) + o_kp[None, :], mask=m_kp, other=0.0)
        b_k_p = (b_k_p * b_beta[:, None]).to(b_k_p.dtype)
        b_dq_p += tl.dot(_as_lhs(b_ds_m), b_k_p)
        p_dq = dq + o_t[:, None] * (H * K) + o_kp[None, :]
        tl.store(p_dq, b_dq_p.to(p_dq.dtype.element_ty), mask=m_kp)

    tl.store(dg + o_t * H, b_dg.to(dg.dtype.element_ty), mask=m_t)


def _ascend_h_kv_bwd_intra_fn(
    q_star: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    h_kv: torch.Tensor,
    dh_kv: torch.Tensor,
    g: torch.Tensor,
    do: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    BK = max(triton.next_power_of_2(K), 16)
    BV = max(triton.next_power_of_2(V), 16)
    BS = min(BK, BV, 64)
    dq = torch.empty_like(q_star, dtype=torch.float32)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dg = torch.empty_like(g)
    grid = (NT, B * H)
    _ascend_h_kv_bwd_intra_dkv_kernel[grid](
        q_star=q_star,
        k=k,
        v=v,
        beta=beta,
        h_kv=h_kv,
        g=g,
        do=do,
        dh_kv=dh_kv,
        dk_beta=dk,
        dg=dg,
        dv=dv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        BS=BS,
        num_warps=4,
        num_stages=1,
    )
    dg_final = torch.empty_like(dg)
    _ascend_h_kv_bwd_intra_dq_kernel[grid](
        q_star=q_star,
        k=k,
        v=v,
        beta=beta,
        h_kv=h_kv,
        g=g,
        do=do,
        dg=dg_final,
        dg_prev=dg,
        dq=dq,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        BS=BS,
        num_warps=4,
        num_stages=1,
    )
    return dq, dk, dv, dg_final


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def _ascend_h_kk_bwd_intra_kernel(
    k,
    beta,
    h,
    dh,
    g,
    q_star,
    dq,
    dk,
    dg,
    dbeta,
    dk_beta,
    dlamb,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BS: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Panel-tiled intra-chunk H_kk backward kernel fitting cleanly in 192 KB Ascend UB."""
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T

    q_star += (bos * H + i_h) * V
    dq += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * (K * V)
    dh += (i_tg * H + i_h).to(tl.int64) * (K * V)
    k += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    dk_beta += (bos * H + i_h) * K
    dlamb += (i_tg * H + i_h).to(tl.int64) * K
    beta += bos * H + i_h
    dbeta += bos * H + i_h
    g += bos * H + i_h
    dg += bos * H + i_h

    b_g = tl.load(g + o_t * H, mask=m_t, other=0.0).to(tl.float32)
    last_idx = tl.minimum(i_t * BT + BT, T) - 1
    b_g_last = tl.load(g + last_idx * H).to(tl.float32)
    b_gk = tl.where(m_t, exp2(b_g_last - b_g), 0.0)
    b_g_exp_q = tl.where(m_t, exp2(b_g), 0.0)
    b_beta = tl.load(beta + o_t * H, mask=m_t, other=0.0)

    m_s = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_m = tl.where(m_s, exp2(tl.where(m_s, b_g[:, None] - b_g[None, :], 0.0)), 0.0)

    b_s = tl.zeros([BT, BT], dtype=tl.float32)
    b_ds = tl.zeros([BT, BT], dtype=tl.float32)
    for cp in tl.static_range(BK // BS):
        o_cp = cp * BS + tl.arange(0, BS)
        m_cp = o_cp < K
        m_tcp = m_t[:, None] & m_cp[None, :]
        b_qs_p = tl.load(q_star + o_t[:, None] * (H * V) + o_cp[None, :], mask=m_tcp, other=0.0)
        b_dq_p = tl.load(dq + o_t[:, None] * (H * V) + o_cp[None, :], mask=m_tcp, other=0.0)
        b_dlamb_p = -tl.sum(b_qs_p * b_dq_p, axis=0)
        tl.store(dlamb + o_cp, b_dlamb_p.to(dlamb.dtype.element_ty), mask=m_cp)

        b_v_p = tl.load(k + o_t[:, None] * (H * K) + o_cp[None, :], mask=m_tcp, other=0.0)
        b_k_p = (b_v_p * b_beta[:, None]).to(b_v_p.dtype)
        b_s += tl.dot(_as_lhs(b_qs_p), tl.trans(b_k_p))
        b_ds += tl.dot(_as_lhs(b_dq_p), tl.trans(b_v_p))

    b_s = b_s * b_m
    b_dm = tl.where(tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :], b_s * b_ds, 0.0)
    b_dg = tl.sum(b_dm, axis=1) - tl.sum(b_dm, axis=0)

    b_dh_h_sum = tl.zeros([1], dtype=tl.float32)
    for vp in tl.static_range(BK // BS):
        o_vp = vp * BS + tl.arange(0, BS)
        for kp in tl.static_range(BK // BS):
            o_kp = kp * BS + tl.arange(0, BS)
            m_hp = (o_vp[:, None] < V) & (o_kp[None, :] < K)
            b_h_p = tl.load(h + o_vp[:, None] + o_kp[None, :] * V, mask=m_hp, other=0.0).to(tl.float32)
            b_dh_p = tl.load(dh + o_vp[:, None] + o_kp[None, :] * V, mask=m_hp, other=0.0).to(tl.float32)
            b_dh_h_sum += tl.sum(b_dh_p * b_h_p)
    b_dg_last = b_dh_h_sum * exp2(b_g_last)

    b_s_t = tl.trans(b_s.to(dq.dtype.element_ty))
    b_ds_m = b_ds * b_m
    b_dsm_t = tl.trans(b_ds_m.to(q_star.dtype.element_ty))

    b_dbeta = tl.zeros([BT], dtype=tl.float32)
    for op in tl.static_range(BK // BS):
        o_op = op * BS + tl.arange(0, BS)
        m_op = o_op < K
        m_top = m_t[:, None] & m_op[None, :]

        b_dq_op = tl.load(dq + o_t[:, None] * (H * V) + o_op[None, :], mask=m_top, other=0.0)
        b_dv_p = tl.dot(_as_lhs(b_s_t), b_dq_op)
        b_qs_op = tl.load(q_star + o_t[:, None] * (H * V) + o_op[None, :], mask=m_top, other=0.0)
        b_dk_p = tl.dot(_as_lhs(b_dsm_t), b_qs_op)

        b_dk2_p = tl.zeros([BT, BS], dtype=tl.float32)
        b_dv2_p = tl.zeros([BT, BS], dtype=tl.float32)
        b_dq_h_p = tl.zeros([BT, BS], dtype=tl.float32)
        for cp in tl.static_range(BK // BS):
            o_cp = cp * BS + tl.arange(0, BS)
            m_cp = o_cp < K
            m_tcp = m_t[:, None] & m_cp[None, :]

            b_v_cp = tl.load(k + o_t[:, None] * (H * K) + o_cp[None, :], mask=m_tcp, other=0.0)
            b_k_cp = (b_v_cp * b_beta[:, None]).to(b_v_cp.dtype)
            b_dq_cp = tl.load(dq + o_t[:, None] * (H * V) + o_cp[None, :], mask=m_tcp, other=0.0)

            b_h_op_cp = tl.load(h + o_op[:, None] + o_cp[None, :] * V, mask=(o_op[:, None] < V) & m_cp[None, :], other=0.0)
            b_dq_h_p += tl.dot(_as_lhs(b_dq_cp.to(b_h_op_cp.dtype)), tl.trans(b_h_op_cp))

            b_dh_cp_op = tl.load(dh + o_cp[:, None] + o_op[None, :] * V, mask=(o_cp[:, None] < V) & m_op[None, :], other=0.0)
            b_dk2_p += tl.dot(_as_lhs(b_v_cp), b_dh_cp_op.to(b_v_cp.dtype))

            b_dh_op_cp = tl.load(dh + o_op[:, None] + o_cp[None, :] * V, mask=(o_op[:, None] < V) & m_cp[None, :], other=0.0)
            b_dv2_p += tl.dot(_as_lhs(b_k_cp), tl.trans(b_dh_op_cp).to(b_k_cp.dtype))

        b_dg += tl.sum(b_dq_h_p * b_g_exp_q[:, None] * b_qs_op, axis=1)
        b_dk2_p = b_dk2_p * b_gk[:, None]
        b_dv_p += b_dv2_p * b_gk[:, None]

        b_v_op = tl.load(k + o_t[:, None] * (H * K) + o_op[None, :], mask=m_top, other=0.0)
        b_k_op = (b_v_op * b_beta[:, None]).to(b_v_op.dtype)
        b_dg -= tl.sum(b_dk2_p * b_k_op, axis=1)
        b_dg_last += tl.sum(b_dk2_p * b_k_op)
        b_dk_p += b_dk2_p

        b_dk_p -= tl.load(dk_beta + o_t[:, None] * (H * K) + o_op[None, :], mask=m_top, other=0.0)
        b_dbeta += tl.sum(b_dk_p * b_v_op, axis=1)
        b_dk_out = -(b_dk_p * b_beta[:, None] + b_dv_p)
        tl.store(dk + o_t[:, None] * (H * K) + o_op[None, :], b_dk_out.to(dk.dtype.element_ty), mask=m_top)

    b_dg = tl.where(o_t < last_idx, b_dg, b_dg + b_dg_last)
    tl.store(dg + o_t * H, -b_dg.to(dg.dtype.element_ty), mask=m_t)
    tl.store(dbeta + o_t * H, -b_dbeta.to(dbeta.dtype.element_ty), mask=m_t)


def _ascend_h_kk_bwd_intra_fn(
    k: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    q_star: torch.Tensor,
    dq: torch.Tensor,
    dk_beta: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K = k.shape
    V = K
    BT = min(chunk_size, max(16, triton.next_power_of_2(T)))
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    BK = max(triton.next_power_of_2(K), 16)
    BS = min(BK, 64)
    dk = torch.empty_like(k)
    dg = torch.empty_like(g)
    dbeta = torch.empty_like(beta)
    dlamb = torch.empty(B, NT, H, K, dtype=torch.float32, device=k.device)
    grid = (NT, B * H)

    _ascend_h_kk_bwd_intra_kernel[grid](
        k=k,
        h=h,
        dh=dh,
        g=g,
        q_star=q_star,
        beta=beta,
        dbeta=dbeta,
        dq=dq,
        dk=dk,
        dk_beta=dk_beta,
        dg=dg,
        dlamb=dlamb,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BS=BS,
        num_warps=4,
        num_stages=1,
    )
    dlamb = dlamb.sum([0, 1])
    return dk, dg, dlamb, dbeta


def _ascend_chunk_mesa_cg_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    h_kv: torch.Tensor,
    g_local_cumsum: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int,
    max_CG_iteration: int,
    chunk_indices: torch.LongTensor | None,
    store_q_final: bool,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    B, T, H, K = q.shape
    q_final = torch.empty_like(q, dtype=torch.float16) if store_q_final else None
    o = torch.empty_like(v)
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    NT = triton.cdiv(T, chunk_size) if cu_seqlens is None else len(chunk_indices)
    BK = max(triton.next_power_of_2(K), 16)
    _ascend_chunk_fwd_mesa_cg_kernel[(NT, B * H)](
        q=q,
        q_final=q_final,
        k=k,
        h=h,
        o=o,
        v=v,
        h_kv=h_kv,
        g=g_local_cumsum,
        beta=beta,
        lamb=lamb,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        max_CG_iteration=max_CG_iteration,
        H=H,
        K=K,
        BT=chunk_size,
        BK=BK,
        num_warps=4,
        num_stages=1,
    )
    return q_final, o


def _ascend_chunk_mesa_cg_bwd(
    dq: torch.Tensor,
    k: torch.Tensor,
    h: torch.Tensor,
    g_local_cumsum: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int,
    max_CG_iteration: int,
    chunk_indices: torch.LongTensor | None,
) -> torch.Tensor:
    B, T, H, K = dq.shape
    dq_final = torch.empty_like(dq, dtype=torch.float16)
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    NT = triton.cdiv(T, chunk_size) if cu_seqlens is None else len(chunk_indices)
    BK = max(triton.next_power_of_2(K), 16)
    _ascend_chunk_bwd_mesa_cg_kernel[(NT, B * H)](
        dq=dq,
        dq_final=dq_final,
        k=k,
        h=h,
        g=g_local_cumsum,
        beta=beta,
        lamb=lamb,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        max_CG_iteration=max_CG_iteration,
        H=H,
        K=K,
        BT=chunk_size,
        BK=BK,
        num_warps=4,
        num_stages=1,
    )
    return dq_final


class _AscendChunkMesaNetFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    def forward(
        ctx,
        q,
        k,
        v,
        g,
        beta,
        lamb,
        cu_seqlens,
        cu_seqlens_cpu,
        max_CG_iteration,
        h_kk_init,
        h_kv_init,
        output_final_state,
        use_qk_l2norm_in_kernel,
    ):
        chunk_size = 64
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None
            else None
        )

        ctx.q_dtype, ctx.k_dtype, ctx.g_dtype = q.dtype, k.dtype, g.dtype
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q, output_dtype=torch.float16)
            k, k_rstd = l2norm_fwd(k, output_dtype=torch.float16)
        else:
            q_rstd, k_rstd = None, None
            q = q.to(torch.float16)
            k = k.to(torch.float16)

        g_cumsum = chunk_local_cumsum(
            g,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        h_kk, h_kv, h_kk_final, h_kv_final = chunk_mesa_fwd_h(
            k=k,
            v=v,
            g=g_cumsum,
            beta=beta,
            h_init=h_kk_init,
            h_kv_init=h_kv_init,
            output_final_state=output_final_state,
            states_in_fp32=False,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        )
        q_star, o = _ascend_chunk_mesa_cg_fwd(
            q=q,
            k=k,
            v=v,
            h=h_kk,
            h_kv=h_kv,
            g_local_cumsum=g_cumsum,
            beta=beta,
            lamb=lamb,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            max_CG_iteration=max_CG_iteration,
            chunk_indices=chunk_indices,
            store_q_final=True,
        )
        ctx.max_CG_iteration = max_CG_iteration
        ctx.chunk_size = chunk_size
        ctx.cu_seqlens = cu_seqlens
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g_cumsum,
            beta,
            lamb,
            h_kk_init,
            h_kv_init,
            q_star,
            o,
            chunk_indices,
        )
        return o, h_kk_final, h_kv_final

    @staticmethod
    @input_guard
    def backward(ctx, do, dh_kk_final=None, dh_kv_final=None):
        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            beta,
            lamb,
            h_kk_init,
            h_kv_init,
            q_star,
            o,
            chunk_indices,
        ) = ctx.saved_tensors
        if do is None:
            do = torch.zeros_like(o)

        scale = _upstream_grad_scale(do, dh_kk_final, dh_kv_final)
        do, dh_kk_final, dh_kv_final = (_rescale(x, scale) for x in (do, dh_kk_final, dh_kv_final))

        chunk_size = ctx.chunk_size
        cu_seqlens = ctx.cu_seqlens
        h_kk, h_kv, _, _ = chunk_mesa_fwd_h(
            k=k,
            v=v,
            g=g,
            beta=beta,
            h_init=h_kk_init,
            h_kv_init=h_kv_init,
            output_final_state=False,
            states_in_fp32=False,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        )
        dh_kv, dh0_kv = chunk_mesa_bwd_dh(
            q=q_star,
            k=k,
            v=v,
            g=g,
            do=do,
            h0=h_kv_init,
            dht=dh_kv_final,
            states_in_fp32=False,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            scale=1.0,
            chunk_indices=chunk_indices,
        )
        dq, dk_beta, dv, dg = _ascend_h_kv_bwd_intra_fn(
            q_star=q_star,
            k=k,
            v=v,
            beta=beta,
            h_kv=h_kv,
            dh_kv=dh_kv,
            g=g,
            do=do,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
        dq = _ascend_chunk_mesa_cg_bwd(
            dq=dq,
            k=k,
            h=h_kk,
            g_local_cumsum=g,
            beta=beta,
            lamb=lamb,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            max_CG_iteration=ctx.max_CG_iteration,
            chunk_indices=chunk_indices,
        )
        dh_kk, dh0_kk = chunk_mesa_bwd_dh(
            q=dq,
            k=k,
            v=k,
            g=g,
            do=q_star,
            h0=h_kk_init,
            dht=-dh_kk_final if dh_kk_final is not None else None,
            states_in_fp32=False,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            scale=1.0,
            chunk_indices=chunk_indices,
        )
        dk, dg2, dlamb, dbeta = _ascend_h_kk_bwd_intra_fn(
            k=k,
            beta=beta,
            g=g,
            h=h_kk,
            dh=dh_kk,
            q_star=q_star,
            dq=dq,
            dk_beta=dk_beta,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
        dg.add_(dg2)
        dg = chunk_local_cumsum(
            dg,
            chunk_size=chunk_size,
            reverse=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        ).to(g)
        if dh0_kk is not None:
            dh0_kk = -dh0_kk

        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)

        inv_scale = scale.reciprocal()
        dq, dk = _rescale(dq, inv_scale, ctx.q_dtype), _rescale(dk, inv_scale, ctx.k_dtype)
        dv = _rescale(dv, inv_scale, v.dtype)
        dg = _rescale(dg, inv_scale, ctx.g_dtype)
        dbeta, dlamb, dh0_kk, dh0_kv = (_rescale(x, inv_scale) for x in (dbeta, dlamb, dh0_kk, dh0_kv))
        return dq, dk, dv, dg, dbeta.to(beta), dlamb.to(lamb), None, None, None, dh0_kk, dh0_kv, None, None


@input_guard
def _ascend_chunk_mesa_net_infer_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    cu_seqlens_cpu: torch.LongTensor | None,
    max_CG_iteration: int,
    h_kk_init: torch.Tensor | None,
    h_kv_init: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    chunk_size = 64
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        if cu_seqlens is not None
        else None
    )
    if use_qk_l2norm_in_kernel:
        q, _ = l2norm_fwd(q, output_dtype=torch.float16)
        k, _ = l2norm_fwd(k, output_dtype=torch.float16)
    else:
        q = q.to(torch.float16)
        k = k.to(torch.float16)

    g_cumsum = chunk_local_cumsum(
        g,
        chunk_size=chunk_size,
        scale=RCP_LN2,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    h_kk, h_kv, h_kk_final, h_kv_final = chunk_mesa_fwd_h(
        k=k,
        v=v,
        g=g_cumsum,
        beta=beta,
        h_init=h_kk_init,
        h_kv_init=h_kv_init,
        output_final_state=output_final_state,
        states_in_fp32=False,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    _, o = _ascend_chunk_mesa_cg_fwd(
        q=q,
        k=k,
        v=v,
        h=h_kk,
        h_kv=h_kv,
        g_local_cumsum=g_cumsum,
        beta=beta,
        lamb=lamb,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        max_CG_iteration=max_CG_iteration,
        chunk_indices=chunk_indices,
        store_q_final=False,
    )
    return o, h_kk_final, h_kv_final


@torch.compiler.disable
def chunk_mesa_net(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    h_kk_init: torch.Tensor | None = None,
    h_kv_init: torch.Tensor | None = None,
    output_final_state: bool = False,
    max_CG_iteration: int = 30,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Ascend 910B UB-safe chunked MesaNet forward and backward."""
    check_mesa_net_inputs(q, k, v, g, beta, lamb, h_kk_init, h_kv_init, max_CG_iteration, cu_seqlens)

    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, g, beta, lamb, h_kk_init, h_kv_init)
    )
    if not needs_grad:
        return _ascend_chunk_mesa_net_infer_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            lamb=lamb,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            max_CG_iteration=max_CG_iteration,
            h_kk_init=h_kk_init,
            h_kv_init=h_kv_init,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

    o, final_state_kk, final_state_kv = _AscendChunkMesaNetFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        lamb,
        cu_seqlens,
        cu_seqlens_cpu,
        max_CG_iteration,
        h_kk_init,
        h_kv_init,
        output_final_state,
        use_qk_l2norm_in_kernel,
    )
    return o, final_state_kk, final_state_kv
