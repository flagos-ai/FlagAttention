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

"""Ascend 910B4 UB-safe chunkwise Triadic Gated DeltaNet backend.

Replaces the generic ``triadic_intra_r`` helper (which triggers a BiShengIR
3.5.1 bytecode parsing error in ``bishengir-opt``) with a clean loop over
``E``, and keeps state tiles within the 192KB UB budget.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets
from flag_attn.FLA.triadic_gdn.chunk_bwd import (
    chunk_triadic_gdn_bwd_kernel_dhu,
    chunk_triadic_gdn_bwd_kernel_gate,
    chunk_triadic_gdn_bwd_kernel_inter,
)
from flag_attn.FLA.triadic_gdn.chunk_fwd import (
    chunk_triadic_gdn_fwd_kernel_h,
    chunk_triadic_gdn_local_cumsum,
)
from flag_attn.FLA.triadic_gdn.solve_tril import solve_tril
from flag_attn.FLA.utils import exp
from flag_attn.utils import input_guard


@triton.jit
def _triadic_intra_r_ascend(
    k2,
    q2,
    g,
    bos,
    i_t,
    i_h,
    T,
    H: tl.constexpr,
    E: tl.constexpr,
    BT: tl.constexpr,
):
    o_i = tl.arange(0, BT)
    o_t = i_t * BT + o_i
    m_t = o_t < T
    m_c = (o_i[:, None] >= o_i[None, :]) & m_t[:, None] & m_t[None, :]
    b_R = tl.zeros([BT, BT], dtype=tl.float32)
    b_Rq = tl.zeros([BT, BT], dtype=tl.float32)
    p_e = (bos + o_t) * H * E + i_h * E
    for i_e in range(E):
        b_g = tl.load(g + p_e + i_e, mask=m_t, other=0.0).to(tl.float32)
        b_k2 = tl.load(k2 + p_e + i_e, mask=m_t, other=0.0).to(tl.float32)
        b_q2 = tl.load(q2 + p_e + i_e, mask=m_t, other=0.0).to(tl.float32)
        b_d = tl.where(m_c, exp(tl.where(m_c, b_g[:, None] - b_g[None, :], 0.0)), 0.0)
        b_R += (b_k2[:, None] * b_k2[None, :]) * b_d
        b_Rq += (b_q2[:, None] * b_k2[None, :]) * b_d
    return b_R, b_Rq


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["T"])
def _ascend_triadic_gdn_fwd_kernel_intra(
    q,
    k,
    k2,
    q2,
    g,
    beta,
    A,
    Aqk,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_i = tl.arange(0, BT)
    o_t = i_t * BT + o_i
    m_t = o_t < T
    m_s = (o_i[:, None] > o_i[None, :]) & m_t[:, None] & m_t[None, :]
    p_A = (bos + o_t[:, None]) * H * BT + i_h * BT + o_i[None, :]

    b_R, b_Rq = _triadic_intra_r_ascend(k2, q2, g, bos, i_t, i_h, T, H, E, BT)

    b_kk = tl.zeros([BT, BT], dtype=tl.float32)
    b_qk = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k < K)[None, :]
        b_k = tl.load(k + (bos + o_t[:, None]) * H * K + i_h * K + o_k[None, :], mask=m_k, other=0.0)
        b_q = tl.load(q + (bos + o_t[:, None]) * H * K + i_h * K + o_k[None, :], mask=m_k, other=0.0)
        b_kk += tl.dot(b_k, tl.trans(b_k))
        b_qk += tl.dot(b_q, tl.trans(b_k))

    b_beta = tl.load(beta + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
    tl.store(A + p_A, tl.where(m_s, b_beta[:, None] * b_kk * b_R, 0.0), mask=m_t[:, None])
    tl.store(Aqk + p_A, (b_qk * b_Rq * scale).to(Aqk.dtype.element_ty), mask=m_t[:, None])


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["T"])
def _ascend_triadic_gdn_bwd_kernel_intra(
    q,
    k,
    v,
    k2,
    q2,
    g,
    beta,
    u,
    do,
    dx,
    dq,
    dk,
    dv,
    dbeta,
    dR,
    dRq,
    ks,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    TG,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    E: tl.constexpr,
    NK: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_i = tl.arange(0, BT)
    o_t = i_t * BT + o_i
    m_t = o_t < T
    m_s = (o_i[:, None] > o_i[None, :]) & m_t[:, None] & m_t[None, :]
    m_A = (o_i[:, None] >= o_i[None, :]) & m_t[:, None] & m_t[None, :]
    p_e = (bos + o_t) * H * E + i_h * E
    p_A = (bos + o_t[:, None]) * H * BT + i_h * BT + o_i[None, :]
    b_beta = tl.load(beta + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)

    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    b_dAqk = tl.zeros([BT, BT], dtype=tl.float32)
    b_dbeta = tl.zeros([BT], dtype=tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_tv = m_t[:, None] & (o_v < V)[None, :]
        p_v = (bos + o_t[:, None]) * H * V + i_h * V + o_v[None, :]
        b_u = tl.load(u + p_v, mask=m_tv, other=0.0)
        b_dx = tl.load(dx + p_v, mask=m_tv, other=0.0)
        b_do = tl.load(do + p_v, mask=m_tv, other=0.0)
        b_v = tl.load(v + p_v, mask=m_tv, other=0.0)
        b_dA += tl.dot(b_dx.to(b_u.dtype), tl.trans(b_u))
        b_dAqk += tl.dot(b_do.to(b_u.dtype), tl.trans(b_u))
        b_dbeta += tl.sum(b_dx.to(tl.float32) * b_v.to(tl.float32), 1)
        tl.store(dv + p_v, (b_beta[:, None] * b_dx.to(tl.float32)).to(dv.dtype.element_ty), mask=m_tv)
    b_dA = tl.where(m_s, -b_dA, 0.0)
    b_dAqk = tl.where(m_A, b_dAqk, 0.0)

    b_kk = tl.zeros([BT, BT], dtype=tl.float32)
    b_qk = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(NK):
        o_k = i_k * BK + tl.arange(0, BK)
        m_tk = m_t[:, None] & (o_k < K)[None, :]
        p_qk = (bos + o_t[:, None]) * H * K + i_h * K + o_k[None, :]
        b_q = tl.load(q + p_qk, mask=m_tk, other=0.0)
        b_k = tl.load(k + p_qk, mask=m_tk, other=0.0)
        b_kk += tl.dot(b_k, tl.trans(b_k))
        b_qk += tl.dot(b_q, tl.trans(b_k))

    b_R, b_Rq = _triadic_intra_r_ascend(k2, q2, g, bos, i_t, i_h, T, H, E, BT)
    b_dbeta += tl.sum(b_dA * b_kk * b_R, 1)
    b_dP = b_dA * b_beta[:, None] * b_R
    b_dPq = b_dAqk * scale * b_Rq
    b_dR = b_dA * b_beta[:, None] * b_kk
    b_dRq = b_dAqk * scale * b_qk

    for i_k in range(NK):
        o_k = i_k * BK + tl.arange(0, BK)
        m_tk = m_t[:, None] & (o_k < K)[None, :]
        p_qk = (bos + o_t[:, None]) * H * K + i_h * K + o_k[None, :]
        b_q = tl.load(q + p_qk, mask=m_tk, other=0.0)
        b_k = tl.load(k + p_qk, mask=m_tk, other=0.0)
        b_dq = tl.load(dq + p_qk, mask=m_tk, other=0.0).to(tl.float32)
        b_dk = tl.load(dk + p_qk, mask=m_tk, other=0.0).to(tl.float32)
        b_dq += tl.dot(b_dPq.to(b_k.dtype), b_k)
        b_dk += tl.dot((b_dP + tl.trans(b_dP)).to(b_k.dtype), b_k) + tl.dot(tl.trans(b_dPq).to(b_q.dtype), b_q)
        tl.store(dq + p_qk, b_dq.to(dq.dtype.element_ty), mask=m_tk)
        tl.store(dk + p_qk, b_dk.to(dk.dtype.element_ty), mask=m_tk)

    for i_e in range(E):
        b_k2 = tl.load(k2 + p_e + i_e, mask=m_t, other=0.0).to(tl.float32)
        b_g = tl.load(g + p_e + i_e, mask=m_t, other=0.0).to(tl.float32)
        for i_k in range(NK):
            b_dbeta -= b_k2 * exp(b_g) * tl.load(ks + ((i_k * TG + bos + o_t) * H + i_h) * E + i_e, mask=m_t, other=0.0)
    tl.store(dbeta + (bos + o_t) * H + i_h, b_dbeta.to(dbeta.dtype.element_ty), mask=m_t)
    tl.store(dR + p_A, b_dR, mask=m_t[:, None])
    tl.store(dRq + p_A, b_dRq, mask=m_t[:, None])


def _get_state_bv_ascend(K: int, E: int) -> int:
    # Keep E * BV * next_pow2(K) <= 1024*2 so fp32 state tiles fit comfortably in 192KB UB.
    return 16 if E * triton.next_power_of_2(K) <= 512 else 8


def _fwd_intra_ascend(q, k, k2, q2, g, beta, scale, cu_seqlens, chunk_indices, chunk_size):
    B, T, H, K, E = *k.shape, k2.shape[-1]
    BT = chunk_size
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    A = k.new_empty(B, T, H, BT, dtype=torch.float32)
    Aqk = k.new_empty(B, T, H, BT)
    if NT == 0:
        return solve_tril(A=A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, output_dtype=k.dtype), Aqk
    _ascend_triadic_gdn_fwd_kernel_intra[(NT, B * H)](
        q=q,
        k=k,
        k2=k2,
        q2=q2,
        g=g,
        beta=beta,
        A=A,
        Aqk=Aqk,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        E=E,
        BT=BT,
        BK=max(16, min(64, triton.next_power_of_2(K))),
        num_warps=4,
        num_stages=1,
    )
    Ai = solve_tril(A=A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, output_dtype=k.dtype)
    return Ai, Aqk


def _fwd_h_ascend(
    k,
    v,
    k2,
    g,
    beta,
    Ai,
    q=None,
    q2=None,
    Aqk=None,
    scale=None,
    initial_state=None,
    output_final_state=False,
    save_states=False,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_size=64,
):
    B, T, H, K, V, E = *k.shape, v.shape[-1], k2.shape[-1]
    BT = chunk_size
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = len(cu_seqlens) - 1, len(chunk_indices), prepare_chunk_offsets(cu_seqlens, BT)
    BV = _get_state_bv_ascend(K, E)

    o = torch.empty_like(v) if q is not None else None
    h = k.new_empty(B, NT, H, E, K, V) if save_states else None
    v_new = torch.empty_like(v) if save_states else None
    final_state = k.new_empty(N, H, E, K, V, dtype=torch.float32) if output_final_state else None
    chunk_triadic_gdn_fwd_kernel_h[(triton.cdiv(V, BV), N * H)](
        q=q,
        k=k,
        v=v,
        k2=k2,
        q2=q2,
        g=g,
        beta=beta,
        Ai=Ai,
        Aqk=Aqk,
        o=o,
        v_new=v_new,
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
        E=E,
        BT=BT,
        BK=max(16, triton.next_power_of_2(K)),
        BV=BV,
        num_warps=4,
        num_stages=1,
    )
    return o, h, v_new, final_state


def _bwd_ascend(
    q,
    k,
    v,
    k2,
    q2,
    g,
    beta,
    Ai,
    Aqk,
    scale,
    initial_state,
    do,
    dht,
    h=None,
    u=None,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_size=64,
):
    B, T, H, K, V, E = *k.shape, v.shape[-1], k2.shape[-1]
    BT = chunk_size
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = len(cu_seqlens) - 1, len(chunk_indices), prepare_chunk_offsets(cu_seqlens, BT)
    if h is None:
        _, h, u, _ = _fwd_h_ascend(
            k=k,
            v=v,
            k2=k2,
            g=g,
            beta=beta,
            Ai=Ai,
            initial_state=initial_state,
            save_states=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )

    BV = _get_state_bv_ascend(K, E)
    dh = torch.empty_like(h)
    dx = torch.empty_like(v)
    dh0 = torch.empty_like(initial_state, dtype=torch.float32) if initial_state is not None else None
    chunk_triadic_gdn_bwd_kernel_dhu[(triton.cdiv(V, BV), N * H)](
        q=q,
        k=k,
        k2=k2,
        q2=q2,
        g=g,
        beta=beta,
        Ai=Ai,
        Aqk=Aqk,
        do=do,
        dx=dx,
        dh=dh,
        dht=dht,
        dh0=dh0,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        E=E,
        BT=BT,
        BK=max(16, triton.next_power_of_2(K)),
        BV=BV,
        num_warps=4,
        num_stages=1,
    )

    BK = max(16, min(64, triton.next_power_of_2(K)))
    NK = triton.cdiv(K, BK)
    dq = torch.empty_like(q, dtype=torch.float32)
    dk = torch.empty_like(k, dtype=torch.float32)
    qs = q.new_empty(NK, B, T, H, E, dtype=torch.float32)
    ks = torch.empty_like(qs)
    kd = torch.empty_like(qs)
    ss = q.new_empty(NK, B * NT if cu_seqlens is None else NT, H, E, dtype=torch.float32)
    chunk_triadic_gdn_bwd_kernel_inter[(NK, NT, B * H)](
        q=q,
        k=k,
        k2=k2,
        q2=q2,
        g=g,
        beta=beta,
        u=u,
        do=do,
        dx=dx,
        h=h,
        dh=dh,
        dq=dq,
        dk=dk,
        qs=qs,
        ks=ks,
        kd=kd,
        ss=ss,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        TG=B * T,
        NTG=ss.shape[1],
        H=H,
        K=K,
        V=V,
        E=E,
        BT=BT,
        BK=BK,
        BV=max(16, triton.next_power_of_2(V)),
        num_warps=4,
        num_stages=1,
    )

    dv = torch.empty_like(v)
    dbeta = torch.empty_like(beta, dtype=torch.float32)
    dR = q.new_empty(B, T, H, BT, dtype=torch.float32)
    dRq = torch.empty_like(dR)
    _ascend_triadic_gdn_bwd_kernel_intra[(NT, B * H)](
        q=q,
        k=k,
        v=v,
        k2=k2,
        q2=q2,
        g=g,
        beta=beta,
        u=u,
        do=do,
        dx=dx,
        dq=dq,
        dk=dk,
        dv=dv,
        dbeta=dbeta,
        dR=dR,
        dRq=dRq,
        ks=ks,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        TG=B * T,
        H=H,
        K=K,
        V=V,
        E=E,
        NK=NK,
        BT=BT,
        BK=BK,
        BV=max(16, min(64, triton.next_power_of_2(V))),
        num_warps=4,
        num_stages=1,
    )

    dk2 = torch.empty_like(k2, dtype=torch.float32)
    dq2 = torch.empty_like(q2, dtype=torch.float32)
    dg = torch.empty_like(g, dtype=torch.float32)
    chunk_triadic_gdn_bwd_kernel_gate[(E, NT, B * H)](
        q2=q2,
        k2=k2,
        g=g,
        beta=beta,
        dR=dR,
        dRq=dRq,
        qs=qs,
        ks=ks,
        kd=kd,
        ss=ss,
        dq2=dq2,
        dk2=dk2,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        TG=B * T,
        NTG=ss.shape[1],
        H=H,
        E=E,
        NK=NK,
        BT=BT,
        num_warps=4,
        num_stages=1,
    )
    return dq, dk, dv, dk2, dq2, dg, dbeta, dh0


class _AscendChunkTriadicGDNFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    def forward(
        ctx,
        q,
        k,
        v,
        k2,
        q2,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens=None,
        chunk_indices=None,
        disable_recompute=False,
        chunk_size=64,
    ):
        if cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        g_cs = chunk_triadic_gdn_local_cumsum(g, chunk_size=chunk_size, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
        Ai, Aqk = _fwd_intra_ascend(
            q=q,
            k=k,
            k2=k2,
            q2=q2,
            g=g_cs,
            beta=beta,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
        o, h, v_new, final_state = _fwd_h_ascend(
            k=k,
            v=v,
            k2=k2,
            g=g_cs,
            beta=beta,
            Ai=Ai,
            q=q,
            q2=q2,
            Aqk=Aqk,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            save_states=disable_recompute,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
        ctx.save_for_backward(q, k, v, k2, q2, g_cs, beta, Ai, Aqk, h, v_new, initial_state, cu_seqlens, chunk_indices)
        ctx.scale = scale
        ctx.chunk_size = chunk_size
        return o, final_state

    @staticmethod
    @input_guard
    def backward(ctx, do, dht):
        q, k, v, k2, q2, g_cs, beta, Ai, Aqk, h, v_new, initial_state, cu_seqlens, chunk_indices = ctx.saved_tensors
        dq, dk, dv, dk2, dq2, dg, dbeta, dh0 = _bwd_ascend(
            q=q,
            k=k,
            v=v,
            k2=k2,
            q2=q2,
            g=g_cs,
            beta=beta,
            Ai=Ai,
            Aqk=Aqk,
            scale=ctx.scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            h=h,
            u=v_new,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=ctx.chunk_size,
        )
        return dq.to(q), dk.to(k), dv.to(v), dk2.to(k2), dq2.to(q2), dg.to(g_cs), dbeta.to(beta), None, dh0, None, None, None, None, None


@torch.compiler.disable
def chunk_triadic_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    disable_recompute: bool = False,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Ascend 910B4 UB-safe chunkwise Triadic Gated DeltaNet."""
    B, T, H, K, E = *k.shape, k2.shape[-1]
    if q.shape != k.shape:
        raise ValueError(f"q and k must have the same shape, got {list(q.shape)} and {list(k.shape)}.")
    if v.shape[:3] != (B, T, H):
        raise ValueError(f"v must have shape [B, T, H, V]=[{B}, {T}, {H}, V], got {list(v.shape)}.")
    if k2.shape != (B, T, H, E) or q2.shape != (B, T, H, E) or g.shape != (B, T, H, E):
        raise ValueError(
            f"k2, q2 and g must have shape [B, T, H, E]={[B, T, H, E]}, "
            f"got {list(k2.shape)}, {list(q2.shape)} and {list(g.shape)}.",
        )
    if beta.shape != (B, T, H):
        raise ValueError(f"beta must have shape [B, T, H]={[B, T, H]}, got {list(beta.shape)}.")
    if K > 256 or v.shape[-1] > 256:
        raise ValueError(f"chunk_triadic_gdn supports head dims up to 256, got K={K} and V={v.shape[-1]}.")
    if chunk_size != 64:
        raise ValueError(f"chunk_triadic_gdn currently supports chunk_size=64, got {chunk_size}.")
    if cu_seqlens is not None:
        if B != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {B} when using `cu_seqlens`. "
                "Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    if scale is None:
        scale = K**-0.5

    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)

    if not torch.is_grad_enabled() or not any(
        t.requires_grad for t in (q, k, v, k2, q2, g, beta, initial_state) if t is not None
    ):
        g_cs = chunk_triadic_gdn_local_cumsum(
            g.contiguous(), chunk_size=chunk_size, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
        )
        Ai, Aqk = _fwd_intra_ascend(
            q=q.contiguous(),
            k=k.contiguous(),
            k2=k2.contiguous(),
            q2=q2.contiguous(),
            g=g_cs,
            beta=beta.contiguous(),
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
        o, _, _, final_state = _fwd_h_ascend(
            k=k.contiguous(),
            v=v.contiguous(),
            k2=k2.contiguous(),
            g=g_cs,
            beta=beta.contiguous(),
            Ai=Ai,
            q=q.contiguous(),
            q2=q2.contiguous(),
            Aqk=Aqk,
            scale=scale,
            initial_state=initial_state.contiguous() if initial_state is not None else None,
            output_final_state=output_final_state,
            save_states=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
        return o, final_state

    return _AscendChunkTriadicGDNFunction.apply(
        q,
        k,
        v,
        k2,
        q2,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        chunk_indices,
        disable_recompute,
        chunk_size,
    )
