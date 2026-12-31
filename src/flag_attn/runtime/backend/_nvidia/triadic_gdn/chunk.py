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

"""NVIDIA-tuned chunkwise Triadic Gated DeltaNet kernels (Blackwell SM100+ & Hopper)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets
from flag_attn.FLA.triadic_gdn.chunk_bwd import (
    chunk_triadic_gdn_bwd_kernel_gate,
    chunk_triadic_gdn_bwd_kernel_inter,
    chunk_triadic_gdn_bwd_kernel_intra,
)
from flag_attn.FLA.triadic_gdn.chunk_fwd import (
    DOT_PRECISION,
    chunk_triadic_gdn_local_cumsum,
    triadic_intra_r,
)
from flag_attn.FLA.triadic_gdn.solve_tril import _invert_unit_lower_16x16, solve_tril
from flag_attn.FLA.utils import is_nvidia_blackwell_device
from flag_attn.utils import input_guard

LOG2E = tl.constexpr(1.4426950408889634)


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["T"])
def chunk_triadic_gdn_fwd_kernel_intra_nvidia(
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
    BC: tl.constexpr,
    BK: tl.constexpr,
    BE: tl.constexpr,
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
    p_A = (bos + o_t[:, None]) * H * BT + i_h * BT + o_i[None, :]

    b_R, b_Rq = triadic_intra_r(k2, q2, g, bos, i_t, i_h, T, H, E, BT, BC, BE)

    b_kk = tl.zeros([BT, BT], dtype=tl.float32)
    b_qk = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_tk = m_t[:, None] & (o_k < K)[None, :]
        p_qk = (bos + o_t[:, None]) * H * K + i_h * K + o_k[None, :]
        b_q = tl.load(q + p_qk, mask=m_tk, other=0)
        b_k = tl.load(k + p_qk, mask=m_tk, other=0)
        b_kt = tl.trans(b_k)
        b_kk += tl.dot(b_k, b_kt)
        b_qk += tl.dot(b_q, b_kt)
    b_beta = tl.load(beta + (bos + o_t) * H + i_h, mask=m_t, other=0).to(tl.float32)
    b_A = tl.where(o_i[:, None] > o_i[None, :], b_beta[:, None] * b_kk * b_R, 0)
    tl.store(A + p_A, b_A.to(A.dtype.element_ty), mask=m_t[:, None])
    b_Aqk = b_qk * b_Rq * scale
    tl.store(Aqk + p_A, b_Aqk.to(Aqk.dtype.element_ty), mask=m_t[:, None])


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "SAVE_STATES": lambda args: args["h"] is not None,
        "STORE_OUTPUT": lambda args: args["o"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def chunk_triadic_gdn_fwd_kernel_h_nvidia(
    q,
    k,
    v,
    k2,
    q2,
    g,
    beta,
    Ai,
    Aqk,
    o,
    v_new,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    E: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_STATES: tl.constexpr,
    STORE_OUTPUT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """NVIDIA-tuned recurrence using ``BV=16``, single Q/K loads, and ``exp2`` SFU ops."""
    i_v, i_nh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos = i_n * T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    o_i = tl.arange(0, BT)
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_h = m_v[:, None] & m_k[None, :]
    p_h = o_k[None, :] * V + o_v[:, None]

    b_hs = ()
    for i_e in tl.static_range(E):
        if USE_INITIAL_STATE:
            b_s = tl.load(h0 + (i_nh * E + i_e) * K * V + p_h, mask=m_h, other=0).to(tl.float32)
        else:
            b_s = tl.zeros([BV, BK], dtype=tl.float32)
        b_hs = b_hs + (b_s,)

    for i_t in range(NT):
        o_t = i_t * BT + o_i
        m_t = o_t < T
        m_vt = m_v[:, None] & m_t[None, :]
        p_qk = (bos + o_t[:, None]) * H * K + i_h * K + o_k[None, :]
        p_vt = (bos + o_t[None, :]) * H * V + i_h * V + o_v[:, None]
        p_At = (bos + o_t[None, :]) * H * BT + i_h * BT + o_i[:, None]
        p_e = (bos + o_t) * H * E + i_h * E
        p_last = (bos + tl.minimum(i_t * BT + BT, T) - 1) * H * E + i_h * E

        b_k = tl.load(k + p_qk, mask=m_t[:, None] & m_k[None, :], other=0)
        b_kt = tl.trans(b_k)
        b_beta = tl.load(beta + (bos + o_t) * H + i_h, mask=m_t, other=0).to(tl.float32)
        b_u = b_beta[None, :] * tl.load(v + p_vt, mask=m_vt, other=0).to(tl.float32)
        if STORE_OUTPUT:
            b_qt = tl.trans(tl.load(q + p_qk, mask=m_t[:, None] & m_k[None, :], other=0))
            b_o = tl.zeros([BV, BT], dtype=tl.float32)

        for i_e in tl.static_range(E):
            b_h = b_hs[i_e].to(b_k.dtype)
            if SAVE_STATES:
                tl.store(h + (((boh + i_t) * H + i_h) * E + i_e) * K * V + p_h, b_h.to(h.dtype.element_ty), mask=m_h)
            b_k2 = tl.load(k2 + p_e + i_e, mask=m_t, other=0).to(tl.float32)
            b_g = tl.load(g + p_e + i_e, mask=m_t, other=0).to(tl.float32)
            b_eg = tl.math.exp2(b_g * LOG2E)
            b_u -= (b_beta * b_k2 * b_eg)[None, :] * tl.dot(b_h, b_kt)
            if STORE_OUTPUT:
                b_q2 = tl.load(q2 + p_e + i_e, mask=m_t, other=0).to(tl.float32)
                b_o += (b_q2 * b_eg)[None, :] * tl.dot(b_h, b_qt)

        b_u = tl.dot(b_u.to(b_k.dtype), tl.load(Ai + p_At, mask=m_t[None, :], other=0))
        if SAVE_STATES:
            tl.store(v_new + p_vt, b_u.to(v_new.dtype.element_ty), mask=m_vt)
        if STORE_OUTPUT:
            b_o = b_o * scale + tl.dot(b_u.to(b_k.dtype), tl.load(Aqk + p_At, mask=m_t[None, :], other=0).to(b_k.dtype))
            tl.store(o + p_vt, b_o.to(o.dtype.element_ty), mask=m_vt)

        b_new = ()
        for i_e in tl.static_range(E):
            b_k2 = tl.load(k2 + p_e + i_e, mask=m_t, other=0).to(tl.float32)
            b_g = tl.load(g + p_e + i_e, mask=m_t, other=0).to(tl.float32)
            b_g_last = tl.load(g + p_last + i_e).to(tl.float32)
            b_w = ((b_k2 * tl.math.exp2((b_g_last - b_g) * LOG2E))[None, :] * b_u).to(b_k.dtype)
            b_gl = tl.math.exp2(b_g_last * LOG2E)
            b_new = b_new + (b_hs[i_e] * b_gl + tl.dot(b_w, b_k),)
        b_hs = b_new

    if STORE_FINAL_STATE:
        for i_e in tl.static_range(E):
            tl.store(ht + (i_nh * E + i_e) * K * V + p_h, b_hs[i_e].to(ht.dtype.element_ty), mask=m_h)


@triton.heuristics(
    {
        "USE_FINAL_STATE_GRADIENT": lambda args: args["dht"] is not None,
        "USE_INITIAL_STATE": lambda args: args["dh0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def chunk_triadic_gdn_bwd_kernel_dhu_nvidia(
    q,
    k,
    k2,
    q2,
    g,
    beta,
    Ai,
    Aqk,
    do,
    dx,
    dh,
    dht,
    dh0,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    E: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """NVIDIA-tuned backward state-gradient recurrence using ``BV=16``, single K loads, and ``exp2``."""
    i_v, i_nh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos = i_n * T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    o_i = tl.arange(0, BT)
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_h = m_v[:, None] & m_k[None, :]
    p_h = o_k[None, :] * V + o_v[:, None]

    b_dhs = ()
    for i_e in tl.static_range(E):
        if USE_FINAL_STATE_GRADIENT:
            b_s = tl.load(dht + (i_nh * E + i_e) * K * V + p_h, mask=m_h, other=0).to(tl.float32)
        else:
            b_s = tl.zeros([BV, BK], dtype=tl.float32)
        b_dhs = b_dhs + (b_s,)

    for i_t in range(NT - 1, -1, -1):
        o_t = i_t * BT + o_i
        m_t = o_t < T
        m_vt = m_v[:, None] & m_t[None, :]
        p_qk = (bos + o_t[:, None]) * H * K + i_h * K + o_k[None, :]
        p_vt = (bos + o_t[None, :]) * H * V + i_h * V + o_v[:, None]
        p_A = (bos + o_t[:, None]) * H * BT + i_h * BT + o_i[None, :]
        p_e = (bos + o_t) * H * E + i_h * E
        p_last = (bos + tl.minimum(i_t * BT + BT, T) - 1) * H * E + i_h * E

        b_q = tl.load(q + p_qk, mask=m_t[:, None] & m_k[None, :], other=0)
        b_k = tl.load(k + p_qk, mask=m_t[:, None] & m_k[None, :], other=0)
        b_kt = tl.trans(b_k)
        b_do = tl.load(do + p_vt, mask=m_vt, other=0)
        b_beta = tl.load(beta + (bos + o_t) * H + i_h, mask=m_t, other=0).to(tl.float32)

        b_du = tl.dot(b_do, tl.load(Aqk + p_A, mask=m_t[:, None], other=0).to(b_do.dtype))
        for i_e in tl.static_range(E):
            b_dhb = b_dhs[i_e].to(b_k.dtype)
            tl.store(dh + (((boh + i_t) * H + i_h) * E + i_e) * K * V + p_h, b_dhb.to(dh.dtype.element_ty), mask=m_h)
            b_k2 = tl.load(k2 + p_e + i_e, mask=m_t, other=0).to(tl.float32)
            b_g = tl.load(g + p_e + i_e, mask=m_t, other=0).to(tl.float32)
            b_g_last = tl.load(g + p_last + i_e).to(tl.float32)
            b_du += (b_k2 * tl.math.exp2((b_g_last - b_g) * LOG2E))[None, :] * tl.dot(b_dhb, b_kt)
        b_dx = tl.dot(b_du.to(b_k.dtype), tl.load(Ai + p_A, mask=m_t[:, None], other=0))
        tl.store(dx + p_vt, b_dx.to(dx.dtype.element_ty), mask=m_vt)

        b_new = ()
        for i_e in tl.static_range(E):
            b_k2 = tl.load(k2 + p_e + i_e, mask=m_t, other=0).to(tl.float32)
            b_q2 = tl.load(q2 + p_e + i_e, mask=m_t, other=0).to(tl.float32)
            b_g = tl.load(g + p_e + i_e, mask=m_t, other=0).to(tl.float32)
            b_g_last = tl.load(g + p_last + i_e).to(tl.float32)
            b_eg = tl.math.exp2(b_g * LOG2E)
            b_dh = b_dhs[i_e] * tl.math.exp2(b_g_last * LOG2E)
            b_dh += tl.dot(((scale * b_q2 * b_eg)[None, :] * b_do).to(b_q.dtype), b_q)
            b_dh -= tl.dot(((b_beta * b_k2 * b_eg)[None, :] * b_dx).to(b_k.dtype), b_k)
            b_new = b_new + (b_dh,)
        b_dhs = b_new

    if USE_INITIAL_STATE:
        for i_e in tl.static_range(E):
            tl.store(dh0 + (i_nh * E + i_e) * K * V + p_h, b_dhs[i_e].to(dh0.dtype.element_ty), mask=m_h)


def _get_nvidia_state_config(K: int, E: int) -> tuple[int, int, int]:
    """Return ``(BV, num_warps, num_stages)`` tuned on B200 (SM100) and Hopper."""
    if is_nvidia_blackwell_device():
        return 16, (8 if K >= 128 else 4), 2
    if E * triton.next_power_of_2(K) >= 512:
        return 16, 8, 2
    return 32, (4 if E <= 2 else 8), 2


def _fwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, E = *k.shape, k2.shape[-1]
    BT = chunk_size
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    A = k.new_empty(B, T, H, BT, dtype=torch.float32)
    Aqk = k.new_empty(B, T, H, BT)
    if NT == 0:
        return solve_tril(A=A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, output_dtype=k.dtype), Aqk
    chunk_triadic_gdn_fwd_kernel_intra_nvidia[(NT, B * H)](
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
        BC=16,
        BK=max(16, min(64, triton.next_power_of_2(K))),
        BE=max(16, triton.next_power_of_2(E)),
        num_warps=8,
        num_stages=1,
    )
    Ai = solve_tril(A=A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, output_dtype=k.dtype)
    return Ai, Aqk


def _fwd_h(
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    Ai: torch.Tensor,
    q: torch.Tensor | None = None,
    q2: torch.Tensor | None = None,
    Aqk: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    save_states: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    B, T, H, K, V, E = *k.shape, v.shape[-1], k2.shape[-1]
    BT = chunk_size
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = len(cu_seqlens) - 1, len(chunk_indices), prepare_chunk_offsets(cu_seqlens, BT)
    BV, num_warps, num_stages = _get_nvidia_state_config(K, E)

    o = torch.empty_like(v) if q is not None else None
    h = k.new_empty(B, NT, H, E, K, V) if save_states else None
    v_new = torch.empty_like(v) if save_states else None
    final_state = k.new_empty(N, H, E, K, V, dtype=torch.float32) if output_final_state else None
    chunk_triadic_gdn_fwd_kernel_h_nvidia[(triton.cdiv(V, BV), N * H)](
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
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return o, h, v_new, final_state


def _bwd(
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
        _, h, u, _ = _fwd_h(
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

    BV, num_warps, num_stages = _get_nvidia_state_config(K, E)
    dh = torch.empty_like(h)
    dx = torch.empty_like(v)
    dh0 = torch.empty_like(initial_state, dtype=torch.float32) if initial_state is not None else None
    chunk_triadic_gdn_bwd_kernel_dhu_nvidia[(triton.cdiv(V, BV), N * H)](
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
        num_warps=num_warps,
        num_stages=num_stages,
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
        num_warps=8,
    )

    dv = torch.empty_like(v)
    dbeta = torch.empty_like(beta, dtype=torch.float32)
    dR = q.new_empty(B, T, H, BT, dtype=torch.float32)
    dRq = torch.empty_like(dR)
    chunk_triadic_gdn_bwd_kernel_intra[(NT, B * H)](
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
        BC=16,
        BK=BK,
        BV=max(16, min(64, triton.next_power_of_2(V))),
        BE=max(16, triton.next_power_of_2(E)),
        num_warps=8,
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
    )
    return dq, dk, dv, dk2, dq2, dg, dbeta, dh0


class _ChunkTriadicGDNNvidiaFn(torch.autograd.Function):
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
        cu_seqlens,
        chunk_indices,
        disable_recompute,
        chunk_size=64,
    ):
        if cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        g_cs = chunk_triadic_gdn_local_cumsum(
            g, chunk_size=chunk_size, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
        )
        Ai, Aqk = _fwd_intra(q, k, k2, q2, g_cs, beta, scale, cu_seqlens, chunk_indices, chunk_size)
        o, h, v_new, final_state = _fwd_h(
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
        dq, dk, dv, dk2, dq2, dg, dbeta, dh0 = _bwd(
            q,
            k,
            v,
            k2,
            q2,
            g_cs,
            beta,
            Ai,
            Aqk,
            ctx.scale,
            initial_state,
            do,
            dht,
            h=h,
            u=v_new,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=ctx.chunk_size,
        )
        return (
            dq.to(q),
            dk.to(k),
            dv.to(v),
            dk2.to(k2),
            dq2.to(q2),
            dg.to(g_cs),
            dbeta.to(beta),
            None,
            dh0,
            None,
            None,
            None,
            None,
            None,
        )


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
    chunk_indices: torch.LongTensor | None = None,
    disable_recompute: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """NVIDIA-optimized chunkwise Triadic Gated DeltaNet."""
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

    if not torch.is_grad_enabled() or not any(
        t.requires_grad for t in (q, k, v, k2, q2, g, beta, initial_state) if t is not None
    ):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        k2, q2, g, beta = k2.contiguous(), q2.contiguous(), g.contiguous(), beta.contiguous()
        if initial_state is not None:
            initial_state = initial_state.contiguous()
        if cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, 64)
        g_cs = chunk_triadic_gdn_local_cumsum(g, chunk_size=64, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
        Ai, Aqk = _fwd_intra(q, k, k2, q2, g_cs, beta, scale, cu_seqlens, chunk_indices, 64)
        o, _, _, final_state = _fwd_h(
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
            save_states=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=64,
        )
        return o, final_state

    return _ChunkTriadicGDNNvidiaFn.apply(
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
    )
