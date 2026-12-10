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

"""Two-pass zero-cubic, zero-atomic intra-superchunk backward kernels for PaTH Attention."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["offsets"] is not None,
        "USE_GATE": lambda args: args["g_cumsum"] is not None,
    }
)
@triton.jit(do_not_specialize=["T", "STRIDE_SLOT"])
def parallel_path_bwd_intra_dq_kernel(
    q,
    k,
    v,
    g_cumsum,
    w1,
    w2,
    L,
    D,
    dq,
    dq_new,
    do,
    dg_cumsum,
    q_intra,
    dq_intra,
    offsets,
    indices,
    T,
    STRIDE_SLOT,
    scale,
    G: tl.constexpr,
    HQ: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BT: tl.constexpr,
    S: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GATE: tl.constexpr,
):
    """Pass 1 (query-centric, zero atomic_add):
    1. O(M) backward sweep to populate ``q_intra[c, o_t]`` for ``0 <= c < i_t_local``.
    2. O(M) forward sweep to compute ``dq_new[o_t]``, ``dg_q[o_t]``, and save ``dq_intra[c, o_t]``.
    """
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // G

    if IS_VARLEN:
        i_n = tl.load(indices + i_t * 2).to(tl.int32)
        i_t = tl.load(indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(offsets + i_n).to(tl.int64)
        eos = tl.load(offsets + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = (i_b * T).to(tl.int64)

    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    w1 += (bos * H + i_h) * K
    w2 += (bos * H + i_h) * K

    q += (bos * HQ + i_hq) * K
    dq += (bos * HQ + i_hq) * K
    dq_new += (bos * HQ + i_hq) * K
    do += (bos * HQ + i_hq) * V
    L += bos * HQ + i_hq
    D += bos * HQ + i_hq
    if USE_GATE:
        g_cumsum += bos * HQ + i_hq
        dg_cumsum += bos * HQ + i_hq

    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    m_t = o_t < T
    m_d = o_d < K
    m_v = o_v < V
    m_k = m_t[:, None] & m_d[None, :]

    b_dq = tl.load(dq + o_t[:, None] * (HQ * K) + o_d[None, :], mask=m_k, other=0.0).to(tl.float32)

    curr_start = ((i_t * BT // S) * S).to(tl.int32)
    i_t_local = ((i_t * BT - curr_start) // BT).to(tl.int32)
    if i_t_local == 0:
        tl.store(dq_new + o_t[:, None] * (HQ * K) + o_d[None, :], b_dq.to(dq_new.dtype.element_ty), mask=m_k)
        return

    q_intra_base = q_intra + (bos * HQ + i_hq) * K + o_t[:, None] * (HQ * K) + o_d[None, :]
    dq_intra_base = dq_intra + (bos * HQ + i_hq) * K + o_t[:, None] * (HQ * K) + o_d[None, :]

    # Step 1: linear backward sweep to produce all intermediate transformed queries inside super-chunk
    b_q_cur = tl.load(q + o_t[:, None] * (HQ * K) + o_d[None, :], mask=m_k, other=0.0).to(tl.float32)
    for c in range(i_t_local - 1, -1, -1):
        tl.store(q_intra_base + c.to(tl.int64) * STRIDE_SLOT, b_q_cur.to(q_intra.dtype.element_ty), mask=m_k)
        if c > 0:
            o_w = (curr_start + c * BT).to(tl.int64) + tl.arange(0, BT)
            b_w1 = tl.load(w1 + o_w[:, None] * (H * K) + o_d[None, :], mask=m_d[None, :], other=0.0)
            b_w2 = tl.load(w2 + o_w[:, None] * (H * K) + o_d[None, :], mask=m_d[None, :], other=0.0)
            b_A_tmp = tl.dot(b_q_cur.to(b_w1.dtype), tl.trans(b_w1))
            b_q_cur -= tl.dot(b_A_tmp.to(b_w2.dtype), b_w2)

    # Step 2: linear forward sweep to accumulate b_dq and save dq_intra[c]
    sm_scale = scale * 1.44269504
    b_do = tl.load(do + o_t[:, None] * (HQ * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
    b_delta = tl.load(D + o_t * HQ, mask=m_t, other=0.0)
    b_l = tl.load(L + o_t * HQ, mask=m_t, other=0.0)
    if USE_GATE:
        b_gq_cumsum = tl.load(g_cumsum + o_t * HQ, mask=m_t, other=0.0)
        b_dgq = tl.load(dg_cumsum + o_t * HQ, mask=m_t, other=0.0).to(tl.float32)
    else:
        b_gq_cumsum = None
        b_dgq = None

    for c in range(0, i_t_local):
        o_k = (curr_start + c * BT).to(tl.int64) + tl.arange(0, BT)
        b_q2 = tl.load(q_intra_base + c.to(tl.int64) * STRIDE_SLOT, mask=m_k, other=0.0)
        tl.store(dq_intra_base + c.to(tl.int64) * STRIDE_SLOT, b_dq.to(dq_intra.dtype.element_ty), mask=m_k)

        b_k = tl.load(k + o_k[:, None] * (H * K) + o_d[None, :], mask=m_d[None, :], other=0.0)
        b_A = tl.dot(b_q2.to(b_k.dtype), tl.trans(b_k))
        if USE_GATE:
            b_gk_cumsum = tl.load(g_cumsum + o_k * HQ)
            b_A = b_A + b_gq_cumsum[:, None] - b_gk_cumsum[None, :]
        b_A = tl.where(m_t[:, None], b_A, float("-inf"))
        b_A_softmax = tl.math.exp2(b_A * sm_scale - b_l[:, None])

        b_v = tl.load(v + o_k[:, None] * (V * H) + o_v[None, :], mask=m_v[None, :], other=0.0)
        b_dp = tl.dot(b_do, tl.trans(b_v))
        b_dA = (b_dp - b_delta[:, None]) * b_A_softmax * scale
        if USE_GATE:
            b_dgq += tl.sum(b_dA, axis=1)

        b_w1 = tl.load(w1 + o_k[:, None] * (H * K) + o_d[None, :], mask=m_d[None, :], other=0.0)
        b_w2 = tl.load(w2 + o_k[:, None] * (H * K) + o_d[None, :], mask=m_d[None, :], other=0.0)
        b_dA2 = tl.dot(b_dq.to(b_w2.dtype), tl.trans(b_w2)).to(b_v.dtype)
        b_dq -= tl.dot(b_dA2, b_w1.to(b_v.dtype))
        b_dq = tl.dot(b_dA.to(b_k.dtype), b_k, b_dq)

    tl.store(dq_new + o_t[:, None] * (HQ * K) + o_d[None, :], b_dq.to(dq_new.dtype.element_ty), mask=m_k)
    if USE_GATE:
        tl.store(dg_cumsum + o_t * HQ, b_dgq.to(dg_cumsum.dtype.element_ty), mask=m_t)


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["offsets"] is not None,
        "USE_GATE": lambda args: args["g_cumsum"] is not None,
    }
)
@triton.jit(do_not_specialize=["T", "STRIDE_SLOT"])
def parallel_path_bwd_intra_dkv_dw_kernel(
    k,
    v,
    g_cumsum,
    w1,
    w2,
    L,
    D,
    dk,
    dv,
    dw1,
    dw2,
    do,
    dg_cumsum,
    q_intra,
    dq_intra,
    offsets,
    indices,
    T,
    STRIDE_SLOT,
    scale,
    G: tl.constexpr,
    HQ: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BT: tl.constexpr,
    S: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GATE: tl.constexpr,
):
    """Pass 2 (key-centric, zero atomic_add):
    Accumulate ``dk, dv, dw1, dw2, dg_k`` for key chunk ``i_k`` over all later query chunks in the same super-chunk.
    """
    i_k, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // G

    if IS_VARLEN:
        i_n = tl.load(indices + i_k * 2).to(tl.int32)
        i_k = tl.load(indices + i_k * 2 + 1).to(tl.int64)
        bos = tl.load(offsets + i_n).to(tl.int64)
        eos = tl.load(offsets + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = (i_b * T).to(tl.int64)

    curr_start = ((i_k * BT // S) * S).to(tl.int32)
    curr_end = min(curr_start + S, T)
    q_start = ((i_k + 1) * BT).to(tl.int32)
    if q_start >= curr_end:
        return

    c = ((i_k * BT - curr_start) // BT).to(tl.int64)

    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    w1 += (bos * H + i_h) * K
    w2 += (bos * H + i_h) * K

    dk += (bos * HQ + i_hq) * K
    dv += (bos * HQ + i_hq) * V
    dw1 += (bos * HQ + i_hq) * K
    dw2 += (bos * HQ + i_hq) * K
    do += (bos * HQ + i_hq) * V
    L += bos * HQ + i_hq
    D += bos * HQ + i_hq
    if USE_GATE:
        g_cumsum += bos * HQ + i_hq
        dg_cumsum += bos * HQ + i_hq

    o_k = i_k * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    m_k = o_k < T
    m_d = o_d < K
    m_v = o_v < V
    m_kk = m_k[:, None] & m_d[None, :]
    m_kv = m_k[:, None] & m_v[None, :]

    b_k = tl.load(k + o_k[:, None] * (H * K) + o_d[None, :], mask=m_kk, other=0.0)
    b_v = tl.load(v + o_k[:, None] * (H * V) + o_v[None, :], mask=m_kv, other=0.0)
    b_w1 = tl.load(w1 + o_k[:, None] * (H * K) + o_d[None, :], mask=m_kk, other=0.0)
    b_w2 = tl.load(w2 + o_k[:, None] * (H * K) + o_d[None, :], mask=m_kk, other=0.0)

    b_dk = tl.load(dk + o_k[:, None] * (HQ * K) + o_d[None, :], mask=m_kk, other=0.0).to(tl.float32)
    b_dv = tl.load(dv + o_k[:, None] * (HQ * V) + o_v[None, :], mask=m_kv, other=0.0).to(tl.float32)
    b_dw1 = tl.load(dw1 + o_k[:, None] * (HQ * K) + o_d[None, :], mask=m_kk, other=0.0).to(tl.float32)
    b_dw2 = tl.load(dw2 + o_k[:, None] * (HQ * K) + o_d[None, :], mask=m_kk, other=0.0).to(tl.float32)

    if USE_GATE:
        b_gk_cumsum = tl.load(g_cumsum + o_k * HQ, mask=m_k, other=0.0)
        b_dgk = tl.load(dg_cumsum + o_k * HQ, mask=m_k, other=0.0).to(tl.float32)
    else:
        b_gk_cumsum = None
        b_dgk = None

    sm_scale = scale * 1.44269504
    q_slot_base = q_intra + c * STRIDE_SLOT + (bos * HQ + i_hq) * K
    dq_slot_base = dq_intra + c * STRIDE_SLOT + (bos * HQ + i_hq) * K

    for q_off in range(q_start, curr_end, BT):
        o_q = (q_off + tl.arange(0, BT)).to(tl.int64)
        m_q = o_q < T
        m_qk = m_q[:, None] & m_d[None, :]
        m_qv = m_q[:, None] & m_v[None, :]

        b_q2 = tl.load(q_slot_base + o_q[:, None] * (HQ * K) + o_d[None, :], mask=m_qk, other=0.0)
        b_dq_c = tl.load(dq_slot_base + o_q[:, None] * (HQ * K) + o_d[None, :], mask=m_qk, other=0.0)
        b_do = tl.load(do + o_q[:, None] * (HQ * V) + o_v[None, :], mask=m_qv, other=0.0)
        b_l = tl.load(L + o_q * HQ, mask=m_q, other=0.0)
        b_delta = tl.load(D + o_q * HQ, mask=m_q, other=0.0)

        b_A = tl.dot(b_k, tl.trans(b_q2).to(b_k.dtype))
        if USE_GATE:
            b_gq_cumsum = tl.load(g_cumsum + o_q * HQ, mask=m_q, other=0.0)
            b_A = b_A + b_gq_cumsum[None, :] - b_gk_cumsum[:, None]
        b_A = tl.where(m_q[None, :], b_A, float("-inf"))
        b_P = tl.math.exp2(b_A * sm_scale - b_l[None, :])

        b_dv = tl.dot(b_P.to(b_do.dtype), b_do, b_dv)
        b_dp = tl.dot(b_v, tl.trans(b_do))
        b_dA = (b_dp - b_delta[None, :]) * b_P * scale
        if USE_GATE:
            b_dgk -= tl.sum(b_dA, axis=1)
        b_dk = tl.dot(b_dA.to(b_q2.dtype), b_q2, b_dk)

        b_A2 = tl.dot(b_w1, tl.trans(b_q2).to(b_w1.dtype)).to(b_v.dtype)
        b_dA2 = tl.dot(b_w2, tl.trans(b_dq_c).to(b_w2.dtype)).to(b_v.dtype)
        b_dw2 -= tl.dot(b_A2, b_dq_c.to(b_v.dtype))
        b_dw1 -= tl.dot(b_dA2, b_q2.to(b_v.dtype))

    tl.store(dk + o_k[:, None] * (HQ * K) + o_d[None, :], b_dk.to(dk.dtype.element_ty), mask=m_kk)
    tl.store(dv + o_k[:, None] * (HQ * V) + o_v[None, :], b_dv.to(dv.dtype.element_ty), mask=m_kv)
    tl.store(dw1 + o_k[:, None] * (HQ * K) + o_d[None, :], b_dw1.to(dw1.dtype.element_ty), mask=m_kk)
    tl.store(dw2 + o_k[:, None] * (HQ * K) + o_d[None, :], b_dw2.to(dw2.dtype.element_ty), mask=m_kk)
    if USE_GATE:
        tl.store(dg_cumsum + o_k * HQ, b_dgk.to(dg_cumsum.dtype.element_ty), mask=m_k)


def parallel_path_bwd_intra_chunk_fn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_cumsum: torch.Tensor | None,
    w1: torch.Tensor,
    w2: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    dg_cumsum: torch.Tensor | None,
    dw1: torch.Tensor,
    dw2: torch.Tensor,
    do: torch.Tensor,
    scale: float,
    L: torch.Tensor,
    D: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    S: int,
    BT: int,
    chunk_indices: torch.LongTensor | None = None,
):
    B, T, HQ, K = q.shape
    V = v.shape[-1]
    H = k.shape[-2]
    G = HQ // H
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    dq_new = torch.empty_like(dq, dtype=q.dtype)

    num_slots = max(1, (S // BT) - 1)
    q_intra = torch.empty((num_slots, B, T, HQ, K), dtype=q.dtype, device=q.device)
    dq_intra = torch.empty((num_slots, B, T, HQ, K), dtype=q.dtype, device=q.device)
    stride_slot = B * T * HQ * K

    BK = triton.next_power_of_2(K)
    BV = triton.next_power_of_2(V)
    num_warps = 8 if max(K, V) >= 128 else 4

    parallel_path_bwd_intra_dq_kernel[(NT, B * HQ)](
        q=q,
        k=k,
        v=v,
        g_cumsum=g_cumsum,
        w1=w1,
        w2=w2,
        L=L,
        D=D,
        dq=dq,
        dq_new=dq_new,
        do=do,
        dg_cumsum=dg_cumsum,
        q_intra=q_intra,
        dq_intra=dq_intra,
        offsets=cu_seqlens,
        indices=chunk_indices,
        T=T,
        STRIDE_SLOT=stride_slot,
        scale=scale,
        G=G,
        HQ=HQ,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        BT=BT,
        S=S,
        num_warps=num_warps,
        num_stages=2,
    )

    parallel_path_bwd_intra_dkv_dw_kernel[(NT, B * HQ)](
        k=k,
        v=v,
        g_cumsum=g_cumsum,
        w1=w1,
        w2=w2,
        L=L,
        D=D,
        dk=dk,
        dv=dv,
        dw1=dw1,
        dw2=dw2,
        do=do,
        dg_cumsum=dg_cumsum,
        q_intra=q_intra,
        dq_intra=dq_intra,
        offsets=cu_seqlens,
        indices=chunk_indices,
        T=T,
        STRIDE_SLOT=stride_slot,
        scale=scale,
        G=G,
        HQ=HQ,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        BT=BT,
        S=S,
        num_warps=num_warps,
        num_stages=2,
    )
    return dq_new, dk, dv, dw1, dw2, dg_cumsum
