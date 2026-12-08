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

"""Intra-chunk preprocessing backward kernel for PaTH Attention."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices
from flag_attn.utils import check_shared_mem


@triton.heuristics({"IS_VARLEN": lambda args: args["offsets"] is not None})
@triton.jit(do_not_specialize=["T"])
def intra_chunk_preprocess_bwd_kernel(
    q,
    k,
    w,
    w2,
    beta,
    AT,
    dA_local,
    dq,
    dq_new,
    dk,
    dk_new,
    dw,
    dbeta,
    dw1,
    dw2,
    T,
    offsets,
    indices,
    HQ: tl.constexpr,
    G: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_nh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n, i_hq = i_nh // HQ, i_nh % HQ
    i_h = i_hq // G

    if IS_VARLEN:
        i_n = tl.load(indices + i_t * 2).to(tl.int32)
        i_t = tl.load(indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(offsets + i_n).to(tl.int64)
        eos = tl.load(offsets + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = (i_n * T).to(tl.int64)

    b_dw_beta = tl.zeros([BT, BK], dtype=tl.float32)
    b_dw = tl.zeros([BT, BK], dtype=tl.float32)
    b_dT = tl.zeros([BT, BT], dtype=tl.float32)

    o_t = i_t * BT + tl.arange(0, BT)
    o_i = tl.arange(0, BT)
    o_d = tl.arange(0, BK)
    m_t = o_t < T
    m_k = m_t[:, None] & (o_d[None, :] < K)
    m_T = m_t[:, None] & (o_i[None, :] < BT)

    b_w = tl.load(w + (bos * H + i_h) * K + o_t[:, None] * (K * H) + o_d[None, :], mask=m_k, other=0.0)
    b_Twb = tl.load(w2 + (bos * H + i_h) * K + o_t[:, None] * (K * H) + o_d[None, :], mask=m_k, other=0.0)
    b_beta = tl.load(beta + (bos * H + i_h) + o_t * H, mask=m_t, other=0.0)
    b_q = tl.load(q + (bos * HQ + i_hq) * K + o_t[:, None] * (K * HQ) + o_d[None, :], mask=m_k, other=0.0)
    b_k = tl.load(k + (bos * H + i_h) * K + o_t[:, None] * (K * H) + o_d[None, :], mask=m_k, other=0.0)
    b_T = tl.load(AT + (bos * H + i_h) * BT + o_t[:, None] * (BT * H) + o_i[None, :], mask=m_T, other=0.0)
    b_w_beta = (b_w * b_beta[:, None]).to(b_w.dtype)

    b_qw = tl.where(o_i[:, None] >= o_i[None, :], tl.dot(b_q, tl.trans(b_w)), 0.0).to(b_q.dtype)
    b_wbk = tl.where(o_i[:, None] > o_i[None, :], tl.dot(b_w_beta, tl.trans(b_k)), 0.0).to(b_k.dtype)
    b_Twbk = tl.dot(b_T, b_wbk).to(b_w.dtype)

    b_dA_local = tl.load(
        dA_local + (bos * HQ + i_hq) * BT + o_t[:, None] * (BT * HQ) + o_i[None, :],
        mask=m_T,
        other=0.0,
    )

    b_dq = tl.load(dq + (bos * HQ + i_hq) * K + o_t[:, None] * (K * HQ) + o_d[None, :], mask=m_k, other=0.0)
    b_dw += tl.load(dw1 + (bos * HQ + i_hq) * K + o_t[:, None] * (K * HQ) + o_d[None, :], mask=m_k, other=0.0)

    b_dqw = -tl.dot(b_dA_local, tl.trans(b_Twbk)) - tl.dot(b_dq.to(b_Twb.dtype), tl.trans(b_Twb))
    b_dTwb = -tl.dot(tl.trans(b_qw), b_dq) + tl.load(
        dw2 + (bos * HQ + i_hq) * K + o_t[:, None] * (K * HQ) + o_d[None, :],
        mask=m_k,
        other=0.0,
    )
    b_dT = tl.dot(b_dTwb.to(b_w_beta.dtype), tl.trans(b_w_beta), b_dT)
    b_dw_beta = tl.dot(tl.trans(b_T), b_dTwb.to(b_T.dtype), b_dw_beta)

    b_dqw = tl.where(o_i[:, None] >= o_i[None, :], b_dqw, 0.0)
    b_dq += tl.dot(b_dA_local.to(b_k.dtype), b_k)
    b_dq += tl.dot(b_dqw.to(b_w.dtype), b_w)
    b_dw = tl.dot(tl.trans(b_dqw.to(b_q.dtype)), b_q, b_dw)
    tl.store(
        dq_new + (bos * HQ + i_hq) * K + o_t[:, None] * (K * HQ) + o_d[None, :],
        b_dq.to(dq_new.dtype.element_ty),
        mask=m_k,
    )

    b_dk = tl.load(dk + (bos * HQ + i_hq) * K + o_t[:, None] * (K * HQ) + o_d[None, :], mask=m_k, other=0.0)
    b_dTwbk = -tl.dot(tl.trans(b_qw), b_dA_local.to(b_qw.dtype)) - tl.dot(b_w, tl.trans(b_dk.to(b_w.dtype)))
    b_dw -= tl.dot(b_Twbk, b_dk.to(b_w.dtype))
    b_dT = tl.dot(b_dTwbk.to(b_wbk.dtype), tl.trans(b_wbk), b_dT)
    b_dwbk = tl.where(o_i[:, None] > o_i[None, :], tl.dot(tl.trans(b_T), b_dTwbk.to(b_T.dtype)), 0.0).to(b_w.dtype)
    b_dw_beta = tl.dot(b_dwbk, b_k, b_dw_beta)

    b_dk += tl.dot(tl.trans(b_dwbk), b_w_beta)
    b_dk += tl.dot(tl.trans(b_dA_local), b_q)
    tl.store(
        dk_new + (bos * HQ + i_hq) * K + o_t[:, None] * (K * HQ) + o_d[None, :],
        b_dk.to(dk_new.dtype.element_ty),
        mask=m_k,
    )

    b_Tt = tl.load(
        AT + (bos * H + i_h) * BT + o_i[:, None] + o_t[None, :] * (BT * H),
        mask=(o_i[:, None] < BT) & m_t[None, :],
        other=0.0,
    )
    b_dT = tl.where(o_i[:, None] > o_i[None, :], b_dT, 0.0).to(b_w.dtype)
    b_dT = tl.dot(b_Tt, b_dT).to(b_w.dtype)
    b_dT = tl.dot(b_dT, b_Tt)
    b_dT = tl.where(o_i[:, None] > o_i[None, :], -b_dT, 0.0).to(b_k.dtype)

    b_dw_beta = tl.dot(b_dT, b_w, b_dw_beta)
    b_dw = tl.dot(tl.trans(b_dT), b_w_beta, b_dw)
    b_dw += b_dw_beta * b_beta[:, None]
    b_dbeta = tl.sum(b_dw_beta * b_w, axis=1)

    tl.store(
        dw + (bos * HQ + i_hq) * K + o_t[:, None] * (K * HQ) + o_d[None, :],
        b_dw.to(dw.dtype.element_ty),
        mask=m_k,
    )
    tl.store(
        dbeta + (bos * HQ + i_hq) + o_t * HQ,
        b_dbeta.to(dbeta.dtype.element_ty),
        mask=m_t,
    )


def intra_chunk_preprocess_bwd_fn(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    w2: torch.Tensor,
    beta: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dA_local: torch.Tensor,
    dw1: torch.Tensor,
    dw2: torch.Tensor,
    A: torch.Tensor,
    L: torch.Tensor,
    D: torch.Tensor,
    do: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
):
    del L, D, do, scale
    BT = A.shape[-1]
    HQ = q.shape[-2]
    B, T, H, K = k.shape
    G = HQ // H
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    grid = (NT, B * HQ)

    dbeta = torch.empty(B, T, HQ, device=q.device, dtype=k.dtype if G == 1 else torch.float32)
    dw = torch.empty(B, T, HQ, K, device=q.device, dtype=k.dtype if G == 1 else torch.float32)
    dk_new = torch.empty_like(dk, dtype=k.dtype if G == 1 else torch.float32)
    dq_new = torch.empty_like(dq, dtype=q.dtype)

    intra_chunk_preprocess_bwd_kernel[grid](
        q=q,
        k=k,
        w=w,
        w2=w2,
        beta=beta,
        AT=A,
        dA_local=dA_local,
        dq=dq,
        dq_new=dq_new,
        dk=dk,
        dk_new=dk_new,
        dw=dw,
        dbeta=dbeta,
        dw1=dw1,
        dw2=dw2,
        T=T,
        offsets=cu_seqlens,
        indices=chunk_indices,
        HQ=HQ,
        G=G,
        H=H,
        K=K,
        BT=BT,
        BK=triton.next_power_of_2(K),
        num_warps=8 if K >= 128 else (2 if K <= 32 else 4),
        num_stages=1,
    )
    return dq_new, dk_new, dbeta, dw
