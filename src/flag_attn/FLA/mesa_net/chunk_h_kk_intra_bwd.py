# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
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

"""Intra-chunk backward gradients for the MesaNet H_kk CG-solve branch."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

import flag_attn.runtime as runtime
from flag_attn.FLA.index import prepare_chunk_indices
from flag_attn.FLA.utils import exp2

from .utils import ampere_maxnreg_kwargs, is_nvidia_vendor, prune_hopper_flagtree_bk64_configs

_NUM_WARPS = [2, 4, 8]
_MAXNREG = ampere_maxnreg_kwargs()
_H_KK_INTRA_CONFIGS = [
    triton.Config({}, num_warps=w, num_stages=s, **_MAXNREG)
    for w in _NUM_WARPS
    for s in (2, 3, 4)
]


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=runtime.get_tuned_config("mesa_net_h_kk_bwd_intra_kernel") or _H_KK_INTRA_CONFIGS,
    key=["H", "K", "BT", "BK"],
    prune_configs_by={"early_config_prune": prune_hopper_flagtree_bk64_configs},
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def chunk_mesa_net_h_kk_bwd_intra_kernel(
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
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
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

    b_dg_last = tl.zeros([1], dtype=tl.float32)
    b_dg = tl.zeros([BT], dtype=tl.float32)

    o_k = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    m_k = o_k < K
    m_tk = m_t[:, None] & m_k[None, :]
    m_tv = m_t[:, None] & (o_v[None, :] < V)
    m_h = (o_v[:, None] < V) & m_k[None, :]
    p_g = g + o_t * H
    b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
    last_idx = tl.minimum(i_t * BT + BT, T) - 1
    b_g_last = tl.load(g + last_idx * H).to(tl.float32)
    b_gk = tl.where(m_t, exp2(b_g_last - b_g), 0.0)

    p_q_star = q_star + o_t[:, None] * (H * V) + o_v[None, :]
    b_q_star = tl.load(p_q_star, mask=m_tv, other=0.0)
    p_dq = dq + o_t[:, None] * (H * V) + o_v[None, :]
    b_dq = tl.load(p_dq, mask=m_tv, other=0.0)
    b_dlamb = -tl.sum(b_q_star * b_dq, axis=0)
    p_dlamb = dlamb + o_k
    tl.store(p_dlamb, b_dlamb.to(p_dlamb.dtype.element_ty), mask=m_k)

    p_h = h + o_v[:, None] + o_k[None, :] * V
    p_dh = dh + o_v[:, None] + o_k[None, :] * V
    p_beta = beta + o_t * H
    b_beta = tl.load(p_beta, mask=m_t, other=0.0)
    p_k = k + o_t[:, None] * (H * K) + o_k[None, :]
    b_v = tl.load(p_k, mask=m_tk, other=0.0)
    b_k = (b_v * b_beta[:, None]).to(b_v.dtype)

    m_s = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_m = tl.where(m_s, exp2(tl.where(m_s, b_g[:, None] - b_g[None, :], 0.0)), 0.0)
    b_s = tl.dot(b_q_star, tl.trans(b_k)) * b_m
    b_ds = tl.dot(b_dq, tl.trans(b_v))
    b_dv = tl.dot(tl.trans(b_s.to(b_dq.dtype)), b_dq)
    b_dm = tl.where(tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :], b_s * b_ds, 0.0)
    b_dg += tl.sum(b_dm, axis=1)
    b_dg -= tl.sum(b_dm, axis=0)
    b_ds = b_ds * b_m
    b_dk = tl.dot(tl.trans(b_ds.to(b_q_star.dtype)), b_q_star)

    b_h = tl.load(p_h, mask=m_h, other=0.0)
    b_g_exp_q = tl.where(m_t, exp2(b_g), 0.0)
    b_dg += tl.sum(tl.dot(b_dq.to(b_h.dtype), tl.trans(b_h)) * b_g_exp_q[:, None] * b_q_star, axis=1)
    b_dh = tl.load(p_dh, mask=m_h, other=0.0)
    b_dk2 = tl.dot(b_v, b_dh.to(b_v.dtype)) * b_gk[:, None]
    b_dg -= tl.sum(b_dk2 * b_k, axis=1)
    b_dg_last += tl.sum(b_dk2 * b_k)
    b_dk += b_dk2
    b_dv += tl.dot(b_k, tl.trans(b_dh).to(b_k.dtype)) * b_gk[:, None]
    b_dh_h = b_dh.to(tl.float32) * b_h.to(tl.float32)
    b_dg_last += tl.sum(b_dh_h) * exp2(b_g_last)

    p_dk_beta = dk_beta + o_t[:, None] * (H * K) + o_k[None, :]
    b_dk -= tl.load(p_dk_beta, mask=m_tk, other=0.0)
    b_dbeta = tl.sum(b_dk * b_v, axis=1)
    b_dk = b_dk * b_beta[:, None] + b_dv
    b_dk = -b_dk

    b_dg = tl.where(o_t < last_idx, b_dg, b_dg + b_dg_last)
    p_dk = dk + o_t[:, None] * (H * K) + o_k[None, :]
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_tk)
    p_dg = dg + o_t * H
    tl.store(p_dg, -b_dg.to(p_dg.dtype.element_ty), mask=m_t)
    p_dbeta = dbeta + o_t * H
    tl.store(p_dbeta, -b_dbeta.to(p_dbeta.dtype.element_ty), mask=m_t)


def chunk_mesa_net_h_kk_bwd_intra_fn(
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
    """Compute dk, dg, dlamb, and dbeta from the implicit H_kk CG-solve backward."""
    B, T, H, K = k.shape
    V = K
    BT = min(chunk_size, max(16, triton.next_power_of_2(T)))
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    BK = max(triton.next_power_of_2(K), 16)
    BV = max(triton.next_power_of_2(V), 16)
    dk = torch.empty_like(k)
    dg = torch.empty_like(g)
    dbeta = torch.empty_like(beta)
    dlamb = torch.empty(B, NT, H, K, dtype=torch.float32, device=k.device)
    grid = (NT, B * H)

    chunk_mesa_net_h_kk_bwd_intra_kernel[grid](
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
        B=B,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
    )
    dlamb = dlamb.sum([0, 1])
    return dk, dg, dlamb, dbeta
