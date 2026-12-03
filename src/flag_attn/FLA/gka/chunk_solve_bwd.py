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

"""Portable pure-Triton implicit-differentiation backward kernels for GKA solve."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

import flag_attn.runtime as runtime
from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets
from flag_attn.FLA.utils import exp2

_INTRA_BWD_CONFIGS = [
    triton.Config({}, num_warps=w, num_stages=s)
    for w in (2, 4, 8)
    for s in (1, 2)
]

_INTER_BWD_CONFIGS = [
    triton.Config({}, num_warps=w, num_stages=s)
    for w in (2, 4, 8)
    for s in (1, 2, 3)
]


@triton.heuristics(
    {
        "USE_GK": lambda args: args["gk"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=runtime.get_tuned_config("chunk_gka_bwd_kernel_dk_intra") or _INTRA_BWD_CONFIGS,
    key=["H", "K", "BT", "PART"],
    restore_value=["dk", "dg"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def chunk_gka_bwd_kernel_dk_intra(
    k,
    x,
    dq,
    h,
    dh,
    fro,
    gk,
    dk,
    dg,
    hs,
    cu_seqlens,
    chunk_indices,
    ridge_ratio,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    PART: tl.constexpr,
    USE_GK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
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

    k += (bos * H + i_h) * K
    x += (bos * H + i_h) * K
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    fro += bos * H + i_h
    h += (i_tg * H + i_h) * (K * K)
    dh += (i_tg * H + i_h) * (K * K)
    hs += (i_tg * H + i_h) * (K * K)

    o_t = i_t * BT + tl.arange(0, BT)
    o_k = tl.arange(0, BK)
    m_t = o_t < T
    m_k = o_k < K
    m_tk = m_t[:, None] & m_k[None, :]
    m_kk = m_k[:, None] & m_k[None, :]
    i_last = tl.minimum(BT, T - i_t * BT) - 1

    b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_x = tl.load(x + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_dq = tl.load(dq + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    if PART != 1:
        b_h = tl.load(h + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0)
    if PART != 2 or USE_GK:
        b_dh = tl.load(dh + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0)

    m_s = (o_t[:, None] <= o_t[None, :]) & m_t[:, None] & m_t[None, :]
    if USE_GK:
        b_g = tl.load(gk + (bos * H + i_h) + o_t * H, mask=m_t, other=0.0).to(tl.float32)
        b_g_last = tl.load(gk + (bos * H + i_h) + (i_t * BT + i_last) * H).to(tl.float32)
        b_m = tl.where(m_s, exp2(b_g[None, :] - b_g[:, None]), 0.0)
        b_gh = exp2(b_g)
        b_gl = exp2(b_g_last - b_g)
    else:
        b_m = m_s.to(tl.float32)
        b_gh = tl.full([BT], 1.0, dtype=tl.float32)
        b_gl = tl.full([BT], 1.0, dtype=tl.float32)

    if PART != 2:
        b_s = tl.dot(b_k, tl.trans(b_x)) * b_m
        b_ds = tl.dot(b_k, tl.trans(b_dq))
        b_k2 = (b_k * b_gl[:, None]).to(b_k.dtype)
        b_dk = tl.dot(b_k2, (b_dh + tl.trans(b_dh)).to(b_k.dtype))
        b_dk += tl.dot(b_s.to(b_dq.dtype), b_dq)
        b_dk += tl.dot((b_ds * b_m).to(b_x.dtype), b_x)
    else:
        b_dk = tl.zeros([BT, BK], dtype=tl.float32)

    if USE_GK:
        b_dg = tl.zeros([BT], dtype=tl.float32)
        if PART != 2:
            b_dm = tl.where(m_s, b_s * b_ds, 0.0)
            b_dg = tl.sum(b_dm, axis=0) - tl.sum(b_dm, axis=1)
        if PART != 1:
            b_dg += tl.sum(tl.dot(b_dq, b_h) * b_gh[:, None] * b_x, axis=1)
        b_dg_last = 0.0
        if PART != 2:
            b_dgl = tl.sum(tl.dot(b_k2, b_dh.to(b_k.dtype)) * b_k, axis=1)
            b_dg -= b_dgl
            b_dg_last = tl.sum(b_dgl)
        if PART != 1:
            b_dg_last += tl.sum(b_dh.to(tl.float32) * b_h.to(tl.float32)) * exp2(b_g_last)
        b_dg = tl.where(tl.arange(0, BT) == i_last, b_dg + b_dg_last, b_dg)

    if PART != 1:
        b_fro = tl.load(fro + o_t * H, mask=m_t, other=1.0)
        b_tmp = ridge_ratio * tl.sum(b_dq.to(tl.float32) * b_x.to(tl.float32), axis=1)
        if USE_GK:
            b_dg += b_tmp * b_fro
        b_w = tl.where(m_t, 2.0 * b_tmp / b_fro, 0.0)
        b_w1 = tl.sum(b_m * (b_gh * b_w)[None, :], axis=1)
        b_w2 = tl.dot(b_m * b_w[None, :], tl.trans(b_m))
        b_t = tl.dot((tl.dot(b_k, tl.trans(b_k)) * b_w2).to(b_k.dtype), b_k).to(tl.float32)
        b_t += tl.dot((b_w1[:, None] * b_k).to(b_k.dtype), b_h.to(b_k.dtype))
        b_dk += b_t
        if USE_GK:
            b_dg -= tl.sum(b_t * b_k, axis=1) * 0.5

        b_hs = tl.sum(b_gh * b_gh * b_w) * b_h
        b_hs += tl.dot(tl.trans((b_w1[:, None] * b_k).to(b_k.dtype)), b_k)
        tl.store(hs + o_k[:, None] * K + o_k[None, :], b_hs.to(hs.dtype.element_ty), mask=m_kk)

    p_dk = dk + o_t[:, None] * (H * K) + o_k[None, :]
    if PART == 2:
        b_dk -= tl.load(p_dk, mask=m_tk, other=0.0).to(tl.float32)
    tl.store(p_dk, (-b_dk).to(dk.dtype.element_ty), mask=m_tk)
    if USE_GK:
        p_dg = dg + (bos * H + i_h) + o_t * H
        if PART == 2:
            b_dg += tl.load(p_dg, mask=m_t, other=0.0)
        tl.store(p_dg, b_dg.to(dg.dtype.element_ty), mask=m_t)


@triton.heuristics(
    {
        "USE_GK": lambda args: args["gk"] is not None,
        "STORE_INITIAL_STATE_GRADIENT": lambda args: args["dh0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=runtime.get_tuned_config("chunk_gka_bwd_kernel_dk_inter") or _INTER_BWD_CONFIGS,
    key=["H", "K", "BT"],
    restore_value=["dk", "dg"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def chunk_gka_bwd_kernel_dk_inter(
    k,
    h,
    hs,
    gk,
    dk,
    dg,
    dh0,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    USE_GK: tl.constexpr,
    STORE_INITIAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_nh = tl.program_id(0).to(tl.int64)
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

    k += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_kk = m_k[:, None] & m_k[None, :]

    b_hs = tl.zeros([BK, BK], dtype=tl.float32)
    for i_c in range(NT - 1, -1, -1):
        i_t = i_c.to(tl.int64)
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        m_tk = m_t[:, None] & m_k[None, :]
        i_last = tl.minimum(BT, T - i_t * BT) - 1
        o_s = ((boh + i_t) * H + i_h) * (K * K)

        b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
        b_h = tl.load(h + o_s + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0)
        b_hs_local = tl.load(hs + o_s + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0)
        if USE_GK:
            b_g = tl.load(gk + (bos * H + i_h) + o_t * H, mask=m_t, other=0.0).to(tl.float32)
            b_g_last = tl.load(gk + (bos * H + i_h) + (i_t * BT + i_last) * H).to(tl.float32)
            b_gl = exp2(b_g_last - b_g)
        else:
            b_gl = tl.full([BT], 1.0, dtype=tl.float32)

        b_dk = -tl.dot((b_k * b_gl[:, None]).to(b_k.dtype), b_hs.to(b_k.dtype))
        if USE_GK:
            b_dg = tl.sum(b_dk.to(tl.float32) * b_k, axis=1) * 0.5
            b_hs *= exp2(b_g_last)
            b_dg_last = tl.sum(b_hs * b_h) * 0.5 - tl.sum(b_dg)
            b_dg = tl.where(tl.arange(0, BT) == i_last, b_dg + b_dg_last, b_dg)
            p_dg = dg + (bos * H + i_h) + o_t * H
            tl.store(p_dg, (tl.load(p_dg, mask=m_t, other=0.0) + b_dg).to(dg.dtype.element_ty), mask=m_t)
        b_hs += b_hs_local

        p_dk = dk + o_t[:, None] * (H * K) + o_k[None, :]
        tl.store(
            p_dk,
            (tl.load(p_dk, mask=m_tk, other=0.0).to(tl.float32) + b_dk).to(dk.dtype.element_ty),
            mask=m_tk,
        )

    if STORE_INITIAL_STATE_GRADIENT:
        tl.store(dh0 + i_nh * (K * K) + o_k[:, None] * K + o_k[None, :], b_hs.to(dh0.dtype.element_ty), mask=m_kk)


def chunk_gka_solve_bwd(
    k: torch.Tensor,
    x: torch.Tensor,
    dq: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    fro: torch.Tensor,
    gk: torch.Tensor | None = None,
    ridge_ratio: float = 0.02,
    output_dh0: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    split: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Compute gradients of the GKA ridge solve w.r.t. keys, decay, and initial state."""
    B, T, H, K = k.shape
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = len(cu_seqlens) - 1, len(chunk_indices), prepare_chunk_offsets(cu_seqlens, BT)
    BK = max(triton.next_power_of_2(K), 16)

    dk = torch.empty_like(k)
    dg = torch.empty(B, T, H, dtype=torch.float, device=k.device) if gk is not None else None
    hs = torch.empty_like(h)
    dh0 = k.new_empty(N, H, K, K, dtype=torch.float) if output_dh0 else None

    if split is None:
        split = k.dtype == torch.float32 and K > 64
    for part in ((1, 2) if split else (0,)):
        chunk_gka_bwd_kernel_dk_intra[(NT, B * H)](
            k=k,
            x=x,
            dq=dq,
            h=h,
            dh=dh,
            fro=fro,
            gk=gk,
            dk=dk,
            dg=dg,
            hs=hs,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            ridge_ratio=ridge_ratio,
            T=T,
            H=H,
            K=K,
            BT=BT,
            BK=BK,
            PART=part,
        )
    chunk_gka_bwd_kernel_dk_inter[(N * H,)](
        k=k,
        h=h,
        hs=hs,
        gk=gk,
        dk=dk,
        dg=dg,
        dh0=dh0,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=H,
        K=K,
        BT=BT,
        BK=BK,
    )
    if dg is not None:
        dg = -dg
    if dh0 is not None:
        dh0 = -0.5 * dh0
    return dk, dg, dh0
