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

"""Portable pure-Triton forward Chebyshev ridge solver for chunked GKA."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

import flag_attn.runtime as runtime
from flag_attn.FLA.index import prepare_chunk_indices
from flag_attn.FLA.utils import exp2

_SOLVE_FWD_CONFIGS = [
    triton.Config({}, num_warps=4, num_stages=num_stages)
    for num_stages in (1, 2, 3)
]


@triton.heuristics(
    {
        "USE_GK": lambda args: args["gk"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=runtime.get_tuned_config("chunk_gka_solve_fwd_kernel") or _SOLVE_FWD_CONFIGS,
    key=["H", "K", "BT", "NUM_ITER", "LOAD_FRO"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def chunk_gka_solve_fwd_kernel(
    q,
    k,
    h,
    gk,
    x,
    fro,
    cu_seqlens,
    chunk_indices,
    ridge_ratio,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    NUM_ITER: tl.constexpr,
    LOAD_FRO: tl.constexpr,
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

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    x += (bos * H + i_h) * K
    fro += bos * H + i_h
    h += (i_tg * H + i_h) * (K * K)

    o_t = i_t * BT + tl.arange(0, BT)
    o_k = tl.arange(0, BK)
    m_t = o_t < T
    m_k = o_k < K
    m_tk = m_t[:, None] & m_k[None, :]

    b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_h = tl.load(h + o_k[:, None] * K + o_k[None, :], mask=m_k[:, None] & m_k[None, :], other=0.0)

    m_s = (o_t[:, None] >= o_t[None, :]) & m_t[:, None] & m_t[None, :]
    if USE_GK:
        b_gk = tl.load(gk + (bos * H + i_h) + o_t * H, mask=m_t, other=0.0).to(tl.float32)
        b_m = tl.where(m_s, exp2(b_gk[:, None] - b_gk[None, :]), 0.0).to(b_q.dtype)
        b_gh = exp2(b_gk)
    else:
        b_m = m_s.to(b_q.dtype)
        b_gh = tl.full([BT], 1.0, dtype=tl.float32)

    if LOAD_FRO:
        b_fro = tl.load(fro + o_t * H, mask=m_t, other=1.0)
    else:
        b_kk = tl.dot(b_k, tl.trans(b_k))
        b_fro = tl.sum(tl.dot(b_m.to(tl.float32), b_kk * b_kk) * b_m, axis=1)
        b_fro += b_gh * (b_gh * tl.sum(b_h.to(tl.float32) * b_h.to(tl.float32)))
        b_khk = tl.sum(b_k * tl.dot(b_k.to(b_h.dtype), b_h), axis=1)
        b_fro = tl.sqrt(b_fro + 2.0 * b_gh * tl.sum(b_m * b_khk[None, :], axis=1))
        b_fro = tl.where(m_t, b_fro, 1.0)

    b_lamb = (ridge_ratio * b_fro)[:, None]
    b_step = 2.0 / (2.0 * b_lamb + b_fro[:, None])
    b_rho = b_fro[:, None] / (2.0 * b_lamb + b_fro[:, None]) / 2.0
    b_rho = b_rho * b_rho

    b_x_prev = tl.zeros([BT, BK], dtype=tl.float32)
    b_x = b_step * b_q.to(tl.float32)
    b_w = tl.full([BT, 1], 2.0, dtype=tl.float32)
    b_kt = tl.trans(b_k)
    for _ in range(NUM_ITER):
        b_w = 1.0 / (1.0 - b_rho * b_w)
        b_r = (
            tl.dot((b_x * b_gh[:, None]).to(b_h.dtype), b_h)
            + tl.dot((tl.dot(b_x.to(b_k.dtype), b_kt) * b_m).to(b_k.dtype), b_k)
            + b_lamb * b_x
            - b_q
        )
        b_d = b_step * b_w * b_r + (b_w - 1.0) * b_x_prev
        b_x_prev = b_x
        b_x = b_w * b_x - b_d

    tl.store(
        x + o_t[:, None] * (H * K) + o_k[None, :],
        b_x.to(x.dtype.element_ty),
        mask=m_tk,
    )
    if not LOAD_FRO:
        tl.store(fro + o_t * H, b_fro.to(fro.dtype.element_ty), mask=m_t)


def chunk_gka_solve_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    h: torch.Tensor,
    gk: torch.Tensor | None = None,
    fro: torch.Tensor | None = None,
    ridge_ratio: float = 0.02,
    num_iter: int = 30,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve `(H_t + ridge_ratio * ||H_t||_F * I) x_t = q_t` via Chebyshev iteration."""
    B, T, H, K = q.shape
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    BK = max(triton.next_power_of_2(K), 16)

    load_fro = fro is not None
    if fro is None:
        fro = q.new_empty(B, T, H, dtype=torch.float)
    x = torch.empty_like(q)
    grid = (NT, B * H)
    chunk_gka_solve_fwd_kernel[grid](
        q=q,
        k=k,
        h=h,
        gk=gk,
        x=x,
        fro=fro,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        ridge_ratio=ridge_ratio,
        T=T,
        H=H,
        K=K,
        BT=BT,
        BK=BK,
        NUM_ITER=num_iter,
        LOAD_FRO=load_fro,
    )
    return x, fro
