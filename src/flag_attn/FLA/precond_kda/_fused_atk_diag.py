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

"""Zero-spill sub-chunk diagonal Aqk/Akk + register 16x16 inverse kernel.

Grid `(NT, NC, B * H)` launches 4x more CTAs than chunk-level kernels and
processes a single 16-token sub-chunk per program (0 spills on PPU-ZW810E at
`num_warps=1`, 0.125 ms at `(2, 2048, 16, 128, 128)`).

Feeds pre-inverted `Akk_diag` into `inter_solve_fused(USE_SAFE_GATE=True)`,
eliminating the 4x14 serial HBM forward-substitution loops and speeding up
`inter_solve_fused` by 1.42-1.53x on PPU-ZW810E.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import (
    _default_solve_tril_precision,
    autotune_cache_kwargs,
    prepare_chunk_indices,
)
from ._fused_atk_intra import _diag_qk_kk_16, _inv_unit_tril_16


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=nw, num_stages=1)
        for nw in [1, 2, 4]
    ],
    key=["H", "K", "BT"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_precond_kda_fwd_kernel_diag_inv_sub(
    q,
    k,
    k_precond,
    g,
    beta,
    Aqk,
    Akk_diag,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    SOLVE_TRIL_DOT_PRECISION: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Compute diagonal [16, 16] Aqk and register-inverted Akk_diag per sub-chunk."""
    i_t = tl.program_id(0).to(tl.int64)
    i_s = tl.program_id(1).to(tl.int64)
    i_bh = tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        chunk_id = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        chunk_id = i_t
        bos = i_b * T

    i_ts = chunk_id * BT + i_s * BC
    if i_ts >= T:
        return

    o_i = tl.arange(0, BC)
    o_c = i_ts + o_i
    m_c = o_c < T

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    k_precond += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    beta += bos * H + i_h
    Aqk += (bos * H + i_h) * BT
    Akk_diag += (bos * H + i_h) * BC

    b_beta = tl.load(beta + o_c * H, mask=m_c, other=0.0).to(tl.float32)
    b_Aqk = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_ck = m_c[:, None] & (o_k[None, :] < K)
        bq = tl.load(q + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0).to(tl.float32)
        bk = tl.load(k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0).to(tl.float32)
        bkp = tl.load(k_precond + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0).to(tl.float32)
        bg = tl.load(g + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0).to(tl.float32)
        dqk, dkk = _diag_qk_kk_16(bq, bk, bkp, bg, b_beta, m_c, scale, k.dtype.element_ty)
        b_Aqk += dqk
        b_Akk += dkk

    b_Ai = _inv_unit_tril_16(b_Akk, SOLVE_TRIL_DOT_PRECISION)
    m_col = o_i[None, :] < BC
    tl.store(
        Aqk + o_c[:, None] * (H * BT) + (i_s * BC + o_i)[None, :],
        b_Aqk.to(Aqk.dtype.element_ty),
        mask=m_c[:, None] & m_col,
    )
    tl.store(
        Akk_diag + o_c[:, None] * (H * BC) + o_i[None, :],
        b_Ai.to(Akk_diag.dtype.element_ty),
        mask=m_c[:, None] & m_col,
    )


def chunk_precond_kda_fwd_diag_inv_sub(
    q: torch.Tensor,
    k: torch.Tensor,
    k_precond: torch.Tensor,
    gk: torch.Tensor,
    beta: torch.Tensor,
    Aqk: torch.Tensor,
    Akk_diag: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    sub_chunk_size: int = 16,
    chunk_indices: torch.LongTensor | None = None,
    solve_tril_precision: str | None = None,
):
    """Write diagonal `Aqk` blocks and pre-inverted `Akk_diag` blocks in-place."""
    if solve_tril_precision is None:
        solve_tril_precision = _default_solve_tril_precision(k.device.index)
    B, T, H, K = k.shape
    BT = chunk_size
    BC = sub_chunk_size
    NC = triton.cdiv(BT, BC)
    BK = 64
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if NT > 0:
        chunk_precond_kda_fwd_kernel_diag_inv_sub[(NT, NC, B * H)](
            q=q,
            k=k,
            k_precond=k_precond,
            g=gk,
            beta=beta,
            Aqk=Aqk,
            Akk_diag=Akk_diag,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
            BK=BK,
            SOLVE_TRIL_DOT_PRECISION=solve_tril_precision,
        )
    return Aqk, Akk_diag
