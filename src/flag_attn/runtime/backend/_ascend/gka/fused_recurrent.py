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

"""Ascend 910B UB-safe paneled fused recurrent GKA decode (supports K up to 128)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.gka.chunk import check_gka_inputs
from flag_attn.FLA.gka.simple_gla import fused_recurrent_simple_gla_fwd
from flag_attn.FLA.utils import exp
from flag_attn.utils import input_guard


@triton.heuristics(
    {
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_ALPHA": lambda args: args["alpha"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def ascend_fused_recurrent_gka_solve_kernel(
    q,
    k,
    gk,
    alpha,
    q_mix_out,
    h0,
    ht,
    cu_seqlens,
    ridge_ratio,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BS: tl.constexpr,
    NUM_ITER: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_ALPHA: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """4-panel UB-safe recurrent Chebyshev solver with fused alpha mixing."""
    i_nh = tl.program_id(0).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_n * T

    cols = tl.arange(0, BK)
    m_col = cols < K

    # Hold H_kk in 4 row panels of [BS, BK] (BS = BK // 4) to avoid 128x128 UB spikes.
    b0 = tl.zeros([BS, BK], dtype=tl.float32)
    b1 = tl.zeros([BS, BK], dtype=tl.float32)
    b2 = tl.zeros([BS, BK], dtype=tl.float32)
    b3 = tl.zeros([BS, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        h0_base = h0 + i_nh * (K * K)
        r0 = 0 * BS + tl.arange(0, BS)
        r1 = 1 * BS + tl.arange(0, BS)
        r2 = 2 * BS + tl.arange(0, BS)
        r3 = 3 * BS + tl.arange(0, BS)
        b0 = tl.load(h0_base + r0[:, None] * K + cols[None, :], mask=(r0[:, None] < K) & m_col[None, :], other=0.0).to(tl.float32)
        b1 = tl.load(h0_base + r1[:, None] * K + cols[None, :], mask=(r1[:, None] < K) & m_col[None, :], other=0.0).to(tl.float32)
        b2 = tl.load(h0_base + r2[:, None] * K + cols[None, :], mask=(r2[:, None] < K) & m_col[None, :], other=0.0).to(tl.float32)
        b3 = tl.load(h0_base + r3[:, None] * K + cols[None, :], mask=(r3[:, None] < K) & m_col[None, :], other=0.0).to(tl.float32)

    inv_denom = 1.0 / (2.0 * ridge_ratio + 1.0)
    rho_sq = (0.5 * inv_denom) * (0.5 * inv_denom)

    p_q = q + (bos * H + i_h) * K
    p_k = k + (bos * H + i_h) * K
    p_out = q_mix_out + (bos * H + i_h) * K
    if USE_GK:
        p_gk = gk + bos * H + i_h
    if USE_ALPHA:
        p_alpha = alpha + bos * H + i_h

    r0 = 0 * BS + tl.arange(0, BS)
    r1 = 1 * BS + tl.arange(0, BS)
    r2 = 2 * BS + tl.arange(0, BS)
    r3 = 3 * BS + tl.arange(0, BS)

    for _ in range(0, T):
        b_q = tl.load(p_q + cols, mask=m_col, other=0.0).to(tl.float32)
        b_k = tl.load(p_k + cols, mask=m_col, other=0.0).to(tl.float32)
        if USE_GK:
            gamma = exp(tl.load(p_gk).to(tl.float32))
            b0 = b0 * gamma
            b1 = b1 * gamma
            b2 = b2 * gamma
            b3 = b3 * gamma
        k0 = tl.load(p_k + r0, mask=r0 < K, other=0.0).to(tl.float32)
        k1 = tl.load(p_k + r1, mask=r1 < K, other=0.0).to(tl.float32)
        k2 = tl.load(p_k + r2, mask=r2 < K, other=0.0).to(tl.float32)
        k3 = tl.load(p_k + r3, mask=r3 < K, other=0.0).to(tl.float32)
        b0 = b0 + k0[:, None] * b_k[None, :]
        b1 = b1 + k1[:, None] * b_k[None, :]
        b2 = b2 + k2[:, None] * b_k[None, :]
        b3 = b3 + k3[:, None] * b_k[None, :]

        b_fro = tl.sqrt(tl.sum(b0 * b0) + tl.sum(b1 * b1) + tl.sum(b2 * b2) + tl.sum(b3 * b3))
        b_lamb = ridge_ratio * b_fro
        b_step = 2.0 * inv_denom / b_fro
        b_x_prev = tl.zeros([BK], dtype=tl.float32)
        b_x = tl.where(m_col, b_step * b_q, 0.0)
        w = 2.0

        for _ in range(NUM_ITER):
            w = 1.0 / (1.0 - rho_sq * w)
            x0 = tl.gather(b_x, r0, axis=0)
            x1 = tl.gather(b_x, r1, axis=0)
            x2 = tl.gather(b_x, r2, axis=0)
            x3 = tl.gather(b_x, r3, axis=0)
            b_hx = (
                tl.sum(b0 * x0[:, None], axis=0)
                + tl.sum(b1 * x1[:, None], axis=0)
                + tl.sum(b2 * x2[:, None], axis=0)
                + tl.sum(b3 * x3[:, None], axis=0)
            )
            b_r = tl.where(m_col, b_hx, 0.0) + b_lamb * b_x - b_q
            b_d = (b_step * w) * b_r + (w - 1.0) * b_x_prev
            b_x_prev = b_x
            b_x = tl.where(m_col, w * b_x - b_d, 0.0)

        if USE_ALPHA:
            b_alpha = tl.load(p_alpha).to(tl.float32)
            b_qmix = b_q + b_alpha * (b_x - b_q)
        else:
            b_qmix = b_x
        tl.store(p_out + cols, b_qmix.to(q_mix_out.dtype.element_ty), mask=m_col)

        p_q += H * K
        p_k += H * K
        p_out += H * K
        if USE_GK:
            p_gk += H
        if USE_ALPHA:
            p_alpha += H

    if STORE_FINAL_STATE:
        ht_base = ht + i_nh * (K * K)
        tl.store(ht_base + r0[:, None] * K + cols[None, :], b0.to(ht.dtype.element_ty), mask=(r0[:, None] < K) & m_col[None, :])
        tl.store(ht_base + r1[:, None] * K + cols[None, :], b1.to(ht.dtype.element_ty), mask=(r1[:, None] < K) & m_col[None, :])
        tl.store(ht_base + r2[:, None] * K + cols[None, :], b2.to(ht.dtype.element_ty), mask=(r2[:, None] < K) & m_col[None, :])
        tl.store(ht_base + r3[:, None] * K + cols[None, :], b3.to(ht.dtype.element_ty), mask=(r3[:, None] < K) & m_col[None, :])


@input_guard
def _ascend_fused_recurrent_gka_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    gk: torch.Tensor | None,
    alpha: torch.Tensor | None,
    scale: float,
    ridge_ratio: float,
    num_iter: int,
    h_kk0: torch.Tensor | None,
    h_kv0: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    B, T, H, K = q.shape
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK = max(triton.next_power_of_2(K), 16)
    BS = max(BK // 4, 4)

    q_mix = torch.empty_like(q)
    h_kk = q.new_empty(N, H, K, K, dtype=torch.float) if output_final_state else None
    ascend_fused_recurrent_gka_solve_kernel[(N * H,)](
        q=q,
        k=k,
        gk=gk,
        alpha=alpha,
        q_mix_out=q_mix,
        h0=h_kk0,
        ht=h_kk,
        cu_seqlens=cu_seqlens,
        ridge_ratio=ridge_ratio,
        T=T,
        H=H,
        K=K,
        BK=BK,
        BS=BS,
        NUM_ITER=num_iter,
    )
    o, h_kv = fused_recurrent_simple_gla_fwd(
        q=q_mix,
        k=k,
        v=v,
        g=g,
        scale=scale,
        initial_state=h_kv0,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
    final_state = (h_kk, h_kv) if output_final_state else None
    return o, final_state


@torch.compiler.disable
def fused_recurrent_gka(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    alpha: torch.Tensor | None = None,
    scale: float | None = None,
    ridge_ratio: float = 0.02,
    num_iter: int = 30,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Ascend 910B UB-safe fused recurrent GKA."""
    h_kk0, h_kv0, scale = check_gka_inputs(q, k, v, g, gk, alpha, scale, num_iter, initial_state, cu_seqlens)
    return _ascend_fused_recurrent_gka_fwd(
        q=q, k=k, v=v, g=g, gk=gk, alpha=alpha, scale=scale, ridge_ratio=ridge_ratio,
        num_iter=num_iter, h_kk0=h_kk0, h_kv0=h_kv0, output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
