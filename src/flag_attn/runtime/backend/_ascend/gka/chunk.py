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

"""Ascend 910B UB-safe chunked GKA prefill.

Separates Frobenius norm computation (streaming H in [64, 64] panels) from the
Chebyshev solve (with scalar omega/rho and fused alpha query mixing) so K=128
stays comfortably within Ascend's Unified Buffer (UB) budget.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.cumsum import chunk_local_cumsum
from flag_attn.FLA.gka.chunk import check_gka_inputs, chunk_gka as generic_chunk_gka
from flag_attn.FLA.gka.simple_gla import RCP_LN2, gka_chunk_fwd_h, gka_chunk_fwd_o
from flag_attn.FLA.index import prepare_chunk_indices
from flag_attn.FLA.utils import exp2
from flag_attn.utils import input_guard


@triton.jit
def _as_lhs(tile):
    # Prevent Ascend UB aliasing when reusing a dot's left operand.
    return tile + 0


@triton.heuristics(
    {
        "USE_GK": lambda args: args["gk"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def ascend_gka_fro_kernel(
    k,
    h,
    gk,
    fro,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BS: tl.constexpr,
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

    k_base = k + (bos * H + i_h) * K
    h_base = h + (i_tg * H + i_h) * (K * K)
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_s = (o_t[:, None] >= o_t[None, :]) & m_t[:, None] & m_t[None, :]

    if USE_GK:
        b_g = tl.load(gk + (bos * H + i_h) + o_t * H, mask=m_t, other=0.0).to(tl.float32)
        b_m = tl.where(m_s, exp2(b_g[:, None] - b_g[None, :]), 0.0)
        b_gh = tl.where(m_t, exp2(b_g), 0.0)
    else:
        b_m = m_s.to(tl.float32)
        b_gh = tl.where(m_t, 1.0, 0.0)

    # Stream K in BS=64 panels to keep UB small.
    b_kk = tl.zeros([BT, BT], dtype=tl.float32)
    for p in tl.static_range(BK // BS):
        cols = p * BS + tl.arange(0, BS)
        m_tk = m_t[:, None] & (cols[None, :] < K)
        b_kp = tl.load(k_base + o_t[:, None] * (H * K) + cols[None, :], mask=m_tk, other=0.0).to(tl.float32)
        b_kk += tl.dot(_as_lhs(b_kp), tl.trans(b_kp))
    b_fro = tl.sum(tl.dot(_as_lhs(b_m), b_kk * b_kk) * b_m, axis=1)

    h_sq = 0.0
    for rp in tl.static_range(BK // BS):
        r = rp * BS + tl.arange(0, BS)
        for cp in tl.static_range(BK // BS):
            c = cp * BS + tl.arange(0, BS)
            sub = tl.load(h_base + r[:, None] * K + c[None, :], mask=(r[:, None] < K) & (c[None, :] < K), other=0.0).to(
                tl.float32
            )
            h_sq += tl.sum(sub * sub)
    b_fro += b_gh * (b_gh * h_sq)

    b_khk = tl.zeros([BT], dtype=tl.float32)
    for cp in tl.static_range(BK // BS):
        c = cp * BS + tl.arange(0, BS)
        b_part = tl.zeros([BT, BS], dtype=tl.float32)
        for rp in tl.static_range(BK // BS):
            r = rp * BS + tl.arange(0, BS)
            b_kr = tl.load(
                k_base + o_t[:, None] * (H * K) + r[None, :], mask=m_t[:, None] & (r[None, :] < K), other=0.0
            ).to(tl.float32)
            sub = tl.load(
                h_base + r[:, None] * K + c[None, :], mask=(r[:, None] < K) & (c[None, :] < K), other=0.0
            ).to(tl.float32)
            b_part += tl.dot(_as_lhs(b_kr), sub)
        b_kc = tl.load(
            k_base + o_t[:, None] * (H * K) + c[None, :], mask=m_t[:, None] & (c[None, :] < K), other=0.0
        ).to(tl.float32)
        b_khk += tl.sum(b_kc * b_part, axis=1)

    b_fro = tl.sqrt(b_fro + 2.0 * b_gh * tl.sum(b_m * b_khk[None, :], axis=1))
    b_fro = tl.where(m_t, b_fro, 1.0)
    tl.store(fro + (bos * H + i_h) + o_t * H, b_fro.to(fro.dtype.element_ty), mask=m_t)


@triton.heuristics(
    {
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_ALPHA": lambda args: args["alpha"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def ascend_gka_solve_fwd_kernel(
    q,
    k,
    h,
    gk,
    fro,
    alpha,
    q_mix_out,
    cu_seqlens,
    chunk_indices,
    ridge_ratio,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    NUM_ITER: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_ALPHA: tl.constexpr,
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
    h += (i_tg * H + i_h) * (K * K)
    q_mix_out += (bos * H + i_h) * K

    o_t = i_t * BT + tl.arange(0, BT)
    o_k = tl.arange(0, BK)
    m_t = o_t < T
    m_k = o_k < K
    m_tk = m_t[:, None] & m_k[None, :]
    m_kk = m_k[:, None] & m_k[None, :]

    b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_h = tl.load(h + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0)
    b_fro = tl.load(fro + (bos * H + i_h) + o_t * H, mask=m_t, other=1.0).to(tl.float32)

    m_s = (o_t[:, None] >= o_t[None, :]) & m_t[:, None] & m_t[None, :]
    if USE_GK:
        b_gk = tl.load(gk + (bos * H + i_h) + o_t * H, mask=m_t, other=0.0).to(tl.float32)
        b_m = tl.where(m_s, exp2(b_gk[:, None] - b_gk[None, :]), 0.0).to(b_q.dtype)
        b_gh = exp2(b_gk)
    else:
        b_m = m_s.to(b_q.dtype)
        b_gh = tl.full([BT], 1.0, dtype=tl.float32)

    inv_denom = 1.0 / (2.0 * ridge_ratio + 1.0)
    rho_sq = (0.5 * inv_denom) * (0.5 * inv_denom)
    one_minus_clamb = 1.0 - 2.0 * ridge_ratio * inv_denom
    b_step = (2.0 * inv_denom / b_fro)[:, None]
    b_gh_col = b_gh[:, None]

    b_x_prev = tl.zeros([BT, BK], dtype=tl.float32)
    b_x = b_step * b_q.to(tl.float32)
    w = 2.0

    for _ in range(NUM_ITER):
        w = 1.0 / (1.0 - rho_sq * w)
        b_sw = b_step * w
        b_x_bf = b_x.to(b_k.dtype)
        b_xh = tl.dot(_as_lhs(b_x_bf), b_h) * b_gh_col
        b_s = tl.dot(_as_lhs(b_x_bf), tl.trans(b_k))
        b_sm = (b_s * b_m).to(b_k.dtype)
        b_hx = tl.dot(_as_lhs(b_sm), b_k) + b_xh
        b_x_prev = (w * one_minus_clamb) * b_x - (w - 1.0) * b_x_prev + b_sw * b_q.to(tl.float32)
        b_hx = b_x_prev - b_sw * b_hx
        b_x_prev = b_x
        b_x = b_hx

    if USE_ALPHA:
        b_alpha = tl.load(alpha + (bos * H + i_h) + o_t * H, mask=m_t, other=0.0).to(tl.float32)
        b_qmix = b_q.to(tl.float32) + b_alpha[:, None] * (b_x - b_q.to(tl.float32))
    else:
        b_qmix = b_x
    tl.store(q_mix_out + o_t[:, None] * (H * K) + o_k[None, :], b_qmix.to(q_mix_out.dtype.element_ty), mask=m_tk)


@input_guard
def _ascend_chunk_gka_infer_fwd(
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
    cu_seqlens_cpu: torch.LongTensor | None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    B, T, H, K = q.shape
    chunk_size = 64
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        if cu_seqlens is not None
        else None
    )
    NT = triton.cdiv(T, chunk_size) if cu_seqlens is None else len(chunk_indices)
    BK = max(triton.next_power_of_2(K), 16)
    BS = min(BK, 64)

    gk_cs = (
        chunk_local_cumsum(gk, chunk_size=chunk_size, scale=RCP_LN2, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
        if gk is not None
        else None
    )
    if g is gk:
        g_cs = gk_cs
    elif g is not None:
        g_cs = chunk_local_cumsum(g, chunk_size=chunk_size, scale=RCP_LN2, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    else:
        g_cs = None

    h_kk_chunks, h_kk_final = gka_chunk_fwd_h(
        k=k, v=k, g=gk_cs, h0=h_kk0, output_final_state=output_final_state, cu_seqlens=cu_seqlens, chunk_size=chunk_size
    )
    fro = q.new_empty(B, T, H, dtype=torch.float)
    q_mix = torch.empty_like(q)
    grid = (NT, B * H)
    ascend_gka_fro_kernel[grid](
        k=k,
        h=h_kk_chunks,
        gk=gk_cs,
        fro=fro,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        BT=chunk_size,
        BK=BK,
        BS=BS,
    )
    ascend_gka_solve_fwd_kernel[grid](
        q=q,
        k=k,
        h=h_kk_chunks,
        gk=gk_cs,
        fro=fro,
        alpha=alpha,
        q_mix_out=q_mix,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        ridge_ratio=ridge_ratio,
        T=T,
        H=H,
        K=K,
        BT=chunk_size,
        BK=BK,
        NUM_ITER=num_iter,
    )
    h_kv_chunks, h_kv_final = gka_chunk_fwd_h(
        k=k, v=v, g=g_cs, h0=h_kv0, output_final_state=output_final_state, cu_seqlens=cu_seqlens, chunk_size=chunk_size
    )
    o = gka_chunk_fwd_o(
        q=q_mix, k=k, v=v, h=h_kv_chunks, g=g_cs, scale=scale, cu_seqlens=cu_seqlens, chunk_size=chunk_size, chunk_indices=chunk_indices
    )
    final_state = (h_kk_final, h_kv_final) if output_final_state else None
    return o.to(q.dtype), final_state


@torch.compiler.disable
def chunk_gka(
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
    cu_seqlens_cpu: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Ascend 910B UB-safe chunked GKA."""
    h_kk0, h_kv0, scale = check_gka_inputs(q, k, v, g, gk, alpha, scale, num_iter, initial_state, cu_seqlens)
    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, g, gk, alpha, h_kk0, h_kv0)
    )
    if needs_grad:
        return generic_chunk_gka(
            q=q, k=k, v=v, g=g, gk=gk, alpha=alpha, scale=scale, ridge_ratio=ridge_ratio,
            num_iter=num_iter, initial_state=initial_state, output_final_state=output_final_state,
            cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu,
        )
    return _ascend_chunk_gka_infer_fwd(
        q=q, k=k, v=v, g=g, gk=gk, alpha=alpha, scale=scale, ridge_ratio=ridge_ratio,
        num_iter=num_iter, h_kk0=h_kk0, h_kv0=h_kv0, output_final_state=output_final_state,
        cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu,
    )
