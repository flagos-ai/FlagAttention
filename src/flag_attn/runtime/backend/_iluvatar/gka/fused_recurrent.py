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

"""Single-kernel fused recurrent GKA decode for Iluvatar BI-V150."""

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
def iluvatar_fused_solve_qmix_decode_kernel(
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
    NUM_ITER: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_ALPHA: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_nh = tl.program_id(0).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_n * T

    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_kk = m_k[:, None] & m_k[None, :]

    b_h = tl.zeros([BK, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        b_h = tl.load(h0 + i_nh * (K * K) + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0).to(tl.float32)

    inv_denom = 1.0 / (2.0 * ridge_ratio + 1.0)
    rho_sq = (0.5 * inv_denom) * (0.5 * inv_denom)

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_out = q_mix_out + (bos * H + i_h) * K + o_k
    if USE_GK:
        p_gk = gk + bos * H + i_h
    if USE_ALPHA:
        p_alpha = alpha + bos * H + i_h

    for _ in range(0, T):
        b_q = tl.load(p_q, mask=m_k, other=0.0).to(tl.float32)
        b_k = tl.load(p_k, mask=m_k, other=0.0).to(tl.float32)
        if USE_GK:
            b_h = b_h * exp(tl.load(p_gk).to(tl.float32))
        b_h += b_k[:, None] * b_k[None, :]

        b_fro = tl.sqrt(tl.sum(b_h * b_h))
        b_lamb = ridge_ratio * b_fro
        b_step = 2.0 * inv_denom / b_fro
        b_x_prev = tl.zeros([BK], dtype=tl.float32)
        b_x = b_step * b_q
        w = 2.0
        for _ in range(NUM_ITER):
            w = 1.0 / (1.0 - rho_sq * w)
            b_r = tl.sum(b_h * b_x[:, None], axis=0) + b_lamb * b_x - b_q
            b_d = (b_step * w) * b_r + (w - 1.0) * b_x_prev
            b_x_prev = b_x
            b_x = w * b_x - b_d

        if USE_ALPHA:
            b_alpha = tl.load(p_alpha).to(tl.float32)
            b_qmix = b_q + b_alpha * (b_x - b_q)
        else:
            b_qmix = b_x
        tl.store(p_out, b_qmix.to(q_mix_out.dtype.element_ty), mask=m_k)

        p_q += H * K
        p_k += H * K
        p_out += H * K
        if USE_GK:
            p_gk += H
        if USE_ALPHA:
            p_alpha += H

    if STORE_FINAL_STATE:
        tl.store(ht + i_nh * (K * K) + o_k[:, None] * K + o_k[None, :], b_h.to(ht.dtype.element_ty), mask=m_kk)


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_ALPHA": lambda args: args["alpha"] is not None,
        "USE_INIT_KK": lambda args: args["h_kk0"] is not None,
        "USE_INIT_KV": lambda args: args["h_kv0"] is not None,
        "STORE_FINAL": lambda args: args["h_kkt"] is not None,
        "HAS_H_KVT": lambda args: args["h_kvt"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def iluvatar_fused_decode_gka_kernel(
    q,
    k,
    v,
    g,
    gk,
    alpha,
    o,
    h_kk0,
    h_kv0,
    h_kkt,
    h_kvt,
    cu_seqlens,
    scale,
    ridge_ratio,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_ITER: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_ALPHA: tl.constexpr,
    USE_INIT_KK: tl.constexpr,
    USE_INIT_KV: tl.constexpr,
    STORE_FINAL: tl.constexpr,
    HAS_H_KVT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_nh = tl.program_id(0).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_n * T

    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_kk = m_k[:, None] & m_k[None, :]

    b_h = tl.zeros([BK, BK], dtype=tl.float32)
    if USE_INIT_KK:
        b_h = tl.load(
            h_kk0 + i_nh * (K * K) + o_k[:, None] * K + o_k[None, :],
            mask=m_kk,
            other=0.0,
        ).to(tl.float32)

    inv_denom = 1.0 / (2.0 * ridge_ratio + 1.0)
    rho_sq = (0.5 * inv_denom) * (0.5 * inv_denom)

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * H + i_h) * V
    p_o = o + (bos * H + i_h) * V
    if USE_GK:
        p_gk = gk + bos * H + i_h
    if USE_G:
        p_g = g + bos * H + i_h
    if USE_ALPHA:
        p_alpha = alpha + bos * H + i_h

    for t in range(0, T):
        b_q = tl.load(p_q, mask=m_k, other=0.0).to(tl.float32)
        b_k = tl.load(p_k, mask=m_k, other=0.0).to(tl.float32)
        if USE_GK:
            b_h = b_h * exp(tl.load(p_gk).to(tl.float32))
        b_h += b_k[:, None] * b_k[None, :]

        b_fro = tl.sqrt(tl.sum(b_h * b_h))
        b_lamb = ridge_ratio * b_fro
        b_step = 2.0 * inv_denom / b_fro

        b_x_prev = tl.zeros([BK], dtype=tl.float32)
        b_x = b_step * b_q
        w = 2.0
        for _ in range(NUM_ITER):
            w = 1.0 / (1.0 - rho_sq * w)
            b_r = tl.sum(b_h * b_x[:, None], axis=0) + b_lamb * b_x - b_q
            b_d = (b_step * w) * b_r + (w - 1.0) * b_x_prev
            b_x_prev = b_x
            b_x = w * b_x - b_d

        if USE_ALPHA:
            b_alpha = tl.load(p_alpha).to(tl.float32)
            b_qmix = b_q + b_alpha * (b_x - b_q)
        else:
            b_qmix = b_x
        b_qmix = b_qmix * scale
        b_g_exp = exp(tl.load(p_g).to(tl.float32)) if USE_G else 1.0

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            m_kv = m_k[:, None] & m_v[None, :]
            b_v = tl.load(p_v + o_v, mask=m_v, other=0.0).to(tl.float32)
            if t == 0:
                if USE_INIT_KV:
                    b_u = tl.load(
                        h_kv0 + i_nh * (K * V) + o_k[:, None] * V + o_v[None, :],
                        mask=m_kv,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    b_u = tl.zeros([BK, BV], dtype=tl.float32)
            else:
                if HAS_H_KVT:
                    b_u = tl.load(
                        h_kvt + i_nh * (K * V) + o_k[:, None] * V + o_v[None, :],
                        mask=m_kv,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    b_u = tl.zeros([BK, BV], dtype=tl.float32)
            if USE_G:
                b_u = b_u * b_g_exp
            b_u += b_k[:, None] * b_v[None, :]
            b_o = tl.sum(b_u * b_qmix[:, None], axis=0)
            tl.store(p_o + o_v, b_o.to(o.dtype.element_ty), mask=m_v)
            if HAS_H_KVT:
                tl.store(
                    h_kvt + i_nh * (K * V) + o_k[:, None] * V + o_v[None, :],
                    b_u.to(h_kvt.dtype.element_ty),
                    mask=m_kv,
                )

        p_q += H * K
        p_k += H * K
        p_v += H * V
        p_o += H * V
        if USE_GK:
            p_gk += H
        if USE_G:
            p_g += H
        if USE_ALPHA:
            p_alpha += H

    if STORE_FINAL:
        tl.store(
            h_kkt + i_nh * (K * K) + o_k[:, None] * K + o_k[None, :],
            b_h.to(h_kkt.dtype.element_ty),
            mask=m_kk,
        )


@input_guard
def _iluvatar_fused_recurrent_gka_fwd(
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
    V = v.shape[-1]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK = max(triton.next_power_of_2(K), 16)

    # For small batch/head counts, single-kernel fusion eliminates launch overhead.
    # For large batch/head counts on BI-V150, separating the KV readout maximizes CU occupancy
    # while keeping alpha mixing fused inside the Chebyshev solver.
    if N * H <= 128:
        BV = min(max(triton.next_power_of_2(V), 16), 32 if BK <= 64 else 64)
        num_warps = 2 if BK <= 64 else 4

        o = torch.empty_like(v)
        need_kv_buf = output_final_state or (T > 1) or (cu_seqlens is not None)
        h_kk = q.new_empty(N, H, K, K, dtype=torch.float) if output_final_state else None
        h_kv = q.new_empty(N, H, K, V, dtype=torch.float) if need_kv_buf else None

        iluvatar_fused_decode_gka_kernel[(N * H,)](
            q=q,
            k=k,
            v=v,
            g=g,
            gk=gk,
            alpha=alpha,
            o=o,
            h_kk0=h_kk0,
            h_kv0=h_kv0,
            h_kkt=h_kk,
            h_kvt=h_kv,
            cu_seqlens=cu_seqlens,
            scale=scale,
            ridge_ratio=ridge_ratio,
            T=T,
            H=H,
            K=K,
            V=V,
            BK=BK,
            BV=BV,
            NUM_ITER=num_iter,
            num_warps=num_warps,
        )
        final_state = (h_kk, h_kv) if output_final_state else None
        return o, final_state

    q_mix = torch.empty_like(q)
    h_kk = q.new_empty(N, H, K, K, dtype=torch.float) if output_final_state else None
    iluvatar_fused_solve_qmix_decode_kernel[(N * H,)](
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
        NUM_ITER=num_iter,
        num_warps=1 if BK <= 64 else 4,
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
    """Single-kernel fused recurrent GKA for Iluvatar BI-V150."""
    h_kk0, h_kv0, scale = check_gka_inputs(q, k, v, g, gk, alpha, scale, num_iter, initial_state, cu_seqlens)
    return _iluvatar_fused_recurrent_gka_fwd(
        q=q, k=k, v=v, g=g, gk=gk, alpha=alpha, scale=scale, ridge_ratio=ridge_ratio,
        num_iter=num_iter, h_kk0=h_kk0, h_kv0=h_kv0, output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
