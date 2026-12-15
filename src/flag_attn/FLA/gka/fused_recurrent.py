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

"""Portable pure-Triton recurrent inference/decode implementation of GKA."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.utils import exp
from flag_attn.utils import input_guard

from .chunk import check_gka_inputs
from .simple_gla import fused_recurrent_simple_gla_fwd


@triton.heuristics(
    {
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def fused_recurrent_gka_solve_fwd_kernel(
    q,
    k,
    gk,
    x,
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
    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_x = x + (bos * H + i_h) * K + o_k
    if USE_GK:
        p_gk = gk + bos * H + i_h

    b_h = tl.zeros([BK, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        b_h += tl.load(h0 + i_nh * (K * K) + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0).to(tl.float32)

    for _ in range(0, T):
        b_q = tl.load(p_q, mask=m_k, other=0.0).to(tl.float32)
        b_k = tl.load(p_k, mask=m_k, other=0.0).to(tl.float32)
        if USE_GK:
            b_h = b_h * exp(tl.load(p_gk).to(tl.float32))
        b_h += b_k[:, None] * b_k[None, :]

        b_fro = tl.sqrt(tl.sum(b_h * b_h))
        b_lamb = ridge_ratio * b_fro
        b_step = 2.0 / (2.0 * b_lamb + b_fro)
        b_rho = b_fro / (2.0 * b_lamb + b_fro) / 2.0
        b_rho = b_rho * b_rho
        b_x_prev = tl.zeros([BK], dtype=tl.float32)
        b_x = b_step * b_q
        b_w = 2.0
        for _ in range(NUM_ITER):
            b_w = 1.0 / (1.0 - b_rho * b_w)
            b_r = tl.sum(b_h * b_x[:, None], axis=0) + b_lamb * b_x - b_q
            b_d = b_step * b_w * b_r + (b_w - 1.0) * b_x_prev
            b_x_prev = b_x
            b_x = b_w * b_x - b_d
        tl.store(p_x, b_x.to(p_x.dtype.element_ty), mask=m_k)

        p_q += H * K
        p_k += H * K
        p_x += H * K
        if USE_GK:
            p_gk += H

    if STORE_FINAL_STATE:
        tl.store(ht + i_nh * (K * K) + o_k[:, None] * K + o_k[None, :], b_h.to(ht.dtype.element_ty), mask=m_kk)


class FusedRecurrentGKAFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    def forward(
        ctx,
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
    ):
        B, T, H, K = q.shape
        N = B if cu_seqlens is None else len(cu_seqlens) - 1
        x = torch.empty_like(q)
        h_kk = q.new_empty(N, H, K, K, dtype=torch.float) if output_final_state else None
        BK = max(triton.next_power_of_2(K), 16)
        fused_recurrent_gka_solve_fwd_kernel[(N * H,)](
            q=q,
            k=k,
            gk=gk,
            x=x,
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
        q_mix = x if alpha is None else (q + alpha[..., None] * (x - q)).to(q.dtype)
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
        return o, h_kk, h_kv

    @staticmethod
    def backward(ctx, do, dht_kk, dht_kv):
        raise NotImplementedError("`fused_recurrent_gka` is inference-only; use `chunk_gka` for training.")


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
    """Token-by-token Gated KalmaNet (GKA) for inference and decoding."""
    h_kk0, h_kv0, scale = check_gka_inputs(q, k, v, g, gk, alpha, scale, num_iter, initial_state, cu_seqlens)
    o, h_kk, h_kv = FusedRecurrentGKAFunction.apply(
        q,
        k,
        v,
        g,
        gk,
        alpha,
        scale,
        ridge_ratio,
        num_iter,
        h_kk0,
        h_kv0,
        output_final_state,
        cu_seqlens,
    )
    final_state = (h_kk, h_kv) if output_final_state else None
    return o, final_state
