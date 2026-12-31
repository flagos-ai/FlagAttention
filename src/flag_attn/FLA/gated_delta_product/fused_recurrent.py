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

"""Fused recurrent decode kernel for Gated DeltaProduct."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .ops import check_gated_delta_product_inputs


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "USE_QK_L2NORM": lambda args: args["use_qk_l2norm"],
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def fused_recurrent_gdp_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    h0,
    ht,
    cu_seqlens,
    scale,
    T,
    num_householder: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    use_qk_l2norm: tl.constexpr,
    USE_G: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Single-kernel recurrent Gated DeltaProduct decode/inference forward pass.

    Holds the ``[BK, BV]`` state slice in registers across all ``T`` tokens and
    ``num_householder`` Householder reflections per token.
    """
    pid = tl.program_id(0).to(tl.int64)
    n_v = tl.cdiv(V, BV)
    i_v = pid % n_v
    i_nh = pid // n_v
    i_n = i_nh // H
    i_h = i_nh % H

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_n * T

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_h = m_k[:, None] & m_v[None, :]

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        h0_ptr = h0 + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        b_h = tl.load(h0_ptr, mask=m_h, other=0.0).to(tl.float32)

    q_base = q + (bos * H + i_h) * K
    k_base = k + (bos * num_householder * H + i_h) * K
    v_base = v + (bos * num_householder * H + i_h) * V
    beta_base = beta + bos * num_householder * H + i_h
    o_base = o + (bos * H + i_h) * V
    if USE_G:
        g_base = g + bos * H + i_h

    stride_qk = H * K
    stride_ov = H * V
    stride_k_dp = H * K
    stride_v_dp = H * V

    for t in range(T):
        t64 = t.to(tl.int64)
        if USE_G:
            b_g = tl.load(g_base + t64 * H).to(tl.float32)
            b_h = b_h * tl.exp(b_g)

        for j in range(num_householder):
            step = t64 * num_householder + j
            b_k = tl.load(k_base + step * stride_k_dp + o_k, mask=m_k, other=0.0).to(tl.float32)
            if USE_QK_L2NORM:
                b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, axis=0) + 1e-6)
            b_v = tl.load(v_base + step * stride_v_dp + o_v, mask=m_v, other=0.0).to(tl.float32)
            b_beta = tl.load(beta_base + step * H).to(tl.float32)
            b_pred = tl.sum(b_h * b_k[:, None], axis=0)
            b_delta = (b_v - b_pred) * b_beta
            b_h = b_h + b_k[:, None] * b_delta[None, :]

        b_q = tl.load(q_base + t64 * stride_qk + o_k, mask=m_k, other=0.0).to(tl.float32)
        if USE_QK_L2NORM:
            b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q, axis=0) + 1e-6)
        b_q = b_q * scale
        b_o = tl.sum(b_h * b_q[:, None], axis=0)
        tl.store(o_base + t64 * stride_ov + o_v, b_o.to(o.dtype.element_ty), mask=m_v)

    if STORE_FINAL_STATE:
        ht_ptr = ht + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(ht_ptr, b_h.to(ht.dtype.element_ty), mask=m_h)


def fused_recurrent_gated_delta_product(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    num_householder: int,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    inplace_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused recurrent Gated DeltaProduct decode/inference kernel.

    Matches the exact mathematical semantics of :func:`chunk_gated_delta_product`
    with state kept in registers across all Householder updates per token.
    """
    B, T, H, K, V, N = check_gated_delta_product_inputs(
        q,
        k,
        v,
        g,
        beta,
        num_householder=num_householder,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        allow_fp32=True,
    )
    if scale is None:
        scale = K**-0.5

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    g_c = g.contiguous() if g is not None else None
    beta_c = beta.contiguous()
    h0_c = initial_state.contiguous() if initial_state is not None else None

    o = torch.empty(B, T, H, V, dtype=q.dtype, device=q.device)
    if output_final_state:
        if inplace_final_state and initial_state is not None:
            if not initial_state.is_contiguous():
                raise ValueError("inplace_final_state=True requires initial_state to be contiguous.")
            ht = initial_state
        else:
            ht = torch.empty(N, H, K, V, dtype=torch.float32, device=q.device)
    else:
        ht = None

    if T == 0:
        if ht is not None and ht is not initial_state:
            if h0_c is not None:
                ht.copy_(h0_c.to(ht.dtype))
            else:
                ht.zero_()
        return o, ht

    BK = max(16, triton.next_power_of_2(K))
    if BK >= 256:
        BV = 16
    elif BK >= 128:
        BV = min(32, max(16, triton.next_power_of_2(V)))
    else:
        BV = min(64, max(16, triton.next_power_of_2(V)))
    grid = (triton.cdiv(V, BV) * N * H,)
    fused_recurrent_gdp_fwd_kernel[grid](
        q=q_c,
        k=k_c,
        v=v_c,
        g=g_c,
        beta=beta_c,
        o=o,
        h0=h0_c,
        ht=ht,
        cu_seqlens=cu_seqlens,
        scale=float(scale),
        T=T,
        num_householder=num_householder,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        num_warps=2 if BV <= 32 else 4,
        num_stages=2,
    )
    return o, ht
