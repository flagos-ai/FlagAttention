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

"""Ascend 910B UB-safe one-step MesaNet CG decoding kernel."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.mesa_net.decoding_one_step import check_mesa_net_decode_inputs
from flag_attn.FLA.utils import exp
from flag_attn.utils import input_guard


@triton.jit
def _ascend_mesa_decoding_small_kernel(
    q,
    k,
    v,
    g,
    o,
    lamb,
    beta,
    prev_h_kk,
    prev_h_kv,
    curr_h_kk,
    curr_h_kv,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    MAX_CG_STEP: tl.constexpr,
):
    i_nh = tl.program_id(0).to(tl.int64)
    i_h = i_nh % H
    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    mask_kk = mask_k[:, None] & mask_k[None, :]

    b_g = exp(tl.load(g + i_nh).to(tl.float32))
    b_beta = tl.load(beta + i_nh).to(tl.float32)
    b_k = tl.load(k + i_nh * K + o_k, mask=mask_k, other=0.0).to(tl.float32)
    b_q = tl.load(q + i_nh * K + o_k, mask=mask_k, other=0.0).to(tl.float32)
    b_lamb = tl.load(lamb + i_h * K + o_k, mask=mask_k, other=0.0).to(tl.float32)

    p_hkk_prev = prev_h_kk + i_nh * (K * K) + o_k[:, None] * K + o_k[None, :]
    b_h_kk = tl.load(p_hkk_prev, mask=mask_kk, other=0.0).to(tl.float32)
    b_h_kk = b_h_kk * b_g + (b_k * b_beta)[:, None] * b_k[None, :]
    p_hkk_curr = curr_h_kk + i_nh * (K * K) + o_k[:, None] * K + o_k[None, :]
    tl.store(p_hkk_curr, b_h_kk.to(p_hkk_curr.dtype.element_ty), mask=mask_kk)

    diag_mask = (o_k[:, None] == o_k[None, :]) & mask_kk
    b_h_kk_diag = tl.sum(tl.where(diag_mask, b_h_kk, 0.0), axis=1)

    b_x = b_q / (b_h_kk_diag + b_lamb + 1e-5)
    b_Hx = tl.sum(b_h_kk * b_x[:, None], axis=0)
    b_r = b_q - b_Hx - b_lamb * b_x
    b_p = tl.zeros([BK], dtype=tl.float32) + b_r
    delta_old = tl.sum(b_r * b_r)

    for _ in range(MAX_CG_STEP):
        b_Ap = tl.sum(b_h_kk * b_p[:, None], axis=0) + b_lamb * b_p
        pAp = tl.sum(b_p * b_Ap)
        alpha = delta_old / (pAp + 1e-5)
        b_x = b_x + alpha * b_p
        b_r = b_r - alpha * b_Ap
        delta_new = tl.sum(b_r * b_r)
        beta_cg = delta_new / (delta_old + 1e-5)
        b_p = b_r + beta_cg * b_p
        delta_old = delta_new

    b_k_beta = b_k * b_beta
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        mask_v = o_v < V
        mask_kv = mask_k[:, None] & mask_v[None, :]
        b_v = tl.load(v + i_nh * V + o_v, mask=mask_v, other=0.0).to(tl.float32)
        p_hkv_prev = prev_h_kv + i_nh * (K * V) + o_k[:, None] * V + o_v[None, :]
        b_h_kv = tl.load(p_hkv_prev, mask=mask_kv, other=0.0).to(tl.float32)
        b_h_kv = b_h_kv * b_g + b_k_beta[:, None] * b_v[None, :]
        p_hkv_curr = curr_h_kv + i_nh * (K * V) + o_k[:, None] * V + o_v[None, :]
        tl.store(p_hkv_curr, b_h_kv.to(p_hkv_curr.dtype.element_ty), mask=mask_kv)
        b_o = tl.sum(b_h_kv * b_x[:, None], axis=0)
        tl.store(o + i_nh * V + o_v, b_o.to(o.dtype.element_ty), mask=mask_v)


@triton.jit
def _ascend_mesa_decoding_paneled_kernel(
    q,
    k,
    v,
    g,
    o,
    lamb,
    beta,
    prev_h_kk,
    prev_h_kv,
    curr_h_kk,
    curr_h_kv,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BS: tl.constexpr,
    BV: tl.constexpr,
    MAX_CG_STEP: tl.constexpr,
):
    """4-panel UB-safe CG decoder for K up to 128 on Ascend 910B."""
    i_nh = tl.program_id(0).to(tl.int64)
    i_h = i_nh % H
    cols = tl.arange(0, BK)
    m_k = cols < K

    b_g = exp(tl.load(g + i_nh).to(tl.float32))
    b_beta = tl.load(beta + i_nh).to(tl.float32)
    b_k = tl.load(k + i_nh * K + cols, mask=m_k, other=0.0).to(tl.float32)
    b_q = tl.load(q + i_nh * K + cols, mask=m_k, other=0.0).to(tl.float32)
    b_lamb = tl.load(lamb + i_h * K + cols, mask=m_k, other=0.0).to(tl.float32)

    r0 = 0 * BS + tl.arange(0, BS)
    r1 = 1 * BS + tl.arange(0, BS)
    r2 = 2 * BS + tl.arange(0, BS)
    r3 = 3 * BS + tl.arange(0, BS)

    hkk_in = prev_h_kk + i_nh * (K * K)
    hkk_out = curr_h_kk + i_nh * (K * K)
    b_k_beta = b_k * b_beta
    k0 = tl.load(k + i_nh * K + r0, mask=r0 < K, other=0.0).to(tl.float32) * b_beta
    k1 = tl.load(k + i_nh * K + r1, mask=r1 < K, other=0.0).to(tl.float32) * b_beta
    k2 = tl.load(k + i_nh * K + r2, mask=r2 < K, other=0.0).to(tl.float32) * b_beta
    k3 = tl.load(k + i_nh * K + r3, mask=r3 < K, other=0.0).to(tl.float32) * b_beta

    b0 = tl.load(hkk_in + r0[:, None] * K + cols[None, :], mask=(r0[:, None] < K) & m_k[None, :], other=0.0).to(tl.float32)
    b0 = b0 * b_g + k0[:, None] * b_k[None, :]
    tl.store(hkk_out + r0[:, None] * K + cols[None, :], b0.to(hkk_out.dtype.element_ty), mask=(r0[:, None] < K) & m_k[None, :])

    b1 = tl.load(hkk_in + r1[:, None] * K + cols[None, :], mask=(r1[:, None] < K) & m_k[None, :], other=0.0).to(tl.float32)
    b1 = b1 * b_g + k1[:, None] * b_k[None, :]
    tl.store(hkk_out + r1[:, None] * K + cols[None, :], b1.to(hkk_out.dtype.element_ty), mask=(r1[:, None] < K) & m_k[None, :])

    b2 = tl.load(hkk_in + r2[:, None] * K + cols[None, :], mask=(r2[:, None] < K) & m_k[None, :], other=0.0).to(tl.float32)
    b2 = b2 * b_g + k2[:, None] * b_k[None, :]
    tl.store(hkk_out + r2[:, None] * K + cols[None, :], b2.to(hkk_out.dtype.element_ty), mask=(r2[:, None] < K) & m_k[None, :])

    b3 = tl.load(hkk_in + r3[:, None] * K + cols[None, :], mask=(r3[:, None] < K) & m_k[None, :], other=0.0).to(tl.float32)
    b3 = b3 * b_g + k3[:, None] * b_k[None, :]
    tl.store(hkk_out + r3[:, None] * K + cols[None, :], b3.to(hkk_out.dtype.element_ty), mask=(r3[:, None] < K) & m_k[None, :])

    b_h_kk_diag = (
        tl.sum(tl.where((r0[:, None] == cols[None, :]) & (r0[:, None] < K), b0, 0.0), axis=0)
        + tl.sum(tl.where((r1[:, None] == cols[None, :]) & (r1[:, None] < K), b1, 0.0), axis=0)
        + tl.sum(tl.where((r2[:, None] == cols[None, :]) & (r2[:, None] < K), b2, 0.0), axis=0)
        + tl.sum(tl.where((r3[:, None] == cols[None, :]) & (r3[:, None] < K), b3, 0.0), axis=0)
    )

    b_x = tl.where(m_k, b_q / (b_h_kk_diag + b_lamb + 1e-5), 0.0)
    x0 = tl.gather(b_x, r0, axis=0)
    x1 = tl.gather(b_x, r1, axis=0)
    x2 = tl.gather(b_x, r2, axis=0)
    x3 = tl.gather(b_x, r3, axis=0)
    b_Hx = (
        tl.sum(b0 * x0[:, None], axis=0)
        + tl.sum(b1 * x1[:, None], axis=0)
        + tl.sum(b2 * x2[:, None], axis=0)
        + tl.sum(b3 * x3[:, None], axis=0)
    )
    b_r = tl.where(m_k, b_q - b_Hx - b_lamb * b_x, 0.0)
    b_p = tl.zeros([BK], dtype=tl.float32) + b_r
    delta_old = tl.sum(b_r * b_r)

    for _ in range(MAX_CG_STEP):
        p0 = tl.gather(b_p, r0, axis=0)
        p1 = tl.gather(b_p, r1, axis=0)
        p2 = tl.gather(b_p, r2, axis=0)
        p3 = tl.gather(b_p, r3, axis=0)
        b_Hp = (
            tl.sum(b0 * p0[:, None], axis=0)
            + tl.sum(b1 * p1[:, None], axis=0)
            + tl.sum(b2 * p2[:, None], axis=0)
            + tl.sum(b3 * p3[:, None], axis=0)
        )
        b_Ap = tl.where(m_k, b_Hp + b_lamb * b_p, 0.0)
        pAp = tl.sum(b_p * b_Ap)
        alpha = delta_old / (pAp + 1e-5)
        b_x = tl.where(m_k, b_x + alpha * b_p, 0.0)
        b_r = tl.where(m_k, b_r - alpha * b_Ap, 0.0)
        delta_new = tl.sum(b_r * b_r)
        beta_cg = delta_new / (delta_old + 1e-5)
        b_p = tl.where(m_k, b_r + beta_cg * b_p, 0.0)
        delta_old = delta_new

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        mask_v = o_v < V
        mask_kv = m_k[:, None] & mask_v[None, :]
        b_v = tl.load(v + i_nh * V + o_v, mask=mask_v, other=0.0).to(tl.float32)
        p_hkv_prev = prev_h_kv + i_nh * (K * V) + cols[:, None] * V + o_v[None, :]
        b_h_kv = tl.load(p_hkv_prev, mask=mask_kv, other=0.0).to(tl.float32)
        b_h_kv = b_h_kv * b_g + b_k_beta[:, None] * b_v[None, :]
        p_hkv_curr = curr_h_kv + i_nh * (K * V) + cols[:, None] * V + o_v[None, :]
        tl.store(p_hkv_curr, b_h_kv.to(p_hkv_curr.dtype.element_ty), mask=mask_kv)
        b_o = tl.sum(b_h_kv * b_x[:, None], axis=0)
        tl.store(o + i_nh * V + o_v, b_o.to(o.dtype.element_ty), mask=mask_v)


@input_guard
def mesa_net_decoding_one_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    lamb: torch.Tensor,
    beta: torch.Tensor,
    prev_h_kk: torch.Tensor,
    prev_h_kv: torch.Tensor,
    max_CG_iteration: int = 30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ascend 910B UB-safe one-step MesaNet CG decoding."""
    check_mesa_net_decode_inputs(q, k, v, g, lamb, beta, prev_h_kk, prev_h_kv, max_CG_iteration)
    B, H, K, V = *q.shape, v.shape[-1]

    o = torch.empty((B, H, V), dtype=q.dtype, device=q.device)
    curr_h_kk = torch.empty_like(prev_h_kk)
    curr_h_kv = torch.empty_like(prev_h_kv)

    BK = max(triton.next_power_of_2(K), 16)
    BV = min(max(triton.next_power_of_2(V), 16), 32)
    grid = (B * H,)

    if BK <= 64:
        _ascend_mesa_decoding_small_kernel[grid](
            q=q,
            k=k,
            v=v,
            g=g,
            o=o,
            lamb=lamb,
            beta=beta,
            prev_h_kk=prev_h_kk,
            prev_h_kv=prev_h_kv,
            curr_h_kk=curr_h_kk,
            curr_h_kv=curr_h_kv,
            H=H,
            K=K,
            V=V,
            BK=BK,
            BV=BV,
            MAX_CG_STEP=max_CG_iteration,
            num_warps=4,
            num_stages=1,
        )
    else:
        BS = max(BK // 4, 4)
        _ascend_mesa_decoding_paneled_kernel[grid](
            q=q,
            k=k,
            v=v,
            g=g,
            o=o,
            lamb=lamb,
            beta=beta,
            prev_h_kk=prev_h_kk,
            prev_h_kv=prev_h_kv,
            curr_h_kk=curr_h_kk,
            curr_h_kv=curr_h_kv,
            H=H,
            K=K,
            V=V,
            BK=BK,
            BS=BS,
            BV=BV,
            MAX_CG_STEP=max_CG_iteration,
            num_warps=4,
            num_stages=1,
        )
    return o, curr_h_kk, curr_h_kv
