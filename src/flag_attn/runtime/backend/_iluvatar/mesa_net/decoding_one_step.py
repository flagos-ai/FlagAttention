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

"""Iluvatar BI-V150 CoreX 2-kernel 4-panel CG decoding for MesaNet."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.mesa_net.decoding_one_step import check_mesa_net_decode_inputs
from flag_attn.FLA.utils import exp
from flag_attn.utils import input_guard


@triton.jit
def _iluvatar_mesa_decode_cg_small_kernel(
    q,
    k,
    g,
    lamb,
    beta,
    prev_h_kk,
    curr_h_kk,
    q_star,
    H: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    MAX_CG_STEP: tl.constexpr,
):
    """Fallback single-tile CG solver for small head dims (BK < 64)."""
    i_nh = tl.program_id(0).to(tl.int64)
    i_h = i_nh % H
    o_k = tl.arange(0, BK)
    mk = o_k < K
    mkk = mk[:, None] & mk[None, :]

    b_g = exp(tl.load(g + i_nh).to(tl.float32))
    b_beta = tl.load(beta + i_nh).to(tl.float32)
    b_k = tl.load(k + i_nh * K + o_k, mask=mk, other=0.0).to(tl.float32)
    b_q = tl.load(q + i_nh * K + o_k, mask=mk, other=0.0).to(tl.float32)
    b_lamb = tl.load(lamb + i_h * K + o_k, mask=mk, other=0.0).to(tl.float32)

    b_h_kk = tl.load(
        prev_h_kk + i_nh * (K * K) + o_k[:, None] * K + o_k[None, :],
        mask=mkk,
        other=0.0,
    ).to(tl.float32)
    b_h_kk = b_h_kk * b_g + (b_k * b_beta)[:, None] * b_k[None, :]
    tl.store(
        curr_h_kk + i_nh * (K * K) + o_k[:, None] * K + o_k[None, :],
        b_h_kk.to(curr_h_kk.dtype.element_ty),
        mask=mkk,
    )

    diag_mask = (o_k[:, None] == o_k[None, :]) & mkk
    b_diag = tl.sum(tl.where(diag_mask, b_h_kk, 0.0), axis=1)
    b_x = tl.where(mk, b_q / (b_diag + b_lamb + 1e-5), 0.0)
    b_Hx = tl.sum(b_h_kk * b_x[:, None], axis=0)
    b_r = tl.where(mk, b_q - b_Hx - b_lamb * b_x, 0.0)
    b_p = b_r
    delta_old = tl.sum(b_r * b_r)

    for _ in range(MAX_CG_STEP):
        b_Ap = tl.where(mk, tl.sum(b_h_kk * b_p[:, None], axis=0) + b_lamb * b_p, 0.0)
        pAp = tl.sum(b_p * b_Ap)
        alpha = delta_old / (pAp + 1e-5)
        b_x = tl.where(mk, b_x + alpha * b_p, 0.0)
        b_r = tl.where(mk, b_r - alpha * b_Ap, 0.0)
        delta_new = tl.sum(b_r * b_r)
        beta_cg = delta_new / (delta_old + 1e-5)
        b_p = tl.where(mk, b_r + beta_cg * b_p, 0.0)
        delta_old = delta_new

    tl.store(q_star + i_nh * K + o_k, b_x, mask=mk)


@triton.jit
def _iluvatar_mesa_decode_cg_4panel_kernel(
    q,
    k,
    g,
    lamb,
    beta,
    prev_h_kk,
    curr_h_kk,
    q_star,
    H: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BS: tl.constexpr,
    MAX_CG_STEP: tl.constexpr,
):
    """4-panel VGPR-safe CG solver eliminating register spilling on BI-V150 CoreX."""
    i_nh = tl.program_id(0).to(tl.int64)
    i_h = i_nh % H
    cols = tl.arange(0, BK)
    mk = cols < K

    r0 = 0 * BS + tl.arange(0, BS)
    r1 = 1 * BS + tl.arange(0, BS)
    r2 = 2 * BS + tl.arange(0, BS)
    r3 = 3 * BS + tl.arange(0, BS)

    b_g = exp(tl.load(g + i_nh).to(tl.float32))
    b_beta = tl.load(beta + i_nh).to(tl.float32)
    b_k = tl.load(k + i_nh * K + cols, mask=mk, other=0.0).to(tl.float32)
    b_q = tl.load(q + i_nh * K + cols, mask=mk, other=0.0).to(tl.float32)
    b_lamb = tl.load(lamb + i_h * K + cols, mask=mk, other=0.0).to(tl.float32)

    hkk_in = prev_h_kk + i_nh * (K * K)
    hkk_out = curr_h_kk + i_nh * (K * K)
    k0 = tl.load(k + i_nh * K + r0, mask=r0 < K, other=0.0).to(tl.float32) * b_beta
    k1 = tl.load(k + i_nh * K + r1, mask=r1 < K, other=0.0).to(tl.float32) * b_beta
    k2 = tl.load(k + i_nh * K + r2, mask=r2 < K, other=0.0).to(tl.float32) * b_beta
    k3 = tl.load(k + i_nh * K + r3, mask=r3 < K, other=0.0).to(tl.float32) * b_beta

    m0 = (r0[:, None] < K) & mk[None, :]
    m1 = (r1[:, None] < K) & mk[None, :]
    m2 = (r2[:, None] < K) & mk[None, :]
    m3 = (r3[:, None] < K) & mk[None, :]

    b0 = tl.load(hkk_in + r0[:, None] * K + cols[None, :], mask=m0, other=0.0).to(tl.float32)
    b0 = b0 * b_g + k0[:, None] * b_k[None, :]
    tl.store(hkk_out + r0[:, None] * K + cols[None, :], b0.to(curr_h_kk.dtype.element_ty), mask=m0)

    b1 = tl.load(hkk_in + r1[:, None] * K + cols[None, :], mask=m1, other=0.0).to(tl.float32)
    b1 = b1 * b_g + k1[:, None] * b_k[None, :]
    tl.store(hkk_out + r1[:, None] * K + cols[None, :], b1.to(curr_h_kk.dtype.element_ty), mask=m1)

    b2 = tl.load(hkk_in + r2[:, None] * K + cols[None, :], mask=m2, other=0.0).to(tl.float32)
    b2 = b2 * b_g + k2[:, None] * b_k[None, :]
    tl.store(hkk_out + r2[:, None] * K + cols[None, :], b2.to(curr_h_kk.dtype.element_ty), mask=m2)

    b3 = tl.load(hkk_in + r3[:, None] * K + cols[None, :], mask=m3, other=0.0).to(tl.float32)
    b3 = b3 * b_g + k3[:, None] * b_k[None, :]
    tl.store(hkk_out + r3[:, None] * K + cols[None, :], b3.to(curr_h_kk.dtype.element_ty), mask=m3)

    b_diag = (
        tl.sum(tl.where((r0[:, None] == cols[None, :]) & m0, b0, 0.0), axis=0)
        + tl.sum(tl.where((r1[:, None] == cols[None, :]) & m1, b1, 0.0), axis=0)
        + tl.sum(tl.where((r2[:, None] == cols[None, :]) & m2, b2, 0.0), axis=0)
        + tl.sum(tl.where((r3[:, None] == cols[None, :]) & m3, b3, 0.0), axis=0)
    )
    b_x = tl.where(mk, b_q / (b_diag + b_lamb + 1e-5), 0.0)

    b_p0 = tl.sum(tl.where(cols[:, None] == r0[None, :], b_x[:, None], 0.0), axis=0)
    b_p1 = tl.sum(tl.where(cols[:, None] == r1[None, :], b_x[:, None], 0.0), axis=0)
    b_p2 = tl.sum(tl.where(cols[:, None] == r2[None, :], b_x[:, None], 0.0), axis=0)
    b_p3 = tl.sum(tl.where(cols[:, None] == r3[None, :], b_x[:, None], 0.0), axis=0)
    b_Hx = (
        tl.sum(b0 * b_p0[:, None], axis=0)
        + tl.sum(b1 * b_p1[:, None], axis=0)
        + tl.sum(b2 * b_p2[:, None], axis=0)
        + tl.sum(b3 * b_p3[:, None], axis=0)
    )
    b_r = tl.where(mk, b_q - b_Hx - b_lamb * b_x, 0.0)
    b_p = b_r
    delta_old = tl.sum(b_r * b_r)

    q_scratch = q_star + i_nh * K
    for _ in range(MAX_CG_STEP):
        tl.store(q_scratch + cols, b_p, mask=mk)
        tl.debug_barrier()
        p0 = tl.load(q_scratch + r0, mask=r0 < K, other=0.0)
        p1 = tl.load(q_scratch + r1, mask=r1 < K, other=0.0)
        p2 = tl.load(q_scratch + r2, mask=r2 < K, other=0.0)
        p3 = tl.load(q_scratch + r3, mask=r3 < K, other=0.0)
        b_Hp = (
            tl.sum(b0 * p0[:, None], axis=0)
            + tl.sum(b1 * p1[:, None], axis=0)
            + tl.sum(b2 * p2[:, None], axis=0)
            + tl.sum(b3 * p3[:, None], axis=0)
        )
        b_Ap = tl.where(mk, b_Hp + b_lamb * b_p, 0.0)
        alpha = delta_old / (tl.sum(b_p * b_Ap) + 1e-5)
        b_x = tl.where(mk, b_x + alpha * b_p, 0.0)
        b_r = tl.where(mk, b_r - alpha * b_Ap, 0.0)
        delta_new = tl.sum(b_r * b_r)
        b_p = tl.where(mk, b_r + (delta_new / (delta_old + 1e-5)) * b_p, 0.0)
        delta_old = delta_new

    tl.store(q_scratch + cols, b_x, mask=mk)


@triton.jit
def _iluvatar_mesa_decode_hkv_kernel(
    q_star,
    k,
    v,
    g,
    beta,
    prev_h_kv,
    curr_h_kv,
    o,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    """Split-V H_kv update and readout kernel for high CU occupancy on BI-V150."""
    i_nh = tl.program_id(0).to(tl.int64)
    i_v = tl.program_id(1).to(tl.int64)
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mk = o_k < K
    mv = o_v < V
    mkv = mk[:, None] & mv[None, :]

    b_g = exp(tl.load(g + i_nh).to(tl.float32))
    b_beta = tl.load(beta + i_nh).to(tl.float32)
    b_k = tl.load(k + i_nh * K + o_k, mask=mk, other=0.0).to(tl.float32) * b_beta
    b_x = tl.load(q_star + i_nh * K + o_k, mask=mk, other=0.0).to(tl.float32)
    b_v = tl.load(v + i_nh * V + o_v, mask=mv, other=0.0).to(tl.float32)

    b_h = tl.load(
        prev_h_kv + i_nh * (K * V) + o_k[:, None] * V + o_v[None, :],
        mask=mkv,
        other=0.0,
    ).to(tl.float32)
    b_h = b_h * b_g + b_k[:, None] * b_v[None, :]
    tl.store(
        curr_h_kv + i_nh * (K * V) + o_k[:, None] * V + o_v[None, :],
        b_h.to(curr_h_kv.dtype.element_ty),
        mask=mkv,
    )
    b_o = tl.sum(b_h * b_x[:, None], axis=0)
    tl.store(o + i_nh * V + o_v, b_o.to(o.dtype.element_ty), mask=mv)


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
    """Iluvatar BI-V150 2-kernel 4-panel CG decoding eliminating VGPR spills."""
    check_mesa_net_decode_inputs(q, k, v, g, lamb, beta, prev_h_kk, prev_h_kv, max_CG_iteration)
    B, H, K, V = *q.shape, v.shape[-1]

    o = torch.empty((B, H, V), dtype=q.dtype, device=q.device)
    curr_h_kk = torch.empty_like(prev_h_kk)
    curr_h_kv = torch.empty_like(prev_h_kv)
    q_star = torch.empty((B, H, K), dtype=torch.float32, device=q.device)

    BK = max(triton.next_power_of_2(K), 16)
    BV = min(max(triton.next_power_of_2(V), 16), 32)

    if BK >= 64:
        nw1 = 8 if (BK >= 128 and B * H <= 32) else (4 if BK >= 128 else 2)
        _iluvatar_mesa_decode_cg_4panel_kernel[(B * H,)](
            q=q,
            k=k,
            g=g,
            lamb=lamb,
            beta=beta,
            prev_h_kk=prev_h_kk,
            curr_h_kk=curr_h_kk,
            q_star=q_star,
            H=H,
            K=K,
            BK=BK,
            BS=BK // 4,
            MAX_CG_STEP=max_CG_iteration,
            num_warps=nw1,
            num_stages=1,
        )
    else:
        _iluvatar_mesa_decode_cg_small_kernel[(B * H,)](
            q=q,
            k=k,
            g=g,
            lamb=lamb,
            beta=beta,
            prev_h_kk=prev_h_kk,
            curr_h_kk=curr_h_kk,
            q_star=q_star,
            H=H,
            K=K,
            BK=BK,
            MAX_CG_STEP=max_CG_iteration,
            num_warps=2,
            num_stages=1,
        )

    _iluvatar_mesa_decode_hkv_kernel[(B * H, triton.cdiv(V, BV))](
        q_star=q_star,
        k=k,
        v=v,
        g=g,
        beta=beta,
        prev_h_kv=prev_h_kv,
        curr_h_kv=curr_h_kv,
        o=o,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        num_warps=4,
        num_stages=1,
    )
    return o, curr_h_kk, curr_h_kv
