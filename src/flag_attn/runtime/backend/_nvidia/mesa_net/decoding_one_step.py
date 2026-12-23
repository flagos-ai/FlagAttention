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

"""NVIDIA-optimized one-step CG decoding kernel for MesaNet."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

import flag_attn.runtime as runtime
from flag_attn.FLA.mesa_net.decoding_one_step import check_mesa_net_decode_inputs
from flag_attn.FLA.utils import exp, is_nvidia_blackwell_device
from flag_attn.utils import input_guard

_DECODE_CONFIGS = [
    triton.Config({"BV": bv}, num_warps=w)
    for bv in (32, 64)
    for w in (2, 4, 8)
]


@triton.heuristics(
    {
        "LARGE_GRID": lambda args: args["B"] * args["H"] > 128,
    }
)
@triton.autotune(
    configs=runtime.get_tuned_config("nv_mesa_net_decoding_one_step_kernel") or _DECODE_CONFIGS,
    key=["H", "K", "V", "BK", "LARGE_GRID"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit
def nv_mesa_net_decoding_one_step_kernel(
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
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    MAX_CG_STEP: tl.constexpr,
    LARGE_GRID: tl.constexpr,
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

    # Transpose once so every CG step reduces along the contiguous minor dimension
    b_ht = tl.trans(b_h_kk)

    b_x = b_q / (b_h_kk_diag + b_lamb + 1e-5)
    b_Hx = tl.sum(b_ht * b_x[None, :], axis=1)
    b_r = b_q - b_Hx - b_lamb * b_x
    b_p = tl.zeros([BK], dtype=tl.float32) + b_r
    delta_old = tl.sum(b_r * b_r)

    for _ in range(MAX_CG_STEP):
        b_Ap = tl.sum(b_ht * b_p[None, :], axis=1) + b_lamb * b_p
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
def sm100_mesa_net_decoding_one_step_kernel(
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
    """Blackwell SM100 specialization avoiding the 64KB SMEM tl.trans(H_kk) and multi-pass V loop."""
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
    b_k_beta = b_k * b_beta

    p_hkk_prev = prev_h_kk + i_nh * (K * K) + o_k[:, None] * K + o_k[None, :]
    b_h_kk = tl.load(p_hkk_prev, mask=mask_kk, other=0.0).to(tl.float32)
    b_h_kk = b_h_kk * b_g + b_k_beta[:, None] * b_k[None, :]
    p_hkk_curr = curr_h_kk + i_nh * (K * K) + o_k[:, None] * K + o_k[None, :]
    tl.store(p_hkk_curr, b_h_kk.to(p_hkk_curr.dtype.element_ty), mask=mask_kk)

    diag_mask = (o_k[:, None] == o_k[None, :]) & mask_kk
    b_h_kk_diag = tl.sum(tl.where(diag_mask, b_h_kk, 0.0), axis=1)

    b_x = b_q / (b_h_kk_diag + b_lamb + 1e-5)
    b_Hx = tl.sum(b_h_kk * b_x[:, None], axis=0)
    b_r = b_q - b_Hx - b_lamb * b_x
    b_p = b_r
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

    # Defer H_kv load/update/store/readout until after CG so b_h_kk dies first (single-pass BV >= V)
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
    """NVIDIA-tuned one-step MesaNet CG decoding (Hopper SM90 + Blackwell SM100)."""
    check_mesa_net_decode_inputs(q, k, v, g, lamb, beta, prev_h_kk, prev_h_kv, max_CG_iteration)
    B, H, K, V = *q.shape, v.shape[-1]

    o = torch.empty((B, H, V), dtype=q.dtype, device=q.device)
    curr_h_kk = torch.empty_like(prev_h_kk)
    curr_h_kv = torch.empty_like(prev_h_kv)
    BK = max(triton.next_power_of_2(K), 16)

    if is_nvidia_blackwell_device():
        BV = max(triton.next_power_of_2(V), 16)
        num_warps = 8 if (BK >= 128 and B * H <= 128) else 4
        sm100_mesa_net_decoding_one_step_kernel[(B * H,)](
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
            num_warps=num_warps,
            num_stages=1,
        )
        return o, curr_h_kk, curr_h_kv

    nv_mesa_net_decoding_one_step_kernel[(B * H,)](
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
        B=B,
        H=H,
        K=K,
        V=V,
        BK=BK,
        MAX_CG_STEP=max_CG_iteration,
    )
    return o, curr_h_kk, curr_h_kv
