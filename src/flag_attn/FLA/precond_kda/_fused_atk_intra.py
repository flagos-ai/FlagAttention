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

"""Fused ATK-out + Asymmetric Intra + Solve_Tril + WY forward kernel for Preconditioned KDA.

Eliminates:
- `_forward_chunk_out` launch and `[B, T, H, K]` `k_precond` HBM write + 3x reads
- `chunk_precond_kda_fwd_intra_token_parallel` launch and `[B, T, H, 16]` `Akk_diag` HBM round-trip
- Serial 4x14 HBM-dependent forward-substitution loops (replaced by exact register-only
  16x16 doubling `(I + L)^(-1) = (I - L)(I + L^2)(I + L^4)(I + L^8)`)
- `recompute_w_u_fwd` launch and `[B, T, H, BT]` `Akk` HBM read-back in forward
- `Akk` allocation/write when `store_akk=False` (inference mode)
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from ._common import (
    _default_solve_tril_precision,
    autotune_cache_kwargs,
    exp2,
    is_nvidia_blackwell_device,
    is_nvidia_hopper_device,
    prepare_chunk_indices,
)


def _fused_num_stages() -> list[int]:
    try:
        from flag_attn.runtime import device as _fa_device

        if _fa_device.vendor_name == "iluvatar":
            return [1]
    except Exception:
        pass
    if is_nvidia_hopper_device() or is_nvidia_blackwell_device():
        return [1, 2, 3]
    return [1, 2]


def _fused_bvs() -> list[int]:
    try:
        from flag_attn.runtime import device as _fa_device

        if _fa_device.vendor_name == "iluvatar":
            return [64]
    except Exception:
        pass
    return [64, 128]


def _prune_fused_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    V = args.get("V", 64)
    kept = [c for c in configs if c.kwargs["BV"] <= max(64, triton.next_power_of_2(V))]
    return kept or [triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=1)]


@triton.jit
def _inv_unit_tril_16(L, PREC: tl.constexpr):
    """Exact register-only inverse (I + L)^(-1) for strictly lower-triangular 16x16 L."""
    o = tl.arange(0, 16)
    eye = (o[:, None] == o[None, :]).to(tl.float32)
    Ai = eye - L
    P = tl.dot(L, L, input_precision=PREC)
    Ai = Ai + tl.dot(Ai, P, input_precision=PREC)
    P = tl.dot(P, P, input_precision=PREC)
    Ai = Ai + tl.dot(Ai, P, input_precision=PREC)
    P = tl.dot(P, P, input_precision=PREC)
    Ai = Ai + tl.dot(Ai, P, input_precision=PREC)
    return Ai


@triton.jit
def _subchunk_atk_precond(
    k_val,
    beta_val,
    exp_g_val,
    M_sub,
    base_sub,
    decays_end,
    exp_sum_sub,
    ac_in,
    center,
    logx,
    eps,
):
    """Apply ATK recurrence and symmetric fast squash on a [16, BK] sub-chunk."""
    U = beta_val[:, None] * (k_val * k_val)
    raw_state = base_sub[:, None] * ac_in[None, :] + tl.dot(M_sub, U)
    A_t = exp_g_val[:, None] * raw_state + U
    ell = tl.log(A_t + eps)
    r = ell - center
    s = r / (1.0 + tl.abs(r))
    k_precond = k_val * tl.exp(-logx * s)
    ac_out = exp_sum_sub * ac_in + tl.sum(decays_end[:, None] * U, axis=0)
    return k_precond, ac_out


@triton.jit
def _diag_qk_kk_16(b_q, b_k, b_kp, b_g, b_beta, m_c, scale, DOT_DTYPE: tl.constexpr):
    """Compute diagonal [16, 16] Aqk (lower) and Akk (strictly lower) via Tensor Core dot.

    Uses per-subchunk midpoint shift `g_mid = 0.5 * (max(g) + min(g))` so
    `exp2(g - g_mid)` and `exp2(g_mid - g)` stay symmetrically bounded and
    branch-free (no scalar loop -> drastically lower register pressure).
    """
    o_i = tl.arange(0, 16)
    g_max = tl.max(tl.where(m_c[:, None], b_g, -1.0e9), axis=0)
    g_min = tl.min(tl.where(m_c[:, None], b_g, 1.0e9), axis=0)
    g_mid = 0.5 * (g_max + g_min)
    gm = tl.where(m_c[:, None], b_g - g_mid[None, :], 0.0)
    gq = tl.where(m_c[:, None], exp2(gm), 0.0)
    gk = tl.where(m_c[:, None], exp2(-gm), 0.0)
    kpgt = tl.trans((b_kp * gk).to(DOT_DTYPE))
    b_Aqk = tl.dot((b_q * gq).to(DOT_DTYPE), kpgt) * scale
    b_Akk = tl.dot((b_k * gq).to(DOT_DTYPE), kpgt) * b_beta[:, None]

    m_ge = o_i[:, None] >= o_i[None, :]
    m_gt = o_i[:, None] > o_i[None, :]
    m_valid = m_c[:, None] & m_c[None, :]
    b_Aqk = tl.where(m_ge & m_valid, b_Aqk, 0.0)
    b_Akk = tl.where(m_gt & m_valid, b_Akk, 0.0)
    return b_Aqk, b_Akk


@triton.jit
def _compute_subchunk_atk_params(g_atk_ptr, beta_atk_ptr, o_cs, m_cs, H, o_i, roll_mat, m_strict):
    log_g = tl.load(g_atk_ptr + o_cs * H, mask=m_cs, other=0.0).to(tl.float32)
    beta_a = tl.load(beta_atk_ptr + o_cs * H, mask=m_cs, other=0.0).to(tl.float32)
    exp_g = tl.exp(log_g)
    c = tl.cumsum(log_g)
    s_sum = tl.sum(log_g)
    exp_sum = tl.exp(s_sum)
    decays_end = tl.exp(s_sum - c)
    c_roll = tl.sum(roll_mat * c[None, :], axis=1)
    diff_M = tl.where(m_strict, c_roll[:, None] - c[None, :], 0.0)
    M_sub = tl.where(m_strict, tl.exp(diff_M), 0.0)
    base_sub = tl.exp(c_roll * (o_i > 0).to(tl.float32))
    return beta_a, exp_g, M_sub, base_sub, decays_end, exp_sum


@triton.heuristics(
    {
        "USE_INITIAL_A_STATE": lambda args: args["a0"] is not None,
        "STORE_AKK": lambda args: args["Akk"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[
        triton.Config({"BK": BK, "BV": BV}, num_warps=nw, num_stages=ns)
        for BK in [64]
        for BV in _fused_bvs()
        for nw in [2, 4, 8]
        for ns in _fused_num_stages()
    ],
    key=["H", "K", "V", "BT", "STORE_AKK"],
    prune_configs_by={"early_config_prune": _prune_fused_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_precond_kda_fwd_kernel_atk_intra_wy_fused(
    q,
    k,
    v,
    g,
    g_atk,
    beta_atk,
    beta,
    ac,
    a0,
    log_atk_scale,
    logx,
    eps,
    Aqk,
    Akk,
    w,
    u,
    kg,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    ac_stride_b,
    ac_stride_c,
    ac_stride_h,
    ac_stride_d,
    SOLVE_TRIL_DOT_PRECISION: tl.constexpr,
    USE_INITIAL_A_STATE: tl.constexpr,
    STORE_AKK: tl.constexpr,
    FUSED_WY: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Single fused kernel: ATK_out + diag/off-diag Aqk/Akk + solve_tril + WY (w, u, kg)."""
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        chunk_id = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        b_ac = i_n.to(tl.int64)
    else:
        chunk_id = i_t
        bos = i_b * T
        b_ac = i_b

    if chunk_id * BT >= T:
        return

    i_tc0 = chunk_id * BT
    i_tc1 = i_tc0 + BC
    i_tc2 = i_tc0 + 2 * BC
    i_tc3 = i_tc0 + 3 * BC

    o_i = tl.arange(0, BC)
    o_c0 = i_tc0 + o_i
    o_c1 = i_tc1 + o_i
    o_c2 = i_tc2 + o_i
    o_c3 = i_tc3 + o_i
    m_tc0 = o_c0 < T
    m_tc1 = o_c1 < T
    m_tc2 = o_c2 < T
    m_tc3 = o_c3 < T

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    g += (bos * H + i_h) * K
    g_atk += bos * H + i_h
    beta_atk += bos * H + i_h
    beta += bos * H + i_h
    Aqk += (bos * H + i_h) * BT
    if STORE_AKK:
        Akk += (bos * H + i_h) * BT
    if FUSED_WY:
        w += (bos * H + i_h) * K
        u += (bos * H + i_h) * V
    kg += (bos * H + i_h) * K

    roll_mat = (o_i[:, None] == (o_i[None, :] + 1)).to(tl.float32)
    m_strict = o_i[:, None] > o_i[None, :]

    b_b0 = tl.load(beta + o_c0 * H, mask=m_tc0, other=0.0).to(tl.float32)
    b_b1 = tl.load(beta + o_c1 * H, mask=m_tc1, other=0.0).to(tl.float32)
    b_b2 = tl.load(beta + o_c2 * H, mask=m_tc2, other=0.0).to(tl.float32)
    b_b3 = tl.load(beta + o_c3 * H, mask=m_tc3, other=0.0).to(tl.float32)

    center = tl.load(log_atk_scale + i_h).to(tl.float32)
    last_idx = tl.minimum(i_tc0 + BT, T) - 1

    b_Aqk00 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk11 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk22 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk33 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk10 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk20 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk21 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk30 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk31 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk32 = tl.zeros([BC, BC], dtype=tl.float32)

    b_Akk00 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk11 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk22 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk33 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk10 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk20 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk21 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk30 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk31 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk32 = tl.zeros([BC, BC], dtype=tl.float32)

    # Pass 1: ATK on-the-fly in registers + write kg + accumulate all Aqk/Akk blocks
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_c0k = m_tc0[:, None] & m_k[None, :]
        m_c1k = m_tc1[:, None] & m_k[None, :]
        m_c2k = m_tc2[:, None] & m_k[None, :]
        m_c3k = m_tc3[:, None] & m_k[None, :]

        if chunk_id == 0:
            if USE_INITIAL_A_STATE:
                ac_in = tl.load(a0 + (b_ac * H + i_h) * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            else:
                ac_in = tl.zeros([BK], dtype=tl.float32)
        else:
            ac_in = tl.load(
                ac + b_ac * ac_stride_b + (chunk_id - 1) * ac_stride_c + i_h * ac_stride_h + o_k * ac_stride_d,
                mask=m_k,
                other=0.0,
            ).to(tl.float32)

        b_gn_end = tl.load(g + last_idx * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)

        # Sub-chunk 0 (compute M_sub on the fly to free 1024 fp32 registers across i_k)
        ba0, eg0, M0, base0, de0, es0 = _compute_subchunk_atk_params(g_atk, beta_atk, o_c0, m_tc0, H, o_i, roll_mat, m_strict)
        b_q0 = tl.load(q + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_c0k, other=0.0).to(tl.float32)
        b_k0 = tl.load(k + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_c0k, other=0.0).to(tl.float32)
        b_g0 = tl.load(g + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_c0k, other=0.0).to(tl.float32)
        b_kp0, ac_in = _subchunk_atk_precond(b_k0, ba0, eg0, M0, base0, de0, es0, ac_in, center, logx, eps)
        # Round k_precond to input dtype to match baseline precision exactly
        b_kp0 = b_kp0.to(k.dtype.element_ty).to(tl.float32)
        b_kg0 = b_kp0 * tl.where(m_tc0[:, None], exp2(b_gn_end[None, :] - b_g0), 0.0)
        tl.store(kg + o_c0[:, None] * (H * K) + o_k[None, :], b_kg0.to(kg.dtype.element_ty), mask=m_c0k)
        dqk0, dkk0 = _diag_qk_kk_16(b_q0, b_k0, b_kp0, b_g0, b_b0, m_tc0, scale, k.dtype.element_ty)
        b_Aqk00 += dqk0
        b_Akk00 += dkk0
        b_kpt0 = tl.trans(b_kp0)
        b_gt0 = tl.trans(b_g0)

        # Sub-chunk 1
        if i_tc1 < T:
            ba1, eg1, M1, base1, de1, es1 = _compute_subchunk_atk_params(g_atk, beta_atk, o_c1, m_tc1, H, o_i, roll_mat, m_strict)
            b_q1 = tl.load(q + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_c1k, other=0.0).to(tl.float32)
            b_k1 = tl.load(k + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_c1k, other=0.0).to(tl.float32)
            b_g1 = tl.load(g + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_c1k, other=0.0).to(tl.float32)
            b_kp1, ac_in = _subchunk_atk_precond(b_k1, ba1, eg1, M1, base1, de1, es1, ac_in, center, logx, eps)
            b_kp1 = b_kp1.to(k.dtype.element_ty).to(tl.float32)
            b_kg1 = b_kp1 * tl.where(m_tc1[:, None], exp2(b_gn_end[None, :] - b_g1), 0.0)
            tl.store(kg + o_c1[:, None] * (H * K) + o_k[None, :], b_kg1.to(kg.dtype.element_ty), mask=m_c1k)
            dqk1, dkk1 = _diag_qk_kk_16(b_q1, b_k1, b_kp1, b_g1, b_b1, m_tc1, scale, k.dtype.element_ty)
            b_Aqk11 += dqk1
            b_Akk11 += dkk1

            b_gn1 = tl.load(g + i_tc1 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_gqn1 = tl.where(m_tc1[:, None], exp2(b_g1 - b_gn1[None, :]), 0.0)
            b_kpgt10 = (b_kpt0 * exp2(b_gn1[:, None] - b_gt0)).to(k.dtype.element_ty)
            b_Aqk10 = tl.dot((b_q1 * b_gqn1).to(k.dtype.element_ty), b_kpgt10, b_Aqk10)
            b_Akk10 = tl.dot((b_k1 * b_gqn1).to(k.dtype.element_ty), b_kpgt10, b_Akk10)
            b_kpt1 = tl.trans(b_kp1)
            b_gt1 = tl.trans(b_g1)
        else:
            b_kpt1 = b_kpt0
            b_gt1 = b_gt0

        # Sub-chunk 2
        if i_tc2 < T:
            ba2, eg2, M2, base2, de2, es2 = _compute_subchunk_atk_params(g_atk, beta_atk, o_c2, m_tc2, H, o_i, roll_mat, m_strict)
            b_q2 = tl.load(q + o_c2[:, None] * (H * K) + o_k[None, :], mask=m_c2k, other=0.0).to(tl.float32)
            b_k2 = tl.load(k + o_c2[:, None] * (H * K) + o_k[None, :], mask=m_c2k, other=0.0).to(tl.float32)
            b_g2 = tl.load(g + o_c2[:, None] * (H * K) + o_k[None, :], mask=m_c2k, other=0.0).to(tl.float32)
            b_kp2, ac_in = _subchunk_atk_precond(b_k2, ba2, eg2, M2, base2, de2, es2, ac_in, center, logx, eps)
            b_kp2 = b_kp2.to(k.dtype.element_ty).to(tl.float32)
            b_kg2 = b_kp2 * tl.where(m_tc2[:, None], exp2(b_gn_end[None, :] - b_g2), 0.0)
            tl.store(kg + o_c2[:, None] * (H * K) + o_k[None, :], b_kg2.to(kg.dtype.element_ty), mask=m_c2k)
            dqk2, dkk2 = _diag_qk_kk_16(b_q2, b_k2, b_kp2, b_g2, b_b2, m_tc2, scale, k.dtype.element_ty)
            b_Aqk22 += dqk2
            b_Akk22 += dkk2

            b_gn2 = tl.load(g + i_tc2 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_gqn2 = tl.where(m_tc2[:, None], exp2(b_g2 - b_gn2[None, :]), 0.0)
            b_qg2 = (b_q2 * b_gqn2).to(k.dtype.element_ty)
            b_kg2_r = (b_k2 * b_gqn2).to(k.dtype.element_ty)
            b_kpgt20 = (b_kpt0 * exp2(b_gn2[:, None] - b_gt0)).to(k.dtype.element_ty)
            b_Aqk20 = tl.dot(b_qg2, b_kpgt20, b_Aqk20)
            b_Akk20 = tl.dot(b_kg2_r, b_kpgt20, b_Akk20)
            b_kpgt21 = (b_kpt1 * exp2(b_gn2[:, None] - b_gt1)).to(k.dtype.element_ty)
            b_Aqk21 = tl.dot(b_qg2, b_kpgt21, b_Aqk21)
            b_Akk21 = tl.dot(b_kg2_r, b_kpgt21, b_Akk21)
            b_kpt2 = tl.trans(b_kp2)
            b_gt2 = tl.trans(b_g2)
        else:
            b_kpt2 = b_kpt0
            b_gt2 = b_gt0

        # Sub-chunk 3
        if i_tc3 < T:
            ba3, eg3, M3, base3, de3, es3 = _compute_subchunk_atk_params(g_atk, beta_atk, o_c3, m_tc3, H, o_i, roll_mat, m_strict)
            b_q3 = tl.load(q + o_c3[:, None] * (H * K) + o_k[None, :], mask=m_c3k, other=0.0).to(tl.float32)
            b_k3 = tl.load(k + o_c3[:, None] * (H * K) + o_k[None, :], mask=m_c3k, other=0.0).to(tl.float32)
            b_g3 = tl.load(g + o_c3[:, None] * (H * K) + o_k[None, :], mask=m_c3k, other=0.0).to(tl.float32)
            b_kp3, ac_in = _subchunk_atk_precond(b_k3, ba3, eg3, M3, base3, de3, es3, ac_in, center, logx, eps)
            b_kp3 = b_kp3.to(k.dtype.element_ty).to(tl.float32)
            b_kg3 = b_kp3 * tl.where(m_tc3[:, None], exp2(b_gn_end[None, :] - b_g3), 0.0)
            tl.store(kg + o_c3[:, None] * (H * K) + o_k[None, :], b_kg3.to(kg.dtype.element_ty), mask=m_c3k)
            dqk3, dkk3 = _diag_qk_kk_16(b_q3, b_k3, b_kp3, b_g3, b_b3, m_tc3, scale, k.dtype.element_ty)
            b_Aqk33 += dqk3
            b_Akk33 += dkk3

            b_gn3 = tl.load(g + i_tc3 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_gqn3 = tl.where(m_tc3[:, None], exp2(b_g3 - b_gn3[None, :]), 0.0)
            b_qg3 = (b_q3 * b_gqn3).to(k.dtype.element_ty)
            b_kg3_r = (b_k3 * b_gqn3).to(k.dtype.element_ty)
            b_kpgt30 = (b_kpt0 * exp2(b_gn3[:, None] - b_gt0)).to(k.dtype.element_ty)
            b_Aqk30 = tl.dot(b_qg3, b_kpgt30, b_Aqk30)
            b_Akk30 = tl.dot(b_kg3_r, b_kpgt30, b_Akk30)
            b_kpgt31 = (b_kpt1 * exp2(b_gn3[:, None] - b_gt1)).to(k.dtype.element_ty)
            b_Aqk31 = tl.dot(b_qg3, b_kpgt31, b_Aqk31)
            b_Akk31 = tl.dot(b_kg3_r, b_kpgt31, b_Akk31)
            b_kpgt32 = (b_kpt2 * exp2(b_gn3[:, None] - b_gt2)).to(k.dtype.element_ty)
            b_Aqk32 = tl.dot(b_qg3, b_kpgt32, b_Aqk32)
            b_Akk32 = tl.dot(b_kg3_r, b_kpgt32, b_Akk32)

    # Store Aqk (diagonal already scaled; off-diagonal scaled now)
    m_col = o_i[None, :] < BC
    tl.store(Aqk + o_c0[:, None] * (H * BT) + o_i[None, :], b_Aqk00.to(Aqk.dtype.element_ty), mask=m_tc0[:, None] & m_col)
    if i_tc1 < T:
        tl.store(Aqk + o_c1[:, None] * (H * BT) + o_i[None, :], (b_Aqk10 * scale).to(Aqk.dtype.element_ty), mask=m_tc1[:, None] & m_col)
        tl.store(Aqk + o_c1[:, None] * (H * BT) + (o_i + BC)[None, :], b_Aqk11.to(Aqk.dtype.element_ty), mask=m_tc1[:, None] & m_col)
        b_Akk10 = b_Akk10 * b_b1[:, None]
    if i_tc2 < T:
        tl.store(Aqk + o_c2[:, None] * (H * BT) + o_i[None, :], (b_Aqk20 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & m_col)
        tl.store(Aqk + o_c2[:, None] * (H * BT) + (o_i + BC)[None, :], (b_Aqk21 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & m_col)
        tl.store(Aqk + o_c2[:, None] * (H * BT) + (o_i + 2 * BC)[None, :], b_Aqk22.to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & m_col)
        b_Akk20 = b_Akk20 * b_b2[:, None]
        b_Akk21 = b_Akk21 * b_b2[:, None]
    if i_tc3 < T:
        tl.store(Aqk + o_c3[:, None] * (H * BT) + o_i[None, :], (b_Aqk30 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & m_col)
        tl.store(Aqk + o_c3[:, None] * (H * BT) + (o_i + BC)[None, :], (b_Aqk31 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & m_col)
        tl.store(Aqk + o_c3[:, None] * (H * BT) + (o_i + 2 * BC)[None, :], (b_Aqk32 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & m_col)
        tl.store(Aqk + o_c3[:, None] * (H * BT) + (o_i + 3 * BC)[None, :], b_Aqk33.to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & m_col)
        b_Akk30 = b_Akk30 * b_b3[:, None]
        b_Akk31 = b_Akk31 * b_b3[:, None]
        b_Akk32 = b_Akk32 * b_b3[:, None]

    # Exact register-only 16x16 diagonal inversions (ZERO HBM loads, ZERO serial loop!)
    b_Ai00 = _inv_unit_tril_16(b_Akk00, SOLVE_TRIL_DOT_PRECISION)
    b_Ai11 = _inv_unit_tril_16(b_Akk11, SOLVE_TRIL_DOT_PRECISION)
    b_Ai22 = _inv_unit_tril_16(b_Akk22, SOLVE_TRIL_DOT_PRECISION)
    b_Ai33 = _inv_unit_tril_16(b_Akk33, SOLVE_TRIL_DOT_PRECISION)

    # Block merge inverse
    b_Ai10 = -tl.dot(
        tl.dot(b_Ai11, b_Akk10, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai00,
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )
    b_Ai21 = -tl.dot(
        tl.dot(b_Ai22, b_Akk21, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai11,
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )
    b_Ai32 = -tl.dot(
        tl.dot(b_Ai33, b_Akk32, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai22,
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )
    b_Ai20 = -tl.dot(
        b_Ai22,
        tl.dot(b_Akk20, b_Ai00, input_precision=SOLVE_TRIL_DOT_PRECISION)
        + tl.dot(b_Akk21, b_Ai10, input_precision=SOLVE_TRIL_DOT_PRECISION),
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )
    b_Ai31 = -tl.dot(
        b_Ai33,
        tl.dot(b_Akk31, b_Ai11, input_precision=SOLVE_TRIL_DOT_PRECISION)
        + tl.dot(b_Akk32, b_Ai21, input_precision=SOLVE_TRIL_DOT_PRECISION),
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )
    b_Ai30 = -tl.dot(
        b_Ai33,
        tl.dot(b_Akk30, b_Ai00, input_precision=SOLVE_TRIL_DOT_PRECISION)
        + tl.dot(b_Akk31, b_Ai10, input_precision=SOLVE_TRIL_DOT_PRECISION)
        + tl.dot(b_Akk32, b_Ai20, input_precision=SOLVE_TRIL_DOT_PRECISION),
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )

    if STORE_AKK:
        tl.store(Akk + o_c0[:, None] * (H * BT) + o_i[None, :], b_Ai00.to(Akk.dtype.element_ty), mask=m_tc0[:, None] & m_col)
        tl.store(Akk + o_c1[:, None] * (H * BT) + o_i[None, :], b_Ai10.to(Akk.dtype.element_ty), mask=m_tc1[:, None] & m_col)
        tl.store(Akk + o_c1[:, None] * (H * BT) + (o_i + BC)[None, :], b_Ai11.to(Akk.dtype.element_ty), mask=m_tc1[:, None] & m_col)
        tl.store(Akk + o_c2[:, None] * (H * BT) + o_i[None, :], b_Ai20.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & m_col)
        tl.store(Akk + o_c2[:, None] * (H * BT) + (o_i + BC)[None, :], b_Ai21.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & m_col)
        tl.store(Akk + o_c2[:, None] * (H * BT) + (o_i + 2 * BC)[None, :], b_Ai22.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & m_col)
        tl.store(Akk + o_c3[:, None] * (H * BT) + o_i[None, :], b_Ai30.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & m_col)
        tl.store(Akk + o_c3[:, None] * (H * BT) + (o_i + BC)[None, :], b_Ai31.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & m_col)
        tl.store(Akk + o_c3[:, None] * (H * BT) + (o_i + 2 * BC)[None, :], b_Ai32.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & m_col)
        tl.store(Akk + o_c3[:, None] * (H * BT) + (o_i + 3 * BC)[None, :], b_Ai33.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & m_col)

    # Fused WY: cast A_inv and scaled v/k to input dtype for Tensor Core peak throughput
    if FUSED_WY:
        b_Ai00_u = b_Ai00.to(u.dtype.element_ty)
        b_Ai10_u = b_Ai10.to(u.dtype.element_ty)
        b_Ai11_u = b_Ai11.to(u.dtype.element_ty)
        b_Ai20_u = b_Ai20.to(u.dtype.element_ty)
        b_Ai21_u = b_Ai21.to(u.dtype.element_ty)
        b_Ai22_u = b_Ai22.to(u.dtype.element_ty)
        b_Ai30_u = b_Ai30.to(u.dtype.element_ty)
        b_Ai31_u = b_Ai31.to(u.dtype.element_ty)
        b_Ai32_u = b_Ai32.to(u.dtype.element_ty)
        b_Ai33_u = b_Ai33.to(u.dtype.element_ty)

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            m_c0v = m_tc0[:, None] & m_v[None, :]
            b_vb0 = (tl.load(v + o_c0[:, None] * (H * V) + o_v[None, :], mask=m_c0v, other=0.0).to(tl.float32) * b_b0[:, None]).to(u.dtype.element_ty)
            b_u0 = tl.dot(b_Ai00_u, b_vb0)
            tl.store(u + o_c0[:, None] * (H * V) + o_v[None, :], b_u0.to(u.dtype.element_ty), mask=m_c0v)
            b_vb1 = tl.zeros([BC, BV], dtype=u.dtype.element_ty)
            b_vb2 = tl.zeros([BC, BV], dtype=u.dtype.element_ty)
            if i_tc1 < T:
                m_c1v = m_tc1[:, None] & m_v[None, :]
                b_vb1 = (tl.load(v + o_c1[:, None] * (H * V) + o_v[None, :], mask=m_c1v, other=0.0).to(tl.float32) * b_b1[:, None]).to(u.dtype.element_ty)
                b_u1 = tl.dot(b_Ai10_u, b_vb0) + tl.dot(b_Ai11_u, b_vb1)
                tl.store(u + o_c1[:, None] * (H * V) + o_v[None, :], b_u1.to(u.dtype.element_ty), mask=m_c1v)
            if i_tc2 < T:
                m_c2v = m_tc2[:, None] & m_v[None, :]
                b_vb2 = (tl.load(v + o_c2[:, None] * (H * V) + o_v[None, :], mask=m_c2v, other=0.0).to(tl.float32) * b_b2[:, None]).to(u.dtype.element_ty)
                b_u2 = tl.dot(b_Ai20_u, b_vb0) + tl.dot(b_Ai21_u, b_vb1) + tl.dot(b_Ai22_u, b_vb2)
                tl.store(u + o_c2[:, None] * (H * V) + o_v[None, :], b_u2.to(u.dtype.element_ty), mask=m_c2v)
            if i_tc3 < T:
                m_c3v = m_tc3[:, None] & m_v[None, :]
                b_vb3 = (tl.load(v + o_c3[:, None] * (H * V) + o_v[None, :], mask=m_c3v, other=0.0).to(tl.float32) * b_b3[:, None]).to(u.dtype.element_ty)
                b_u3 = tl.dot(b_Ai30_u, b_vb0) + tl.dot(b_Ai31_u, b_vb1) + tl.dot(b_Ai32_u, b_vb2) + tl.dot(b_Ai33_u, b_vb3)
                tl.store(u + o_c3[:, None] * (H * V) + o_v[None, :], b_u3.to(u.dtype.element_ty), mask=m_c3v)

        # Fused WY: w = A_inv @ (k * beta * exp2(g)) (reuses L1-hot k, g; zero k_precond needed!)
        b_Ai00_w = b_Ai00.to(w.dtype.element_ty)
        b_Ai10_w = b_Ai10.to(w.dtype.element_ty)
        b_Ai11_w = b_Ai11.to(w.dtype.element_ty)
        b_Ai20_w = b_Ai20.to(w.dtype.element_ty)
        b_Ai21_w = b_Ai21.to(w.dtype.element_ty)
        b_Ai22_w = b_Ai22.to(w.dtype.element_ty)
        b_Ai30_w = b_Ai30.to(w.dtype.element_ty)
        b_Ai31_w = b_Ai31.to(w.dtype.element_ty)
        b_Ai32_w = b_Ai32.to(w.dtype.element_ty)
        b_Ai33_w = b_Ai33.to(w.dtype.element_ty)

        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_c0k = m_tc0[:, None] & m_k[None, :]
            b_kb0 = (
                tl.load(k + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_c0k, other=0.0).to(tl.float32)
                * b_b0[:, None]
                * exp2(tl.load(g + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_c0k, other=0.0).to(tl.float32))
            ).to(w.dtype.element_ty)
            b_w0 = tl.dot(b_Ai00_w, b_kb0)
            tl.store(w + o_c0[:, None] * (H * K) + o_k[None, :], b_w0.to(w.dtype.element_ty), mask=m_c0k)
            b_kb1 = tl.zeros([BC, BK], dtype=w.dtype.element_ty)
            b_kb2 = tl.zeros([BC, BK], dtype=w.dtype.element_ty)
            if i_tc1 < T:
                m_c1k = m_tc1[:, None] & m_k[None, :]
                b_kb1 = (
                    tl.load(k + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_c1k, other=0.0).to(tl.float32)
                    * b_b1[:, None]
                    * exp2(tl.load(g + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_c1k, other=0.0).to(tl.float32))
                ).to(w.dtype.element_ty)
                b_w1 = tl.dot(b_Ai10_w, b_kb0) + tl.dot(b_Ai11_w, b_kb1)
                tl.store(w + o_c1[:, None] * (H * K) + o_k[None, :], b_w1.to(w.dtype.element_ty), mask=m_c1k)
            if i_tc2 < T:
                m_c2k = m_tc2[:, None] & m_k[None, :]
                b_kb2 = (
                    tl.load(k + o_c2[:, None] * (H * K) + o_k[None, :], mask=m_c2k, other=0.0).to(tl.float32)
                    * b_b2[:, None]
                    * exp2(tl.load(g + o_c2[:, None] * (H * K) + o_k[None, :], mask=m_c2k, other=0.0).to(tl.float32))
                ).to(w.dtype.element_ty)
                b_w2 = tl.dot(b_Ai20_w, b_kb0) + tl.dot(b_Ai21_w, b_kb1) + tl.dot(b_Ai22_w, b_kb2)
                tl.store(w + o_c2[:, None] * (H * K) + o_k[None, :], b_w2.to(w.dtype.element_ty), mask=m_c2k)
            if i_tc3 < T:
                m_c3k = m_tc3[:, None] & m_k[None, :]
                b_kb3 = (
                    tl.load(k + o_c3[:, None] * (H * K) + o_k[None, :], mask=m_c3k, other=0.0).to(tl.float32)
                    * b_b3[:, None]
                    * exp2(tl.load(g + o_c3[:, None] * (H * K) + o_k[None, :], mask=m_c3k, other=0.0).to(tl.float32))
                ).to(w.dtype.element_ty)
                b_w3 = tl.dot(b_Ai30_w, b_kb0) + tl.dot(b_Ai31_w, b_kb1) + tl.dot(b_Ai32_w, b_kb2) + tl.dot(b_Ai33_w, b_kb3)
                tl.store(w + o_c3[:, None] * (H * K) + o_k[None, :], b_w3.to(w.dtype.element_ty), mask=m_c3k)


def chunk_precond_kda_fwd_atk_intra_wy_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gk: torch.Tensor,
    g_atk: torch.Tensor,
    beta_atk: torch.Tensor,
    beta: torch.Tensor,
    ac: torch.Tensor,
    initial_A_state: torch.Tensor | None,
    log_atk_scale: torch.Tensor,
    x: float,
    eps: float,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    solve_tril_precision: str | None = None,
    store_akk: bool = True,
    fused_wy: bool = True,
):
    """Launch fused ATK_out + Intra + Solve_Tril (+ optional WY) forward kernel."""
    assert chunk_size == 64, "Fused ATK-intra-WY kernel currently requires chunk_size == 64"
    if solve_tril_precision is None:
        solve_tril_precision = _default_solve_tril_precision(k.device.index)

    B, T, H, K = k.shape
    BT = 64
    BC = 16
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    Aqk = torch.empty(B, T, H, BT, device=k.device, dtype=k.dtype)
    Akk = torch.zeros(B, T, H, BT, device=k.device, dtype=k.dtype) if (store_akk or not fused_wy) else None
    w = torch.empty_like(k) if fused_wy else None
    u = torch.empty_like(v) if fused_wy else None
    kg = torch.empty_like(k)
    logx = math.log(x) if x > 0 else 0.0

    if NT > 0:
        chunk_precond_kda_fwd_kernel_atk_intra_wy_fused[(NT, B * H)](
            q=q,
            k=k,
            v=v,
            g=gk,
            g_atk=g_atk,
            beta_atk=beta_atk,
            beta=beta,
            ac=ac,
            a0=initial_A_state,
            log_atk_scale=log_atk_scale.contiguous(),
            logx=logx,
            eps=eps,
            Aqk=Aqk,
            Akk=Akk,
            w=w,
            u=u,
            kg=kg,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            K=K,
            V=v.shape[-1],
            BT=BT,
            BC=BC,
            ac_stride_b=ac.stride(0),
            ac_stride_c=ac.stride(1),
            ac_stride_h=ac.stride(2),
            ac_stride_d=ac.stride(3),
            SOLVE_TRIL_DOT_PRECISION=solve_tril_precision,
            FUSED_WY=fused_wy,
        )
    return w, u, kg, Aqk, Akk
