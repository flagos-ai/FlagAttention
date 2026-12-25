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

"""Asymmetric intra-chunk forward and backward kernels for Preconditioned KDA."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import (
    RCP_LN2,
    _default_solve_tril_precision,
    _is_ascend_backend,
    _safe_gate_dot_precision,
    autotune_cache_kwargs,
    exp2,
    prepare_chunk_indices,
    unflatten_program_id_2d,
)
from .chunk_intra_token_parallel import chunk_precond_kda_fwd_intra_token_parallel
from .wy_fast import recompute_w_u_fwd


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "BK": lambda args: min(triton.next_power_of_2(args["K"]), 64),
    }
)
@triton.autotune(
    configs=(
        [triton.Config({}, num_warps=4)]
        if _is_ascend_backend()
        else [triton.Config({}, num_warps=nw) for nw in [1, 2, 4]]
    ),
    key=["H", "K", "BC"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_precond_kda_fwd_kernel_inter_solve_fused(
    q,
    k,
    k_precond,
    g,
    beta,
    Aqk,
    Akk_diag,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SOLVE_TRIL_DOT_PRECISION: tl.constexpr = "tf32x3",
    USE_SAFE_GATE: tl.constexpr = False,
):
    """Fused off-diagonal Aqk/Akk + triangular inversion for asymmetric KDA."""
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    if i_t * BT >= T:
        return

    i_tc0 = i_t * BT
    i_tc1 = i_tc0 + BC
    i_tc2 = i_tc0 + 2 * BC
    i_tc3 = i_tc0 + 3 * BC

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    k_precond += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    Aqk += (bos * H + i_h) * BT
    Akk += (bos * H + i_h) * BT
    Akk_diag += (bos * H + i_h) * BC

    o_i = tl.arange(0, BC)
    o_c0 = i_tc0 + o_i
    o_c1 = i_tc1 + o_i
    o_c2 = i_tc2 + o_i
    o_c3 = i_tc3 + o_i
    m_tc0 = o_c0 < T
    m_tc1 = o_c1 < T
    m_tc2 = o_c2 < T
    m_tc3 = o_c3 < T

    b_Aqk10 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk10 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk20 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk20 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk21 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk21 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk30 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk30 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk31 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk31 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk32 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk32 = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_kc0 = m_k[:, None] & m_tc0[None, :]
        b_kpt0 = tl.load(k_precond + o_k[:, None] + o_c0[None, :] * (H * K), mask=m_kc0, other=0.0).to(tl.float32)
        b_gt0 = tl.load(g + o_k[:, None] + o_c0[None, :] * (H * K), mask=m_kc0, other=0.0).to(tl.float32)
        b_kpt1, b_gt1 = b_kpt0, b_gt0
        b_kpt2, b_gt2 = b_kpt0, b_gt0

        if i_tc1 < T:
            m_c1k = m_tc1[:, None] & m_k[None, :]
            b_q1 = tl.load(q + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_c1k, other=0.0).to(tl.float32)
            b_k1 = tl.load(k + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_c1k, other=0.0).to(tl.float32)
            b_kp1 = tl.load(k_precond + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_c1k, other=0.0).to(tl.float32)
            b_g1 = tl.load(g + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_c1k, other=0.0).to(tl.float32)
            b_kpt1 = tl.trans(b_kp1)
            b_gt1 = tl.trans(b_g1)
            b_gn1 = tl.load(g + i_tc1 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_gqn1 = tl.where(m_tc1[:, None], exp2(b_g1 - b_gn1[None, :]), 0.0)
            b_kpgt = b_kpt0 * exp2(b_gn1[:, None] - b_gt0)
            b_Aqk10 = tl.dot(b_q1 * b_gqn1, b_kpgt, b_Aqk10)
            b_Akk10 = tl.dot(b_k1 * b_gqn1, b_kpgt, b_Akk10)

        if i_tc2 < T:
            m_c2k = m_tc2[:, None] & m_k[None, :]
            b_q2 = tl.load(q + o_c2[:, None] * (H * K) + o_k[None, :], mask=m_c2k, other=0.0).to(tl.float32)
            b_k2 = tl.load(k + o_c2[:, None] * (H * K) + o_k[None, :], mask=m_c2k, other=0.0).to(tl.float32)
            b_kp2 = tl.load(k_precond + o_c2[:, None] * (H * K) + o_k[None, :], mask=m_c2k, other=0.0).to(tl.float32)
            b_g2 = tl.load(g + o_c2[:, None] * (H * K) + o_k[None, :], mask=m_c2k, other=0.0).to(tl.float32)
            b_kpt2 = tl.trans(b_kp2)
            b_gt2 = tl.trans(b_g2)
            b_gn2 = tl.load(g + i_tc2 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_gqn2 = tl.where(m_tc2[:, None], exp2(b_g2 - b_gn2[None, :]), 0.0)
            b_qg2 = b_q2 * b_gqn2
            b_kg2 = b_k2 * b_gqn2
            b_kpgt = b_kpt0 * exp2(b_gn2[:, None] - b_gt0)
            b_Aqk20 = tl.dot(b_qg2, b_kpgt, b_Aqk20)
            b_Akk20 = tl.dot(b_kg2, b_kpgt, b_Akk20)
            b_kpgt = b_kpt1 * exp2(b_gn2[:, None] - b_gt1)
            b_Aqk21 = tl.dot(b_qg2, b_kpgt, b_Aqk21)
            b_Akk21 = tl.dot(b_kg2, b_kpgt, b_Akk21)

        if i_tc3 < T:
            m_c3k = m_tc3[:, None] & m_k[None, :]
            b_q3 = tl.load(q + o_c3[:, None] * (H * K) + o_k[None, :], mask=m_c3k, other=0.0).to(tl.float32)
            b_k3 = tl.load(k + o_c3[:, None] * (H * K) + o_k[None, :], mask=m_c3k, other=0.0).to(tl.float32)
            b_g3 = tl.load(g + o_c3[:, None] * (H * K) + o_k[None, :], mask=m_c3k, other=0.0).to(tl.float32)
            b_gn3 = tl.load(g + i_tc3 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_gqn3 = tl.where(m_tc3[:, None], exp2(b_g3 - b_gn3[None, :]), 0.0)
            b_qg3 = b_q3 * b_gqn3
            b_kg3 = b_k3 * b_gqn3
            b_kpgt = b_kpt0 * exp2(b_gn3[:, None] - b_gt0)
            b_Aqk30 = tl.dot(b_qg3, b_kpgt, b_Aqk30)
            b_Akk30 = tl.dot(b_kg3, b_kpgt, b_Akk30)
            b_kpgt = b_kpt1 * exp2(b_gn3[:, None] - b_gt1)
            b_Aqk31 = tl.dot(b_qg3, b_kpgt, b_Aqk31)
            b_Akk31 = tl.dot(b_kg3, b_kpgt, b_Akk31)
            b_kpgt = b_kpt2 * exp2(b_gn3[:, None] - b_gt2)
            b_Aqk32 = tl.dot(b_qg3, b_kpgt, b_Aqk32)
            b_Akk32 = tl.dot(b_kg3, b_kpgt, b_Akk32)

    m_col = o_i[None, :] < BC
    if i_tc1 < T:
        tl.store(Aqk + o_c1[:, None] * (H * BT) + o_i[None, :], (b_Aqk10 * scale).to(Aqk.dtype.element_ty), mask=m_tc1[:, None] & m_col)
        b_b1 = tl.load(beta + bos * H + i_h + o_c1 * H, mask=m_tc1, other=0.0).to(tl.float32)
        b_Akk10 = b_Akk10 * b_b1[:, None]
    if i_tc2 < T:
        tl.store(Aqk + o_c2[:, None] * (H * BT) + o_i[None, :], (b_Aqk20 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & m_col)
        tl.store(Aqk + o_c2[:, None] * (H * BT) + (o_i + BC)[None, :], (b_Aqk21 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & m_col)
        b_b2 = tl.load(beta + bos * H + i_h + o_c2 * H, mask=m_tc2, other=0.0).to(tl.float32)
        b_Akk20 = b_Akk20 * b_b2[:, None]
        b_Akk21 = b_Akk21 * b_b2[:, None]
    if i_tc3 < T:
        tl.store(Aqk + o_c3[:, None] * (H * BT) + o_i[None, :], (b_Aqk30 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & m_col)
        tl.store(Aqk + o_c3[:, None] * (H * BT) + (o_i + BC)[None, :], (b_Aqk31 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & m_col)
        tl.store(Aqk + o_c3[:, None] * (H * BT) + (o_i + 2 * BC)[None, :], (b_Aqk32 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & m_col)
        b_b3 = tl.load(beta + bos * H + i_h + o_c3 * H, mask=m_tc3, other=0.0).to(tl.float32)
        b_Akk30 = b_Akk30 * b_b3[:, None]
        b_Akk31 = b_Akk31 * b_b3[:, None]
        b_Akk32 = b_Akk32 * b_b3[:, None]

    b_Ai00 = tl.load(Akk_diag + o_c0[:, None] * (H * BC) + o_i[None, :], mask=m_tc0[:, None] & m_col, other=0.0).to(tl.float32)
    b_Ai11 = tl.load(Akk_diag + o_c1[:, None] * (H * BC) + o_i[None, :], mask=m_tc1[:, None] & m_col, other=0.0).to(tl.float32)
    b_Ai22 = tl.load(Akk_diag + o_c2[:, None] * (H * BC) + o_i[None, :], mask=m_tc2[:, None] & m_col, other=0.0).to(tl.float32)
    b_Ai33 = tl.load(Akk_diag + o_c3[:, None] * (H * BC) + o_i[None, :], mask=m_tc3[:, None] & m_col, other=0.0).to(tl.float32)

    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    if not USE_SAFE_GATE:
        b_Ai00 = -tl.where(m_A, b_Ai00, 0.0)
        b_Ai11 = -tl.where(m_A, b_Ai11, 0.0)
        b_Ai22 = -tl.where(m_A, b_Ai22, 0.0)
        b_Ai33 = -tl.where(m_A, b_Ai33, 0.0)

        for i in range(2, min(BC, T - i_tc0)):
            b_a00 = -tl.load(Akk_diag + (i_tc0 + i) * H * BC + o_i)
            b_a00 = tl.where(o_i < i, b_a00, 0.0)
            b_a00 += tl.sum(b_a00[:, None] * b_Ai00, 0)
            b_Ai00 = tl.where((o_i == i)[:, None], b_a00, b_Ai00)
        for i in range(BC + 2, min(2 * BC, T - i_tc0)):
            b_a11 = -tl.load(Akk_diag + (i_tc0 + i) * H * BC + o_i)
            b_a11 = tl.where(o_i < i - BC, b_a11, 0.0)
            b_a11 += tl.sum(b_a11[:, None] * b_Ai11, 0)
            b_Ai11 = tl.where((o_i == i - BC)[:, None], b_a11, b_Ai11)
        for i in range(2 * BC + 2, min(3 * BC, T - i_tc0)):
            b_a22 = -tl.load(Akk_diag + (i_tc0 + i) * H * BC + o_i)
            b_a22 = tl.where(o_i < i - 2 * BC, b_a22, 0.0)
            b_a22 += tl.sum(b_a22[:, None] * b_Ai22, 0)
            b_Ai22 = tl.where((o_i == i - 2 * BC)[:, None], b_a22, b_Ai22)
        for i in range(3 * BC + 2, min(4 * BC, T - i_tc0)):
            b_a33 = -tl.load(Akk_diag + (i_tc0 + i) * H * BC + o_i)
            b_a33 = tl.where(o_i < i - 3 * BC, b_a33, 0.0)
            b_a33 += tl.sum(b_a33[:, None] * b_Ai33, 0)
            b_Ai33 = tl.where((o_i == i - 3 * BC)[:, None], b_a33, b_Ai33)

        b_Ai00 += m_I
        b_Ai11 += m_I
        b_Ai22 += m_I
        b_Ai33 += m_I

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


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=nw, num_stages=ns)
        for nw in [1, 2, 4, 8]
        for ns in [2, 3, 4]
    ],
    key=["BT", "BC"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_precond_kda_fwd_kernel_intra_sub_chunk(
    q,
    k,
    k_precond,
    g,
    beta,
    Aqk,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
):
    """Portable safe-gate sub-chunk diagonal kernel with forward substitution."""
    i_t, i_i, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_c = i_ti + tl.arange(0, BC)
    m_c = o_c < T

    q = q + (bos * H + i_h) * K
    k = k + (bos * H + i_h) * K
    k_precond = k_precond + (bos * H + i_h) * K
    g = g + (bos * H + i_h) * K
    beta = beta + bos * H + i_h
    Aqk = Aqk + (bos * H + i_h) * BT
    Akk = Akk + (bos * H + i_h) * BC

    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_ck = m_c[:, None] & m_k[None, :]
    b_q = tl.load(q + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0)
    b_k = tl.load(k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0)
    b_kp = tl.load(k_precond + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0)
    b_g = tl.load(g + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0)
    b_beta = tl.load(beta + o_c * H, mask=m_c, other=0.0)

    b_gn = tl.load(g + i_ti * H * K + o_k, mask=m_k, other=0.0)[None, :] - 0.5 * (BC - 1) * GATE_SHIFT
    b_gm = (b_g - b_gn).to(tl.float32)
    b_gq = tl.where(m_c[:, None], exp2(b_gm), 0.0)
    b_gk = tl.where(m_c[:, None], exp2(-b_gm), 0.0)

    b_kpgt = tl.trans(b_kp * b_gk)
    b_Aqk = tl.dot(b_q * b_gq, b_kpgt) * scale
    b_Akk = tl.dot(b_k * b_gq, b_kpgt) * b_beta[:, None]

    o_i = tl.arange(0, BC)
    b_Aqk = tl.where(o_i[:, None] >= o_i[None, :], b_Aqk, 0.0)
    b_Akk = tl.where(o_i[:, None] > o_i[None, :], b_Akk, 0.0)

    p_Aqk = Aqk + o_c[:, None] * (H * BT) + (i_i * BC + o_i)[None, :]
    p_Akk = Akk + o_c[:, None] * (H * BC) + o_i[None, :]
    tl.store(p_Aqk, b_Aqk.to(Aqk.dtype.element_ty), mask=m_c[:, None] & (o_i[None, :] < BC))
    tl.store(p_Akk, b_Akk.to(Akk.dtype.element_ty), mask=m_c[:, None] & (o_i[None, :] < BC))

    tl.debug_barrier()

    b_Ai = -b_Akk
    for i in range(2, min(BC, T - i_ti)):
        b_a = -tl.load(Akk + (i_ti + i) * H * BC + o_i)
        b_a = tl.where(o_i < i, b_a, 0.0)
        b_a += tl.sum(b_a[:, None] * b_Ai, 0)
        b_Ai = tl.where((o_i == i)[:, None], b_a, b_Ai)
    b_Ai += (o_i[:, None] == o_i[None, :])
    tl.store(p_Akk, b_Ai.to(Akk.dtype.element_ty), mask=m_c[:, None] & (o_i[None, :] < BC))


def chunk_precond_kda_fwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    k_precond: torch.Tensor,
    v: torch.Tensor,
    gk: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    solve_tril_precision: str | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
):
    """Forward intra-chunk stage for Preconditioned KDA."""
    if solve_tril_precision is None:
        solve_tril_precision = _default_solve_tril_precision(k.device.index)

    B, T, H, K = k.shape
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    BC = 16
    NC = triton.cdiv(BT, BC)

    Aqk = torch.empty(B, T, H, BT, device=k.device, dtype=k.dtype)
    Akk = torch.zeros(B, T, H, BT, device=k.device, dtype=k.dtype)
    Akk_diag = torch.empty(B, T, H, BC, device=k.device, dtype=torch.float32)

    if NT > 0:
        if safe_gate:
            BK = triton.next_power_of_2(K)
            chunk_precond_kda_fwd_kernel_intra_sub_chunk[(NT, NC, B * H)](
                q=q,
                k=k,
                k_precond=k_precond,
                g=gk,
                beta=beta,
                Aqk=Aqk,
                Akk=Akk_diag,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                T=T,
                H=H,
                K=K,
                BT=BT,
                BC=BC,
                BK=BK,
                GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.0) * RCP_LN2,
            )
        else:
            Aqk, Akk_diag = chunk_precond_kda_fwd_intra_token_parallel(
                q=q,
                k=k,
                k_precond=k_precond,
                gk=gk,
                beta=beta,
                Aqk=Aqk,
                Akk=Akk_diag,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_size=BT,
                sub_chunk_size=BC,
            )

        chunk_precond_kda_fwd_kernel_inter_solve_fused[(NT, B * H)](
            q=q,
            k=k,
            k_precond=k_precond,
            g=gk,
            beta=beta,
            Aqk=Aqk,
            Akk_diag=Akk_diag,
            Akk=Akk,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
            SOLVE_TRIL_DOT_PRECISION=solve_tril_precision,
            USE_SAFE_GATE=safe_gate,
        )

    w, u, _, kg = recompute_w_u_fwd(
        k=k,
        k_precond=k_precond,
        v=v,
        beta=beta,
        A=Akk,
        gk=gk,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    return w, u, kg, Aqk, Akk


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=nw, num_stages=ns)
        for nw in [1, 2, 4, 8]
        for ns in [2, 3, 4]
    ],
    key=["BK", "NC", "BT"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["B", "T"])
def chunk_precond_kda_bwd_kernel_intra(
    q,
    k,
    k_precond,
    g,
    beta,
    dAqk,
    dAkk,
    dq,
    dq2,
    dk,
    dk2,
    dk_precond,
    dk_precond2,
    dg,
    dg2,
    db,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SAFE_GATE: tl.constexpr = False,
    GATE_SHIFT: tl.constexpr = 2.0 * RCP_LN2,
    SAFE_GATE_DOT_PRECISION: tl.constexpr = "ieee",
):
    """Asymmetric intra-chunk backward kernel for Preconditioned KDA."""
    i_kc, i_t = unflatten_program_id_2d(tl.cdiv(K, BK) * NC)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    i_k = i_kc // NC
    i_i = i_kc % NC

    all_BT = B * T
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_i = tl.arange(0, BC)
    m_k = o_k < K
    o_ti = i_ti + o_i
    m_ti = o_ti < T
    m_tik = m_ti[:, None] & m_k[None, :]

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    k_precond += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    beta += bos * H + i_h
    dAqk += (bos * H + i_h) * BT
    dAkk += (bos * H + i_h) * BT
    dq += (bos * H + i_h) * K
    dq2 += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    dk2 += (bos * H + i_h) * K
    dk_precond += (bos * H + i_h) * K
    dk_precond2 += (bos * H + i_h) * K
    dg += (bos * H + i_h) * K
    dg2 += (bos * H + i_h) * K
    db += (i_k * all_BT + bos) * H + i_h

    b_g = tl.load(g + o_ti[:, None] * (H * K) + o_k[None, :], mask=m_tik, other=0.0).to(tl.float32)
    b_b = tl.load(beta + o_ti * H, mask=m_ti, other=0.0).to(tl.float32)
    b_gn_start = tl.load(g + i_ti * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)

    b_dq2 = tl.zeros([BC, BK], dtype=tl.float32)
    b_dk2 = tl.zeros([BC, BK], dtype=tl.float32)

    for i_j in range(0, i_i):
        o_cj = i_t * BT + i_j * BC + o_i
        m_cj = o_cj < T
        b_kp = tl.load(k_precond + o_cj[:, None] * (H * K) + o_k[None, :], mask=m_cj[:, None] & m_k[None, :], other=0.0).to(tl.float32)
        b_gk = tl.load(g + o_cj[:, None] * (H * K) + o_k[None, :], mask=m_cj[:, None] & m_k[None, :], other=0.0).to(tl.float32)
        b_kpg = b_kp * exp2(b_gn_start[None, :] - b_gk)
        b_dAqk = tl.load(dAqk + o_ti[:, None] * (H * BT) + (i_j * BC + o_i)[None, :], mask=m_ti[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
        b_dAkk = tl.load(dAkk + o_ti[:, None] * (H * BT) + (i_j * BC + o_i)[None, :], mask=m_ti[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
        b_dq2 = tl.dot(b_dAqk, b_kpg, b_dq2)
        b_dk2 = tl.dot(b_dAkk, b_kpg, b_dk2)

    b_gqn = exp2(b_g - b_gn_start[None, :])
    b_dq2 *= b_gqn
    b_dk2 *= b_gqn

    b_q = tl.load(q + o_ti[:, None] * (H * K) + o_k[None, :], mask=m_tik, other=0.0).to(tl.float32)
    b_k = tl.load(k + o_ti[:, None] * (H * K) + o_k[None, :], mask=m_tik, other=0.0).to(tl.float32)

    if SAFE_GATE:
        b_gn = tl.load(g + i_ti * H * K + o_k, mask=m_k, other=0.0)[None, :] - 0.5 * (BC - 1) * GATE_SHIFT
        b_kp_diag = tl.load(k_precond + o_ti[:, None] * (H * K) + o_k[None, :], mask=m_tik, other=0.0).to(tl.float32)
        b_dAqk_d = tl.load(dAqk + o_ti[:, None] * (H * BT) + (i_i * BC + o_i)[None, :], mask=m_ti[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
        b_dAkk_d = tl.load(dAkk + o_ti[:, None] * (H * BT) + (i_i * BC + o_i)[None, :], mask=m_ti[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
        m_i_d = (o_i[:, None] >= o_i[None, :]) & m_ti[:, None] & m_ti[None, :]
        b_dAqk_d = tl.where(m_i_d, b_dAqk_d, 0.0)
        b_dAkk_d = tl.where(m_i_d, b_dAkk_d, 0.0)
        b_g_d = tl.where(m_ti[:, None], b_g - b_gn, 0.0)
        exp_pos = tl.where(m_ti[:, None], exp2(b_g_d), 0.0)
        exp_neg = tl.where(m_ti[:, None], exp2(-b_g_d), 0.0)
        b_kp_exp = b_kp_diag * exp_neg
        b_dq2 += tl.dot(b_dAqk_d, b_kp_exp, input_precision=SAFE_GATE_DOT_PRECISION) * exp_pos
        b_dk2 += tl.dot(b_dAkk_d, b_kp_exp, input_precision=SAFE_GATE_DOT_PRECISION) * exp_pos
    else:
        o_dA = o_ti * (H * BT) + i_i * BC
        p_kpj = k_precond + i_ti * H * K + o_k
        p_gkj = g + i_ti * H * K + o_k
        for j in range(0, min(BC, T - i_ti)):
            b_dAqk_val = tl.load(dAqk + o_dA + j, mask=m_ti, other=0.0).to(tl.float32)
            b_dAkk_val = tl.load(dAkk + o_dA + j, mask=m_ti, other=0.0).to(tl.float32)
            b_kpj = tl.load(p_kpj, mask=m_k, other=0.0).to(tl.float32)
            b_gkj = tl.load(p_gkj, mask=m_k, other=0.0).to(tl.float32)
            m_ij = o_i[:, None] >= j
            b_kpgj = b_kpj[None, :] * exp2(b_g - b_gkj[None, :])
            b_dq2 += tl.where(m_ij, b_dAqk_val[:, None] * b_kpgj, 0.0)
            b_dk2 += tl.where(m_ij, b_dAkk_val[:, None] * b_kpgj, 0.0)
            p_kpj += H * K
            p_gkj += H * K

    b_db = tl.sum(b_dk2 * b_k, 1)
    tl.store(db + o_ti * H, b_db.to(db.dtype.element_ty), mask=m_ti)
    b_dk2 *= b_b[:, None]

    b_dg2 = b_q * b_dq2
    b_dq2 = b_dq2 + tl.load(dq + o_ti[:, None] * (H * K) + o_k[None, :], mask=m_tik, other=0.0)
    tl.store(dq2 + o_ti[:, None] * (H * K) + o_k[None, :], b_dq2.to(dq2.dtype.element_ty), mask=m_tik)

    tl.debug_barrier()
    b_dkt = tl.zeros([BC, BK], dtype=tl.float32)

    NC_actual = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC_actual - 1:
        b_gn_t = tl.load(g + (min(i_ti + BC, T) - 1) * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
        for i_j in range(i_i + 1, NC_actual):
            o_rj = i_t * BT + i_j * BC + o_i
            m_rj = o_rj < T
            m_rjk = m_rj[:, None] & m_k[None, :]
            b_b_row = tl.load(beta + o_rj * H, mask=m_rj, other=0.0).to(tl.float32)
            b_q_t = tl.load(q + o_rj[:, None] * (H * K) + o_k[None, :], mask=m_rjk, other=0.0).to(tl.float32)
            b_k_t = tl.load(k + o_rj[:, None] * (H * K) + o_k[None, :], mask=m_rjk, other=0.0).to(tl.float32)
            b_gk_t = tl.load(g + o_rj[:, None] * (H * K) + o_k[None, :], mask=m_rjk, other=0.0).to(tl.float32)
            m_dA_t = (o_i[:, None] < BC) & m_rj[None, :]
            b_dAqk_t = tl.load(dAqk + (i_i * BC + o_i)[:, None] + o_rj[None, :] * (H * BT), mask=m_dA_t, other=0.0).to(tl.float32)
            b_dAkk_t = tl.load(dAkk + (i_i * BC + o_i)[:, None] + o_rj[None, :] * (H * BT), mask=m_dA_t, other=0.0).to(tl.float32)
            b_gkn_t = tl.where(m_rj[:, None], exp2(b_gk_t - b_gn_t[None, :]), 0.0)
            b_dkt = tl.dot(b_dAqk_t, b_q_t * b_gkn_t, b_dkt)
            b_dkt = tl.dot(b_dAkk_t, b_k_t * b_gkn_t * b_b_row[:, None], b_dkt)
        b_dkt *= exp2(b_gn_t[None, :] - b_g)

    if SAFE_GATE:
        b_gn_t2 = tl.load(g + i_ti * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :] - 0.5 * (BC - 1) * GATE_SHIFT
        m_dA_kk = (o_i[:, None] < BC) & m_ti[None, :]
        b_dAqk_dk = tl.load(dAqk + (i_i * BC + o_i)[:, None] + o_ti[None, :] * (H * BT), mask=m_dA_kk, other=0.0).to(tl.float32)
        b_dAkk_dk = tl.load(dAkk + (i_i * BC + o_i)[:, None] + o_ti[None, :] * (H * BT), mask=m_dA_kk, other=0.0).to(tl.float32)
        m_i_kk = (o_i[:, None] <= o_i[None, :]) & m_ti[:, None] & m_ti[None, :]
        b_dAqk_dk = tl.where(m_i_kk, b_dAqk_dk, 0.0)
        b_dAkk_dk = tl.where(m_i_kk, b_dAkk_dk, 0.0)
        b_g_kk = tl.where(m_ti[:, None], b_g - b_gn_t2, 0.0)
        exp_pos_kk = tl.where(m_ti[:, None], exp2(b_g_kk), 0.0)
        exp_neg_kk = tl.where(m_ti[:, None], exp2(-b_g_kk), 0.0)
        b_dkt += tl.dot(b_dAqk_dk, b_q * exp_pos_kk, input_precision=SAFE_GATE_DOT_PRECISION) * exp_neg_kk
        b_dkt += tl.dot(b_dAkk_dk, b_k * b_b[:, None] * exp_pos_kk, input_precision=SAFE_GATE_DOT_PRECISION) * exp_neg_kk
    else:
        o_dA_t = i_ti * H * BT + i_i * BC + o_i
        p_qj = q + i_ti * H * K + o_k
        p_kj = k + i_ti * H * K + o_k
        p_gkj_t = g + i_ti * H * K + o_k
        p_bj = beta + i_ti * H
        for j in range(0, min(BC, T - i_ti)):
            b_dAqk_t = tl.load(dAqk + o_dA_t + j * H * BT).to(tl.float32)
            b_dAkk_t = tl.load(dAkk + o_dA_t + j * H * BT).to(tl.float32)
            b_qj = tl.load(p_qj, mask=m_k, other=0.0).to(tl.float32)
            b_kj = tl.load(p_kj, mask=m_k, other=0.0).to(tl.float32)
            b_gkj_t = tl.load(p_gkj_t, mask=m_k, other=0.0).to(tl.float32)
            b_bj = tl.load(p_bj).to(tl.float32)
            m_ij = o_i[:, None] <= j
            b_gkq_t = exp2(b_gkj_t[None, :] - b_g)
            b_dkt += tl.where(
                m_ij,
                (b_dAkk_t[:, None] * b_kj[None, :] * b_bj + b_dAqk_t[:, None] * b_qj[None, :]) * b_gkq_t,
                0.0,
            )
            p_qj += H * K
            p_kj += H * K
            p_gkj_t += H * K
            p_bj += H

    b_kp_local = tl.load(k_precond + o_ti[:, None] * (H * K) + o_k[None, :], mask=m_tik, other=0.0).to(tl.float32)
    b_dg2 += b_dk2 * b_k - b_dkt * b_kp_local + tl.load(dg + o_ti[:, None] * (H * K) + o_k[None, :], mask=m_tik, other=0.0)
    b_dk2 += tl.load(dk + o_ti[:, None] * (H * K) + o_k[None, :], mask=m_tik, other=0.0)
    b_dk_precond2 = b_dkt + tl.load(dk_precond + o_ti[:, None] * (H * K) + o_k[None, :], mask=m_tik, other=0.0)

    tl.store(dk2 + o_ti[:, None] * (H * K) + o_k[None, :], b_dk2.to(dk2.dtype.element_ty), mask=m_tik)
    tl.store(dk_precond2 + o_ti[:, None] * (H * K) + o_k[None, :], b_dk_precond2.to(dk_precond2.dtype.element_ty), mask=m_tik)
    tl.store(dg2 + o_ti[:, None] * (H * K) + o_k[None, :], b_dg2.to(dg2.dtype.element_ty), mask=m_tik)


def chunk_precond_kda_bwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    k_precond: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    dAqk: torch.Tensor,
    dAkk: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dk_precond: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
):
    """Asymmetric intra-chunk backward stage for Preconditioned KDA."""
    B, T, H, K = k.shape
    BT = chunk_size
    BC = min(16, BT)
    BK = min(32, triton.next_power_of_2(K))

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)
    NK = triton.cdiv(K, BK)

    dq2 = torch.empty_like(q)
    dk2 = torch.empty_like(k)
    dk_precond2 = torch.empty_like(k_precond)
    db2 = beta.new_empty(NK, *beta.shape, dtype=torch.float)
    dg2 = torch.empty_like(dg, dtype=torch.float)

    if NT > 0:
        chunk_precond_kda_bwd_kernel_intra[(NK * NC * NT, B * H)](
            q=q,
            k=k,
            k_precond=k_precond,
            g=g,
            beta=beta,
            dAqk=dAqk,
            dAkk=dAkk,
            dq=dq,
            dq2=dq2,
            dk=dk,
            dk2=dk2,
            dk_precond=dk_precond,
            dk_precond2=dk_precond2,
            dg=dg,
            dg2=dg2,
            db=db2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            B=B,
            T=T,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
            BK=BK,
            NC=NC,
            SAFE_GATE=safe_gate,
            GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.0) * RCP_LN2,
            SAFE_GATE_DOT_PRECISION=_safe_gate_dot_precision(k.device.index),
        )
        db_out = db2.sum(0).add_(db)
    else:
        db_out = db

    return dq2, dk2, dk_precond2, db_out, dg2
