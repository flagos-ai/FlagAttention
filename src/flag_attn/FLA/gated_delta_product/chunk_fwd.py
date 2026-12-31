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

"""Zero-interleave forward Triton kernels for Gated DeltaProduct."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets

from .ops import (
    DEFAULT_CHUNK_SIZE,
    RCP_LN2,
    exp2_f32,
    is_ascend,
    is_blackwell,
    load_g_dp_cumsum,
)

# Avoid Triton miscompilation of USE_G=False with num_warps=4 on Blackwell (sm_100)
# (upstream FLA #1594 / triton-lang/triton#12555).
_FWD_H_NUM_WARPS = [2] if is_blackwell() else [2, 4]
_IS_ASCEND = is_ascend()


@triton.jit
def _load_g_dp_raw_16(
    g_ptr,
    bos,
    i_h,
    c_start,
    T_dp,
    num_householder: tl.constexpr,
    H: tl.constexpr,
):
    o = tl.arange(0, 16)
    s = c_start + o
    m_s = s < T_dp
    t_idx = s // num_householder
    j_idx = s - t_idx * num_householder
    m_g = m_s & (j_idx == 0)
    raw = tl.load(g_ptr + (bos + t_idx) * H + i_h, mask=m_g, other=0.0).to(tl.float32) * RCP_LN2
    return raw, m_s


@triton.jit
def _inv_unit_tril_16(A_ii):
    """Exact inverse of (I + A_ii) for strictly lower-triangular 16x16 A_ii.

    Uses Neumann product (I + X)(I + X^2)(I + X^4)(I + X^8) with X = -A_ii,
    which is exact in 4 squaring stages because X^16 == 0.
    """
    o = tl.arange(0, 16)
    m_I = (o[:, None] == o[None, :]).to(tl.float32)
    X = -A_ii
    P = m_I + X
    X2 = tl.dot(X, X, allow_tf32=False)
    P = P + tl.dot(X2, P, allow_tf32=False)
    X4 = tl.dot(X2, X2, allow_tf32=False)
    P = P + tl.dot(X4, P, allow_tf32=False)
    X8 = tl.dot(X4, X4, allow_tf32=False)
    P = P + tl.dot(X8, P, allow_tf32=False)
    return P


@triton.jit
def _store_inv_16(
    A_inv_ptr,
    block,
    bos_dp,
    i_h,
    row0,
    col0,
    T_dp,
    H: tl.constexpr,
    BT: tl.constexpr,
):
    o = tl.arange(0, 16)
    r = row0 + o
    c = col0 + o
    m = (r[:, None] < T_dp) & (c[None, :] < BT)
    ptrs = A_inv_ptr + ((bos_dp + r) * H + i_h)[:, None] * BT + c[None, :]
    tl.store(ptrs, block.to(A_inv_ptr.dtype.element_ty), mask=m)


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=(
        [triton.Config({"BK": 32}, num_warps=4, num_stages=1)]
        if _IS_ASCEND
        else [
            triton.Config({"BK": BK}, num_warps=nw, num_stages=ns)
            for BK in [32, 64]
            for nw in [2, 4]
            for ns in [2, 3]
        ]
    ),
    key=["H", "K", "num_householder", "USE_G"],
)
@triton.jit(do_not_specialize=["T_dp"])
def gdp_fwd_kkt_solve_tril_64_kernel(
    k,
    g,
    beta,
    A_inv,
    cu_seqlens,
    chunk_indices_dp,
    T_dp,
    num_householder: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Fused KKT + 4x16 block triangular inversion in registers for BT=64.

    Eliminates both the explicit ``g_interleaved`` tensor and the intermediate
    ``A`` HBM round-trip before ``solve_tril``.
    """
    BT: tl.constexpr = 64
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n = tl.load(chunk_indices_dp + i_t * 2).to(tl.int64)
        i_t_local = tl.load(chunk_indices_dp + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        bos_dp = bos * num_householder
        T_dp = (eos - bos) * num_householder
    else:
        i_t_local = i_t
        T_tok = T_dp // num_householder
        bos = i_b * T_tok
        bos_dp = i_b * T_dp

    c0 = i_t_local * BT
    o16 = tl.arange(0, 16)
    s0 = c0 + o16
    s1 = c0 + 16 + o16
    s2 = c0 + 32 + o16
    s3 = c0 + 48 + o16
    m0 = s0 < T_dp
    m1 = s1 < T_dp
    m2 = s2 < T_dp
    m3 = s3 < T_dp

    k_base = k + (bos_dp * H + i_h) * K
    stride_k = H * K

    A00 = tl.zeros([16, 16], dtype=tl.float32)
    A11 = tl.zeros([16, 16], dtype=tl.float32)
    A22 = tl.zeros([16, 16], dtype=tl.float32)
    A33 = tl.zeros([16, 16], dtype=tl.float32)
    A10 = tl.zeros([16, 16], dtype=tl.float32)
    A20 = tl.zeros([16, 16], dtype=tl.float32)
    A21 = tl.zeros([16, 16], dtype=tl.float32)
    A30 = tl.zeros([16, 16], dtype=tl.float32)
    A31 = tl.zeros([16, 16], dtype=tl.float32)
    A32 = tl.zeros([16, 16], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        k0 = tl.load(k_base + s0[:, None] * stride_k + o_k[None, :], mask=m0[:, None] & m_k[None, :], other=0.0)
        k1 = tl.load(k_base + s1[:, None] * stride_k + o_k[None, :], mask=m1[:, None] & m_k[None, :], other=0.0)
        k2 = tl.load(k_base + s2[:, None] * stride_k + o_k[None, :], mask=m2[:, None] & m_k[None, :], other=0.0)
        k3 = tl.load(k_base + s3[:, None] * stride_k + o_k[None, :], mask=m3[:, None] & m_k[None, :], other=0.0)

        A00 = tl.dot(k0, tl.trans(k0), A00, allow_tf32=False)
        A11 = tl.dot(k1, tl.trans(k1), A11, allow_tf32=False)
        A22 = tl.dot(k2, tl.trans(k2), A22, allow_tf32=False)
        A33 = tl.dot(k3, tl.trans(k3), A33, allow_tf32=False)

        A10 = tl.dot(k1, tl.trans(k0), A10, allow_tf32=False)
        A20 = tl.dot(k2, tl.trans(k0), A20, allow_tf32=False)
        A21 = tl.dot(k2, tl.trans(k1), A21, allow_tf32=False)
        A30 = tl.dot(k3, tl.trans(k0), A30, allow_tf32=False)
        A31 = tl.dot(k3, tl.trans(k1), A31, allow_tf32=False)
        A32 = tl.dot(k3, tl.trans(k2), A32, allow_tf32=False)

    beta_base = beta + bos_dp * H + i_h
    b0 = tl.load(beta_base + s0 * H, mask=m0, other=0.0).to(tl.float32)
    b1 = tl.load(beta_base + s1 * H, mask=m1, other=0.0).to(tl.float32)
    b2 = tl.load(beta_base + s2 * H, mask=m2, other=0.0).to(tl.float32)
    b3 = tl.load(beta_base + s3 * H, mask=m3, other=0.0).to(tl.float32)

    A00 = A00 * b0[:, None]
    A11 = A11 * b1[:, None]
    A22 = A22 * b2[:, None]
    A33 = A33 * b3[:, None]
    A10 = A10 * b1[:, None]
    A20 = A20 * b2[:, None]
    A21 = A21 * b2[:, None]
    A30 = A30 * b3[:, None]
    A31 = A31 * b3[:, None]
    A32 = A32 * b3[:, None]

    m_strict = o16[:, None] > o16[None, :]
    m00 = m_strict & m0[:, None] & m0[None, :]
    m11 = m_strict & m1[:, None] & m1[None, :]
    m22 = m_strict & m2[:, None] & m2[None, :]
    m33 = m_strict & m3[:, None] & m3[None, :]
    m10 = m1[:, None] & m0[None, :]
    m20 = m2[:, None] & m0[None, :]
    m21 = m2[:, None] & m1[None, :]
    m30 = m3[:, None] & m0[None, :]
    m31 = m3[:, None] & m1[None, :]
    m32 = m3[:, None] & m2[None, :]

    if USE_G:
        r0, _ = _load_g_dp_raw_16(g, bos, i_h, c0, T_dp, num_householder, H)
        r1, _ = _load_g_dp_raw_16(g, bos, i_h, c0 + 16, T_dp, num_householder, H)
        r2, _ = _load_g_dp_raw_16(g, bos, i_h, c0 + 32, T_dp, num_householder, H)
        r3, _ = _load_g_dp_raw_16(g, bos, i_h, c0 + 48, T_dp, num_householder, H)
        g0 = tl.cumsum(r0, axis=0)
        off1 = tl.sum(r0, axis=0)
        g1 = off1 + tl.cumsum(r1, axis=0)
        off2 = off1 + tl.sum(r1, axis=0)
        g2 = off2 + tl.cumsum(r2, axis=0)
        off3 = off2 + tl.sum(r2, axis=0)
        g3 = off3 + tl.cumsum(r3, axis=0)

        A00 = tl.where(m00, A00 * exp2_f32(tl.where(m00, g0[:, None] - g0[None, :], 0.0)), 0.0)
        A11 = tl.where(m11, A11 * exp2_f32(tl.where(m11, g1[:, None] - g1[None, :], 0.0)), 0.0)
        A22 = tl.where(m22, A22 * exp2_f32(tl.where(m22, g2[:, None] - g2[None, :], 0.0)), 0.0)
        A33 = tl.where(m33, A33 * exp2_f32(tl.where(m33, g3[:, None] - g3[None, :], 0.0)), 0.0)

        A10 = tl.where(m10, A10 * exp2_f32(tl.where(m10, g1[:, None] - g0[None, :], 0.0)), 0.0)
        A20 = tl.where(m20, A20 * exp2_f32(tl.where(m20, g2[:, None] - g0[None, :], 0.0)), 0.0)
        A21 = tl.where(m21, A21 * exp2_f32(tl.where(m21, g2[:, None] - g1[None, :], 0.0)), 0.0)
        A30 = tl.where(m30, A30 * exp2_f32(tl.where(m30, g3[:, None] - g0[None, :], 0.0)), 0.0)
        A31 = tl.where(m31, A31 * exp2_f32(tl.where(m31, g3[:, None] - g1[None, :], 0.0)), 0.0)
        A32 = tl.where(m32, A32 * exp2_f32(tl.where(m32, g3[:, None] - g2[None, :], 0.0)), 0.0)
    else:
        A00 = tl.where(m00, A00, 0.0)
        A11 = tl.where(m11, A11, 0.0)
        A22 = tl.where(m22, A22, 0.0)
        A33 = tl.where(m33, A33, 0.0)
        A10 = tl.where(m10, A10, 0.0)
        A20 = tl.where(m20, A20, 0.0)
        A21 = tl.where(m21, A21, 0.0)
        A30 = tl.where(m30, A30, 0.0)
        A31 = tl.where(m31, A31, 0.0)
        A32 = tl.where(m32, A32, 0.0)

    M00 = _inv_unit_tril_16(A00)
    M11 = _inv_unit_tril_16(A11)
    M22 = _inv_unit_tril_16(A22)
    M33 = _inv_unit_tril_16(A33)

    M10 = -tl.dot(tl.dot(M11, A10, allow_tf32=False), M00, allow_tf32=False)
    M21 = -tl.dot(tl.dot(M22, A21, allow_tf32=False), M11, allow_tf32=False)
    M32 = -tl.dot(tl.dot(M33, A32, allow_tf32=False), M22, allow_tf32=False)
    M20 = -tl.dot(
        M22,
        tl.dot(A20, M00, allow_tf32=False) + tl.dot(A21, M10, allow_tf32=False),
        allow_tf32=False,
    )
    M31 = -tl.dot(
        M33,
        tl.dot(A31, M11, allow_tf32=False) + tl.dot(A32, M21, allow_tf32=False),
        allow_tf32=False,
    )
    M30 = -tl.dot(
        M33,
        tl.dot(A30, M00, allow_tf32=False)
        + tl.dot(A31, M10, allow_tf32=False)
        + tl.dot(A32, M20, allow_tf32=False),
        allow_tf32=False,
    )

    Z = tl.zeros([16, 16], dtype=tl.float32)
    _store_inv_16(A_inv, M00, bos_dp, i_h, c0, 0, T_dp, H, BT)
    _store_inv_16(A_inv, Z, bos_dp, i_h, c0, 16, T_dp, H, BT)
    _store_inv_16(A_inv, Z, bos_dp, i_h, c0, 32, T_dp, H, BT)
    _store_inv_16(A_inv, Z, bos_dp, i_h, c0, 48, T_dp, H, BT)

    _store_inv_16(A_inv, M10, bos_dp, i_h, c0 + 16, 0, T_dp, H, BT)
    _store_inv_16(A_inv, M11, bos_dp, i_h, c0 + 16, 16, T_dp, H, BT)
    _store_inv_16(A_inv, Z, bos_dp, i_h, c0 + 16, 32, T_dp, H, BT)
    _store_inv_16(A_inv, Z, bos_dp, i_h, c0 + 16, 48, T_dp, H, BT)

    _store_inv_16(A_inv, M20, bos_dp, i_h, c0 + 32, 0, T_dp, H, BT)
    _store_inv_16(A_inv, M21, bos_dp, i_h, c0 + 32, 16, T_dp, H, BT)
    _store_inv_16(A_inv, M22, bos_dp, i_h, c0 + 32, 32, T_dp, H, BT)
    _store_inv_16(A_inv, Z, bos_dp, i_h, c0 + 32, 48, T_dp, H, BT)

    _store_inv_16(A_inv, M30, bos_dp, i_h, c0 + 48, 0, T_dp, H, BT)
    _store_inv_16(A_inv, M31, bos_dp, i_h, c0 + 48, 16, T_dp, H, BT)
    _store_inv_16(A_inv, M32, bos_dp, i_h, c0 + 48, 32, T_dp, H, BT)
    _store_inv_16(A_inv, M33, bos_dp, i_h, c0 + 48, 48, T_dp, H, BT)


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=(
        [triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=1)]
        if _IS_ASCEND
        else [
            triton.Config({"BK": BK, "BV": BV}, num_warps=nw, num_stages=ns)
            for BK in [64]
            for BV in [64]
            for nw in [4]
            for ns in [2, 3]
        ]
    ),
    key=["H", "K", "V", "BT", "num_householder", "USE_G"],
)
@triton.jit(do_not_specialize=["T_dp"])
def gdp_fwd_wy_kernel(
    k,
    v,
    beta,
    g,
    A_inv,
    w,
    u,
    cu_seqlens,
    chunk_indices_dp,
    T_dp,
    num_householder: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Compute WY representation ``w = A_inv @ (k * beta * exp(g))`` and ``u = A_inv @ (v * beta)``."""
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n = tl.load(chunk_indices_dp + i_t * 2).to(tl.int64)
        i_t_local = tl.load(chunk_indices_dp + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        bos_dp = bos * num_householder
        T_dp = (eos - bos) * num_householder
    else:
        i_t_local = i_t
        T_tok = T_dp // num_householder
        bos = i_b * T_tok
        bos_dp = i_b * T_dp

    c0 = i_t_local * BT
    o_r = tl.arange(0, BT)
    o_s = c0 + o_r
    m_s = o_s < T_dp

    b_beta = tl.load(beta + (bos_dp + o_s) * H + i_h, mask=m_s, other=0.0).to(tl.float32)
    b_A = tl.load(
        A_inv + ((bos_dp + o_s) * H + i_h)[:, None] * BT + o_r[None, :],
        mask=m_s[:, None],
        other=0.0,
    )

    if USE_G:
        b_g = load_g_dp_cumsum(g, bos, i_h, c0, T_dp, num_householder, H, BT)
        b_beta_g = b_beta * exp2_f32(b_g)
    else:
        b_beta_g = b_beta

    v_base = v + (bos_dp * H + i_h) * V
    u_base = u + (bos_dp * H + i_h) * V
    stride_v = H * V
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_s[:, None] & (o_v[None, :] < V)
        b_v = tl.load(v_base + o_s[:, None] * stride_v + o_v[None, :], mask=m_v, other=0.0)
        b_vb = (b_v.to(tl.float32) * b_beta[:, None]).to(b_A.dtype)
        b_u = tl.dot(b_A, b_vb, allow_tf32=False)
        tl.store(u_base + o_s[:, None] * stride_v + o_v[None, :], b_u.to(u.dtype.element_ty), mask=m_v)

    k_base = k + (bos_dp * H + i_h) * K
    w_base = w + (bos_dp * H + i_h) * K
    stride_k = H * K
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_s[:, None] & (o_k[None, :] < K)
        b_k = tl.load(k_base + o_s[:, None] * stride_k + o_k[None, :], mask=m_k, other=0.0)
        b_kb = (b_k.to(tl.float32) * b_beta_g[:, None]).to(b_A.dtype)
        b_w = tl.dot(b_A, b_kb, allow_tf32=False)
        tl.store(w_base + o_s[:, None] * stride_k + o_k[None, :], b_w.to(w.dtype.element_ty), mask=m_k)


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "SAVE_NEW_VALUE": lambda args: args["v_new"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=(
        [triton.Config({"BV": 32}, num_warps=4, num_stages=1)]
        if _IS_ASCEND
        else [
            triton.Config({"BV": BV}, num_warps=nw, num_stages=ns)
            for nw in _FWD_H_NUM_WARPS
            for ns in [2, 3, 4]
            for BV in [32, 64]
        ]
    ),
    key=["H", "K", "V", "BT", "num_householder", "USE_G", "SAVE_EVERY_CHUNK"],
)
@triton.jit(do_not_specialize=["T_dp"])
def gdp_fwd_h_kernel(
    k,
    u,
    w,
    v_new,
    g,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T_dp,
    num_householder: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SAVE_EVERY_CHUNK: tl.constexpr,
):
    """Inter-chunk state recurrence with fused token-level ``g`` loading.

    When ``SAVE_EVERY_CHUNK=False`` (forward pass), stores ``h`` only at
    ``i_t % num_householder == 0`` (token chunk boundaries).
    When ``SAVE_EVERY_CHUNK=True`` (backward recompute), stores ``h`` at every
    DP chunk boundary for ``bwd_dqkwg``.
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
        bos_dp = bos * num_householder
        T_dp = (eos - bos) * num_householder
        NT = tl.cdiv(T_dp, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        T_tok = T_dp // num_householder
        bos = i_n * T_tok
        bos_dp = i_n * T_dp
        NT = tl.cdiv(T_dp, BT)
        if SAVE_EVERY_CHUNK:
            boh = i_n * NT
        else:
            boh = i_n * tl.cdiv(T_tok, BT)

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    h_base = h + (boh * H + i_h) * K * V
    u_base = u + (bos_dp * H + i_h) * V
    k_base = k + (bos_dp * H + i_h) * K
    w_base = w + (bos_dp * H + i_h) * K
    if SAVE_NEW_VALUE:
        v_new_base = v_new + (bos_dp * H + i_h) * V

    stride_v = H * V
    stride_h = H * K * V
    stride_k = H * K

    o_k1 = tl.arange(0, 64)
    o_k2 = 64 + tl.arange(0, 64)
    o_k3 = 128 + tl.arange(0, 64)
    o_k4 = 192 + tl.arange(0, 64)
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    m_h1 = (o_k1[:, None] < K) & m_v[None, :]
    m_h2 = (o_k2[:, None] < K) & m_v[None, :]
    m_h3 = (o_k3[:, None] < K) & m_v[None, :]
    m_h4 = (o_k4[:, None] < K) & m_v[None, :]

    if USE_INITIAL_STATE:
        h0_base = h0 + i_nh * K * V
        b_h1 += tl.load(h0_base + o_k1[:, None] * V + o_v[None, :], mask=m_h1, other=0.0).to(tl.float32)
        if K > 64:
            b_h2 += tl.load(h0_base + o_k2[:, None] * V + o_v[None, :], mask=m_h2, other=0.0).to(tl.float32)
        if K > 128:
            b_h3 += tl.load(h0_base + o_k3[:, None] * V + o_v[None, :], mask=m_h3, other=0.0).to(tl.float32)
        if K > 192:
            b_h4 += tl.load(h0_base + o_k4[:, None] * V + o_v[None, :], mask=m_h4, other=0.0).to(tl.float32)

    o_r = tl.arange(0, BT)
    for i_t in range(NT):
        i_t64 = i_t.to(tl.int64)
        c0 = i_t64 * BT
        if SAVE_EVERY_CHUNK:
            p_h_off = i_t64 * stride_h
            tl.store(h_base + p_h_off + o_k1[:, None] * V + o_v[None, :], b_h1.to(h.dtype.element_ty), mask=m_h1)
            if K > 64:
                tl.store(h_base + p_h_off + o_k2[:, None] * V + o_v[None, :], b_h2.to(h.dtype.element_ty), mask=m_h2)
            if K > 128:
                tl.store(h_base + p_h_off + o_k3[:, None] * V + o_v[None, :], b_h3.to(h.dtype.element_ty), mask=m_h3)
            if K > 192:
                tl.store(h_base + p_h_off + o_k4[:, None] * V + o_v[None, :], b_h4.to(h.dtype.element_ty), mask=m_h4)
        else:
            # Use predicated stores instead of an empty-else `if` to avoid FlagTree
            # Iluvatar UpdateAsyncWaitCount assertions inside pipelined loops.
            m_save = (i_t % num_householder) == 0
            p_h_off = (i_t64 // num_householder) * stride_h
            tl.store(
                h_base + p_h_off + o_k1[:, None] * V + o_v[None, :],
                b_h1.to(h.dtype.element_ty),
                mask=m_h1 & m_save,
            )
            if K > 64:
                tl.store(
                    h_base + p_h_off + o_k2[:, None] * V + o_v[None, :],
                    b_h2.to(h.dtype.element_ty),
                    mask=m_h2 & m_save,
                )
            if K > 128:
                tl.store(
                    h_base + p_h_off + o_k3[:, None] * V + o_v[None, :],
                    b_h3.to(h.dtype.element_ty),
                    mask=m_h3 & m_save,
                )
            if K > 192:
                tl.store(
                    h_base + p_h_off + o_k4[:, None] * V + o_v[None, :],
                    b_h4.to(h.dtype.element_ty),
                    mask=m_h4 & m_save,
                )

        o_s = c0 + o_r
        m_s = o_s < T_dp
        m_vv = m_s[:, None] & m_v[None, :]

        b_wh = tl.zeros([BT, BV], dtype=tl.float32)
        b_w = tl.load(
            w_base + o_s[:, None] * stride_k + o_k1[None, :],
            mask=m_s[:, None] & (o_k1[None, :] < K),
            other=0.0,
        )
        b_wh = tl.dot(b_w, b_h1.to(b_w.dtype), b_wh, allow_tf32=False)
        if K > 64:
            b_w = tl.load(
                w_base + o_s[:, None] * stride_k + o_k2[None, :],
                mask=m_s[:, None] & (o_k2[None, :] < K),
                other=0.0,
            )
            b_wh = tl.dot(b_w, b_h2.to(b_w.dtype), b_wh, allow_tf32=False)
        if K > 128:
            b_w = tl.load(
                w_base + o_s[:, None] * stride_k + o_k3[None, :],
                mask=m_s[:, None] & (o_k3[None, :] < K),
                other=0.0,
            )
            b_wh = tl.dot(b_w, b_h3.to(b_w.dtype), b_wh, allow_tf32=False)
        if K > 192:
            b_w = tl.load(
                w_base + o_s[:, None] * stride_k + o_k4[None, :],
                mask=m_s[:, None] & (o_k4[None, :] < K),
                other=0.0,
            )
            b_wh = tl.dot(b_w, b_h4.to(b_w.dtype), b_wh, allow_tf32=False)

        b_v_new = tl.load(u_base + o_s[:, None] * stride_v + o_v[None, :], mask=m_vv, other=0.0).to(tl.float32) - b_wh
        if SAVE_NEW_VALUE:
            tl.store(
                v_new_base + o_s[:, None] * stride_v + o_v[None, :],
                b_v_new.to(v_new.dtype.element_ty),
                mask=m_vv,
            )

        if USE_G:
            b_g = load_g_dp_cumsum(g, bos, i_h, c0, T_dp, num_householder, H, BT)
            last_r = tl.minimum(T_dp - c0, BT) - 1
            b_g_last = tl.sum(tl.where(o_r == last_r, b_g, 0.0), axis=0)
            b_v_new = b_v_new * tl.where(m_s, exp2_f32(tl.where(m_s, b_g_last - b_g, 0.0)), 0.0)[:, None]
            b_g_last_exp = exp2_f32(b_g_last)
            b_h1 = b_h1 * b_g_last_exp
            if K > 64:
                b_h2 = b_h2 * b_g_last_exp
            if K > 128:
                b_h3 = b_h3 * b_g_last_exp
            if K > 192:
                b_h4 = b_h4 * b_g_last_exp

        b_v_cast = b_v_new.to(k.dtype.element_ty)
        b_k = tl.load(
            k_base + o_k1[:, None] + o_s[None, :] * stride_k,
            mask=(o_k1[:, None] < K) & m_s[None, :],
            other=0.0,
        )
        b_h1 = tl.dot(b_k, b_v_cast, b_h1, allow_tf32=False)
        if K > 64:
            b_k = tl.load(
                k_base + o_k2[:, None] + o_s[None, :] * stride_k,
                mask=(o_k2[:, None] < K) & m_s[None, :],
                other=0.0,
            )
            b_h2 = tl.dot(b_k, b_v_cast, b_h2, allow_tf32=False)
        if K > 128:
            b_k = tl.load(
                k_base + o_k3[:, None] + o_s[None, :] * stride_k,
                mask=(o_k3[:, None] < K) & m_s[None, :],
                other=0.0,
            )
            b_h3 = tl.dot(b_k, b_v_cast, b_h3, allow_tf32=False)
        if K > 192:
            b_k = tl.load(
                k_base + o_k4[:, None] + o_s[None, :] * stride_k,
                mask=(o_k4[:, None] < K) & m_s[None, :],
                other=0.0,
            )
            b_h4 = tl.dot(b_k, b_v_cast, b_h4, allow_tf32=False)

    if STORE_FINAL_STATE:
        ht_base = ht + i_nh * K * V
        tl.store(ht_base + o_k1[:, None] * V + o_v[None, :], b_h1.to(ht.dtype.element_ty), mask=m_h1)
        if K > 64:
            tl.store(ht_base + o_k2[:, None] * V + o_v[None, :], b_h2.to(ht.dtype.element_ty), mask=m_h2)
        if K > 128:
            tl.store(ht_base + o_k3[:, None] * V + o_v[None, :], b_h3.to(ht.dtype.element_ty), mask=m_h3)
        if K > 192:
            tl.store(ht_base + o_k4[:, None] * V + o_v[None, :], b_h4.to(ht.dtype.element_ty), mask=m_h4)


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=(
        [triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=1)]
        if _IS_ASCEND
        else [
            triton.Config({"BK": BK, "BV": BV}, num_warps=nw, num_stages=ns)
            for BK in [64]
            for BV in [64]
            for nw in [2, 4]
            for ns in [2, 3]
        ]
    ),
    key=["H", "K", "V", "BT", "num_householder", "USE_G"],
)
@triton.jit(do_not_specialize=["T"])
def gdp_fwd_o_kernel(
    q,
    k,
    v_new,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    num_householder: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Compute final outputs in token chunk space with on-the-fly token ``g`` cumsum."""
    pid0 = tl.program_id(0).to(tl.int64)
    n_v = tl.cdiv(V, BV)
    i_v = pid0 % n_v
    i_t = pid0 // n_v
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t_local = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_t_local = i_t
        i_tg = i_b * NT + i_t
        bos = i_b * T

    q_base = q + (bos * H + i_h) * K
    k_base = k + (bos * num_householder * H + i_h) * K
    v_base = v_new + (bos * num_householder * H + i_h) * V
    o_base = o + (bos * H + i_h) * V
    h_base = h + (i_tg * H + i_h) * K * V

    o_t = i_t_local * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    m_t = o_t < T
    m_v = m_t[:, None] & (o_v[None, :] < V)
    b_o = tl.zeros([BT, BV], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_q = m_t[:, None] & (o_k[None, :] < K)
        m_h = (o_k[:, None] < K) & (o_v[None, :] < V)
        b_q = tl.load(q_base + o_t[:, None] * (H * K) + o_k[None, :], mask=m_q, other=0.0)
        b_h = tl.load(h_base + o_k[:, None] * V + o_v[None, :], mask=m_h, other=0.0)
        b_o = tl.dot(b_q, b_h.to(b_q.dtype), b_o, allow_tf32=False)

    m_A = (o_t[:, None] >= o_t[None, :]) & m_t[:, None] & m_t[None, :]
    if USE_G:
        b_g_raw = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32) * RCP_LN2
        b_g = tl.cumsum(b_g_raw, axis=0)
        b_m = tl.where(m_A, exp2_f32(tl.where(m_A, b_g[:, None] - b_g[None, :], 0.0)), 0.0)
        b_o = b_o * exp2_f32(b_g)[:, None]
    else:
        b_m = m_A.to(tl.float32)

    b_o = b_o * scale
    b_m = b_m * scale

    stride_k_tok = num_householder * H * K
    stride_v_tok = num_householder * H * V
    for i_dp in range(num_householder):
        b_A = tl.zeros([BT, BT], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_q = m_t[:, None] & (o_k[None, :] < K)
            m_k = (o_k[:, None] < K) & m_t[None, :]
            b_q = tl.load(q_base + o_t[:, None] * (H * K) + o_k[None, :], mask=m_q, other=0.0)
            b_k = tl.load(
                k_base + i_dp * H * K + o_k[:, None] + o_t[None, :] * stride_k_tok,
                mask=m_k,
                other=0.0,
            )
            b_A = tl.dot(b_q, b_k, b_A, allow_tf32=False)
        b_A = b_A * b_m
        b_v = tl.load(
            v_base + i_dp * H * V + o_t[:, None] * stride_v_tok + o_v[None, :],
            mask=m_v,
            other=0.0,
        )
        b_o = tl.dot(b_A.to(b_v.dtype), b_v, b_o, allow_tf32=False)

    tl.store(o_base + o_t[:, None] * (H * V) + o_v[None, :], b_o.to(o.dtype.element_ty), mask=m_v)


def chunk_gated_delta_product_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    scale: float,
    num_householder: int,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Run zero-interleave forward pass; returns ``(o, A_inv, final_state, chunk_indices, chunk_indices_dp)``."""
    assert chunk_size == 64, "Current fused KKT+solve_tril kernel requires chunk_size == 64."
    B, T, H, K = q.shape
    V = v.shape[-1]
    T_dp = T * num_householder
    BT = chunk_size

    chunk_indices = None
    chunk_indices_dp = None
    if cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT, cu_seqlens_cpu=cu_seqlens_cpu)
        cu_seqlens_dp = cu_seqlens * num_householder
        cu_seqlens_cpu_dp = cu_seqlens_cpu * num_householder if cu_seqlens_cpu is not None else None
        chunk_indices_dp = prepare_chunk_indices(cu_seqlens_dp, BT, cu_seqlens_cpu=cu_seqlens_cpu_dp)
        N = cu_seqlens.numel() - 1
        NT_tok = len(chunk_indices)
        NT_dp = len(chunk_indices_dp)
        chunk_offsets_tok = prepare_chunk_offsets(cu_seqlens, BT)
        BH = H
    else:
        cu_seqlens_dp = None
        N = B
        NT_tok = triton.cdiv(T, BT)
        NT_dp = triton.cdiv(T_dp, BT)
        chunk_offsets_tok = None
        BH = B * H

    A_inv = torch.empty(B, T_dp, H, BT, dtype=k.dtype, device=k.device)
    gdp_fwd_kkt_solve_tril_64_kernel[(NT_dp, BH)](
        k=k,
        g=g,
        beta=beta,
        A_inv=A_inv,
        cu_seqlens=cu_seqlens,
        chunk_indices_dp=chunk_indices_dp,
        T_dp=T_dp,
        num_householder=num_householder,
        H=H,
        K=K,
    )

    w = torch.empty_like(k)
    u = torch.empty_like(v)
    gdp_fwd_wy_kernel[(NT_dp, BH)](
        k=k,
        v=v,
        beta=beta,
        g=g,
        A_inv=A_inv,
        w=w,
        u=u,
        cu_seqlens=cu_seqlens,
        chunk_indices_dp=chunk_indices_dp,
        T_dp=T_dp,
        num_householder=num_householder,
        H=H,
        K=K,
        V=V,
        BT=BT,
    )

    h = k.new_empty(B, NT_tok, H, K, V)
    final_state = k.new_empty(N, H, K, V, dtype=torch.float32) if output_final_state else None
    v_new = torch.empty_like(u)

    def grid_h(meta):
        return (triton.cdiv(V, meta["BV"]) * N * H,)

    gdp_fwd_h_kernel[grid_h](
        k=k,
        u=u,
        w=w,
        v_new=v_new,
        g=g,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets_tok,
        T_dp=T_dp,
        num_householder=num_householder,
        H=H,
        K=K,
        V=V,
        BT=BT,
        SAVE_EVERY_CHUNK=False,
    )

    o = torch.empty(B, T, H, V, dtype=q.dtype, device=q.device)

    def grid_o(meta):
        return (triton.cdiv(V, meta["BV"]) * NT_tok, BH)

    gdp_fwd_o_kernel[grid_o](
        q=q,
        k=k,
        v_new=v_new,
        h=h,
        g=g,
        o=o,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        num_householder=num_householder,
        H=H,
        K=K,
        V=V,
        BT=BT,
    )
    return o, A_inv, final_state, chunk_indices, chunk_indices_dp
