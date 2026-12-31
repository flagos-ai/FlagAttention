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

"""Internal ATK diagonal second-moment preconditioner stage for Preconditioned KDA.

This module is intentionally private (`_atk.py`) and is NOT registered as a
standalone public operator. It implements:

    A_t = exp(g_atk) * A_{t-1} + beta_atk * k^2
    ell = log(A_t + eps)
    r = ell - log_atk_scale
    s = r / (1 + |r|)
    M = exp(-log(x) * s)
    k_precond = k * M
"""

from __future__ import annotations

import math
import os

import torch
import triton
import triton.language as tl

from ._common import get_max_num_splits, prepare_chunk_indices, prepare_lens


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["T"])
def _forward_chunk_summary(
    k,
    beta,
    log_g,
    a,
    sa,
    cu_seqlens,
    chunk_indices,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    CHUNK_LEN: tl.constexpr,
    k_stride_b,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    beta_stride_b,
    beta_stride_t,
    beta_stride_h,
    log_g_stride_b,
    log_g_stride_t,
    log_g_stride_h,
    a_stride_b,
    a_stride_c,
    a_stride_h,
    a_stride_d,
    sa_stride_b,
    sa_stride_c,
    sa_stride_h,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    chunk_id = tl.program_id(2).to(tl.int64)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        chunk_id = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        b = i_n.to(tl.int64)
    else:
        b = tl.program_id(0).to(tl.int64)
        bos = 0

    if h >= H or chunk_id * CHUNK_LEN >= T:
        return

    T_range = chunk_id * CHUNK_LEN + tl.arange(0, CHUNK_LEN)
    mask_T = T_range < T

    if IS_VARLEN:
        beta_ptr = beta + (bos + T_range) * beta_stride_t + h * beta_stride_h
        log_g_ptr = log_g + (bos + T_range) * log_g_stride_t + h * log_g_stride_h
    else:
        beta_ptr = beta + b * beta_stride_b + T_range * beta_stride_t + h * beta_stride_h
        log_g_ptr = log_g + b * log_g_stride_b + T_range * log_g_stride_t + h * log_g_stride_h

    beta_val = tl.load(beta_ptr, mask=mask_T, other=0.0).to(tl.float32)
    log_g_val = tl.load(log_g_ptr, mask=mask_T, other=0.0).to(tl.float32)

    sa_val = tl.sum(log_g_val)
    decays = tl.exp(sa_val - tl.cumsum(log_g_val))

    for i_k in range(tl.cdiv(D, BK)):
        D_range = i_k * BK + tl.arange(0, BK)
        mask_D = D_range < D

        if IS_VARLEN:
            k_ptr = k + (bos + T_range)[:, None] * k_stride_t + h * k_stride_h + D_range[None, :] * k_stride_d
        else:
            k_ptr = k + b * k_stride_b + T_range[:, None] * k_stride_t + h * k_stride_h + D_range[None, :] * k_stride_d

        k_val = tl.load(k_ptr, mask=mask_T[:, None] & mask_D[None, :], other=0.0).to(tl.float32)
        U = beta_val[:, None] * (k_val * k_val)
        a_val = tl.sum(decays[:, None] * U, 0)

        a_ptr = a + b * a_stride_b + h * a_stride_h + chunk_id * a_stride_c + D_range * a_stride_d
        tl.store(a_ptr, a_val, mask=mask_D)

    sa_ptr = sa + b * sa_stride_b + h * sa_stride_h + chunk_id * sa_stride_c
    tl.store(sa_ptr, sa_val)


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def _forward_pass_chunks(
    a,
    sa,
    ac,
    h0,
    cu_seqlens,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    CHUNK_LEN: tl.constexpr,
    a_stride_b,
    a_stride_c,
    a_stride_h,
    a_stride_d,
    sa_stride_b,
    sa_stride_c,
    sa_stride_h,
    ac_stride_b,
    ac_stride_c,
    ac_stride_h,
    ac_stride_d,
    BK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_nh = tl.program_id(0).to(tl.int64)
    if IS_VARLEN:
        i_n = i_nh // H
        h = i_nh % H
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        b = i_n.to(tl.int64)
    else:
        b = i_nh // H
        h = i_nh % H
        if b >= B:
            return
    if h >= H:
        return

    N_chunks = tl.cdiv(T, CHUNK_LEN)
    for i_k in range(tl.cdiv(D, BK)):
        D_range = i_k * BK + tl.arange(0, BK)
        D_mask = D_range < D
        sa_ptr = sa + b * sa_stride_b + h * sa_stride_h
        a_ptr = a + b * a_stride_b + h * a_stride_h + D_range * a_stride_d
        ac_ptr = ac + b * ac_stride_b + h * ac_stride_h + D_range * ac_stride_d

        if USE_INITIAL_STATE:
            ac_val = tl.load(h0 + i_nh * D + D_range, mask=D_mask, other=0.0).to(tl.float32)
        else:
            ac_val = tl.zeros([BK], dtype=tl.float32)

        for _ in tl.range(N_chunks):
            a_val = tl.load(a_ptr, mask=D_mask, other=0.0).to(tl.float32)
            sa_val = tl.load(sa_ptr).to(tl.float32)
            ac_val = tl.exp(sa_val) * ac_val + a_val
            tl.store(ac_ptr, ac_val, mask=D_mask)
            sa_ptr += sa_stride_c
            a_ptr += a_stride_c
            ac_ptr += ac_stride_c


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def _forward_chunk_out(
    k,
    beta,
    log_g,
    ac,
    h0,
    k_precond,
    log_atk_scale,
    logx,
    eps,
    cu_seqlens,
    chunk_indices,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    CHUNK_LEN: tl.constexpr,
    k_stride_b,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    beta_stride_b,
    beta_stride_t,
    beta_stride_h,
    log_g_stride_b,
    log_g_stride_t,
    log_g_stride_h,
    ac_stride_b,
    ac_stride_c,
    ac_stride_h,
    ac_stride_d,
    kp_stride_b,
    kp_stride_t,
    kp_stride_h,
    kp_stride_d,
    BK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    chunk_id = tl.program_id(2).to(tl.int64)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        chunk_id = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        b = i_n.to(tl.int64)
    else:
        b = tl.program_id(0).to(tl.int64)
        bos = 0

    if h >= H or chunk_id * CHUNK_LEN >= T:
        return

    T_range = chunk_id * CHUNK_LEN + tl.arange(0, CHUNK_LEN)
    mask_T = T_range < T
    C_range = tl.arange(0, CHUNK_LEN)

    if IS_VARLEN:
        beta_ptr = beta + (bos + T_range) * beta_stride_t + h * beta_stride_h
        log_g_ptr = log_g + (bos + T_range) * log_g_stride_t + h * log_g_stride_h
    else:
        beta_ptr = beta + b * beta_stride_b + T_range * beta_stride_t + h * beta_stride_h
        log_g_ptr = log_g + b * log_g_stride_b + h * log_g_stride_h + log_g_stride_t * T_range

    beta_val = tl.load(beta_ptr, mask=mask_T, other=0.0).to(tl.float32)
    log_g_val = tl.load(log_g_ptr, mask=mask_T, other=0.0).to(tl.float32)
    g_val = tl.exp(log_g_val)

    la_cumsum = tl.cumsum(log_g_val)
    la_cumsum_roll = la_cumsum - log_g_val
    # Inline diff_M and keep intermediate lifetime minimal for 192KB UB targets.
    m_strict = C_range[:, None] > C_range[None, :]
    M = tl.where(m_strict, tl.exp(tl.where(m_strict, la_cumsum_roll[:, None] - la_cumsum[None, :], 0.0)), 0.0)
    base_decays = tl.exp(la_cumsum_roll * (C_range > 0).to(tl.float32))
    center = tl.load(log_atk_scale + h).to(tl.float32)

    for i_k in range(tl.cdiv(D, BK)):
        D_range = i_k * BK + tl.arange(0, BK)
        mask_D = D_range < D

        if IS_VARLEN:
            k_ptr = k + (bos + T_range)[:, None] * k_stride_t + h * k_stride_h + D_range[None, :] * k_stride_d
            kp_ptr = k_precond + (bos + T_range)[:, None] * kp_stride_t + h * kp_stride_h + D_range[None, :] * kp_stride_d
        else:
            k_ptr = k + b * k_stride_b + h * k_stride_h + (k_stride_t * T_range)[:, None] + k_stride_d * D_range[None, :]
            kp_ptr = (
                k_precond
                + b * kp_stride_b
                + h * kp_stride_h
                + (kp_stride_t * T_range)[:, None]
                + kp_stride_d * D_range[None, :]
            )

        k_val = tl.load(k_ptr, mask=mask_T[:, None] & mask_D[None, :], other=0.0).to(tl.float32)
        U = beta_val[:, None] * (k_val * k_val)

        if chunk_id == 0:
            if USE_INITIAL_STATE:
                ac_val = tl.load(h0 + (b * H + h) * D + D_range, mask=mask_D, other=0.0).to(tl.float32)
            else:
                ac_val = tl.zeros([BK], dtype=tl.float32)
        else:
            ac_ptr = ac + b * ac_stride_b + h * ac_stride_h + (chunk_id - 1) * ac_stride_c + D_range * ac_stride_d
            ac_val = tl.load(ac_ptr, mask=mask_D, other=0.0).to(tl.float32)

        raw_state = base_decays[:, None] * ac_val[None, :] + tl.dot(M, U)
        A_t = g_val[:, None] * raw_state + U

        ell = tl.log(A_t + eps)
        r = ell - center
        s = r / (1.0 + tl.abs(r))
        M_precond = tl.exp(-logx * s)
        tl.store(kp_ptr, (k_val * M_precond).to(k_precond.dtype.element_ty), mask=mask_T[:, None] & mask_D[None, :])


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def _forward_chunk_out_subchunk(
    k,
    beta,
    log_g,
    ac,
    h0,
    k_precond,
    log_atk_scale,
    logx,
    eps,
    cu_seqlens,
    chunk_indices,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    CHUNK_LEN: tl.constexpr,
    k_stride_b,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    beta_stride_b,
    beta_stride_t,
    beta_stride_h,
    log_g_stride_b,
    log_g_stride_t,
    log_g_stride_h,
    ac_stride_b,
    ac_stride_c,
    ac_stride_h,
    ac_stride_d,
    kp_stride_b,
    kp_stride_t,
    kp_stride_h,
    kp_stride_d,
    BK: tl.constexpr,
    BC: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """UB-safe sub-chunk (BC=16) ATK output kernel avoiding [64, 64] matrices."""
    i_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    chunk_id = tl.program_id(2).to(tl.int64)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        chunk_id = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        b = i_n.to(tl.int64)
    else:
        b = tl.program_id(0).to(tl.int64)
        bos = 0

    if h >= H or chunk_id * CHUNK_LEN >= T:
        return

    o_c = tl.arange(0, BC)
    m_strict = o_c[:, None] > o_c[None, :]
    center = tl.load(log_atk_scale + h).to(tl.float32)

    for i_k in range(tl.cdiv(D, BK)):
        D_range = i_k * BK + tl.arange(0, BK)
        mask_D = D_range < D
        if chunk_id == 0:
            if USE_INITIAL_STATE:
                cur_ac = tl.load(h0 + (b * H + h) * D + D_range, mask=mask_D, other=0.0).to(tl.float32)
            else:
                cur_ac = tl.zeros([BK], dtype=tl.float32)
        else:
            ac_ptr = ac + b * ac_stride_b + h * ac_stride_h + (chunk_id - 1) * ac_stride_c + D_range * ac_stride_d
            cur_ac = tl.load(ac_ptr, mask=mask_D, other=0.0).to(tl.float32)

        for i_s in range(tl.cdiv(CHUNK_LEN, BC)):
            T_range = chunk_id * CHUNK_LEN + i_s * BC + o_c
            mask_T = T_range < T
            if IS_VARLEN:
                beta_ptr = beta + (bos + T_range) * beta_stride_t + h * beta_stride_h
                log_g_ptr = log_g + (bos + T_range) * log_g_stride_t + h * log_g_stride_h
                k_ptr = k + (bos + T_range)[:, None] * k_stride_t + h * k_stride_h + D_range[None, :] * k_stride_d
                kp_ptr = (
                    k_precond
                    + (bos + T_range)[:, None] * kp_stride_t
                    + h * kp_stride_h
                    + D_range[None, :] * kp_stride_d
                )
            else:
                beta_ptr = beta + b * beta_stride_b + T_range * beta_stride_t + h * beta_stride_h
                log_g_ptr = log_g + b * log_g_stride_b + h * log_g_stride_h + log_g_stride_t * T_range
                k_ptr = k + b * k_stride_b + h * k_stride_h + (k_stride_t * T_range)[:, None] + k_stride_d * D_range[None, :]
                kp_ptr = (
                    k_precond
                    + b * kp_stride_b
                    + h * kp_stride_h
                    + (kp_stride_t * T_range)[:, None]
                    + kp_stride_d * D_range[None, :]
                )

            beta_val = tl.load(beta_ptr, mask=mask_T, other=0.0).to(tl.float32)
            log_g_val = tl.load(log_g_ptr, mask=mask_T, other=0.0).to(tl.float32)
            g_val = tl.exp(log_g_val)
            cs = tl.cumsum(log_g_val)
            cs_roll = cs - log_g_val
            M16 = tl.where(m_strict, tl.exp(tl.where(m_strict, cs_roll[:, None] - cs[None, :], 0.0)), 0.0)
            base_decays = tl.exp(cs_roll * (o_c > 0).to(tl.float32))

            k_val = tl.load(k_ptr, mask=mask_T[:, None] & mask_D[None, :], other=0.0).to(tl.float32)
            U = beta_val[:, None] * (k_val * k_val)
            raw_state = base_decays[:, None] * cur_ac[None, :] + tl.dot(M16, U)
            A_t = g_val[:, None] * raw_state + U

            ell = tl.log(A_t + eps)
            r = ell - center
            s = r / (1.0 + tl.abs(r))
            M_precond = tl.exp(-logx * s)
            tl.store(kp_ptr, (k_val * M_precond).to(k_precond.dtype.element_ty), mask=mask_T[:, None] & mask_D[None, :])
            cur_ac = tl.sum(tl.where((o_c == (BC - 1))[:, None], A_t, 0.0), axis=0)


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def _atk_backward_chunk_out(
    k,
    log_g,
    beta,
    ac,
    h0,
    g_kp,
    gk_out,
    gg_out,
    gbeta_out,
    gac_prev,
    dh0,
    g_log_atk_scale_out,
    cu_seqlens,
    chunk_indices,
    log_atk_scale,
    logx,
    eps,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    CHUNK_LEN: tl.constexpr,
    k_stride_b,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    log_g_stride_b,
    log_g_stride_t,
    log_g_stride_h,
    beta_stride_b,
    beta_stride_t,
    beta_stride_h,
    ac_stride_b,
    ac_stride_c,
    ac_stride_h,
    ac_stride_d,
    gkp_stride_b,
    gkp_stride_t,
    gkp_stride_h,
    gkp_stride_d,
    gk_stride_b,
    gk_stride_t,
    gk_stride_h,
    gk_stride_d,
    gg_stride_b,
    gg_stride_t,
    gg_stride_h,
    gbeta_stride_b,
    gbeta_stride_t,
    gbeta_stride_h,
    gac_stride_b,
    gac_stride_c,
    gac_stride_h,
    gac_stride_d,
    BK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    chunk_id = tl.program_id(2).to(tl.int64)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        chunk_id = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        b = i_n.to(tl.int64)
    else:
        b = tl.program_id(0).to(tl.int64)
        i_n = b
        bos = 0

    if h >= H or chunk_id * CHUNK_LEN >= T:
        return

    T_range = chunk_id * CHUNK_LEN + tl.arange(0, CHUNK_LEN)
    mask_T = T_range < T
    C_range = tl.arange(0, CHUNK_LEN)

    if IS_VARLEN:
        log_g_ptr = log_g + h * log_g_stride_h + log_g_stride_t * (bos + T_range)
        beta_ptr = beta + h * beta_stride_h + beta_stride_t * (bos + T_range)
    else:
        log_g_ptr = log_g + b * log_g_stride_b + h * log_g_stride_h + log_g_stride_t * T_range
        beta_ptr = beta + b * beta_stride_b + h * beta_stride_h + beta_stride_t * T_range

    log_g_val = tl.load(log_g_ptr, mask=mask_T, other=0.0).to(tl.float32)
    beta_val = tl.load(beta_ptr, mask=mask_T, other=0.0).to(tl.float32)
    g_val = tl.exp(log_g_val)

    la_cumsum = tl.cumsum(log_g_val)
    la_cumsum_roll = la_cumsum - log_g_val
    m_strict = C_range[:, None] > C_range[None, :]
    diff_M = tl.where(m_strict, la_cumsum_roll[:, None] - la_cumsum[None, :], 0.0)
    M = tl.where(m_strict, tl.exp(diff_M), 0.0)

    base_decays = tl.exp(la_cumsum_roll * (C_range > 0).to(tl.float32))
    center = tl.load(log_atk_scale + h).to(tl.float32)

    gg_val = tl.zeros([CHUNK_LEN], dtype=tl.float32)
    gbeta_val = tl.zeros([CHUNK_LEN], dtype=tl.float32)
    g_center = tl.zeros([], dtype=tl.float32)
    gbase_decays = tl.zeros([CHUNK_LEN], dtype=tl.float32)
    gM = tl.zeros([CHUNK_LEN, CHUNK_LEN], dtype=tl.float32)

    for i_k in range(tl.cdiv(D, BK)):
        D_range = i_k * BK + tl.arange(0, BK)
        mask_D = D_range < D

        if IS_VARLEN:
            k_ptr = k + h * k_stride_h + (k_stride_t * (bos + T_range))[:, None] + k_stride_d * D_range[None, :]
            gkp_ptr = g_kp + h * gkp_stride_h + (gkp_stride_t * (bos + T_range))[:, None] + gkp_stride_d * D_range[None, :]
        else:
            k_ptr = k + b * k_stride_b + h * k_stride_h + (k_stride_t * T_range)[:, None] + k_stride_d * D_range[None, :]
            gkp_ptr = (
                g_kp
                + b * gkp_stride_b
                + h * gkp_stride_h
                + (gkp_stride_t * T_range)[:, None]
                + gkp_stride_d * D_range[None, :]
            )

        k_val = tl.load(k_ptr, mask=mask_T[:, None] & mask_D[None, :], other=0.0).to(tl.float32)
        gkp_val = tl.load(gkp_ptr, mask=mask_T[:, None] & mask_D[None, :], other=0.0).to(tl.float32)

        k_sq = k_val * k_val
        U = beta_val[:, None] * k_sq

        if chunk_id == 0:
            if USE_INITIAL_STATE:
                ac_val = tl.load(h0 + (i_n * H + h) * D + D_range, mask=mask_D, other=0.0).to(tl.float32)
            else:
                ac_val = tl.zeros([BK], dtype=tl.float32)
        else:
            ac_ptr = ac + b * ac_stride_b + h * ac_stride_h + (chunk_id - 1) * ac_stride_c + D_range * ac_stride_d
            ac_val = tl.load(ac_ptr, mask=mask_D, other=0.0).to(tl.float32)

        raw_state = base_decays[:, None] * ac_val[None, :] + tl.dot(M, U)
        A_t = g_val[:, None] * raw_state + U

        ell = tl.log(A_t + eps)
        r = ell - center
        one_plus_abs_r = 1.0 + tl.abs(r)
        s = r / one_plus_abs_r
        ds_dr = 1.0 / (one_plus_abs_r * one_plus_abs_r)
        M_mult = tl.exp(-logx * s)

        gk_val = gkp_val * M_mult
        gs = gkp_val * k_val * (-logx * M_mult)
        gr_local = gs * ds_dr
        g_center += -tl.sum(gr_local)
        gA_t = gr_local / (A_t + eps)
        graw_state = gA_t * g_val[:, None]
        gg_val += tl.sum(gA_t * raw_state, 1)
        gU = gA_t

        gU_from_M = tl.dot(tl.trans(M), graw_state)
        gk_sq = (gU + gU_from_M) * beta_val[:, None]
        gbeta_val += tl.sum(gU * k_sq, 1) + tl.sum(gU_from_M * k_sq, 1)
        gk_val += 2.0 * k_val * gk_sq

        gac_tile = tl.sum(graw_state * base_decays[:, None], 0)
        if chunk_id > 0:
            gac_ptr = gac_prev + i_n * gac_stride_b + h * gac_stride_h + (chunk_id - 1) * gac_stride_c + D_range * gac_stride_d
            tl.store(gac_ptr, gac_tile, mask=mask_D)
        elif USE_INITIAL_STATE:
            tl.store(dh0 + (i_n * H + h) * D + D_range, gac_tile, mask=mask_D)

        gbase_decays += tl.sum(graw_state * ac_val[None, :], 1)
        gM = tl.dot(graw_state, tl.trans(U), gM)

        if IS_VARLEN:
            gk_ptr = gk_out + (bos + T_range)[:, None] * gk_stride_t + h * gk_stride_h + D_range[None, :] * gk_stride_d
        else:
            gk_ptr = gk_out + b * gk_stride_b + T_range[:, None] * gk_stride_t + h * gk_stride_h + D_range[None, :] * gk_stride_d
        tl.store(gk_ptr, gk_val, mask=mask_T[:, None] & mask_D[None, :])

    glog_g_val = gg_val * g_val
    gbase_decays = gbase_decays * (C_range > 0)
    gla_cumsum_roll = gbase_decays * base_decays

    gM = tl.where(m_strict, gM, 0.0)
    ginner_sum = M * gM
    gla_cumsum_roll += tl.sum(ginner_sum, 1)
    # Adjoint of la_cumsum_roll = la_cumsum - log_g_val (eliminates [BT, BT] roll_mat)
    glog_g_val -= gla_cumsum_roll
    gla_cumsum = -tl.sum(ginner_sum, 0) + gla_cumsum_roll

    glog_g_val += tl.cumsum(gla_cumsum, reverse=True)

    if IS_VARLEN:
        gg_ptr = gg_out + (bos + T_range) * gg_stride_t + h * gg_stride_h
        gbeta_ptr = gbeta_out + (bos + T_range) * gbeta_stride_t + h * gbeta_stride_h
    else:
        gg_ptr = gg_out + b * gg_stride_b + T_range * gg_stride_t + h * gg_stride_h
        gbeta_ptr = gbeta_out + b * gbeta_stride_b + T_range * gbeta_stride_t + h * gbeta_stride_h

    tl.store(gg_ptr, glog_g_val, mask=mask_T)
    tl.store(gbeta_ptr, gbeta_val, mask=mask_T)
    tl.atomic_add(g_log_atk_scale_out + h, g_center)


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def _atk_backward_chunk_out_subchunk(
    k,
    log_g,
    beta,
    ac,
    h0,
    g_kp,
    gk_out,
    gg_out,
    gbeta_out,
    gac_prev,
    dh0,
    g_log_atk_scale_out,
    cu_seqlens,
    chunk_indices,
    log_atk_scale,
    logx,
    eps,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    CHUNK_LEN: tl.constexpr,
    k_stride_b,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    log_g_stride_b,
    log_g_stride_t,
    log_g_stride_h,
    beta_stride_b,
    beta_stride_t,
    beta_stride_h,
    ac_stride_b,
    ac_stride_c,
    ac_stride_h,
    ac_stride_d,
    gkp_stride_b,
    gkp_stride_t,
    gkp_stride_h,
    gkp_stride_d,
    gk_stride_b,
    gk_stride_t,
    gk_stride_h,
    gk_stride_d,
    gg_stride_b,
    gg_stride_t,
    gg_stride_h,
    gbeta_stride_b,
    gbeta_stride_t,
    gbeta_stride_h,
    gac_stride_b,
    gac_stride_c,
    gac_stride_h,
    gac_stride_d,
    BK: tl.constexpr,
    BC: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """UB-safe sub-chunk (BC=16) ATK backward kernel avoiding [64, 64] matrices."""
    i_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    chunk_id = tl.program_id(2).to(tl.int64)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        chunk_id = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        b = i_n.to(tl.int64)
    else:
        b = tl.program_id(0).to(tl.int64)
        i_n = b
        bos = 0

    if h >= H or chunk_id * CHUNK_LEN >= T:
        return

    o_c = tl.arange(0, BC)
    m_strict = o_c[:, None] > o_c[None, :]
    NC: tl.constexpr = CHUNK_LEN // BC
    center = tl.load(log_atk_scale + h).to(tl.float32)
    g_center = tl.zeros([], dtype=tl.float32)

    for i_k in range(tl.cdiv(D, BK)):
        D_range = i_k * BK + tl.arange(0, BK)
        mask_D = D_range < D

        if chunk_id == 0:
            if USE_INITIAL_STATE:
                ac_in = tl.load(h0 + (i_n * H + h) * D + D_range, mask=mask_D, other=0.0).to(tl.float32)
            else:
                ac_in = tl.zeros([BK], dtype=tl.float32)
        else:
            ac_ptr = ac + b * ac_stride_b + h * ac_stride_h + (chunk_id - 1) * ac_stride_c + D_range * ac_stride_d
            ac_in = tl.load(ac_ptr, mask=mask_D, other=0.0).to(tl.float32)

        gac_carry = tl.zeros([BK], dtype=tl.float32)
        for step in range(NC):
            i_s = NC - 1 - step
            t_start = chunk_id * CHUNK_LEN + i_s * BC
            if t_start < T:
                # Recompute sub-chunk entry state cur_ac via exact chunk summary.
                cur_ac = ac_in
                for j_s in range(i_s):
                    Tj = chunk_id * CHUNK_LEN + j_s * BC + o_c
                    m_Tj = Tj < T
                    if IS_VARLEN:
                        lg_j_ptr = log_g + (bos + Tj) * log_g_stride_t + h * log_g_stride_h
                        bt_j_ptr = beta + (bos + Tj) * beta_stride_t + h * beta_stride_h
                        k_j_ptr = k + (bos + Tj)[:, None] * k_stride_t + h * k_stride_h + D_range[None, :] * k_stride_d
                    else:
                        lg_j_ptr = log_g + b * log_g_stride_b + h * log_g_stride_h + log_g_stride_t * Tj
                        bt_j_ptr = beta + b * beta_stride_b + h * beta_stride_h + beta_stride_t * Tj
                        k_j_ptr = (
                            k + b * k_stride_b + h * k_stride_h + (k_stride_t * Tj)[:, None] + k_stride_d * D_range[None, :]
                        )
                    lg_j = tl.load(lg_j_ptr, mask=m_Tj, other=0.0).to(tl.float32)
                    bt_j = tl.load(bt_j_ptr, mask=m_Tj, other=0.0).to(tl.float32)
                    k_j = tl.load(k_j_ptr, mask=m_Tj[:, None] & mask_D[None, :], other=0.0).to(tl.float32)
                    sa_j = tl.sum(lg_j)
                    dec_j = tl.exp(sa_j - tl.cumsum(lg_j))
                    U_j = bt_j[:, None] * (k_j * k_j)
                    cur_ac = tl.exp(sa_j) * cur_ac + tl.sum(dec_j[:, None] * U_j, 0)

                T_range = t_start + o_c
                mask_T = T_range < T
                if IS_VARLEN:
                    log_g_ptr = log_g + h * log_g_stride_h + log_g_stride_t * (bos + T_range)
                    beta_ptr = beta + h * beta_stride_h + beta_stride_t * (bos + T_range)
                    k_ptr = k + h * k_stride_h + (k_stride_t * (bos + T_range))[:, None] + k_stride_d * D_range[None, :]
                    gkp_ptr = (
                        g_kp + h * gkp_stride_h + (gkp_stride_t * (bos + T_range))[:, None] + gkp_stride_d * D_range[None, :]
                    )
                    gk_ptr = gk_out + (bos + T_range)[:, None] * gk_stride_t + h * gk_stride_h + D_range[None, :] * gk_stride_d
                    gg_ptr = gg_out + (bos + T_range) * gg_stride_t + h * gg_stride_h
                    gbeta_ptr = gbeta_out + (bos + T_range) * gbeta_stride_t + h * gbeta_stride_h
                else:
                    log_g_ptr = log_g + b * log_g_stride_b + h * log_g_stride_h + log_g_stride_t * T_range
                    beta_ptr = beta + b * beta_stride_b + h * beta_stride_h + beta_stride_t * T_range
                    k_ptr = k + b * k_stride_b + h * k_stride_h + (k_stride_t * T_range)[:, None] + k_stride_d * D_range[None, :]
                    gkp_ptr = (
                        g_kp + b * gkp_stride_b + h * gkp_stride_h + (gkp_stride_t * T_range)[:, None] + gkp_stride_d * D_range[None, :]
                    )
                    gk_ptr = gk_out + b * gk_stride_b + T_range[:, None] * gk_stride_t + h * gk_stride_h + D_range[None, :] * gk_stride_d
                    gg_ptr = gg_out + b * gg_stride_b + T_range * gg_stride_t + h * gg_stride_h
                    gbeta_ptr = gbeta_out + b * gbeta_stride_b + T_range * gbeta_stride_t + h * gbeta_stride_h

                log_g_val = tl.load(log_g_ptr, mask=mask_T, other=0.0).to(tl.float32)
                beta_val = tl.load(beta_ptr, mask=mask_T, other=0.0).to(tl.float32)
                g_val = tl.exp(log_g_val)
                cs = tl.cumsum(log_g_val)
                cs_roll = cs - log_g_val
                M16 = tl.where(m_strict, tl.exp(tl.where(m_strict, cs_roll[:, None] - cs[None, :], 0.0)), 0.0)
                base_decays = tl.exp(cs_roll * (o_c > 0).to(tl.float32))

                k_val = tl.load(k_ptr, mask=mask_T[:, None] & mask_D[None, :], other=0.0).to(tl.float32)
                gkp_val = tl.load(gkp_ptr, mask=mask_T[:, None] & mask_D[None, :], other=0.0).to(tl.float32)
                k_sq = k_val * k_val
                U = beta_val[:, None] * k_sq
                raw_state = base_decays[:, None] * cur_ac[None, :] + tl.dot(M16, U)
                A_t = g_val[:, None] * raw_state + U

                ell = tl.log(A_t + eps)
                r = ell - center
                one_plus_abs_r = 1.0 + tl.abs(r)
                s = r / one_plus_abs_r
                ds_dr = 1.0 / (one_plus_abs_r * one_plus_abs_r)
                M_mult = tl.exp(-logx * s)

                gk_val = gkp_val * M_mult
                gs = gkp_val * k_val * (-logx * M_mult)
                gr_local = gs * ds_dr
                g_center += -tl.sum(gr_local)
                gA_t = gr_local / (A_t + eps)
                if i_s < NC - 1:
                    gA_t += (o_c == (BC - 1))[:, None].to(tl.float32) * gac_carry[None, :]

                graw_state = gA_t * g_val[:, None]
                gg_val = tl.sum(gA_t * raw_state, 1)
                gU = gA_t
                gU_from_M = tl.dot(tl.trans(M16), graw_state)
                gU_tot = gU + gU_from_M
                gbeta_val = tl.sum(gU_tot * k_sq, 1)
                gk_val += 2.0 * k_val * gU_tot * beta_val[:, None]

                gac_carry = tl.sum(graw_state * base_decays[:, None], 0)
                gbase_decays = tl.sum(graw_state * cur_ac[None, :], 1) * (o_c > 0)
                gM = tl.where(m_strict, tl.dot(graw_state, tl.trans(U)), 0.0)
                ginner_sum = M16 * gM
                gcs_roll = gbase_decays * base_decays + tl.sum(ginner_sum, 1)
                glog_g_val = gg_val * g_val - gcs_roll
                gcs = -tl.sum(ginner_sum, 0) + gcs_roll
                glog_g_val += tl.cumsum(gcs, reverse=True)

                tl.store(gk_ptr, gk_val, mask=mask_T[:, None] & mask_D[None, :])
                tl.atomic_add(gg_ptr, glog_g_val, mask=mask_T)
                tl.atomic_add(gbeta_ptr, gbeta_val, mask=mask_T)

        if chunk_id > 0:
            gac_ptr = gac_prev + i_n * gac_stride_b + h * gac_stride_h + (chunk_id - 1) * gac_stride_c + D_range * gac_stride_d
            tl.store(gac_ptr, gac_carry, mask=mask_D)
        elif USE_INITIAL_STATE:
            tl.store(dh0 + (i_n * H + h) * D + D_range, gac_carry, mask=mask_D)

    tl.atomic_add(g_log_atk_scale_out + h, g_center)


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def _atk_backward_pass_chunks(
    a,
    sa,
    ac,
    h0,
    gac_from_out,
    ga,
    gsa,
    dh0,
    cu_seqlens,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    CHUNK_LEN: tl.constexpr,
    a_stride_b,
    a_stride_c,
    a_stride_h,
    a_stride_d,
    sa_stride_b,
    sa_stride_c,
    sa_stride_h,
    ac_stride_b,
    ac_stride_c,
    ac_stride_h,
    ac_stride_d,
    gac_stride_b,
    gac_stride_c,
    gac_stride_h,
    gac_stride_d,
    ga_stride_b,
    ga_stride_c,
    ga_stride_h,
    ga_stride_d,
    gsa_stride_b,
    gsa_stride_c,
    gsa_stride_h,
    BLOCK_D: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_nh = tl.program_id(0).to(tl.int64)
    if IS_VARLEN:
        i_n = i_nh // H
        h = i_nh % H
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        b = i_n.to(tl.int64)
    else:
        b = i_nh // H
        h = i_nh % H
        if b >= B:
            return
    if h >= H:
        return

    N_chunks = tl.cdiv(T, CHUNK_LEN)
    D_range = tl.arange(0, BLOCK_D)
    D_mask = D_range < D

    sa_ptr = sa + b * sa_stride_b + h * sa_stride_h + (N_chunks - 1) * sa_stride_c
    gac_ptr = gac_from_out + b * gac_stride_b + h * gac_stride_h + D_range * gac_stride_d + (N_chunks - 1) * gac_stride_c
    gsa_ptr = gsa + b * gsa_stride_b + h * gsa_stride_h + (N_chunks - 1) * gsa_stride_c
    ga_ptr = ga + b * ga_stride_b + h * ga_stride_h + D_range * ga_stride_d + (N_chunks - 1) * ga_stride_c

    gac_val = tl.zeros([BLOCK_D], dtype=tl.float32)

    for chunk_id in tl.range(N_chunks - 1, -1, -1):
        gac_val += tl.load(gac_ptr, mask=D_mask, other=0.0).to(tl.float32)
        tl.store(ga_ptr, gac_val, mask=D_mask)

        sa_val = tl.load(sa_ptr).to(tl.float32)
        exp_sa = tl.exp(sa_val)

        if chunk_id > 0:
            ac_prev_ptr = ac + b * ac_stride_b + h * ac_stride_h + D_range * ac_stride_d + (chunk_id - 1) * ac_stride_c
            ac_prev_val = tl.load(ac_prev_ptr, mask=D_mask, other=0.0).to(tl.float32)
            gsa_val = tl.sum(gac_val * ac_prev_val) * exp_sa
        elif USE_INITIAL_STATE:
            h0_val = tl.load(h0 + i_nh * D + D_range, mask=D_mask, other=0.0).to(tl.float32)
            gsa_val = tl.sum(gac_val * h0_val) * exp_sa
        else:
            gsa_val = 0.0

        gac_val = gac_val * exp_sa
        tl.store(gsa_ptr, gsa_val)

        sa_ptr -= sa_stride_c
        gac_ptr -= gac_stride_c
        ga_ptr -= ga_stride_c
        gsa_ptr -= gsa_stride_c

    if USE_INITIAL_STATE:
        p_dh0 = dh0 + i_nh * D + D_range
        tl.store(p_dh0, tl.load(p_dh0, mask=D_mask, other=0.0).to(tl.float32) + gac_val, mask=D_mask)


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["T"])
def _atk_backward_chunk_summary(
    k,
    log_g,
    beta,
    ga,
    gsa,
    gk_out,
    gg_out,
    gbeta_out,
    cu_seqlens,
    chunk_indices,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    CHUNK_LEN: tl.constexpr,
    k_stride_b,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    lg_stride_b,
    lg_stride_t,
    lg_stride_h,
    beta_stride_b,
    beta_stride_t,
    beta_stride_h,
    ga_stride_b,
    ga_stride_c,
    ga_stride_h,
    ga_stride_d,
    gsa_stride_b,
    gsa_stride_c,
    gsa_stride_h,
    gk_stride_b,
    gk_stride_t,
    gk_stride_h,
    gk_stride_d,
    gg_stride_b,
    gg_stride_t,
    gg_stride_h,
    gbeta_stride_b,
    gbeta_stride_t,
    gbeta_stride_h,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    chunk_id = tl.program_id(2).to(tl.int64)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        chunk_id = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        b = i_n.to(tl.int64)
    else:
        b = tl.program_id(0).to(tl.int64)
        i_n = b
        bos = 0

    if h >= H or chunk_id * CHUNK_LEN >= T:
        return

    T_range = chunk_id * CHUNK_LEN + tl.arange(0, CHUNK_LEN)
    mask_T = T_range < T

    if IS_VARLEN:
        log_g_ptr = log_g + (bos + T_range) * lg_stride_t + h * lg_stride_h
        beta_ptr = beta + (bos + T_range) * beta_stride_t + h * beta_stride_h
    else:
        log_g_ptr = log_g + b * lg_stride_b + T_range * lg_stride_t + h * lg_stride_h
        beta_ptr = beta + b * beta_stride_b + T_range * beta_stride_t + h * beta_stride_h

    log_g_val = tl.load(log_g_ptr, mask=mask_T, other=0.0).to(tl.float32)
    beta_val = tl.load(beta_ptr, mask=mask_T, other=0.0).to(tl.float32)

    sa_val = tl.sum(log_g_val)
    decays = tl.exp(sa_val - tl.cumsum(log_g_val))
    gsa_val = tl.load(gsa + i_n * gsa_stride_b + h * gsa_stride_h + chunk_id * gsa_stride_c).to(tl.float32)

    gdecays = tl.zeros([CHUNK_LEN], dtype=tl.float32)
    gbeta_val = tl.zeros([CHUNK_LEN], dtype=tl.float32)

    for i_k in range(tl.cdiv(D, BK)):
        D_range = i_k * BK + tl.arange(0, BK)
        mask_D = D_range < D

        if IS_VARLEN:
            k_ptr = k + (bos + T_range)[:, None] * k_stride_t + h * k_stride_h + D_range[None, :] * k_stride_d
            gk_ptr = gk_out + (bos + T_range)[:, None] * gk_stride_t + h * gk_stride_h + D_range[None, :] * gk_stride_d
        else:
            k_ptr = k + b * k_stride_b + T_range[:, None] * k_stride_t + h * k_stride_h + D_range[None, :] * k_stride_d
            gk_ptr = gk_out + b * gk_stride_b + T_range[:, None] * gk_stride_t + h * gk_stride_h + D_range[None, :] * gk_stride_d

        ga_val = tl.load(
            ga + i_n * ga_stride_b + h * ga_stride_h + chunk_id * ga_stride_c + ga_stride_d * D_range,
            mask=mask_D,
            other=0.0,
        ).to(tl.float32)
        k_val = tl.load(k_ptr, mask=mask_T[:, None] & mask_D[None, :], other=0.0).to(tl.float32)
        k_sq = k_val * k_val
        U = beta_val[:, None] * k_sq

        gdecays += tl.sum(ga_val[None, :] * U, 1)
        gU = ga_val[None, :] * decays[:, None]
        gbeta_val += tl.sum(gU * k_sq, 1)
        gk_val = gU * beta_val[:, None] * k_val * 2.0
        tl.atomic_add(gk_ptr, gk_val, mask=mask_T[:, None] & mask_D[None, :])

    gdecays_exp = decays * gdecays
    gsa_val += tl.sum(gdecays_exp)
    glog_g_val = -tl.cumsum(gdecays_exp, reverse=True) + gsa_val

    if IS_VARLEN:
        gg_ptr = gg_out + (bos + T_range) * gg_stride_t + h * gg_stride_h
        gbeta_ptr = gbeta_out + (bos + T_range) * gbeta_stride_t + h * gbeta_stride_h
    else:
        gg_ptr = gg_out + b * gg_stride_b + T_range * gg_stride_t + h * gg_stride_h
        gbeta_ptr = gbeta_out + b * gbeta_stride_b + T_range * gbeta_stride_t + h * gbeta_stride_h

    tl.atomic_add(gg_ptr, glog_g_val, mask=mask_T)
    tl.atomic_add(gbeta_ptr, gbeta_val, mask=mask_T)


def _default_atk_bk(D: int, non_ascend_cap: int = 64) -> int:
    if os.environ.get("FLAG_ATTN_ATK_NO_KTILE"):
        return D
    try:
        from flag_attn.runtime import device as _fa_device

        cap = 16 if _fa_device.vendor_name == "ascend" else non_ascend_cap
    except Exception:
        cap = non_ascend_cap
    return min(cap, triton.next_power_of_2(D))


def _atk_fwd_stages(
    k: torch.Tensor,
    beta: torch.Tensor,
    log_g: torch.Tensor,
    chunk_size: int,
    initial_A_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    x: float,
    eps: float,
    log_atk_scale: torch.Tensor | None,
):
    B, T, H, D = k.shape
    CHUNK_LEN = chunk_size
    BK = _default_atk_bk(D)

    is_varlen = cu_seqlens is not None
    if is_varlen:
        N = len(cu_seqlens) - 1
        chunk_indices = prepare_chunk_indices(cu_seqlens, CHUNK_LEN)
        NT = len(chunk_indices)
        max_chunks = get_max_num_splits(cu_seqlens, CHUNK_LEN)
        a = torch.empty(N, max_chunks, H, D, dtype=torch.float32, device=k.device)
        sa = torch.empty(N, max_chunks, H, dtype=torch.float32, device=k.device)
        ac = torch.empty(N, max_chunks, H, D, dtype=torch.float32, device=k.device)
    else:
        N = B
        num_chunks = math.ceil(T / CHUNK_LEN)
        max_chunks = num_chunks
        chunk_indices = None
        NT = B * num_chunks
        a = torch.empty(B, num_chunks, H, D, dtype=torch.float32, device=k.device)
        sa = torch.empty(B, num_chunks, H, dtype=torch.float32, device=k.device)
        ac = torch.empty(B, num_chunks, H, D, dtype=torch.float32, device=k.device)

    k_precond = torch.empty_like(k)
    k = k.contiguous()
    beta = beta.contiguous()
    log_g = log_g.contiguous()

    if log_atk_scale is None:
        log_atk_scale = torch.full((H,), -0.2, dtype=torch.float32, device=k.device)
    else:
        log_atk_scale = log_atk_scale.contiguous()

    logx = math.log(x) if x > 0 else 0.0

    if NT > 0:
        grid = (NT, H, 1) if is_varlen else (B, H, max_chunks)
        grid2 = (N * H,)

        _forward_chunk_summary[grid](
            k,
            beta,
            log_g,
            a,
            sa,
            cu_seqlens,
            chunk_indices,
            B,
            T,
            H,
            D,
            CHUNK_LEN,
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            beta.stride(0),
            beta.stride(1),
            beta.stride(2),
            log_g.stride(0),
            log_g.stride(1),
            log_g.stride(2),
            a.stride(0),
            a.stride(1),
            a.stride(2),
            a.stride(3),
            sa.stride(0),
            sa.stride(1),
            sa.stride(2),
            BK=BK,
            num_warps=4,
        )

        _forward_pass_chunks[grid2](
            a,
            sa,
            ac,
            initial_A_state,
            cu_seqlens,
            N,
            T,
            H,
            D,
            CHUNK_LEN,
            a.stride(0),
            a.stride(1),
            a.stride(2),
            a.stride(3),
            sa.stride(0),
            sa.stride(1),
            sa.stride(2),
            ac.stride(0),
            ac.stride(1),
            ac.stride(2),
            ac.stride(3),
            BK=BK,
            num_warps=4,
        )

        use_sub = False
        try:
            from flag_attn.runtime import device as _fa_device

            use_sub = _fa_device.vendor_name == "ascend" and CHUNK_LEN >= 16 and CHUNK_LEN % 16 == 0
        except Exception:
            pass
        if use_sub:
            _forward_chunk_out_subchunk[grid](
                k,
                beta,
                log_g,
                ac,
                initial_A_state,
                k_precond,
                log_atk_scale,
                logx,
                eps,
                cu_seqlens,
                chunk_indices,
                B,
                T,
                H,
                D,
                CHUNK_LEN,
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                beta.stride(0),
                beta.stride(1),
                beta.stride(2),
                log_g.stride(0),
                log_g.stride(1),
                log_g.stride(2),
                ac.stride(0),
                ac.stride(1),
                ac.stride(2),
                ac.stride(3),
                k_precond.stride(0),
                k_precond.stride(1),
                k_precond.stride(2),
                k_precond.stride(3),
                BK=BK,
                BC=16,
                num_warps=4,
            )
        else:
            _forward_chunk_out[grid](
                k,
                beta,
                log_g,
                ac,
                initial_A_state,
                k_precond,
                log_atk_scale,
                logx,
                eps,
                cu_seqlens,
                chunk_indices,
                B,
                T,
                H,
                D,
                CHUNK_LEN,
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                beta.stride(0),
                beta.stride(1),
                beta.stride(2),
                log_g.stride(0),
                log_g.stride(1),
                log_g.stride(2),
                ac.stride(0),
                ac.stride(1),
                ac.stride(2),
                ac.stride(3),
                k_precond.stride(0),
                k_precond.stride(1),
                k_precond.stride(2),
                k_precond.stride(3),
                BK=BK,
                num_warps=4,
            )

    at = None
    if output_final_state:
        if is_varlen:
            if max_chunks == 0:
                at = ac.new_zeros(N, H, D) if initial_A_state is None else initial_A_state.float().clone()
            else:
                last_chunk_indices = triton.cdiv(prepare_lens(cu_seqlens).long(), CHUNK_LEN) - 1
                at = ac[torch.arange(N, device=ac.device), last_chunk_indices.clamp(min=0)]
                empty = (last_chunk_indices < 0)[:, None, None]
                at = torch.where(empty, 0.0 if initial_A_state is None else initial_A_state, at).float()
        elif max_chunks == 0:
            at = ac.new_zeros(N, H, D) if initial_A_state is None else initial_A_state.float().clone()
        else:
            at = ac[:, -1, :, :].contiguous()

    return k_precond.to(k.dtype), ac, a, sa, at


def chunk_atk_fwd_states(
    k: torch.Tensor,
    beta: torch.Tensor,
    log_g: torch.Tensor,
    chunk_size: int = 64,
    initial_A_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
):
    """Run only ATK summary + chunk scan (no `k_precond` HBM materialization)."""
    B, T, H, D = k.shape
    CHUNK_LEN = chunk_size
    BK = _default_atk_bk(D)
    is_varlen = cu_seqlens is not None
    if is_varlen:
        N = len(cu_seqlens) - 1
        chunk_indices = prepare_chunk_indices(cu_seqlens, CHUNK_LEN)
        NT = len(chunk_indices)
        max_chunks = get_max_num_splits(cu_seqlens, CHUNK_LEN)
    else:
        N = B
        max_chunks = math.ceil(T / CHUNK_LEN)
        chunk_indices = None
        NT = B * max_chunks

    a = torch.empty(N, max_chunks, H, D, dtype=torch.float32, device=k.device)
    sa = torch.empty(N, max_chunks, H, dtype=torch.float32, device=k.device)
    ac = torch.empty(N, max_chunks, H, D, dtype=torch.float32, device=k.device)
    k = k.contiguous()
    beta = beta.contiguous()
    log_g = log_g.contiguous()

    if NT > 0:
        grid = (NT, H, 1) if is_varlen else (B, H, max_chunks)
        _forward_chunk_summary[grid](
            k,
            beta,
            log_g,
            a,
            sa,
            cu_seqlens,
            chunk_indices,
            B,
            T,
            H,
            D,
            CHUNK_LEN,
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            beta.stride(0),
            beta.stride(1),
            beta.stride(2),
            log_g.stride(0),
            log_g.stride(1),
            log_g.stride(2),
            a.stride(0),
            a.stride(1),
            a.stride(2),
            a.stride(3),
            sa.stride(0),
            sa.stride(1),
            sa.stride(2),
            BK=BK,
            num_warps=4,
        )
        _forward_pass_chunks[(N * H,)](
            a,
            sa,
            ac,
            initial_A_state,
            cu_seqlens,
            N,
            T,
            H,
            D,
            CHUNK_LEN,
            a.stride(0),
            a.stride(1),
            a.stride(2),
            a.stride(3),
            sa.stride(0),
            sa.stride(1),
            sa.stride(2),
            ac.stride(0),
            ac.stride(1),
            ac.stride(2),
            ac.stride(3),
            BK=BK,
            num_warps=4,
        )

    at = None
    if output_final_state:
        if is_varlen:
            if max_chunks == 0:
                at = ac.new_zeros(N, H, D) if initial_A_state is None else initial_A_state.float().clone()
            else:
                last_chunk_indices = triton.cdiv(prepare_lens(cu_seqlens).long(), CHUNK_LEN) - 1
                at = ac[torch.arange(N, device=ac.device), last_chunk_indices.clamp(min=0)]
                empty = (last_chunk_indices < 0)[:, None, None]
                at = torch.where(empty, 0.0 if initial_A_state is None else initial_A_state, at).float()
        elif max_chunks == 0:
            at = ac.new_zeros(N, H, D) if initial_A_state is None else initial_A_state.float().clone()
        else:
            at = ac[:, -1, :, :].contiguous()
    return ac, at


def chunk_atk_fwd(
    k: torch.Tensor,
    beta: torch.Tensor,
    log_g: torch.Tensor | None = None,
    chunk_size: int = 64,
    initial_A_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    x: float = 1.5,
    eps: float = 1e-6,
    log_atk_scale: torch.Tensor | None = None,
):
    """Internal ATK forward computing preconditioned keys and optional final A state."""
    k_precond, _, _, _, at = _atk_fwd_stages(
        k,
        beta,
        log_g,
        chunk_size,
        initial_A_state,
        output_final_state,
        cu_seqlens,
        x,
        eps,
        log_atk_scale,
    )
    return k_precond, at


def recompute_atk_fwd(
    k: torch.Tensor,
    beta: torch.Tensor,
    log_g: torch.Tensor,
    chunk_size: int = 64,
    initial_A_state: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    x: float = 1.5,
    eps: float = 1e-6,
    log_atk_scale: torch.Tensor | None = None,
):
    """Recompute internal ATK forward intermediates for backward pass."""
    k_precond, ac, a, sa, _ = _atk_fwd_stages(
        k,
        beta,
        log_g,
        chunk_size,
        initial_A_state,
        False,
        cu_seqlens,
        x,
        eps,
        log_atk_scale,
    )
    return k_precond, ac, a, sa


def chunk_atk_bwd(
    k: torch.Tensor,
    g_raw: torch.Tensor,
    beta: torch.Tensor,
    dk_precond: torch.Tensor,
    ac: torch.Tensor,
    a: torch.Tensor,
    sa: torch.Tensor,
    chunk_size: int = 64,
    initial_A_state: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    x: float = 1.5,
    eps: float = 1e-6,
    log_atk_scale: torch.Tensor | None = None,
    dat: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Internal ATK backward pass."""
    B, T, H, K = k.shape
    CHUNK_LEN = chunk_size
    is_varlen = cu_seqlens is not None
    chunk_indices = prepare_chunk_indices(cu_seqlens, CHUNK_LEN) if is_varlen else None
    NT = triton.cdiv(T, CHUNK_LEN) if not is_varlen else len(chunk_indices)
    N = len(cu_seqlens) - 1 if is_varlen else B

    BK = _default_atk_bk(K, non_ascend_cap=32)
    BLOCK_D = triton.next_power_of_2(K)

    k = k.contiguous()
    g_raw = g_raw.contiguous()
    beta = beta.contiguous()
    dk_precond = dk_precond.contiguous()

    if log_atk_scale is None:
        log_atk_scale = torch.full((H,), -0.2, dtype=torch.float32, device=k.device)
    else:
        log_atk_scale = log_atk_scale.contiguous()

    logx = math.log(x) if x > 0 else 0.0

    gk = torch.zeros_like(k, dtype=torch.float32)
    g_log_atk_scale = torch.zeros(H, device=k.device, dtype=torch.float32)
    gg = torch.zeros_like(g_raw, dtype=torch.float32)
    gbeta = torch.zeros_like(beta, dtype=torch.float32)
    gac_prev = torch.zeros_like(ac, dtype=torch.float32)
    dh0 = torch.zeros(N, H, K, device=k.device, dtype=torch.float32) if initial_A_state is not None else None
    if dat is not None:
        if not is_varlen:
            if NT > 0:
                gac_prev[:, NT - 1] += dat
            elif dh0 is not None:
                dh0 += dat
        else:
            seqlens = cu_seqlens[1:] - cu_seqlens[:-1]
            last_chunk = torch.clamp((seqlens + CHUNK_LEN - 1) // CHUNK_LEN - 1, min=0)
            valid = seqlens > 0
            idx = torch.arange(N, device=k.device)
            if valid.any():
                gac_prev[idx[valid], last_chunk[valid]] += dat[valid]
            if dh0 is not None:
                dh0 += dat.masked_fill(valid[:, None, None], 0)
    ga = torch.empty_like(a, dtype=torch.float32)
    gsa = torch.empty_like(sa, dtype=torch.float32)

    if NT > 0:
        grid = (NT, H, 1) if is_varlen else (B, H, triton.cdiv(T, CHUNK_LEN))
        grid2 = (N * H,)

        use_sub = False
        try:
            from flag_attn.runtime import device as _fa_device

            use_sub = _fa_device.vendor_name == "ascend" and CHUNK_LEN >= 16 and CHUNK_LEN % 16 == 0
        except Exception:
            pass
        if use_sub:
            _atk_backward_chunk_out_subchunk[grid](
                k,
                g_raw,
                beta,
                ac,
                initial_A_state,
                dk_precond,
                gk,
                gg,
                gbeta,
                gac_prev,
                dh0,
                g_log_atk_scale,
                cu_seqlens,
                chunk_indices,
                log_atk_scale,
                logx,
                eps,
                B,
                T,
                H,
                K,
                CHUNK_LEN,
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                g_raw.stride(0),
                g_raw.stride(1),
                g_raw.stride(2),
                beta.stride(0),
                beta.stride(1),
                beta.stride(2),
                ac.stride(0),
                ac.stride(1),
                ac.stride(2),
                ac.stride(3),
                dk_precond.stride(0),
                dk_precond.stride(1),
                dk_precond.stride(2),
                dk_precond.stride(3),
                gk.stride(0),
                gk.stride(1),
                gk.stride(2),
                gk.stride(3),
                gg.stride(0),
                gg.stride(1),
                gg.stride(2),
                gbeta.stride(0),
                gbeta.stride(1),
                gbeta.stride(2),
                gac_prev.stride(0),
                gac_prev.stride(1),
                gac_prev.stride(2),
                gac_prev.stride(3),
                BK=BK,
                BC=16,
                num_warps=4,
            )
        else:
            _atk_backward_chunk_out[grid](
                k,
                g_raw,
                beta,
                ac,
                initial_A_state,
                dk_precond,
                gk,
                gg,
                gbeta,
                gac_prev,
                dh0,
                g_log_atk_scale,
                cu_seqlens,
                chunk_indices,
                log_atk_scale,
                logx,
                eps,
                B,
                T,
                H,
                K,
                CHUNK_LEN,
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                g_raw.stride(0),
                g_raw.stride(1),
                g_raw.stride(2),
                beta.stride(0),
                beta.stride(1),
                beta.stride(2),
                ac.stride(0),
                ac.stride(1),
                ac.stride(2),
                ac.stride(3),
                dk_precond.stride(0),
                dk_precond.stride(1),
                dk_precond.stride(2),
                dk_precond.stride(3),
                gk.stride(0),
                gk.stride(1),
                gk.stride(2),
                gk.stride(3),
                gg.stride(0),
                gg.stride(1),
                gg.stride(2),
                gbeta.stride(0),
                gbeta.stride(1),
                gbeta.stride(2),
                gac_prev.stride(0),
                gac_prev.stride(1),
                gac_prev.stride(2),
                gac_prev.stride(3),
                BK=BK,
                num_warps=4,
            )

        _atk_backward_pass_chunks[grid2](
            a,
            sa,
            ac,
            initial_A_state,
            gac_prev,
            ga,
            gsa,
            dh0,
            cu_seqlens,
            N,
            T,
            H,
            K,
            CHUNK_LEN,
            a.stride(0),
            a.stride(1),
            a.stride(2),
            a.stride(3),
            sa.stride(0),
            sa.stride(1),
            sa.stride(2),
            ac.stride(0),
            ac.stride(1),
            ac.stride(2),
            ac.stride(3),
            gac_prev.stride(0),
            gac_prev.stride(1),
            gac_prev.stride(2),
            gac_prev.stride(3),
            ga.stride(0),
            ga.stride(1),
            ga.stride(2),
            ga.stride(3),
            gsa.stride(0),
            gsa.stride(1),
            gsa.stride(2),
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )

        _atk_backward_chunk_summary[grid](
            k,
            g_raw,
            beta,
            ga,
            gsa,
            gk,
            gg,
            gbeta,
            cu_seqlens,
            chunk_indices,
            B,
            T,
            H,
            K,
            CHUNK_LEN,
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            g_raw.stride(0),
            g_raw.stride(1),
            g_raw.stride(2),
            beta.stride(0),
            beta.stride(1),
            beta.stride(2),
            ga.stride(0),
            ga.stride(1),
            ga.stride(2),
            ga.stride(3),
            gsa.stride(0),
            gsa.stride(1),
            gsa.stride(2),
            gk.stride(0),
            gk.stride(1),
            gk.stride(2),
            gk.stride(3),
            gg.stride(0),
            gg.stride(1),
            gg.stride(2),
            gbeta.stride(0),
            gbeta.stride(1),
            gbeta.stride(2),
            BK=BK,
            num_warps=4,
        )

    return gk, gbeta, gg, g_log_atk_scale, dh0
