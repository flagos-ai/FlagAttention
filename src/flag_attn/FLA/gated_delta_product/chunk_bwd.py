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

"""Zero-interleave backward Triton kernels for Gated DeltaProduct."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets

from .chunk_fwd import gdp_fwd_h_kernel, gdp_fwd_wy_kernel
from .ops import (
    DEFAULT_CHUNK_SIZE,
    exp2_f32,
    is_ascend,
    load_g_dp_cumsum,
    load_q_or_do_dp,
)

_IS_ASCEND = is_ascend()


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
            triton.Config({"BK": 64, "BV": 64}, num_warps=nw, num_stages=ns)
            for nw in [2, 4]
            for ns in [1, 2]
        ]
    ),
    key=["H", "K", "V", "BT", "num_householder", "USE_G"],
)
@triton.jit(do_not_specialize=["T_dp"])
def gdp_bwd_dv_local_kernel(
    q,
    k,
    g,
    do,
    dv,
    cu_seqlens,
    chunk_indices_dp,
    scale,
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
    """Compute intra-chunk ``dv_local = (causal(q_dp @ k^T * exp(g)))^T @ do_dp``."""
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
    m_c = (o_r[:, None] >= o_r[None, :]) & m_s[:, None] & m_s[None, :]

    k_base = k + (bos_dp * H + i_h) * K
    dv_base = dv + (bos_dp * H + i_h) * V
    stride_k = H * K
    stride_v = H * V

    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        b_q = load_q_or_do_dp(q, bos, i_h, c0, T_dp, o_k, m_k, num_householder, H, K, BT)
        b_k = tl.load(k_base + o_k[:, None] + o_s[None, :] * stride_k, mask=m_k[:, None] & m_s[None, :], other=0.0)
        b_A = tl.dot(b_q, b_k, b_A, allow_tf32=False)

    if USE_G:
        b_g = load_g_dp_cumsum(g, bos, i_h, c0, T_dp, num_householder, H, BT)
        b_A = tl.where(m_c, b_A * scale * exp2_f32(tl.where(m_c, b_g[:, None] - b_g[None, :], 0.0)), 0.0)
    else:
        b_A = tl.where(m_c, b_A * scale, 0.0)

    b_At = tl.trans(b_A).to(do.dtype.element_ty)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        b_do = load_q_or_do_dp(do, bos, i_h, c0, T_dp, o_v, m_v, num_householder, H, V, BT)
        b_dv = tl.dot(b_At, b_do, allow_tf32=False)
        tl.store(
            dv_base + o_s[:, None] * stride_v + o_v[None, :],
            b_dv.to(dv.dtype.element_ty),
            mask=m_s[:, None] & m_v[None, :],
        )


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_INITIAL_STATE": lambda args: args["dh0"] is not None,
        "USE_FINAL_STATE_GRADIENT": lambda args: args["dht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=(
        [triton.Config({"BV": 32}, num_warps=4, num_stages=1)]
        if _IS_ASCEND
        else [
            triton.Config({"BV": BV}, num_warps=nw, num_stages=ns)
            for nw in [2, 4]
            for ns in [2, 3, 4]
            for BV in [32, 64]
        ]
    ),
    key=["H", "K", "V", "BT", "num_householder", "USE_G"],
)
@triton.jit(do_not_specialize=["T_dp"])
def gdp_bwd_dhu_kernel(
    q,
    k,
    w,
    g,
    dht,
    dh0,
    do,
    dv,
    dh,
    dv2,
    cu_seqlens,
    chunk_offsets_dp,
    scale,
    T_dp,
    num_householder: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Reverse state-gradient recurrence with fused ``q_dp``, ``do_dp``, ``g_dp`` indexing."""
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
        boh = tl.load(chunk_offsets_dp + i_n).to(tl.int64)
    else:
        T_tok = T_dp // num_householder
        bos = i_n * T_tok
        bos_dp = i_n * T_dp
        NT = tl.cdiv(T_dp, BT)
        boh = i_n * NT

    b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_dh2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_dh3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_dh4 = tl.zeros([64, BV], dtype=tl.float32)

    dh_base = dh + (boh * H + i_h) * K * V
    dv_base = dv + (bos_dp * H + i_h) * V
    dv2_base = dv2 + (bos_dp * H + i_h) * V
    k_base = k + (bos_dp * H + i_h) * K
    w_base = w + (bos_dp * H + i_h) * K
    stride_v = H * V
    stride_h = H * K * V
    stride_k = H * K

    o_k1 = tl.arange(0, 64)
    o_k2 = 64 + tl.arange(0, 64)
    o_k3 = 128 + tl.arange(0, 64)
    o_k4 = 192 + tl.arange(0, 64)
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    m_k1 = o_k1 < K
    m_k2 = o_k2 < K
    m_k3 = o_k3 < K
    m_k4 = o_k4 < K
    m_h1 = m_k1[:, None] & m_v[None, :]
    m_h2 = m_k2[:, None] & m_v[None, :]
    m_h3 = m_k3[:, None] & m_v[None, :]
    m_h4 = m_k4[:, None] & m_v[None, :]

    if USE_FINAL_STATE_GRADIENT:
        dht_base = dht + i_nh * K * V
        b_dh1 += tl.load(dht_base + o_k1[:, None] * V + o_v[None, :], mask=m_h1, other=0.0).to(tl.float32)
        if K > 64:
            b_dh2 += tl.load(dht_base + o_k2[:, None] * V + o_v[None, :], mask=m_h2, other=0.0).to(tl.float32)
        if K > 128:
            b_dh3 += tl.load(dht_base + o_k3[:, None] * V + o_v[None, :], mask=m_h3, other=0.0).to(tl.float32)
        if K > 192:
            b_dh4 += tl.load(dht_base + o_k4[:, None] * V + o_v[None, :], mask=m_h4, other=0.0).to(tl.float32)

    o_r = tl.arange(0, BT)
    for i_t in range(NT - 1, -1, -1):
        i_t64 = i_t.to(tl.int64)
        c0 = i_t64 * BT
        o_s = c0 + o_r
        m_s = o_s < T_dp
        m_vv = m_s[:, None] & m_v[None, :]

        p_h_off = i_t64 * stride_h
        tl.store(dh_base + p_h_off + o_k1[:, None] * V + o_v[None, :], b_dh1.to(dh.dtype.element_ty), mask=m_h1)
        if K > 64:
            tl.store(dh_base + p_h_off + o_k2[:, None] * V + o_v[None, :], b_dh2.to(dh.dtype.element_ty), mask=m_h2)
        if K > 128:
            tl.store(dh_base + p_h_off + o_k3[:, None] * V + o_v[None, :], b_dh3.to(dh.dtype.element_ty), mask=m_h3)
        if K > 192:
            tl.store(dh_base + p_h_off + o_k4[:, None] * V + o_v[None, :], b_dh4.to(dh.dtype.element_ty), mask=m_h4)

        b_dv = tl.zeros([BT, BV], dtype=tl.float32)
        b_k = tl.load(k_base + o_s[:, None] * stride_k + o_k1[None, :], mask=m_s[:, None] & m_k1[None, :], other=0.0)
        b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype), b_dv, allow_tf32=False)
        if K > 64:
            b_k = tl.load(k_base + o_s[:, None] * stride_k + o_k2[None, :], mask=m_s[:, None] & m_k2[None, :], other=0.0)
            b_dv = tl.dot(b_k, b_dh2.to(b_k.dtype), b_dv, allow_tf32=False)
        if K > 128:
            b_k = tl.load(k_base + o_s[:, None] * stride_k + o_k3[None, :], mask=m_s[:, None] & m_k3[None, :], other=0.0)
            b_dv = tl.dot(b_k, b_dh3.to(b_k.dtype), b_dv, allow_tf32=False)
        if K > 192:
            b_k = tl.load(k_base + o_s[:, None] * stride_k + o_k4[None, :], mask=m_s[:, None] & m_k4[None, :], other=0.0)
            b_dv = tl.dot(b_k, b_dh4.to(b_k.dtype), b_dv, allow_tf32=False)

        if USE_G:
            b_g = load_g_dp_cumsum(g, bos, i_h, c0, T_dp, num_householder, H, BT)
            last_r = tl.minimum(T_dp - c0, BT) - 1
            b_g_last = tl.sum(tl.where(o_r == last_r, b_g, 0.0), axis=0)
            b_g_last_exp = exp2_f32(b_g_last)
            b_g_exp = exp2_f32(b_g)
            b_dv = b_dv * tl.where(m_s, exp2_f32(tl.where(m_s, b_g_last - b_g, 0.0)), 0.0)[:, None]

        b_dv = b_dv + tl.load(dv_base + o_s[:, None] * stride_v + o_v[None, :], mask=m_vv, other=0.0).to(tl.float32)
        tl.store(dv2_base + o_s[:, None] * stride_v + o_v[None, :], b_dv.to(dv2.dtype.element_ty), mask=m_vv)

        b_do = load_q_or_do_dp(do, bos, i_h, c0, T_dp, o_v, m_v, num_householder, H, V, BT)
        b_dv_cast = b_dv.to(w.dtype.element_ty)

        b_q1 = tl.trans(load_q_or_do_dp(q, bos, i_h, c0, T_dp, o_k1, m_k1, num_householder, H, K, BT))
        b_w1 = tl.load(w_base + o_k1[:, None] + o_s[None, :] * stride_k, mask=m_k1[:, None] & m_s[None, :], other=0.0)
        if USE_G:
            b_dh1 = b_dh1 * b_g_last_exp
            b_q1_s = (b_q1.to(tl.float32) * (scale * b_g_exp)[None, :]).to(b_do.dtype)
        else:
            b_q1_s = (b_q1.to(tl.float32) * scale).to(b_do.dtype)
        b_dh1 = b_dh1 + tl.dot(b_q1_s, b_do, allow_tf32=False) - tl.dot(b_w1, b_dv_cast, allow_tf32=False)

        if K > 64:
            b_q2 = tl.trans(load_q_or_do_dp(q, bos, i_h, c0, T_dp, o_k2, m_k2, num_householder, H, K, BT))
            b_w2 = tl.load(w_base + o_k2[:, None] + o_s[None, :] * stride_k, mask=m_k2[:, None] & m_s[None, :], other=0.0)
            if USE_G:
                b_dh2 = b_dh2 * b_g_last_exp
                b_q2_s = (b_q2.to(tl.float32) * (scale * b_g_exp)[None, :]).to(b_do.dtype)
            else:
                b_q2_s = (b_q2.to(tl.float32) * scale).to(b_do.dtype)
            b_dh2 = b_dh2 + tl.dot(b_q2_s, b_do, allow_tf32=False) - tl.dot(b_w2, b_dv_cast, allow_tf32=False)

        if K > 128:
            b_q3 = tl.trans(load_q_or_do_dp(q, bos, i_h, c0, T_dp, o_k3, m_k3, num_householder, H, K, BT))
            b_w3 = tl.load(w_base + o_k3[:, None] + o_s[None, :] * stride_k, mask=m_k3[:, None] & m_s[None, :], other=0.0)
            if USE_G:
                b_dh3 = b_dh3 * b_g_last_exp
                b_q3_s = (b_q3.to(tl.float32) * (scale * b_g_exp)[None, :]).to(b_do.dtype)
            else:
                b_q3_s = (b_q3.to(tl.float32) * scale).to(b_do.dtype)
            b_dh3 = b_dh3 + tl.dot(b_q3_s, b_do, allow_tf32=False) - tl.dot(b_w3, b_dv_cast, allow_tf32=False)

        if K > 192:
            b_q4 = tl.trans(load_q_or_do_dp(q, bos, i_h, c0, T_dp, o_k4, m_k4, num_householder, H, K, BT))
            b_w4 = tl.load(w_base + o_k4[:, None] + o_s[None, :] * stride_k, mask=m_k4[:, None] & m_s[None, :], other=0.0)
            if USE_G:
                b_dh4 = b_dh4 * b_g_last_exp
                b_q4_s = (b_q4.to(tl.float32) * (scale * b_g_exp)[None, :]).to(b_do.dtype)
            else:
                b_q4_s = (b_q4.to(tl.float32) * scale).to(b_do.dtype)
            b_dh4 = b_dh4 + tl.dot(b_q4_s, b_do, allow_tf32=False) - tl.dot(b_w4, b_dv_cast, allow_tf32=False)

    if USE_INITIAL_STATE:
        dh0_base = dh0 + i_nh * K * V
        tl.store(dh0_base + o_k1[:, None] * V + o_v[None, :], b_dh1.to(dh0.dtype.element_ty), mask=m_h1)
        if K > 64:
            tl.store(dh0_base + o_k2[:, None] * V + o_v[None, :], b_dh2.to(dh0.dtype.element_ty), mask=m_h2)
        if K > 128:
            tl.store(dh0_base + o_k3[:, None] * V + o_v[None, :], b_dh3.to(dh0.dtype.element_ty), mask=m_h3)
        if K > 192:
            tl.store(dh0_base + o_k4[:, None] * V + o_v[None, :], b_dh4.to(dh0.dtype.element_ty), mask=m_h4)


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "BT_TOK": lambda args: max(16, triton.next_power_of_2(triton.cdiv(args["BT"], args["num_householder"]))),
    }
)
@triton.autotune(
    configs=(
        [triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=1)]
        if _IS_ASCEND
        else [
            triton.Config({"BK": 64, "BV": 64}, num_warps=nw, num_stages=ns)
            for nw in [2, 4]
            for ns in [1, 2]
        ]
    ),
    key=["H", "K", "V", "BT", "num_householder", "USE_G"],
)
@triton.jit(do_not_specialize=["T_dp", "T_g_stride"])
def gdp_bwd_dqkwg_kernel(
    q,
    k,
    v_new,
    g,
    h_dp,
    dh,
    do,
    dv2,
    dq,
    dk,
    dw,
    dg_part1,
    cu_seqlens,
    chunk_indices_dp,
    chunk_offsets_dp,
    scale,
    T_dp,
    T_g_stride,
    num_householder: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BT_TOK: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DIRECT_DP_OUT: tl.constexpr = False,
):
    """Compute ``dq`` (directly into [B, T, H, K]), ``dk_inter``, ``dw``, and ``dg_part1`` ([B, T, H])."""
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
        i_tg_dp = tl.load(chunk_offsets_dp + i_n).to(tl.int64) + i_t_local
    else:
        i_t_local = i_t
        T_tok = T_dp // num_householder
        NT_dp = tl.cdiv(T_dp, BT)
        bos = i_b * T_tok
        bos_dp = i_b * T_dp
        i_tg_dp = i_b * NT_dp + i_t_local

    c0 = i_t_local * BT
    o_r = tl.arange(0, BT)
    o_s = c0 + o_r
    m_s = o_s < T_dp
    m_c = (o_r[:, None] >= o_r[None, :]) & m_s[:, None] & m_s[None, :]

    o_u = tl.arange(0, BT_TOK)
    t_q_u = (c0 // num_householder) + o_u
    s_q_u = t_q_u * num_householder + (num_householder - 1)
    m_q_u = (s_q_u < (c0 + BT)) & (s_q_u < T_dp)
    t_g_u = ((c0 + num_householder - 1) // num_householder) + o_u
    s_g_u = t_g_u * num_householder
    m_g_u = (s_g_u < (c0 + BT)) & (s_g_u < T_dp)

    k_base = k + (bos_dp * H + i_h) * K
    v_new_base = v_new + (bos_dp * H + i_h) * V
    dv2_base = dv2 + (bos_dp * H + i_h) * V
    dk_base = dk + (bos_dp * H + i_h) * K
    dw_base = dw + (bos_dp * H + i_h) * K
    dq_tok_base = dq + ((bos + t_q_u) * H + i_h) * K
    h_base = h_dp + (i_tg_dp * H + i_h) * K * V
    dh_base = dh + (i_tg_dp * H + i_h) * K * V
    stride_k = H * K
    stride_v = H * V

    if USE_G:
        b_g = load_g_dp_cumsum(g, bos, i_h, c0, T_dp, num_householder, H, BT)
        last_r = tl.minimum(T_dp - c0, BT) - 1
        b_g_last = tl.sum(tl.where(o_r == last_r, b_g, 0.0), axis=0)
        b_g_exp = exp2_f32(b_g)
        b_g_last_exp = exp2_f32(b_g_last)
        b_g_decay = tl.where(m_s, exp2_f32(tl.where(m_s, b_g_last - b_g, 0.0)), 0.0)
        b_dg = tl.zeros([BT], dtype=tl.float32)
        b_dg_last = 0.0

    # b_dA = causal((do_dp @ v_new^T) * scale * exp(g_i - g_j))
    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        b_do = load_q_or_do_dp(do, bos, i_h, c0, T_dp, o_v, m_v, num_householder, H, V, BT)
        b_vn = tl.load(
            v_new_base + o_v[:, None] + o_s[None, :] * stride_v,
            mask=m_v[:, None] & m_s[None, :],
            other=0.0,
        )
        b_dA = tl.dot(b_do, b_vn.to(b_do.dtype), b_dA, allow_tf32=False)

    if USE_G:
        b_dA_exp = tl.where(m_c, b_dA * scale * exp2_f32(tl.where(m_c, b_g[:, None] - b_g[None, :], 0.0)), 0.0)
    else:
        b_dA_exp = tl.where(m_c, b_dA * scale, 0.0)

    b_dA_cast = b_dA_exp.to(k.dtype.element_ty)
    b_dAt_cast = tl.trans(b_dA_exp).to(q.dtype.element_ty)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        b_q = load_q_or_do_dp(q, bos, i_h, c0, T_dp, o_k, m_k, num_householder, H, K, BT)
        b_k = tl.load(
            k_base + o_s[:, None] * stride_k + o_k[None, :],
            mask=m_s[:, None] & m_k[None, :],
            other=0.0,
        )

        b_dq_inter = tl.zeros([BT, BK], dtype=tl.float32)
        b_dk_h = tl.zeros([BT, BK], dtype=tl.float32)
        b_dw = tl.zeros([BT, BK], dtype=tl.float32)

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            m_h = m_k[:, None] & m_v[None, :]
            b_do = load_q_or_do_dp(do, bos, i_h, c0, T_dp, o_v, m_v, num_householder, H, V, BT)
            b_vn = tl.load(
                v_new_base + o_s[:, None] * stride_v + o_v[None, :],
                mask=m_s[:, None] & m_v[None, :],
                other=0.0,
            )
            b_dv2 = tl.load(
                dv2_base + o_s[:, None] * stride_v + o_v[None, :],
                mask=m_s[:, None] & m_v[None, :],
                other=0.0,
            )
            b_h = tl.load(h_base + o_k[:, None] * V + o_v[None, :], mask=m_h, other=0.0)
            b_dh = tl.load(dh_base + o_k[:, None] * V + o_v[None, :], mask=m_h, other=0.0)

            b_dq_inter = tl.dot(b_do, tl.trans(b_h.to(b_do.dtype)), b_dq_inter, allow_tf32=False)
            b_dk_h = tl.dot(b_vn, tl.trans(b_dh.to(b_vn.dtype)), b_dk_h, allow_tf32=False)
            b_dw = tl.dot(b_dv2, tl.trans(b_h.to(b_dv2.dtype)), b_dw, allow_tf32=False)
            if USE_G:
                b_dg_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32)) * b_g_last_exp

        b_dw = -b_dw
        tl.store(
            dw_base + o_s[:, None] * stride_k + o_k[None, :],
            b_dw.to(dw.dtype.element_ty),
            mask=m_s[:, None] & m_k[None, :],
        )

        if USE_G:
            b_dq_inter = b_dq_inter * (scale * b_g_exp)[:, None]
            b_dg += tl.sum(b_dq_inter * b_q.to(tl.float32), axis=1)
            b_dk_h = b_dk_h * b_g_decay[:, None]
            b_dg_k = tl.sum(b_dk_h * b_k.to(tl.float32), axis=1)
            b_dg -= b_dg_k
            b_dg_last += tl.sum(b_dg_k, axis=0)
        else:
            b_dq_inter = b_dq_inter * scale

        b_dq = b_dq_inter + tl.dot(b_dA_cast, b_k, allow_tf32=False)
        b_dk = b_dk_h + tl.dot(b_dAt_cast, b_q, allow_tf32=False)

        # Pack dq onto unique, contiguous token indices (avoids duplicate-pointer
        # scatter store miscompiles on non-power-of-two num_householder, e.g. Iluvatar).
        # On Ascend 910B4, avoid the 3rd non-square Cube tl.dot(P_q, b_dq) and 2D P_g
        # broadcast-reduce which trigger BiShengIR nondeterminism, by writing contiguous dp buffers.
        if DIRECT_DP_OUT:
            tl.store(
                dq + (bos_dp * H + i_h) * K + o_s[:, None] * stride_k + o_k[None, :],
                b_dq.to(dq.dtype.element_ty),
                mask=m_s[:, None] & m_k[None, :],
            )
        elif num_householder == 1:
            tl.store(
                dq_tok_base[:, None] + o_k[None, :],
                b_dq.to(dq.dtype.element_ty),
                mask=m_q_u[:, None] & m_k[None, :],
            )
        else:
            P_q = ((o_s[None, :] == s_q_u[:, None]) & m_q_u[:, None]).to(dq.dtype.element_ty)
            b_dq_tok = tl.dot(P_q, b_dq.to(dq.dtype.element_ty), allow_tf32=False)
            tl.store(
                dq_tok_base[:, None] + o_k[None, :],
                b_dq_tok.to(dq.dtype.element_ty),
                mask=m_q_u[:, None] & m_k[None, :],
            )
        tl.store(
            dk_base + o_s[:, None] * stride_k + o_k[None, :],
            b_dk.to(dk.dtype.element_ty),
            mask=m_s[:, None] & m_k[None, :],
        )

    if USE_G:
        # b_ds = b_dA_exp * (q_dp @ k^T)
        b_qk = tl.zeros([BT, BT], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            b_q = load_q_or_do_dp(q, bos, i_h, c0, T_dp, o_k, m_k, num_householder, H, K, BT)
            b_k = tl.load(
                k_base + o_k[:, None] + o_s[None, :] * stride_k,
                mask=m_k[:, None] & m_s[None, :],
                other=0.0,
            )
            b_qk = tl.dot(b_q, b_k, b_qk, allow_tf32=False)
        b_ds = b_dA_exp * b_qk
        b_dg += tl.sum(b_ds, axis=1) - tl.sum(b_ds, axis=0)
        b_dg = b_dg + tl.where(o_r == last_r, b_dg_last, 0.0)
        b_dg_raw = tl.cumsum(b_dg, axis=0, reverse=True)
        if DIRECT_DP_OUT:
            g_off = (i_b * H + i_h) * T_g_stride + (bos_dp if IS_VARLEN else 0)
            tl.store(
                dg_part1 + g_off + o_s,
                b_dg_raw.to(dg_part1.dtype.element_ty),
                mask=m_s,
            )
        else:
            g_off = (i_b * H + i_h) * T_g_stride + (bos if IS_VARLEN else 0)
            if num_householder == 1:
                tl.store(
                    dg_part1 + g_off + t_g_u,
                    b_dg_raw.to(dg_part1.dtype.element_ty),
                    mask=m_g_u,
                )
            else:
                P_g = (o_s[None, :] == s_g_u[:, None]) & m_g_u[:, None]
                b_dg_tok = tl.sum(tl.where(P_g, b_dg_raw[None, :], 0.0), axis=1)
                tl.store(
                    dg_part1 + g_off + t_g_u,
                    b_dg_tok.to(dg_part1.dtype.element_ty),
                    mask=m_g_u,
                )


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "BT_TOK": lambda args: max(16, triton.next_power_of_2(triton.cdiv(args["BT"], args["num_householder"]))),
    }
)
@triton.autotune(
    configs=(
        [triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=1)]
        if _IS_ASCEND
        else [
            triton.Config({"BK": 64, "BV": 64}, num_warps=nw, num_stages=ns)
            for nw in [2, 4]
            for ns in [1, 2]
        ]
    ),
    key=["H", "K", "V", "BT", "num_householder", "USE_G"],
)
@triton.jit(do_not_specialize=["T_dp", "T_g_stride", "T_db_stride"])
def gdp_bwd_wy_repr_kernel(
    k,
    v,
    beta,
    g,
    A_inv,
    dw,
    du,
    dk_in,
    dk_out,
    dv,
    db,
    dg_in,
    dg_out,
    cu_seqlens,
    chunk_indices_dp,
    T_dp,
    T_g_stride,
    T_db_stride,
    num_householder: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BT_TOK: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DIRECT_DP_OUT: tl.constexpr = False,
):
    """Backprop through WY representation and ``A_inv = (I + A_raw)^{-1}``."""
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
    m_strict = (o_r[:, None] > o_r[None, :]) & m_s[:, None] & m_s[None, :]

    o_u = tl.arange(0, BT_TOK)
    t_g_u = ((c0 + num_householder - 1) // num_householder) + o_u
    s_g_u = t_g_u * num_householder
    m_g_u = (s_g_u < (c0 + BT)) & (s_g_u < T_dp)

    k_base = k + (bos_dp * H + i_h) * K
    v_base = v + (bos_dp * H + i_h) * V
    dw_base = dw + (bos_dp * H + i_h) * K
    du_base = du + (bos_dp * H + i_h) * V
    dk_in_base = dk_in + (bos_dp * H + i_h) * K
    dk_out_base = dk_out + (bos_dp * H + i_h) * K
    dv_base = dv + (bos_dp * H + i_h) * V
    beta_base = beta + bos_dp * H + i_h
    stride_k = H * K
    stride_v = H * V

    b_beta = tl.load(beta_base + o_s * H, mask=m_s, other=0.0).to(tl.float32)
    b_A_inv = tl.load(
        A_inv + ((bos_dp + o_s) * H + i_h)[:, None] * BT + o_r[None, :],
        mask=m_s[:, None],
        other=0.0,
    )
    b_A_inv_t = tl.trans(b_A_inv)

    if USE_G:
        b_g = load_g_dp_cumsum(g, bos, i_h, c0, T_dp, num_householder, H, BT)
        b_g_exp = exp2_f32(b_g)
        b_beta_g = b_beta * b_g_exp
        b_dg = tl.zeros([BT], dtype=tl.float32)
    else:
        b_beta_g = b_beta

    b_dA_inv = tl.zeros([BT, BT], dtype=tl.float32)
    b_db = tl.zeros([BT], dtype=tl.float32)

    # du contribution to dA_inv, dv, db
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_s[:, None] & (o_v[None, :] < V)
        b_v = tl.load(v_base + o_s[:, None] * stride_v + o_v[None, :], mask=m_v, other=0.0)
        b_du = tl.load(du_base + o_s[:, None] * stride_v + o_v[None, :], mask=m_v, other=0.0)
        b_vb = (b_v.to(tl.float32) * b_beta[:, None]).to(b_du.dtype)
        b_dA_inv = tl.dot(b_du, tl.trans(b_vb), b_dA_inv, allow_tf32=False)

        b_dv_b = tl.dot(b_A_inv_t, b_du.to(b_A_inv_t.dtype), allow_tf32=False)
        b_dv = b_dv_b * b_beta[:, None]
        tl.store(dv_base + o_s[:, None] * stride_v + o_v[None, :], b_dv.to(dv.dtype.element_ty), mask=m_v)
        b_db += tl.sum(b_dv_b * b_v.to(tl.float32), axis=1)

    # dw contribution to dA_inv, plus accumulate Gram matrix k @ k^T in one pass.
    b_kk = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_s[:, None] & (o_k[None, :] < K)
        b_k = tl.load(k_base + o_s[:, None] * stride_k + o_k[None, :], mask=m_k, other=0.0)
        b_dw = tl.load(dw_base + o_s[:, None] * stride_k + o_k[None, :], mask=m_k, other=0.0)
        b_kb = (b_k.to(tl.float32) * b_beta_g[:, None]).to(b_dw.dtype)
        b_dA_inv = tl.dot(b_dw, tl.trans(b_kb), b_dA_inv, allow_tf32=False)
        b_kk = tl.dot(b_k, tl.trans(b_k), b_kk, allow_tf32=False)

    b_dA_inv = tl.where(m_strict, b_dA_inv, 0.0)
    b_A_t_f = b_A_inv_t.to(tl.float32)
    b_dA_raw = -tl.dot(
        tl.dot(b_A_t_f, b_dA_inv, allow_tf32=False),
        b_A_t_f,
        allow_tf32=False,
    )
    if USE_G:
        b_E = tl.where(m_strict, b_dA_raw * exp2_f32(tl.where(m_strict, b_g[:, None] - b_g[None, :], 0.0)), 0.0)
    else:
        b_E = tl.where(m_strict, b_dA_raw, 0.0)
    b_dS = b_E * b_beta[:, None]
    # Fuse dS @ k + dS^T @ k = (dS + dS^T) @ k to halve matmul count and avoid dual-dot codegen bug.
    b_dS_sym = (b_dS + tl.trans(b_dS)).to(k.dtype.element_ty)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_s[:, None] & (o_k[None, :] < K)
        b_k = tl.load(k_base + o_s[:, None] * stride_k + o_k[None, :], mask=m_k, other=0.0)
        b_dw = tl.load(dw_base + o_s[:, None] * stride_k + o_k[None, :], mask=m_k, other=0.0)

        b_dk_bg = tl.dot(b_A_inv_t, b_dw.to(b_A_inv_t.dtype), allow_tf32=False)
        b_dk_w = b_dk_bg * b_beta_g[:, None]
        if USE_G:
            b_db += tl.sum(b_dk_bg * b_g_exp[:, None] * b_k.to(tl.float32), axis=1)
            b_dg += tl.sum(b_dk_w * b_k.to(tl.float32), axis=1)
        else:
            b_db += tl.sum(b_dk_bg * b_k.to(tl.float32), axis=1)

        b_dk_prev = tl.load(dk_in_base + o_s[:, None] * stride_k + o_k[None, :], mask=m_k, other=0.0).to(tl.float32)
        b_dk_new = b_dk_prev + b_dk_w + tl.dot(b_dS_sym, b_k, allow_tf32=False)
        tl.store(dk_out_base + o_s[:, None] * stride_k + o_k[None, :], b_dk_new.to(dk_out.dtype.element_ty), mask=m_k)

    b_db += tl.sum(b_E * b_kk, axis=1)
    db_off = (i_b * H + i_h) * T_db_stride + (bos_dp if IS_VARLEN else 0)
    tl.store(db + db_off + o_s, b_db.to(db.dtype.element_ty), mask=m_s)

    if USE_G:
        b_dg_A = b_dS * b_kk
        b_dg += tl.sum(b_dg_A, axis=1) - tl.sum(b_dg_A, axis=0)
        b_dg_raw = tl.cumsum(b_dg, axis=0, reverse=True)
        if DIRECT_DP_OUT:
            g_off = (i_b * H + i_h) * T_g_stride + (bos_dp if IS_VARLEN else 0)
            p_dg_in = dg_in + g_off + o_s
            p_dg_out = dg_out + g_off + o_s
            b_dg_prev = tl.load(p_dg_in, mask=m_s, other=0.0).to(tl.float32)
            tl.store(p_dg_out, (b_dg_prev + b_dg_raw).to(dg_out.dtype.element_ty), mask=m_s)
        else:
            g_off = (i_b * H + i_h) * T_g_stride + (bos if IS_VARLEN else 0)
            p_dg_in = dg_in + g_off + t_g_u
            p_dg_out = dg_out + g_off + t_g_u
            b_dg_prev = tl.load(p_dg_in, mask=m_g_u, other=0.0).to(tl.float32)
            if num_householder == 1:
                tl.store(p_dg_out, (b_dg_prev + b_dg_raw).to(dg_out.dtype.element_ty), mask=m_g_u)
            else:
                P_g = (o_s[None, :] == s_g_u[:, None]) & m_g_u[:, None]
                b_dg_tok = tl.sum(tl.where(P_g, b_dg_raw[None, :], 0.0), axis=1)
                tl.store(p_dg_out, (b_dg_prev + b_dg_tok).to(dg_out.dtype.element_ty), mask=m_g_u)


def chunk_gated_delta_product_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    A_inv: torch.Tensor,
    scale: float,
    num_householder: int,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices_dp: torch.LongTensor | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Run zero-interleave backward pass without allocating q/do/g interleaved tensors."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    T_dp = T * num_householder
    BT = chunk_size

    if cu_seqlens is not None:
        cu_seqlens_dp = cu_seqlens * num_householder
        if chunk_indices_dp is None:
            chunk_indices_dp = prepare_chunk_indices(cu_seqlens_dp, BT)
        chunk_offsets_dp = prepare_chunk_offsets(cu_seqlens_dp, BT)
        N = cu_seqlens.numel() - 1
        NT_dp = len(chunk_indices_dp)
        BH = H
    else:
        chunk_offsets_dp = None
        N = B
        NT_dp = triton.cdiv(T_dp, BT)
        BH = B * H

    # 1. Recompute WY representation (w, u)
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

    # 2. Recompute h_dp for every DP chunk and v_new
    h_dp = k.new_empty(B, NT_dp, H, K, V)
    v_new = torch.empty_like(u)

    def grid_h(meta):
        return (triton.cdiv(V, meta["BV"]) * N * H,)

    gdp_fwd_h_kernel[grid_h](
        k=k,
        u=u,
        w=w,
        v_new=v_new,
        g=g,
        h=h_dp,
        h0=initial_state,
        ht=None,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets_dp,
        T_dp=T_dp,
        num_householder=num_householder,
        H=H,
        K=K,
        V=V,
        BT=BT,
        SAVE_EVERY_CHUNK=True,
    )

    # 3. Intra-chunk dv_local
    dv_local = torch.empty_like(v)
    gdp_bwd_dv_local_kernel[(NT_dp, BH)](
        q=q,
        k=k,
        g=g,
        do=do,
        dv=dv_local,
        cu_seqlens=cu_seqlens,
        chunk_indices_dp=chunk_indices_dp,
        scale=scale,
        T_dp=T_dp,
        num_householder=num_householder,
        H=H,
        K=K,
        V=V,
        BT=BT,
    )

    # 4. Reverse state-gradient recurrence -> dh, dh0, dv2
    dh = q.new_empty(B, NT_dp, H, K, V)
    dh0 = torch.empty_like(initial_state, dtype=torch.float32) if initial_state is not None else None
    dv2 = torch.empty_like(dv_local)

    def grid_dhu(meta):
        return (triton.cdiv(V, meta["BV"]) * N * H,)

    gdp_bwd_dhu_kernel[grid_dhu](
        q=q,
        k=k,
        w=w,
        g=g,
        dht=dht,
        dh0=dh0,
        do=do,
        dv=dv_local,
        dh=dh,
        dv2=dv2,
        cu_seqlens=cu_seqlens,
        chunk_offsets_dp=chunk_offsets_dp,
        scale=scale,
        T_dp=T_dp,
        num_householder=num_householder,
        H=H,
        K=K,
        V=V,
        BT=BT,
    )

    # 5. Compute dq, dk (inter+intra+h), dw, dg (part 1)
    # Store dg and db head-first with 32-element row alignment so separate
    # (batch, head) programs never share a 32-byte cache line on Ascend MTE3.
    direct_dp_out = _IS_ASCEND and num_householder > 1
    T_db_stride = triton.cdiv(T_dp, 32) * 32
    T_g_stride = T_db_stride if direct_dp_out else triton.cdiv(T, 32) * 32
    dq_buf = torch.empty_like(k) if direct_dp_out else torch.empty_like(q)
    dk = torch.empty_like(k)
    dw = torch.empty_like(w)
    dg = torch.empty(B, H, T_g_stride, dtype=torch.float32, device=q.device) if g is not None else None

    gdp_bwd_dqkwg_kernel[(NT_dp, BH)](
        q=q,
        k=k,
        v_new=v_new,
        g=g,
        h_dp=h_dp,
        dh=dh,
        do=do,
        dv2=dv2,
        dq=dq_buf,
        dk=dk,
        dw=dw,
        dg_part1=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices_dp=chunk_indices_dp,
        chunk_offsets_dp=chunk_offsets_dp,
        scale=scale,
        T_dp=T_dp,
        T_g_stride=T_g_stride,
        num_householder=num_householder,
        H=H,
        K=K,
        V=V,
        BT=BT,
        DIRECT_DP_OUT=direct_dp_out,
    )
    dq = dq_buf[:, num_householder - 1 :: num_householder].contiguous() if direct_dp_out else dq_buf

    # 6. Backprop through WY representation and A_inv -> finish dk, dv, db, dg
    # Use distinct input/output tensors so @triton.autotune never mutates dk/dg in-place.
    dk_out = torch.empty_like(dk)
    dg_buf = torch.empty_like(dg) if dg is not None else None
    dv = torch.empty_like(v)
    db_buf = torch.empty(B, H, T_db_stride, dtype=beta.dtype, device=beta.device)
    gdp_bwd_wy_repr_kernel[(NT_dp, BH)](
        k=k,
        v=v,
        beta=beta,
        g=g,
        A_inv=A_inv,
        dw=dw,
        du=dv2,
        dk_in=dk,
        dk_out=dk_out,
        dv=dv,
        db=db_buf,
        dg_in=dg,
        dg_out=dg_buf,
        cu_seqlens=cu_seqlens,
        chunk_indices_dp=chunk_indices_dp,
        T_dp=T_dp,
        T_g_stride=T_g_stride,
        T_db_stride=T_db_stride,
        num_householder=num_householder,
        H=H,
        K=K,
        V=V,
        BT=BT,
        DIRECT_DP_OUT=direct_dp_out,
    )

    db = db_buf[:, :, :T_dp].transpose(1, 2).contiguous()
    if dg_buf is not None and g is not None:
        dg_slice = dg_buf[:, :, :T_dp:num_householder] if direct_dp_out else dg_buf[:, :, :T]
        dg_out = dg_slice.transpose(1, 2).contiguous()
        if dg_out.dtype != g.dtype:
            dg_out = dg_out.to(g.dtype)
    else:
        dg_out = None
    return dq, dk_out, dv, db, dg_out, dh0
