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
#
# Portions derived from Flash Linear Attention are licensed under MIT.
# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Wall attention, contributed by Tilde Research (Timor Averbuch, Dhruv Pai).
# Heavily modified from fla/ops/gated_oja_rule/chunk.py.

"""Wall training/prefill kernels: forward, backward, and the autograd Function."""


import torch
import triton
import triton.language as tl
from einops import reduce

from flag_attn.runtime.backend._mthreads.FLA.cumsum import chunk_global_cumsum
from flag_attn.runtime.backend._mthreads.FLA.index import prepare_chunk_indices
from flag_attn.runtime.backend._mthreads.FLA.utils import input_guard

RCP_LN2 = 1.4426950408889634


def _forward_options():
    try:
        from triton.backends.mthreads.compiler import MUSAOptions
    except ImportError:
        return {}
    if hasattr(MUSAOptions, "exp2_vector_width") and hasattr(MUSAOptions, "exp2_native"):
        return {"exp2_vector_width": 2, "exp2_native": True}
    return {}


_FWD_OPTIONS = _forward_options()


@triton.jit
def _wall_segment_sums(G, Sums, T, D: tl.constexpr, NT, BT: tl.constexpr, BD: tl.constexpr):
    b = tl.program_id(2).to(tl.int64)
    segment = tl.program_id(1)
    d = tl.program_id(0) * BD + tl.arange(0, BD)
    t = segment * BT + tl.arange(0, BT)
    offsets = (b * T + t[:, None]) * D + d[None, :]
    x = tl.load(G + offsets, (t[:, None] < T) & (d[None, :] < D), 0.0).to(tl.float32)
    tl.store(Sums + (b * NT + segment) * D + d, tl.sum(x, 0), d < D)


@triton.jit
def _wall_prefix_kernel(G, Sums, P, T, D: tl.constexpr, NT, BT: tl.constexpr, BD: tl.constexpr, NS: tl.constexpr):
    b = tl.program_id(2).to(tl.int64)
    segment = tl.program_id(1)
    d = tl.program_id(0) * BD + tl.arange(0, BD)
    t = segment * BT + tl.arange(0, BT)
    offsets = (b * T + t[:, None]) * D + d[None, :]
    mask = (t[:, None] < T) & (d[None, :] < D)
    x = tl.load(G + offsets, mask, 0.0).to(tl.float32)
    prefix = tl.cumsum(x, 0)
    if Sums is not None:
        # Add only preceding segments from this sequence.
        s = tl.arange(0, NS)
        partial = tl.load(Sums + (b * NT + s[:, None]) * D + d[None, :], (s[:, None] < segment) & (d[None, :] < D), 0.0)
        prefix += tl.sum(partial, 0)[None, :]
    elif NS > 1:
        # Recompute small carries to avoid a separate launch and a scratch tensor.
        carry = tl.zeros([BD], tl.float32)
        for i in range(segment):
            row = i * BT + tl.arange(0, BT)
            prev = (b * T + row[:, None]) * D + d[None, :]
            block = tl.load(G + prev, d[None, :] < D, 0.0)
            carry += tl.sum(block.to(tl.float32), 0)
        prefix += carry[None, :]
    tl.store(P + offsets, prefix * 1.4426950408889634, mask)


def _gate_prefix(g, cu_seqlens, *, inference=False):
    b, t, h, k = g.shape
    d = h * k
    bt = 128
    nt = triton.cdiv(t, bt)
    # Bound the reduction over preceding segments and the grid's batch axis.
    if cu_seqlens is not None or nt > 128 or b > 65535:
        return chunk_global_cumsum(g, cu_seqlens=cu_seqlens, scale=RCP_LN2)
    prefix = torch.empty_like(g, dtype=torch.float32)
    sums = None
    # Bound redundant reads to 16 preceding segments on average.
    if nt > 1 and (not inference or nt - 1 > 32):
        sums = g.new_empty((b, nt, d), dtype=torch.float32)
        _wall_segment_sums[(triton.cdiv(d, 32), nt, b)](g, sums, t, d, nt, bt, 32, num_warps=4)
    _wall_prefix_kernel[(triton.cdiv(d, 16), nt, b)](
        g, sums, prefix, t, d, nt, bt, 16, triton.next_power_of_2(nt), num_warps=4
    )
    return prefix


@triton.jit
def _tile_indices(nv: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    return pid % nv, pid // nv


@triton.jit(do_not_specialize=["N"])
def parallel_wall_attn_bwd_kernel_preprocess(
    o,
    do,
    delta,
    N,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    i_nv = tl.program_id(0).to(tl.int64)
    i_v, i_n = i_nv // N, i_nv % N
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V

    b_o = tl.load(o + i_n * V + o_v, mask=m_v, other=0.0).to(tl.float32)
    b_do = tl.load(do + i_n * V + o_v, mask=m_v, other=0.0).to(tl.float32)
    b_delta = tl.sum(b_o * b_do)

    tl.store(delta + i_v * N + i_n, b_delta)


@triton.jit(do_not_specialize=["T"])
def parallel_wall_attn_fwd_kernel(
    q,
    k,
    v,
    o,
    g_cumsum,
    g_scalar_cumsum,
    sink_bias,
    lse,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    W: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    USE_SINK_BIAS: tl.constexpr = sink_bias is not None
    USE_SCALAR_G: tl.constexpr = g_scalar_cumsum is not None
    USE_WINDOW: tl.constexpr = W is not None
    IS_VARLEN: tl.constexpr = cu_seqlens is not None
    G: tl.constexpr = HQ // H
    BT: tl.constexpr = 32
    BS: tl.constexpr = 32 if K <= 128 else 16
    # Start long causal tiles first and interleave heads to limit the final wave.
    pid = tl.program_id(0).to(tl.int64)
    i_bh = pid % (B * HQ)
    nv = tl.cdiv(V, BV)
    i_v = (pid // (B * HQ)) % nv
    i_t = tl.num_programs(0) // (B * HQ * nv) - 1 - pid // (B * HQ * nv)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // G

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        i_n = i_b
        bos, eos = (i_b * T).to(tl.int64), (i_b * T + T).to(tl.int64)
    RCP_LN2: tl.constexpr = 1.4426950216

    o_q = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_q = o_q < T
    m_qk = m_q[:, None] & (o_d[None, :] < K)
    p_q = q + (bos * HQ + i_hq) * K + o_q[:, None] * (HQ * K) + o_d[None, :]
    p_o = o + (bos * HQ + i_hq) * V + o_q[:, None] * (HQ * V) + o_v[None, :]
    if lse is not None:
        p_lse = lse + bos * HQ + i_hq + o_q * HQ

    p_pq = g_cumsum + (bos * HQ + i_hq) * K + o_q[:, None] * (HQ * K) + o_d[None, :]
    o_r = i_t * BT + tl.arange(0, 1)
    p_R = g_cumsum + (bos * HQ + i_hq) * K + o_r[:, None] * (HQ * K) + o_d[None, :]

    b_q = tl.load(p_q, mask=m_qk, other=0.0)
    b_pq = tl.load(p_pq, mask=m_qk, other=0.0).to(tl.float32)
    b_R = tl.load(p_R, mask=(o_r[:, None] < T) & (o_d[None, :] < K), other=0.0).to(tl.float32)
    # Keep the FP32 query for the diagonal and cast once for earlier tiles.
    q_scaled = b_q.to(tl.float32) * tl.exp2(b_pq - b_R)
    b_q_til = q_scaled.to(b_q.dtype)

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_m = tl.full([BT], float("-inf"), dtype=tl.float32)
    b_acc = tl.zeros([BT], dtype=tl.float32)

    if USE_SCALAR_G:
        p_cq = g_scalar_cumsum + bos * HQ + i_hq + o_q * HQ
        b_cq = tl.load(p_cq, mask=m_q, other=0.0).to(tl.float32)

    if USE_SINK_BIAS:
        b_sink_bias = tl.load(sink_bias + i_hq).to(tl.float32)
    else:
        b_sink_bias = None

    i_start = tl.maximum((i_t * BT - W + 1) // BS * BS, 0) if USE_WINDOW else 0

    b_R_t = tl.trans(b_R)

    # Every key block strictly before the query tile is complete.
    for i_s in range(i_start, i_t * BT, BS):
        o_k = i_s + tl.arange(0, BS)
        p_k = k + (bos * H + i_h) * K + o_d[:, None] + o_k[None, :] * (H * K)
        p_v = v + (bos * H + i_h) * V + o_k[:, None] * (H * V) + o_v[None, :]
        p_pk = g_cumsum + (bos * HQ + i_hq) * K + o_d[:, None] + o_k[None, :] * (HQ * K)

        b_k = tl.load(p_k, mask=(o_d[:, None] < K), other=0.0)
        b_v = tl.load(p_v, mask=(o_v[None, :] < V), other=0.0)
        b_pk = tl.load(p_pk, mask=(o_d[:, None] < K), other=0.0).to(tl.float32)
        b_k_til = (b_k.to(tl.float32) * tl.exp2(b_R_t - b_pk)).to(b_k.dtype)
        b_s = tl.dot(b_q_til, b_k_til) * scale * RCP_LN2

        if USE_SCALAR_G:
            b_ck = tl.load(g_scalar_cumsum + (bos + o_k) * HQ + i_hq).to(tl.float32)
            b_s += b_cq[:, None] - b_ck[None, :]
        if USE_WINDOW:
            b_s = tl.where((o_q[:, None] - o_k[None, :] < W), b_s, float("-inf"))

        b_m, b_mp = tl.maximum(b_m, tl.max(b_s, 1)), b_m
        b_mw = tl.where(b_m == float("-inf"), 0.0, b_m)
        b_r = tl.exp2(b_mp - b_mw)
        b_p = tl.exp2(b_s - b_mw[:, None])
        b_acc = b_acc * b_r + tl.sum(b_p, 1)
        b_o = b_o * b_r[:, None] + tl.dot(b_p.to(b_v.dtype), b_v)

    for offset in tl.static_range(0, BT, BS):
        i_s = i_t * BT + offset
        o_k = i_s + tl.arange(0, BS)
        m_k = o_k < T
        p_k = k + (bos * H + i_h) * K + o_d[:, None] + o_k[None, :] * (H * K)
        p_v = v + (bos * H + i_h) * V + o_k[:, None] * (H * V) + o_v[None, :]
        p_pk = g_cumsum + (bos * HQ + i_hq) * K + o_d[:, None] + o_k[None, :] * (HQ * K)

        if offset == 0:
            b_R_local_t = b_R_t
        else:
            # Per-sub-block local reference to prevent exp2 overflow.
            o_r = i_s + tl.arange(0, 1)
            p_R_local = g_cumsum + (bos * HQ + i_hq) * K + o_r[:, None] * (HQ * K) + o_d[None, :]
            b_R_local = tl.load(p_R_local, mask=(o_r[:, None] < T) & (o_d[None, :] < K), other=0.0).to(tl.float32)
            b_R_local_bc = tl.broadcast_to(b_R_local, (BT, BK))
            b_R_local_t = tl.trans(b_R_local)

        b_k = tl.load(p_k, mask=(o_d[:, None] < K) & m_k[None, :], other=0.0)
        b_v = tl.load(p_v, mask=m_k[:, None] & (o_v[None, :] < V), other=0.0)
        if BT == BS:
            # Query and key rows share the same per-query-head prefix.
            b_pk = tl.trans(b_pq)
        else:
            b_pk = tl.load(p_pk, mask=(o_d[:, None] < K) & m_k[None, :], other=0.0).to(tl.float32)

        # k_til in local frame: exp2 bounded by BS positions <= 110 (fp32-safe with BK dot).
        b_exp_k = b_R_local_t - b_pk
        b_exp_k = tl.where(b_exp_k > 110.0, tl.zeros_like(b_exp_k) + 110.0, b_exp_k)
        b_k_til = b_k.to(tl.float32) * tl.exp2(b_exp_k)

        if offset == 0:
            b_q_til_local = q_scaled
        else:
            # q_til in local frame; clamp exp for Q before sub-block (masked by causality).
            b_exp_q = tl.where(o_q[:, None] >= i_s, b_pq - b_R_local_bc, 0.0)
            b_q_til_local = b_q.to(tl.float32) * tl.exp2(b_exp_q)
        b_s = tl.dot(b_q_til_local, b_k_til) * scale * RCP_LN2

        if USE_SCALAR_G:
            b_ck = tl.load(g_scalar_cumsum + (bos + o_k) * HQ + i_hq, mask=m_k, other=0).to(tl.float32)
            b_s += b_cq[:, None] - b_ck[None, :]

        m_s = (o_q[:, None] >= o_k[None, :]) & m_k[None, :]
        if USE_WINDOW:
            m_s = m_s & (o_q[:, None] - o_k[None, :] < W)
        b_s = tl.where(m_s, b_s, float("-inf"))

        b_m, b_mp = tl.maximum(b_m, tl.max(b_s, 1)), b_m
        b_mw = tl.where(b_m == float("-inf"), 0.0, b_m)
        b_r = tl.exp2(b_mp - b_mw)
        b_p = tl.exp2(b_s - b_mw[:, None])
        b_acc = b_acc * b_r + tl.sum(b_p, 1)
        b_o = b_o * b_r[:, None] + tl.dot(b_p.to(b_v.dtype), b_v)

    if USE_SINK_BIAS:
        b_m = tl.where(b_m == float("-inf"), 0.0, b_m)
        b_acc += tl.exp2(b_sink_bias - b_m)

    b_o = b_o / b_acc[:, None]
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_q[:, None] & (o_v[None, :] < V))
    if lse is not None:
        if i_v == 0:
            b_m += tl.log2(b_acc)
            tl.store(p_lse, b_m.to(p_lse.dtype.element_ty), mask=m_q)


@triton.heuristics(
    {
        "USE_WINDOW": lambda args: args["W"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "USE_SCALAR_G": lambda args: args["g_scalar_cumsum"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def parallel_wall_attn_bwd_kernel_dq(
    q,
    k,
    v,
    g_cumsum,
    g_scalar_cumsum,
    lse,
    delta,
    do,
    dq,
    dg_cumsum,
    dg_scalar_cumsum,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    W: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_WINDOW: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_SCALAR_G: tl.constexpr,
):
    i_v, i_t = _tile_indices(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // G

    i_v64 = i_v.to(tl.int64)
    delta += i_v64 * B * T * HQ
    dq += i_v64 * B * T * HQ * K
    dg_cumsum += i_v64 * B * T * HQ * K
    if USE_SCALAR_G:
        dg_scalar_cumsum += i_v64 * B * T * HQ

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        i_n = i_b
        bos, eos = (i_b * T).to(tl.int64), (i_b * T + T).to(tl.int64)
    RCP_LN2: tl.constexpr = 1.4426950216
    LN2: tl.constexpr = 0.6931471805599453

    o_q = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_q = o_q < T
    m_qk = m_q[:, None] & (o_d[None, :] < K)
    m_o = m_q[:, None] & (o_v[None, :] < V)
    p_q = q + (bos * HQ + i_hq) * K + o_q[:, None] * (HQ * K) + o_d[None, :]
    p_pq = g_cumsum + (bos * HQ + i_hq) * K + o_q[:, None] * (HQ * K) + o_d[None, :]
    o_r = i_t * BT + tl.arange(0, 1)
    p_R = g_cumsum + (bos * HQ + i_hq) * K + o_r[:, None] * (HQ * K) + o_d[None, :]
    p_dq = dq + (bos * HQ + i_hq) * K + o_q[:, None] * (HQ * K) + o_d[None, :]
    p_dg = dg_cumsum + (bos * HQ + i_hq) * K + o_q[:, None] * (HQ * K) + o_d[None, :]
    p_do = do + (bos * HQ + i_hq) * V + o_q[:, None] * (HQ * V) + o_v[None, :]
    p_lse = lse + bos * HQ + i_hq + o_q * HQ
    p_delta = delta + bos * HQ + i_hq + o_q * HQ

    b_q = tl.load(p_q, mask=m_qk, other=0.0)
    b_pq = tl.load(p_pq, mask=m_qk, other=0.0).to(tl.float32)
    b_R = tl.load(p_R, mask=(o_r[:, None] < T) & (o_d[None, :] < K), other=0.0).to(tl.float32)
    # Off-diagonal q_til (bf16 tensor cores, exp2 <= 1).
    b_q_til = (b_q.to(tl.float32) * tl.exp2(b_pq - b_R)).to(b_q.dtype)

    b_do = tl.load(p_do, mask=m_o, other=0.0)
    b_lse = tl.load(p_lse, mask=m_q, other=0.0)
    b_delta = tl.load(p_delta, mask=m_q, other=0.0)

    b_dq_til = tl.zeros([BT, BK], dtype=tl.float32)

    if USE_SCALAR_G:
        p_cq = g_scalar_cumsum + bos * HQ + i_hq + o_q * HQ
        b_cq = tl.load(p_cq, mask=m_q, other=0.0).to(tl.float32)
        b_dc = tl.zeros([BT], dtype=tl.float32)

    i_start = tl.maximum((i_t * BT - W + 1) // BS * BS, 0) if USE_WINDOW else 0
    b_R_t = tl.trans(b_R)

    for i_s in range(i_start, i_t * BT, BS):
        o_k = i_s + tl.arange(0, BS)
        m_k = o_k < T
        p_k = k + (bos * H + i_h) * K + o_d[:, None] + o_k[None, :] * (H * K)
        p_v = v + (bos * H + i_h) * V + o_v[:, None] + o_k[None, :] * (H * V)
        p_pk = g_cumsum + (bos * HQ + i_hq) * K + o_d[:, None] + o_k[None, :] * (HQ * K)

        b_k = tl.load(p_k, mask=(o_d[:, None] < K) & m_k[None, :], other=0.0)
        b_pk = tl.load(p_pk, mask=(o_d[:, None] < K) & m_k[None, :], other=0.0).to(tl.float32)
        b_v = tl.load(p_v, mask=(o_v[:, None] < V) & m_k[None, :], other=0.0)
        b_k_til = (b_k.to(tl.float32) * tl.exp2(b_R_t - b_pk)).to(b_k.dtype)
        b_s = tl.dot(b_q_til, b_k_til) * scale * RCP_LN2

        if USE_SCALAR_G:
            b_ck = tl.load(g_scalar_cumsum + (bos + o_k) * HQ + i_hq, mask=m_k, other=0).to(tl.float32)
            b_s += b_cq[:, None] - b_ck[None, :]
        if USE_WINDOW:
            b_s = tl.where((o_q[:, None] - o_k[None, :] < W) & m_k[None, :], b_s, float("-inf"))
        b_p = tl.exp2(b_s - b_lse[:, None])
        b_dp = tl.dot(b_do, b_v)
        b_ds = b_p * (b_dp.to(tl.float32) - b_delta[:, None])
        b_dq_til = tl.dot(b_ds.to(b_k.dtype), tl.trans(b_k_til), b_dq_til)
        if USE_SCALAR_G:
            b_dc += tl.sum(b_ds, 1)

    # Diagonal: use per-sub-block local reference to prevent exp2 overflow.
    # Accumulate dq_diag directly in output space to avoid large frame corrections.
    b_dq_diag = tl.zeros([BT, BK], dtype=tl.float32)

    for i_s in range(i_t * BT, min((i_t + 1) * BT, T), BS):
        o_k = i_s + tl.arange(0, BS)
        m_k = o_k < T
        p_k = k + (bos * H + i_h) * K + o_d[:, None] + o_k[None, :] * (H * K)
        p_v = v + (bos * H + i_h) * V + o_v[:, None] + o_k[None, :] * (H * V)
        p_pk = g_cumsum + (bos * HQ + i_hq) * K + o_d[:, None] + o_k[None, :] * (HQ * K)

        o_r = i_s + tl.arange(0, 1)
        p_R_local = g_cumsum + (bos * HQ + i_hq) * K + o_r[:, None] * (HQ * K) + o_d[None, :]
        b_R_local = tl.load(p_R_local, mask=(o_r[:, None] < T) & (o_d[None, :] < K), other=0.0).to(tl.float32)
        b_R_local_bc = tl.broadcast_to(b_R_local, (BT, BK))
        b_R_local_t = tl.trans(b_R_local)

        b_k = tl.load(p_k, mask=(o_d[:, None] < K) & m_k[None, :], other=0.0)
        b_pk = tl.load(p_pk, mask=(o_d[:, None] < K) & m_k[None, :], other=0.0).to(tl.float32)
        b_v = tl.load(p_v, mask=(o_v[:, None] < V) & m_k[None, :], other=0.0)

        # Local-ref k_til: exp2 arg bounded by BS positions <= 110 (fp32-safe with BK dot).
        b_exp_k = b_R_local_t - b_pk
        b_exp_k = tl.where(b_exp_k > 110.0, tl.zeros_like(b_exp_k) + 110.0, b_exp_k)
        b_k_til = b_k.to(tl.float32) * tl.exp2(b_exp_k)

        # q_til in local frame for computing scores.
        b_q_til_local = b_q.to(tl.float32) * tl.exp2(tl.where(o_q[:, None] >= i_s, b_pq - b_R_local_bc, 0.0))
        b_s = tl.dot(b_q_til_local, b_k_til) * scale * RCP_LN2

        if USE_SCALAR_G:
            b_ck = tl.load(g_scalar_cumsum + (bos + o_k) * HQ + i_hq, mask=m_k, other=0).to(tl.float32)
            b_s += b_cq[:, None] - b_ck[None, :]

        if USE_WINDOW:
            b_p = tl.where(
                (o_q[:, None] >= o_k[None, :]) & (o_q[:, None] - o_k[None, :] < W) & m_k[None, :],
                tl.exp2(b_s - b_lse[:, None]),
                0,
            )
        else:
            b_p = tl.where((o_q[:, None] >= o_k[None, :]) & m_k[None, :], tl.exp2(b_s - b_lse[:, None]), 0)

        b_dp = tl.dot(b_do, b_v)
        b_ds = b_p * (b_dp.to(tl.float32) - b_delta[:, None])
        # dq_sub in local frame; convert to output space: dq += dq_sub * scale * tl.exp2(Pq - R_local).
        # For Q < sub-block start: causal mask makes ds=0, but mask explicitly to kill fp noise.
        b_dq_sub = tl.dot(b_ds.to(tl.float32), tl.trans(b_k_til))
        m_q_causal = (o_q >= i_s)[:, None]
        b_dq_diag += tl.where(m_q_causal, b_dq_sub * tl.exp2(b_pq - b_R_local_bc), 0.0)
        if USE_SCALAR_G:
            b_dc += tl.sum(b_ds, 1)

    # Off-diagonal (chunk-ref) + diagonal (direct output space).
    b_dq = (b_dq_til * scale) * tl.exp2(b_pq - b_R) + b_dq_diag * scale

    # Structural: b_dg derived from b_dq (saves [BT,BK] fp32 accumulator).
    b_dg = LN2 * b_q.to(tl.float32) * b_dq
    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_qk)
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_qk)
    if USE_SCALAR_G:
        p_dc = dg_scalar_cumsum + bos * HQ + i_hq + o_q * HQ
        tl.store(p_dc, b_dc.to(p_dc.dtype.element_ty), mask=m_q)


@triton.heuristics(
    {
        "USE_WINDOW": lambda args: args["W"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "USE_SCALAR_G": lambda args: args["g_scalar_cumsum"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def parallel_wall_attn_bwd_kernel_dkv(
    q,
    k,
    v,
    g_cumsum,
    g_scalar_cumsum,
    lse,
    delta,
    do,
    dk,
    dv,
    dg_cumsum,
    dg_scalar_cumsum,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    W: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_WINDOW: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_SCALAR_G: tl.constexpr,
    DIAG_BF16: tl.constexpr,
):
    i_v, i_t = _tile_indices(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // G

    i_v64 = i_v.to(tl.int64)
    delta += i_v64 * B * T * HQ
    dk += i_v64 * B * T * HQ * K
    dg_cumsum += i_v64 * B * T * HQ * K
    if USE_SCALAR_G:
        dg_scalar_cumsum += i_v64 * B * T * HQ

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        i_n = i_b
        bos, eos = (i_b * T).to(tl.int64), (i_b * T + T).to(tl.int64)
    RCP_LN2: tl.constexpr = 1.4426950216
    LN2: tl.constexpr = 0.6931471805599453

    o_k = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < T
    m_kk = m_k[:, None] & (o_d[None, :] < K)
    m_kv = m_k[:, None] & (o_v[None, :] < V)
    p_k = k + (bos * H + i_h) * K + o_k[:, None] * (H * K) + o_d[None, :]
    p_pk = g_cumsum + (bos * HQ + i_hq) * K + o_k[:, None] * (HQ * K) + o_d[None, :]
    p_v = v + (bos * H + i_h) * V + o_k[:, None] * (H * V) + o_v[None, :]
    p_dk = dk + (bos * HQ + i_hq) * K + o_k[:, None] * (HQ * K) + o_d[None, :]
    p_dv = dv + (bos * HQ + i_hq) * V + o_k[:, None] * (HQ * V) + o_v[None, :]
    p_dg = dg_cumsum + (bos * HQ + i_hq) * K + o_k[:, None] * (HQ * K) + o_d[None, :]

    b_k = tl.load(p_k, mask=m_kk, other=0.0)
    b_pk = tl.load(p_pk, mask=m_kk, other=0.0).to(tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    b_v = tl.load(p_v, mask=m_kv, other=0.0)
    b_dv = tl.zeros([BT, BV], dtype=tl.float32)

    if USE_SCALAR_G:
        p_ck = g_scalar_cumsum + bos * HQ + i_hq + o_k * HQ
        b_ck = tl.load(p_ck, mask=m_k, other=0.0).to(tl.float32)
        b_dc = tl.zeros([BT], dtype=tl.float32)

    for i_s in range(i_t * BT, min((i_t + 1) * BT, T), BS):
        o_q = i_s + tl.arange(0, BS)
        m_q = o_q < T
        o_r = i_s + tl.arange(0, 1)
        p_Rq = g_cumsum + (bos * HQ + i_hq) * K + o_r[:, None] * (HQ * K) + o_d[None, :]
        p_q = q + (bos * HQ + i_hq) * K + o_q[:, None] * (HQ * K) + o_d[None, :]
        p_pq = g_cumsum + (bos * HQ + i_hq) * K + o_q[:, None] * (HQ * K) + o_d[None, :]
        p_do = do + (bos * HQ + i_hq) * V + o_q[:, None] * (HQ * V) + o_v[None, :]
        p_lse = lse + bos * HQ + i_hq + o_q * HQ
        p_delta = delta + bos * HQ + i_hq + o_q * HQ

        b_Rq = tl.load(p_Rq, mask=(o_r[:, None] < T) & (o_d[None, :] < K), other=0.0).to(tl.float32)
        b_Rq_bc_k = tl.broadcast_to(b_Rq, (BT, BK))
        b_Rq_bc_q = tl.broadcast_to(b_Rq, (BS, BK))
        b_q = tl.load(p_q, mask=m_q[:, None] & (o_d[None, :] < K), other=0.0)
        m_pq = m_q[:, None] & (o_d[None, :] < K)
        b_pq = tl.load(p_pq, mask=m_pq, other=0.0).to(tl.float32)
        b_pq = tl.where(m_pq, b_pq, b_Rq_bc_q)
        b_exp_k = b_Rq_bc_k - b_pk
        # Non-causal keys (key_pos > last query in sub-block) can have
        # exp_k >> 110, overflowing the gradient headroom.  The causal mask
        # zeros their contribution in b_p, but inf*0 = NaN poisons b_dk/b_dg.
        # Clamp to 110 (fp32-safe with BK/BS dot accumulation) so products
        # in dg accumulation stay well within fp32.
        b_exp_k = tl.where(b_exp_k > 110.0, tl.zeros_like(b_exp_k) + 110.0, b_exp_k)
        b_exp_k_val = tl.exp2(b_exp_k)  # CSE: reused for k_til and final dk scaling
        if DIAG_BF16:
            # Fast path: bf16 tensor cores, fp32 accumulation.
            b_q_til = (b_q.to(tl.float32) * tl.exp2(b_pq - b_Rq_bc_q)).to(b_q.dtype)
            b_k_til = (b_k.to(tl.float32) * b_exp_k_val).to(b_k.dtype)
        else:
            # Precise path: fp32 tensor cores.
            b_q_til = b_q.to(tl.float32) * tl.exp2(b_pq - b_Rq_bc_q)
            b_k_til = b_k.to(tl.float32) * b_exp_k_val
        b_do = tl.load(p_do, mask=m_q[:, None] & (o_v[None, :] < V), other=0.0)
        b_lse = tl.load(p_lse, mask=m_q, other=0.0)
        b_delta = tl.load(p_delta, mask=m_q, other=0.0)
        b_s = tl.dot(b_k_til, tl.trans(b_q_til)) * scale * RCP_LN2
        if USE_SCALAR_G:
            b_cq = tl.load(g_scalar_cumsum + (bos + o_q) * HQ + i_hq, mask=m_q, other=0).to(tl.float32)
            b_s += b_cq[None, :] - b_ck[:, None]
        if USE_WINDOW:
            b_p = tl.where(
                (o_k[:, None] <= o_q[None, :]) & (o_q[None, :] - o_k[:, None] < W) & m_q[None, :],
                tl.exp2(b_s - b_lse[None, :]),
                0,
            )
        else:
            b_p = tl.where((o_k[:, None] <= o_q[None, :]) & m_q[None, :], tl.exp2(b_s - b_lse[None, :]), 0)
        b_dv = tl.dot(b_p.to(b_do.dtype), b_do, b_dv)
        b_dp = tl.dot(b_v, tl.trans(b_do))
        b_ds = b_p * (b_dp - b_delta[None, :])
        if DIAG_BF16:
            b_dk_til = tl.dot(b_ds.to(b_q.dtype), b_q_til)
        else:
            b_dk_til = tl.dot(b_ds.to(tl.float32), b_q_til)
        b_dk += (b_dk_til * scale) * b_exp_k_val
        if USE_SCALAR_G:
            b_dc -= tl.sum(b_ds, 1)

    i_end = min(tl.cdiv(T, BS) * BS, (i_t + 1) * BT + W - 1) if USE_WINDOW else tl.cdiv(T, BS) * BS

    for i_s in range((i_t + 1) * BT, i_end, BS):
        o_q = i_s + tl.arange(0, BS)
        m_q = o_q < T
        o_r = i_s + tl.arange(0, 1)
        p_Rq = g_cumsum + (bos * HQ + i_hq) * K + o_r[:, None] * (HQ * K) + o_d[None, :]
        p_q = q + (bos * HQ + i_hq) * K + o_q[:, None] * (HQ * K) + o_d[None, :]
        p_pq = g_cumsum + (bos * HQ + i_hq) * K + o_q[:, None] * (HQ * K) + o_d[None, :]
        p_do = do + (bos * HQ + i_hq) * V + o_q[:, None] * (HQ * V) + o_v[None, :]
        p_lse = lse + bos * HQ + i_hq + o_q * HQ
        p_delta = delta + bos * HQ + i_hq + o_q * HQ

        b_Rq = tl.load(p_Rq, mask=(o_r[:, None] < T) & (o_d[None, :] < K), other=0.0).to(tl.float32)
        b_Rq_bc_k = tl.broadcast_to(b_Rq, (BT, BK))
        b_Rq_bc_q = tl.broadcast_to(b_Rq, (BS, BK))
        b_q = tl.load(p_q, mask=m_q[:, None] & (o_d[None, :] < K), other=0.0)
        m_pq = m_q[:, None] & (o_d[None, :] < K)
        b_pq = tl.load(p_pq, mask=m_pq, other=0.0).to(tl.float32)
        b_pq = tl.where(m_pq, b_pq, b_Rq_bc_q)
        b_q_til = (b_q.to(tl.float32) * tl.exp2(b_pq - b_Rq_bc_q)).to(b_q.dtype)
        b_exp_k_off = b_Rq_bc_k - b_pk
        b_exp_k_off_val = tl.exp2(b_exp_k_off)  # CSE: reused for k_til and final dk scaling
        b_k_til = (b_k.to(tl.float32) * b_exp_k_off_val).to(b_k.dtype)
        b_do = tl.load(p_do, mask=m_q[:, None] & (o_v[None, :] < V), other=0.0)
        b_lse = tl.load(p_lse, mask=m_q, other=0.0)
        b_delta = tl.load(p_delta, mask=m_q, other=0.0)
        b_s = tl.dot(b_k_til, tl.trans(b_q_til)) * scale * RCP_LN2
        if USE_SCALAR_G:
            b_cq = tl.load(g_scalar_cumsum + (bos + o_q) * HQ + i_hq, mask=m_q, other=0).to(tl.float32)
            b_s += b_cq[None, :] - b_ck[:, None]
        if USE_WINDOW:
            b_p = tl.where((o_q[None, :] - o_k[:, None] < W) & m_q[None, :], tl.exp2(b_s - b_lse[None, :]), 0)
        else:
            b_p = tl.where(m_q[None, :], tl.exp2(b_s - b_lse[None, :]), 0)
        b_dv = tl.dot(b_p.to(b_do.dtype), b_do, b_dv)
        b_dp = tl.dot(b_v, tl.trans(b_do))
        b_ds = b_p * (b_dp - b_delta[None, :])
        b_dk_til = tl.dot(b_ds.to(b_q.dtype), b_q_til)
        b_dk += (b_dk_til * scale) * b_exp_k_off_val
        if USE_SCALAR_G:
            b_dc -= tl.sum(b_ds, 1)

    # Structural: b_dg derived from b_dk (saves [BT,BK] fp32 accumulator).
    b_dg = -LN2 * b_k.to(tl.float32) * b_dk
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_kk)
    tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_kv)
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_kk)
    if USE_SCALAR_G:
        p_dc = dg_scalar_cumsum + bos * HQ + i_hq + o_k * HQ
        tl.store(p_dc, b_dc.to(p_dc.dtype.element_ty), mask=m_k)


def parallel_wall_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_cumsum: torch.Tensor,
    sink_bias: torch.Tensor | None,
    scale: float,
    g_scalar_cumsum: torch.Tensor | None = None,
    window_size: int | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    save_lse: bool = True,
):
    B, T, H, K, V = *k.shape, v.shape[-1]
    HQ = q.shape[2]
    BK = max(16, triton.next_power_of_2(K))
    BV = min(64, max(16, triton.next_power_of_2(V)))
    NV = triton.cdiv(V, BV)
    BT = 32
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = len(chunk_indices) if chunk_indices is not None else triton.cdiv(T, BT)
    o = v.new_empty((B, T, HQ, V))
    lse = q.new_empty((B, T, HQ), dtype=torch.float32) if save_lse else None
    parallel_wall_attn_fwd_kernel[(NV * NT * B * HQ,)](
        q,
        k,
        v,
        o,
        g_cumsum,
        g_scalar_cumsum,
        sink_bias,
        lse,
        scale,
        cu_seqlens,
        chunk_indices,
        T,
        window_size,
        B,
        H,
        HQ,
        K,
        V,
        BK,
        BV,
        num_warps=4,
        num_stages=1,
        **_FWD_OPTIONS,
    )
    return o, lse


def parallel_wall_attn_bwd_preprocess(
    o: torch.Tensor,
    do: torch.Tensor,
    BV: int,
) -> torch.Tensor:
    V = o.shape[-1]
    NV = triton.cdiv(V, BV)
    N = o.numel() // V
    delta = torch.empty(NV, *o.shape[:-1], dtype=torch.float, device=o.device)
    parallel_wall_attn_bwd_kernel_preprocess[(NV * N,)](
        o=o,
        do=do,
        delta=delta,
        N=N,
        V=V,
        BV=BV,
    )
    return delta


def parallel_wall_attn_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    g_cumsum: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    sink_bias: torch.Tensor | None = None,
    scale: float | None = None,
    g_scalar_cumsum: torch.Tensor | None = None,
    window_size: int | None = None,
    cu_seqlens: torch.LongTensor | None = None,
):
    B, T, H, K, V = *k.shape, v.shape[-1]
    HQ = q.shape[2]
    G = HQ // H
    BK = max(triton.next_power_of_2(K), 16)
    BV = min(64, max(triton.next_power_of_2(V), 16))
    NV = triton.cdiv(V, BV)
    BT, BS = (64, 32) if BK <= 64 else (32, 16)
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = len(chunk_indices) if chunk_indices is not None else triton.cdiv(T, BT)
    grid = (NV * NT, B * HQ)
    extra = dict(BT=BT, BS=BS, num_warps=4, num_stages=1)
    delta = parallel_wall_attn_bwd_preprocess(o, do, BV)

    partial_dtype = k.dtype if NV == 1 and H == HQ else torch.float
    dq = torch.empty(NV, B, T, HQ, K, dtype=partial_dtype, device=q.device)

    dg_cumsum = torch.empty(NV, B, T, HQ, K, dtype=torch.float, device=q.device)

    if g_scalar_cumsum is not None:
        dg_scalar_cumsum = torch.empty(NV, B, T, HQ, dtype=torch.float, device=q.device)
    else:
        dg_scalar_cumsum = None

    parallel_wall_attn_bwd_kernel_dq[grid](
        q=q,
        k=k,
        v=v,
        g_cumsum=g_cumsum,
        g_scalar_cumsum=g_scalar_cumsum,
        lse=lse,
        delta=delta,
        do=do,
        dq=dq,
        dg_cumsum=dg_cumsum,
        dg_scalar_cumsum=dg_scalar_cumsum,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        W=window_size,
        B=B,
        H=H,
        HQ=HQ,
        G=G,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        **extra,
    )
    # reduce query-side partials before allocating key-side partials to bound peak temporary memory
    if NV > 1:
        dq = dq.sum(0)
        dg_cumsum = dg_cumsum.sum(0)
        if g_scalar_cumsum is not None:
            dg_scalar_cumsum = dg_scalar_cumsum.sum(0)
    else:
        dq = dq[0]
        dg_cumsum = dg_cumsum[0]
        if g_scalar_cumsum is not None:
            dg_scalar_cumsum = dg_scalar_cumsum[0]

    dk = torch.empty(NV, B, T, HQ, K, dtype=partial_dtype, device=q.device)
    dv = torch.empty(B, T, HQ, V, dtype=v.dtype if H == HQ else torch.float, device=q.device)
    dg_cumsum_k = torch.empty(NV, B, T, HQ, K, dtype=torch.float, device=q.device)
    if g_scalar_cumsum is not None:
        dg_scalar_cumsum_k = torch.empty(NV, B, T, HQ, dtype=torch.float, device=q.device)
    else:
        dg_scalar_cumsum_k = None

    parallel_wall_attn_bwd_kernel_dkv[grid](
        q=q,
        k=k,
        v=v,
        g_cumsum=g_cumsum,
        g_scalar_cumsum=g_scalar_cumsum,
        lse=lse,
        delta=delta,
        do=do,
        dk=dk,
        dv=dv,
        dg_cumsum=dg_cumsum_k,
        dg_scalar_cumsum=dg_scalar_cumsum_k,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        W=window_size,
        B=B,
        H=H,
        HQ=HQ,
        G=G,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        DIAG_BF16=q.dtype == torch.bfloat16,
        **extra,
    )
    if NV > 1:
        dk = dk.sum(0)
        dg_cumsum_k = dg_cumsum_k.sum(0)
        if g_scalar_cumsum is not None:
            dg_scalar_cumsum_k = dg_scalar_cumsum_k.sum(0)
    else:
        dk = dk[0]
        dg_cumsum_k = dg_cumsum_k[0]
        if g_scalar_cumsum is not None:
            dg_scalar_cumsum_k = dg_scalar_cumsum_k[0]

    dk = reduce(dk, "b t (h g) k -> b t h k", g=G, reduction="sum")
    dv = reduce(dv, "b t (h g) v -> b t h v", g=G, reduction="sum")
    dg_cumsum.add_(dg_cumsum_k)

    if g_scalar_cumsum is not None:
        dg_scalar_cumsum.add_(dg_scalar_cumsum_k)

    dsink_bias = None
    if sink_bias is not None:
        p_sink_bias = torch.exp2(sink_bias[None, None, :] - lse)
        delta_total = delta.sum(0) if NV > 1 else delta[0]
        dsink_bias = -(p_sink_bias * delta_total).sum((0, 1))

    return dq, dk, dv, dg_cumsum, dsink_bias, dg_scalar_cumsum


class WallParallelAttentionFunction(torch.autograd.Function):
    r"""Wall Attention: per-channel prefix :math:`P` (log_2); scores use
    :math:`\sum_n q_{in} k_{jn} \exp_2(P_{in}-P_{jn})` via per-Q-block reference
    :math:`R_n=P_{i_t\cdot BT,n}` inside :func:`parallel_wall_attn_fwd_kernel`."""

    @staticmethod
    @input_guard
    @torch.amp.custom_fwd(device_type="musa")
    def forward(ctx, q, k, v, g, sink_bias, scale, window_size, cu_seqlens, g_scalar=None):
        P = _gate_prefix(g, cu_seqlens)

        if g_scalar is not None:
            c = chunk_global_cumsum(g_scalar, cu_seqlens=cu_seqlens, scale=RCP_LN2)
        else:
            c = None

        sink_bias_scaled = sink_bias * RCP_LN2 if sink_bias is not None else None
        o, lse = parallel_wall_attn_fwd(
            q=q,
            k=k,
            v=v,
            g_cumsum=P,
            sink_bias=sink_bias_scaled,
            scale=scale,
            g_scalar_cumsum=c,
            window_size=window_size,
            cu_seqlens=cu_seqlens,
        )

        ctx.save_for_backward(q, k, v, o, P, lse, sink_bias_scaled, c)
        ctx.scale = scale
        ctx.window_size = window_size
        ctx.cu_seqlens = cu_seqlens
        return o.to(q.dtype)

    @staticmethod
    @input_guard
    @torch.amp.custom_bwd(device_type="musa")
    def backward(ctx, do):
        q, k, v, o, P, lse, sink_bias_scaled, c = ctx.saved_tensors

        dq, dk, dv, dP, dsink_bias, dc = parallel_wall_attn_bwd(
            q=q,
            k=k,
            v=v,
            o=o,
            g_cumsum=P,
            lse=lse,
            do=do,
            sink_bias=sink_bias_scaled,
            scale=ctx.scale,
            g_scalar_cumsum=c,
            window_size=ctx.window_size,
            cu_seqlens=ctx.cu_seqlens,
        )

        # The kernel emits dP with an LN2 factor (b_dg = LN2 * q * dq); the forward set
        # P = cumsum(g) * RCP_LN2, so dL/dg = RCP_LN2 * reverse_cumsum(dP) (nets the LN2).
        dg = chunk_global_cumsum(dP, cu_seqlens=ctx.cu_seqlens, reverse=True, scale=RCP_LN2)

        if dc is not None:
            dg_scalar = chunk_global_cumsum(dc, cu_seqlens=ctx.cu_seqlens, reverse=True)
        else:
            dg_scalar = None

        return dq.to(q), dk.to(k), dv.to(v), dg, dsink_bias, None, None, None, dg_scalar


def parallel_wall_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    *,
    g_scalar: torch.Tensor | None = None,
    sink_bias: torch.Tensor | None = None,
    scale: float | None = None,
    window_size: int | None = None,
    cu_seqlens: torch.LongTensor | None = None,
) -> torch.Tensor:
    r"""Wall parallel attention (training / prefill forward + backward).

    Scores use a per-channel multiplicative decay: with :math:`P = \mathrm{cumsum}(g)`
    in :math:`\log_2` space, the logit for pair :math:`(i, j)` is
    :math:`\mathrm{scale} \sum_n q_{in} k_{jn} \exp_2(P_{in} - P_{jn})`.

    Args:
        q (torch.Tensor):
            Queries of shape ``[B, T, HQ, K]``.
        k (torch.Tensor):
            Keys of shape ``[B, T, H, K]`` (``H`` may be < ``HQ`` for GQA).
        v (torch.Tensor):
            Values of shape ``[B, T, H, V]``.
        g (torch.Tensor):
            Per-channel log-decay of shape ``[B, T, HQ, K]`` (cumsum'd internally).
        g_scalar (torch.Tensor, Optional):
            FoX-style additive scalar gate of shape ``[B, T, HQ]``. Default: `None`.
        sink_bias (torch.Tensor, Optional):
            Attention-sink logit of shape ``[HQ]``. Default: `None`.
        scale (float, Optional):
            Softmax scale. If `None`, defaults to ``K ** -0.5``. Default: `None`.
        window_size (int, Optional):
            Sliding-window width (causal). Default: `None`.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative seqlens of shape ``[N + 1]`` for varlen packing
            (requires ``B == 1``). Default: `None`.

    Returns:
        Attention output of shape ``[B, T, HQ, V]``.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or q.shape != g.shape:
        raise ValueError("Expected [B,T,H,D] tensors with matching q and g")
    if k.shape[:3] != v.shape[:3] or q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        raise ValueError("Incompatible query, key and value shapes")
    if not v.shape[3] or not k.shape[2] or q.shape[2] % k.shape[2] or not 0 < k.shape[-1] <= 256:
        raise ValueError("Expected HQ divisible by H and 1 <= K <= 256")
    if cu_seqlens is not None and (
        cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or cu_seqlens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Expected an integer vector of cumulative lengths")
    if any(x is not None and x.device != q.device for x in (k, v, g, g_scalar, sink_bias, cu_seqlens)):
        raise ValueError("Wall attention inputs must share a device")
    if q.dtype != k.dtype:
        raise ValueError("Query and key must have the same dtype")
    if window_size is not None and window_size <= 0:
        raise ValueError("Expected a positive window size")
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if g_scalar is not None and g_scalar.shape != q.shape[:-1]:
        raise ValueError(f"`g_scalar` must be [B, T, HQ] matching q.shape[:-1]; got {g_scalar.shape}")
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError("`cu_seqlens` (varlen) requires batch size 1")
    if sink_bias is not None and sink_bias.shape != (q.shape[2],):
        raise ValueError(f"`sink_bias` must be [HQ]; got {sink_bias.shape}")
    if q.numel() == 0:
        zero = sum(x.sum() for x in (q, k, v, g, g_scalar, sink_bias) if x is not None) * 0
        return q.new_empty((*q.shape[:3], v.shape[-1])) + zero.to(q.dtype)
    if (
        not torch.is_grad_enabled()
        and cu_seqlens is None
        and g_scalar is None
        and sink_bias is None
        and q.device.index == torch.musa.current_device()
    ):
        # Inference needs neither autograd context nor row log-normalizers.
        prefix = _gate_prefix(g.contiguous(), None, inference=True)
        output, _ = parallel_wall_attn_fwd(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            prefix,
            None,
            scale,
            window_size=window_size,
            save_lse=False,
        )
        return output.to(q.dtype)
    return WallParallelAttentionFunction.apply(q, k, v, g, sink_bias, scale, window_size, cu_seqlens, g_scalar)
