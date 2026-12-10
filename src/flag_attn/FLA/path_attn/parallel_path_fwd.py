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

"""Super-chunk accelerated inter-chunk forward kernel for PaTH Attention."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets


@triton.heuristics(
    {
        "USE_GATE": lambda args: args["g_cumsum"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "USE_SUPERCHUNK": lambda args: args["hc_whole"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def parallel_path_fwd_kernel(
    q,
    k,
    k_large,
    v,
    o,
    o_new,
    g_cumsum,
    w1,
    w2,
    hc_whole,
    scale,
    L,
    L_new,
    M,
    cu_seqlens,
    indices,
    split_offsets,
    T,
    G: tl.constexpr,
    HQ: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    S: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_GATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_SUPERCHUNK: tl.constexpr,
):
    if IS_VARLEN:
        i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    else:
        i_bh = tl.program_id(0).to(tl.int64)
        i_t = (tl.cdiv(T, BT) - 1 - tl.program_id(1)).to(tl.int64)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // G

    if IS_VARLEN:
        i_n = tl.load(indices + i_t * 2).to(tl.int32)
        i_t = tl.load(indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        if USE_SUPERCHUNK:
            boh_large = tl.load(split_offsets + i_n).to(tl.int64)
        else:
            boh_large = tl.cast(0, tl.int64)
    else:
        i_n = i_b
        bos = (i_n * T).to(tl.int64)
        if USE_SUPERCHUNK:
            boh_large = (i_n * tl.cdiv(T, S)).to(tl.int64)
        else:
            boh_large = tl.cast(0, tl.int64)

    o_q = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    m_q = o_q < T
    m_d = o_d < K
    m_v = o_v < V
    m_o = m_q[:, None] & m_v[None, :]

    p_q = q + (bos * HQ + i_hq) * K + o_q[:, None] * (HQ * K) + o_d[None, :]
    b_q = tl.zeros([BT, BK], dtype=tl.float32)
    b_q += tl.load(p_q, mask=m_q[:, None] & m_d[None, :], other=0.0)
    sm_scale = scale * 1.44269504

    p_o = o + (bos * HQ + i_hq) * V + o_q[:, None] * (HQ * V) + o_v[None, :]
    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_o += tl.load(p_o, mask=m_o, other=0.0)

    b_l = tl.load(L + bos * HQ + i_hq + o_q * HQ, mask=m_q, other=0.0)
    b_m = tl.load(M + bos * HQ + i_hq + o_q * HQ, mask=m_q, other=0.0)

    if USE_GATE:
        b_g_cumsum_q = tl.load(g_cumsum + bos * HQ + i_hq + o_q * HQ, mask=m_q, other=0.0)
    else:
        b_g_cumsum_q = None

    k_base = k + (bos * H + i_h) * K
    v_base = v + (bos * H + i_h) * V
    w1_base = w1 + (bos * H + i_h) * K
    w2_base = w2 + (bos * H + i_h) * K
    if USE_GATE:
        g_base = g_cumsum + bos * HQ + i_hq

    # Phase A: intra-BT boundary sub-chunks (when BT > BS)
    for offset in range((i_t + 1) * BT - 2 * BS, i_t * BT - BS, -BS):
        o_k = offset + tl.arange(0, BS)
        m_k = o_k < T
        b_k = tl.load(k_base + o_d[:, None] + o_k[None, :] * (K * H), mask=m_d[:, None] & m_k[None, :], other=0.0)
        b_v = tl.load(v_base + o_k[:, None] * (V * H) + o_v[None, :], mask=m_k[:, None] & m_v[None, :], other=0.0)
        b_w1 = tl.load(w1_base + o_d[:, None] + o_k[None, :] * (K * H), mask=m_d[:, None] & m_k[None, :], other=0.0)
        b_w2 = tl.load(w2_base + o_k[:, None] * (K * H) + o_d[None, :], mask=m_k[:, None] & m_d[None, :], other=0.0)

        m_s = (o_q >= (offset + BS)) & m_q
        b_q_k = b_q.to(b_k.dtype)
        b_s = tl.dot(b_q_k, b_k)
        if USE_GATE:
            b_g_cumsum_k = tl.load(g_base + o_k * HQ, mask=m_k, other=0.0)
            b_s = b_s + b_g_cumsum_q[:, None] - b_g_cumsum_k[None, :]
        b_s = tl.where(m_s[:, None] & m_k[None, :], b_s * sm_scale, float("-inf"))
        b_m_new = tl.maximum(b_m, tl.max(b_s, 1))
        alpha = tl.math.exp2(b_m - b_m_new)
        b_s = tl.math.exp2(b_s - b_m_new[:, None])
        b_o *= alpha[:, None]
        b_l = b_l * alpha + tl.sum(b_s, 1)
        b_m = b_m_new
        b_o = tl.dot(b_s.to(b_v.dtype), b_v, b_o)
        b_s2 = tl.dot(b_q.to(b_w1.dtype), b_w1)
        b_s2 = tl.where(m_s[:, None], b_s2, 0.0)
        b_q -= tl.dot(b_s2.to(b_w2.dtype), b_w2)

    if USE_SUPERCHUNK:
        curr_super_idx = (i_t * BT // S).to(tl.int32)
        curr_super_start = curr_super_idx * S

        # Phase B: remaining small BS-chunks inside the current super-chunk [curr_super_start, i_t * BT)
        for offset in range(i_t * BT - BS, curr_super_start - BS, -BS):
            o_k = offset + tl.arange(0, BS)
            b_k = tl.load(k_base + o_d[:, None] + o_k[None, :] * (K * H), mask=m_d[:, None], other=0.0)
            b_v = tl.load(v_base + o_k[:, None] * (V * H) + o_v[None, :], mask=m_v[None, :], other=0.0)
            b_w1 = tl.load(w1_base + o_d[:, None] + o_k[None, :] * (K * H), mask=m_d[:, None], other=0.0)
            b_w2 = tl.load(w2_base + o_k[:, None] * (K * H) + o_d[None, :], mask=m_d[None, :], other=0.0)

            b_s = tl.dot(b_q.to(b_k.dtype), b_k)
            if USE_GATE:
                b_g_cumsum_k = tl.load(g_base + o_k * HQ)
                b_s = b_s + b_g_cumsum_q[:, None] - b_g_cumsum_k[None, :]
            b_s = b_s * sm_scale
            b_m_new = tl.maximum(b_m, tl.max(b_s, 1))
            alpha = tl.math.exp2(b_m - b_m_new)
            b_s = tl.math.exp2(b_s - b_m_new[:, None])
            b_o *= alpha[:, None]
            b_l = b_l * alpha + tl.sum(b_s, 1)
            b_m = b_m_new
            b_o = tl.dot(b_s.to(b_v.dtype), b_v, b_o)
            b_s2 = tl.dot(b_q.to(b_w1.dtype), b_w1)
            b_q -= tl.dot(b_s2.to(b_w2.dtype), b_w2)

        # Phase C: all strictly earlier super-chunks (pure FlashAttention inner loop + 1 Q @ H per S tokens!)
        k_large_base = k_large + (bos * H + i_h) * K
        hc_base = hc_whole + (boh_large * H + i_h) * K * K
        stride_hc = H * K * K

        for i_s in range(curr_super_idx - 1, -1, -1):
            b_q_k = b_q.to(k_large.dtype.element_ty)
            s_start = i_s * S
            for sub in range(0, S, BS):
                o_k = s_start + sub + tl.arange(0, BS)
                b_k = tl.load(k_large_base + o_d[:, None] + o_k[None, :] * (K * H), mask=m_d[:, None], other=0.0)
                b_v = tl.load(v_base + o_k[:, None] * (V * H) + o_v[None, :], mask=m_v[None, :], other=0.0)

                b_s = tl.dot(b_q_k, b_k)
                if USE_GATE:
                    b_g_cumsum_k = tl.load(g_base + o_k * HQ)
                    b_s = b_s + b_g_cumsum_q[:, None] - b_g_cumsum_k[None, :]
                b_s = b_s * sm_scale
                b_m_new = tl.maximum(b_m, tl.max(b_s, 1))
                alpha = tl.math.exp2(b_m - b_m_new)
                b_s = tl.math.exp2(b_s - b_m_new[:, None])
                b_o *= alpha[:, None]
                b_l = b_l * alpha + tl.sum(b_s, 1)
                b_m = b_m_new
                b_o = tl.dot(b_s.to(b_v.dtype), b_v, b_o)

            if i_s > 0:
                b_h = tl.load(
                    hc_base + i_s * stride_hc + o_d[:, None] * K + o_d[None, :],
                    mask=m_d[:, None] & m_d[None, :],
                    other=0.0,
                )
                b_q -= tl.dot(b_q.to(b_h.dtype), b_h)
    else:
        for offset in range(i_t * BT - BS, -BS, -BS):
            o_k = offset + tl.arange(0, BS)
            b_k = tl.load(k_base + o_d[:, None] + o_k[None, :] * (K * H), mask=m_d[:, None], other=0.0)
            b_v = tl.load(v_base + o_k[:, None] * (V * H) + o_v[None, :], mask=m_v[None, :], other=0.0)
            b_w1 = tl.load(w1_base + o_d[:, None] + o_k[None, :] * (K * H), mask=m_d[:, None], other=0.0)
            b_w2 = tl.load(w2_base + o_k[:, None] * (K * H) + o_d[None, :], mask=m_d[None, :], other=0.0)

            b_s = tl.dot(b_q.to(b_k.dtype), b_k)
            if USE_GATE:
                b_g_cumsum_k = tl.load(g_base + o_k * HQ)
                b_s = b_s + b_g_cumsum_q[:, None] - b_g_cumsum_k[None, :]
            b_s = b_s * sm_scale
            b_m_new = tl.maximum(b_m, tl.max(b_s, 1))
            alpha = tl.math.exp2(b_m - b_m_new)
            b_s = tl.math.exp2(b_s - b_m_new[:, None])
            b_o *= alpha[:, None]
            b_l = b_l * alpha + tl.sum(b_s, 1)
            b_m = b_m_new
            b_o = tl.dot(b_s.to(b_v.dtype), b_v, b_o)
            b_s2 = tl.dot(b_q.to(b_w1.dtype), b_w1)
            b_q -= tl.dot(b_s2.to(b_w2.dtype), b_w2)

    b_o = b_o / b_l[:, None]
    tl.store(o_new + (bos * HQ + i_hq) * V + o_q[:, None] * (HQ * V) + o_v[None, :], b_o.to(o_new.dtype.element_ty), mask=m_o)
    b_l = tl.math.log2(b_l) + b_m
    tl.store(L_new + (bos * HQ + i_hq) + o_q * HQ, b_l.to(L_new.dtype.element_ty), mask=m_q)


def parallel_path_fwd_fn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    g_cumsum: torch.Tensor | None,
    w1: torch.Tensor,
    w2: torch.Tensor,
    scale: float,
    L: torch.Tensor,
    M: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    BT: int,
    BS: int,
    *,
    k_large: torch.Tensor | None = None,
    hc_whole: torch.Tensor | None = None,
    S: int = 256,
    chunk_indices: torch.LongTensor | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
):
    B, T, HQ, K = q.shape
    V = v.shape[-1]
    H = k.shape[-2]
    G = HQ // H
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    split_offsets = prepare_chunk_offsets(cu_seqlens, S) if (cu_seqlens is not None and hc_whole is not None) else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    grid = (NT, B * HQ) if cu_seqlens is not None else (B * HQ, NT)
    o_new = torch.empty_like(o, dtype=v.dtype)
    L_new = torch.empty_like(L)

    if num_warps is None:
        num_warps = 8 if (BT == 128 and max(K, V) >= 64) else 4
    if num_stages is None:
        is_blackwell = q.is_cuda and torch.cuda.get_device_capability(q.device)[0] >= 10
        if is_blackwell and BT == 128:
            # Triton 3.6 SM100 pipelining with BT=128, nw=8, ns=2 miscompiles FP16 and is slower than ns=1.
            num_stages = 1
        else:
            num_stages = 2 if (BT == 128 and max(K, V) >= 64) else 1
    kwargs = {"num_warps": num_warps, "num_stages": num_stages}

    parallel_path_fwd_kernel[grid](
        q=q,
        k=k,
        k_large=k_large if k_large is not None else k,
        v=v,
        o=o,
        o_new=o_new,
        w1=w1,
        w2=w2,
        hc_whole=hc_whole,
        g_cumsum=g_cumsum,
        scale=scale,
        cu_seqlens=cu_seqlens,
        indices=chunk_indices,
        split_offsets=split_offsets,
        L=L,
        L_new=L_new,
        M=M,
        T=T,
        K=K,
        V=V,
        BK=triton.next_power_of_2(K),
        BV=triton.next_power_of_2(V),
        G=G,
        HQ=HQ,
        H=H,
        BS=BS,
        BT=BT,
        S=S,
        **kwargs,
    )
    return o_new, L_new
