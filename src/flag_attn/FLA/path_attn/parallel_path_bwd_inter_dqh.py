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

"""Inter-superchunk backward dQ/dH kernel for PaTH Attention (contiguous Q layout)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets
from flag_attn.FLA.utils import exp2
from flag_attn.utils import check_shared_mem


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "USE_GATE": lambda args: args["g_cumsum"] is not None,
    }
)
@triton.jit(do_not_specialize=["T", "NUM_BLOCKS", "STRIDE_BLK"])
def parallel_path_bwd_dq_kernel(
    q,
    k,
    v,
    g_cumsum,
    hc_whole,
    scale,
    L,
    D,
    dq,
    do,
    dhc_whole,
    dg_cumsum,
    cu_seqlens,
    indices,
    split_offsets,
    T,
    STRIDE_BLK,
    G: tl.constexpr,
    HQ: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    S: tl.constexpr,
    NUM_BLOCKS,
    IS_VARLEN: tl.constexpr,
    USE_GATE: tl.constexpr,
):
    i_t, i_nh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n, i_hq = i_nh // HQ, i_nh % HQ
    i_h = i_hq // G

    if IS_VARLEN:
        i_n = tl.load(indices + i_t * 2).to(tl.int32)
        i_t = tl.load(indices + i_t * 2 + 1).to(tl.int64)
        boh_large = tl.load(split_offsets + i_n).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = (i_n * T).to(tl.int64)
        boh_large = (i_n * tl.cdiv(T, S)).to(tl.int64)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_d = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    m_d = o_d < K
    m_v = o_v < V

    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    do += (bos * HQ + i_hq) * V
    dq += (bos * HQ + i_hq) * K
    hc_whole += (boh_large * H + i_h) * K * K
    dhc_whole += (boh_large * HQ + i_hq) * K * K
    L += bos * HQ + i_hq
    D += bos * HQ + i_hq
    if USE_GATE:
        g_cumsum += bos * HQ + i_hq
        dg_cumsum += bos * HQ + i_hq

    curr_end = ((i_t * BT // S) * S).to(tl.int32)
    if curr_end == 0:
        tl.store(dq + o_t[:, None] * (K * HQ) + o_d[None, :], tl.zeros([BT, BK], dtype=dq.dtype.element_ty), mask=m_t[:, None] & m_d[None, :])
        return

    stride_h = H * K * K
    stride_hq = HQ * K * K
    sm_scale = scale * 1.44269504

    b_do = tl.load(do + o_t[:, None] * (HQ * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
    b_l = tl.load(L + o_t * HQ, mask=m_t, other=0.0)
    b_delta = tl.load(D + o_t * HQ, mask=m_t, other=0.0)

    if USE_GATE:
        b_g_cumsum_q = tl.load(g_cumsum + o_t * HQ, mask=m_t, other=0.0).to(tl.float32)
        b_dg_cumsum_q = tl.load(dg_cumsum + o_t * HQ, mask=m_t, other=0.0).to(tl.float32)
    else:
        b_g_cumsum_q = None
        b_dg_cumsum_q = None

    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    q_base = q + (bos * HQ + i_hq) * K + o_t[:, None] * (HQ * K) + o_d[None, :]

    for offset_outer in range(0, curr_end, S):
        idx_j = offset_outer // S
        b_q = tl.load(q_base + (idx_j + 1).to(tl.int64) * STRIDE_BLK, mask=m_t[:, None] & m_d[None, :], other=0.0)

        if idx_j > 0:
            b_dh = -tl.dot(tl.trans(b_q), b_dq.to(b_q.dtype))
            tl.atomic_add(
                dhc_whole + idx_j * stride_hq + o_d[:, None] * K + o_d[None, :],
                b_dh,
                mask=m_d[:, None] & m_d[None, :],
                sem="relaxed",
            )
            b_h = tl.load(
                hc_whole + idx_j * stride_h + o_d[:, None] * K + o_d[None, :],
                mask=m_d[:, None] & m_d[None, :],
                other=0.0,
            )
            b_dq = b_dq - tl.dot(b_dq.to(b_h.dtype), tl.trans(b_h))

        for offset in range(offset_outer, offset_outer + S, BS):
            o_k = (offset + tl.arange(0, BS)).to(tl.int64)
            b_k = tl.load(k + o_k[:, None] * (H * K) + o_d[None, :], mask=m_d[None, :], other=0.0)
            b_A = tl.dot(b_q, tl.trans(b_k).to(b_q.dtype))
            if USE_GATE:
                b_g_cumsum_k = tl.load(g_cumsum + o_k * HQ).to(tl.float32)
                b_A = b_A + b_g_cumsum_q[:, None] - b_g_cumsum_k[None, :]
            b_A = exp2(b_A * sm_scale - b_l[:, None])
            b_A = tl.where(m_t[:, None], b_A, 0.0)
            b_v = tl.load(v + o_k[:, None] * (H * V) + o_v[None, :], mask=m_v[None, :], other=0.0)
            b_dp = tl.dot(b_do, tl.trans(b_v).to(b_do.dtype))
            b_dA = (b_dp - b_delta[:, None]) * b_A * scale
            b_dq = tl.dot(b_dA.to(b_k.dtype), b_k, b_dq)
            if USE_GATE:
                b_dg_cumsum_q += tl.sum(b_dA, axis=1)

    tl.store(dq + o_t[:, None] * (K * HQ) + o_d[None, :], b_dq.to(dq.dtype.element_ty), mask=m_t[:, None] & m_d[None, :])
    if USE_GATE:
        tl.store(dg_cumsum + o_t * HQ, b_dg_cumsum_q.to(dg_cumsum.dtype.element_ty), mask=m_t)


def parallel_path_bwd_dq_fn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_cumsum: torch.Tensor | None,
    do: torch.Tensor,
    dg_cumsum: torch.Tensor | None,
    hc_whole: torch.Tensor,
    scale: float,
    L: torch.Tensor,
    D: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    S: int,
    BT: int,
    BS: int,
    chunk_indices: torch.LongTensor | None = None,
):
    num_blocks, B, T, HQ, K = q.shape
    H, V = v.shape[-2:]
    G = HQ // H
    BK, BV = triton.next_power_of_2(K), triton.next_power_of_2(V)

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    split_offsets = prepare_chunk_offsets(cu_seqlens, S) if cu_seqlens is not None else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    if cu_seqlens is not None:
        assert int(split_offsets[-1].item()) == hc_whole.shape[0]
    dq = torch.empty(B, T, HQ, K, dtype=torch.float32, device=q.device)
    dhc_whole = torch.zeros(hc_whole.shape[0], HQ, K, K, dtype=torch.float32, device=q.device)
    if num_blocks <= 1:
        dq.zero_()
        return dq, dhc_whole, dg_cumsum

    stride_blk = B * T * HQ * K
    parallel_path_bwd_dq_kernel[(NT, B * HQ)](
        q=q,
        k=k,
        v=v,
        g_cumsum=g_cumsum,
        hc_whole=hc_whole,
        scale=scale,
        L=L,
        D=D,
        dq=dq,
        do=do,
        dhc_whole=dhc_whole,
        dg_cumsum=dg_cumsum,
        cu_seqlens=cu_seqlens,
        indices=chunk_indices,
        split_offsets=split_offsets,
        T=T,
        STRIDE_BLK=stride_blk,
        S=S,
        BT=BT,
        BS=BS,
        G=G,
        HQ=HQ,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        NUM_BLOCKS=num_blocks,
        num_warps=8 if (BT == 128 and max(K, V) >= 64) else 4,
        num_stages=3 if check_shared_mem("ampere") else 2,
    )
    return dq, dhc_whole, dg_cumsum
