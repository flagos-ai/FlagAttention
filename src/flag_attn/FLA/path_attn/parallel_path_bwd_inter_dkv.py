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

"""Inter-superchunk backward dK/dV kernel for PaTH Attention (zero atomic_add, contiguous Q)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets


@triton.heuristics(
    {
        "USE_GATE": lambda args: args["g_cumsum"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T", "NUM_BLOCKS", "STRIDE_BLK"])
def parallel_path_bwd_dkv_kernel(
    q,
    k,
    v,
    g_cumsum,
    hc_whole,
    scale,
    L,
    D,
    dk,
    dv,
    do,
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
    IS_VARLEN: tl.constexpr,
    USE_GATE: tl.constexpr,
    NUM_BLOCKS,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // G

    if IS_VARLEN:
        i_n = tl.load(indices + i_t * 2).to(tl.int32)
        i_t = tl.load(indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = (i_b * T).to(tl.int64)

    do += (bos * HQ + i_hq) * V
    dk += (bos * HQ + i_hq) * K
    dv += (bos * HQ + i_hq) * V
    L += bos * HQ + i_hq
    D += bos * HQ + i_hq

    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V

    if USE_GATE:
        g_cumsum += bos * HQ + i_hq
        dg_cumsum += bos * HQ + i_hq

    sm_scale = scale * 1.44269504

    o_k = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    m_k = o_k < T
    m_d = o_d < K
    m_v = o_v < V
    b_k = tl.load(k + o_k[:, None] * (H * K) + o_d[None, :], mask=m_k[:, None] & m_d[None, :], other=0.0)
    b_v = tl.load(v + o_k[:, None] * (H * V) + o_v[None, :], mask=m_k[:, None] & m_v[None, :], other=0.0)

    if USE_GATE:
        b_g_cumsum_k = tl.load(g_cumsum + o_k * HQ, mask=m_k, other=0.0).to(tl.float32)
        b_dg_cumsum_k = tl.load(dg_cumsum + o_k * HQ, mask=m_k, other=0.0).to(tl.float32)
    else:
        b_g_cumsum_k = None
        b_dg_cumsum_k = None

    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    b_dv = tl.load(dv + o_k[:, None] * (HQ * V) + o_v[None, :], mask=m_k[:, None] & m_v[None, :], other=0.0).to(tl.float32)

    last_chunk_start = (i_t * BT // S).to(tl.int32) * S
    idx_j = (i_t * BT // S).to(tl.int32) + 1
    last_chunk_end = tl.cdiv(T, BS) * BS - BS

    q_blk_base = q + idx_j.to(tl.int64) * STRIDE_BLK + (bos * HQ + i_hq) * K

    for offset in range(last_chunk_end, last_chunk_start + S - BS, -BS):
        o_q = (offset + tl.arange(0, BS)).to(tl.int64)
        m_q = o_q < T
        b_delta = tl.load(D + o_q * HQ, mask=m_q, other=0.0)
        b_l = tl.load(L + o_q * HQ, mask=m_q, other=0.0)

        b_q = tl.load(q_blk_base + o_q[:, None] * (HQ * K) + o_d[None, :], mask=m_q[:, None] & m_d[None, :], other=0.0)
        b_A = tl.dot(b_k, tl.trans(b_q).to(b_k.dtype))
        if USE_GATE:
            b_g_cumsum_q = tl.load(g_cumsum + o_q * HQ, mask=m_q, other=0.0)
            b_A = b_A + b_g_cumsum_q[None, :] - b_g_cumsum_k[:, None]
        b_A = tl.where(m_q[None, :], b_A, float("-inf"))
        b_A_softmax = tl.math.exp2(b_A * sm_scale - b_l[None, :])
        b_do = tl.load(do + o_q[:, None] * (HQ * V) + o_v[None, :], mask=m_q[:, None] & m_v[None, :], other=0.0)
        b_dv = tl.dot(b_A_softmax.to(b_do.dtype), b_do, b_dv)
        b_dp = tl.dot(b_v, tl.trans(b_do))

        b_dA = (b_dp - b_delta[None, :]) * b_A_softmax * scale
        if USE_GATE:
            b_dg_cumsum_k -= tl.sum(b_dA, axis=1)
        b_dk = tl.dot(b_dA.to(b_q.dtype), b_q, b_dk)

    tl.store(dk + o_k[:, None] * (HQ * K) + o_d[None, :], b_dk.to(dk.dtype.element_ty), mask=m_k[:, None] & m_d[None, :])
    tl.store(dv + o_k[:, None] * (HQ * V) + o_v[None, :], b_dv.to(dv.dtype.element_ty), mask=m_k[:, None] & m_v[None, :])
    if USE_GATE:
        tl.store(dg_cumsum + o_k * HQ, b_dg_cumsum_k.to(dg_cumsum.dtype.element_ty), mask=m_k)


def parallel_path_bwd_dkv_fn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_cumsum: torch.Tensor | None,
    do: torch.Tensor,
    dv: torch.Tensor,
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
    V = v.shape[-1]
    H = k.shape[-2]
    G = HQ // H

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    split_offsets = prepare_chunk_offsets(cu_seqlens, S) if cu_seqlens is not None else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    if cu_seqlens is not None:
        assert int(split_offsets[-1].item()) == hc_whole.shape[0]

    dk = torch.empty(B, T, HQ, K, dtype=torch.float32, device=q.device)
    if num_blocks <= 1:
        dk.zero_()
        return dk, dv, dg_cumsum

    stride_blk = B * T * HQ * K
    parallel_path_bwd_dkv_kernel[(NT, B * HQ)](
        q=q,
        k=k,
        v=v,
        g_cumsum=g_cumsum,
        hc_whole=hc_whole,
        scale=scale,
        L=L,
        D=D,
        dk=dk,
        dv=dv,
        do=do,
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
        BK=triton.next_power_of_2(K),
        BV=triton.next_power_of_2(V),
        num_warps=8 if (BT == 128 and max(K, V) >= 64) else 4,
        num_stages=2,
        NUM_BLOCKS=num_blocks,
    )
    return dk, dv, dg_cumsum
