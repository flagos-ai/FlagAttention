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

"""Super-chunk accelerated query transformation for PaTH Attention backward."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets, prepare_lens


def get_max_num_splits(cu_seqlens: torch.LongTensor, chunk_size: int) -> int:
    return triton.cdiv(int(prepare_lens(cu_seqlens).max().item()), chunk_size)


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["T", "NUM_BLOCKS"])
def transform_q_fwd_kernel(
    q,
    q_new,
    w1,
    w2,
    hc_whole,
    cu_seqlens,
    indices,
    split_offsets,
    T,
    STRIDE_BLK,
    S: tl.constexpr,
    G: tl.constexpr,
    HQ: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    NUM_BLOCKS,
    IS_VARLEN: tl.constexpr,
):
    """Store transformed queries at super-chunk boundaries in compact ``[NUM_BLOCKS, B, T, HQ, K]`` layout.

    Uses ``hc_whole`` to jump across entire super-chunks (1 GEMM per ``S`` tokens instead of ``2*S/BS``).
    """
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // G

    if IS_VARLEN:
        i_n = tl.load(indices + i_t * 2).to(tl.int32)
        i_t = tl.load(indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        boh_large = tl.load(split_offsets + i_n).to(tl.int64)
    else:
        bos = (i_b * T).to(tl.int64)
        boh_large = (i_b * tl.cdiv(T, S)).to(tl.int64)

    curr_super_idx = (i_t * BT // S).to(tl.int32)
    if curr_super_idx == 0:
        return
    curr_start = curr_super_idx * S

    o_q = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BK)
    m_d = o_d < K
    m_q = (o_q[:, None] < T) & m_d[None, :]
    p_q = q + (bos * HQ + i_hq) * K + o_q[:, None] * (HQ * K) + o_d[None, :]
    b_q = tl.zeros([BT, BK], dtype=tl.float32)
    b_q += tl.load(p_q, mask=m_q, other=0.0)

    # Step 1: transform q down to the start of its own super-chunk `curr_start`
    w1_base = w1 + (bos * H + i_h) * K
    w2_base = w2 + (bos * H + i_h) * K
    for offset in range((i_t + 1) * BT - 2 * BS, curr_start - BS, -BS):
        o_w = offset + tl.arange(0, BS)
        m_w = o_w < T
        b_w1 = tl.load(w1_base + o_d[:, None] + o_w[None, :] * (K * H), mask=m_d[:, None] & m_w[None, :], other=0.0)
        b_w2 = tl.load(w2_base + o_w[:, None] * (K * H) + o_d[None, :], mask=m_w[:, None] & m_d[None, :], other=0.0)
        m_s = o_q >= (offset + BS)
        b_s2 = tl.dot(b_q.to(b_w1.dtype), b_w1)
        b_s2 = tl.where(m_s[:, None], b_s2, 0.0)
        b_q -= tl.dot(b_s2.to(b_w2.dtype), b_w2)

    q_new_base = q_new + (bos * HQ + i_hq) * K + o_q[:, None] * (HQ * K) + o_d[None, :]
    tl.store(q_new_base + curr_super_idx.to(tl.int64) * STRIDE_BLK, b_q.to(q_new.dtype.element_ty), mask=m_q)

    # Step 2: jump backwards across strictly earlier super-chunks via hc_whole (1 GEMM per S tokens!)
    hc_base = hc_whole + (boh_large * H + i_h) * K * K
    stride_hc = H * K * K
    for idx_j in range(curr_super_idx - 1, 0, -1):
        b_h = tl.load(
            hc_base + idx_j * stride_hc + o_d[:, None] * K + o_d[None, :],
            mask=m_d[:, None] & m_d[None, :],
            other=0.0,
        )
        b_q -= tl.dot(b_q.to(b_h.dtype), b_h)
        tl.store(q_new_base + idx_j.to(tl.int64) * STRIDE_BLK, b_q.to(q_new.dtype.element_ty), mask=m_q)


def transform_q_fwd_fn(
    q: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    hc_whole: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    BT: int,
    BS: int,
    S: int,
    chunk_indices: torch.LongTensor | None = None,
):
    B, T, HQ, K = q.shape
    H = w1.shape[-2]
    G = HQ // H
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    split_offsets = prepare_chunk_offsets(cu_seqlens, S) if cu_seqlens is not None else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    num_blocks = triton.cdiv(T, S) if cu_seqlens is None else get_max_num_splits(cu_seqlens, S)
    # Compact layout [NUM_BLOCKS, B, T, HQ, K] keeps T contiguous with stride HQ*K
    q_new = torch.empty((num_blocks, B, T, HQ, K), dtype=q.dtype, device=q.device)
    if num_blocks <= 1:
        return q_new

    stride_blk = B * T * HQ * K
    transform_q_fwd_kernel[(NT, B * HQ)](
        q=q,
        q_new=q_new,
        w1=w1,
        w2=w2,
        hc_whole=hc_whole,
        cu_seqlens=cu_seqlens,
        indices=chunk_indices,
        split_offsets=split_offsets,
        T=T,
        STRIDE_BLK=stride_blk,
        K=K,
        BK=triton.next_power_of_2(K),
        G=G,
        HQ=HQ,
        H=H,
        BS=BS,
        BT=BT,
        S=S,
        NUM_BLOCKS=num_blocks,
        num_warps=8 if (BT == 128 and K == 128) else 4,
    )
    return q_new
