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

"""Super-chunk accelerated KV-cache key transformation kernel for PaTH Attention."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets


@triton.heuristics({"IS_VARLEN": lambda args: args["offsets"] is not None})
@triton.jit(do_not_specialize=["T"])
def parallel_path_fwd_kernel_prepare_k_cache_superchunk(
    k_large,
    k_new,
    hc_whole,
    offsets,
    indices,
    split_offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    S: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HC_TMA_LAYOUT: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n = tl.load(indices + i_t * 2).to(tl.int32)
        i_t = tl.load(indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(offsets + i_n).to(tl.int64)
        eos = tl.load(offsets + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        boh_large = tl.load(split_offsets + i_n).to(tl.int64)
    else:
        bos = (i_b * T).to(tl.int64)
        boh_large = (i_b * tl.cdiv(T, S)).to(tl.int64)

    k_large += (bos * H + i_h) * K
    k_new += (bos * H + i_h) * K
    NS = tl.cdiv(T, S)
    if HC_TMA_LAYOUT:
        hc_whole += (i_b * H + i_h) * NS * K * K
        stride_hc = K * K
    else:
        hc_whole += (boh_large * H + i_h) * K * K
        stride_hc = H * K * K

    o_k = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BK)
    m_d = o_d < K
    m_k = (o_k[:, None] < T) & m_d[None, :]

    b_k = tl.zeros([BT, BK], dtype=tl.float32)
    b_k += tl.load(k_large + o_k[:, None] * (H * K) + o_d[None, :], mask=m_k, other=0.0)

    i_s = (i_t * BT // S).to(tl.int32)
    for j_s in range(i_s + 1, NS):
        b_h = tl.load(
            hc_whole + j_s * stride_hc + o_d[:, None] * K + o_d[None, :],
            mask=m_d[:, None] & m_d[None, :],
            other=0.0,
        )
        b_k -= tl.dot(b_k.to(b_h.dtype), tl.trans(b_h))

    tl.store(k_new + o_k[:, None] * (H * K) + o_d[None, :], b_k.to(k_new.dtype.element_ty), mask=m_k)


@triton.heuristics({"IS_VARLEN": lambda args: args["offsets"] is not None})
@triton.jit(do_not_specialize=["T"])
def parallel_path_fwd_kernel_prepare_k_cache(
    k,
    k_new,
    w1,
    w2,
    offsets,
    indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n = tl.load(indices + i_t * 2).to(tl.int32)
        i_t = tl.load(indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(offsets + i_n).to(tl.int64)
        eos = tl.load(offsets + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = (i_b * T).to(tl.int64)

    k += (bos * H + i_h) * K
    k_new += (bos * H + i_h) * K
    w1 += (bos * H + i_h) * K
    w2 += (bos * H + i_h) * K

    o_k = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BK)
    m_k = (o_k[:, None] < T) & (o_d[None, :] < K)
    b_k = tl.zeros([BT, BK], dtype=tl.float32)
    b_k += tl.load(k + o_k[:, None] * (H * K) + o_d[None, :], mask=m_k, other=0.0)
    for k_block_idx in range(i_t + 1, tl.cdiv(T, BT)):
        o_w = k_block_idx * BT + tl.arange(0, BT)
        m_w = (o_w[:, None] < T) & (o_d[None, :] < K)
        b_w1 = tl.load(w1 + o_w[:, None] * (H * K) + o_d[None, :], mask=m_w, other=0.0)
        b_w2 = tl.load(w2 + o_w[:, None] * (H * K) + o_d[None, :], mask=m_w, other=0.0)
        b_A = tl.dot(b_k.to(b_w2.dtype), tl.trans(b_w2))
        b_k = b_k - tl.dot(b_A.to(b_w1.dtype), b_w1)

    tl.store(k_new + o_k[:, None] * (H * K) + o_d[None, :], b_k.to(k_new.dtype.element_ty), mask=m_k)


def prepare_k_cache_fn(
    k: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    BS: int,
    use_cache: bool = False,
    *,
    k_large: torch.Tensor | None = None,
    hc_whole: torch.Tensor | None = None,
    S: int = 256,
    chunk_indices: torch.LongTensor | None = None,
    hc_tma_layout: bool = False,
):
    if not use_cache:
        return None
    B, T, H, K = k.shape
    k_new = torch.empty_like(k)

    if k_large is not None and hc_whole is not None:
        BT = min(128, S)
        indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
        split_offsets = prepare_chunk_offsets(cu_seqlens, S) if cu_seqlens is not None else None
        NT = triton.cdiv(T, BT) if cu_seqlens is None else len(indices)
        parallel_path_fwd_kernel_prepare_k_cache_superchunk[(NT, B * H)](
            k_large=k_large,
            k_new=k_new,
            hc_whole=hc_whole,
            offsets=cu_seqlens,
            indices=indices,
            split_offsets=split_offsets,
            H=H,
            T=T,
            K=K,
            BT=BT,
            S=S,
            BK=triton.next_power_of_2(K),
            HC_TMA_LAYOUT=hc_tma_layout and (cu_seqlens is None),
            num_warps=4,
            num_stages=2,
        )
        return k_new

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BS)
    NT = triton.cdiv(T, BS) if cu_seqlens is None else len(chunk_indices)
    parallel_path_fwd_kernel_prepare_k_cache[(NT, B * H)](
        k=k,
        k_new=k_new,
        w1=w1,
        w2=w2,
        offsets=cu_seqlens,
        indices=chunk_indices,
        H=H,
        T=T,
        K=K,
        BT=BS,
        BK=triton.next_power_of_2(K),
        num_warps=4,
    )
    return k_new
