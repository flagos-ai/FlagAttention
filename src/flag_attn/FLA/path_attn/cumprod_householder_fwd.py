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

"""Super-chunk Householder cumprod forward kernel for PaTH Attention."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets
from flag_attn.utils import check_shared_mem, is_sm100_device


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["T"])
def chunk_cumprod_householder_fwd_kernel(
    k,
    k_new,
    w1,
    w2,
    hc_suffix,
    hc_whole,
    cu_seqlens,
    split_indices,
    chunk_offsets,
    split_offsets,
    BT: tl.constexpr,
    K: tl.constexpr,
    H: tl.constexpr,
    BK: tl.constexpr,
    T,
    S: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STORE_SUFFIX: tl.constexpr,
    HC_TMA_LAYOUT: tl.constexpr,
):
    i_ss, i_h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)

    if IS_VARLEN:
        i_n = tl.load(split_indices + i_ss * 2).to(tl.int32)
        i_s = tl.load(split_indices + i_ss * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
        boh_large = tl.load(split_offsets + i_n).to(tl.int64)
        NS = tl.cdiv(T, S)
    else:
        NS = tl.cdiv(T, S)
        i_n, i_s = i_ss // NS, i_ss % NS
        bos = (i_n * T).to(tl.int64)
        boh = (i_n * tl.cdiv(T, BT)).to(tl.int64)
        boh_large = (i_n * tl.cdiv(T, S)).to(tl.int64)

    NT_small = tl.cdiv(min(S, T - i_s * S), BT)
    stride_h = H * K * K

    if HC_TMA_LAYOUT:
        hc_whole += ((i_n * H + i_h) * NS + i_s) * K * K
    else:
        hc_whole += ((boh_large + i_s) * H + i_h) * K * K
    if STORE_SUFFIX:
        hc_suffix += ((boh + tl.cdiv(i_s * S, BT)) * H + i_h) * K * K

    k += (bos * H + i_h) * K
    k_new += (bos * H + i_h) * K
    w1 += (bos * H + i_h) * K
    w2 += (bos * H + i_h) * K

    o_d = tl.arange(0, BK)
    m_d = o_d < K
    b_h = tl.zeros([BK, BK], dtype=tl.float32)
    for i_t_small in range(NT_small - 1, -1, -1):
        o_k = (i_s * S + i_t_small * BT).to(tl.int64) + tl.arange(0, BT)
        m_k = o_k < T
        if STORE_SUFFIX:
            p_hc_suffix = hc_suffix + i_t_small * stride_h + o_d[:, None] * K + o_d[None, :]
            tl.store(p_hc_suffix, b_h.to(hc_suffix.dtype.element_ty), mask=m_d[:, None] & m_d[None, :])
        p_k = k + o_k[:, None] * (H * K) + o_d[None, :]
        b_k = tl.load(p_k, mask=m_k[:, None] & m_d[None, :], other=0.0)
        b_k = b_k - tl.dot(b_k, tl.trans(b_h.to(b_k.dtype)))
        p_w1 = w1 + o_d[:, None] + o_k[None, :] * (H * K)
        p_w2 = w2 + o_k[:, None] * (H * K) + o_d[None, :]
        b_w1 = tl.load(p_w1, mask=m_d[:, None] & m_k[None, :], other=0.0)
        b_w2 = tl.load(p_w2, mask=m_k[:, None] & m_d[None, :], other=0.0)
        b_v_new = (b_w1 - tl.dot(b_h.to(b_w1.dtype), b_w1)).to(b_w2.dtype)
        b_h = tl.dot(b_v_new, b_w2, b_h)
        p_k_new = k_new + o_k[:, None] * (H * K) + o_d[None, :]
        tl.store(p_k_new, b_k.to(k_new.dtype.element_ty), mask=m_k[:, None] & m_d[None, :])

    p_hc_whole = hc_whole + o_d[:, None] * K + o_d[None, :]
    tl.store(p_hc_whole, b_h.to(hc_whole.dtype.element_ty), mask=m_d[:, None] & m_d[None, :])


def chunk_cumprod_householder_fwd_fn(
    k: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    S: int,
    BT: int,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    store_suffix: bool = True,
    hc_tma_layout: bool = False,
):
    B, T, H, K = k.shape
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, S)
    split_indices = chunk_indices
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT) if cu_seqlens is not None else None
    split_offsets = prepare_chunk_offsets(cu_seqlens, S) if cu_seqlens is not None else None

    if cu_seqlens is None:
        N = B
        ns_per_seq = triton.cdiv(T, S)
        NS = N * ns_per_seq
        NT = N * triton.cdiv(T, BT)
    else:
        hc_tma_layout = False
        ns_per_seq = 0
        NS = int(split_offsets[-1].item())
        NT = int(chunk_offsets[-1].item())

    grid = (NS, H)
    if hc_tma_layout:
        hc_whole = torch.empty((B, H, ns_per_seq, K, K), device=k.device, dtype=w1.dtype)
    else:
        hc_whole = torch.empty((NS, H, K, K), device=k.device, dtype=w1.dtype)
    k_new = torch.empty_like(k, dtype=k.dtype)
    hc_suffix = torch.empty((NT, H, K, K), device=k.device, dtype=w1.dtype) if store_suffix else None
    chunk_cumprod_householder_fwd_kernel[grid](
        k=k,
        k_new=k_new,
        w1=w1,
        w2=w2,
        hc_whole=hc_whole,
        hc_suffix=hc_suffix,
        cu_seqlens=cu_seqlens,
        split_indices=split_indices,
        chunk_offsets=chunk_offsets,
        split_offsets=split_offsets,
        BT=BT,
        K=K,
        H=H,
        BK=triton.next_power_of_2(K),
        T=T,
        S=S,
        STORE_SUFFIX=store_suffix,
        HC_TMA_LAYOUT=hc_tma_layout,
        num_warps=8 if K == 128 else (2 if K < 64 else 4),
        num_stages=1 if (is_sm100_device(k.device) or not check_shared_mem("ampere")) else 3,
    )
    return k_new, hc_suffix, hc_whole
