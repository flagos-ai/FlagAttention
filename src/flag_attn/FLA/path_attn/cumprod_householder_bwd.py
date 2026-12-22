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

"""Super-chunk Householder cumprod backward kernel for PaTH Attention."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets
from flag_attn.utils import check_shared_mem, is_sm100_device


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["T"])
def chunk_cumprod_householder_bwd_kernel(
    hc_suffix,
    dhc_whole,
    k,
    dk,
    w1,
    w2,
    dw1,
    dw2,
    dk_new,
    cu_seqlens,
    split_indices,
    chunk_offsets,
    split_offsets,
    BT: tl.constexpr,
    ROW_BT: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    T,
    S: tl.constexpr,
    G: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_ss, i_hq = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_h = i_hq // G

    if IS_VARLEN:
        i_n = tl.load(split_indices + i_ss * 2).to(tl.int32)
        i_s = tl.load(split_indices + i_ss * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
        boh_large = tl.load(split_offsets + i_n).to(tl.int64)
    else:
        NS = tl.cdiv(T, S)
        i_n, i_s = i_ss // NS, i_ss % NS
        bos = (i_n * T).to(tl.int64)
        boh = (i_n * tl.cdiv(T, BT)).to(tl.int64)
        boh_large = (i_n * tl.cdiv(T, S)).to(tl.int64)

    dhc_whole += ((boh_large + i_s) * HQ + i_hq) * K * K
    hc_suffix += ((boh + tl.cdiv(i_s * S, BT)) * H + i_h) * K * K
    k += (bos * H + i_h) * K
    w1 += (bos * H + i_h) * K
    w2 += (bos * H + i_h) * K
    dw1 += (bos * HQ + i_hq) * K
    dw2 += (bos * HQ + i_hq) * K
    dk += (bos * HQ + i_hq) * K
    dk_new += (bos * HQ + i_hq) * K

    stride_h = H * K * K
    NT_small = tl.cdiv(min(S, T - i_s * S), BT)
    o_d = tl.arange(0, BK)
    m_d = o_d < K
    b_dhc = tl.zeros([BK, BK], dtype=tl.float32)
    b_dhc += tl.load(dhc_whole + o_d[:, None] * K + o_d[None, :], mask=m_d[:, None] & m_d[None, :], other=0.0)

    for i_t_small in range(0, NT_small):
        if ROW_BT == BT:
            o_k = (i_s * S + i_t_small * BT).to(tl.int64) + tl.arange(0, BT)
            m_k = o_k < T
            m_kk = m_k[:, None] & m_d[None, :]

            b_k = tl.load(k + o_k[:, None] * (H * K) + o_d[None, :], mask=m_kk, other=0.0)
            b_dk = tl.load(dk + o_k[:, None] * (HQ * K) + o_d[None, :], mask=m_kk, other=0.0)
            b_w1 = tl.load(w1 + o_k[:, None] * (H * K) + o_d[None, :], mask=m_kk, other=0.0)
            b_w2 = tl.load(w2 + o_k[:, None] * (H * K) + o_d[None, :], mask=m_kk, other=0.0)
            b_hc = tl.load(
                hc_suffix + i_t_small * stride_h + o_d[:, None] * K + o_d[None, :],
                mask=m_d[:, None] & m_d[None, :],
                other=0.0,
            )

            b_dk_new = b_dk - tl.dot(b_dk.to(b_hc.dtype), b_hc)
            tl.store(dk_new + o_k[:, None] * (HQ * K) + o_d[None, :], b_dk_new.to(dk_new.dtype.element_ty), mask=m_kk)

            b_dh = b_dhc - tl.dot(tl.trans(b_hc), b_dhc.to(b_hc.dtype))
            b_dw2 = tl.dot(b_w1, b_dh.to(b_w1.dtype))
            b_dw1 = tl.dot(b_w2, tl.trans(b_dh.to(b_w2.dtype)))

            tl.store(dw1 + o_k[:, None] * (HQ * K) + o_d[None, :], b_dw1.to(dw1.dtype.element_ty), mask=m_kk)
            tl.store(dw2 + o_k[:, None] * (HQ * K) + o_d[None, :], b_dw2.to(dw2.dtype.element_ty), mask=m_kk)

            b_dhc = b_dhc - tl.dot(tl.dot(b_dhc.to(b_w2.dtype), tl.trans(b_w2)).to(b_w1.dtype), b_w1)
            b_dhc -= tl.dot(tl.trans(b_dk).to(b_k.dtype), b_k)
        else:
            b_hc = tl.load(
                hc_suffix + i_t_small * stride_h + o_d[:, None] * K + o_d[None, :],
                mask=m_d[:, None] & m_d[None, :],
                other=0.0,
            )
            b_dh = (b_dhc - tl.dot(tl.trans(b_hc), b_dhc.to(b_hc.dtype))).to(w1.dtype.element_ty)
            b_dhc_delta = tl.zeros([BK, BK], dtype=tl.float32)
            b_dhc_cast = b_dhc.to(w2.dtype.element_ty)
            for sub in range(0, BT, ROW_BT):
                o_k = (i_s * S + i_t_small * BT + sub).to(tl.int64) + tl.arange(0, ROW_BT)
                m_k = o_k < T
                m_kk = m_k[:, None] & m_d[None, :]

                b_k = tl.load(k + o_k[:, None] * (H * K) + o_d[None, :], mask=m_kk, other=0.0)
                b_dk = tl.load(dk + o_k[:, None] * (HQ * K) + o_d[None, :], mask=m_kk, other=0.0)
                b_w1 = tl.load(w1 + o_k[:, None] * (H * K) + o_d[None, :], mask=m_kk, other=0.0)
                b_w2 = tl.load(w2 + o_k[:, None] * (H * K) + o_d[None, :], mask=m_kk, other=0.0)

                b_dk_new = tl.dot(-b_dk.to(b_hc.dtype), b_hc, b_dk.to(tl.float32))
                tl.store(dk_new + o_k[:, None] * (HQ * K) + o_d[None, :], b_dk_new.to(dk_new.dtype.element_ty), mask=m_kk)

                b_dw2 = tl.dot(b_w1, b_dh)
                tl.store(dw2 + o_k[:, None] * (HQ * K) + o_d[None, :], b_dw2.to(dw2.dtype.element_ty), mask=m_kk)
                b_dw1 = tl.dot(b_w2, tl.trans(b_dh))
                tl.store(dw1 + o_k[:, None] * (HQ * K) + o_d[None, :], b_dw1.to(dw1.dtype.element_ty), mask=m_kk)

                b_dhc_w2 = tl.dot(b_dhc_cast, tl.trans(b_w2))
                b_dhc_delta = tl.dot(b_dhc_w2.to(b_w1.dtype), b_w1, b_dhc_delta)
                b_dhc_delta = tl.dot(tl.trans(b_dk).to(b_k.dtype), b_k, b_dhc_delta)
            b_dhc = b_dhc - b_dhc_delta


def chunk_cumprod_householder_bwd_fn(
    w1: torch.Tensor,
    w2: torch.Tensor,
    hc_suffix: torch.Tensor,
    dhc_whole: torch.Tensor,
    k: torch.Tensor,
    dk: torch.Tensor,
    S: int,
    BT: int,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
):
    B, T, HQ, K = dk.shape
    H = k.shape[2]
    G = HQ // H

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, S)
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT) if cu_seqlens is not None else None
    split_offsets = prepare_chunk_offsets(cu_seqlens, S) if cu_seqlens is not None else None

    if cu_seqlens is None:
        NS = B * triton.cdiv(T, S)
    else:
        NS = int(split_offsets[-1].item())

    grid = (NS, HQ)
    dw1 = torch.empty_like(dk, dtype=torch.float32)
    dw2 = torch.empty_like(dk, dtype=torch.float32)
    dk_new = torch.empty_like(dk, dtype=torch.float32)

    sm100 = is_sm100_device(k.device)
    row_bt = 32 if (sm100 and BT >= 64 and K >= 128) else BT
    chunk_cumprod_householder_bwd_kernel[grid](
        hc_suffix=hc_suffix,
        dhc_whole=dhc_whole,
        k=k,
        dk=dk,
        w1=w1,
        w2=w2,
        dw1=dw1,
        dw2=dw2,
        dk_new=dk_new,
        cu_seqlens=cu_seqlens,
        split_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        split_offsets=split_offsets,
        BT=BT,
        ROW_BT=row_bt,
        K=K,
        G=G,
        H=H,
        HQ=HQ,
        BK=triton.next_power_of_2(K),
        T=T,
        S=S,
        num_warps=8 if K == 128 else (2 if K < 64 else 4),
        num_stages=1 if (sm100 or not check_shared_mem("ampere")) else 2,
    )
    return dw1, dw2, dk_new
