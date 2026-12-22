# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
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

"""Chunk-level forward hidden state and backward state-gradient recurrence for MesaNet."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

import flag_attn.runtime as runtime
from flag_attn.FLA.index import prepare_chunk_offsets
from flag_attn.FLA.utils import exp2
from flag_attn.utils import check_shared_mem

from .utils import safe_dot, unflatten_program_id

_FWD_H_CONFIGS = [
    triton.Config({}, num_warps=w, num_stages=s)
    for w in (2, 4, 8)
    for s in (2, 3, 4)
]

_BWD_DH_BKV = [64] if check_shared_mem() else [32, 64]
_BWD_DH_CONFIGS = [
    triton.Config({"BK": bk, "BV": bv}, num_warps=w, num_stages=s)
    for bk in _BWD_DH_BKV
    for bv in _BWD_DH_BKV
    for w in (2, 4, 8)
    for s in (2, 3)
]


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h_init"] is not None,
        "STORE_FINAL_STATE": lambda args: args["h_final"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=runtime.get_tuned_config("mesa_net_chunk_fwd_kernel_h") or _FWD_H_CONFIGS,
    key=["H", "K", "V", "BT", "CAST_K_FP16"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def chunk_mesa_net_fwd_kernel_h(
    k,
    v,
    beta,
    g,
    h,
    h_kv,
    h_init,
    h_kv_init,
    h_final,
    h_kv_final,
    cu_seqlens,
    split_offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    CAST_K_FP16: tl.constexpr,
):
    i_k, i_v, i_nh = unflatten_program_id(tl.cdiv(K, BK), tl.cdiv(V, BV))
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(split_offsets + i_n).to(tl.int64)
    else:
        bos = i_n * T
        NT = tl.cdiv(T, BT)
        NS = tl.cdiv(T, BS)
        boh = i_n * NS

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)
    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    b_h_kv = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        p_h0 = h_init + i_nh * (K * V) + o_k[:, None] * V + o_v[None, :]
        b_h = tl.load(p_h0, mask=m_kv, other=0.0).to(tl.float32)
        p_h_kv0 = h_kv_init + i_nh * (K * V) + o_k[:, None] * V + o_v[None, :]
        b_h_kv = tl.load(p_h_kv0, mask=m_kv, other=0.0).to(tl.float32)

    nts: tl.constexpr = BS // BT
    for i_t in range(NT):
        i_s = i_t // nts
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_t = o_t < T
        m_tk = m_t[:, None] & (o_k[None, :] < K)
        m_tv = m_t[:, None] & (o_v[None, :] < V)

        p_k = k + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        p_k2 = k + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        p_v = v + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        p_beta = beta + (bos * H + i_h) + o_t * H
        b_beta = tl.load(p_beta, mask=m_t, other=0.0)

        o_h = ((boh + i_s) * H + i_h).to(tl.int64) * (K * V)
        p_h = h + o_h + o_k[:, None] * V + o_v[None, :]
        p_h_kv = h_kv + o_h + o_k[:, None] * V + o_v[None, :]

        if i_t % nts == 0:
            tl.store(p_h, b_h.to(p_h.dtype.element_ty), mask=m_kv)
            tl.store(p_h_kv, b_h_kv.to(p_h_kv.dtype.element_ty), mask=m_kv)

        b_k = tl.load(p_k, mask=m_tk, other=0.0)
        b_k2 = tl.load(p_k2, mask=m_tv, other=0.0)
        if CAST_K_FP16:
            b_k = b_k.to(tl.float16)
            b_k2 = b_k2.to(tl.float16)
        b_v = tl.load(p_v, mask=m_tv, other=0.0)
        last_idx = tl.minimum((i_t + 1) * BT, T) - 1

        b_g_last = tl.load(g + bos * H + last_idx * H + i_h).to(tl.float32)
        p_g = g + bos * H + o_t * H + i_h
        b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
        b_h *= exp2(b_g_last)
        b_h_kv *= exp2(b_g_last)
        b_decay = tl.where(m_t, exp2(b_g_last - b_g), 0.0)
        b_k_decay = ((b_k * b_decay[:, None]) * b_beta[:, None]).to(b_k2.dtype)
        b_h += safe_dot(tl.trans(b_k_decay), b_k2)
        b_h_kv += safe_dot(tl.trans(b_k_decay).to(b_v.dtype), b_v)

    if STORE_FINAL_STATE:
        p_ht = h_final + i_nh * (K * V) + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=m_kv)
        p_h_kv_final = h_kv_final + i_nh * (K * V) + o_k[:, None] * V + o_v[None, :]
        tl.store(p_h_kv_final, b_h_kv.to(p_h_kv_final.dtype.element_ty), mask=m_kv)


def chunk_mesa_fwd_h(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    h_init: torch.Tensor | None,
    h_kv_init: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    split_size: int | None = None,
    states_in_fp32: bool = False,
    cast_k_to_fp16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Compute per-chunk MesaNet h_kk (fp32) and h_kv states and optional final states."""
    B, T, H, K, V = *k.shape, v.shape[-1]
    assert K == V, "K must be equal to V for now"
    BT = chunk_size
    BS = BT if split_size is None else split_size
    assert BS % BT == 0, f"The `split_size` (got {BS}) must be a multiple of `chunk_size` {BT}"
    if cu_seqlens is None:
        N, NS, split_offsets = B, triton.cdiv(T, BS), None
    else:
        split_offsets = prepare_chunk_offsets(cu_seqlens, BS)
        N, NS = len(cu_seqlens) - 1, split_offsets[-1].item()

    if states_in_fp32:
        h_kk_dtype = torch.float
        h_kv_dtype = torch.float
    else:
        h_kk_dtype = torch.float16 if (cast_k_to_fp16 or k.dtype == torch.float32) else k.dtype
        h_kv_dtype = v.dtype if v.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    h = k.new_empty(B, NS, H, K, V, dtype=h_kk_dtype)
    h_kv = k.new_empty(B, NS, H, K, V, dtype=h_kv_dtype)
    h_final = k.new_empty(N, H, K, V, dtype=torch.float) if output_final_state else None
    h_kv_final = k.new_empty(N, H, K, V, dtype=torch.float) if output_final_state else None

    BK = 64
    BV = 64
    grid = (triton.cdiv(K, BK) * triton.cdiv(V, BV) * N * H,)
    chunk_mesa_net_fwd_kernel_h[grid](
        k=k,
        v=v,
        beta=beta,
        g=g,
        h=h,
        h_kv=h_kv,
        h_init=h_init,
        h_kv_init=h_kv_init,
        h_final=h_final,
        h_kv_final=h_kv_final,
        cu_seqlens=cu_seqlens,
        split_offsets=split_offsets,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BS=BS,
        BK=BK,
        BV=BV,
        CAST_K_FP16=cast_k_to_fp16,
    )
    return h, h_kv, h_final, h_kv_final


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "STORE_INITIAL_STATE_GRADIENT": lambda args: args["dh0"] is not None,
        "USE_FINAL_STATE_GRADIENT": lambda args: args["dht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=runtime.get_tuned_config("mesa_net_chunk_bwd_kernel_dh") or _BWD_DH_CONFIGS,
    key=["H", "K", "V", "BT", "USE_G"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def chunk_mesa_net_bwd_kernel_dh(
    q,
    g,
    do,
    dh,
    dht,
    dh0,
    cu_seqlens,
    split_offsets,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    STORE_INITIAL_STATE_GRADIENT: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_k, i_v, i_nh = unflatten_program_id(tl.cdiv(K, BK), tl.cdiv(V, BV))
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(split_offsets + i_n).to(tl.int64)
    else:
        bos = i_n * T
        NT = tl.cdiv(T, BT)
        NS = tl.cdiv(T, BS)
        boh = i_n * NS

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_kv = m_k[:, None] & m_v[None, :]

    b_dh = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_FINAL_STATE_GRADIENT:
        p_dht = dht + i_nh * (K * V) + o_k[:, None] * V + o_v[None, :]
        b_dh += tl.load(p_dht, mask=m_kv, other=0.0).to(tl.float32)

    q_base = q + (bos * H + i_h) * K
    do_base = do + (bos * H + i_h) * V
    if USE_G:
        g_base = g + bos * H + i_h

    nts: tl.constexpr = BS // BT
    for i_c in range(NT - 1, -1, -1):
        i_t = i_c.to(tl.int64)
        i_s = i_t // nts
        o_dh = ((boh + i_s) * H + i_h) * (K * V)
        p_dh = dh + o_dh + o_k[:, None] * V + o_v[None, :]
        if i_c % nts == 0:
            tl.store(p_dh, b_dh.to(p_dh.dtype.element_ty), mask=m_kv)

        last_idx = tl.minimum((i_t + 1) * BT, T) - 1
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        p_q = q_base + o_k[:, None] + o_t[None, :] * (H * K)
        p_do = do_base + o_t[:, None] * (H * V) + o_v[None, :]
        b_q = tl.load(p_q, mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_do = tl.load(p_do, mask=m_t[:, None] & m_v[None, :], other=0.0)
        if scale != 1.0:
            b_q = (b_q * scale).to(b_q.dtype)

        if USE_G:
            b_g_last = tl.load(g_base + last_idx * H).to(tl.float32)
            b_g = tl.load(g_base + o_t * H, mask=m_t, other=0.0).to(tl.float32)
            b_q = (b_q * tl.where(m_t[None, :], exp2(b_g)[None, :], 0.0)).to(b_q.dtype)
            b_dh *= exp2(b_g_last)

        b_dh += safe_dot(b_q, b_do.to(b_q.dtype))

    if STORE_INITIAL_STATE_GRADIENT:
        p_dh0 = dh0 + i_nh * (K * V) + o_k[:, None] * V + o_v[None, :]
        tl.store(p_dh0, b_dh.to(p_dh0.dtype.element_ty), mask=m_kv)


def chunk_mesa_bwd_dh(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    do: torch.Tensor,
    h0: torch.Tensor | None,
    dht: torch.Tensor | None,
    scale: float = 1.0,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    split_size: int | None = None,
    states_in_fp32: bool = False,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute reverse-mode chunk boundary state gradients dh and dh0."""
    del chunk_indices
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size
    BS = BT if split_size is None else split_size
    assert BS % BT == 0, f"The `split_size` (got {BS}) must be a multiple of `chunk_size` {BT}"

    if cu_seqlens is None:
        N, NS, split_offsets = B, triton.cdiv(T, BS), None
    else:
        split_offsets = prepare_chunk_offsets(cu_seqlens, BS)
        N, NS = len(cu_seqlens) - 1, split_offsets[-1].item()

    dh = k.new_empty(B, NS, H, K, V, dtype=k.dtype if not states_in_fp32 else torch.float)
    dh0 = torch.empty_like(h0, dtype=torch.float) if h0 is not None else None

    def grid(meta):
        return (triton.cdiv(K, meta["BK"]) * triton.cdiv(V, meta["BV"]) * N * H,)

    chunk_mesa_net_bwd_kernel_dh[grid](
        q=q,
        g=g,
        do=do,
        dh=dh,
        dht=dht,
        dh0=dh0,
        cu_seqlens=cu_seqlens,
        split_offsets=split_offsets,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BS=BS,
    )
    return dh, dh0
