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
# Portions adapted from flash-linear-attention (MIT).

"""Self-contained scalar-decay chunk helpers for CyFA.

Bundled inside `flag_attn/FLA/cyfa/` so CyFA works standalone with `exp2` log2
scaling, `state_v_first`, `chunk_indices`, and `chunk_bwd_dv` across all
FlagAttention backends (including overlay-synced remote experiments).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn import runtime
from flag_attn.FLA.index import prepare_chunk_offsets
from flag_attn.FLA.utils import exp2
from flag_attn.utils import check_shared_mem

BKV_LIST = [64, 128] if check_shared_mem() else [32, 64]
BKV_LIST_H = [32, 64] if check_shared_mem() else [16, 32]
NUM_WARPS = [2, 4] if check_shared_mem() else [2, 4]


# ---------------------------------------------------------------------------
# Scalar cumsum (local + global)
# ---------------------------------------------------------------------------


@triton.heuristics(
    {
        "HAS_SCALE": lambda args: args["scale"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[triton.Config({}, num_warps=w) for w in [2, 4]],
    key=["BT", "REVERSE"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def _chunk_local_cumsum_scalar_kernel(
    s,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    offsets = (bos + o_t) * H + i_h
    b_s = tl.load(s + offsets, mask=m_t, other=0.0).to(tl.float32)
    b_o = tl.cumsum(b_s, axis=0)
    if REVERSE:
        b_z = tl.sum(b_s, axis=0)
        b_o = -b_o + b_z + b_s
    if HAS_SCALE:
        b_o *= scale
    tl.store(o + offsets, b_o.to(o.dtype.element_ty), mask=m_t)


def chunk_local_cumsum(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = torch.float32,
) -> torch.Tensor:
    B, T, H = g.shape
    BT = chunk_size
    assert BT == 2 ** (BT.bit_length() - 1), "chunk_size must be a power of 2."
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    g_org = g
    g_out = torch.empty_like(g, dtype=output_dtype or g.dtype)
    if NT == 0:
        return g_out
    _chunk_local_cumsum_scalar_kernel[(NT, B * H if cu_seqlens is None else H)](
        g_org,
        g_out,
        scale,
        cu_seqlens,
        chunk_indices,
        T=T,
        B=B,
        H=H,
        BT=BT,
        REVERSE=reverse,
    )
    return g_out


@triton.heuristics(
    {
        "HAS_SCALE": lambda args: args["scale"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[
        triton.Config({"BT": 128}, num_warps=4, num_stages=1),
        triton.Config({"BT": 256}, num_warps=4, num_stages=1),
    ],
    key=["REVERSE"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def _chunk_global_cumsum_scalar_kernel(
    s,
    o,
    scale,
    cu_seqlens,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_nh = tl.program_id(0).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_n * T

    b_z = tl.zeros([], dtype=tl.float32)
    NT = tl.cdiv(T, BT)
    for i_c in range(NT):
        i_t = NT - 1 - i_c if REVERSE else i_c
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        offsets = (bos + o_t) * H + i_h
        b_s = tl.load(s + offsets, mask=m_t, other=0.0).to(tl.float32)
        b_o = tl.cumsum(b_s, axis=0)
        b_ss = tl.sum(b_s, axis=0)
        if REVERSE:
            b_o = -b_o + b_ss + b_s
        b_o += b_z
        b_z += b_ss
        if HAS_SCALE:
            b_o *= scale
        tl.store(o + offsets, b_o.to(o.dtype.element_ty), mask=m_t)


def chunk_global_cumsum(
    s: torch.Tensor,
    reverse: bool = False,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = torch.float32,
) -> torch.Tensor:
    B, T, H = s.shape
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    out = torch.empty_like(s, dtype=output_dtype or s.dtype)
    if N == 0:
        return out
    _chunk_global_cumsum_scalar_kernel[(N * H,)](
        s,
        out,
        scale,
        cu_seqlens,
        T=T,
        B=B,
        H=H,
        REVERSE=reverse,
    )
    return out


# ---------------------------------------------------------------------------
# Scalar-decay chunk_fwd_h / chunk_bwd_dh (log2 base via exp2)
# ---------------------------------------------------------------------------


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[
        triton.Config({"BK": bk, "BV": bv}, num_warps=4, num_stages=2)
        for bk in (BKV_LIST_H[:1] if len(BKV_LIST_H) > 0 else [32])
        for bv in BKV_LIST_H
    ],
    key=["K", "V", "BT", "STATE_V_FIRST"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def _chunk_fwd_h_kernel(
    k,
    v,
    h,
    g,
    h0,
    ht,
    cu_seqlens,
    split_offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
):
    i_k = tl.program_id(0).to(tl.int64)
    i_v = tl.program_id(1).to(tl.int64)
    i_nh = tl.program_id(2).to(tl.int64)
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
        boh = i_n * NT

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    b_h = tl.zeros([BK, BV], dtype=tl.float32)

    if USE_INITIAL_STATE:
        base_h0 = h0 + i_nh * K * V
        if STATE_V_FIRST:
            p_h0 = base_h0 + o_v[:, None] * K + o_k[None, :]
            b_h = tl.trans(tl.load(p_h0, mask=m_v[:, None] & m_k[None, :], other=0.0)).to(tl.float32)
        else:
            p_h0 = base_h0 + o_k[:, None] * V + o_v[None, :]
            b_h = tl.load(p_h0, mask=m_k[:, None] & m_v[None, :], other=0.0).to(tl.float32)

    for i_t in range(NT):
        o_h = ((boh + i_t) * H + i_h) * K * V
        if STATE_V_FIRST:
            p_h = h + o_h + o_v[:, None] * K + o_k[None, :]
            tl.store(p_h, tl.trans(b_h).to(h.dtype.element_ty), mask=m_v[:, None] & m_k[None, :])
        else:
            p_h = h + o_h + o_k[:, None] * V + o_v[None, :]
            tl.store(p_h, b_h.to(h.dtype.element_ty), mask=m_k[:, None] & m_v[None, :])

        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        p_k = k + (bos + o_t[None, :]) * (H * K) + i_h * K + o_k[:, None]
        p_v = v + (bos + o_t[:, None]) * (H * V) + i_h * V + o_v[None, :]
        b_k = tl.load(p_k, mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0)

        last_idx = tl.minimum((i_t + 1) * BT, T) - 1
        b_g_last = tl.load(g + (bos + last_idx) * H + i_h).to(tl.float32)
        b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
        b_h *= exp2(b_g_last)
        b_v = (b_v * exp2(b_g_last - b_g)[:, None]).to(b_v.dtype)
        b_h += tl.dot(b_k, b_v)

    if STORE_FINAL_STATE:
        base_ht = ht + i_nh * K * V
        if STATE_V_FIRST:
            p_ht = base_ht + o_v[:, None] * K + o_k[None, :]
            tl.store(p_ht, tl.trans(b_h).to(ht.dtype.element_ty), mask=m_v[:, None] & m_k[None, :])
        else:
            p_ht = base_ht + o_k[:, None] * V + o_v[None, :]
            tl.store(p_ht, b_h.to(ht.dtype.element_ty), mask=m_k[:, None] & m_v[None, :])


def chunk_fwd_h(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    h0: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    states_in_fp32: bool = False,
    state_v_first: bool = False,
    chunk_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    del chunk_indices
    B, T, H, K = k.shape
    V = v.shape[-1]
    BT = chunk_size
    if cu_seqlens is None:
        N, NT, split_offsets = B, triton.cdiv(T, BT), None
    else:
        split_offsets = prepare_chunk_offsets(cu_seqlens, BT)
        N, NT = len(cu_seqlens) - 1, int(split_offsets[-1].item())

    state_shape = (V, K) if state_v_first else (K, V)
    h_dtype = torch.float32 if states_in_fp32 else k.dtype
    h = k.new_empty(B, NT, H, *state_shape, dtype=h_dtype)
    ht = k.new_empty(N, H, *state_shape, dtype=torch.float32) if output_final_state else None
    if NT == 0 or N == 0:
        if ht is not None and h0 is not None:
            ht.copy_(h0.to(torch.float32))
        elif ht is not None:
            ht.zero_()
        return h, ht

    def grid(meta):
        return (triton.cdiv(K, meta["BK"]), triton.cdiv(V, meta["BV"]), N * H)

    _chunk_fwd_h_kernel[grid](
        k=k,
        v=v,
        h=h,
        g=g,
        h0=h0,
        ht=ht,
        cu_seqlens=cu_seqlens,
        split_offsets=split_offsets,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
    )
    return h, ht


@triton.heuristics(
    {
        "STORE_INITIAL_STATE_GRADIENT": lambda args: args["dh0"] is not None,
        "USE_FINAL_STATE_GRADIENT": lambda args: args["dht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[
        triton.Config({"BK": bk, "BV": bv}, num_warps=4, num_stages=2)
        for bk in (BKV_LIST_H[:1] if len(BKV_LIST_H) > 0 else [32])
        for bv in BKV_LIST_H
    ],
    key=["K", "V", "BT"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def _chunk_bwd_dh_kernel(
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
    BK: tl.constexpr,
    BV: tl.constexpr,
    STORE_INITIAL_STATE_GRADIENT: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_k = tl.program_id(0).to(tl.int64)
    i_v = tl.program_id(1).to(tl.int64)
    i_nh = tl.program_id(2).to(tl.int64)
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
        boh = i_n * NT

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    b_dh = tl.zeros([BK, BV], dtype=tl.float32)

    if USE_FINAL_STATE_GRADIENT:
        p_dht = dht + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        b_dh += tl.load(p_dht, mask=m_k[:, None] & m_v[None, :], other=0.0).to(tl.float32)

    for i_t in range(NT - 1, -1, -1):
        o_dh = ((boh + i_t) * H + i_h) * K * V
        p_dh = dh + o_dh + o_k[:, None] * V + o_v[None, :]
        tl.store(p_dh, b_dh.to(dh.dtype.element_ty), mask=m_k[:, None] & m_v[None, :])

        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        p_q = q + (bos + o_t[None, :]) * (H * K) + i_h * K + o_k[:, None]
        p_do = do + (bos + o_t[:, None]) * (H * V) + i_h * V + o_v[None, :]
        b_q = tl.load(p_q, mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_do = tl.load(p_do, mask=m_t[:, None] & m_v[None, :], other=0.0)

        last_idx = tl.minimum((i_t + 1) * BT, T) - 1
        b_g_last = tl.load(g + (bos + last_idx) * H + i_h).to(tl.float32)
        b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
        b_q = (b_q * (scale * exp2(b_g))[None, :]).to(b_q.dtype)
        b_dh *= exp2(b_g_last)
        b_dh += tl.dot(b_q, b_do.to(b_q.dtype))

    if STORE_INITIAL_STATE_GRADIENT:
        p_dh0 = dh0 + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_dh0, b_dh.to(dh0.dtype.element_ty), mask=m_k[:, None] & m_v[None, :])


def chunk_bwd_dh(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    do: torch.Tensor,
    h0: torch.Tensor | None,
    dht: torch.Tensor | None,
    scale: float,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    states_in_fp32: bool = False,
    chunk_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    del chunk_indices
    B, T, H, K = k.shape
    V = v.shape[-1]
    BT = chunk_size
    if cu_seqlens is None:
        N, NT, split_offsets = B, triton.cdiv(T, BT), None
    else:
        split_offsets = prepare_chunk_offsets(cu_seqlens, BT)
        N, NT = len(cu_seqlens) - 1, int(split_offsets[-1].item())

    dh_dtype = torch.float32 if states_in_fp32 else k.dtype
    dh = k.new_empty(B, NT, H, K, V, dtype=dh_dtype)
    dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None
    if NT == 0 or N == 0:
        if dh0 is not None and dht is not None:
            dh0.copy_(dht.to(torch.float32))
        elif dh0 is not None:
            dh0.zero_()
        return dh, dh0

    def grid(meta):
        return (triton.cdiv(K, meta["BK"]), triton.cdiv(V, meta["BV"]), N * H)

    _chunk_bwd_dh_kernel[grid](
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
    )
    return dh, dh0


# ---------------------------------------------------------------------------
# Scalar-decay chunk_fwd_o (state_v_first) & chunk_bwd_dv (log2 base via exp2)
# ---------------------------------------------------------------------------


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=[
        triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=2),
        triton.Config({"BK": 32, "BV": 64}, num_warps=4, num_stages=1),
    ]
    if check_shared_mem()
    else [
        triton.Config({"BK": 32, "BV": 32}, num_warps=4, num_stages=1),
        triton.Config({"BK": 32, "BV": 64}, num_warps=4, num_stages=1),
    ],
    key=["K", "V", "BT", "STATE_V_FIRST"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def _chunk_fwd_o_kernel(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
):
    i_v = tl.program_id(0).to(tl.int64)
    i_t = tl.program_id(1).to(tl.int64)
    i_bh = tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    o += (bos * H + i_h) * V
    h += (i_tg * H + i_h) * K * V

    o_t = i_t * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    m_t = o_t < T
    m_v = o_v < V
    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0.0)
        b_k = tl.load(k + o_k[:, None] + o_t[None, :] * (H * K), mask=m_k[:, None] & m_t[None, :], other=0.0)
        if STATE_V_FIRST:
            b_h = tl.load(h + o_v[:, None] * K + o_k[None, :], mask=m_v[:, None] & m_k[None, :], other=0.0)
            b_o += tl.dot(b_q, tl.trans(b_h).to(b_q.dtype))
        else:
            b_h = tl.load(h + o_k[:, None] * V + o_v[None, :], mask=m_k[:, None] & m_v[None, :], other=0.0)
            b_o += tl.dot(b_q, b_h.to(b_q.dtype))
        b_A += tl.dot(b_q, b_k)

    b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
    b_o *= exp2(b_g)[:, None]
    b_A *= exp2(b_g[:, None] - b_g[None, :])
    m_A = (o_t[:, None] >= o_t[None, :]) & m_t[:, None] & m_t[None, :]
    b_A = tl.where(m_A, b_A, 0.0)

    b_v = tl.load(v + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
    b_o = (b_o + tl.dot(b_A.to(b_v.dtype), b_v)) * scale
    tl.store(o + o_t[:, None] * (H * V) + o_v[None, :], b_o.to(o.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor,
    scale: float,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.Tensor | None = None,
    state_v_first: bool = False,
) -> torch.Tensor:
    B, T, H, K = q.shape
    V = v.shape[-1]
    BT = chunk_size
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    o = torch.empty_like(v)
    if NT == 0:
        return o

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), NT, H if cu_seqlens is not None else B * H)

    _chunk_fwd_o_kernel[grid](
        q=q,
        k=k,
        v=v,
        h=h,
        g=g,
        o=o,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
    )
    return o


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=[
        triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=2),
        triton.Config({"BK": 32, "BV": 64}, num_warps=4, num_stages=1),
    ]
    if check_shared_mem()
    else [
        triton.Config({"BK": 32, "BV": 32}, num_warps=4, num_stages=1),
        triton.Config({"BK": 32, "BV": 64}, num_warps=4, num_stages=1),
    ],
    key=["K", "V", "BT"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def _chunk_bwd_dv_kernel(
    q,
    k,
    g,
    do,
    dh,
    dv,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v = tl.program_id(0).to(tl.int64)
    i_t = tl.program_id(1).to(tl.int64)
    i_bh = tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    do += (bos * H + i_h) * V
    dv += (bos * H + i_h) * V
    dh += (i_tg * H + i_h) * K * V

    o_t = i_t * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    m_t = o_t < T
    m_v = o_v < V
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    b_dv = tl.zeros([BT, BV], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0.0)
        b_q = tl.load(q + o_k[:, None] + o_t[None, :] * (H * K), mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_dh = tl.load(dh + o_k[:, None] * V + o_v[None, :], mask=m_k[:, None] & m_v[None, :], other=0.0)
        b_A += tl.dot(b_k, b_q)
        b_dv += tl.dot(b_k, b_dh.to(b_k.dtype))

    b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
    last_idx = tl.minimum((i_t + 1) * BT, T) - 1
    b_g_last = tl.load(g + (bos + last_idx) * H + i_h).to(tl.float32)
    b_dv *= tl.where(m_t, exp2(-b_g + b_g_last), 0.0)[:, None]
    m_A = (o_t[:, None] <= o_t[None, :]) & m_t[:, None] & m_t[None, :]
    b_A = tl.where(m_A, b_A * exp2(b_g[None, :] - b_g[:, None]) * scale, 0.0)
    b_do = tl.load(do + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
    b_dv += tl.dot(b_A.to(b_do.dtype), b_do)
    tl.store(dv + o_t[:, None] * (H * V) + o_v[None, :], b_dv.to(dv.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])


def chunk_bwd_dv(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    scale: float,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    B, T, H, K = k.shape
    V = do.shape[-1]
    BT = chunk_size
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    dv = torch.empty_like(do)
    if NT == 0:
        return dv

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), NT, H if cu_seqlens is not None else B * H)

    _chunk_bwd_dv_kernel[grid](
        q=q,
        k=k,
        g=g,
        do=do,
        dh=dh,
        dv=dv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
    )
    return dv
