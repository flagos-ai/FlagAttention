# Copyright 2026 FlagOS Contributors

# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

# ruff: noqa: E501

import torch
import triton
import triton.language as tl

from flag_attn import runtime
from flag_attn.FLA.compat import libentry, libtuner
from flag_attn.FLA.index import prepare_chunk_indices
from triton.language import exp
from flag_attn.utils import check_shared_mem
from flag_attn.FLA.utils import FLA_GDN_FIX_BT

BKV_LIST = [64, 128] if check_shared_mem() else [32, 64]


_WIDE_OUTPUT = triton.Config({"BK": 64, "BV": 128}, num_warps=8, num_stages=1)
_FULL_VALUE_OUTPUT = triton.Config({"BK": 32, "BV": 256}, num_warps=8, num_stages=1)


def _select_output_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    if args["WIDE_OUTPUT"]:
        if args["V"] == 256:
            return [_FULL_VALUE_OUTPUT]
        return [_WIDE_OUTPUT]
    return [c for c in configs if c is not _WIDE_OUTPUT and c is not _FULL_VALUE_OUTPUT]


@libentry()
@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@libtuner(
    configs=([
        config
        for config in runtime.get_tuned_config(
            "chunk_fwd_kernel_o" if BKV_LIST[0] == 64 else "chunk_fwd_kernel_o_small_shared"
        )
    ] or [triton.Config({"BK": 32, "BV": 32}, num_warps=4, num_stages=1)]) + [_WIDE_OUTPUT, _FULL_VALUE_OUTPUT],
    prune_configs_by={"early_config_prune": _select_output_configs},
    key=["T", "H", "Hg", "K", "V", "BT", "IS_VARLEN", "USE_G", "HEADS_FIRST", "WIDE_OUTPUT"],
)
@triton.jit(do_not_specialize=["T"])
def chunk_fwd_kernel_o(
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
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEADS_FIRST: tl.constexpr,
    WIDE_OUTPUT: tl.constexpr,
):
    i_v = tl.program_id(0)
    if HEADS_FIRST:
        i_bh, i_t = tl.program_id(1), tl.program_id(2)
    else:
        i_t, i_bh = tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    # offset calculation
    qk_offset = (bos * Hg + i_h // (H // Hg)).to(tl.int64) * K
    q += qk_offset
    k += qk_offset
    vo_offset = (bos * H + i_h).to(tl.int64) * V
    v += vo_offset
    o += vo_offset
    h += (i_tg * H + i_h).to(tl.int64) * K * V

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(q, (T, K), (Hg * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_k = tl.make_block_ptr(k, (K, T), (1, Hg * K), (i_k * BK, i_t * BT), (BK, BT), (0, 1))
        p_h = tl.make_block_ptr(h, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0))
        # [BT, BK]
        b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
        # [BK, BT]
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        # [BK, BV]
        b_h = tl.load(p_h, boundary_check=(0, 1), padding_option="zero")

        # [BT, BK] @ [BK, BV] -> [BT, BV]
        b_o += tl.dot(b_q, b_h)
        # [BT, BK] @ [BK, BT] -> [BT, BT]
        b_A += tl.dot(b_q, b_k)

    if USE_G:
        g += bos * H + i_h
        p_g = tl.make_block_ptr(g, (T,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero").to(tl.float32)
        b_o = b_o * exp(b_g)[:, None]
        b_A = b_A * exp(b_g[:, None] - b_g[None, :])

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0)

    p_v = tl.make_block_ptr(v, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
    p_o = tl.make_block_ptr(o, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
    b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero")

    # Tensor-core operands use the same low-precision dtype.
    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


def _prefer_wide_output(T: int, K: int, V: int) -> bool:
    if K == V == 256:
        return T >= 512
    if K not in (128, 256) or V not in (128, 256):
        return False
    return T >= 2048 or (T >= 1024 and T % 64 == 0)


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,  # cumsum of log decay
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    B, T, Hg, K, V = *q.shape, v.shape[-1]
    H = v.shape[-2]
    BT = 64 if FLA_GDN_FIX_BT else min(chunk_size, max(16, triton.next_power_of_2(T)))
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    if Hg == 0 or H == 0 or H % Hg:
        raise ValueError("Expected positive head counts with H divisible by Hg")
    if k.shape != q.shape or v.shape[:2] != (B, T):
        raise ValueError("Incompatible Q, K and V shapes")

    eligible = (
        BT == 64
        and g is not None
        and q.dtype == k.dtype == v.dtype
        and q.dtype in (torch.float16, torch.bfloat16)
    )
    wide_output = eligible and _prefer_wide_output(T, K, V)
    heads_first = wide_output and T >= 1024
    grid_heads = H if cu_seqlens is not None else B * H
    if max(grid_heads, NT) > 0x7FFFFFFF:
        raise ValueError("Output grid exceeds the Hygon launch limit")

    o = torch.empty_like(v)

    def grid(meta):
        nv = triton.cdiv(V, meta["BV"])
        if heads_first:
            return nv, grid_heads, NT
        return nv, NT, grid_heads

    chunk_fwd_kernel_o[grid](
        q,
        k,
        v,
        h,
        g,
        o,
        cu_seqlens,
        chunk_indices,
        scale,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        HEADS_FIRST=heads_first,
        WIDE_OUTPUT=wide_output,
    )
    return o
