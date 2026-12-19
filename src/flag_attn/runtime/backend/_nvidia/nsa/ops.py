# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0.
# NVIDIA NSA kernels derived from flash-linear-attention (MIT); see LICENSE.fla.
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from ._compat import autocast_custom_bwd, autocast_custom_fwd, autotune_cache_kwargs, contiguous, maxnreg_kwargs
from .utils import ensure_triton_allocator, nsa_num_warps, nvidia_prepare_chunk_indices


@triton.jit
def _mean_pooling_fwd_tile(
    x,
    o,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    i_d,
    i_t,
    i_bh,
):
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    rows = i_t * BT + tl.arange(0, BT)
    cols = i_d * BD + tl.arange(0, BD)
    p_x = x + ((bos + rows[:, None]).to(tl.int64) * H + i_h) * D + cols[None, :]
    b_x = tl.load(p_x, mask=(rows[:, None] < T) & (cols[None, :] < D), other=0.0)
    b_o = tl.sum(b_x.to(tl.float32), axis=0) / tl.minimum(BT, T - i_t * BT)
    tl.store(o + (i_tg.to(tl.int64) * H + i_h) * D + cols, b_o.to(o.dtype.element_ty), mask=cols < D)


@triton.jit
def _mean_pooling_bwd_tile(
    do,
    dx,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    i_d,
    i_t,
    i_bh,
    ACCUM: tl.constexpr = False,
):
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    rows = i_t * BT + tl.arange(0, BT)
    cols = i_d * BD + tl.arange(0, BD)
    p_dx = dx + ((bos + rows[:, None]).to(tl.int64) * H + i_h) * D + cols[None, :]
    mask = (rows[:, None] < T) & (cols[None, :] < D)
    b_do = tl.load(do + (i_tg.to(tl.int64) * H + i_h) * D + cols, mask=cols < D, other=0.0).to(tl.float32)
    b_dx = tl.broadcast_to(b_do[None, :] / tl.minimum(BT, T - i_t * BT), (BT, BD))
    if ACCUM:
        b_dx += tl.load(p_dx, mask=mask, other=0.0).to(tl.float32)
    tl.store(p_dx, b_dx.to(p_dx.dtype.element_ty), mask=mask)


def _prune_pooling_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    packed_input = args.get("x") is not None and args["x"].dtype in (torch.bfloat16, torch.float16)
    return [c for c in configs if packed_input or args.get("D", 0) <= 128 or c.num_warps == 4]


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "BD": lambda args: min(256, triton.next_power_of_2(args["D"])),
    }
)
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, **regs)
        for num_warps in nsa_num_warps((2, 4))
        for regs in ({}, maxnreg_kwargs)
    ],
    key=["BT", "D", "H"],
    prune_configs_by={"early_config_prune": _prune_pooling_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def mean_pooling_fwd_kernel(
    x,
    o,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    _mean_pooling_fwd_tile(
        x,
        o,
        cu_seqlens,
        chunk_indices,
        T,
        H,
        D,
        BT,
        BD,
        IS_VARLEN,
        tl.program_id(0),
        tl.program_id(1),
        tl.program_id(2),
    )


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "BD": lambda args: min(256, triton.next_power_of_2(args["D"])),
    }
)
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, **regs)
        for num_warps in nsa_num_warps((2, 4))
        for regs in ({}, maxnreg_kwargs)
    ],
    key=["BT", "D", "H", "ACCUM"],
    restore_value=["dx"],
    prune_configs_by={"early_config_prune": _prune_pooling_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def mean_pooling_bwd_kernel(
    do,
    dx,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    ACCUM: tl.constexpr,
):
    _mean_pooling_bwd_tile(
        do,
        dx,
        cu_seqlens,
        chunk_indices,
        T,
        H,
        D,
        BT,
        BD,
        IS_VARLEN,
        tl.program_id(0),
        tl.program_id(1),
        tl.program_id(2),
        ACCUM,
    )


def mean_pooling_fwd(
    x: torch.Tensor,
    chunk_size: int,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    B, T, H, D = x.shape
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = nvidia_prepare_chunk_indices(cu_seqlens, chunk_size)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    o = x.new_empty(B, NT, H, D)

    def grid(meta):
        return (triton.cdiv(D, meta["BD"]), NT, B * H)

    mean_pooling_fwd_kernel[grid](
        x,
        o,
        cu_seqlens,
        chunk_indices,
        T=T,
        H=H,
        D=D,
        BT=BT,
    )
    return o


def mean_pooling_bwd(
    do: torch.Tensor,
    batch_size: int,
    seq_len: int,
    chunk_size: int,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    *,
    out_dx: torch.Tensor | None = None,
    accum: bool = False,
) -> torch.Tensor:
    """Expand pooled gradients, optionally adding into a contiguous output buffer."""
    do = do.contiguous()
    B, T, H, D = batch_size, seq_len, *do.shape[-2:]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = nvidia_prepare_chunk_indices(cu_seqlens, chunk_size)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dx = _pooling_output(do, out_dx, (B, T, H, D), accum)

    def grid(meta):
        return (triton.cdiv(D, meta["BD"]), NT, B * H)

    mean_pooling_bwd_kernel[grid](
        do,
        dx,
        cu_seqlens,
        chunk_indices,
        T=T,
        H=H,
        D=D,
        BT=BT,
        ACCUM=accum,
    )
    return dx


class MeanPoolingFunction(torch.autograd.Function):
    @staticmethod
    @contiguous
    def forward(ctx, x, chunk_size, cu_seqlens=None):
        o = mean_pooling_fwd(x, chunk_size, cu_seqlens)
        ctx.batch_size = x.shape[0]
        ctx.seq_len = x.shape[1]
        ctx.chunk_size = chunk_size
        ctx.cu_seqlens = cu_seqlens
        return o

    @staticmethod
    @contiguous
    def backward(ctx, do):
        batch_size = ctx.batch_size
        seq_len = ctx.seq_len
        chunk_size = ctx.chunk_size
        cu_seqlens = ctx.cu_seqlens
        dx = mean_pooling_bwd(do, batch_size, seq_len, chunk_size, cu_seqlens)
        return dx, None, None


def mean_pooling(
    x: torch.Tensor,
    chunk_size: int,
    cu_seqlens: torch.LongTensor | None = None,
) -> torch.Tensor:
    r"""
    Average-pool ``x`` along the sequence dimension with the given ``chunk_size``.

    Args:
        x: Input tensor of shape ``[B, T, H, D]``.
        chunk_size: Size of each pooling chunk.
        cu_seqlens: Optional cumulative sequence lengths for variable-length sequences.

    Returns:
        Pooled tensor of shape ``[B, NT, H, D]`` where ``NT = ceil(T / chunk_size)``.
    """
    return MeanPoolingFunction.apply(x, chunk_size, cu_seqlens)


@triton.autotune(
    configs=[triton.Config({"BN": bn}, num_warps=w) for bn in [16, 32, 64, 128] for w in nsa_num_warps((2, 4, 8))],
    key=["V", "HAS_G_SLC", "HAS_CMP", "HAS_SWA"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["N"])
def fused_nsa_gate_combine_fwd_kernel(
    o_slc,
    g_slc,
    o_cmp,
    g_cmp,
    o_swa,
    g_swa,
    o_out,
    N,
    V: tl.constexpr,
    BN: tl.constexpr,
    BV: tl.constexpr,
    HAS_G_SLC: tl.constexpr,
    HAS_CMP: tl.constexpr,
    HAS_SWA: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    o_n = i_n * BN + tl.arange(0, BN)
    o_v = tl.arange(0, BV)
    m_n = o_n < N
    m_nv = m_n[:, None] & (o_v[None, :] < V)
    offs = o_n[:, None] * V + o_v[None, :]

    acc = tl.load(o_slc + offs, mask=m_nv, other=0.0).to(tl.float32)
    if HAS_G_SLC:
        gs = tl.load(g_slc + o_n, mask=m_n, other=0.0).to(tl.float32)
        acc = acc * gs[:, None]
    if HAS_CMP:
        oc = tl.load(o_cmp + offs, mask=m_nv, other=0.0).to(tl.float32)
        gc = tl.load(g_cmp + o_n, mask=m_n, other=0.0).to(tl.float32)
        acc += oc * gc[:, None]
    if HAS_SWA:
        ow = tl.load(o_swa + offs, mask=m_nv, other=0.0).to(tl.float32)
        gw = tl.load(g_swa + o_n, mask=m_n, other=0.0).to(tl.float32)
        acc += ow * gw[:, None]

    tl.store(o_out + offs, acc.to(o_out.dtype.element_ty), mask=m_nv)


@triton.autotune(
    configs=[triton.Config({"BN": bn}, num_warps=w) for bn in [16, 32, 64, 128] for w in nsa_num_warps((2, 4, 8))],
    key=["V", "HAS_G_SLC", "HAS_CMP", "HAS_SWA", "NEED_DG_SLC", "NEED_DG_CMP", "NEED_DG_SWA"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["N"])
def fused_nsa_gate_combine_bwd_kernel(
    do,
    o_slc,
    g_slc,
    o_cmp,
    g_cmp,
    o_swa,
    g_swa,
    do_slc,
    dg_slc,
    do_cmp,
    dg_cmp,
    do_swa,
    dg_swa,
    N,
    V: tl.constexpr,
    BN: tl.constexpr,
    BV: tl.constexpr,
    HAS_G_SLC: tl.constexpr,
    HAS_CMP: tl.constexpr,
    HAS_SWA: tl.constexpr,
    NEED_DG_SLC: tl.constexpr,
    NEED_DG_CMP: tl.constexpr,
    NEED_DG_SWA: tl.constexpr,
    DELTA_SLC=None,
    DELTA_CMP=None,
    DELTA_SWA=None,
    FUSE_DELTA: tl.constexpr = False,
    ROUND_DELTA: tl.constexpr = False,
):
    i_n = tl.program_id(0).to(tl.int64)
    o_n = i_n * BN + tl.arange(0, BN)
    o_v = tl.arange(0, BV)
    m_n = o_n < N
    m_nv = m_n[:, None] & (o_v[None, :] < V)
    offs = o_n[:, None] * V + o_v[None, :]

    b_do = tl.load(do + offs, mask=m_nv, other=0.0).to(tl.float32)

    if HAS_G_SLC:
        b_gs = tl.load(g_slc + o_n, mask=m_n, other=0.0).to(tl.float32)
        tl.store(do_slc + offs, (b_do * b_gs[:, None]).to(do_slc.dtype.element_ty), mask=m_nv)
        if NEED_DG_SLC or FUSE_DELTA:
            b_os = tl.load(o_slc + offs, mask=m_nv, other=0.0).to(tl.float32)
            dot_s = tl.sum(b_do * b_os, axis=1)
            if NEED_DG_SLC:
                tl.store(dg_slc + o_n, dot_s.to(dg_slc.dtype.element_ty), mask=m_n)
            if FUSE_DELTA:
                if ROUND_DELTA:
                    branch_do = (b_do * b_gs[:, None]).to(do_slc.dtype.element_ty).to(tl.float32)
                    branch_delta = tl.sum(b_os * branch_do, 1)
                else:
                    branch_delta = b_gs * dot_s
                tl.store(DELTA_SLC + o_n, branch_delta, mask=m_n)
    else:
        tl.store(do_slc + offs, b_do.to(do_slc.dtype.element_ty), mask=m_nv)
        if FUSE_DELTA:
            b_os = tl.load(o_slc + offs, mask=m_nv, other=0.0).to(tl.float32)
            if ROUND_DELTA:
                branch_do = b_do.to(do_slc.dtype.element_ty).to(tl.float32)
            else:
                branch_do = b_do
            tl.store(DELTA_SLC + o_n, tl.sum(branch_do * b_os, 1), mask=m_n)

    if HAS_CMP:
        b_gc = tl.load(g_cmp + o_n, mask=m_n, other=0.0).to(tl.float32)
        tl.store(do_cmp + offs, (b_do * b_gc[:, None]).to(do_cmp.dtype.element_ty), mask=m_nv)
        if NEED_DG_CMP or FUSE_DELTA:
            b_oc = tl.load(o_cmp + offs, mask=m_nv, other=0.0).to(tl.float32)
            dot_c = tl.sum(b_do * b_oc, axis=1)
            if NEED_DG_CMP:
                tl.store(dg_cmp + o_n, dot_c.to(dg_cmp.dtype.element_ty), mask=m_n)
            if FUSE_DELTA:
                if ROUND_DELTA:
                    branch_do = (b_do * b_gc[:, None]).to(do_cmp.dtype.element_ty).to(tl.float32)
                    branch_delta = tl.sum(b_oc * branch_do, 1)
                else:
                    branch_delta = b_gc * dot_c
                tl.store(DELTA_CMP + o_n, branch_delta, mask=m_n)

    if HAS_SWA:
        b_gw = tl.load(g_swa + o_n, mask=m_n, other=0.0).to(tl.float32)
        tl.store(do_swa + offs, (b_do * b_gw[:, None]).to(do_swa.dtype.element_ty), mask=m_nv)
        if NEED_DG_SWA or FUSE_DELTA:
            b_ow = tl.load(o_swa + offs, mask=m_nv, other=0.0).to(tl.float32)
            dot_w = tl.sum(b_do * b_ow, axis=1)
            if NEED_DG_SWA:
                tl.store(dg_swa + o_n, dot_w.to(dg_swa.dtype.element_ty), mask=m_n)
            if FUSE_DELTA:
                if ROUND_DELTA:
                    branch_do = (b_do * b_gw[:, None]).to(do_swa.dtype.element_ty).to(tl.float32)
                    branch_delta = tl.sum(b_ow * branch_do, 1)
                else:
                    branch_delta = b_gw * dot_w
                tl.store(DELTA_SWA + o_n, branch_delta, mask=m_n)


def _gate_combine_forward(ctx, o_slc, g_slc, o_cmp, g_cmp, o_swa, g_swa):
    N = o_slc.shape[0] * o_slc.shape[1] * o_slc.shape[2]
    V = o_slc.shape[-1]
    BV = max(16, triton.next_power_of_2(V))
    dtype = o_slc.dtype
    for tensor in (g_slc, o_cmp, g_cmp if o_cmp is not None else None, o_swa, g_swa if o_swa is not None else None):
        if tensor is not None:
            dtype = torch.promote_types(dtype, tensor.dtype)
    o_out = torch.empty_like(o_slc, dtype=dtype)

    has_g_slc = g_slc is not None
    has_cmp = o_cmp is not None
    has_swa = o_swa is not None

    def grid(meta):
        return (triton.cdiv(N, meta["BN"]),)

    fused_nsa_gate_combine_fwd_kernel[grid](
        o_slc=o_slc,
        g_slc=g_slc if has_g_slc else o_slc,
        o_cmp=o_cmp if has_cmp else o_slc,
        g_cmp=g_cmp if has_cmp else o_slc,
        o_swa=o_swa if has_swa else o_slc,
        g_swa=g_swa if has_swa else o_slc,
        o_out=o_out,
        N=N,
        V=V,
        BV=BV,
        HAS_G_SLC=has_g_slc,
        HAS_CMP=has_cmp,
        HAS_SWA=has_swa,
    )
    if ctx is not None:
        ctx.save_for_backward(o_slc, g_slc, o_cmp, g_cmp, o_swa, g_swa)
    return o_out


class FusedNSAGateCombineFunction(torch.autograd.Function):
    @staticmethod
    @contiguous
    @autocast_custom_fwd
    def forward(ctx, o_slc, g_slc, o_cmp, g_cmp, o_swa, g_swa):
        return _gate_combine_forward(ctx, o_slc, g_slc, o_cmp, g_cmp, o_swa, g_swa)

    @staticmethod
    @contiguous
    @autocast_custom_bwd
    def backward(ctx, do):
        ensure_triton_allocator()
        o_slc, g_slc, o_cmp, g_cmp, o_swa, g_swa = ctx.saved_tensors
        N = o_slc.shape[0] * o_slc.shape[1] * o_slc.shape[2]
        V = o_slc.shape[-1]
        BV = max(16, triton.next_power_of_2(V))

        has_g_slc = g_slc is not None
        has_cmp = o_cmp is not None
        has_swa = o_swa is not None
        need_dg_slc = has_g_slc and ctx.needs_input_grad[1]
        need_dg_cmp = has_cmp and ctx.needs_input_grad[3]
        need_dg_swa = has_swa and ctx.needs_input_grad[5]

        do_slc = torch.empty_like(o_slc)
        dg_slc = torch.empty_like(g_slc) if need_dg_slc else None
        do_cmp = torch.empty_like(o_cmp) if has_cmp else None
        dg_cmp = torch.empty_like(g_cmp) if need_dg_cmp else None
        do_swa = torch.empty_like(o_swa) if has_swa else None
        dg_swa = torch.empty_like(g_swa) if need_dg_swa else None

        def grid(meta):
            return (triton.cdiv(N, meta["BN"]),)

        fused_nsa_gate_combine_bwd_kernel[grid](
            do=do,
            o_slc=o_slc,
            g_slc=g_slc if has_g_slc else o_slc,
            o_cmp=o_cmp if has_cmp else o_slc,
            g_cmp=g_cmp if has_cmp else o_slc,
            o_swa=o_swa if has_swa else o_slc,
            g_swa=g_swa if has_swa else o_slc,
            do_slc=do_slc,
            dg_slc=dg_slc if need_dg_slc else o_slc,
            do_cmp=do_cmp if has_cmp else o_slc,
            dg_cmp=dg_cmp if need_dg_cmp else o_slc,
            do_swa=do_swa if has_swa else o_slc,
            dg_swa=dg_swa if need_dg_swa else o_slc,
            N=N,
            V=V,
            BV=BV,
            HAS_G_SLC=has_g_slc,
            HAS_CMP=has_cmp,
            HAS_SWA=has_swa,
            NEED_DG_SLC=need_dg_slc,
            NEED_DG_CMP=need_dg_cmp,
            NEED_DG_SWA=need_dg_swa,
        )
        return do_slc, dg_slc, do_cmp, dg_cmp, do_swa, dg_swa


def fused_nsa_gate_combine(
    o_slc: torch.Tensor,
    g_slc: torch.Tensor | None = None,
    o_cmp: torch.Tensor | None = None,
    g_cmp: torch.Tensor | None = None,
    o_swa: torch.Tensor | None = None,
    g_swa: torch.Tensor | None = None,
) -> torch.Tensor:
    if g_slc is None and o_cmp is None and o_swa is None:
        return o_slc
    if o_slc.is_cuda and o_slc.shape[-1] <= 512:
        if not torch.is_grad_enabled() or not any(
            t is not None and t.requires_grad for t in (o_slc, g_slc, o_cmp, g_cmp, o_swa, g_swa)
        ):
            return _gate_combine_forward(None, o_slc, g_slc, o_cmp, g_cmp, o_swa, g_swa)
        return FusedNSAGateCombineFunction.apply(o_slc, g_slc, o_cmp, g_cmp, o_swa, g_swa)
    o = o_slc * g_slc.unsqueeze(-1) if g_slc is not None else o_slc
    if o_cmp is not None:
        o = torch.addcmul(o, o_cmp, g_cmp.unsqueeze(-1))
    if o_swa is not None:
        o = torch.addcmul(o, o_swa, g_swa.unsqueeze(-1))
    return o


@triton.autotune(
    configs=[triton.Config({"BN": bn}, num_warps=w) for bn in (32, 64, 128) for w in (2, 4)],
    key=["V"],
    **autotune_cache_kwargs,
)
@triton.jit
def nvidia_attn_bwd_preprocess_kernel(O, DO, Delta, N, V: tl.constexpr, BV: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BN + tl.arange(0, BN)
    cols = tl.arange(0, BV)
    acc = tl.full((BN, BV), 0, tl.float32)
    for start in range(0, V, BV):
        offsets = rows[:, None] * V + start + cols[None, :]
        mask = (rows[:, None] < N) & (start + cols[None, :] < V)
        o = tl.load(O + offsets, mask, 0).to(tl.float32)
        do = tl.load(DO + offsets, mask, 0).to(tl.float32)
        acc += o * do
    tl.store(Delta + rows, tl.sum(acc, 1), rows < N)


@contiguous
def nvidia_attn_bwd_preprocess(o, do):
    delta = torch.empty(o.shape[:-1], device=o.device, dtype=torch.float32)
    nvidia_attn_bwd_preprocess_kernel[lambda m: (triton.cdiv(delta.numel(), m["BN"]),)](
        o, do, delta, delta.numel(), o.shape[-1], min(256, triton.next_power_of_2(o.shape[-1])), enable_fp_fusion=False
    )
    return delta


parallel_attn_bwd_preprocess = nvidia_attn_bwd_preprocess
nvidia_mean_pooling = mean_pooling


@contiguous
def fused_nsa_gate_combine_backward_with_delta(
    do, o_slc, g_slc=None, o_cmp=None, g_cmp=None, o_swa=None, g_swa=None, *, rounded_delta=False
):
    """Return branch gradients, gate gradients and algebraic FP32 deltas.

    The deltas use g * sum(o.float() * do.float()), before the branch
    gradient is rounded to its storage dtype. Set rounded_delta=True to
    compute delta of the rounded branch gradient in the same memory pass.
    These deltas can be supplied to the low-level attention backward APIs.
    This explicit helper has no tensor cache or autograd side effects.
    """
    outputs = (o_slc, o_cmp, o_swa)
    gates = (g_slc, g_cmp, g_swa)
    grads = tuple(torch.empty_like(o) if o is not None else None for o in outputs)
    dgs = tuple(torch.empty_like(g) if g is not None and o is not None else None for o, g in zip(outputs, gates))
    deltas = tuple(
        torch.empty(o.shape[:-1], dtype=torch.float32, device=o.device) if o is not None else None for o in outputs
    )
    dummy = o_slc
    fused_nsa_gate_combine_bwd_kernel[lambda m: (triton.cdiv(o_slc.numel() // o_slc.shape[-1], m["BN"]),)](
        do,
        o_slc,
        g_slc if g_slc is not None else dummy,
        o_cmp if o_cmp is not None else dummy,
        g_cmp if g_cmp is not None else dummy,
        o_swa if o_swa is not None else dummy,
        g_swa if g_swa is not None else dummy,
        grads[0],
        dgs[0] if dgs[0] is not None else dummy,
        grads[1] if grads[1] is not None else dummy,
        dgs[1] if dgs[1] is not None else dummy,
        grads[2] if grads[2] is not None else dummy,
        dgs[2] if dgs[2] is not None else dummy,
        o_slc.numel() // o_slc.shape[-1],
        o_slc.shape[-1],
        BV=max(16, triton.next_power_of_2(o_slc.shape[-1])),
        HAS_G_SLC=g_slc is not None,
        HAS_CMP=o_cmp is not None,
        HAS_SWA=o_swa is not None,
        NEED_DG_SLC=dgs[0] is not None,
        NEED_DG_CMP=dgs[1] is not None,
        NEED_DG_SWA=dgs[2] is not None,
        DELTA_SLC=deltas[0],
        DELTA_CMP=deltas[1],
        DELTA_SWA=deltas[2],
        FUSE_DELTA=True,
        ROUND_DELTA=rounded_delta,
        enable_fp_fusion=False,
    )
    return grads, dgs, deltas


@triton.jit(do_not_specialize=["T"])
def _fused_kv_pool_kernel(
    K,
    V,
    OK,
    OV,
    CU,
    CI,
    T,
    H: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BH: tl.constexpr,
    VARLEN: tl.constexpr,
    BACKWARD: tl.constexpr,
    ACCUM: tl.constexpr = False,
):
    pid = tl.program_id(2)
    ix, it = tl.program_id(0), tl.program_id(1)
    if pid < BH:
        if ix < tl.cdiv(DK, BK):
            if BACKWARD:
                _mean_pooling_bwd_tile(OK, K, CU, CI, T, H, DK, BT, BK, VARLEN, ix, it, pid, ACCUM)
            else:
                _mean_pooling_fwd_tile(K, OK, CU, CI, T, H, DK, BT, BK, VARLEN, ix, it, pid)
    else:
        if ix < tl.cdiv(DV, BV):
            if BACKWARD:
                _mean_pooling_bwd_tile(OV, V, CU, CI, T, H, DV, BT, BV, VARLEN, ix, it, pid - BH, ACCUM)
            else:
                _mean_pooling_fwd_tile(V, OV, CU, CI, T, H, DV, BT, BV, VARLEN, ix, it, pid - BH)


def _pooling_output(grad, out, shape, accum):
    if accum and out is None:
        raise ValueError("accum=True requires an output buffer")
    if out is None:
        return grad.new_empty(shape)
    # Selected split-V gradients accumulate in FP32 even when pooled gradients
    # have the input dtype. The kernel converts through FP32 before storing.
    if (
        out.shape != shape
        or out.device != grad.device
        or not out.is_contiguous()
        or out.dtype not in (grad.dtype, torch.float32)
    ):
        raise ValueError("Output buffer must be contiguous, match shape/device, and use the gradient dtype or FP32")
    return out


def _kv_pool_geometry(b, t, h, dk, dv, chunk_size, cu_seqlens, chunk_indices):
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = nvidia_prepare_chunk_indices(cu_seqlens, chunk_size)
    nt = len(chunk_indices) if chunk_indices is not None else triton.cdiv(t, chunk_size)
    bk, bv = min(256, triton.next_power_of_2(dk)), min(256, triton.next_power_of_2(dv))
    grid = (max(triton.cdiv(dk, bk), triton.cdiv(dv, bv)), nt, 2 * b * h)
    return chunk_indices, nt, bk, bv, grid


@contiguous
def nvidia_mean_pooling_kv_fwd(k, v, chunk_size, cu_seqlens=None, chunk_indices=None):
    if k.shape[:3] != v.shape[:3]:
        raise ValueError("K and V must have identical batch, sequence and head dimensions")
    b, t, h, dk = k.shape
    dv = v.shape[-1]
    ci, nt, bk, bv, grid = _kv_pool_geometry(b, t, h, dk, dv, chunk_size, cu_seqlens, chunk_indices)
    ok, ov = k.new_empty(b, nt, h, dk), v.new_empty(b, nt, h, dv)
    _fused_kv_pool_kernel[grid](
        k,
        v,
        ok,
        ov,
        cu_seqlens,
        ci,
        t,
        h,
        dk,
        dv,
        chunk_size,
        bk,
        bv,
        b * h,
        ci is not None,
        False,
        num_warps=1,
        **maxnreg_kwargs,
    )
    return ok, ov


def nvidia_mean_pooling_kv_bwd(
    dok,
    dov,
    batch_size,
    seq_len,
    chunk_size,
    cu_seqlens=None,
    chunk_indices=None,
    *,
    out_dxk: torch.Tensor | None = None,
    out_dxv: torch.Tensor | None = None,
    accum: bool = False,
):
    """Expand K/V gradients in one launch; accum requires both output buffers."""
    if dok.shape[:3] != dov.shape[:3]:
        raise ValueError("K and V gradients must have matching batch, chunk and head dimensions")
    b, t, h, dk, dv = batch_size, seq_len, dok.shape[-2], dok.shape[-1], dov.shape[-1]
    ci, nt, bk, bv, grid = _kv_pool_geometry(b, t, h, dk, dv, chunk_size, cu_seqlens, chunk_indices)
    dok, dov = dok.contiguous(), dov.contiguous()
    dxk = _pooling_output(dok, out_dxk, (b, t, h, dk), accum)
    dxv = _pooling_output(dov, out_dxv, (b, t, h, dv), accum)
    _fused_kv_pool_kernel[grid](
        dxk,
        dxv,
        dok,
        dov,
        cu_seqlens,
        ci,
        t,
        h,
        dk,
        dv,
        chunk_size,
        bk,
        bv,
        b * h,
        ci is not None,
        True,
        accum,
        num_warps=1,
        **maxnreg_kwargs,
    )
    return dxk, dxv


class FusedKVMeanPoolingFunction(torch.autograd.Function):
    @staticmethod
    @contiguous
    def forward(ctx, k, v, chunk_size, cu_seqlens):
        ci = nvidia_prepare_chunk_indices(cu_seqlens, chunk_size) if cu_seqlens is not None else None
        ctx.meta = (k.shape[0], k.shape[1], chunk_size)
        ctx.save_for_backward(cu_seqlens, ci)
        ctx.set_materialize_grads(False)
        return nvidia_mean_pooling_kv_fwd(k, v, chunk_size, cu_seqlens, ci)

    @staticmethod
    @contiguous
    def backward(ctx, dok, dov):
        b, t, bt = ctx.meta
        cu, ci = ctx.saved_tensors
        if dok is None or dov is None:
            dxk = mean_pooling_bwd(dok, b, t, bt, cu, ci) if dok is not None else None
            dxv = mean_pooling_bwd(dov, b, t, bt, cu, ci) if dov is not None else None
        else:
            dxk, dxv = nvidia_mean_pooling_kv_bwd(dok, dov, b, t, bt, cu, ci)
        return dxk, dxv, None, None


def nvidia_mean_pooling_kv(k, v, chunk_size, cu_seqlens=None):
    """Pool K and V with one launch in each direction, including packed varlen."""
    return FusedKVMeanPoolingFunction.apply(k, v, chunk_size, cu_seqlens)
