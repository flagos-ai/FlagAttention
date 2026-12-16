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


@libentry()
@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@libtuner(
    configs=runtime.get_tuned_config("recompute_w_u_fwd_kernel") or [triton.Config({}, num_warps=4, num_stages=1)],
    key=["H", "Hg", "K", "V", "BT", "BK", "BV", "IS_VARLEN", "HEAD_MAJOR_A"],
)
@triton.jit(do_not_specialize=["T"])
def recompute_w_u_fwd_kernel(
    k,
    v,
    beta,
    w,
    u,
    A,
    g,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_MAJOR_A: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T
    row = bos.to(tl.int64) * H + i_h
    p_beta = tl.make_block_ptr(beta + row, (T,), (H,), (i_t * BT,), (BT,), (0,))
    p_g = tl.make_block_ptr(g + row, (T,), (H,), (i_t * BT,), (BT,), (0,))
    if HEAD_MAJOR_A:
        a_base = A + i_bh.to(tl.int64) * T * BT
        a_row_stride = BT
    else:
        a_base = A + row * BT
        a_row_stride = H * BT
    p_A = tl.make_block_ptr(
        a_base,
        (T, BT),
        (a_row_stride, 1),
        (i_t * BT, 0),
        (BT, BT),
        (1, 0),
    )
    b_beta = tl.load(p_beta, boundary_check=(0,), padding_option="zero")
    b_A = tl.load(p_A, boundary_check=(0, 1), padding_option="zero")
    b_g = tl.exp(tl.load(p_g, boundary_check=(0,), padding_option="zero").to(tl.float32))

    for i_v in range(tl.cdiv(V, BV)):
        p_v = tl.make_block_ptr(
            v + row * V,
            (T, V),
            (H * V, 1),
            (i_t * BT, i_v * BV),
            (BT, BV),
            (1, 0),
        )
        p_u = tl.make_block_ptr(
            u + row * V,
            (T, V),
            (H * V, 1),
            (i_t * BT, i_v * BV),
            (BT, BV),
            (1, 0),
        )
        b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero")
        b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb, allow_tf32=False)
        tl.store(p_u, b_u.to(p_u.dtype.element_ty), boundary_check=(0, 1))

    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(
            k + (bos.to(tl.int64) * Hg + i_h // (H // Hg)) * K,
            (T, K),
            (Hg * K, 1),
            (i_t * BT, i_k * BK),
            (BT, BK),
            (1, 0),
        )
        p_w = tl.make_block_ptr(
            w + row * K,
            (T, K),
            (H * K, 1),
            (i_t * BT, i_k * BK),
            (BT, BK),
            (1, 0),
        )
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_kb = (b_k * b_beta[:, None] * b_g[:, None]).to(b_k.dtype)
        b_w = tl.dot(b_A, b_kb)
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), boundary_check=(0, 1))


def recompute_w_u_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g_cumsum: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    block_v: int | None = None,
    pipe_stages: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, Hg, K, V = *k.shape, v.shape[-1]
    H = v.shape[-2]
    BT = A.shape[-1]

    if Hg == 0 or H == 0 or H % Hg:
        raise ValueError("Expected positive head counts with H divisible by Hg")
    if v.shape[:2] != (B, T) or A.shape != (B, T, H, BT):
        raise ValueError("Incompatible K, V and inverse shapes")

    # The solver can return a [B, H, T, BT] allocation viewed as [B, T, H, BT].
    head_major_a = cu_seqlens is None and A.stride() == (H * T * BT, BT, T * BT, 1)
    if not head_major_a and not A.is_contiguous():
        A = A.contiguous()

    if cu_seqlens is None:
        chunk_indices = None
        NT, NH = triton.cdiv(T, BT), B * H
    else:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        NT, NH = len(chunk_indices), H

    BK, BV = 64, block_v or 64
    if (
        cu_seqlens is None
        and BT == 64
        and K == V and K in (128, 256)
        and k.dtype == v.dtype and k.dtype in (torch.float16, torch.bfloat16)
        and (T >= 2048 or (T >= BT and T % BT == 0 and H == Hg))
    ):
        BK = BV = 128
    if max(NT, NH) > 0x7FFFFFFF:
        raise ValueError("WY grid exceeds the Hygon launch limit")

    u = torch.empty_like(v)
    w = k.new_empty(B, T, H, K)
    recompute_w_u_fwd_kernel[(NT, NH)](
        k=k,
        v=v,
        beta=beta,
        w=w,
        u=u,
        A=A,
        g=g_cumsum,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        HEAD_MAJOR_A=head_major_a,
    )
    return w, u
