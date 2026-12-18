# Copyright 2026 FlagOS Contributors

# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

# ruff: noqa: E501


"""Native Triton recomputation of the chunkwise W and U matrices."""

import os

import torch
import triton
import triton.language as tl

from flag_attn.FLA.compat import libentry, libtuner
from flag_attn.FLA.index import prepare_chunk_indices

HAS_TRITON_RECOMPUTE_W_U = True


def _use_tle_recompute_w_u(cu_seqlens: torch.Tensor | None) -> bool:
    value = os.environ.get("FLAG_ATTN_CHUNK_GDR_RECOMPUTE_TLE", "1").lower()
    return (
        HAS_TRITON_RECOMPUTE_W_U
        and cu_seqlens is None
        and value not in {"0", "false", "off", "no"}
    )


@libentry()
@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@libtuner(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8]
        for num_stages in [2, 3, 4]
    ],
    key=["H", "K", "V", "BT", "BK", "BV", "IS_VARLEN"],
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
    p_beta = tl.make_block_ptr(
        beta + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
    )
    p_g = tl.make_block_ptr(g + (bos * H + i_h), (T,), (H,), (i_t * BT,), (BT,), (0,))
    p_A = tl.make_block_ptr(
        A + (bos * H + i_h) * BT,
        (T, BT),
        (H * BT, 1),
        (i_t * BT, 0),
        (BT, BT),
        (1, 0),
    )
    b_beta = tl.load(p_beta, boundary_check=(0,), padding_option="zero")
    b_A = tl.load(p_A, boundary_check=(0, 1), padding_option="zero")
    b_g = tl.exp(tl.load(p_g, boundary_check=(0,), padding_option="zero").to(tl.float32))

    for i_v in range(tl.cdiv(V, BV)):
        p_v = tl.make_block_ptr(
            v + (bos * H + i_h) * V,
            (T, V),
            (H * V, 1),
            (i_t * BT, i_v * BV),
            (BT, BV),
            (1, 0),
        )
        p_u = tl.make_block_ptr(
            u + (bos * H + i_h) * V,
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
            k + (bos * Hg + i_h // (H // Hg)) * K,
            (T, K),
            (Hg * K, 1),
            (i_t * BT, i_k * BK),
            (BT, BK),
            (1, 0),
        )
        p_w = tl.make_block_ptr(
            w + (bos * H + i_h) * K,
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


if HAS_TRITON_RECOMPUTE_W_U:

    @libentry()
    @libtuner(
        configs=[
            triton.Config({}, num_warps=num_warps, num_stages=num_stages)
            for num_warps in [2, 4]
            for num_stages in [2, 3]
        ],
        key=["H", "K", "V", "BT", "BK", "BV", "PIPE_STAGES"],
    )
    @triton.jit(do_not_specialize=["T"])
    def recompute_w_u_fwd_tle_kernel(
        k,
        v,
        beta,
        w,
        u,
        A,
        g,
        T,
        H: tl.constexpr,
        Hg: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        PIPE_STAGES: tl.constexpr,
    ):
        i_t, i_bh = tl.program_id(0), tl.program_id(1)
        i_b, i_h = i_bh // H, i_bh % H
        bos = i_b * T

        p_beta = tl.make_block_ptr(
            beta + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
        )
        p_g = tl.make_block_ptr(g + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,))
        p_A = tl.make_block_ptr(
            A + (bos * H + i_h) * BT,
            (T, BT),
            (H * BT, 1),
            (i_t * BT, 0),
            (BT, BT),
            (1, 0),
        )
        b_beta = tl.load(p_beta, boundary_check=(0,), padding_option="zero")
        b_A = tl.load(p_A, boundary_check=(0, 1), padding_option="zero")
        b_g = tl.exp(tl.load(p_g, boundary_check=(0,), padding_option="zero").to(tl.float32))

        for i_v in tl.range(0, tl.cdiv(V, BV), 1, num_stages=PIPE_STAGES):
            p_v = tl.make_block_ptr(
                v + (bos * H + i_h) * V,
                (T, V),
                (H * V, 1),
                (i_t * BT, i_v * BV),
                (BT, BV),
                (1, 0),
            )
            p_u = tl.make_block_ptr(
                u + (bos * H + i_h) * V,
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

        for i_k in tl.range(0, tl.cdiv(K, BK), 1, num_stages=PIPE_STAGES):
            p_k = tl.make_block_ptr(
                k + (bos * Hg + i_h // (H // Hg)) * K,
                (T, K),
                (Hg * K, 1),
                (i_t * BT, i_k * BK),
                (BT, BK),
                (1, 0),
            )
            p_w = tl.make_block_ptr(
                w + (bos * H + i_h) * K,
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

    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    BK = 64
    BV = block_v or 64
    u = torch.empty_like(v)
    w = k.new_empty(B, T, H, K)
    if _use_tle_recompute_w_u(cu_seqlens):
        recompute_w_u_fwd_tle_kernel[(NT, B * H)](
            k=k,
            v=v,
            beta=beta,
            w=w,
            u=u,
            A=A,
            g=g_cumsum,
            T=T,
            H=H,
            Hg=Hg,
            K=K,
            V=V,
            BT=BT,
            BK=BK,
            BV=BV,
            PIPE_STAGES=pipe_stages,
        )
        return w, u

    # Packed chunk indices already select the sequence, so the head grid has size H.
    NH = H if cu_seqlens is not None else B * H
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
    )
    return w, u


# C550 dense prefill: Copyright 2026 FlagOS Contributors (Apache-2.0).
@triton.jit
def _prepare_wu(
    k, v, beta, g, A, w, u, T: tl.constexpr, H: tl.constexpr,
    Hg: tl.constexpr, D: tl.constexpr, BT: tl.constexpr,
    BD: tl.constexpr, HEAD_MAJOR: tl.constexpr, WIDE: tl.constexpr,
):
    # Schedule neighboring feature tiles of a chunk together so they can reuse its inverse.
    program = tl.program_id(0)
    tiles: tl.constexpr = D // BD
    chunk_head, tile = program // tiles, program % tiles
    chunk, head = chunk_head // H, chunk_head % H
    if WIDE:
        batch = tl.program_id(1).to(tl.int64)
    else:
        batch = tl.program_id(1)
    feature = tile * BD + tl.arange(0, BD)
    time = chunk * BT + tl.arange(0, BT)
    token = batch * T + time
    row = token * H + head
    key_row = token * Hg + head // (H // Hg)
    if HEAD_MAJOR:
        dst = (batch * H + head) * T + time
    else:
        dst = row

    inverse = tl.load(A + row[:, None] * BT + tl.arange(0, BT)[None, :])
    weight = tl.load(beta + row)
    value = tl.load(v + row[:, None] * D + feature[None, :])
    value_rhs = (value * weight[:, None]).to(value.dtype)
    # Put the contiguous feature axis on the left of the C550 matrix instruction.
    values = tl.trans(tl.dot(tl.trans(value_rhs), tl.trans(inverse)))
    tl.store(u + dst[:, None] * D + feature[None, :], values)

    key = tl.load(k + key_row[:, None] * D + feature[None, :])
    decay = tl.exp(tl.load(g + row).to(tl.float32))
    key_rhs = (key * weight[:, None] * decay[:, None]).to(key.dtype)
    weights = tl.trans(tl.dot(tl.trans(key_rhs), tl.trans(inverse)))
    tl.store(w + dst[:, None] * D + feature[None, :], weights)


def _tiled_wu(k, v, beta, gate, inverse, head_major):
    batch, length, key_heads, dim = k.shape
    heads = v.shape[2]
    chunk_size = inverse.shape[-1]
    chunks = length // chunk_size
    scratch_shape = (batch, heads, length, dim) if head_major else v.shape
    w = k.new_empty(scratch_shape)
    u = v.new_empty(scratch_shape)

    width = min(dim, 128)
    _prepare_wu[(chunks * heads * (dim // width), batch)](
        k, v, beta, gate, inverse, w, u, length, heads, key_heads, dim,
        chunk_size, BD=width, HEAD_MAJOR=head_major,
        WIDE=max(v.numel(), inverse.numel()) >= 2**31, num_warps=4, num_stages=1,
    )
    return w, u
