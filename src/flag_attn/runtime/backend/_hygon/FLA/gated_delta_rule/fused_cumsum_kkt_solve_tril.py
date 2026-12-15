# Copyright 2026 FlagOS Contributors
# Modified for the Hygon backend.

# Copyright (c) 2025 FlagGems. All rights reserved.
# Gate prefix, KKT, triangular solve, and aligned Hygon WY fusion.
# License: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn import runtime
from flag_attn.FLA.gated_delta_rule.fused_cumsum_kkt_solve_tril import (
    chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril as generic_fused_solve,
)
from flag_attn.FLA.compat import libentry, libtuner
from flag_attn.FLA.index import prepare_chunk_indices
from triton.language import exp


@triton.jit
def _hcat(a, b):
    return tl.reshape(tl.permute(tl.join(a, b), (0, 2, 1)), (a.shape[0], a.shape[1] * 2))


@triton.jit
def _inverse64(b_A, DOT_PRECISION: tl.constexpr):
    top_rows, bottom_rows = tl.split(tl.permute(tl.reshape(b_A, (2, 32, 64)), (1, 2, 0)))
    a, _ = tl.split(tl.permute(tl.reshape(top_rows, (32, 2, 32)), (0, 2, 1)))
    cross, d = tl.split(tl.permute(tl.reshape(bottom_rows, (32, 2, 32)), (0, 2, 1)))
    blocks = tl.permute(tl.join(a, d), (2, 0, 1))
    first, last = tl.split(tl.permute(tl.reshape(blocks, (2, 2, 16, 32)), (0, 2, 3, 1)))
    first_diag, _ = tl.split(tl.permute(tl.reshape(first, (2, 16, 2, 16)), (0, 1, 3, 2)))
    off_diag, last_diag = tl.split(tl.permute(tl.reshape(last, (2, 16, 2, 16)), (0, 1, 3, 2)))
    diagonal = tl.reshape(tl.permute(tl.join(first_diag, last_diag), (0, 3, 1, 2)), (4, 16, 16))
    a21, a43 = tl.split(tl.permute(off_diag, (1, 2, 0)))
    o_i = tl.arange(0, 16)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    power = -tl.where(m_A[None, :, :], diagonal, 0)
    inverse = power + m_I[None, :, :]
    for _ in tl.static_range(3):
        power = tl.dot(power, power, input_precision=DOT_PRECISION)
        inverse = inverse + tl.dot(inverse, power, input_precision=DOT_PRECISION)
    (even, odd) = tl.split(tl.permute(tl.reshape(inverse, (2, 2, 16, 16)), (2, 3, 0, 1)))
    (b_Ai_11, b_Ai_33) = tl.split(even)
    (b_Ai_22, b_Ai_44) = tl.split(odd)
    i21 = -tl.dot(tl.dot(b_Ai_22, a21, input_precision=DOT_PRECISION), b_Ai_11, input_precision=DOT_PRECISION)
    i43 = -tl.dot(tl.dot(b_Ai_44, a43, input_precision=DOT_PRECISION), b_Ai_33, input_precision=DOT_PRECISION)
    zero = tl.full((16, 16), 0., tl.float32)
    top = tl.trans(_hcat(tl.trans(_hcat(b_Ai_11, zero)), tl.trans(_hcat(i21, b_Ai_22))))
    bottom = tl.trans(_hcat(tl.trans(_hcat(b_Ai_33, zero)), tl.trans(_hcat(i43, b_Ai_44))))
    # The lower-left inverse block is -D^-1 C A^-1.
    off = -tl.dot(bottom, tl.dot(cross, top, input_precision=DOT_PRECISION), input_precision=DOT_PRECISION)
    upper = _hcat(top, tl.full((32, 32), 0., tl.float32))
    lower = _hcat(off, bottom)
    return tl.trans(_hcat(tl.trans(upper), tl.trans(lower)))


@libentry()
@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "USE_G": lambda args: args.get("USE_G", True),
    }
)
@libtuner(
    configs=runtime.get_tuned_config("chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril_kernel")
    or [triton.Config({"BK": 32}, num_warps=1, num_stages=1)],
    key=["H", "K", "BT", "IS_VARLEN"],
)
@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril_kernel(
    g_in,
    g_out,
    k,
    beta,
    A_inv,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_G: tl.constexpr,
    USE_TMA: tl.constexpr,  # Compatibility slot; portable kernels always use block pointers.
    DOT_PRECISION: tl.constexpr,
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

    p_g_in = tl.make_block_ptr(g_in + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,))
    p_g_out = tl.make_block_ptr(g_out + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,))
    b_g = tl.load(p_g_in, boundary_check=(0,)).to(tl.float32)
    b_g = tl.cumsum(b_g, axis=0)
    tl.store(p_g_out, b_g.to(p_g_out.dtype.element_ty), boundary_check=(0,))

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    p_beta = tl.make_block_ptr(beta + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,))
    b_beta = tl.load(p_beta, boundary_check=(0,))
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(
            k + (bos * Hg + i_h // (H // Hg)) * K,
            (T, K),
            (Hg * K, 1),
            (i_t * BT, i_k * BK),
            (BT, BK),
            (1, 0),
        )
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_kb = b_k * b_beta[:, None]
        b_A += tl.dot(b_kb.to(b_k.dtype), tl.trans(b_k))
    if USE_G:
        b_g_diff = b_g[:, None] - b_g[None, :]
        b_A = b_A * exp(b_g_diff)
    m_A_kkt = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A_kkt, b_A, 0)
    inverse_tile = _inverse64(b_A, DOT_PRECISION)
    if HEAD_MAJOR_A:
        A_inv_base = A_inv + i_bh.to(tl.int64) * T * BT
        inverse_row_stride = BT
    else:
        A_inv_base = A_inv + (bos * H + i_h) * BT
        inverse_row_stride = H * BT
    p_inverse = tl.make_block_ptr(
        A_inv_base, (T, BT), (inverse_row_stride, 1),
        (i_t * BT, 0), (BT, BT), (1, 0),
    )
    tl.store(
        p_inverse,
        inverse_tile.to(p_inverse.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )


def chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril(
    g: torch.Tensor,
    k: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    output_dtype: torch.dtype | None = None,
    *,
    use_g_in_kkt: bool = True,
    output_gated_from_ungated: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused kernel: cumsum(g) + KKT(L) + solve_tril(L -> inv). Returns (g_out, A_inv).
    WY recomputation uses a separate kernel."""
    B, T, Hg, K = k.shape
    H = beta.shape[-1]
    if (
        cu_seqlens is not None
        or chunk_size != 64
        or T < 1024
        or T % chunk_size
        or H != Hg
        or K not in (64, 128, 256)
        or k.dtype not in (torch.float16, torch.bfloat16)
        or output_dtype not in (None, k.dtype)
        or not use_g_in_kkt
        or output_gated_from_ungated
    ):
        return generic_fused_solve(
            g, k, beta, cu_seqlens, chunk_size, output_dtype,
            use_g_in_kkt=use_g_in_kkt,
            output_gated_from_ungated=output_gated_from_ungated,
        )
    BT = chunk_size
    output_dtype = output_dtype or k.dtype
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    g_out = torch.empty_like(g)
    head_major_a = K in (128,) and B * H * NT >= 2048
    if head_major_a:
        A_inv = torch.empty(B, H, T, BT, device=g.device, dtype=output_dtype).transpose(1, 2)
    else:
        A_inv = torch.empty(B, T, H, BT, device=g.device, dtype=output_dtype)

    def grid(meta):
        # Varlen kernels derive the sequence from chunk_indices. The batch id
        # from i_bh is unused there, so H programs are sufficient for B > 1 too.
        return (NT, H if cu_seqlens is not None else B * H)

    chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril_kernel[grid](
        g_in=g,
        g_out=g_out,
        k=k,
        beta=beta,
        A_inv=A_inv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        BT=BT,
        IS_VARLEN=cu_seqlens is not None,
        USE_G=use_g_in_kkt,
        USE_TMA=False,
        DOT_PRECISION="ieee",
        HEAD_MAJOR_A=head_major_a,
    )
    return g_out, A_inv


@libentry()
@triton.jit(do_not_specialize=['T'])
def _fused_prepare_kernel(g_in, g_out, k, beta, v, w, u, T, H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, DOT_PRECISION: tl.constexpr):
    (i_t, i_bh) = (tl.program_id(0), tl.program_id(1))
    (i_b, i_h) = (i_bh // H, i_bh % H)
    (bos, eos) = (i_b * T, i_b * T + T)
    p_g_in = tl.make_block_ptr(g_in + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,))
    p_g_out = tl.make_block_ptr(g_out + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,))
    b_g = tl.load(p_g_in, boundary_check=(0,)).to(tl.float32)
    b_g = tl.cumsum(b_g, axis=0)
    tl.store(p_g_out, b_g.to(p_g_out.dtype.element_ty), boundary_check=(0,))
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    p_beta = tl.make_block_ptr(beta + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,))
    b_beta = tl.load(p_beta, boundary_check=(0,))
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(k + (bos * Hg + i_h // (H // Hg)) * K, (T, K), (Hg * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_kb = b_k * b_beta[:, None]
        b_A += tl.dot(b_kb.to(b_k.dtype), tl.trans(b_k))
    b_g_diff = b_g[:, None] - b_g[None, :]
    b_A = b_A * exp(b_g_diff)
    m_A_kkt = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A_kkt, b_A, 0)
    inv = _inverse64(b_A, DOT_PRECISION).to(k.dtype.element_ty)
    tokens = i_t * BT + tl.arange(0, BT)
    channels = tl.arange(0, K)
    key = tl.load(k + ((bos + tokens[:, None]) * H + i_h) * K + channels[None, :])
    value = tl.load(v + ((bos + tokens[:, None]) * H + i_h) * K + channels[None, :])
    rounded_gate = b_g.to(g_out.dtype.element_ty).to(tl.float32)
    wk = (key * b_beta[:, None] * tl.exp(rounded_gate)[:, None]).to(key.dtype)
    vu = (value * b_beta[:, None]).to(value.dtype)
    w_tile = tl.dot(inv, wk)
    u_tile = tl.dot(inv, vu)
    offsets = ((bos + tokens[:, None]) * H + i_h) * K + channels[None, :]
    tl.store(w + offsets, w_tile)
    tl.store(u + offsets, u_tile)

def chunk_gated_delta_rule_fused_prepare(
    g: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K = k.shape
    g_out = torch.empty_like(g)
    w = torch.empty_like(k)
    u = torch.empty_like(v)
    _fused_prepare_kernel[(T // 64, B * H)](
        g_in=g, g_out=g_out, k=k, beta=beta, v=v, w=w, u=u,
        T=T, H=H, Hg=H, K=K, BT=64, BK=32, DOT_PRECISION="ieee",
        num_warps=2, num_stages=1,
    )
    return g_out, w, u
