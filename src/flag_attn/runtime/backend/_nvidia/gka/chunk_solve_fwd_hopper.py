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

"""NVIDIA Hopper FlagTree TLE and portable NVIDIA fused Chebyshev solvers for GKA."""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl

import flag_attn.runtime as runtime
from flag_attn.FLA.index import prepare_chunk_indices
from flag_attn.FLA.utils import exp2
from flag_attn.utils import has_triton_tle


@lru_cache(maxsize=1)
def has_hopper_gka_tle() -> bool:
    """Return True if FlagTree TLE WGMMA primitives and SMEM IR bindings are available."""
    if not has_triton_tle(
        3,
        6,
        0,
        required_api=("gpu.alloc", "gpu.local_ptr", "gpu.wgmma", "gpu.wgmma_wait"),
    ):
        return False
    try:
        from triton._C.libtriton import ir

        return hasattr(ir.builder, "make_swizzled_shared_encoding_attr")
    except Exception:
        return False


def can_use_hopper_tle(q: torch.Tensor, chunk_size: int) -> bool:
    """Check whether inputs can dispatch to the Hopper TLE WGMMA solver."""
    if q.device.type != "cuda" or chunk_size != 64:
        return False
    if q.dtype not in (torch.bfloat16, torch.float16):
        return False
    if q.shape[-1] > 128:
        return False
    if torch.cuda.get_device_capability(q.device)[0] != 9:
        return False
    return has_hopper_gka_tle()


if has_hopper_gka_tle():
    import triton.experimental.tle.language as tle

    @triton.heuristics(
        {
            "USE_GK": lambda args: args["gk"] is not None,
            "USE_ALPHA": lambda args: args["alpha"] is not None,
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.jit(do_not_specialize=["T"])
    def tle_chunk_gka_solve_fwd_kernel(
        q,
        k,
        h,
        gk,
        alpha,
        x_out,
        q_mix_out,
        fro,
        cu_seqlens,
        chunk_indices,
        ridge_ratio,
        T,
        H: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        NUM_ITER: tl.constexpr,
        LOAD_FRO: tl.constexpr,
        STORE_X: tl.constexpr,
        STORE_Q_MIX: tl.constexpr,
        STORE_FRO: tl.constexpr,
        Q_IN_SMEM: tl.constexpr,
        M_IN_SMEM: tl.constexpr,
        USE_WGMMA_FRO: tl.constexpr,
        USE_GK: tl.constexpr,
        USE_ALPHA: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_t = tl.program_id(0).to(tl.int64)
        i_bh = tl.program_id(1).to(tl.int64)
        i_b, i_h = i_bh // H, i_bh % H
        if IS_VARLEN:
            i_tg = i_t
            i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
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
        h += (i_tg * H + i_h) * (K * K)

        o_t = i_t * BT + tl.arange(0, BT)
        o_k = tl.arange(0, BK)
        m_t = o_t < T
        m_k = o_k < K
        m_tk = m_t[:, None] & m_k[None, :]
        m_kk = m_k[:, None] & m_k[None, :]

        b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
        b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
        b_h = tl.load(h + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0)

        # Stage H and K once into Hopper SMEM for WGMMA reuse across all Chebyshev steps.
        h_smem = tle.gpu.alloc([1, BK, BK], dtype=h.dtype.element_ty, layout=None, scope=tle.gpu.smem)
        k_smem = tle.gpu.alloc([1, BT, BK], dtype=k.dtype.element_ty, layout=None, scope=tle.gpu.smem)
        x_smem = tle.gpu.alloc([1, BT, BK], dtype=q.dtype.element_ty, layout=None, scope=tle.gpu.smem)
        s_smem = tle.gpu.alloc([1, BT, BT], dtype=q.dtype.element_ty, layout=None, scope=tle.gpu.smem)
        if M_IN_SMEM or (not LOAD_FRO and USE_WGMMA_FRO):
            m_smem = tle.gpu.alloc([1, BT, BT], dtype=q.dtype.element_ty, layout=None, scope=tle.gpu.smem)
        if Q_IN_SMEM:
            q_smem = tle.gpu.alloc([1, BT, BK], dtype=q.dtype.element_ty, layout=None, scope=tle.gpu.smem)
            tl.store(tle.gpu.local_ptr(q_smem.slot(0)), b_q)

        tl.store(tle.gpu.local_ptr(h_smem.slot(0)), b_h)
        tl.store(tle.gpu.local_ptr(k_smem.slot(0)), b_k)
        tl.debug_barrier()

        if not LOAD_FRO:
            b_kk = tle.gpu.wgmma(k_smem.slot(0), k_smem.slot(0), out_dtype=tl.float32, trans_b=True)
            b_kh = tle.gpu.wgmma(k_smem.slot(0), h_smem.slot(0), out_dtype=tl.float32)

        m_s = (o_t[:, None] >= o_t[None, :]) & m_t[:, None] & m_t[None, :]
        if USE_GK:
            b_gk = tl.load(gk + (bos * H + i_h) + o_t * H, mask=m_t, other=0.0).to(tl.float32)
            b_m = tl.where(m_s, exp2(b_gk[:, None] - b_gk[None, :]), 0.0).to(b_q.dtype)
            b_gh = exp2(b_gk)
        else:
            b_m = m_s.to(b_q.dtype)
            b_gh = tl.full([BT], 1.0, dtype=tl.float32)

        if M_IN_SMEM or (not LOAD_FRO and USE_WGMMA_FRO):
            tl.store(tle.gpu.local_ptr(m_smem.slot(0)), b_m)

        if LOAD_FRO:
            b_fro = tl.load(fro + (bos * H + i_h) + o_t * H, mask=m_t, other=1.0).to(tl.float32)
            if M_IN_SMEM:
                tl.debug_barrier()
        else:
            h_fro_sq = tl.sum(b_h.to(tl.float32) * b_h.to(tl.float32))
            b_kk = tle.gpu.wgmma_wait(1, b_kk)
            b_kh = tle.gpu.wgmma_wait(0, b_kh)
            b_khk = tl.sum(b_k * b_kh, axis=1)
            if USE_WGMMA_FRO:
                tl.store(tle.gpu.local_ptr(s_smem.slot(0)), (b_kk * b_kk).to(q.dtype.element_ty))
                tl.debug_barrier()
                b_mkk = tle.gpu.wgmma(m_smem.slot(0), s_smem.slot(0), out_dtype=tl.float32)
                b_mkk = tle.gpu.wgmma_wait(0, b_mkk)
                b_fro = tl.sum(b_mkk * b_m, axis=1)
            else:
                b_fro = tl.sum(tl.dot(b_m.to(tl.float32), b_kk * b_kk) * b_m, axis=1)
                if M_IN_SMEM:
                    tl.debug_barrier()
            b_fro += b_gh * (b_gh * h_fro_sq)
            b_fro = tl.sqrt(b_fro + 2.0 * b_gh * tl.sum(b_m * b_khk[None, :], axis=1))
            b_fro = tl.where(m_t, b_fro, 1.0)

        # Scalar Chebyshev invariants (b_fro cancels out of rho and omega).
        inv_denom = 1.0 / (2.0 * ridge_ratio + 1.0)
        rho_sq = (0.5 * inv_denom) * (0.5 * inv_denom)
        one_minus_clamb = 1.0 - 2.0 * ridge_ratio * inv_denom
        b_step = (2.0 * inv_denom / b_fro)[:, None]
        b_gh_col = b_gh[:, None]

        b_x_prev = tl.zeros([BT, BK], dtype=tl.float32)
        b_x = b_step * b_q.to(tl.float32)
        w = 2.0

        for _ in tl.range(NUM_ITER, num_stages=1):
            tl.store(tle.gpu.local_ptr(x_smem.slot(0)), b_x.to(q.dtype.element_ty))
            tl.debug_barrier()

            # Launch WGMMA #1 (x @ K^T) and overlap in-place b_x_prev <- b_rhs update.
            b_s = tle.gpu.wgmma(x_smem.slot(0), k_smem.slot(0), out_dtype=tl.float32, trans_b=True)
            w = 1.0 / (1.0 - rho_sq * w)
            b_sw = b_step * w
            if Q_IN_SMEM:
                b_q_cur = tl.load(tle.gpu.local_ptr(q_smem.slot(0)))
                b_x_prev = (w * one_minus_clamb) * b_x - (w - 1.0) * b_x_prev + b_sw * b_q_cur
            else:
                b_x_prev = (w * one_minus_clamb) * b_x - (w - 1.0) * b_x_prev + b_sw * b_q

            b_s = tle.gpu.wgmma_wait(0, b_s)
            if M_IN_SMEM:
                b_sm = (b_s * tl.load(tle.gpu.local_ptr(m_smem.slot(0)))).to(q.dtype.element_ty)
            else:
                b_sm = (b_s * b_m).to(q.dtype.element_ty)
            tl.store(tle.gpu.local_ptr(s_smem.slot(0)), b_sm)
            tl.debug_barrier()

            # WGMMA #2 (x @ H) followed by in-place WGMMA #3 ((s * m) @ K + (x @ H) * gh).
            b_xh = tle.gpu.wgmma(x_smem.slot(0), h_smem.slot(0), out_dtype=tl.float32)
            b_xh = tle.gpu.wgmma_wait(0, b_xh)
            b_hx = tle.gpu.wgmma(s_smem.slot(0), k_smem.slot(0), b_xh * b_gh_col)
            b_hx = tle.gpu.wgmma_wait(0, b_hx)

            b_hx = b_x_prev - b_sw * b_hx
            b_x_prev = b_x
            b_x = b_hx

        if STORE_X:
            x_out += (bos * H + i_h) * K
            tl.store(x_out + o_t[:, None] * (H * K) + o_k[None, :], b_x.to(x_out.dtype.element_ty), mask=m_tk)

        if STORE_Q_MIX:
            q_mix_out += (bos * H + i_h) * K
            if USE_ALPHA:
                b_alpha = tl.load(alpha + (bos * H + i_h) + o_t * H, mask=m_t, other=0.0).to(tl.float32)
                if Q_IN_SMEM:
                    b_q_end = tl.load(tle.gpu.local_ptr(q_smem.slot(0))).to(tl.float32)
                else:
                    b_q_end = b_q.to(tl.float32)
                b_qmix = b_q_end + b_alpha[:, None] * (b_x - b_q_end)
            else:
                b_qmix = b_x
            tl.store(
                q_mix_out + o_t[:, None] * (H * K) + o_k[None, :],
                b_qmix.to(q_mix_out.dtype.element_ty),
                mask=m_tk,
            )

        if STORE_FRO and not LOAD_FRO:
            fro += bos * H + i_h
            tl.store(fro + o_t * H, b_fro.to(fro.dtype.element_ty), mask=m_t)


# Portable NVIDIA fused solver (used on Blackwell SM100, Ampere/Ada, or fp32 inputs).
@triton.heuristics(
    {
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_ALPHA": lambda args: args["alpha"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=s)
        for w in (4, 8)
        for s in (1, 2)
    ],
    key=["H", "K", "BT", "NUM_ITER", "LOAD_FRO", "STORE_Q_MIX"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def nv_chunk_gka_solve_fwd_kernel(
    q,
    k,
    h,
    gk,
    alpha,
    x_out,
    q_mix_out,
    fro,
    cu_seqlens,
    chunk_indices,
    ridge_ratio,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    NUM_ITER: tl.constexpr,
    LOAD_FRO: tl.constexpr,
    STORE_X: tl.constexpr,
    STORE_Q_MIX: tl.constexpr,
    STORE_FRO: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_ALPHA: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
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
    h += (i_tg * H + i_h) * (K * K)

    o_t = i_t * BT + tl.arange(0, BT)
    o_k = tl.arange(0, BK)
    m_t = o_t < T
    m_k = o_k < K
    m_tk = m_t[:, None] & m_k[None, :]
    m_kk = m_k[:, None] & m_k[None, :]

    b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_h = tl.load(h + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0)
    b_kt = tl.trans(b_k)

    m_s = (o_t[:, None] >= o_t[None, :]) & m_t[:, None] & m_t[None, :]
    if USE_GK:
        b_gk = tl.load(gk + (bos * H + i_h) + o_t * H, mask=m_t, other=0.0).to(tl.float32)
        b_m = tl.where(m_s, exp2(b_gk[:, None] - b_gk[None, :]), 0.0).to(b_q.dtype)
        b_gh = exp2(b_gk)
    else:
        b_m = m_s.to(b_q.dtype)
        b_gh = tl.full([BT], 1.0, dtype=tl.float32)

    if LOAD_FRO:
        b_fro = tl.load(fro + (bos * H + i_h) + o_t * H, mask=m_t, other=1.0).to(tl.float32)
    else:
        b_kk = tl.dot(b_k, b_kt)
        b_fro = tl.sum(tl.dot(b_m.to(tl.float32), b_kk * b_kk) * b_m, axis=1)
        b_fro += b_gh * (b_gh * tl.sum(b_h.to(tl.float32) * b_h.to(tl.float32)))
        b_khk = tl.sum(b_k * tl.dot(b_k.to(b_h.dtype), b_h), axis=1)
        b_fro = tl.sqrt(b_fro + 2.0 * b_gh * tl.sum(b_m * b_khk[None, :], axis=1))
        b_fro = tl.where(m_t, b_fro, 1.0)

    inv_denom = 1.0 / (2.0 * ridge_ratio + 1.0)
    rho_sq = (0.5 * inv_denom) * (0.5 * inv_denom)
    one_minus_clamb = 1.0 - 2.0 * ridge_ratio * inv_denom
    b_step = (2.0 * inv_denom / b_fro)[:, None]
    b_gh_col = b_gh[:, None]

    b_x_prev = tl.zeros([BT, BK], dtype=tl.float32)
    b_x = b_step * b_q.to(tl.float32)
    w = 2.0

    for _ in range(NUM_ITER):
        w = 1.0 / (1.0 - rho_sq * w)
        b_sw = b_step * w
        b_x_bf = b_x.to(b_k.dtype)
        b_xh = tl.dot(b_x_bf, b_h) * b_gh_col
        b_s = tl.dot(b_x_bf, b_kt)
        b_sm = (b_s * b_m).to(b_k.dtype)
        b_hx = tl.dot(b_sm, b_k, b_xh)
        b_x_prev = (w * one_minus_clamb) * b_x - (w - 1.0) * b_x_prev + b_sw * b_q
        b_hx = b_x_prev - b_sw * b_hx
        b_x_prev = b_x
        b_x = b_hx

    if STORE_X:
        x_out += (bos * H + i_h) * K
        tl.store(x_out + o_t[:, None] * (H * K) + o_k[None, :], b_x.to(x_out.dtype.element_ty), mask=m_tk)

    if STORE_Q_MIX:
        q_mix_out += (bos * H + i_h) * K
        if USE_ALPHA:
            b_alpha = tl.load(alpha + (bos * H + i_h) + o_t * H, mask=m_t, other=0.0).to(tl.float32)
            b_qmix = b_q.to(tl.float32) + b_alpha[:, None] * (b_x - b_q.to(tl.float32))
        else:
            b_qmix = b_x
        tl.store(
            q_mix_out + o_t[:, None] * (H * K) + o_k[None, :],
            b_qmix.to(q_mix_out.dtype.element_ty),
            mask=m_tk,
        )

    if STORE_FRO and not LOAD_FRO:
        fro += bos * H + i_h
        tl.store(fro + o_t * H, b_fro.to(fro.dtype.element_ty), mask=m_t)


def nv_chunk_gka_solve_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    h: torch.Tensor,
    gk: torch.Tensor | None = None,
    alpha: torch.Tensor | None = None,
    fro: torch.Tensor | None = None,
    ridge_ratio: float = 0.02,
    num_iter: int = 30,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    *,
    return_x: bool = True,
    return_q_mix: bool = False,
    return_fro: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Dispatch GKA Chebyshev solve to Hopper TLE WGMMA or portable NVIDIA fused kernel."""
    B, T, H, K = q.shape
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    BK = max(triton.next_power_of_2(K), 16)

    load_fro = fro is not None
    store_fro = return_fro and not load_fro
    if fro is None and store_fro:
        fro = q.new_empty(B, T, H, dtype=torch.float)
    x_out = torch.empty_like(q) if return_x else None
    q_mix_out = torch.empty_like(q) if return_q_mix else None
    grid = (NT, B * H)

    if can_use_hopper_tle(q, BT) and BK >= 64:
        use_smem_q = BK >= 128
        # Workaround for FlagTree#1842: TLE EncodingRematerialization rollback crashes in
        # TritonGPURemoveLayoutConversions ("'tt.splat' op operation destroyed but still has uses")
        # when m_smem is written via local_store without a Frobenius WGMMA consumer (LOAD_FRO=True).
        use_smem_m = BK >= 128 and (not load_fro)
        use_wgmma_fro = q.dtype == torch.bfloat16
        tle_chunk_gka_solve_fwd_kernel[grid](
            q=q,
            k=k,
            h=h,
            gk=gk,
            alpha=alpha,
            x_out=x_out,
            q_mix_out=q_mix_out,
            fro=fro,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            ridge_ratio=ridge_ratio,
            T=T,
            H=H,
            K=K,
            BT=BT,
            BK=BK,
            NUM_ITER=num_iter,
            LOAD_FRO=load_fro,
            STORE_X=return_x,
            STORE_Q_MIX=return_q_mix,
            STORE_FRO=store_fro,
            Q_IN_SMEM=use_smem_q,
            M_IN_SMEM=use_smem_m,
            USE_WGMMA_FRO=use_wgmma_fro,
            num_warps=4,
            num_stages=1,
        )
    else:
        nv_chunk_gka_solve_fwd_kernel[grid](
            q=q,
            k=k,
            h=h,
            gk=gk,
            alpha=alpha,
            x_out=x_out,
            q_mix_out=q_mix_out,
            fro=fro,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            ridge_ratio=ridge_ratio,
            T=T,
            H=H,
            K=K,
            BT=BT,
            BK=BK,
            NUM_ITER=num_iter,
            LOAD_FRO=load_fro,
            STORE_X=return_x,
            STORE_Q_MIX=return_q_mix,
            STORE_FRO=store_fro,
        )
    return x_out, q_mix_out, fro
