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

"""NVIDIA Hopper FlagTree TLE WGMMA and portable NVIDIA CG solvers for MesaNet."""

from __future__ import annotations

import os
from functools import lru_cache

import torch
import triton
import triton.language as tl

import flag_attn.runtime as runtime
from flag_attn.FLA.index import prepare_chunk_indices
from flag_attn.FLA.mesa_net.utils import safe_dot
from flag_attn.FLA.utils import exp2
from flag_attn.utils import has_triton_tle


@lru_cache(maxsize=1)
def has_hopper_mesa_tle() -> bool:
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
    """Check whether inputs can dispatch to the Hopper TLE WGMMA CG solver."""
    if os.environ.get("FLAG_ATTN_MESA_DISABLE_TLE", "0") == "1":
        return False
    if q.device.type != "cuda" or chunk_size != 64:
        return False
    if q.shape[-1] > 128:
        return False
    if torch.cuda.get_device_capability(q.device)[0] != 9:
        return False
    return has_hopper_mesa_tle()


if has_hopper_mesa_tle():
    import triton.experimental.tle.language as tle

    @triton.heuristics(
        {
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.jit(do_not_specialize=["T"])
    def tle_chunk_mesa_cg_kernel(
        q,
        q_final,
        k,
        h,
        o,
        v,
        h_kv,
        g,
        beta,
        lamb,
        cu_seqlens,
        chunk_indices,
        T,
        max_CG_iteration: tl.constexpr,
        H: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        COMPUTE_O: tl.constexpr,
        STORE_Q_FINAL: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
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
        h += (i_tg * H + i_h).to(tl.int64) * (K * K)
        g += bos * H + i_h
        beta += bos * H + i_h
        lamb += i_h * K

        o_t = i_t * BT + tl.arange(0, BT)
        o_k = tl.arange(0, BK)
        m_t = o_t < T
        m_k = o_k < K
        m_tk = m_t[:, None] & m_k[None, :]
        m_kk = m_k[:, None] & m_k[None, :]

        h_smem = tle.gpu.alloc([1, BK, BK], dtype=tl.float16, layout=None, scope=tle.gpu.smem)
        k_smem = tle.gpu.alloc([1, BT, BK], dtype=tl.float16, layout=None, scope=tle.gpu.smem)
        p_smem = tle.gpu.alloc([1, BT, BK], dtype=tl.float16, layout=None, scope=tle.gpu.smem)
        s_smem = tle.gpu.alloc([1, BT, BT], dtype=tl.float16, layout=None, scope=tle.gpu.smem)

        # Stage H_kk into fp16 SMEM first so the [BK, BK] fp32 register tile dies before loading K/Q
        b_h = tl.load(h + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0).to(tl.float32)
        h_max = tl.max(tl.abs(b_h))
        h_scale = tl.where(h_max > 1e-20, h_max, 1.0)
        tl.store(tle.gpu.local_ptr(h_smem.slot(0)), (b_h * (1.0 / h_scale)).to(tl.float16))

        b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float16)
        tl.store(tle.gpu.local_ptr(k_smem.slot(0)), b_k)
        tl.debug_barrier()

        b_g = tl.load(g + o_t * H, mask=m_t, other=0.0).to(tl.float32)
        b_beta = tl.load(beta + o_t * H, mask=m_t, other=0.0).to(tl.float32)
        b_lamb = tl.load(lamb + o_k, mask=m_k, other=0.0).to(tl.float32)

        m_s = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
        b_m = tl.where(m_s, exp2(tl.where(m_s, b_g[:, None] - b_g[None, :], 0.0)) * b_beta[None, :], 0.0).to(tl.float16)
        b_g_exp_q = tl.where(m_t, exp2(b_g), 0.0)[:, None]
        b_gh_scale = b_g_exp_q * h_scale

        # Chunk-normalize RHS Q once before the CG loop instead of normalizing P every iteration
        b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
        q_max = tl.max(tl.abs(b_q))
        q_scale = tl.where(q_max > 1e-20, q_max, 1.0)
        b_q = b_q * (1.0 / q_scale)

        b_x = tl.zeros([BT, BK], dtype=tl.float32)
        b_r = b_q
        b_p = b_q
        b_delta_old = tl.sum(b_r * b_r, axis=1)

        for _ in tl.range(max_CG_iteration, num_stages=1):
            tl.store(tle.gpu.local_ptr(p_smem.slot(0)), b_p.to(tl.float16))
            tl.debug_barrier()

            # Serialize S=(P@K^T)*M and PH=(P@H) so fewer live [BT,BT]/[BT,BK] fp32 tiles overlap in registers
            b_s = tle.gpu.wgmma(p_smem.slot(0), k_smem.slot(0), out_dtype=tl.float32, trans_b=True)
            b_s = tle.gpu.wgmma_wait(0, b_s)
            tl.store(tle.gpu.local_ptr(s_smem.slot(0)), (b_s * b_m).to(tl.float16))
            tl.debug_barrier()

            b_o = tle.gpu.wgmma(p_smem.slot(0), h_smem.slot(0), out_dtype=tl.float32)
            b_o = tle.gpu.wgmma_wait(0, b_o) * b_gh_scale
            b_o = tle.gpu.wgmma(s_smem.slot(0), k_smem.slot(0), b_o)
            b_o = tle.gpu.wgmma_wait(0, b_o)

            b_o = b_o + b_lamb[None, :] * b_p
            alpha = b_delta_old / (tl.sum(b_p * b_o, axis=1) + 1e-5)
            b_x += alpha[:, None] * b_p
            b_r -= alpha[:, None] * b_o
            b_delta_new = tl.sum(b_r * b_r, axis=1)
            b_p = b_r + (b_delta_new / (b_delta_old + 1e-5))[:, None] * b_p
            b_delta_old = b_delta_new

        b_x = b_x * q_scale

        if STORE_Q_FINAL:
            q_final += (bos * H + i_h) * K
            p_q_final = q_final + o_t[:, None] * (H * K) + o_k[None, :]
            tl.store(p_q_final, b_x.to(p_q_final.dtype.element_ty), mask=m_tk)

        if COMPUTE_O:
            b_x_max = tl.max(tl.abs(b_x), axis=1)
            b_x_scale = tl.where(b_x_max > 1e-20, b_x_max, 1.0)
            tl.store(tle.gpu.local_ptr(p_smem.slot(0)), (b_x * (1.0 / b_x_scale)[:, None]).to(tl.float16))
            tl.debug_barrier()

            b_sx = tle.gpu.wgmma(p_smem.slot(0), k_smem.slot(0), out_dtype=tl.float32, trans_b=True)
            # Overlap H_kv and V HBM loads while b_x @ K^T executes on WGMMA
            h_kv += (i_tg * H + i_h).to(tl.int64) * (K * K)
            v += (bos * H + i_h) * K
            o += (bos * H + i_h) * K
            b_h_kv = tl.load(h_kv + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0).to(tl.float32)
            b_v = tl.load(v + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)

            hkv_max = tl.max(tl.abs(b_h_kv))
            hkv_scale = tl.where(hkv_max > 1e-20, hkv_max, 1.0)
            v_max = tl.max(tl.abs(b_v))
            v_scale = tl.where(v_max > 1e-20, v_max, 1.0)

            b_sx = tle.gpu.wgmma_wait(0, b_sx)
            tl.store(tle.gpu.local_ptr(s_smem.slot(0)), (b_sx * b_m).to(tl.float16))
            tl.store(tle.gpu.local_ptr(k_smem.slot(0)), (b_v * (1.0 / v_scale)).to(tl.float16))
            tl.store(tle.gpu.local_ptr(h_smem.slot(0)), (b_h_kv * (1.0 / hkv_scale)).to(tl.float16))
            tl.debug_barrier()

            b_o_kv = tle.gpu.wgmma(p_smem.slot(0), h_smem.slot(0), out_dtype=tl.float32)
            b_o_kv = tle.gpu.wgmma_wait(0, b_o_kv) * (b_g_exp_q * (hkv_scale / v_scale))
            b_o = tle.gpu.wgmma(s_smem.slot(0), k_smem.slot(0), b_o_kv)
            b_o = tle.gpu.wgmma_wait(0, b_o) * (b_x_scale[:, None] * v_scale)
            p_o = o + o_t[:, None] * (H * K) + o_k[None, :]
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_tk)


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=s)
        for w in (4, 8)
        for s in (1, 2)
    ],
    key=["H", "K", "BT", "COMPUTE_O", "STORE_Q_FINAL"],
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def nv_chunk_mesa_cg_kernel(
    q,
    q_final,
    k,
    h,
    o,
    v,
    h_kv,
    g,
    beta,
    lamb,
    cu_seqlens,
    chunk_indices,
    T,
    max_CG_iteration: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    COMPUTE_O: tl.constexpr,
    STORE_Q_FINAL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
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
    h += (i_tg * H + i_h).to(tl.int64) * (K * K)
    g += bos * H + i_h
    beta += bos * H + i_h
    lamb += i_h * K

    o_t = i_t * BT + tl.arange(0, BT)
    o_k = tl.arange(0, BK)
    m_t = o_t < T
    m_k = o_k < K
    m_tk = m_t[:, None] & m_k[None, :]
    m_kk = m_k[:, None] & m_k[None, :]

    b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
    b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float16)
    b_kt = tl.trans(b_k)
    b_h = tl.load(h + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0).to(tl.float32)

    h_max = tl.max(tl.abs(b_h))
    h_scale = tl.where(h_max > 1e-20, h_max, 1.0)
    b_h_fp16 = (b_h * (1.0 / h_scale)).to(tl.float16)

    b_g = tl.load(g + o_t * H, mask=m_t, other=0.0).to(tl.float32)
    b_beta = tl.load(beta + o_t * H, mask=m_t, other=0.0).to(tl.float32)
    b_lamb = tl.load(lamb + o_k, mask=m_k, other=0.0).to(tl.float32)

    m_s = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_m = tl.where(m_s, exp2(tl.where(m_s, b_g[:, None] - b_g[None, :], 0.0)) * b_beta[None, :], 0.0).to(tl.float16)
    b_g_exp_q = tl.where(m_t, exp2(b_g), 0.0)[:, None]
    b_gh_scale = b_g_exp_q * h_scale

    q_max = tl.max(tl.abs(b_q))
    q_scale = tl.where(q_max > 1e-20, q_max, 1.0)
    b_q = b_q * (1.0 / q_scale)

    b_x = tl.zeros([BT, BK], dtype=tl.float32)
    b_r = b_q
    b_p = b_q
    b_delta_old = tl.sum(b_r * b_r, axis=1)

    for _ in range(max_CG_iteration):
        b_p_fp16 = b_p.to(tl.float16)
        b_ph = safe_dot(b_p_fp16, b_h_fp16) * b_gh_scale
        b_s = safe_dot(b_p_fp16, b_kt)
        b_sm = (b_s * b_m).to(tl.float16)
        b_o = safe_dot(b_sm, b_k) + b_ph + b_lamb[None, :] * b_p
        alpha = b_delta_old / (tl.sum(b_p * b_o, axis=1) + 1e-5)
        b_x += alpha[:, None] * b_p
        b_r -= alpha[:, None] * b_o
        b_delta_new = tl.sum(b_r * b_r, axis=1)
        b_p = b_r + (b_delta_new / (b_delta_old + 1e-5))[:, None] * b_p
        b_delta_old = b_delta_new

    b_x = b_x * q_scale

    if STORE_Q_FINAL:
        q_final += (bos * H + i_h) * K
        p_q_final = q_final + o_t[:, None] * (H * K) + o_k[None, :]
        tl.store(p_q_final, b_x.to(p_q_final.dtype.element_ty), mask=m_tk)

    if COMPUTE_O:
        h_kv += (i_tg * H + i_h).to(tl.int64) * (K * K)
        v += (bos * H + i_h) * K
        o += (bos * H + i_h) * K
        b_h_kv = tl.load(h_kv + o_k[:, None] * K + o_k[None, :], mask=m_kk, other=0.0)
        b_v = tl.load(v + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)

        b_x_max = tl.max(tl.abs(b_x), axis=1)
        b_x_scale = tl.where(b_x_max > 1e-20, b_x_max, 1.0)
        b_x_fp16 = (b_x * (1.0 / b_x_scale)[:, None]).to(tl.float16)
        b_sx = safe_dot(b_x_fp16, b_kt) * b_x_scale[:, None]
        b_o = safe_dot((b_sx * b_m).to(b_v.dtype), b_v) + safe_dot((b_x * b_g_exp_q).to(b_h_kv.dtype), b_h_kv)
        p_o = o + o_t[:, None] * (H * K) + o_k[None, :]
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_tk)


def nv_chunk_mesa_cg(
    q: torch.Tensor,
    k: torch.Tensor,
    h: torch.Tensor,
    g_local_cumsum: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    *,
    v: torch.Tensor | None = None,
    h_kv: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    max_CG_iteration: int = 30,
    output_dtype: torch.dtype | None = None,
    chunk_indices: torch.LongTensor | None = None,
    compute_o: bool = True,
    store_q_final: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Dispatch MesaNet CG solve (and optional H_kv output projection) on NVIDIA GPUs."""
    B, T, H, K = q.shape
    assert K <= 128, "head dimension must be less than or equal to 128"
    assert chunk_size <= 64 or K <= 64, "either chunk size or head dimension must be no greater than 64"

    q_final = torch.empty_like(q, dtype=q.dtype if output_dtype is None else output_dtype) if store_q_final else None
    if compute_o:
        assert v is not None and h_kv is not None, "v and h_kv must be provided when compute_o=True"
        o = torch.empty_like(v)
    else:
        o = None

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    NT = triton.cdiv(T, chunk_size) if cu_seqlens is None else len(chunk_indices)
    BK = max(triton.next_power_of_2(K), 16)
    grid = (NT, B * H)

    if can_use_hopper_tle(q, chunk_size) and BK > 64:
        tle_chunk_mesa_cg_kernel[grid](
            q=q,
            q_final=q_final,
            k=k,
            h=h,
            o=o,
            v=v,
            h_kv=h_kv,
            g=g_local_cumsum,
            beta=beta,
            lamb=lamb,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            max_CG_iteration=max_CG_iteration,
            H=H,
            K=K,
            BT=chunk_size,
            BK=BK,
            COMPUTE_O=compute_o,
            STORE_Q_FINAL=store_q_final,
            num_warps=4,
            num_stages=1,
        )
    else:
        nv_chunk_mesa_cg_kernel[grid](
            q=q,
            q_final=q_final,
            k=k,
            h=h,
            o=o,
            v=v,
            h_kv=h_kv,
            g=g_local_cumsum,
            beta=beta,
            lamb=lamb,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            max_CG_iteration=max_CG_iteration,
            H=H,
            K=K,
            BT=chunk_size,
            BK=BK,
            COMPUTE_O=compute_o,
            STORE_Q_FINAL=store_q_final,
        )
    return q_final, o
