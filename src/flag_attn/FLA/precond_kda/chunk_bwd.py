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

"""Backward dAv and WY/inter-chunk kernels for Preconditioned KDA."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import (
    _check_shared_mem_arch,
    _is_ascend_backend,
    autotune_cache_kwargs,
    exp2,
    is_nvidia_blackwell_device,
    is_nvidia_hopper_device,
    prepare_chunk_indices,
)

_IS_ASCEND = _is_ascend_backend()
_BK_LIST = [32] if _IS_ASCEND else ([32, 64] if _check_shared_mem_arch("ampere") else [16, 32])
_BV_LIST = [32] if _IS_ASCEND else ([64, 128] if _check_shared_mem_arch("ampere") else [16, 32])
_NUM_WARPS = [4] if _IS_ASCEND else ([2, 4] if is_nvidia_hopper_device() else [2, 4, 8])


def _prune_wy_dqkg_configs(configs, named_args, **kwargs):
    del named_args, kwargs
    if is_nvidia_hopper_device():
        configs = [c for c in configs if not (c.kwargs["BK"] == 32 and c.num_warps == 4)]
    if is_nvidia_blackwell_device():
        configs = [c for c in configs if not (c.kwargs["BK"] == 32 and c.num_warps != 2)]
    return configs or [triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=2)]


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=(
        [triton.Config({}, num_warps=4, num_stages=1)]
        if _IS_ASCEND
        else [
            triton.Config({}, num_warps=nw, num_stages=ns)
            for nw in _NUM_WARPS
            for ns in [2, 3, 4]
        ]
    ),
    key=["H", "K", "V", "BT", "BK", "BV"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_precond_kda_bwd_kernel_dAv(
    q,
    k,
    v,
    A,
    do,
    dv,
    dA,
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
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    v += (bos * H + i_h) * V
    do += (bos * H + i_h) * V
    dv += (bos * H + i_h) * V
    dA += (bos * H + i_h) * BT

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_r = tl.arange(0, BT)
    b_A = tl.load(A + (bos * H + i_h) * BT + o_r[:, None] + o_t[None, :] * (H * BT), mask=(o_r[:, None] < BT) & m_t[None, :], other=0.0)
    m_A = (o_t[:, None] <= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_A = tl.where(m_A, b_A, 0.0).to(do.dtype.element_ty)

    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_tv = m_t[:, None] & m_v[None, :]
        b_v = tl.load(v + o_v[:, None] + o_t[None, :] * (H * V), mask=m_v[:, None] & m_t[None, :], other=0.0)
        b_do = tl.load(do + o_t[:, None] * (H * V) + o_v[None, :], mask=m_tv, other=0.0)
        b_dA = tl.dot(b_do, b_v, b_dA)
        b_dv = tl.dot(b_A.to(b_do.dtype), b_do)
        tl.store(dv + o_t[:, None] * (H * V) + o_v[None, :], b_dv.to(dv.dtype.element_ty), mask=m_tv)

    b_dA = tl.where(o_t[:, None] >= o_t[None, :], b_dA * scale, 0.0)
    tl.store(dA + o_t[:, None] * (H * BT) + o_r[None, :], b_dA.to(dA.dtype.element_ty), mask=m_t[:, None] & (o_r[None, :] < BT))


def chunk_precond_kda_bwd_dAv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    A: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute dAqk and local dv gradients."""
    B, T, H, K, V = *k.shape, do.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    if _check_shared_mem_arch("hopper", k.device.index):
        const_tiling = 128
    elif _check_shared_mem_arch("ampere", k.device.index):
        const_tiling = 64
    else:
        const_tiling = 32
    BK = min(max(triton.next_power_of_2(K), 16), const_tiling)
    BV = min(max(triton.next_power_of_2(V), 16), const_tiling)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dA = v.new_empty(B, T, H, BT, dtype=torch.float)
    dv = torch.empty_like(do)
    if NT > 0:
        chunk_precond_kda_bwd_kernel_dAv[(NT, B * H)](
            q=q,
            k=k,
            v=v,
            A=A,
            do=do,
            dv=dv,
            dA=dA,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            scale=scale,
            T=T,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BK=BK,
            BV=BV,
        )
    return dA, dv


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=(
        [triton.Config({"BK": 32, "BV": 32}, num_warps=4, num_stages=1)]
        if _IS_ASCEND
        else [
            triton.Config({"BK": BK, "BV": BV}, num_warps=nw, num_stages=ns)
            for BK in _BK_LIST
            for BV in _BV_LIST
            for nw in _NUM_WARPS
            for ns in [2, 3, 4]
        ]
    ),
    key=["BT", "TRANSPOSE_STATE", "K", "V"],
    prune_configs_by={"early_config_prune": _prune_wy_dqkg_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_precond_kda_bwd_kernel_wy_dqkg(
    q,
    k,
    k_precond,
    v,
    v_new,
    g,
    beta,
    A,
    h,
    do,
    dh,
    dq,
    dk,
    dkg,
    dv,
    dv2,
    dg,
    db,
    dA,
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
    TRANSPOSE_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Inter-chunk + asymmetric WY backward kernel."""
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = (i_b * NT + i_t).to(tl.int64)
        bos = (i_b * T).to(tl.int64)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_last = o_t == min(T, i_t * BT + BT) - 1

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    k_precond += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    v_new += (bos * H + i_h) * V
    g += (bos * H + i_h) * K
    beta += bos * H + i_h
    A += (bos * H + i_h) * BT
    h += (i_tg * H + i_h) * K * V
    do += (bos * H + i_h) * V
    dh += (i_tg * H + i_h) * K * V
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    dkg += (bos * H + i_h) * K
    dv += (bos * H + i_h) * V
    dv2 += (bos * H + i_h) * V
    dg += (bos * H + i_h) * K
    db += bos * H + i_h
    dA += (bos * H + i_h) * BT

    b_beta = tl.load(beta + o_t * H, mask=m_t, other=0.0)
    o_r = tl.arange(0, BT)
    b_A = tl.load(A + o_r[:, None] + o_t[None, :] * (H * BT), mask=(o_r[:, None] < BT) & m_t[None, :], other=0.0)

    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    b_db = tl.zeros([BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_tk = m_t[:, None] & m_k[None, :]

        b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
        b_kp = tl.load(k_precond + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
        b_g = tl.load(g + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
        b_gn = tl.load(g + (min(T, i_t * BT + BT) - 1).to(tl.int64) * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)

        b_dq = tl.zeros([BT, BK], dtype=tl.float32)
        b_dkg_raw = tl.zeros([BT, BK], dtype=tl.float32)
        b_dw = tl.zeros([BT, BK], dtype=tl.float32)
        b_dgk = tl.zeros([BK], dtype=tl.float32)

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            m_tv = m_t[:, None] & m_v[None, :]
            m_vk = m_v[:, None] & m_k[None, :]
            if TRANSPOSE_STATE:
                p_h = h + o_v[:, None] * K + o_k[None, :]
                p_dh = dh + o_v[:, None] * K + o_k[None, :]
            else:
                p_h = h + o_v[:, None] + o_k[None, :] * V
                p_dh = dh + o_v[:, None] + o_k[None, :] * V

            b_v_new = tl.load(v_new + o_t[:, None] * (H * V) + o_v[None, :], mask=m_tv, other=0.0)
            b_do = tl.load(do + o_t[:, None] * (H * V) + o_v[None, :], mask=m_tv, other=0.0)
            b_h = tl.load(p_h, mask=m_vk, other=0.0)
            b_dh = tl.load(p_dh, mask=m_vk, other=0.0)
            b_dv = tl.load(dv + o_t[:, None] * (H * V) + o_v[None, :], mask=m_tv, other=0.0)

            b_dgk += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=0)
            b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq)
            b_dkg_raw = tl.dot(b_v_new, b_dh.to(b_v_new.dtype), b_dkg_raw)
            b_dw = tl.dot(b_dv.to(b_v_new.dtype), b_h.to(b_v_new.dtype), b_dw)
            tl.debug_barrier()
            if i_k == 0:
                b_v = tl.load(v + o_t[:, None] * (H * V) + o_v[None, :], mask=m_tv, other=0.0)
                b_dA = tl.dot(b_dv, tl.trans(b_v), b_dA)
                b_dvb = tl.dot(b_A, b_dv)
                b_dv2 = b_dvb * b_beta[:, None]
                b_db += tl.sum(b_dvb * b_v, 1)
                tl.store(dv2 + o_t[:, None] * (H * V) + o_v[None, :], b_dv2.to(dv2.dtype.element_ty), mask=m_tv)

        b_gk_exp = exp2(b_g)
        b_gb = b_gk_exp * b_beta[:, None]
        b_dgk *= exp2(b_gn)
        b_dq = b_dq * b_gk_exp * scale

        b_kg_orig = b_k * b_gk_exp
        b_dw = -b_dw.to(b_A.dtype)
        b_dA = tl.dot(b_dw, tl.trans(b_kg_orig.to(b_A.dtype)), b_dA)
        b_dkgb = tl.dot(b_A, b_dw)
        b_db += tl.sum(b_dkgb * b_kg_orig, 1)
        b_dk = b_dkgb * b_gb

        b_gn_g = tl.where(m_t[:, None], exp2(b_gn[None, :] - b_g), 0.0)
        b_dkg = b_dkg_raw * b_gn_g
        b_kp_dkg = b_kp * b_gn_g * b_dkg_raw
        b_dgk += tl.sum(b_kp_dkg, axis=0)

        b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
        b_dg = b_q * b_dq - b_kp_dkg + m_last[:, None] * b_dgk + b_kg_orig * b_dkgb * b_beta[:, None]

        tl.store(dq + o_t[:, None] * (H * K) + o_k[None, :], b_dq.to(dq.dtype.element_ty), mask=m_tk)
        tl.store(dk + o_t[:, None] * (H * K) + o_k[None, :], b_dk.to(dk.dtype.element_ty), mask=m_tk)
        tl.store(dkg + o_t[:, None] * (H * K) + o_k[None, :], b_dkg.to(dkg.dtype.element_ty), mask=m_tk)
        tl.store(dg + o_t[:, None] * (H * K) + o_k[None, :], b_dg.to(dg.dtype.element_ty), mask=m_tk)

    m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_dA = tl.where(m_A, b_dA * b_beta[None, :], 0.0)
    b_dA = tl.dot(b_dA.to(b_A.dtype), b_A)
    b_dA = tl.dot(b_A, b_dA.to(b_A.dtype))
    b_dA = tl.where(m_A, -b_dA, 0.0)

    tl.store(dA + o_t[:, None] * (H * BT) + o_r[None, :], b_dA.to(dA.dtype.element_ty), mask=m_t[:, None] & (o_r[None, :] < BT))
    tl.store(db + o_t * H, b_db.to(db.dtype.element_ty), mask=m_t)


def chunk_precond_kda_bwd_wy_dqkg(
    q: torch.Tensor,
    k: torch.Tensor,
    k_precond: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    transpose_state_layout: bool = False,
):
    """Inter-chunk + asymmetric WY backward stage for Preconditioned KDA."""
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dq = torch.empty_like(q, dtype=torch.float)
    dk = torch.empty_like(k, dtype=torch.float)
    dkg = torch.empty_like(k_precond, dtype=torch.float)
    dv2 = torch.empty_like(v)
    dg = torch.empty_like(g, dtype=torch.float)
    db = torch.empty_like(beta, dtype=torch.float)
    dA = torch.empty_like(A, dtype=torch.float)

    if NT > 0:
        chunk_precond_kda_bwd_kernel_wy_dqkg[(NT, B * H)](
            q=q,
            k=k,
            k_precond=k_precond,
            v=v,
            v_new=v_new,
            g=g,
            beta=beta,
            A=A,
            h=h,
            do=do,
            dh=dh,
            dq=dq,
            dk=dk,
            dkg=dkg,
            dv=dv,
            dv2=dv2,
            dg=dg,
            db=db,
            dA=dA,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            scale=scale,
            T=T,
            H=H,
            K=K,
            V=V,
            BT=BT,
            TRANSPOSE_STATE=transpose_state_layout,
        )
    return dq, dk, dkg, dv2, db, dg, dA
