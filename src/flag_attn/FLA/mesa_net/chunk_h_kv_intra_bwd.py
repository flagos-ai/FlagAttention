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

"""Intra-chunk backward gradients for the MesaNet H_kv branch (fused and split paths)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

import flag_attn.runtime as runtime
from flag_attn.FLA.index import prepare_chunk_indices
from flag_attn.FLA.utils import exp2
from flag_attn.utils import check_shared_mem

from .utils import ampere_maxnreg_kwargs, is_nvidia_vendor, prune_hopper_flagtree_bk64_configs

_NUM_WARPS = [2, 4, 8]
_MAXNREG = ampere_maxnreg_kwargs()

_H_KV_INTRA_CONFIGS = [
    triton.Config({}, num_warps=w, num_stages=s, **_MAXNREG)
    for w in _NUM_WARPS
    for s in (2, 3, 4)
]

_H_KV_INTRA_SEP_CONFIGS = [
    triton.Config({}, num_warps=w, num_stages=s)
    for w in _NUM_WARPS
    for s in (2, 3, 4)
]


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=runtime.get_tuned_config("mesa_net_h_kv_bwd_intra_kernel_dkv") or _H_KV_INTRA_SEP_CONFIGS,
    key=["H", "K", "V", "BT", "BK", "BV"],
    prune_configs_by={"early_config_prune": prune_hopper_flagtree_bk64_configs},
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def chunk_mesa_net_h_kv_bwd_intra_kernel_dkv(
    q_star,
    k,
    v,
    beta,
    h_kv,
    g,
    do,
    dh_kv,
    dk_beta,
    dg,
    dv,
    cu_seqlens,
    chunk_indices,
    B: tl.constexpr,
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

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T

    v += (bos * H + i_h) * V
    do += (bos * H + i_h) * V
    h_kv += (i_tg * H + i_h).to(tl.int64) * (K * V)
    dh_kv += (i_tg * H + i_h).to(tl.int64) * (K * V)
    q_star += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    beta += bos * H + i_h
    g += bos * H + i_h
    dg += bos * H + i_h
    dk_beta += (bos * H + i_h) * K
    dv += (bos * H + i_h) * V

    b_dg_last = tl.zeros([1], dtype=tl.float32)
    b_dg = tl.zeros([BT], dtype=tl.float32)

    o_k = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    m_tk = m_t[:, None] & (o_k[None, :] < K)
    m_tv = m_t[:, None] & (o_v[None, :] < V)
    m_h = (o_v[:, None] < V) & (o_k[None, :] < K)
    p_v = v + o_t[:, None] * (H * V) + o_v[None, :]
    p_k = k + o_t[:, None] * (H * K) + o_k[None, :]
    p_beta = beta + o_t * H
    p_do = do + o_t[:, None] * (H * V) + o_v[None, :]
    p_h = h_kv + o_v[:, None] + o_k[None, :] * V
    p_dh = dh_kv + o_v[:, None] + o_k[None, :] * V
    p_q = q_star + o_t[:, None] * (H * K) + o_k[None, :]
    p_g = g + o_t * H

    b_q = tl.load(p_q, mask=m_tk, other=0.0)
    b_v = tl.load(p_v, mask=m_tv, other=0.0)
    b_k = tl.load(p_k, mask=m_tk, other=0.0)
    b_beta = tl.load(p_beta, mask=m_t, other=0.0)
    b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
    b_do = tl.load(p_do, mask=m_tv, other=0.0)
    b_h = tl.load(p_h, mask=m_h, other=0.0)
    b_dh = tl.load(p_dh, mask=m_h, other=0.0)
    last_idx = tl.minimum(i_t * BT + BT, T) - 1
    b_g_last = tl.load(g + last_idx * H).to(tl.float32)

    # h_kv is bf16 while dh_kv may be fp16; accumulate in fp32 to avoid overflow
    b_dg_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32))
    b_dg_last *= exp2(b_g_last)

    m_s = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_m = tl.where(m_s, exp2(tl.where(m_s, b_g[:, None] - b_g[None, :], 0.0)), 0.0)
    b_k = (b_k * b_beta[:, None]).to(b_k.dtype)
    b_s = tl.dot(b_q, tl.trans(b_k)) * b_m
    b_ds = tl.dot(b_do.to(b_v.dtype), tl.trans(b_v))
    b_dm = tl.where(tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :], b_s * b_ds, 0.0)
    b_dg += tl.sum(b_dm, axis=1)
    b_dg -= tl.sum(b_dm, axis=0)
    b_g_exp_k = tl.where(m_t, exp2(-b_g + b_g_last), 0.0)
    b_ds = b_ds * b_m
    b_dk = tl.dot(b_v, b_dh.to(b_v.dtype)) * b_g_exp_k[:, None]
    b_dg_last += tl.sum(b_dk * b_k)
    b_dg -= tl.sum(b_dk * b_k, axis=1)
    b_dv = tl.dot(b_k, tl.trans(b_dh).to(b_k.dtype)) * b_g_exp_k[:, None] + tl.dot(
        tl.trans(b_s.to(b_do.dtype)), b_do
    )
    b_dk += tl.dot(tl.trans(b_ds.to(b_q.dtype)), b_q)
    b_dg = tl.where(o_t < last_idx, b_dg, b_dg + b_dg_last)

    p_dk = dk_beta + o_t[:, None] * (H * K) + o_k[None, :]
    p_dv = dv + o_t[:, None] * (H * V) + o_v[None, :]
    p_dg = dg + o_t * H
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_tk)
    tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_tv)
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_t)


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=runtime.get_tuned_config("mesa_net_h_kv_bwd_intra_kernel_dq") or _H_KV_INTRA_SEP_CONFIGS,
    key=["H", "K", "V", "BT", "BK", "BV"],
    prune_configs_by={"early_config_prune": prune_hopper_flagtree_bk64_configs},
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def chunk_mesa_net_h_kv_bwd_intra_kernel_dq(
    q_star,
    k,
    v,
    beta,
    h_kv,
    g,
    do,
    dq,
    dg_prev,
    dg,
    cu_seqlens,
    chunk_indices,
    B: tl.constexpr,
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

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T

    v += (bos * H + i_h) * V
    do += (bos * H + i_h) * V
    h_kv += (i_tg * H + i_h).to(tl.int64) * (K * V)
    q_star += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    beta += bos * H + i_h
    g += bos * H + i_h
    dg_prev += bos * H + i_h
    dg += bos * H + i_h
    dq += (bos * H + i_h) * K

    o_k = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    m_tk = m_t[:, None] & (o_k[None, :] < K)
    m_tv = m_t[:, None] & (o_v[None, :] < V)
    m_h = (o_v[:, None] < V) & (o_k[None, :] < K)
    p_v = v + o_t[:, None] * (H * V) + o_v[None, :]
    p_k = k + o_t[:, None] * (H * K) + o_k[None, :]
    p_beta = beta + o_t * H
    p_do = do + o_t[:, None] * (H * V) + o_v[None, :]
    p_h = h_kv + o_v[:, None] + o_k[None, :] * V
    p_q = q_star + o_t[:, None] * (H * K) + o_k[None, :]
    p_g = g + o_t * H
    p_dg_prev = dg_prev + o_t * H
    p_dg = dg + o_t * H
    p_dq = dq + o_t[:, None] * (H * K) + o_k[None, :]

    b_q = tl.load(p_q, mask=m_tk, other=0.0)
    b_v = tl.load(p_v, mask=m_tv, other=0.0)
    b_k = tl.load(p_k, mask=m_tk, other=0.0)
    b_beta = tl.load(p_beta, mask=m_t, other=0.0)
    b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
    b_do = tl.load(p_do, mask=m_tv, other=0.0)
    b_h = tl.load(p_h, mask=m_h, other=0.0)

    m_s = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_m = tl.where(m_s, exp2(tl.where(m_s, b_g[:, None] - b_g[None, :], 0.0)), 0.0)
    b_k = (b_k * b_beta[:, None]).to(b_k.dtype)

    b_ds = tl.dot(b_do.to(b_v.dtype), tl.trans(b_v)) * b_m
    b_g_exp_q = tl.where(m_t, exp2(b_g), 0.0)
    b_dq = tl.dot(b_do, b_h.to(b_do.dtype)) * b_g_exp_q[:, None]
    b_dg = tl.sum(b_dq * b_q, axis=1) + tl.load(p_dg_prev, mask=m_t, other=0.0)
    b_dq += tl.dot(b_ds.to(b_k.dtype), b_k)

    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_tk)
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_t)


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=runtime.get_tuned_config("mesa_net_h_kv_bwd_intra_kernel") or _H_KV_INTRA_CONFIGS,
    key=["H", "K", "V", "BT", "BK", "BV"],
    prune_configs_by={"early_config_prune": prune_hopper_flagtree_bk64_configs},
    **runtime.autotune_cache_kwargs(),
)
@triton.jit(do_not_specialize=["T"])
def chunk_mesa_net_h_kv_bwd_intra_kernel(
    q_star,
    k,
    v,
    beta,
    h_kv,
    g,
    do,
    dh_kv,
    dq,
    dk_beta,
    dg,
    dv,
    cu_seqlens,
    chunk_indices,
    B: tl.constexpr,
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

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T

    v += (bos * H + i_h) * V
    do += (bos * H + i_h) * V
    h_kv += (i_tg * H + i_h).to(tl.int64) * (K * V)
    dh_kv += (i_tg * H + i_h).to(tl.int64) * (K * V)
    q_star += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    beta += bos * H + i_h
    g += bos * H + i_h
    dg += bos * H + i_h
    dq += (bos * H + i_h) * K
    dk_beta += (bos * H + i_h) * K
    dv += (bos * H + i_h) * V

    b_dg_last = tl.zeros([1], dtype=tl.float32)
    b_dg = tl.zeros([BT], dtype=tl.float32)

    o_k = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    m_tk = m_t[:, None] & (o_k[None, :] < K)
    m_tv = m_t[:, None] & (o_v[None, :] < V)
    m_h = (o_v[:, None] < V) & (o_k[None, :] < K)
    p_q = q_star + o_t[:, None] * (H * K) + o_k[None, :]
    p_k = k + o_t[:, None] * (H * K) + o_k[None, :]
    p_v = v + o_t[:, None] * (H * V) + o_v[None, :]
    p_g = g + o_t * H
    p_beta = beta + o_t * H
    p_do = do + o_t[:, None] * (H * V) + o_v[None, :]
    p_h = h_kv + o_v[:, None] + o_k[None, :] * V
    p_dh = dh_kv + o_v[:, None] + o_k[None, :] * V

    b_q = tl.load(p_q, mask=m_tk, other=0.0)
    b_k = tl.load(p_k, mask=m_tk, other=0.0)
    b_v = tl.load(p_v, mask=m_tv, other=0.0)
    b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
    b_beta = tl.load(p_beta, mask=m_t, other=0.0)
    b_do = tl.load(p_do, mask=m_tv, other=0.0)
    b_h = tl.load(p_h, mask=m_h, other=0.0)
    b_dh = tl.load(p_dh, mask=m_h, other=0.0)
    last_idx = tl.minimum(i_t * BT + BT, T) - 1
    b_g_last = tl.load(g + last_idx * H).to(tl.float32)

    # h_kv is bf16 while dh_kv may be fp16; accumulate in fp32 to avoid overflow
    b_dg_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32))
    b_dg_last *= exp2(b_g_last)

    m_s = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_m = tl.where(m_s, exp2(tl.where(m_s, b_g[:, None] - b_g[None, :], 0.0)), 0.0)
    b_k = (b_k * b_beta[:, None]).to(b_k.dtype)
    b_s = tl.dot(b_q, tl.trans(b_k)) * b_m

    b_ds = tl.dot(b_do.to(b_v.dtype), tl.trans(b_v))
    b_dm = tl.where(tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :], b_s * b_ds, 0.0)

    b_dg += tl.sum(b_dm, axis=1)
    b_dg -= tl.sum(b_dm, axis=0)

    b_g_exp_q = tl.where(m_t, exp2(b_g), 0.0)
    b_g_exp_k = tl.where(m_t, exp2(-b_g + b_g_last), 0.0)
    b_ds = b_ds * b_m
    b_dq = tl.dot(b_do, b_h.to(b_do.dtype)) * b_g_exp_q[:, None]
    b_dk = tl.dot(b_v, b_dh.to(b_v.dtype)) * b_g_exp_k[:, None]
    b_dg_last += tl.sum(b_dk * b_k)
    b_dg -= tl.sum(b_dk * b_k, axis=1)
    b_dg += tl.sum(b_dq * b_q, axis=1)
    b_dq += tl.dot(b_ds.to(b_k.dtype), b_k)
    b_dv = tl.dot(b_k, tl.trans(b_dh).to(b_k.dtype)) * b_g_exp_k[:, None] + tl.dot(
        tl.trans(b_s.to(b_do.dtype)), b_do
    )
    b_dk += tl.dot(tl.trans(b_ds.to(b_q.dtype)), b_q)

    b_dg = tl.where(o_t < last_idx, b_dg, b_dg + b_dg_last)
    p_dq = dq + o_t[:, None] * (H * K) + o_k[None, :]
    p_dk = dk_beta + o_t[:, None] * (H * K) + o_k[None, :]
    p_dv = dv + o_t[:, None] * (H * V) + o_v[None, :]
    p_dg = dg + o_t * H
    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_tk)
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_tk)
    tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_tv)
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_t)


def chunk_mesa_net_h_kv_bwd_intra_separate_fn(
    q_star: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    h_kv: torch.Tensor,
    dh_kv: torch.Tensor,
    g: torch.Tensor,
    do: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-kernel split path for devices with smaller shared memory."""
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    BK = max(triton.next_power_of_2(K), 16)
    BV = max(triton.next_power_of_2(V), 16)
    dq = torch.empty_like(q_star, dtype=torch.float32)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dg = torch.empty_like(g)
    grid = (NT, B * H)
    chunk_mesa_net_h_kv_bwd_intra_kernel_dkv[grid](
        q_star=q_star,
        k=k,
        v=v,
        beta=beta,
        h_kv=h_kv,
        g=g,
        do=do,
        dh_kv=dh_kv,
        dk_beta=dk,
        dg=dg,
        dv=dv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
    )
    dg_final = torch.empty_like(dg)
    chunk_mesa_net_h_kv_bwd_intra_kernel_dq[grid](
        q_star=q_star,
        k=k,
        v=v,
        beta=beta,
        h_kv=h_kv,
        g=g,
        do=do,
        dg=dg_final,
        dg_prev=dg,
        dq=dq,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
    )
    return dq, dk, dv, dg_final


def chunk_mesa_net_h_kv_bwd_intra_fn(
    q_star: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    h_kv: torch.Tensor,
    dh_kv: torch.Tensor,
    g: torch.Tensor,
    do: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute intra-chunk dq, dk_beta, dv, and dg from the H_kv output projection."""
    if not check_shared_mem():
        return chunk_mesa_net_h_kv_bwd_intra_separate_fn(
            q_star=q_star,
            k=k,
            v=v,
            beta=beta,
            h_kv=h_kv,
            dh_kv=dh_kv,
            g=g,
            do=do,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    BK = max(triton.next_power_of_2(K), 16)
    BV = max(triton.next_power_of_2(V), 16)
    dq = torch.empty_like(q_star, dtype=torch.float32)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dg = torch.empty_like(g)
    grid = (NT, B * H)
    chunk_mesa_net_h_kv_bwd_intra_kernel[grid](
        q_star=q_star,
        k=k,
        v=v,
        beta=beta,
        h_kv=h_kv,
        g=g,
        do=do,
        dh_kv=dh_kv,
        dq=dq,
        dk_beta=dk,
        dg=dg,
        dv=dv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
    )
    return dq, dk, dv, dg
