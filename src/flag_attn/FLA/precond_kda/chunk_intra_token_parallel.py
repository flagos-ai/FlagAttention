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

"""Token-parallel asymmetric intra-subchunk diagonal kernel for Preconditioned KDA."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import _is_ascend_backend, autotune_cache_kwargs, exp2


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=(
        [triton.Config({"BH": 1}, num_warps=4)]
        if _is_ascend_backend()
        else [
            triton.Config({"BH": BH}, num_warps=nw)
            for BH in [1, 2, 4, 8]
            for nw in [1, 2, 4, 8]
        ]
    ),
    key=["K", "H"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T", "N"])
def chunk_precond_kda_fwd_kernel_intra_token_parallel(
    q,
    k,
    k_precond,
    g,
    beta,
    Aqk,
    Akk,
    scale,
    cu_seqlens,
    N,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BH: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Compute diagonal sub-chunk blocks of asymmetric Aqk and Akk."""
    i_tg0, i_hg = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    n_tg = tl.num_programs(0).to(tl.int64)
    total_T = T if IS_VARLEN else (N * T)
    BK: tl.constexpr = triton.next_power_of_2(K)
    o_h = tl.arange(0, BH)
    o_k = tl.arange(0, BK)
    o_hh = i_hg * BH + o_h
    m_h = o_hh < H
    m_k = o_k < K
    m_hk = m_h[:, None] & m_k[None, :]

    for i_tg in range(i_tg0, total_T, n_tg):
        if IS_VARLEN:
            left, right = 0, N
            for _ in range(20):
                if left < right:
                    mid = (left + right) // 2
                    if i_tg < tl.load(cu_seqlens + mid + 1).to(tl.int32):
                        right = mid
                    else:
                        left = mid + 1
            i_n = left
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T_seq = eos - bos
            i_t = i_tg - bos
        else:
            bos = (i_tg // T) * T
            T_seq = T
            i_t = i_tg % T

        if i_t < T_seq:
            i_c = i_t // BT
            i_s = (i_t % BT) // BC
            i_tc = i_c * BT
            i_ts = i_tc + i_s * BC

            q_cur = q + bos * H * K
            k_cur = k + bos * H * K
            kp_cur = k_precond + bos * H * K
            g_cur = g + bos * H * K
            Aqk_cur = Aqk + bos * H * BT
            Akk_cur = Akk + bos * H * BC
            beta_cur = beta + bos * H

            p_q = q_cur + i_t * H * K + o_hh[:, None] * K + o_k[None, :]
            p_k = k_cur + i_t * H * K + o_hh[:, None] * K + o_k[None, :]
            p_g = g_cur + i_t * H * K + o_hh[:, None] * K + o_k[None, :]
            p_beta = beta_cur + i_t * H + o_hh

            b_q = tl.load(p_q, mask=m_hk, other=0.0).to(tl.float32)
            b_k = tl.load(p_k, mask=m_hk, other=0.0).to(tl.float32)
            b_g = tl.load(p_g, mask=m_hk, other=0.0).to(tl.float32)
            b_k = b_k * tl.load(p_beta, mask=m_h, other=0.0).to(tl.float32)[:, None]

            for j in range(i_ts, min(i_t + 1, min(T_seq, i_ts + BC))):
                p_kpj = kp_cur + j * H * K + o_hh[:, None] * K + o_k[None, :]
                p_gj = g_cur + j * H * K + o_hh[:, None] * K + o_k[None, :]
                b_kpj = tl.load(p_kpj, mask=m_hk, other=0.0).to(tl.float32)
                b_gj = tl.load(p_gj, mask=m_hk, other=0.0).to(tl.float32)

                b_kpgj = tl.where(m_k[None, :], b_kpj * exp2(b_g - b_gj), 0.0)
                b_Aqk = tl.sum(b_q * b_kpgj, axis=1) * scale
                b_Akk = tl.sum(b_k * b_kpgj, axis=1) * tl.where(j < i_t, 1.0, 0.0)

                tl.store(Aqk_cur + i_t * H * BT + o_hh * BT + j % BT, b_Aqk.to(Aqk.dtype.element_ty), mask=m_h)
                tl.store(Akk_cur + i_t * H * BC + o_hh * BC + (j - i_ts), b_Akk.to(Akk.dtype.element_ty), mask=m_h)


def chunk_precond_kda_fwd_intra_token_parallel(
    q: torch.Tensor,
    k: torch.Tensor,
    k_precond: torch.Tensor,
    gk: torch.Tensor,
    beta: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    sub_chunk_size: int = 16,
):
    """Write diagonal blocks of Aqk and Akk in-place (token-parallel)."""
    B, T, H, K = q.shape
    N = len(cu_seqlens) - 1 if cu_seqlens is not None else B
    BT = chunk_size
    BC = sub_chunk_size

    if B * T > 0:
        # Cap grid[0] on Ascend to stay well under the 65535 coreDim launch limit.
        grid0 = min(B * T, 256) if _is_ascend_backend() else B * T
        chunk_precond_kda_fwd_kernel_intra_token_parallel[lambda meta: (grid0, triton.cdiv(H, meta["BH"]))](
            q=q,
            k=k,
            k_precond=k_precond,
            g=gk,
            beta=beta,
            Aqk=Aqk,
            Akk=Akk,
            scale=scale,
            cu_seqlens=cu_seqlens,
            N=N,
            T=T,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
        )
    return Aqk, Akk
