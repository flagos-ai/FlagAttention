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

"""T-Head PPU-ZW810E tuned parallel PaTH Attention implementation.

On PPU-ZW810E (64 SMs, 256 KB SMEM), ``BT=64, BS=64, num_warps=8, num_stages=2`` eliminates
register spilling in the inter-chunk forward pass (2.2x faster inter-chunk at D=128) and doubles
CTA wave parallelism across SMs.
"""

from __future__ import annotations

import torch

from flag_attn.FLA.cumsum import chunk_global_cumsum
from flag_attn.FLA.path_attn.cumprod_householder_bwd import chunk_cumprod_householder_bwd_fn
from flag_attn.FLA.path_attn.cumprod_householder_fwd import chunk_cumprod_householder_fwd_fn
from flag_attn.FLA.path_attn.intra_chunk_preprocess_bwd import intra_chunk_preprocess_bwd_fn
from flag_attn.FLA.path_attn.intra_chunk_preprocess_bwd_prepare import intra_chunk_preprocess_bwd_prepare_fn
from flag_attn.FLA.path_attn.intra_chunk_preprocess_fwd import intra_chunk_preprocess_fwd_fn
from flag_attn.FLA.path_attn.parallel import (
    _gqa_sum_reduce,
    _validate_path_attn_inputs,
    parallel_attn_bwd_preprocess,
)
from flag_attn.FLA.path_attn.parallel_path_bwd_inter_dkv import parallel_path_bwd_dkv_fn
from flag_attn.FLA.path_attn.parallel_path_bwd_inter_dqh import parallel_path_bwd_dq_fn
from flag_attn.FLA.path_attn.parallel_path_bwd_intra import parallel_path_bwd_intra_chunk_fn
from flag_attn.FLA.path_attn.parallel_path_fwd import parallel_path_fwd_fn
from flag_attn.FLA.path_attn.prepare_k_cache import prepare_k_cache_fn
from flag_attn.FLA.path_attn.solve_tril import chunk_kkt_solve_tril_fwd
from flag_attn.FLA.path_attn.transform_q import transform_q_fwd_fn
from flag_attn.utils import input_guard


class _THeadParallelPATHAttentionFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        beta: torch.Tensor,
        g: torch.Tensor | None,
        scale: float,
        cu_seqlens: torch.LongTensor | None,
        use_cache: bool = False,
    ):
        g_cumsum = chunk_global_cumsum(g, cu_seqlens=cu_seqlens, output_dtype=torch.float32) if g is not None else None
        K = q.shape[-1]
        V = v.shape[-1]
        # PPU-ZW810E: BT=64, BS=64, num_warps=8 avoids register spills at D=128 while BT=128 wins at D<=64.
        BT = 64 if max(K, V) >= 128 else 128
        BS = 64
        S_F = 512 if q.shape[1] >= 4096 else 256

        A = chunk_kkt_solve_tril_fwd(
            w=w,
            beta=beta,
            cu_seqlens=cu_seqlens,
            chunk_size=BS,
            output_dtype=w.dtype,
        )
        q_new, k_new, w1_16, w2_16, o, L, M = intra_chunk_preprocess_fwd_fn(
            q=q,
            k=k,
            v=v,
            w=w,
            beta=beta,
            g_cumsum=g_cumsum,
            A=A,
            scale=scale,
            BT=BS,
            cu_seqlens=cu_seqlens,
        )

        use_superchunk = q.shape[1] > S_F or (use_cache and q.shape[1] > BS)
        if use_superchunk:
            k_large, _, hc_whole = chunk_cumprod_householder_fwd_fn(
                k=k_new,
                w1=w1_16,
                w2=w2_16,
                S=S_F,
                BT=BS,
                cu_seqlens=cu_seqlens,
                store_suffix=False,
            )
        else:
            k_large, hc_whole = None, None

        o, L = parallel_path_fwd_fn(
            q=q_new,
            k=k_new,
            k_large=k_large,
            v=v,
            L=L,
            w1=w1_16,
            w2=w2_16,
            hc_whole=hc_whole,
            M=M,
            o=o,
            g_cumsum=g_cumsum,
            scale=scale,
            cu_seqlens=cu_seqlens,
            BT=BT,
            BS=BS,
            S=S_F,
            num_warps=8 if max(K, V) >= 64 else 4,
            num_stages=2 if max(K, V) >= 64 else 1,
        )
        k_cache = prepare_k_cache_fn(
            k=k_new,
            w1=w1_16,
            w2=w2_16,
            cu_seqlens=cu_seqlens,
            BS=BS,
            use_cache=use_cache,
            k_large=k_large,
            hc_whole=hc_whole,
            S=S_F,
        )
        ctx.save_for_backward(q, k, v, w, g_cumsum, o, beta, L, A)
        ctx.scale = scale
        ctx.cu_seqlens = cu_seqlens
        ctx.BT = BT
        ctx.BS = BS
        return o, k_cache

    @staticmethod
    @input_guard
    def backward(ctx, do: torch.Tensor, dk_new: torch.Tensor | None):
        del dk_new
        q, k, v, w, g_cumsum, o, beta, L, A = ctx.saved_tensors
        BT = ctx.BT
        BS = ctx.BS
        S = 256 if q.shape[1] <= 4096 else 512
        cu_seqlens = ctx.cu_seqlens
        delta = parallel_attn_bwd_preprocess(o, do)

        q_new, k_new, h, dA_local, dv, dg_cumsum = intra_chunk_preprocess_bwd_prepare_fn(
            q=q,
            k=k,
            v=v,
            w=w,
            beta=beta,
            g_cumsum=g_cumsum,
            A=A,
            L=L,
            D=delta,
            do=do,
            scale=ctx.scale,
            cu_seqlens=cu_seqlens,
            return_h=False,
        )
        w_fp16 = w.to(torch.float16)
        h_fp16 = h.to(torch.float16)
        k_new_large, hc_suffix, hc_whole = chunk_cumprod_householder_fwd_fn(
            k=k_new,
            w1=w_fp16,
            w2=h_fp16,
            S=S,
            BT=BS,
            cu_seqlens=cu_seqlens,
            store_suffix=True,
        )
        q_new_large = transform_q_fwd_fn(
            q=q_new,
            w1=w_fp16,
            w2=h_fp16,
            hc_whole=hc_whole,
            cu_seqlens=cu_seqlens,
            BT=BT,
            BS=BS,
            S=S,
        )
        w_q = w.to(q.dtype)
        h_q = h.to(q.dtype)
        A_q = A.to(q.dtype)

        dk, dv, dg_cumsum = parallel_path_bwd_dkv_fn(
            q=q_new_large,
            k=k_new_large,
            v=v,
            g_cumsum=g_cumsum,
            do=do,
            dv=dv,
            dg_cumsum=dg_cumsum,
            hc_whole=hc_whole,
            scale=ctx.scale,
            cu_seqlens=cu_seqlens,
            L=L,
            D=delta,
            S=S,
            BT=BT,
            BS=BS,
        )
        dq, dhc_whole, dg_cumsum = parallel_path_bwd_dq_fn(
            q=q_new_large,
            k=k_new_large,
            v=v,
            g_cumsum=g_cumsum,
            do=do,
            dg_cumsum=dg_cumsum,
            hc_whole=hc_whole,
            scale=ctx.scale,
            cu_seqlens=cu_seqlens,
            L=L,
            D=delta,
            S=S,
            BT=BT,
            BS=BS,
        )
        dw1, dw2, dk = chunk_cumprod_householder_bwd_fn(
            w1=w_q,
            w2=h_q,
            k=k_new,
            dk=dk,
            hc_suffix=hc_suffix,
            dhc_whole=dhc_whole,
            cu_seqlens=cu_seqlens,
            S=S,
            BT=BS,
        )
        dq, dk, dv, dw1, dw2, dg_cumsum = parallel_path_bwd_intra_chunk_fn(
            q=q_new,
            k=k_new,
            v=v,
            g_cumsum=g_cumsum,
            w1=w_q,
            w2=h_q,
            L=L,
            D=delta,
            scale=ctx.scale,
            dw1=dw1,
            dw2=dw2,
            dq=dq,
            dk=dk,
            dv=dv,
            do=do,
            dg_cumsum=dg_cumsum,
            cu_seqlens=cu_seqlens,
            S=S,
            BT=BS,
        )
        dq, dk, dbeta, dw = intra_chunk_preprocess_bwd_fn(
            q=q,
            k=k,
            w=w_q,
            w2=h_q,
            beta=beta,
            dq=dq,
            dk=dk,
            dw1=dw1,
            dw2=dw2,
            dA_local=dA_local,
            A=A_q,
            L=L,
            D=delta,
            do=do,
            scale=ctx.scale,
            cu_seqlens=cu_seqlens,
        )
        G = q.shape[-2] // k.shape[-2]
        if G > 1:
            dk = _gqa_sum_reduce(dk, G)
            dv = _gqa_sum_reduce(dv, G)
            dw = _gqa_sum_reduce(dw, G)
            dbeta = _gqa_sum_reduce(dbeta, G)
        if dg_cumsum is not None:
            dg_cumsum = chunk_global_cumsum(dg_cumsum, cu_seqlens=cu_seqlens, reverse=True)
        return (
            dq.to(q.dtype),
            dk.to(k.dtype),
            dv.to(v.dtype),
            dw.to(w.dtype),
            dbeta.to(beta.dtype),
            dg_cumsum.to(g_cumsum.dtype) if g_cumsum is not None else None,
            None,
            None,
            None,
        )


def parallel_path_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    use_cache: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """T-Head PPU-ZW810E entry point for parallel PaTH Attention."""
    scale = _validate_path_attn_inputs(q, k, v, w, beta, g, scale, cu_seqlens)
    return _THeadParallelPATHAttentionFunction.apply(
        q,
        k,
        v,
        w,
        beta,
        g,
        scale,
        cu_seqlens,
        use_cache,
    )
