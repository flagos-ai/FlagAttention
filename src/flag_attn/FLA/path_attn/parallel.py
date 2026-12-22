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

"""Public parallel PaTH Attention autograd entrypoint."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.cumsum import chunk_global_cumsum
from flag_attn.FLA.utils import has_shared_memory
from flag_attn.utils import input_guard

from .cumprod_householder_bwd import chunk_cumprod_householder_bwd_fn
from .cumprod_householder_fwd import chunk_cumprod_householder_fwd_fn
from .intra_chunk_preprocess_bwd import intra_chunk_preprocess_bwd_fn
from .intra_chunk_preprocess_bwd_prepare import intra_chunk_preprocess_bwd_prepare_fn
from .intra_chunk_preprocess_fwd import intra_chunk_preprocess_fwd_fn
from .parallel_path_bwd_inter_dkv import parallel_path_bwd_dkv_fn
from .parallel_path_bwd_inter_dqh import parallel_path_bwd_dq_fn
from .parallel_path_bwd_intra import parallel_path_bwd_intra_chunk_fn
from .parallel_path_fwd import parallel_path_fwd_fn
from .prepare_k_cache import prepare_k_cache_fn
from .solve_tril import chunk_kkt_solve_tril_fwd
from .transform_q import transform_q_fwd_fn


@triton.jit
def _parallel_attn_bwd_preprocess_kernel(
    o,
    do,
    delta,
    B: tl.constexpr,
    V: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    o_v = tl.arange(0, B)
    m_v = o_v < V
    b_o = tl.load(o + i_n * V + o_v, mask=m_v, other=0.0).to(tl.float32)
    b_do = tl.load(do + i_n * V + o_v, mask=m_v, other=0.0).to(tl.float32)
    tl.store(delta + i_n, tl.sum(b_o * b_do, axis=0))


def parallel_attn_bwd_preprocess(o: torch.Tensor, do: torch.Tensor) -> torch.Tensor:
    V = o.shape[-1]
    delta = torch.empty_like(o[..., 0], dtype=torch.float32)
    _parallel_attn_bwd_preprocess_kernel[(delta.numel(),)](
        o=o,
        do=do,
        delta=delta,
        B=triton.next_power_of_2(V),
        V=V,
    )
    return delta


def _select_chunk_sizes(device: torch.device) -> tuple[int, int]:
    """Choose ``(BT, BS)`` according to available shared memory."""
    dev_idx = device.index if device.index is not None else 0
    if has_shared_memory(220_000, dev_idx):
        return 128, 64
    if has_shared_memory(160_000, dev_idx):
        return 128, 32
    return 64, 32


def _gqa_sum_reduce(x: torch.Tensor, g: int) -> torch.Tensor:
    if x.ndim == 4:
        B, T, HQ, D = x.shape
        return x.view(B, T, HQ // g, g, D).sum(dim=3)
    B, T, HQ = x.shape
    return x.view(B, T, HQ // g, g).sum(dim=3)


class ParallelPATHAttentionFunction(torch.autograd.Function):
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
        BT, BS = _select_chunk_sizes(q.device)
        if BT == 128:
            S_F = 512 if q.shape[1] >= 4096 else 256
        else:
            S_F = 512 if (q.shape[1] >= 2048 and max(q.shape[-1], v.shape[-1]) >= 128) else 256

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
        S = 256 if (BT == 128 and q.shape[1] <= 4096) else (512 if BT == 128 else 256)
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
            assert dk.dtype == dv.dtype == dw.dtype == dbeta.dtype == torch.float32, "reduction requires float32"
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


def _validate_path_attn_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor | None,
    scale: float | None,
    cu_seqlens: torch.LongTensor | None,
) -> float:
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(
            f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`. "
            "Please flatten variable-length inputs before processing."
        )
    if w.dtype != torch.float32 or beta.dtype != torch.float32:
        raise ValueError("w and beta must be float32 to preserve precision.")
    if g is not None and g.dtype != torch.float32:
        raise ValueError("g must be float32 to preserve precision.")
    if q.shape[-1] not in (16, 32, 64, 128):
        raise ValueError(f"Unsupported head_dim K={q.shape[-1]}; expected one of (16, 32, 64, 128).")
    if v.shape[-1] not in (16, 32, 64, 128):
        raise ValueError(f"Unsupported head_dim V={v.shape[-1]}; expected one of (16, 32, 64, 128).")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("q and k must have the same head_dim.")
    if k.shape != w.shape:
        raise ValueError("k and w must have the same shape.")
    if beta.shape[:3] != k.shape[:3]:
        raise ValueError("beta must have the same [B, T, H] shape as k.")
    if g is not None and g.shape[:3] != q.shape[:3]:
        raise ValueError("g must have the same [B, T, HQ] shape as q.")
    if q.shape[-2] % k.shape[-2] != 0:
        raise ValueError("Number of query heads HQ must be divisible by key heads H.")
    if cu_seqlens is not None and cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError("cu_seqlens must be int32 or int64.")
    return scale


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
    r"""Parallel PaTH Attention with accumulating Householder transformations.

    Args:
        q: Queries of shape ``[B, T, HQ, K]``.
        k: Keys of shape ``[B, T, H, K]``.
        v: Values of shape ``[B, T, H, V]``.
        w: Householder unit vectors of shape ``[B, T, H, K]`` (FP32).
        beta: Householder reflection scales of shape ``[B, T, H]`` (FP32).
        g: Optional log-forgetting gate of shape ``[B, T, HQ]`` (FP32).
        scale: Attention logit scale; defaults to ``K ** -0.5``.
        cu_seqlens: Optional cumulative sequence lengths ``[N + 1]`` for packed varlen inputs (requires ``B == 1``).
        use_cache: If ``True``, also return transformed ``k_cache`` of shape ``[B, T, H, K]``.

    Returns:
        ``(o, k_cache)`` where ``o`` has shape ``[B, T, HQ, V]`` and ``k_cache`` is ``None`` unless ``use_cache=True``.
    """
    scale = _validate_path_attn_inputs(q, k, v, w, beta, g, scale, cu_seqlens)
    return ParallelPATHAttentionFunction.apply(q, k, v, w, beta, g, scale, cu_seqlens, use_cache)


parallel_path_attention = parallel_path_attn
