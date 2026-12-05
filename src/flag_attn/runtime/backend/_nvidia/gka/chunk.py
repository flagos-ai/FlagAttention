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

"""NVIDIA-optimized chunked GKA (`chunk_gka`) with Hopper TLE WGMMA and q_mix fusion."""

from __future__ import annotations

import torch

from flag_attn.FLA.cumsum import chunk_local_cumsum
from flag_attn.FLA.gka.chunk import check_gka_inputs
from flag_attn.FLA.gka.chunk_solve_bwd import chunk_gka_solve_bwd
from flag_attn.FLA.gka.simple_gla import (
    RCP_LN2,
    chunk_simple_gla,
    gka_chunk_bwd_dh,
    gka_chunk_fwd_h,
    gka_chunk_fwd_o,
)
from flag_attn.FLA.index import prepare_chunk_indices
from flag_attn.utils import input_guard

from .chunk_solve_fwd_hopper import nv_chunk_gka_solve_fwd


class _NVChunkGKASolveFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        gk: torch.Tensor | None,
        ridge_ratio: float,
        num_iter: int,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        cu_seqlens: torch.LongTensor | None,
        cu_seqlens_cpu: torch.LongTensor | None,
    ):
        chunk_size = 64
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None
            else None
        )
        gk_cs = (
            chunk_local_cumsum(
                gk,
                chunk_size=chunk_size,
                scale=RCP_LN2,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )
            if gk is not None
            else None
        )
        h, ht = gka_chunk_fwd_h(
            k=k,
            v=k,
            g=gk_cs,
            h0=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        )
        x, _, fro = nv_chunk_gka_solve_fwd(
            q=q,
            k=k,
            h=h,
            gk=gk_cs,
            ridge_ratio=ridge_ratio,
            num_iter=num_iter,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            return_x=True,
            return_q_mix=False,
            return_fro=True,
        )
        ctx.save_for_backward(k, x, fro, gk_cs, initial_state, chunk_indices)
        ctx.gk_dtype = gk.dtype if gk is not None else None
        ctx.chunk_size = chunk_size
        ctx.ridge_ratio = ridge_ratio
        ctx.num_iter = num_iter
        ctx.cu_seqlens = cu_seqlens
        return x, ht

    @staticmethod
    @input_guard
    def backward(ctx, dx: torch.Tensor, dht: torch.Tensor | None):
        k, x, fro, gk_cs, initial_state, chunk_indices = ctx.saved_tensors
        chunk_size, cu_seqlens = ctx.chunk_size, ctx.cu_seqlens
        h, _ = gka_chunk_fwd_h(
            k=k,
            v=k,
            g=gk_cs,
            h0=initial_state,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        )
        dq, _, _ = nv_chunk_gka_solve_fwd(
            q=dx,
            k=k,
            h=h,
            gk=gk_cs,
            fro=fro,
            ridge_ratio=ctx.ridge_ratio,
            num_iter=ctx.num_iter,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            return_x=True,
            return_q_mix=False,
            return_fro=False,
        )
        dh, dh0 = gka_chunk_bwd_dh(
            q=dq,
            k=k,
            v=k,
            do=x,
            h0=initial_state,
            dht=-dht if dht is not None else None,
            scale=1.0,
            g=gk_cs,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        )
        dk, dg, dh0_lamb = chunk_gka_solve_bwd(
            k=k,
            x=x,
            dq=dq,
            h=h,
            dh=dh,
            fro=fro,
            gk=gk_cs,
            ridge_ratio=ctx.ridge_ratio,
            output_dh0=initial_state is not None,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
        dgk = None
        if dg is not None:
            dgk = chunk_local_cumsum(
                dg,
                chunk_size=chunk_size,
                reverse=True,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            ).to(ctx.gk_dtype)
        if dh0 is not None:
            dh0 = -dh0 + dh0_lamb
        return dq, dk, dgk, None, None, dh0, None, None, None


@input_guard
def _chunk_gka_infer_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    gk: torch.Tensor | None,
    alpha: torch.Tensor | None,
    scale: float,
    ridge_ratio: float,
    num_iter: int,
    h_kk0: torch.Tensor | None,
    h_kv0: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None,
    cu_seqlens_cpu: torch.LongTensor | None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Fused inference path: single cumsum for tied gates, fused q_mix, zero x/fro HBM writes."""
    chunk_size = 64
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        if cu_seqlens is not None
        else None
    )

    gk_cs = (
        chunk_local_cumsum(
            gk,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        if gk is not None
        else None
    )
    if g is gk:
        g_cs = gk_cs
    elif g is not None:
        g_cs = chunk_local_cumsum(
            g,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
    else:
        g_cs = None

    h_kk_chunks, h_kk_final = gka_chunk_fwd_h(
        k=k,
        v=k,
        g=gk_cs,
        h0=h_kk0,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    _, q_mix, _ = nv_chunk_gka_solve_fwd(
        q=q,
        k=k,
        h=h_kk_chunks,
        gk=gk_cs,
        alpha=alpha,
        ridge_ratio=ridge_ratio,
        num_iter=num_iter,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        return_x=False,
        return_q_mix=True,
        return_fro=False,
    )
    h_kv_chunks, h_kv_final = gka_chunk_fwd_h(
        k=k,
        v=v,
        g=g_cs,
        h0=h_kv0,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    o = gka_chunk_fwd_o(
        q=q_mix,
        k=k,
        v=v,
        h=h_kv_chunks,
        g=g_cs,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    final_state = (h_kk_final, h_kv_final) if output_final_state else None
    return o.to(q.dtype), final_state


@torch.compiler.disable
def chunk_gka(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    alpha: torch.Tensor | None = None,
    scale: float | None = None,
    ridge_ratio: float = 0.02,
    num_iter: int = 30,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """NVIDIA-optimized chunked Gated KalmaNet (GKA)."""
    h_kk0, h_kv0, scale = check_gka_inputs(q, k, v, g, gk, alpha, scale, num_iter, initial_state, cu_seqlens)

    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, g, gk, alpha, h_kk0, h_kv0)
    )
    if not needs_grad:
        return _chunk_gka_infer_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            gk=gk,
            alpha=alpha,
            scale=scale,
            ridge_ratio=ridge_ratio,
            num_iter=num_iter,
            h_kk0=h_kk0,
            h_kv0=h_kv0,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )

    x, h_kk = _NVChunkGKASolveFunction.apply(
        q,
        k,
        gk,
        ridge_ratio,
        num_iter,
        h_kk0,
        output_final_state,
        cu_seqlens,
        cu_seqlens_cpu,
    )
    q_mix = x if alpha is None else (q + alpha[..., None] * (x - q)).to(q.dtype)
    o, h_kv = chunk_simple_gla(
        q=q_mix,
        k=k,
        v=v,
        g=g,
        scale=scale,
        initial_state=h_kv0,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    final_state = (h_kk, h_kv) if output_final_state else None
    return o, final_state
