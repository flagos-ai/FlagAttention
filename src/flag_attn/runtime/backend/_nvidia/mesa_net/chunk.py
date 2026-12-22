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

"""NVIDIA-optimized chunked MesaNet (`chunk_mesa_net`) with Hopper TLE WGMMA CG solver."""

from __future__ import annotations

import torch

from flag_attn.FLA.index import prepare_chunk_indices
from flag_attn.FLA.mesa_net.chunk import _rescale, _upstream_grad_scale, check_mesa_net_inputs
from flag_attn.FLA.mesa_net.chunk_h import chunk_mesa_bwd_dh, chunk_mesa_fwd_h
from flag_attn.FLA.mesa_net.chunk_h_kk_intra_bwd import chunk_mesa_net_h_kk_bwd_intra_fn
from flag_attn.FLA.mesa_net.chunk_h_kv_intra_bwd import chunk_mesa_net_h_kv_bwd_intra_fn
from flag_attn.FLA.mesa_net.l2norm import l2norm_bwd, l2norm_fwd
from flag_attn.FLA.mesa_net.utils import RCP_LN2, mesa_chunk_local_cumsum as chunk_local_cumsum
from flag_attn.utils import input_guard

from .chunk_cg_solver_hopper import nv_chunk_mesa_cg


class _NVChunkMesaNetFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    def forward(
        ctx,
        q,
        k,
        v,
        g,
        beta,
        lamb,
        cu_seqlens,
        cu_seqlens_cpu,
        max_CG_iteration,
        h_kk_init,
        h_kv_init,
        output_final_state,
        use_qk_l2norm_in_kernel,
    ):
        chunk_size = 64
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None
            else None
        )

        ctx.q_dtype, ctx.k_dtype, ctx.g_dtype = q.dtype, k.dtype, g.dtype
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q, output_dtype=torch.float16)
            k, k_rstd = l2norm_fwd(k, output_dtype=torch.float16)
            q_saved = q
        else:
            q_rstd, k_rstd = None, None
            q_saved = None
            k = k.to(torch.float16)

        g_cumsum = chunk_local_cumsum(
            g,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        h_kk, h_kv, h_kk_final, h_kv_final = chunk_mesa_fwd_h(
            k=k,
            v=v,
            g=g_cumsum,
            beta=beta,
            h_init=h_kk_init,
            h_kv_init=h_kv_init,
            output_final_state=output_final_state,
            states_in_fp32=False,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            cast_k_to_fp16=False,
        )
        q_star, o = nv_chunk_mesa_cg(
            q=q,
            k=k,
            v=v,
            h=h_kk,
            h_kv=h_kv,
            g_local_cumsum=g_cumsum,
            beta=beta,
            lamb=lamb,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            max_CG_iteration=max_CG_iteration,
            output_dtype=torch.float16,
            chunk_indices=chunk_indices,
            compute_o=True,
            store_q_final=True,
        )
        ctx.max_CG_iteration = max_CG_iteration
        ctx.chunk_size = chunk_size
        ctx.cu_seqlens = cu_seqlens
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.save_for_backward(
            q_saved,
            q_rstd,
            k,
            k_rstd,
            v,
            g_cumsum,
            beta,
            lamb,
            h_kk_init,
            h_kv_init,
            q_star,
            o,
            chunk_indices,
        )
        return o, h_kk_final, h_kv_final

    @staticmethod
    @input_guard
    def backward(ctx, do, dh_kk_final=None, dh_kv_final=None):
        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            beta,
            lamb,
            h_kk_init,
            h_kv_init,
            q_star,
            o,
            chunk_indices,
        ) = ctx.saved_tensors
        if do is None:
            do = torch.zeros_like(o)

        scale = _upstream_grad_scale(do, dh_kk_final, dh_kv_final)
        do, dh_kk_final, dh_kv_final = (_rescale(x, scale) for x in (do, dh_kk_final, dh_kv_final))

        chunk_size = ctx.chunk_size
        cu_seqlens = ctx.cu_seqlens
        h_kk, h_kv, _, _ = chunk_mesa_fwd_h(
            k=k,
            v=v,
            g=g,
            beta=beta,
            h_init=h_kk_init,
            h_kv_init=h_kv_init,
            output_final_state=False,
            states_in_fp32=False,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        )
        dh_kv, dh0_kv = chunk_mesa_bwd_dh(
            q=q_star,
            k=k,
            v=v,
            g=g,
            do=do,
            h0=h_kv_init,
            dht=dh_kv_final,
            states_in_fp32=False,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            scale=1.0,
            chunk_indices=chunk_indices,
        )
        dq, dk_beta, dv, dg = chunk_mesa_net_h_kv_bwd_intra_fn(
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
        dq, _ = nv_chunk_mesa_cg(
            q=dq,
            k=k,
            v=None,
            h=h_kk,
            h_kv=None,
            g_local_cumsum=g,
            beta=beta,
            lamb=lamb,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            max_CG_iteration=ctx.max_CG_iteration,
            output_dtype=torch.float16,
            chunk_indices=chunk_indices,
            compute_o=False,
            store_q_final=True,
        )
        dh_kk, dh0_kk = chunk_mesa_bwd_dh(
            q=dq,
            k=k,
            v=k,
            g=g,
            do=q_star,
            h0=h_kk_init,
            dht=-dh_kk_final if dh_kk_final is not None else None,
            states_in_fp32=False,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            scale=1.0,
            chunk_indices=chunk_indices,
        )
        dk, dg2, dlamb, dbeta = chunk_mesa_net_h_kk_bwd_intra_fn(
            k=k,
            g=g,
            beta=beta,
            h=h_kk,
            dh=dh_kk,
            dk_beta=dk_beta,
            q_star=q_star,
            dq=dq,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
        dg.add_(dg2)
        dg = chunk_local_cumsum(
            dg,
            chunk_size=chunk_size,
            reverse=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        ).to(g)
        if dh0_kk is not None:
            dh0_kk = -dh0_kk

        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)

        inv_scale = scale.reciprocal()
        dq, dk = _rescale(dq, inv_scale, ctx.q_dtype), _rescale(dk, inv_scale, ctx.k_dtype)
        dv = _rescale(dv, inv_scale, v.dtype)
        dg = _rescale(dg, inv_scale, ctx.g_dtype)
        dbeta, dlamb, dh0_kk, dh0_kv = (_rescale(x, inv_scale) for x in (dbeta, dlamb, dh0_kk, dh0_kv))
        return dq, dk, dv, dg, dbeta.to(beta), dlamb.to(lamb), None, None, None, dh0_kk, dh0_kv, None, None


@input_guard
def _nv_chunk_mesa_net_infer_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    cu_seqlens_cpu: torch.LongTensor | None,
    max_CG_iteration: int,
    h_kk_init: torch.Tensor | None,
    h_kv_init: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    chunk_size = 64
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        if cu_seqlens is not None
        else None
    )
    if use_qk_l2norm_in_kernel:
        q, _ = l2norm_fwd(q, output_dtype=torch.float16)
        k, _ = l2norm_fwd(k, output_dtype=torch.float16)
        cast_k = False
    else:
        # Both fwd_h and Hopper/portable CG solvers cast q/k to fp16 in-kernel, saving HBM copies
        cast_k = True

    g_cumsum = chunk_local_cumsum(
        g,
        chunk_size=chunk_size,
        scale=RCP_LN2,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    h_kk, h_kv, h_kk_final, h_kv_final = chunk_mesa_fwd_h(
        k=k,
        v=v,
        g=g_cumsum,
        beta=beta,
        h_init=h_kk_init,
        h_kv_init=h_kv_init,
        output_final_state=output_final_state,
        states_in_fp32=False,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        cast_k_to_fp16=cast_k,
    )
    _, o = nv_chunk_mesa_cg(
        q=q,
        k=k,
        v=v,
        h=h_kk,
        h_kv=h_kv,
        g_local_cumsum=g_cumsum,
        beta=beta,
        lamb=lamb,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        max_CG_iteration=max_CG_iteration,
        chunk_indices=chunk_indices,
        compute_o=True,
        store_q_final=False,
    )
    return o, h_kk_final, h_kv_final


@torch.compiler.disable
def chunk_mesa_net(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    h_kk_init: torch.Tensor | None = None,
    h_kv_init: torch.Tensor | None = None,
    output_final_state: bool = False,
    max_CG_iteration: int = 30,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """NVIDIA-optimized chunked MesaNet forward and backward."""
    check_mesa_net_inputs(q, k, v, g, beta, lamb, h_kk_init, h_kv_init, max_CG_iteration, cu_seqlens)

    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, g, beta, lamb, h_kk_init, h_kv_init)
    )
    if not needs_grad:
        return _nv_chunk_mesa_net_infer_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            lamb=lamb,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            max_CG_iteration=max_CG_iteration,
            h_kk_init=h_kk_init,
            h_kv_init=h_kv_init,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

    o, final_state_kk, final_state_kv = _NVChunkMesaNetFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        lamb,
        cu_seqlens,
        cu_seqlens_cpu,
        max_CG_iteration,
        h_kk_init,
        h_kv_init,
        output_final_state,
        use_qk_l2norm_in_kernel,
    )
    return o, final_state_kk, final_state_kv
