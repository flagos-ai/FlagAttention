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

"""Chunked MesaNet forward and implicit-differentiation backward implementation."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices
from flag_attn.utils import input_guard

from .chunk_cg_solver_bwd import chunk_mesa_cg_bwd
from .chunk_cg_solver_fwd import chunk_mesa_cg_fwd
from .chunk_h import chunk_mesa_bwd_dh, chunk_mesa_fwd_h
from .chunk_h_kk_intra_bwd import chunk_mesa_net_h_kk_bwd_intra_fn
from .chunk_h_kv_intra_bwd import chunk_mesa_net_h_kv_bwd_intra_fn
from .l2norm import l2norm_bwd, l2norm_fwd
from .utils import RCP_LN2, mesa_chunk_local_cumsum as chunk_local_cumsum


def check_mesa_net_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    h_kk_init: torch.Tensor | None,
    h_kv_init: torch.Tensor | None,
    max_CG_iteration: int,
    cu_seqlens: torch.LongTensor | None,
) -> None:
    """Validate shapes, dtypes, and parameters for `chunk_mesa_net`."""
    if q.ndim != 4:
        raise ValueError(f"`q` must be 4D [B, T, H, K], got shape {tuple(q.shape)}.")
    B, T, H, K = q.shape
    if k.shape != (B, T, H, K):
        raise ValueError(f"`k` must have shape {(B, T, H, K)}, got {tuple(k.shape)}.")
    if v.shape != (B, T, H, K):
        raise ValueError(f"`v` must have shape {(B, T, H, K)}, got {tuple(v.shape)}.")
    if g.shape != (B, T, H):
        raise ValueError(f"`g` must have shape {(B, T, H)}, got {tuple(g.shape)}.")
    if beta.shape != (B, T, H):
        raise ValueError(f"`beta` must have shape {(B, T, H)}, got {tuple(beta.shape)}.")
    if lamb.shape != (H, K):
        raise ValueError(f"`lamb` must have shape {(H, K)}, got {tuple(lamb.shape)}.")
    if K > 128:
        raise ValueError(f"MesaNet supports head dim K <= 128, got K={K}.")
    if max_CG_iteration < 1:
        raise ValueError(f"`max_CG_iteration` must be at least 1, got {max_CG_iteration}.")

    if cu_seqlens is not None:
        if B != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {B} when using `cu_seqlens`. "
                "Please flatten variable-length inputs before processing."
            )
        N = len(cu_seqlens) - 1
    else:
        N = B

    if h_kk_init is not None:
        if h_kk_init.dtype != torch.float32:
            raise ValueError(f"`h_kk_init` must be in float32, got {h_kk_init.dtype}.")
        if h_kk_init.shape != (N, H, K, K):
            raise ValueError(f"`h_kk_init` must have shape {(N, H, K, K)}, got {tuple(h_kk_init.shape)}.")
    if h_kv_init is not None:
        if h_kv_init.dtype != torch.float32:
            raise ValueError(f"`h_kv_init` must be in float32, got {h_kv_init.dtype}.")
        if h_kv_init.shape != (N, H, K, K):
            raise ValueError(f"`h_kv_init` must have shape {(N, H, K, K)}, got {tuple(h_kv_init.shape)}.")


def chunk_fwd_mesa_net_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    max_CG_iteration: int = 30,
    chunk_size: int = 64,
    h_kk_init: torch.Tensor | None = None,
    h_kv_init: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_indices: torch.LongTensor | None = None,
    store_q_final: bool = True,
):
    if g is not None:
        g = chunk_local_cumsum(
            g,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
    h_kk, h_kv, h_kk_final, h_kv_final = chunk_mesa_fwd_h(
        k=k,
        v=v,
        g=g,
        beta=beta,
        h_init=h_kk_init,
        h_kv_init=h_kv_init,
        output_final_state=output_final_state,
        states_in_fp32=False,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    q_star, o = chunk_mesa_cg_fwd(
        q=q,
        k=k,
        h=h_kk,
        h_kv=h_kv,
        v=v,
        g_local_cumsum=g,
        beta=beta,
        lamb=lamb,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        max_CG_iteration=max_CG_iteration,
        chunk_indices=chunk_indices,
        store_q_final=store_q_final,
    )
    return g, q_star, o, (h_kk_final, h_kv_final)


def chunk_fwd_mesa_net_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    q_star: torch.Tensor,
    do: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    max_CG_iteration: int = 30,
    chunk_size: int = 64,
    h_kk_init: torch.Tensor | None = None,
    h_kv_init: torch.Tensor | None = None,
    dh_kv_final: torch.Tensor | None = None,
    dh_kk_final: torch.Tensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
):
    del q
    # Recompute chunk boundary hidden states to avoid saving [B, NS, H, K, K] tensors across backward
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
    dq = chunk_mesa_cg_bwd(
        dq=dq,
        k=k,
        h=h_kk,
        g_local_cumsum=g,
        beta=beta,
        lamb=lamb,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        max_CG_iteration=max_CG_iteration,
        output_dtype=torch.float16,
        chunk_indices=chunk_indices,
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
    return dq, dk, dv, dg, dbeta, dlamb, -dh0_kk if dh0_kk is not None else None, dh0_kv if dh0_kv is not None else None


def _upstream_grad_scale(*grads: torch.Tensor | None) -> torch.Tensor:
    """Power-of-two factor that lifts the largest magnitude among `grads` into `[0.5, 1)`."""
    amax = torch.stack([torch.linalg.vector_norm(grad, float("inf")).float() for grad in grads if grad is not None]).amax()
    e = torch.floor(torch.log2(amax)).clamp(min=-127) + 1
    return torch.where(amax.isfinite() & (amax > 0) & (e < 0), torch.exp2(-e), torch.ones_like(amax))


@triton.jit
def _rescale_cast_kernel(
    x_ptr,
    scale_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    scale = tl.load(scale_ptr).to(tl.float32)
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (x * scale).to(out_ptr.dtype.element_ty), mask=mask)


def _rescale(x: torch.Tensor | None, scale: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor | None:
    """Scale `x` by power-of-two `scale` in fp32 and cast to `dtype` in a single fused kernel."""
    if x is None:
        return None
    target_dtype = dtype or x.dtype
    if x.device.type == "cpu" or x.numel() == 0:
        return (x.float() * scale).to(target_dtype)
    x_contig = x.contiguous()
    out = torch.empty_like(x_contig, dtype=target_dtype)
    n_elements = x_contig.numel()
    BLOCK = 1024
    _rescale_cast_kernel[(triton.cdiv(n_elements, BLOCK),)](
        x_contig,
        scale,
        out,
        n_elements,
        BLOCK=BLOCK,
        num_warps=4,
    )
    return out


class ChunkMesaNetFunction(torch.autograd.Function):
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
        else:
            q_rstd, k_rstd = None, None
            q = q.to(torch.float16)
            k = k.to(torch.float16)

        g_cumsum, q_star, o, (h_kk_final, h_kv_final) = chunk_fwd_mesa_net_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            lamb=lamb,
            cu_seqlens=cu_seqlens,
            max_CG_iteration=max_CG_iteration,
            chunk_size=chunk_size,
            h_kk_init=h_kk_init,
            h_kv_init=h_kv_init,
            output_final_state=output_final_state,
            chunk_indices=chunk_indices,
            store_q_final=True,
        )
        ctx.max_CG_iteration = max_CG_iteration
        ctx.chunk_size = chunk_size
        ctx.cu_seqlens = cu_seqlens
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.save_for_backward(
            q,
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

        # Keep fp16 intermediates and CG epsilon well-scaled even for tiny upstream gradients
        scale = _upstream_grad_scale(do, dh_kk_final, dh_kv_final)
        do, dh_kk_final, dh_kv_final = (_rescale(x, scale) for x in (do, dh_kk_final, dh_kv_final))
        dq, dk, dv, dg, dbeta, dlamb, dh0_kk, dh0_kv = chunk_fwd_mesa_net_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            lamb=lamb,
            q_star=q_star,
            do=do,
            cu_seqlens=ctx.cu_seqlens,
            max_CG_iteration=ctx.max_CG_iteration,
            chunk_size=ctx.chunk_size,
            h_kk_init=h_kk_init,
            h_kv_init=h_kv_init,
            dh_kv_final=dh_kv_final,
            dh_kk_final=dh_kk_final,
            chunk_indices=chunk_indices,
        )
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
def _chunk_mesa_net_infer_fwd(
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
    else:
        q = q.to(torch.float16)
        k = k.to(torch.float16)

    _, _, o, (h_kk_final, h_kv_final) = chunk_fwd_mesa_net_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        lamb=lamb,
        cu_seqlens=cu_seqlens,
        max_CG_iteration=max_CG_iteration,
        chunk_size=chunk_size,
        h_kk_init=h_kk_init,
        h_kv_init=h_kv_init,
        output_final_state=output_final_state,
        chunk_indices=chunk_indices,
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
    """Chunked MesaNet forward and backward (arXiv:2506.05233)."""
    check_mesa_net_inputs(q, k, v, g, beta, lamb, h_kk_init, h_kv_init, max_CG_iteration, cu_seqlens)

    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, g, beta, lamb, h_kk_init, h_kv_init)
    )
    if not needs_grad:
        return _chunk_mesa_net_infer_fwd(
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

    o, final_state_kk, final_state_kv = ChunkMesaNetFunction.apply(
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
