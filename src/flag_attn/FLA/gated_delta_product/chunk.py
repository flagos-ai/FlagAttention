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

"""Public autograd API for chunked Gated DeltaProduct."""

from __future__ import annotations

import torch

from .chunk_bwd import chunk_gated_delta_product_bwd
from .chunk_fwd import chunk_gated_delta_product_fwd
from .ops import (
    DEFAULT_CHUNK_SIZE,
    check_gated_delta_product_inputs,
    l2norm_bwd,
    l2norm_fwd,
)


class _ChunkGatedDeltaProductFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor | None,
        beta: torch.Tensor,
        scale: float,
        num_householder: int,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
        cu_seqlens: torch.LongTensor | None,
        cu_seqlens_cpu: torch.LongTensor | None,
    ):
        q_in = q.contiguous()
        k_in = k.contiguous()
        v_in = v.contiguous()
        g_in = g.contiguous() if g is not None else None
        beta_in = beta.contiguous()
        h0_in = initial_state.contiguous() if initial_state is not None else None

        if use_qk_l2norm_in_kernel:
            q_norm, q_rstd = l2norm_fwd(q_in)
            k_norm, k_rstd = l2norm_fwd(k_in)
        else:
            q_norm, q_rstd = q_in, None
            k_norm, k_rstd = k_in, None

        o, A_inv, final_state, _, chunk_indices_dp = chunk_gated_delta_product_fwd(
            q=q_norm,
            k=k_norm,
            v=v_in,
            g=g_in,
            beta=beta_in,
            scale=scale,
            num_householder=num_householder,
            initial_state=h0_in,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_size=DEFAULT_CHUNK_SIZE,
        )

        # Save raw q/k/g (never g_interleaved / q_interleaved!) to cut activation memory n_h x.
        ctx.save_for_backward(
            q_in,
            q_rstd,
            k_in,
            k_rstd,
            v_in,
            g_in,
            beta_in,
            A_inv,
            h0_in,
            cu_seqlens,
            chunk_indices_dp,
        )
        ctx.scale = scale
        ctx.num_householder = num_householder
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        return o.to(q.dtype), final_state

    @staticmethod
    def backward(ctx, do: torch.Tensor, dht: torch.Tensor | None):
        (
            q_in,
            q_rstd,
            k_in,
            k_rstd,
            v_in,
            g_in,
            beta_in,
            A_inv,
            h0_in,
            cu_seqlens,
            chunk_indices_dp,
        ) = ctx.saved_tensors

        do_c = do.contiguous()
        dht_c = dht.contiguous() if dht is not None else None

        if ctx.use_qk_l2norm_in_kernel:
            q_norm, _ = l2norm_fwd(q_in)
            k_norm, _ = l2norm_fwd(k_in)
        else:
            q_norm, k_norm = q_in, k_in

        dq, dk, dv, db, dg, dh0 = chunk_gated_delta_product_bwd(
            q=q_norm,
            k=k_norm,
            v=v_in,
            g=g_in,
            beta=beta_in,
            A_inv=A_inv,
            scale=ctx.scale,
            num_householder=ctx.num_householder,
            initial_state=h0_in,
            do=do_c,
            dht=dht_c,
            cu_seqlens=cu_seqlens,
            chunk_indices_dp=chunk_indices_dp,
            chunk_size=DEFAULT_CHUNK_SIZE,
        )

        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q_in, q_rstd, dq)
            dk = l2norm_bwd(k_in, k_rstd, dk)

        if dh0 is not None and h0_in is not None and dh0.dtype != h0_in.dtype:
            dh0 = dh0.to(h0_in.dtype)

        return (
            dq.to(q_in.dtype),
            dk.to(k_in.dtype),
            dv.to(v_in.dtype),
            dg,
            db.to(beta_in.dtype),
            None,
            None,
            dh0,
            None,
            None,
            None,
            None,
        )


def chunk_gated_delta_product(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    num_householder: int,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    cp_context=None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked Gated DeltaProduct with fused ``num_householder`` stride indexing.

    Args:
        q: Queries of shape ``[B, T, H, K]``.
        k: Keys of shape ``[B, T * num_householder, H, K]``.
        v: Values of shape ``[B, T * num_householder, H, V]``.
        g: Optional log-space forget gate of shape ``[B, T, H]``.
        beta: Update gate of shape ``[B, T * num_householder, H]``.
        num_householder: Number of Householder transformations per token.
        scale: Query scale factor. Defaults to ``K ** -0.5``.
        initial_state: Optional initial state of shape ``[N, H, K, V]``.
        output_final_state: Whether to return the final state tensor.
        use_qk_l2norm_in_kernel: Whether to apply L2 normalization to ``q`` and ``k``.
        cu_seqlens: Optional cumulative sequence lengths of shape ``[N + 1]``.
        cu_seqlens_cpu: Optional CPU mirror of ``cu_seqlens``.
        cp_context: Optional context-parallel context (not supported in generic backend).

    Returns:
        ``(o, final_state)`` where ``o`` has shape ``[B, T, H, V]`` and
        ``final_state`` has shape ``[N, H, K, V]`` (`float32`) if
        ``output_final_state=True``, otherwise ``None``.
    """
    if cp_context is not None:
        raise NotImplementedError("cp_context is not supported in generic chunk_gated_delta_product.")

    _, T, _, K, _, _ = check_gated_delta_product_inputs(
        q,
        k,
        v,
        g,
        beta,
        num_householder=num_householder,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        allow_fp32=True,
    )
    if scale is None:
        scale = K**-0.5

    if T == 0:
        B, _, H, _ = q.shape
        V = v.shape[-1]
        N = cu_seqlens.numel() - 1 if cu_seqlens is not None else B
        o = torch.empty(B, 0, H, V, dtype=q.dtype, device=q.device)
        ht = (
            initial_state.to(torch.float32).clone()
            if (output_final_state and initial_state is not None)
            else (torch.zeros(N, H, K, V, dtype=torch.float32, device=q.device) if output_final_state else None)
        )
        return o, ht

    if cu_seqlens is not None and initial_state is not None and initial_state.shape[0] != cu_seqlens.numel() - 1:
        raise ValueError(
            f"Expected {cu_seqlens.numel() - 1} initial states for cu_seqlens, got {initial_state.shape[0]}."
        )

    return _ChunkGatedDeltaProductFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        float(scale),
        num_householder,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        cu_seqlens,
        cu_seqlens_cpu,
    )
