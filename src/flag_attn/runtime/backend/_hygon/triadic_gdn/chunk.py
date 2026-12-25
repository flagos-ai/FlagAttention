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

"""Hygon DCU (BW1101, 64KB LDS) chunkwise Triadic Gated DeltaNet.

Lowers ``num_stages=1`` and ``num_warps=4`` on the state recurrence kernels
(``fwd_h`` / ``bwd_dhu``) so shared-memory usage stays within BW1101's 64 KiB
LDS limit (generic ``num_stages=2`` requires 90,112 bytes at K=64, E=4).
"""

from __future__ import annotations

import torch
import triton

from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets
from flag_attn.FLA.triadic_gdn.chunk_bwd import (
    chunk_triadic_gdn_bwd_kernel_dhu,
    chunk_triadic_gdn_bwd_kernel_gate,
    chunk_triadic_gdn_bwd_kernel_inter,
    chunk_triadic_gdn_bwd_kernel_intra,
)
from flag_attn.FLA.triadic_gdn.chunk_fwd import (
    chunk_triadic_gdn_fwd_intra,
    chunk_triadic_gdn_fwd_kernel_h,
    chunk_triadic_gdn_local_cumsum,
)
from flag_attn.utils import input_guard


def _hygon_state_tile(K: int, V: int, E: int) -> tuple[int, int]:
    BK = max(16, triton.next_power_of_2(K))
    BV = 32 if E * BK <= 512 else 16
    BV = min(BV, max(16, triton.next_power_of_2(V)))
    num_warps = 4 if (E <= 4 and BK <= 128) else 8
    return BV, num_warps


def _fwd_h_hygon(
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    Ai: torch.Tensor,
    q: torch.Tensor | None = None,
    q2: torch.Tensor | None = None,
    Aqk: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    save_states: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    B, T, H, K, V, E = *k.shape, v.shape[-1], k2.shape[-1]
    BT = chunk_size
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = len(cu_seqlens) - 1, len(chunk_indices), prepare_chunk_offsets(cu_seqlens, BT)

    BV, num_warps = _hygon_state_tile(K, V, E)
    o = torch.empty_like(v) if q is not None else None
    h = k.new_empty(B, NT, H, E, K, V) if save_states else None
    v_new = torch.empty_like(v) if save_states else None
    final_state = k.new_empty(N, H, E, K, V, dtype=torch.float32) if output_final_state else None
    chunk_triadic_gdn_fwd_kernel_h[(triton.cdiv(V, BV), N * H)](
        q=q,
        k=k,
        v=v,
        k2=k2,
        q2=q2,
        g=g,
        beta=beta,
        Ai=Ai,
        Aqk=Aqk,
        o=o,
        v_new=v_new,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        E=E,
        BT=BT,
        BK=max(16, triton.next_power_of_2(K)),
        BV=BV,
        num_warps=num_warps,
        num_stages=1,
    )
    return o, h, v_new, final_state


def _bwd_hygon(
    q,
    k,
    v,
    k2,
    q2,
    g,
    beta,
    Ai,
    Aqk,
    scale,
    initial_state,
    do,
    dht,
    h=None,
    u=None,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_size=64,
):
    B, T, H, K, V, E = *k.shape, v.shape[-1], k2.shape[-1]
    BT = chunk_size
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = len(cu_seqlens) - 1, len(chunk_indices), prepare_chunk_offsets(cu_seqlens, BT)
    if h is None:
        _, h, u, _ = _fwd_h_hygon(
            k=k,
            v=v,
            k2=k2,
            g=g,
            beta=beta,
            Ai=Ai,
            initial_state=initial_state,
            save_states=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )

    BV, num_warps = _hygon_state_tile(K, V, E)
    dh = torch.empty_like(h)
    dx = torch.empty_like(v)
    dh0 = torch.empty_like(initial_state, dtype=torch.float32) if initial_state is not None else None
    chunk_triadic_gdn_bwd_kernel_dhu[(triton.cdiv(V, BV), N * H)](
        q=q,
        k=k,
        k2=k2,
        q2=q2,
        g=g,
        beta=beta,
        Ai=Ai,
        Aqk=Aqk,
        do=do,
        dx=dx,
        dh=dh,
        dht=dht,
        dh0=dh0,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        E=E,
        BT=BT,
        BK=max(16, triton.next_power_of_2(K)),
        BV=BV,
        num_warps=num_warps,
        num_stages=1,
    )

    BK = max(16, min(64, triton.next_power_of_2(K)))
    NK = triton.cdiv(K, BK)
    dq = torch.empty_like(q, dtype=torch.float32)
    dk = torch.empty_like(k, dtype=torch.float32)
    qs = q.new_empty(NK, B, T, H, E, dtype=torch.float32)
    ks = torch.empty_like(qs)
    kd = torch.empty_like(qs)
    ss = q.new_empty(NK, B * NT if cu_seqlens is None else NT, H, E, dtype=torch.float32)
    chunk_triadic_gdn_bwd_kernel_inter[(NK, NT, B * H)](
        q=q,
        k=k,
        k2=k2,
        q2=q2,
        g=g,
        beta=beta,
        u=u,
        do=do,
        dx=dx,
        h=h,
        dh=dh,
        dq=dq,
        dk=dk,
        qs=qs,
        ks=ks,
        kd=kd,
        ss=ss,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        TG=B * T,
        NTG=ss.shape[1],
        H=H,
        K=K,
        V=V,
        E=E,
        BT=BT,
        BK=BK,
        BV=max(16, triton.next_power_of_2(V)),
        num_warps=4,
        num_stages=1,
    )

    dv = torch.empty_like(v)
    dbeta = torch.empty_like(beta, dtype=torch.float32)
    dR = q.new_empty(B, T, H, BT, dtype=torch.float32)
    dRq = torch.empty_like(dR)
    chunk_triadic_gdn_bwd_kernel_intra[(NT, B * H)](
        q=q,
        k=k,
        v=v,
        k2=k2,
        q2=q2,
        g=g,
        beta=beta,
        u=u,
        do=do,
        dx=dx,
        dq=dq,
        dk=dk,
        dv=dv,
        dbeta=dbeta,
        dR=dR,
        dRq=dRq,
        ks=ks,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        TG=B * T,
        H=H,
        K=K,
        V=V,
        E=E,
        NK=NK,
        BT=BT,
        BC=16,
        BK=BK,
        BV=max(16, min(64, triton.next_power_of_2(V))),
        BE=max(16, triton.next_power_of_2(E)),
        num_warps=8,
        num_stages=1,
    )

    dk2 = torch.empty_like(k2, dtype=torch.float32)
    dq2 = torch.empty_like(q2, dtype=torch.float32)
    dg = torch.empty_like(g, dtype=torch.float32)
    chunk_triadic_gdn_bwd_kernel_gate[(E, NT, B * H)](
        q2=q2,
        k2=k2,
        g=g,
        beta=beta,
        dR=dR,
        dRq=dRq,
        qs=qs,
        ks=ks,
        kd=kd,
        ss=ss,
        dq2=dq2,
        dk2=dk2,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        TG=B * T,
        NTG=ss.shape[1],
        H=H,
        E=E,
        NK=NK,
        BT=BT,
        num_warps=4,
    )
    return dq, dk, dv, dk2, dq2, dg, dbeta, dh0


class _ChunkTriadicGDNHygonFn(torch.autograd.Function):
    @staticmethod
    @input_guard
    def forward(
        ctx,
        q,
        k,
        v,
        k2,
        q2,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        chunk_indices,
        disable_recompute,
        chunk_size=64,
    ):
        if cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        g_cs = chunk_triadic_gdn_local_cumsum(
            g, chunk_size=chunk_size, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
        )
        Ai, Aqk = chunk_triadic_gdn_fwd_intra(q, k, k2, q2, g_cs, beta, scale, cu_seqlens, chunk_indices, chunk_size)
        o, h, v_new, final_state = _fwd_h_hygon(
            k=k,
            v=v,
            k2=k2,
            g=g_cs,
            beta=beta,
            Ai=Ai,
            q=q,
            q2=q2,
            Aqk=Aqk,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            save_states=disable_recompute,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
        ctx.save_for_backward(q, k, v, k2, q2, g_cs, beta, Ai, Aqk, h, v_new, initial_state, cu_seqlens, chunk_indices)
        ctx.scale = scale
        ctx.chunk_size = chunk_size
        return o, final_state

    @staticmethod
    @input_guard
    def backward(ctx, do, dht):
        q, k, v, k2, q2, g_cs, beta, Ai, Aqk, h, v_new, initial_state, cu_seqlens, chunk_indices = ctx.saved_tensors
        dq, dk, dv, dk2, dq2, dg, dbeta, dh0 = _bwd_hygon(
            q,
            k,
            v,
            k2,
            q2,
            g_cs,
            beta,
            Ai,
            Aqk,
            ctx.scale,
            initial_state,
            do,
            dht,
            h=h,
            u=v_new,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=ctx.chunk_size,
        )
        return (
            dq.to(q),
            dk.to(k),
            dv.to(v),
            dk2.to(k2),
            dq2.to(q2),
            dg.to(g_cs),
            dbeta.to(beta),
            None,
            dh0,
            None,
            None,
            None,
            None,
            None,
        )


def chunk_triadic_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    disable_recompute: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Hygon DCU (BW1101) chunkwise Triadic Gated DeltaNet."""
    B, T, H, K, E = *k.shape, k2.shape[-1]
    if q.shape != k.shape:
        raise ValueError(f"q and k must have the same shape, got {list(q.shape)} and {list(k.shape)}.")
    if v.shape[:3] != (B, T, H):
        raise ValueError(f"v must have shape [B, T, H, V]=[{B}, {T}, {H}, V], got {list(v.shape)}.")
    if k2.shape != (B, T, H, E) or q2.shape != (B, T, H, E) or g.shape != (B, T, H, E):
        raise ValueError(
            f"k2, q2 and g must have shape [B, T, H, E]={[B, T, H, E]}, "
            f"got {list(k2.shape)}, {list(q2.shape)} and {list(g.shape)}.",
        )
    if beta.shape != (B, T, H):
        raise ValueError(f"beta must have shape [B, T, H]={[B, T, H]}, got {list(beta.shape)}.")
    if K > 256 or v.shape[-1] > 256:
        raise ValueError(f"chunk_triadic_gdn supports head dims up to 256, got K={K} and V={v.shape[-1]}.")
    if cu_seqlens is not None:
        if B != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {B} when using `cu_seqlens`. "
                "Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    if scale is None:
        scale = K**-0.5

    if not torch.is_grad_enabled() or not any(
        t.requires_grad for t in (q, k, v, k2, q2, g, beta, initial_state) if t is not None
    ):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        k2, q2, g, beta = k2.contiguous(), q2.contiguous(), g.contiguous(), beta.contiguous()
        if initial_state is not None:
            initial_state = initial_state.contiguous()
        if cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, 64)
        g_cs = chunk_triadic_gdn_local_cumsum(g, chunk_size=64, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
        Ai, Aqk = chunk_triadic_gdn_fwd_intra(q, k, k2, q2, g_cs, beta, scale, cu_seqlens, chunk_indices, 64)
        o, _, _, final_state = _fwd_h_hygon(
            k=k,
            v=v,
            k2=k2,
            g=g_cs,
            beta=beta,
            Ai=Ai,
            q=q,
            q2=q2,
            Aqk=Aqk,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            save_states=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=64,
        )
        return o, final_state

    return _ChunkTriadicGDNHygonFn.apply(
        q,
        k,
        v,
        k2,
        q2,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        chunk_indices,
        disable_recompute,
    )
