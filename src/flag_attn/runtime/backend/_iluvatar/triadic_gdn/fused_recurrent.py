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

"""Iluvatar BI-V150 tuned fused recurrent (decode/inference) Triadic Gated DeltaNet.

Caps the per-CTA state tile at ``BE * BK * BV <= 8192`` with ``num_stages=1``
to avoid the CoreX 5.0 register-spill cliff (2.8x-5.6x decode speedup).
"""

from __future__ import annotations

import torch
import triton

from flag_attn.FLA.triadic_gdn.fused_recurrent import (
    FusedRecurrentFunction,
    fused_recurrent_triadic_gdn_fwd_kernel,
)


def _fused_recurrent_iluvatar(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, T, H, K, V, E = *k.shape, v.shape[-1], k2.shape[-1]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BE = triton.next_power_of_2(E)
    BK = triton.next_power_of_2(K)

    # Measured on BI-V150: keep BE*BK*BV <= 8192 and cap BV<=8 when E>=8; nw=8 for BV>=16 else 4, ns=1.
    BV = min(8 if BE >= 8 else 32, triton.next_power_of_2(V))
    while BV > 4 and 8192 < BE * BK * BV:
        BV //= 2
    num_warps = 8 if BV >= 16 else 4
    NV = triton.cdiv(V, BV)

    o = torch.empty_like(v)
    final_state = q.new_empty(N, H, E, K, V, dtype=torch.float32) if output_final_state else None
    fused_recurrent_triadic_gdn_fwd_kernel[(NV * N * H,)](
        q=q,
        k=k,
        v=v,
        k2=k2,
        q2=q2,
        g=g,
        beta=beta,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        E=E,
        BK=BK,
        BV=BV,
        BE=BE,
        num_warps=num_warps,
        num_stages=1,
    )
    return o, final_state


def fused_recurrent_triadic_gdn(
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
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Iluvatar BI-V150 optimized recurrent (decode/inference) Triadic Gated DeltaNet."""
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
        raise ValueError(f"fused_recurrent_triadic_gdn supports head dims up to 256, got K={K} and V={v.shape[-1]}.")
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
        return _fused_recurrent_iluvatar(
            q=q.contiguous(),
            k=k.contiguous(),
            v=v.contiguous(),
            k2=k2.contiguous(),
            q2=q2.contiguous(),
            g=g.contiguous(),
            beta=beta.contiguous(),
            scale=scale,
            initial_state=initial_state.contiguous() if initial_state is not None else None,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
        )
    return FusedRecurrentFunction.apply(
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
    )
