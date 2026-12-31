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

"""Pure PyTorch reference implementations for Triadic Gated DeltaNet."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def naive_recurrent_triadic_gdn(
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
) -> tuple[torch.Tensor, torch.Tensor | None]:
    r"""Reference recurrence of Triadic Gated DeltaNet (arXiv:2609.36529).

    Each head keeps ``E`` state slices ``S_e`` of shape ``[K, V]``, written with
    the joint key ``k2 ⊗ k`` and read with the joint query ``q2 ⊗ q``; slice
    ``e`` decays by ``exp(g[..., e])``.

    Args:
        q: Queries of shape ``[B, T, H, K]``.
        k: Keys of shape ``[B, T, H, K]``.
        v: Values of shape ``[B, T, H, V]``.
        k2: Second keys of shape ``[B, T, H, E]``.
        q2: Second queries of shape ``[B, T, H, E]``.
        g: Per-slice decays in log space of shape ``[B, T, H, E]``.
        beta: Write strengths of shape ``[B, T, H]``.
        scale: Output scale factor. Defaults to ``1 / sqrt(K)``.
        initial_state: Optional initial state of shape ``[B, H, E, K, V]``.
        output_final_state: Whether to return the final state.

    Returns:
        Tuple ``(o, S)`` where ``o`` has shape ``[B, T, H, V]`` and ``S`` has
        shape ``[B, H, E, K, V]`` if ``output_final_state`` else ``None``.
    """
    dtype = v.dtype
    B, T, H, K, V, E = *q.shape, v.shape[-1], k2.shape[-1]
    if scale is None:
        scale = K**-0.5

    compute_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q, k, v, k2, q2, g, beta = (x.to(compute_dtype) for x in (q, k, v, k2, q2, g, beta))
    q = q * scale

    S = q.new_zeros(B, H, E, K, V)
    if initial_state is not None:
        S = S + initial_state.to(compute_dtype)
    o = torch.zeros_like(v)
    for i in range(T):
        # Joint key and query of shape [B, H, E, K].
        kappa = k2[:, i, ..., None] * k[:, i, :, None]
        rho = q2[:, i, ..., None] * q[:, i, :, None]
        S = S * g[:, i, ..., None, None].exp()
        v_i = beta[:, i, :, None] * (v[:, i] - torch.einsum("b h e k, b h e k v -> b h v", kappa, S))
        S = S + torch.einsum("b h e k, b h v -> b h e k v", kappa, v_i)
        o[:, i] = torch.einsum("b h e k, b h e k v -> b h v", rho, S)
    if not output_final_state:
        S = None
    return o.to(dtype), S


def naive_chunk_triadic_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    r"""Reference chunkwise form of Triadic Gated DeltaNet.

    Within a chunk, decayed products of joint keys factor as ``(K K^T) * R``
    with ``R_ij = sum_e k2_ie k2_je exp(G_ie - G_je)``, where ``G`` is the
    chunk-local cumulative gate. All slices therefore share one ``[C, C]`` UT
    transform, and only the state update and readout loop over slices.
    """
    dtype = v.dtype
    B, T, H, K, V, E = *q.shape, v.shape[-1], k2.shape[-1]
    BT = chunk_size
    if scale is None:
        scale = K**-0.5

    if T == 0:
        S = None
        if output_final_state:
            S = q.new_zeros(B, H, E, K, V, dtype=torch.float32)
            if initial_state is not None:
                S = S + initial_state.to(torch.float32)
        return torch.empty_like(v), S

    compute_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    pad = (BT - T % BT) % BT
    n_chunks = (T + pad) // BT

    def _pad_transpose_chunk(x: torch.Tensor) -> torch.Tensor:
        x_t = x.to(compute_dtype)
        if pad:
            x_t = F.pad(x_t, (0, 0) * (x_t.ndim - 2) + (0, pad))
        x_t = x_t.transpose(1, 2)
        if x_t.ndim == 4:
            return x_t.reshape(B, H, n_chunks, BT, x_t.shape[-1])
        return x_t.reshape(B, H, n_chunks, BT)

    q, k, v, k2, q2, g, beta = (_pad_transpose_chunk(x) for x in (q, k, v, k2, q2, g, beta))
    q = q * scale
    g = g.cumsum(-2)

    mask = torch.tril(torch.ones(BT, BT, dtype=torch.bool, device=q.device))
    # [B, H, N, C, C, E]
    g_diff = (g[..., :, None, :] - g[..., None, :, :]).masked_fill(~mask[..., None], float("-inf")).exp()
    R = (k2[..., :, None, :] * k2[..., None, :, :] * g_diff).sum(-1)
    Rq = (q2[..., :, None, :] * k2[..., None, :, :] * g_diff).sum(-1)
    A = (beta[..., None] * (k @ k.transpose(-1, -2)) * R).tril(-1) + torch.eye(BT, device=q.device, dtype=compute_dtype)
    Aqk = (q @ k.transpose(-1, -2)) * Rq

    S = q.new_zeros(B, H, E, K, V)
    if initial_state is not None:
        S = S + initial_state.to(compute_dtype)
    o = torch.zeros_like(v)
    for i in range(n_chunks):
        q_i, k_i, v_i, k2_i, q2_i, g_i, b_i = (x[:, :, i] for x in (q, k, v, k2, q2, g, beta))
        # [B, H, C, E, V]
        k_S = torch.einsum("b h c k, b h e k v -> b h c e v", k_i, S)
        q_S = torch.einsum("b h c k, b h e k v -> b h c e v", q_i, S)
        u_i = b_i[..., None] * (v_i - torch.einsum("b h c e, b h c e v -> b h c v", k2_i * g_i.exp(), k_S))
        u_i = torch.linalg.solve_triangular(A[:, :, i], u_i, upper=False, unitriangular=True)
        o[:, :, i] = torch.einsum("b h c e, b h c e v -> b h c v", q2_i * g_i.exp(), q_S) + Aqk[:, :, i] @ u_i
        g_last = g_i[..., -1, :]
        S = S * g_last.exp()[..., None, None] + torch.einsum(
            "b h c k, b h c e, b h c v -> b h e k v",
            k_i,
            k2_i * (g_last[..., None, :] - g_i).exp(),
            u_i,
        )
    if not output_final_state:
        S = None
    o = o.reshape(B, H, n_chunks * BT, V).transpose(1, 2)[:, :T]
    return o.to(dtype), S
