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

"""PyTorch token-by-token references for Gated KalmaNet (GKA)."""

from __future__ import annotations

import torch


def _solve_exact(h_kk: torch.Tensor, lamb: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Solve `(h_kk + lamb * I) x = q` exactly."""
    eye = torch.eye(h_kk.shape[-1], dtype=h_kk.dtype, device=h_kk.device)
    return torch.linalg.solve(h_kk + lamb[..., None, None] * eye, q.unsqueeze(-1)).squeeze(-1)


def _solve_chebyshev(
    h_kk: torch.Tensor,
    lamb: torch.Tensor,
    fro: torch.Tensor,
    q: torch.Tensor,
    num_iter: int,
) -> torch.Tensor:
    """Solve `(h_kk + lamb * I) x = q` using `num_iter` Chebyshev iterations."""
    stepsize = (2.0 / (2.0 * lamb + fro))[..., None]
    rho_sq_4 = ((fro / (2.0 * lamb + fro) / 2.0) ** 2)[..., None]
    x_prev = torch.zeros_like(q)
    x = stepsize * q
    omega = torch.full_like(stepsize, 2.0)
    for _ in range(num_iter):
        omega = 1.0 / (1.0 - rho_sq_4 * omega)
        residual = torch.einsum("b h i j, b h j -> b h i", h_kk, x) + lamb[..., None] * x - q
        x, x_prev = omega * x - (stepsize * omega * residual + (omega - 1.0) * x_prev), x
    return x


def _naive_recurrent_gka(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    gk: torch.Tensor | None,
    alpha: torch.Tensor | None,
    scale: float | None,
    ridge_ratio: float,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None,
    output_final_state: bool,
    num_iter: int | None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    dtype = v.dtype
    B, T, H, K, V = *q.shape, v.shape[-1]
    if scale is None:
        scale = K**-0.5

    compute_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q, k, v = (x.to(compute_dtype) for x in (q, k, v))
    g = g.to(compute_dtype) if g is not None else None
    gk = gk.to(compute_dtype) if gk is not None else None
    alpha = alpha.to(compute_dtype) if alpha is not None else None

    if initial_state is not None:
        h_kk, h_kv = (s.to(compute_dtype) for s in initial_state)
    else:
        h_kk = q.new_zeros(B, H, K, K)
        h_kv = q.new_zeros(B, H, K, V)

    o = []
    for t in range(T):
        q_t, k_t, v_t = q[:, t], k[:, t], v[:, t]
        if gk is not None:
            h_kk = h_kk * gk[:, t].exp()[..., None, None]
        if g is not None:
            h_kv = h_kv * g[:, t].exp()[..., None, None]
        h_kk = h_kk + k_t.unsqueeze(-1) * k_t.unsqueeze(-2)
        h_kv = h_kv + k_t.unsqueeze(-1) * v_t.unsqueeze(-2)

        fro = torch.linalg.matrix_norm(h_kk, ord="fro")
        lamb = ridge_ratio * fro
        if num_iter is None:
            x_t = _solve_exact(h_kk, lamb, q_t)
        else:
            x_t = _solve_chebyshev(h_kk, lamb, fro, q_t, num_iter)

        q_mix = x_t if alpha is None else q_t + alpha[:, t, :, None] * (x_t - q_t)
        o.append(scale * torch.einsum("b h k, b h k v -> b h v", q_mix, h_kv))
    out = torch.stack(o, dim=1)

    final_state = (h_kk, h_kv) if output_final_state else None
    return out.to(dtype), final_state


def naive_recurrent_gka(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    alpha: torch.Tensor | None = None,
    scale: float | None = None,
    ridge_ratio: float = 0.02,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Exact token-by-token GKA reference using `torch.linalg.solve`."""
    return _naive_recurrent_gka(
        q=q,
        k=k,
        v=v,
        g=g,
        gk=gk,
        alpha=alpha,
        scale=scale,
        ridge_ratio=ridge_ratio,
        initial_state=initial_state,
        output_final_state=output_final_state,
        num_iter=None,
    )


def naive_recurrent_gka_chebyshev(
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
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Token-by-token GKA reference matching the kernels' Chebyshev iterations."""
    return _naive_recurrent_gka(
        q=q,
        k=k,
        v=v,
        g=g,
        gk=gk,
        alpha=alpha,
        scale=scale,
        ridge_ratio=ridge_ratio,
        initial_state=initial_state,
        output_final_state=output_final_state,
        num_iter=num_iter,
    )
