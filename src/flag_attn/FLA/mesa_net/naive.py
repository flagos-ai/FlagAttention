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

"""Pure PyTorch reference implementations for MesaNet (zero einops dependency)."""

from __future__ import annotations

import torch


def naive_mesa_net_decoding_one_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    lamb: torch.Tensor,
    beta: torch.Tensor,
    prev_h_kk: torch.Tensor,
    prev_h_kv: torch.Tensor,
    max_CG_iteration: int = 30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference for one-step MesaNet CG decoding."""
    compute_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q_f = q.to(compute_dtype).clone()
    k_f = k.to(compute_dtype).clone()
    v_f = v.to(compute_dtype).clone()
    g_f = g.to(compute_dtype).clone()
    lamb_f = lamb.to(compute_dtype).clone()
    beta_f = beta.to(compute_dtype).clone()
    h_kk_prev = prev_h_kk.to(compute_dtype)
    h_kv_prev = prev_h_kv.to(compute_dtype)

    k_beta = k_f * beta_f.unsqueeze(-1)
    h_kk = h_kk_prev * g_f.exp()[..., None, None] + k_beta.unsqueeze(-1) * k_f.unsqueeze(-2)
    h_kv = h_kv_prev * g_f.exp()[..., None, None] + k_beta.unsqueeze(-1) * v_f.unsqueeze(-2)

    diag_h = torch.diagonal(h_kk, dim1=-2, dim2=-1)
    lamb_b = lamb_f.unsqueeze(0)
    x = q_f / (diag_h + lamb_b + 1e-5)
    r = q_f - (x.unsqueeze(-1) * h_kk).sum(-2) - (lamb_b * x)
    p = r.clone()
    delta_old = (r * r).sum(-1)

    for _ in range(max_CG_iteration):
        ap = (p.unsqueeze(-1) * h_kk).sum(-2) + (lamb_b * p)
        alpha = delta_old / ((p * ap).sum(-1) + 1e-5)
        x = x + (alpha[..., None] * p)
        r = r - (alpha[..., None] * ap)
        delta_new = (r * r).sum(-1)
        beta_cg = delta_new / (delta_old + 1e-5)
        p = r + (beta_cg[..., None] * p)
        delta_old = delta_new

    o = (x.unsqueeze(-1) * h_kv).sum(-2)
    return o, h_kk, h_kv


def naive_mesa_net_exact(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    lamb: torch.Tensor,
    beta: torch.Tensor,
    h_kk_init: torch.Tensor | None = None,
    h_kv_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact token-by-token MesaNet reference solved via `torch.linalg.solve`."""
    B, L, h, d = q.shape
    v_dim = v.shape[-1]
    compute_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q_f = q.to(compute_dtype)
    k_f = k.to(compute_dtype)
    v_f = v.to(compute_dtype)
    g_f = g.to(compute_dtype)
    lamb_f = lamb.to(compute_dtype)
    beta_f = beta.to(compute_dtype)

    if h_kk_init is not None:
        h_kk = h_kk_init.to(compute_dtype).clone()
        if h_kk.ndim == 3:
            h_kk = h_kk.unsqueeze(0)
    else:
        h_kk = torch.zeros(B, h, d, d, dtype=compute_dtype, device=q.device)

    if h_kv_init is not None:
        h_kv = h_kv_init.to(compute_dtype).clone()
        if h_kv.ndim == 3:
            h_kv = h_kv.unsqueeze(0)
    else:
        h_kv = torch.zeros(B, h, d, v_dim, dtype=compute_dtype, device=q.device)

    h_kk_all = []
    h_kv_all = []
    for i in range(L):
        k_beta_i = k_f[:, i, :, :] * beta_f[:, i, :, None]
        decay_i = g_f[:, i, :, None, None].exp()
        h_kk = h_kk * decay_i + k_beta_i[..., None] * k_f[:, i, :, None, :]
        h_kv = h_kv * decay_i + k_beta_i[..., None] * v_f[:, i, :, None, :]
        h_kk_all.append(h_kk)
        h_kv_all.append(h_kv)

    h_kk_stack = torch.stack(h_kk_all, dim=1)
    h_kv_stack = torch.stack(h_kv_all, dim=1)
    q_star_gold = torch.linalg.solve(h_kk_stack + torch.diag_embed(lamb_f)[None, None, ...], q_f)
    o_gold = (q_star_gold[..., :, None] * h_kv_stack).sum(-2)
    return o_gold, h_kk, h_kv


def naive_mesa_net_cg(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    lamb: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    max_CG_iteration: int = 30,
    h_kk_init: torch.Tensor | None = None,
    h_kv_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked PyTorch CG reference for MesaNet (sequence length must be a multiple of `chunk_size`)."""
    B, L, h, d = q.shape
    v_dim = v.shape[-1]
    C = chunk_size
    if L % C != 0:
        raise ValueError(f"Sequence length {L} must be divisible by chunk_size={C}.")
    num_chunks = L // C

    def chunk_fn(x: torch.Tensor) -> torch.Tensor:
        return x.view(B, num_chunks, C, h, *x.shape[3:]).permute(0, 3, 1, 2, *range(4, x.ndim + 1)).float()

    q_chunk, k_chunk, v_chunk, g_chunk, beta_chunk = map(chunk_fn, (q, k, v, g, beta))
    g_chunk = g_chunk.cumsum(dim=-1)
    pairwise_decay = (g_chunk[..., None] - g_chunk[..., None, :]).exp().tril() * beta_chunk[..., None, :]

    h_kv_all = torch.zeros(B, h, num_chunks, d, v_dim, device=q.device, dtype=torch.float32)
    h_kk_all = torch.zeros(B, h, num_chunks, d, d, device=q.device, dtype=torch.float32)

    h_kv = (
        h_kv_init.float().clone()
        if h_kv_init is not None
        else torch.zeros(B, h, d, v_dim, device=q.device, dtype=torch.float32)
    )
    h_kk = (
        h_kk_init.float().clone()
        if h_kk_init is not None
        else torch.zeros(B, h, d, d, device=q.device, dtype=torch.float32)
    )

    chunk_decay_k = (g_chunk[..., -1, None] - g_chunk).exp()
    chunk_decay_q = g_chunk.exp()
    k_chunk_processed = k_chunk * chunk_decay_k[..., None] * beta_chunk[..., None]

    for i in range(num_chunks):
        h_kv_all[:, :, i] = h_kv
        h_kk_all[:, :, i] = h_kk

        k_chunk_i = k_chunk[:, :, i]
        v_chunk_i = v_chunk[:, :, i]
        k_chunk_i_processed = k_chunk_processed[:, :, i]
        end_decay = g_chunk[:, :, i, -1, None, None].exp()
        h_kk = h_kk * end_decay + k_chunk_i_processed.transpose(-2, -1) @ k_chunk_i
        h_kv = h_kv * end_decay + k_chunk_i_processed.transpose(-2, -1) @ v_chunk_i

    lamb_b = lamb[None, :, None, None, :].float()
    x = torch.zeros_like(q_chunk)
    r = (
        q_chunk
        - (x * chunk_decay_q[..., None]) @ h_kk_all
        - ((x @ k_chunk.transpose(-2, -1)) * pairwise_decay) @ k_chunk
        - (lamb_b * x)
    )
    p = r.clone()
    delta_old = (r * r).sum(-1)

    for _ in range(max_CG_iteration):
        ap = (
            (p * chunk_decay_q[..., None]) @ h_kk_all
            + ((p @ k_chunk.transpose(-1, -2)) * pairwise_decay) @ k_chunk
            + (lamb_b * p)
        )
        alpha = delta_old / ((p * ap).sum(-1) + 1e-5)
        x = x + (alpha[..., None] * p)
        r = r - (alpha[..., None] * ap)
        delta_new = (r * r).sum(-1)
        beta_cg = delta_new / (delta_old + 1e-5)
        p = r + (beta_cg[..., None] * p)
        delta_old = delta_new

    o = (x * chunk_decay_q[..., None]) @ h_kv_all + ((x @ k_chunk.transpose(-1, -2)) * pairwise_decay) @ v_chunk
    o = o.permute(0, 2, 3, 1, 4).reshape(B, L, h, v_dim)
    return o, h_kk, h_kv
