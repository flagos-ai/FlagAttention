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

"""Pure PyTorch reference implementation of PaTH Attention."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def naive_path_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    chunk_size: int = 64,
    use_cache: bool = False,
):
    """Reference PyTorch implementation of PaTH Attention.

    Args:
        q: ``[B, T, HQ, D]``
        k: ``[B, T, H, D]``
        v: ``[B, T, H, V]``
        w: ``[B, T, H, D]``
        beta: ``[B, T, H]``
        g: Optional ``[B, T, HQ]`` log-forgetting gate.
        scale: Softmax scale, defaults to ``D ** -0.5``.
        chunk_size: Block size for WY representation, default ``64``.
        use_cache: If ``True``, returns ``(output, k_cache)``; otherwise returns ``output``.

    Returns:
        ``output`` of shape ``[B, T, HQ, V]`` (or ``(output, k_cache)`` when ``use_cache=True``).
    """
    original_dtype = q.dtype
    k_dtype = k.dtype
    B, L, HQ, D = q.shape
    H = k.shape[2]
    BT = chunk_size
    if scale is None:
        scale = D**-0.5

    q_f = q.to(torch.float32).transpose(1, 2)
    k_f = k.to(torch.float32).transpose(1, 2)
    v_f = v.to(torch.float32).transpose(1, 2)
    w_f = w.to(torch.float32).transpose(1, 2)
    beta_f = beta.to(torch.float32).transpose(1, 2)
    if g is not None:
        g_cumsum = g.to(torch.float32).transpose(1, 2).cumsum(-1)
    else:
        g_cumsum = None

    G = HQ // H
    if G > 1:
        k_exp = k_f.unsqueeze(2).expand(-1, -1, G, -1, -1).reshape(B, HQ, L, D)
        v_exp = v_f.unsqueeze(2).expand(-1, -1, G, -1, -1).reshape(B, HQ, L, v.shape[-1])
        w_exp = w_f.unsqueeze(2).expand(-1, -1, G, -1, -1).reshape(B, HQ, L, D)
        beta_exp = beta_f.unsqueeze(2).expand(-1, -1, G, -1).reshape(B, HQ, L)
    else:
        k_exp, v_exp, w_exp, beta_exp = k_f, v_f, w_f, beta_f

    if L % BT != 0:
        padding_size = BT - L % BT
        q_pad = F.pad(q_f, (0, 0, 0, padding_size))
        k_pad = F.pad(k_exp, (0, 0, 0, padding_size))
        w_pad = F.pad(w_exp, (0, 0, 0, padding_size))
        beta_pad = F.pad(beta_exp, (0, padding_size))
    else:
        q_pad, k_pad, w_pad, beta_pad = q_f, k_exp, w_exp, beta_exp

    seq_len = q_pad.shape[2]
    num_chunks = seq_len // BT
    w_beta = w_pad * beta_pad[..., None]

    q_blk = q_pad.reshape(B, HQ, num_chunks, BT, D)
    k_blk = k_pad.reshape(B, HQ, num_chunks, BT, D)
    w_blk = w_pad.reshape(B, HQ, num_chunks, BT, D)
    wb_blk = w_beta.reshape(B, HQ, num_chunks, BT, D)

    mask = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=q.device), diagonal=0)
    T_mat = -(wb_blk @ w_blk.transpose(-1, -2)).masked_fill(mask, 0.0)

    for i in range(1, BT):
        T_mat[..., i, :i] = T_mat[..., i, :i].clone() + (
            T_mat[..., i, :, None].clone() * T_mat[..., :, :i].clone()
        ).sum(-2)

    T_mat = T_mat + torch.eye(BT, dtype=torch.float32, device=q.device)
    Twbk = T_mat @ (wb_blk @ k_blk.transpose(-1, -2)).masked_fill(mask, 0.0)
    qw = (q_blk @ w_blk.transpose(-1, -2)).tril()
    Twb = T_mat @ wb_blk
    A_local = (q_blk @ k_blk.transpose(-1, -2)).tril() - qw @ Twbk
    q_new = q_blk - qw @ Twb
    k_new = k_blk - Twbk.transpose(-1, -2) @ w_blk
    H_mat = w_blk.transpose(-1, -2) @ Twb

    A = torch.zeros(B, HQ, seq_len, seq_len, device=q.device, dtype=torch.float32)
    q_flat = q_new.reshape(B, HQ, seq_len, D)
    k_flat = k_new.reshape(B, HQ, seq_len, D)

    for i in range(0, seq_len, BT):
        q_i = q_flat[:, :, i : i + BT].clone()
        for j in range(i - BT, -BT, -BT):
            k_j = k_flat[:, :, j : j + BT]
            A[:, :, i : i + BT, j : j + BT] = q_i @ k_j.transpose(-1, -2)
            q_i = q_i - q_i @ H_mat[:, :, j // BT]

    for i in range(num_chunks):
        A[:, :, i * BT : (i + 1) * BT, i * BT : (i + 1) * BT] = A_local[:, :, i]

    causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool))
    A = A.masked_fill(~causal_mask, float("-inf"))
    A = A[:, :, :L, :L]
    if g_cumsum is not None:
        A = A + g_cumsum[..., None] - g_cumsum[..., None, :]
    ref_o = (A * scale).softmax(-1).to(v_exp.dtype) @ v_exp
    out = ref_o.to(original_dtype).transpose(1, 2)

    if not use_cache:
        return out

    # Compute k_cache: apply all future Householder transformations to each k_j
    k_cache_blk = k_new[:, ::G].clone()  # [B, H, num_chunks, BT, D]
    H_kv = H_mat[:, ::G]  # [B, H, num_chunks, D, D]
    for i in range(num_chunks):
        k_i = k_cache_blk[:, :, i]
        for j in range(i + 1, num_chunks):
            k_i = k_i - k_i @ H_kv[:, :, j].transpose(-1, -2)
        k_cache_blk[:, :, i] = k_i
    k_cache = k_cache_blk.reshape(B, H, seq_len, D)[:, :, :L, :].transpose(1, 2).to(k_dtype)
    return out, k_cache
