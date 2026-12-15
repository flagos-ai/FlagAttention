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

# Fused Hygon state recurrence and output for aligned K64 and K128 inputs.

import torch
import triton
import triton.language as tl

from flag_attn.FLA.compat import libentry
from flag_attn.FLA.gated_delta_rule.chunk_fused_tail_vblock import (
    can_use_fused_tail_vblock as generic_can_use,
    chunk_gated_delta_rule_fused_tail_vblock as generic_fused_tail,
)


def _prefer_fused_tail(B: int, T: int, H: int, K: int) -> bool:
    heads = B * H
    if K == 64:
        return T >= 1024 or T <= 512 or heads <= 128

    # The optimized split state kernel requires multiple batches and at least 1024 tokens.
    if B == 1 or T < 1024:
        return True
    if T >= 4096:
        return heads >= 88
    return heads >= 160 or T * heads <= 32768


def can_use_fused_tail_vblock(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    *,
    chunk_size: int,
    cu_seqlens: torch.Tensor | None,
) -> bool:
    if cu_seqlens is not None or not output_final_state:
        return False
    if q.ndim != 4 or k.ndim != 4 or w.ndim != 4 or u.ndim != 4 or g.ndim != 3:
        return False

    B, T, Hg, K = q.shape
    H, V = u.shape[2:]
    if B == 0 or T == 0 or Hg == 0 or H == 0 or H % Hg != 0:
        return False
    if u.shape[:2] != (B, T):
        return False
    if initial_state is not None:
        return generic_can_use(
            q, k, w, u, g, initial_state, output_final_state,
            chunk_size=chunk_size, cu_seqlens=cu_seqlens,
        )

    if chunk_size != 64 or T % 64 != 0 or (K, V) not in ((64, 64), (128, 128)):
        return False
    if not _prefer_fused_tail(B, T, H, K):
        return False
    if k.shape != q.shape or w.shape != (B, T, H, K) or g.shape != (B, T, H):
        return False
    if q.dtype not in (torch.float16, torch.bfloat16):
        return False
    return q.is_contiguous() and all(
        x.dtype == q.dtype and x.is_contiguous() for x in (k, w, u, g)
    )


@libentry()
@triton.jit
def _chunk_gated_delta_rule_fused_tail_vblock_kernel(
    q,
    k,
    w,
    u,
    g,
    o,
    ht,
    scale: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    Hg: tl.constexpr,
    BT: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b = i_bh // H
    i_h = i_bh % H
    i_hg = i_h // (H // Hg)

    offs_t = tl.arange(0, BT)
    offs_k = tl.arange(0, K)
    offs_v = i_v * BV + tl.arange(0, BV)
    v_mask = offs_v < V

    h_acc = tl.zeros((K, BV), tl.float32)

    for i_t in range(0, tl.cdiv(T, BT)):
        t = i_t * BT + offs_t

        g_last = tl.load(g + (i_b * T + ((i_t + 1) * BT - 1)) * H + i_h).to(tl.float32)
        q_block = tl.load(
            q + (((i_b * T + t[:, None]) * Hg + i_hg) * K + offs_k[None, :])
        )
        k_t_block = tl.load(
            k + (((i_b * T + t[None, :]) * Hg + i_hg) * K + offs_k[:, None])
        )
        w_block = tl.load(
            w + (((i_b * T + t[:, None]) * H + i_h) * K + offs_k[None, :])
        )
        u_block = tl.load(
            u + (((i_b * T + t[:, None]) * H + i_h) * V + offs_v[None, :]),
            mask=v_mask[None, :],
            other=0.0,
        )
        g_vec = tl.load(g + (i_b * T + t) * H + i_h).to(tl.float32)

        if K == 128 and BV == 32:
            qw = tl.reshape(tl.permute(tl.join(q_block, w_block), (2, 0, 1)), (2 * BT, K))
            projection = tl.dot(qw, h_acc.to(q_block.dtype))
            q_h, w_h = tl.split(tl.permute(tl.reshape(projection, (2, BT, BV)), (1, 2, 0)))
            residual = u_block.to(tl.float32) - w_h
        else:
            residual = u_block.to(tl.float32) - tl.dot(w_block, h_acc.to(w_block.dtype))
            q_h = tl.dot(q_block, h_acc.to(q_block.dtype))
        residual_for_state = residual * tl.exp(g_last - g_vec)[:, None]
        h_acc = h_acc * tl.exp(g_last) + tl.dot(
            k_t_block, residual_for_state.to(k_t_block.dtype)
        )

        qk = tl.dot(q_block, k_t_block).to(tl.float32)
        causal = offs_t[:, None] >= offs_t[None, :]
        qk = tl.where(causal, qk * tl.exp(g_vec[:, None] - g_vec[None, :]), 0.0)
        out = (
            q_h * tl.exp(g_vec)[:, None]
            + tl.dot(qk.to(u_block.dtype), residual.to(u_block.dtype))
        ) * scale
        tl.store(
            o + (((i_b * T + t[:, None]) * H + i_h) * V + offs_v[None, :]),
            out,
            mask=v_mask[None, :],
        )

    ht_base = ((i_b * H + i_h) * K) * V
    tl.store(
        ht + ht_base + offs_k[:, None] * V + offs_v[None, :],
        h_acc,
        mask=v_mask[None, :],
    )


def chunk_gated_delta_rule_fused_tail_vblock(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor | None,
    *,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if initial_state is not None:
        return generic_fused_tail(q, k, w, u, g, initial_state, scale=scale)
    B, T, Hg, K = q.shape
    H, V = u.shape[2], u.shape[3]

    block_v = 32 if K == 128 else 16
    o = torch.empty_like(u)
    final_state = torch.empty(B, H, K, V, device=q.device, dtype=torch.float32)
    _chunk_gated_delta_rule_fused_tail_vblock_kernel[
        (triton.cdiv(V, block_v), B * H)
    ](
        q,
        k,
        w,
        u,
        g,
        o,
        final_state,
        scale=scale,
        T=T,
        H=H,
        Hg=Hg,
        BT=64,
        K=K,
        V=V,
        BV=block_v,
        num_warps=4,
        num_stages=1,
    )
    return o, final_state
