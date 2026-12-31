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

"""Pure PyTorch reference implementation for Gated DeltaProduct."""

from __future__ import annotations

import torch


def _l2_normalize_ref(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def naive_recurrent_gated_delta_product(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    num_householder: int = 1,
    use_qk_l2norm_in_kernel: bool = False,
    compute_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reference recurrent implementation of Gated DeltaProduct.

    Args:
        q: Queries of shape ``[B, T, H, K]``.
        k: Keys of shape ``[B, T * num_householder, H, K]``.
        v: Values of shape ``[B, T * num_householder, H, V]``.
        g: Optional log-space forget gate of shape ``[B, T, H]``.
        beta: Update gate of shape ``[B, T * num_householder, H]``.
        scale: Query scale factor. Defaults to ``K ** -0.5``.
        cu_seqlens: Optional cumulative sequence lengths of shape ``[N + 1]``.
        initial_state: Optional initial state of shape ``[N, H, K, V]``.
        output_final_state: Whether to return the final state tensor.
        num_householder: Number of Householder reflections per token.
        use_qk_l2norm_in_kernel: Whether to L2-normalize ``q`` and ``k``.
        compute_dtype: Accumulation dtype (``torch.float32`` or ``torch.float64``).

    Returns:
        ``(o, final_state)`` where ``o`` has shape ``[B, T, H, V]`` and
        ``final_state`` has shape ``[N, H, K, V]`` if ``output_final_state``
        is True, otherwise ``None``.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 when using cu_seqlens, got {q.shape[0]}.")
        offsets = cu_seqlens.tolist()
        outputs = []
        final_states = []
        for i, (bos, eos) in enumerate(zip(offsets[:-1], offsets[1:])):
            o_i, h_i = naive_recurrent_gated_delta_product(
                q=q[:, bos:eos],
                k=k[:, bos * num_householder : eos * num_householder],
                v=v[:, bos * num_householder : eos * num_householder],
                g=None if g is None else g[:, bos:eos],
                beta=beta[:, bos * num_householder : eos * num_householder],
                scale=scale,
                cu_seqlens=None,
                initial_state=None if initial_state is None else initial_state[i : i + 1],
                output_final_state=output_final_state,
                num_householder=num_householder,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                compute_dtype=compute_dtype,
            )
            outputs.append(o_i)
            if output_final_state and h_i is not None:
                final_states.append(h_i)
        o_out = torch.cat(outputs, dim=1)
        h_out = torch.cat(final_states, dim=0) if output_final_state else None
        return o_out, h_out

    orig_dtype = q.dtype
    B, T, H, K = q.shape
    V = v.shape[-1]
    if k.shape != (B, T * num_householder, H, K):
        raise ValueError(f"Expected k shape {(B, T * num_householder, H, K)}, got {tuple(k.shape)}.")
    if v.shape != (B, T * num_householder, H, V):
        raise ValueError(f"Expected v shape {(B, T * num_householder, H, V)}, got {tuple(v.shape)}.")
    if beta.shape != (B, T * num_householder, H):
        raise ValueError(f"Expected beta shape {(B, T * num_householder, H)}, got {tuple(beta.shape)}.")
    if g is not None and g.shape != (B, T, H):
        raise ValueError(f"Expected g shape {(B, T, H)}, got {tuple(g.shape)}.")

    q_c = q.to(compute_dtype)
    k_c = k.to(compute_dtype)
    v_c = v.to(compute_dtype)
    beta_c = beta.to(compute_dtype)
    g_c = g.to(compute_dtype) if g is not None else None

    if use_qk_l2norm_in_kernel:
        q_c = _l2_normalize_ref(q_c)
        k_c = _l2_normalize_ref(k_c)

    q_c = q_c * scale

    if initial_state is not None:
        h = initial_state.to(compute_dtype).clone()
    else:
        h = torch.zeros(B, H, K, V, dtype=compute_dtype, device=q.device)

    out_steps = []
    for i in range(T):
        if g_c is not None:
            h = h * torch.exp(g_c[:, i, :])[..., None, None]
        for j in range(num_householder):
            step = i * num_householder + j
            k_ij = k_c[:, step, :, :]
            v_ij = v_c[:, step, :, :]
            beta_ij = beta_c[:, step, :]
            delta = (v_ij - (h * k_ij[..., None]).sum(dim=-2)) * beta_ij[..., None]
            h = h + k_ij[..., None] * delta[..., None, :]
        q_i = q_c[:, i, :, :]
        out_steps.append((h * q_i[..., None]).sum(dim=-2))

    o = torch.stack(out_steps, dim=1) if T > 0 else torch.empty(B, 0, H, V, dtype=compute_dtype, device=q.device)
    final_state = h.to(torch.float32) if (output_final_state and compute_dtype == torch.float32) else (h if output_final_state else None)
    return o.to(orig_dtype), final_state
