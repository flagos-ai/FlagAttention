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

import torch
import triton
import triton.language as tl

from flag_attn.FLA.gated_delta_rule.api import (
    _as_seq_first,
    _l2_normalize_last_dim,
    _validate_inputs,
    chunk_gated_delta_rule as _portable,
)
from flag_attn.FLA.gated_delta_rule.chunk import chunk_gated_delta_rule_fwd as _portable_fwd
from flag_attn.FLA.utils import SUPPRESS_LEVEL

from .utils import backend_opt_kwargs


@triton.jit
def _prepare_kernel(
    q,
    k,
    beta,
    g,
    gc,
    a,
    scores,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
):
    block, head = tl.program_id(0), tl.program_id(1)
    rows = tl.arange(0, BT)
    idx = (block * BT + rows) * H + head
    gate = tl.cumsum(tl.load(g + idx).to(tl.float32), axis=0)
    tl.store(gc + idx, gate)
    b = tl.load(beta + idx)
    key = tl.load(k + idx[:, None] * K + tl.arange(0, K)[None, :])
    query = tl.load(q + idx[:, None] * K + tl.arange(0, K)[None, :])
    rounded = gate.to(g.dtype.element_ty).to(tl.float32)
    local = tl.dot(query, tl.trans(key)) * tl.exp(rounded[:, None] - rounded[None, :])
    offsets = idx[:, None] * BT + rows[None, :]
    tl.store(scores + offsets, tl.where(rows[:, None] >= rows[None, :], local, 0.0))

    lower = tl.dot((b[:, None] * key).to(key.dtype), tl.trans(key))
    lower *= tl.exp(gate[:, None] - gate[None, :])
    lower = tl.where(rows[:, None] > rows[None, :], lower, 0.0)
    eye = rows[:, None] == rows[None, :]
    # The highest differing bit identifies the merge that joins two diagonal blocks.
    distance = rows[:, None] ^ rows[None, :]
    inv = eye.to(tl.float32) - tl.where(distance == 1, lower, 0.0)
    # Merge 2x2 inverses up to the fixed 64-token chunk.
    for level in tl.static_range(1, 6):
        # The lower-left block of the inverse is -D^{-1} C A^{-1}.
        cross = tl.where((distance >> level) == 1, lower, 0.0)
        block_inv = inv.to(key.dtype)
        tmp = tl.dot(cross.to(key.dtype), block_inv)
        inv -= tl.dot(block_inv, tmp.to(key.dtype))
    tl.store(a + offsets, inv)


@triton.jit
def _weak_decay(last):
    # Retaining more than 1/e of the state lets BF16 rounding errors accumulate across chunks.
    return last > -1.0


@triton.jit
def _wy_kernel(
    k,
    v,
    beta,
    g,
    a,
    w,
    u,
    residual,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    block, head = tl.program_id(0), tl.program_id(1)
    rows = tl.arange(0, BT)
    idx = (block * BT + rows) * H + head
    gate = tl.load(g + idx).to(tl.float32)
    b = tl.load(beta + idx)
    inv = tl.load(a + idx[:, None] * BT + rows[None, :])
    for j in range(K // BD):
        offs = idx[:, None] * K + j * BD + tl.arange(0, BD)[None, :]
        key = tl.load(k + offs)
        z = (key * b[:, None] * tl.exp(gate)[:, None]).to(key.dtype)
        tl.store(w + offs, tl.dot(inv, z))
    if residual is not None:
        last = tl.load(g + (block * BT + BT - 1) * H + head).to(tl.float32)
    for j in range(V // BD):
        offs = idx[:, None] * V + j * BD + tl.arange(0, BD)[None, :]
        value = tl.load(v + offs)
        result = tl.dot(inv, (value * b[:, None]).to(value.dtype))
        tl.store(u + offs, result)
        if residual is not None:
            if _weak_decay(last):
                tl.store(residual + offs, result - result.to(value.dtype).to(tl.float32))


@triton.jit
def _state_kernel(
    q,
    k,
    w,
    u,
    residual,
    g,
    scores,
    o,
    ht,
    scale,
    T: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    iv, bh = tl.program_id(0), tl.program_id(1)
    batch, head = bh // H, bh % H
    rows = tl.arange(0, BT)
    keys = tl.arange(0, K)
    cols = iv * BV + tl.arange(0, BV)
    # Keep the full key axis in one tile and consume the old state before updating it.
    state = tl.zeros([K, BV], tl.float32)
    state_offsets = keys[:, None] * V + cols[None, :]
    for i in range(T // BT):
        base = (batch * T + i * BT) * H + head
        idx = base + rows * H
        kv = idx[:, None] * K + keys[None, :]
        vv = idx[:, None] * V + cols[None, :]
        weight = tl.load(w + kv)
        key = tl.load(k + kv)
        value = tl.load(u + vv)
        gate = tl.load(g + idx).to(tl.float32)
        last = tl.load(g + base + (BT - 1) * H).to(tl.float32)
        old = state.to(weight.dtype)
        query = tl.load(q + kv)
        attn = tl.load(scores + idx[:, None] * BT + rows[None, :])
        delta = value - tl.dot(weight, old)
        if residual is not None:
            if _weak_decay(last):
                delta += tl.load(residual + vv).to(tl.float32)
        inter = tl.dot(query, old) * tl.exp(gate)[:, None]
        local = tl.dot(attn, delta.to(key.dtype))
        if residual is not None:
            if _weak_decay(last):
                local += tl.dot(attn, (delta - delta.to(key.dtype).to(tl.float32)).to(key.dtype))
        tl.store(o + vv, (inter + local) * scale)
        update = delta * tl.exp(last - gate)[:, None]
        state = state * tl.exp(last) + tl.dot(tl.trans(key), update.to(key.dtype))
        if residual is not None:
            if _weak_decay(last):
                state += tl.dot(tl.trans(key), (update - update.to(key.dtype).to(tl.float32)).to(key.dtype))
    if ht is not None:
        tl.store(ht + bh * K * V + state_offsets, state)


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
):
    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    chunk_size = 64
    if not (
        initial_state is None
        and cu_seqlens is None
        and SUPPRESS_LEVEL < 3
        and length > 128
        and length % chunk_size == 0
        and key_dim in (64, 128, 256)
        and value_dim in (64, 128, 256)
        and batch > 0
        and 0 < batch * heads <= 65535
        and batch * length * heads * max(key_dim, value_dim) < 2**31
        and v.ndim == 4
        and q.shape == k.shape
        and q.shape[:3] == v.shape[:3] == beta.shape == g.shape
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.dtype == k.dtype == v.dtype == g.dtype == beta.dtype
    ):
        return _portable_fwd(q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens)

    q, k, v, g, beta = (x.contiguous() for x in (q, k, v, g, beta))
    gate = torch.empty_like(g)
    inverse = k.new_empty((batch, length, heads, chunk_size))
    scores = torch.empty_like(inverse)
    w = torch.empty_like(k)
    u = torch.empty_like(v)
    residual = torch.empty_like(v) if v.dtype == torch.bfloat16 else None
    output = torch.empty_like(v)
    final_state = None
    if output_final_state:
        final_state = q.new_empty((batch, heads, key_dim, value_dim), dtype=torch.float32)

    grid = (batch * length // chunk_size, heads)
    options = backend_opt_kwargs()
    _prepare_kernel[grid](
        q, k, beta, g, gate, inverse, scores,
        heads, key_dim, chunk_size,
        num_warps=8, num_stages=1, **options,
    )
    _wy_kernel[grid](
        k, v, beta, gate, inverse, w, u, residual,
        heads, key_dim, value_dim, chunk_size, min(128, key_dim, value_dim),
        num_warps=8, num_stages=1, **options,
    )
    block_v = 64
    _state_kernel[(value_dim // block_v, batch * heads)](
        q, k, w, u, residual, gate, scores, output, final_state, scale,
        length, heads, key_dim, value_dim, chunk_size, block_v,
        num_warps=8, num_stages=1, **options,
    )
    return gate, output, inverse, final_state, None, None, None


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    BT: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    head_first: bool = True,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Public wrapper for the chunk gated delta rule forward operator.

    Inputs follow common FLA layouts:
    - ``head_first=True``: q/k/v are ``[B, H, T, D]`` and beta/g are ``[B, H, T]``.
    - ``head_first=False``: q/k/v are ``[B, T, H, D]`` and beta/g are ``[B, T, H]``.

    q/k may use fewer heads than v when the q/k head count divides the v head count.
    """
    seq_axis = 2 if head_first else 1
    if BT != 64 or not isinstance(q, torch.Tensor) or q.ndim != 4 or q.shape[seq_axis] <= 128:
        return _portable(
            q, k, v, beta, g, BT=BT, initial_state=initial_state,
            output_final_state=output_final_state, cu_seqlens=cu_seqlens,
            head_first=head_first, scale=scale, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

    q_seq = _as_seq_first(q, name="q", head_first=head_first, expected_ndim=4)
    k_seq = _as_seq_first(k, name="k", head_first=head_first, expected_ndim=4)
    v_seq = _as_seq_first(v, name="v", head_first=head_first, expected_ndim=4)
    beta_seq = _as_seq_first(beta, name="beta", head_first=head_first, expected_ndim=3)
    g_seq = _as_seq_first(g, name="g", head_first=head_first, expected_ndim=3)

    _validate_inputs(q_seq, k_seq, v_seq, beta_seq, g_seq, initial_state, cu_seqlens)

    if scale is None:
        scale = k_seq.shape[-1] ** -0.5

    if use_qk_l2norm_in_kernel:
        q_seq = _l2_normalize_last_dim(q_seq)
        k_seq = _l2_normalize_last_dim(k_seq)

    _, o, _, final_state, _, _, _ = chunk_gated_delta_rule_fwd(
        q=q_seq,
        k=k_seq,
        v=v_seq,
        g=g_seq,
        beta=beta_seq,
        scale=float(scale),
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )

    if head_first:
        o = o.transpose(1, 2)
    return o, final_state
