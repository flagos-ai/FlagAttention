# Copyright 2026 FlagOS Contributors

# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501

"""Native GDN pipeline: preprocess, recompute W/U, update state, project output."""

import logging

import torch
import triton

from .layout import contiguous

from ..chunk_delta_h import (
    _dense_state,
    chunk_gated_delta_rule_fwd_h,
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
)
from .chunk_fused_tail_vblock import (
    can_use_fused_tail_vblock,
    chunk_gated_delta_rule_fused_tail_vblock,
)
from .chunk_fused_forward import (
    can_use_two_kernel_fused_forward,
    chunk_gdn_two_kernel_fwd,
)
from ..chunk_o import chunk_fwd_o
from .fused_cumsum_kkt_solve_tril import (
    prepare_dense_chunk,
    chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril,
)
from flag_attn.FLA.utils import SUPPRESS_LEVEL
from .wy_fast import _tiled_wu, _use_tle_recompute_w_u, recompute_w_u_fwd

logger = logging.getLogger(__name__)


def _chunk_size_for_sequence(T: int, is_varlen: bool) -> int:
    if is_varlen:
        return 64
    return min(64, max(16, 1 << (T - 1).bit_length()))


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
):
    if scale is None:
        scale = k.shape[-1] ** -0.5
    return _chunk_gated_delta_rule_fwd(
        q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens,
        output_only=False,
    )


def _chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
    *,
    output_only: bool,
):
    logger.debug("GEMS CHUNK GATED DELTA RULE FWD")
    gate_dtype = g.dtype
    q_contiguous = q.is_contiguous()
    k_contiguous = k.is_contiguous()
    v_contiguous = v.is_contiguous()
    g_contiguous = g.is_contiguous()
    beta_contiguous = beta.is_contiguous()
    initial_state_contiguous = initial_state is None or initial_state.is_contiguous()
    cu_seqlens_contiguous = cu_seqlens is None or cu_seqlens.is_contiguous()
    if not (
        q_contiguous
        and k_contiguous
        and v_contiguous
        and g_contiguous
        and beta_contiguous
        and initial_state_contiguous
        and cu_seqlens_contiguous
    ):
        if not q_contiguous:
            q = contiguous(q)
        if not k_contiguous:
            k = contiguous(k)
        if not v_contiguous:
            v = contiguous(v)
        if not g_contiguous:
            g = contiguous(g)
        if not beta_contiguous:
            beta = contiguous(beta)
        if not initial_state_contiguous:
            initial_state = contiguous(initial_state)
        if not cu_seqlens_contiguous:
            cu_seqlens = contiguous(cu_seqlens)

    # Both entry points use the same chunk boundaries. At each boundary the FP32
    # state is cast to the input dtype, so an extra boundary can introduce overflow.
    chunk_size = _chunk_size_for_sequence(q.shape[1], cu_seqlens is not None)

    if can_use_two_kernel_fused_forward(
        q=q,
        k=k,
        v=v,
        beta=beta,
        g=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    ):
        g, A = chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril(
            g=g,
            k=k,
            beta=beta,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            output_dtype=k.dtype,
        )
        o, final_state = chunk_gdn_two_kernel_fwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            A=A,
            g=g,
            scale=float(scale),
        )
        return g.to(gate_dtype), o, A, final_state, None, None, None

    dense_prefill = (
        SUPPRESS_LEVEL < 3
        and initial_state is None
        and cu_seqlens is None
        and chunk_size == 64
        and q.shape[1] % chunk_size == 0
        and k.shape[-1] == v.shape[-1]
        and k.dtype == v.dtype == beta.dtype
        and k.dtype in (torch.float16, torch.bfloat16)
        and k.shape[-1] in (64, 128, 256)
        and _use_tle_recompute_w_u(cu_seqlens)
    )
    streams = q.shape[0] * v.shape[2]
    project = dense_prefill and q.shape[1] >= 512 and streams >= 32 and q.dtype == k.dtype
    if project and output_only:
        g, scores, w, u = prepare_dense_chunk(
            q, k, v, g, beta, value_major=v.shape[-1] == 128,
        )
        A = None
    else:
        scores = None
        if project:
            scores = q.new_empty(
                (q.shape[0], q.shape[1] // chunk_size, v.shape[2], chunk_size, chunk_size)
            )
        g, A = chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril(
            g=g,
            k=k,
            beta=beta,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            output_dtype=k.dtype,
            projection=(q, scores) if project else None,
        )
        if project:
            w, u = _tiled_wu(k, v, beta, g, A, head_major=True)
    if project:
        o, final_state = dense_prefill_output(q, k, v, g, scores, w, u, scale, output_final_state)
        gate_out = None if output_only else g.to(gate_dtype)
        return gate_out, o, A, final_state, None, None, None
    if dense_prefill and (k.shape[-1] == 128 or (k.shape[-1] == 256 and k.dtype == torch.bfloat16)):
        h, v_new, final_state = dense_prefill_state(k, v, beta, g, A, output_final_state)
    else:
        block_v = 128 if v.shape[-1] == 128 else 64
        pipe_stages = 5 if v.shape[-1] >= 256 else (3 if v.shape[-1] == 128 else 2)
        w, u = recompute_w_u_fwd(
            k=k,
            v=v,
            beta=beta,
            A=A,
            g_cumsum=g,
            cu_seqlens=cu_seqlens,
            block_v=block_v,
            pipe_stages=pipe_stages,
        )
        if SUPPRESS_LEVEL < 3 and can_use_fused_tail_vblock(
            q=q,
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
        ):
            o, final_state = chunk_gated_delta_rule_fused_tail_vblock(
                q=q,
                k=k,
                w=w,
                u=u,
                g=g,
                initial_state=initial_state,
                scale=scale,
            )
            return g.to(gate_dtype), o, A, final_state, None, None, None
        h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
        )
    o = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    if SUPPRESS_LEVEL < 3:
        return g.to(gate_dtype), o, A, final_state, None, None, None
    elif SUPPRESS_LEVEL >= 3:
        return g.to(gate_dtype), o, A, final_state, w, h, v_new


# C550 dense prefill: Copyright 2026 FlagOS Contributors (Apache-2.0).
def dense_prefill_state(k, v, beta, gate, inverse, output_final_state):
    batch, length, key_heads, dim = k.shape
    heads = v.shape[2]
    chunk_size = inverse.shape[-1]
    chunks = length // chunk_size
    head_major = dim == 128
    w, u = _tiled_wu(k, v, beta, gate, inverse, head_major)
    if not head_major:
        return chunk_gated_delta_rule_fwd_h(
            k=k, w=w, u=u, g=gate, output_final_state=output_final_state,
            chunk_size=chunk_size,
        )

    history = k.new_empty((batch, chunks, heads, dim, dim))
    residuals = torch.empty_like(v)
    final = k.new_empty((batch, heads, dim, dim), dtype=torch.float32) if output_final_state else None
    _dense_state[lambda meta: (dim // meta["BV"], batch * heads)](
        k, w, u, gate, history, residuals, final, None, None, None, 1., chunks,
        heads, key_heads, dim, chunk_size, STORE_FINAL=output_final_state, PROJECT_OUTPUT=False, GATE_HEAD_MAJOR=False, VALUE_MAJOR=False,
    )
    return history, residuals, final


def dense_prefill_output(q, k, v, gate, scores, w, u, scale, output_final_state):
    """Project the prepared local scores while each boundary state is in registers."""
    batch, length, key_heads, dim = k.shape
    heads = v.shape[2]
    chunk_size = scores.shape[-1]
    chunks = length // chunk_size
    output = torch.empty_like(v)
    final = k.new_empty((batch, heads, dim, dim), dtype=torch.float32) if output_final_state else None
    def grid(meta):
        return (dim // meta["BV"], batch * heads)

    if dim <= 128:
        _dense_state[grid](
            k, w, u, gate, None, None, final, q, scores, output, scale, chunks,
            heads, key_heads, dim, chunk_size, STORE_FINAL=output_final_state, PROJECT_OUTPUT=True,
            GATE_HEAD_MAJOR=gate.stride(1) == 1, VALUE_MAJOR=u.ndim == 5,
        )
        return output, final
    # The full chunks have identical K/V widths. The largest token, score,
    # or final-state buffer bounds every flattened offset in the fused kernel.
    wide_offsets = max(w.numel(), scores.numel(), batch * heads * dim * dim) >= 2**31
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k, v=u, w=w, v_new=None, g=gate, gk=None, h=None, h0=None, ht=final,
        q=q, scores=scores, o=output, scale=scale, cu_seqlens=None, chunk_offsets=None,
        T=length, H=heads, Hg=key_heads, K=dim, V=dim, BT=chunk_size,
        STREAM_BUCKET=triton.next_power_of_2(batch * heads),
        CHUNK_BUCKET=triton.next_power_of_2(chunks),
        PROJECT_OUTPUT=True, WIDE_OFFSETS=wide_offsets,
        scenario="fullstage",
    )
    return output, final
