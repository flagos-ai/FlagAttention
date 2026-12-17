"""Hygon GDN2 forward for fixed-length inputs with a fused state/output kernel."""

import torch
import triton
import triton.language as tl

from flag_attn.gdn2.chunk import _l2_normalize_kernel, chunk_gdn2 as generic_chunk_gdn2
from flag_attn.gdn2.native.chunk_fwd import RCP_LN2
from flag_attn.gdn2.native.chunk_intra import chunk_gdn2_fwd_intra
from flag_attn.gdn2.native.gate import kda_gate_chunk_cumsum

from .state_output import state_output


@triton.jit
def _log2_prefix_kernel(
    G,
    Out,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    SCALE: tl.constexpr,
):
    token = tl.program_id(1) * BT + tl.arange(0, BT)
    key = tl.program_id(0) * BK + tl.arange(0, BK)
    bh = tl.program_id(2)
    head = ((bh // H).to(tl.int64) * T + token) * H + bh % H
    offsets = head[:, None] * K + key[None, :]
    valid = (token[:, None] < T) & (key[None, :] < K)
    g = tl.load(G + offsets, valid, 0).to(tl.float32)
    tl.store(Out + offsets, tl.cumsum(g * SCALE, axis=0), valid)


@triton.jit
def _prepare_kernel(
    Q,
    Kptr,
    Vptr,
    G,
    B,
    BetaV,
    Qg,
    Decay,
    W,
    U,
    Kg,
    A,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
    LOG2E: tl.constexpr,
):
    chunk, bh = tl.program_id(0), tl.program_id(1)
    row = tl.arange(0, 16)
    token = chunk * 16 + row
    head = ((bh // H).to(tl.int64) * T + token) * H + bh % H
    key = tl.arange(0, BK)
    val = tl.arange(0, BV)
    keys = head[:, None] * K + key[None, :]
    vals = head[:, None] * V + val[None, :]
    mk = (token[:, None] < T) & (key[None, :] < K)
    mv = (token[:, None] < T) & (val[None, :] < V)
    q = tl.load(Q + keys, mk, 0).to(tl.float32)
    k = tl.load(Kptr + keys, mk, 0)
    b = tl.load(B + keys, mk, 0)
    g = tl.load(G + keys, mk, 0).to(tl.float32)
    prefix = tl.cumsum(g * LOG2E, axis=0)
    tl.store(Qg + keys, q * tl.exp2(prefix), mk)
    # Form pairwise gate differences before exponentiation for unbounded gates.
    causal = row[:, None] >= row[None, :]
    diff = prefix[:, None, :] - prefix[None, :, :]
    kj = k[None, :, :].to(tl.float32) * tl.exp2(tl.where(causal[:, :, None], diff, 0.0))
    score = tl.sum(q[:, None, :] * kj, 2) * SCALE
    tl.store(A + head[:, None] * 16 + row[None, :], tl.where(causal, score, 0), token[:, None] < T)
    kb = k.to(tl.float32) * b.to(tl.float32)
    lower = tl.where(row[:, None] > row[None, :], -tl.sum(kb[:, None, :] * kj, 2), 0)
    inv = lower
    for i in tl.static_range(2, 16):
        coeff = tl.gather(lower, tl.full((1, 16), i, tl.int32), axis=0).reshape((16,))
        solved = coeff + tl.sum(coeff[:, None] * inv, 0)
        inv = tl.where(row[:, None] == i, solved[None, :], inv)
    inv = (inv + (row[:, None] == row[None, :])).to(k.dtype)
    v = tl.load(Vptr + vals, mv, 0)
    beta_v = tl.load(BetaV + vals, mv, 0)
    tl.store(U + vals, tl.dot(inv, (v * beta_v).to(v.dtype)), mv)
    tl.store(W + keys, tl.dot(inv, ((k * b).to(k.dtype) * tl.exp2(prefix)).to(k.dtype)), mk)
    # Zero-padded gate rows leave the final prefix unchanged in a tail chunk.
    last = tl.gather(prefix, tl.full((1, BK), 15, tl.int32), axis=0)
    chunk_head = (bh.to(tl.int64) // H * tl.cdiv(T, 16) + chunk) * H + bh % H
    tl.store(Decay + chunk_head * K + key, tl.exp2(last.reshape((BK,))), key < K)
    tl.store(Kg + keys, k * tl.exp2(last - prefix), mk)


def prepare(q, k, v, g, b, w, scale, log2e):
    batch, length, heads, keys = k.shape
    values = v.shape[-1]
    qg = torch.empty_like(q)
    decay = g.new_empty((batch, triton.cdiv(length, 16), heads, keys), dtype=torch.float32)
    weights, u, kg = torch.empty_like(k), torch.empty_like(v), torch.empty_like(k)
    scores = k.new_empty(batch, length, heads, 16)
    _prepare_kernel[(triton.cdiv(length, 16), batch * heads)](
        q,
        k,
        v,
        g,
        b,
        w,
        qg,
        decay,
        weights,
        u,
        kg,
        scores,
        length,
        heads,
        keys,
        values,
        max(16, triton.next_power_of_2(keys)),
        max(16, triton.next_power_of_2(values)),
        scale,
        log2e,
        num_warps=4,
        num_stages=1,
    )
    return qg, decay, weights, u, kg, scores


def chunk_gdn2(
    q,
    k,
    v,
    g,
    b,
    w,
    *,
    A_log=None,
    dt_bias=None,
    scale=None,
    initial_state=None,
    output_final_state=False,
    state_v_first=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    safe_gate=False,
    lower_bound=None,
    chunk_size=16,
    return_intermediate_states=False,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    chunk_indices=None,
):
    """Run fixed-length half-precision inference on HCU, with the shared fallback for other modes."""
    if (
        cu_seqlens is not None
        or return_intermediate_states
        or state_v_first
        or q.dtype not in (torch.float16, torch.bfloat16)
        or q.dtype != k.dtype
        or q.dtype != v.dtype
        or q.ndim != 4
        or any(x.shape != q.shape for x in (k, g, b))
        or v.ndim != 4
        or w.shape != v.shape
        or v.shape[:3] != q.shape[:3]
        or not 0 < q.shape[-1] <= 256
        or chunk_size not in (16, 32, 64)
        or (initial_state is not None and initial_state.dtype != torch.float32)
        or (
            use_gate_in_kernel
            and (
                A_log is None or (safe_gate and (lower_bound is None or not -5 <= lower_bound < 0))
            )
        )
    ):
        return generic_chunk_gdn2(
            q,
            k,
            v,
            g,
            b,
            w,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            chunk_size=chunk_size,
            return_intermediate_states=return_intermediate_states,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
        )

    q, k, v, g, b, w = (x.contiguous() for x in (q, k, v, g, b, w))
    batch, length, heads, keys = q.shape
    if scale is None:
        scale = keys**-0.5
    if use_qk_l2norm_in_kernel and q.numel():
        q_norm, k_norm = torch.empty_like(q), torch.empty_like(k)
        _l2_normalize_kernel[(q.numel() // keys,)](
            q, k, q_norm, k_norm, keys, triton.next_power_of_2(keys)
        )
        q, k = q_norm, k_norm
    # Pairwise preparation saves launches on small grids; the split kernels
    # have higher throughput once thousands of chunk/head tiles are available.
    use_fused_prepare = (
        chunk_size == 16
        and keys <= 64
        and v.shape[-1] <= 64
        and batch * heads * triton.cdiv(length, 16) <= 4096
        and not use_gate_in_kernel
        and not safe_gate
        and b.dtype == k.dtype
        and w.dtype == v.dtype
    )
    if use_fused_prepare:
        qg, state_gate, weights, values, kg, scores = prepare(q, k, v, g, b, w, scale, RCP_LN2)
    else:
        if use_gate_in_kernel:
            prefix = kda_gate_chunk_cumsum(
                g=g,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=RCP_LN2,
                chunk_size=chunk_size,
                chunk_indices=chunk_indices,
                lower_bound=lower_bound,
            )
        else:
            prefix = torch.empty_like(g, dtype=torch.float32)
            grid = (triton.cdiv(keys, 64), triton.cdiv(length, chunk_size), batch * heads)
            _log2_prefix_kernel[grid](g, prefix, length, heads, keys, chunk_size, 64, RCP_LN2)

        weights, values, qg, kg, scores, _ = chunk_gdn2_fwd_intra(
            q=q,
            k=k,
            v=v,
            gk=prefix,
            b=b,
            w_gate=w,
            scale=scale,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            safe_gate=safe_gate,
            disable_recompute=True,
        )
        state_gate = prefix

    return state_output(
        qg,
        kg,
        weights,
        values,
        state_gate,
        scores,
        scale,
        initial_state.contiguous() if initial_state is not None else None,
        output_final_state,
        compact_decay=use_fused_prepare,
    )
