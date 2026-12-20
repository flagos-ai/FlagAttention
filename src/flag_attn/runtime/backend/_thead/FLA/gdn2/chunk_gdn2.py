# Copyright 2026 FlagOS Contributors
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""T-Head inference port of FLA fla/ops/gdn2/chunk_fwd.py (c3d83661)."""

import torch
import triton
import triton.language as tl

from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets


def _validate_chunk_gdn2_inputs(q, k, v, g, b, w, initial_state, state_v_first, chunk_size, cu_seqlens, chunk_indices):
    if q.ndim != 4 or k.shape != q.shape or g.shape != q.shape or b.shape != q.shape:
        raise ValueError("q, k, g and b must have the same [B, T, H, K] shape")
    if v.ndim != 4 or w.shape != v.shape or v.shape[:3] != q.shape[:3]:
        raise ValueError("v and w must have the same [B, T, H, V] shape")
    if chunk_size not in (16, 32, 64):
        raise ValueError("GDN2 supports chunk_size in {16, 32, 64}")
    batch, length, heads, keys = q.shape
    values = v.shape[-1]
    if not 0 < keys <= 256:
        raise ValueError("GDN2 supports key dimensions in [1, 256]")
    if cu_seqlens is not None:
        if batch != 1 or cu_seqlens.ndim != 1 or len(cu_seqlens) < 2:
            raise ValueError("Packed inputs require batch size 1 and a vector of sequence boundaries")
        if cu_seqlens.dtype not in (torch.int32, torch.int64) or cu_seqlens.device != q.device:
            raise ValueError("cu_seqlens must be an integer tensor on the input device")
        if chunk_indices is not None and (
            chunk_indices.ndim != 2
            or chunk_indices.shape[1] != 2
            or chunk_indices.dtype not in (torch.int32, torch.int64)
            or chunk_indices.device != q.device
        ):
            raise ValueError("chunk_indices must have shape [num_chunks, 2] and integer indices on the input device")
    if initial_state is not None:
        n = batch if cu_seqlens is None else len(cu_seqlens) - 1
        dims = (values, keys) if state_v_first else (keys, values)
        if initial_state.dtype != torch.float32 or initial_state.shape != (n, heads, *dims):
            raise ValueError(f"Expected float32 initial_state of shape {(n, heads, *dims)}")
    return batch, length, heads, keys, values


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
    """Run GDN2 over fixed-length batches or packed variable-length sequences."""
    batch, length, heads, keys, values = _validate_chunk_gdn2_inputs(
        q, k, v, g, b, w, initial_state, state_v_first, chunk_size, cu_seqlens, chunk_indices
    )
    if scale is None:
        scale = keys**-0.5
    if use_gate_in_kernel:
        if A_log is None and lower_bound is None:
            raise ValueError("In-kernel gating requires A_log when lower_bound is not set")
        if safe_gate and (lower_bound is None or not -5 <= lower_bound < 0):
            raise ValueError("safe_gate requires lower_bound in [-5, 0)")
        if A_log is not None:
            if A_log.numel() != heads:
                raise ValueError("A_log must contain one value per head")
            A_log = A_log.contiguous()
        if dt_bias is not None:
            if dt_bias.numel() != heads * keys:
                raise ValueError("dt_bias must contain H * K values")
            dt_bias = dt_bias.contiguous()
    else:
        A_log = dt_bias = lower_bound = None

    q, k, v, g, b, w = q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), b.contiguous(), w.contiguous()
    if initial_state is not None:
        if state_v_first:
            initial_state = initial_state.transpose(-1, -2)
        initial_state = initial_state.contiguous()

    # Both launches run the same two kernels. Omit masks and optional metadata
    # on dense prefill to keep small calls cheap and preserve 32-bit addressing.
    if (
        cu_seqlens is None
        and not return_intermediate_states
        and not use_gate_in_kernel
        and not use_qk_l2norm_in_kernel
        and length % 16 == 0
        and keys % 64 == 0
        and values % 64 == 0
        and max(q.numel(), v.numel(), batch * heads * keys * values) < 2**31
    ):
        return _chunk_gdn2_fwd_dense(q, k, v, g, b, w, scale, initial_state, output_final_state, state_v_first)
    return _chunk_gdn2_fwd_general(
        q,
        k,
        v,
        g,
        b,
        w,
        scale,
        initial_state,
        output_final_state,
        state_v_first,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        chunk_size,
        return_intermediate_states,
        use_qk_l2norm_in_kernel,
        A_log,
        dt_bias,
        lower_bound,
    )


@triton.jit
def _rowwise_inv_l2_norm(X, rows, valid, D: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    x = tl.load(X + rows[:, None] * D + col[None, :], valid[:, None] & (col[None, :] < D), 0).to(tl.float32)
    return 1.0 / tl.sqrt(tl.sum(x * x, 1) + 1e-12)


@triton.jit
def _chunk_gdn2_fwd_intra_kernel(
    Q,
    KIn,
    VIn,
    G,
    B,
    Write,
    Scale,
    QG,
    KG,
    W,
    U,
    Scores,
    Inv,
    Decay,
    NT,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    T=None,
    CU=None,
    Indices=None,
    ALog=None,
    Bias=None,
    Bound=None,
    DK: tl.constexpr = 0,
    DV: tl.constexpr = 0,
    RATIO: tl.constexpr = 1,
    NORM: tl.constexpr = False,
):
    # K/V are padded panel widths. DK/DV are the original input widths when T is provided.
    # One 16-token system per program. Pack the recurrent operands in BH,T order.
    pid = tl.program_id(0)
    # Visit consecutive heads of a time tile together on the input side.
    if T is None:
        idx = (pid // (NT * H) * H + pid % H) * NT + (pid // H) % NT
        bh = idx // NT
        c = idx % NT
        t = tl.arange(0, 16)
        rows = ((bh // H * NT + c) * 16 + t) * H + bh % H
    else:
        t = tl.arange(0, 16)
        head = pid % H
        tile = pid // H
        if CU is not None:
            outer = tile // RATIO
            seq = tl.load(Indices + 2 * outer).to(tl.int64)
            c = tl.load(Indices + 2 * outer + 1).to(tl.int64) * RATIO + tile % RATIO
            start = tl.load(CU + seq).to(tl.int64)
            length = tl.load(CU + seq + 1).to(tl.int64) - start
            if c * 16 >= length:
                return
            idx = head.to(tl.int64) * NT + tile
        else:
            start = (tile // NT).to(tl.int64) * T
            length = T
            c = tile % NT
            idx = ((tile // NT).to(tl.int64) * H + head) * NT + c
        valid = c * 16 + t < length
        rows = (start + c * 16 + t) * H + head
        if NORM:
            q_inv = _rowwise_inv_l2_norm(Q, rows, valid, DK, 256 if DK > 128 else 128 if DK > 64 else 64)
            k_inv = _rowwise_inv_l2_norm(KIn, rows, valid, DK, 256 if DK > 128 else 128 if DK > 64 else 64)
        alpha = tl.exp(tl.load(ALog + head).to(tl.float32)) if ALog is not None else 1.0
    tri = t[:, None] > t[None, :]
    eye = t[:, None] == t[None, :]
    scores = tl.full((16, 16), 0, tl.float32)
    lower = tl.full((16, 16), 0, tl.float32)
    # Keep scaled operands in FP32. Use three TF32 products for half-precision inputs.
    dot_precision: tl.constexpr = "ieee" if Q.dtype.element_ty == tl.float32 else "tf32x3"
    for j in tl.range(K // BK, num_stages=2):
        col = j * BK + tl.arange(0, BK)
        if T is None:
            ix = rows[:, None] * K + col[None, :]
            ox = (idx * 16 + t[:, None]) * K + col[None, :]
            g = tl.load(G + ix).to(tl.float32)
            q = tl.load(Q + ix)
            k = tl.load(KIn + ix)
            b = tl.load(B + ix)
        else:
            ix = rows[:, None] * DK + col[None, :]
            ox = (idx * 16 + t[:, None]) * K + col[None, :]
            mask = valid[:, None] & (col[None, :] < DK)
            q = tl.load(Q + ix, mask, 0)
            k = tl.load(KIn + ix, mask, 0)
            b = tl.load(B + ix, mask, 0)
            g = tl.load(G + ix, mask, 0).to(tl.float32)
            if NORM:
                q = (q * q_inv[:, None]).to(q.dtype)
                k = (k * k_inv[:, None]).to(k.dtype)
            if ALog is not None or Bound is not None:
                if Bias is not None:
                    g += tl.load(Bias + head * DK + col, col < DK, 0).to(tl.float32)[None, :]
                if Bound is not None:
                    g = Bound * tl.sigmoid(alpha * g)
                else:
                    # FastTwoSum recovers the low bits of 1 + x for x in [0, 1].
                    # Adding it back avoids log(1) for small x, with O(FP32 epsilon) relative error.
                    x = tl.exp(-tl.abs(g))
                    y = 1.0 + x
                    correction = x - (y - 1.0)
                    g = -alpha * (tl.maximum(g, 0.0) + (tl.log(y) + correction))
                # Zero log decay is the identity, even after bias and activation.
                g = tl.where(mask, g, 0.0)
        q = q.to(tl.float32)
        k = k.to(tl.float32)
        prefix = tl.cumsum(g * 1.4426950408889634, 0)
        last = tl.sum(tl.where(t[:, None] == 15, prefix, 0.0), 0)
        decay = tl.exp2(prefix)
        tl.store(Decay + idx * K + col, tl.exp2(last))
        tl.store(QG + ox, q * decay * Scale)
        tl.store(KG + ox, k * tl.exp2(last[None, :] - prefix))
        erase = k * b.to(tl.float32)
        # Center both factors to bound their range. For a wide dynamic range
        # evaluate only causal differences, never a large reciprocal decay.
        relative = prefix - 0.5 * last[None, :]
        if tl.max(tl.abs(relative)) < 8.0:
            left = tl.exp2(relative)
            # The reciprocal decay can push finite keys beyond the FP16 range.
            right = k * tl.exp2(-relative)
            scores = tl.dot(q * left, tl.trans(right), scores, input_precision=dot_precision)
            lower = tl.dot(erase * left, tl.trans(right), lower, input_precision=dot_precision)
        else:
            for r in range(16):
                gr = tl.sum(tl.where(t[:, None] == r, prefix, 0.0), 0)
                kr = tl.sum(tl.where(t[:, None] == r, k, 0.0), 0)
                weight = kr[None, :] * tl.exp2(tl.where(t[:, None] >= r, prefix - gr[None, :], 0.0))
                scores += tl.where(t[None, :] == r, tl.sum(q * weight, 1)[:, None], 0.0)
                lower += tl.where(t[None, :] == r, tl.sum(erase * weight, 1)[:, None], 0.0)
        tl.store(W + ox, erase * decay)

    tl.store(Scores + idx * 256 + t[:, None] * 16 + t[None, :], tl.where(tri | eye, scores * Scale, 0.0))
    # Strict lower triangular L has L**16 = 0. The three squarings build
    # (I-L)(I+L**2)(I+L**4)(I+L**8) = inverse(I+L).
    power = tl.where(tri, lower, 0.0)
    inv = eye.to(tl.float32) - power
    for _ in tl.static_range(3):
        power = tl.dot(power, power, input_precision=dot_precision)
        inv = tl.dot(inv, power, inv, input_precision=dot_precision)
    tl.store(Inv + idx * 256 + t[:, None] * 16 + t[None, :], inv)
    for j in tl.range(V // BV, num_stages=2):
        col = j * BV + tl.arange(0, BV)
        if T is None:
            ix = rows[:, None] * V + col[None, :]
            ox = (idx * 16 + t[:, None]) * V + col[None, :]
            x = tl.load(VIn + ix)
            w = tl.load(Write + ix)
        else:
            ix = rows[:, None] * DV + col[None, :]
            mask_v = valid[:, None] & (col[None, :] < DV)
            ox = (idx * 16 + t[:, None]) * V + col[None, :]
            x = tl.load(VIn + ix, mask_v, 0)
            w = tl.load(Write + ix, mask_v, 0)
        tl.store(U + ox, x * w)


@triton.jit
def _chunk_gdn2_fwd_intra_dense_kernel(
    Q,
    KIn,
    VIn,
    G,
    B,
    Write,
    Scale,
    QG,
    KG,
    W,
    U,
    Scores,
    Inv,
    Decay,
    NT,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    _chunk_gdn2_fwd_intra_kernel(Q, KIn, VIn, G, B, Write, Scale, QG, KG, W, U, Scores, Inv, Decay, NT, H, K, V, BK, BV)


@triton.jit
def _load_chunk_key_block(P, c, col: tl.constexpr, N: tl.constexpr, BK: tl.constexpr):
    p = tl.make_block_ptr(P + c * 16 * N, (16, N), (N, 1), (0, col), (16, BK), (1, 0))
    return tl.load(p)


@triton.jit
def _chunk_gdn2_fwd_h_o_kernel(
    QG,
    KG,
    W,
    U,
    Scores,
    Inv,
    Decay,
    H0,
    HT,
    O,
    NT,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    STORE_FINAL: tl.constexpr,
    T=None,
    CU=None,
    Offsets=None,
    History=None,
    DK: tl.constexpr = 0,
    DV: tl.constexpr = 0,
    RATIO: tl.constexpr = 1,
):
    # Keep S^T as V x K fragments. Both reads of the state use MMA operand A.
    bh = tl.program_id(1)
    vi = tl.program_id(0) * BV + tl.arange(0, BV)
    ki = tl.arange(0, BK)
    t = tl.arange(0, 16)
    if T is not None:
        seq, head = bh // H, bh % H
        if CU is not None:
            start = tl.load(CU + seq).to(tl.int64)
            length = tl.load(CU + seq + 1).to(tl.int64) - start
            first = tl.load(Offsets + seq).to(tl.int64)
            base = head.to(tl.int64) * NT + first * RATIO
        else:
            start = seq.to(tl.int64) * T
            length = T
            first = seq.to(tl.int64) * tl.cdiv(NT, RATIO)
            base = bh.to(tl.int64) * NT
        count = tl.cdiv(length, 16)
    else:
        count = NT
    state = ()
    for j in tl.static_range(K // BK):
        if HAS_INITIAL:
            if T is None:
                off = (bh * K + j * BK + ki[None, :]) * V + vi[:, None]
                s = tl.load(H0 + off)
            else:
                key = j * BK + ki[None, :]
                pos = (bh.to(tl.int64) * DK + key) * DV + vi[:, None]
                s = tl.load(H0 + pos, (key < DK) & (vi[:, None] < DV), 0.0)
        else:
            s = tl.full((BV, BK), 0, tl.float32)
        state += (s,)

    for c in tl.range(count, num_stages=2):
        if T is None:
            idx = bh * NT + c
        else:
            idx = base + c
            # Store the state before each caller-visible chunk, not every microtile.
            if History is not None:
                if c % RATIO == 0:
                    slot = (first + c // RATIO) * H + head
                    for j in tl.static_range(K // BK):
                        key = j * BK + ki[None, :]
                        history_pos = (slot * DK + key) * DV + vi[:, None]
                        tl.store(History + history_pos, state[j], (key < DK) & (vi[:, None] < DV))
        y = (idx * 16 + t[:, None]) * V + vi[None, :]
        u = tl.load(U + y)
        a = tl.load(Scores + idx * 256 + t[:, None] * 16 + t[None, :])
        pred = tl.full((BV, 16), 0, tl.float32)
        out = tl.full((BV, 16), 0, tl.float32)
        for j in tl.static_range(K // BK):
            w = _load_chunk_key_block(W, idx, j * BK, K, BK)
            q = _load_chunk_key_block(QG, idx, j * BK, K, BK)
            if W.dtype.element_ty == tl.float16:
                # Keep the recurrent state in FP32. Shift large rows by an exact power of two
                # so their FP16 projection operands stay below 2**15, then undo the shift.
                peak = tl.max(tl.abs(state[j]), 1)
                exponent = peak.to(tl.int32, bitcast=True) & 0x7F800000
                shift = tl.maximum(exponent - ((127 + 14) << 23), 0)
                scale = ((127 << 23) - shift).to(tl.float32, bitcast=True)
                restore = ((127 << 23) + shift).to(tl.float32, bitcast=True)
                h = (state[j] * scale[:, None]).to(w.dtype)
                pred += tl.dot(h, tl.trans(w)) * restore[:, None]
                out += tl.dot(h, tl.trans(q)) * restore[:, None]
            else:
                h = state[j].to(w.dtype)
                pred = tl.dot(h, tl.trans(w), pred, input_precision="ieee")
                out = tl.dot(h, tl.trans(q), out, input_precision="ieee")
        # Apply the triangular inverse once to (write - erase @ state).
        # This avoids pre-multiplying both the K and V panels by Inv.
        inv = tl.load(Inv + idx * 256 + t[:, None] * 16 + t[None, :])
        residual = tl.dot((tl.trans(u) - pred).to(u.dtype), tl.trans(inv), input_precision="ieee")
        delta = residual.to(u.dtype)
        if U.dtype.element_ty == tl.bfloat16:
            # Preserve low bits of the residual across recurrent updates.
            delta_lo = (residual - delta.to(tl.float32)).to(u.dtype)
        out = tl.dot(delta, tl.trans(a), out, input_precision="ieee")
        if T is None:
            dst = ((bh // H * NT + c) * 16 + t[:, None]) * H * V + (bh % H) * V + vi[None, :]
            tl.store(O + dst, tl.trans(out).to(u.dtype))
        else:
            token = c * 16 + t
            dst = ((start + token[:, None]) * H + head) * DV + vi[None, :]
            tl.store(O + dst, tl.trans(out).to(u.dtype), (token[:, None] < length) & (vi[None, :] < DV))

        updated = ()
        for j in tl.static_range(K // BK):
            kg = _load_chunk_key_block(KG, idx, j * BK, K, BK)
            d = tl.load(Decay + idx * K + j * BK + ki)
            part = tl.dot(delta, kg, state[j] * d[None, :], input_precision="ieee")
            if U.dtype.element_ty == tl.bfloat16:
                part = tl.dot(delta_lo, kg, part, input_precision="ieee")
            updated += (part,)
        state = updated

    if STORE_FINAL:
        for j in tl.static_range(K // BK):
            if T is None:
                off = (bh * K + j * BK + ki[None, :]) * V + vi[:, None]
                tl.store(HT + off, state[j])
            else:
                key = j * BK + ki[None, :]
                pos = (bh.to(tl.int64) * DK + key) * DV + vi[:, None]
                tl.store(HT + pos, state[j], (key < DK) & (vi[:, None] < DV))


@triton.jit
def _chunk_gdn2_fwd_h_o_dense_kernel(
    QG,
    KG,
    W,
    U,
    Scores,
    Inv,
    Decay,
    H0,
    HT,
    O,
    NT,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    STORE_FINAL: tl.constexpr,
):
    _chunk_gdn2_fwd_h_o_kernel(
        QG, KG, W, U, Scores, Inv, Decay, H0, HT, O, NT, H, K, V, BK, BV, HAS_INITIAL, STORE_FINAL
    )


def _chunk_gdn2_fwd_dense(q, k, v, g, b, w, scale, initial_state, output_final_state, state_v_first):
    B, T, H, K = q.shape
    V = v.shape[-1]
    nt = T // 16
    # Scratch is consumed in [B, H, T, D] order by the streaming loop.
    qg = torch.empty_like(q)
    kg = torch.empty_like(k)
    erase = torch.empty_like(k)
    u = torch.empty_like(v)
    a = q.new_empty(B, H, T, 16)
    inv = torch.empty_like(a)
    decay = q.new_empty(B, H, nt, K, dtype=torch.float32)
    out = torch.empty_like(v)
    final = q.new_empty(B, H, K, V, dtype=torch.float32) if output_final_state else None
    # FP32 dot operands need narrower K tiles to limit register spills.
    _chunk_gdn2_fwd_intra_dense_kernel[(B * H * nt,)](
        q,
        k,
        v,
        g,
        b,
        w,
        scale,
        qg,
        kg,
        erase,
        u,
        a,
        inv,
        decay,
        nt,
        H,
        K,
        V,
        16 if K == 64 else 32,
        64,
        num_warps=1,
        num_stages=2,
    )
    # Use 16 value rows per warp to keep the state in the MMA A layout.
    # Keep a complete K panel when it fits. Beyond 128 columns, stream
    # narrower tiles to limit live fragments and register spills.
    bk = K if K <= 128 else 64
    bv = 64 if K <= 128 else 32
    _chunk_gdn2_fwd_h_o_dense_kernel[(V // bv, B * H)](
        qg,
        kg,
        erase,
        u,
        a,
        inv,
        decay,
        initial_state,
        final,
        out,
        nt,
        H,
        K,
        V,
        bk,
        bv,
        initial_state is not None,
        output_final_state,
        num_warps=bv // 16,
        num_stages=2,
    )
    if state_v_first and final is not None:
        final = final.transpose(-1, -2).contiguous()
    return out, final


def _chunk_gdn2_fwd_general(
    q,
    k,
    v,
    g,
    b,
    w,
    scale,
    initial_state,
    output_final_state,
    state_v_first,
    cu_seqlens,
    cu_seqlens_cpu,
    chunk_indices,
    chunk_size,
    return_intermediate_states,
    normalize,
    A_log,
    dt_bias,
    lower_bound,
):
    batch, length, heads, keys = q.shape
    values = v.shape[-1]
    # Pad only the scratch panels. Input, output and saved state keep their original strides.
    pk = triton.cdiv(keys, 64) * 64
    bv = 64 if pk <= 128 and values >= 64 else 32
    pv = triton.cdiv(values, bv) * bv
    bk = pk if pk <= 128 else 64
    ratio = chunk_size // 16 if return_intermediate_states or chunk_indices is not None else 1
    offsets = None
    if cu_seqlens is None:
        nseq = batch
        nt = triton.cdiv(length, 16)
        chunks = triton.cdiv(length, chunk_size)
        chunk_indices = None
    else:
        cu_seqlens = cu_seqlens.contiguous()
        nseq = len(cu_seqlens) - 1
        # Each external chunk owns consecutive 16-token slots, even at sequence tails.
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, 16 * ratio, cu_seqlens_cpu)
        chunk_indices = chunk_indices.contiguous()
        offsets = prepare_chunk_offsets(cu_seqlens, 16 * ratio)
        chunks = len(chunk_indices)
        nt = chunks * ratio
    tiles = batch * heads * nt
    qg = q.new_empty(tiles, 16, pk)
    kg = torch.empty_like(qg)
    erase = torch.empty_like(qg)
    u = v.new_empty(tiles, 16, pv)
    scores = q.new_empty(tiles, 16, 16)
    inv = torch.empty_like(scores)
    decay = q.new_empty(tiles, pk, dtype=torch.float32)
    out = torch.empty_like(v)
    final = q.new_empty(nseq, heads, keys, values, dtype=torch.float32) if output_final_state else None
    history = q.new_empty(batch, chunks, heads, keys, values) if return_intermediate_states else None
    _chunk_gdn2_fwd_intra_kernel[(tiles,)](
        q,
        k,
        v,
        g,
        b,
        w,
        scale,
        qg,
        kg,
        erase,
        u,
        scores,
        inv,
        decay,
        nt,
        heads,
        pk,
        pv,
        # Keep FP32 normalization on 64-column tiles for reduction accuracy.
        64 if normalize and q.dtype == torch.float32 else 32,
        64 if pv % 64 == 0 else 32,
        length,
        cu_seqlens,
        chunk_indices,
        A_log,
        dt_bias,
        lower_bound,
        keys,
        values,
        ratio,
        normalize,
        num_warps=1,
        num_stages=2,
    )
    _chunk_gdn2_fwd_h_o_kernel[(pv // bv, nseq * heads)](
        qg,
        kg,
        erase,
        u,
        scores,
        inv,
        decay,
        initial_state,
        final,
        out,
        nt,
        heads,
        pk,
        pv,
        bk,
        bv,
        initial_state is not None,
        output_final_state,
        length,
        cu_seqlens,
        offsets,
        history,
        keys,
        values,
        ratio,
        num_warps=bv // 16,
        num_stages=2,
    )
    if state_v_first:
        if final is not None:
            final = final.transpose(-1, -2).contiguous()
        if history is not None:
            history = history.transpose(-1, -2).contiguous()
    if history is not None:
        return out, final, history
    return out, final
