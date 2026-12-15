"""Fused state recurrence and output for fixed-length HCU GDN2 inference."""

import torch
import triton
import triton.language as tl


@triton.jit
def _state_output_kernel(
    QG,
    KG,
    W,
    U,
    G,
    A,
    H0,
    HT,
    O,
    T: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_H0: tl.constexpr,
    STORE_HT: tl.constexpr,
    COMPACT_DECAY: tl.constexpr,
):
    value = tl.program_id(0) * BV + tl.arange(0, BV)
    batch_head = tl.program_id(1)
    head = batch_head % H
    batch = batch_head // H
    key = tl.arange(0, BK)
    row = tl.arange(0, BT)
    state_offsets = (batch_head.to(tl.int64) * K + key[:, None]) * V + value[None, :]
    valid_state = (key[:, None] < K) & (value[None, :] < V)
    state = tl.full((BK, BV), 0, tl.float32)
    if HAS_H0:
        state = tl.load(H0 + state_offsets, valid_state, 0).to(tl.float32)
    # Unroll long 128-channel scans to overlap loads across adjacent chunks.
    UNROLL: tl.constexpr = 4 if BT == 16 and K == 128 and V == 128 and T >= 4096 else 1
    for chunk in tl.range(tl.cdiv(T, BT), loop_unroll_factor=UNROLL):
        token = chunk * BT + row
        token_head = (batch.to(tl.int64) * T + token) * H + head
        keys = token_head[:, None] * K + key[None, :]
        values = token_head[:, None] * V + value[None, :]
        valid_keys = (token[:, None] < T) & (key[None, :] < K)
        valid_values = (token[:, None] < T) & (value[None, :] < V)
        w = tl.load(W + keys, valid_keys, 0)
        u = tl.load(U + values, valid_values, 0)
        state_low = state.to(w.dtype)
        residual = (u - tl.dot(w, state_low)).to(u.dtype)
        qg = tl.load(QG + keys, valid_keys, 0)
        scores = tl.load(A + token_head[:, None] * BT + row[None, :], token[:, None] < T, 0)
        scores = tl.where(row[:, None] >= row[None, :], scores, 0.0)
        output = tl.dot(qg, state_low) * SCALE + tl.dot(scores, residual)
        tl.store(O + values, output, valid_values)
        if COMPACT_DECAY:
            chunk_head = (batch.to(tl.int64) * tl.cdiv(T, BT) + chunk) * H + head
            decay = tl.load(G + chunk_head * K + key, key < K, 0)
        else:
            last_token = min((chunk + 1) * BT, T) - 1
            last_head = (batch.to(tl.int64) * T + last_token) * H + head
            last_gate = tl.load(G + last_head * K + key, key < K, 0)
            decay = tl.exp2(last_gate)
        kg = tl.load(KG + keys, valid_keys, 0)
        state = state * decay[:, None] + tl.dot(tl.trans(kg), residual)
    if STORE_HT:
        tl.store(HT + state_offsets, state, valid_state)


def state_output(
    qg, kg, w, u, g, scores, scale, initial_state, output_final_state, compact_decay=False
):
    batch, length, heads, keys = qg.shape
    values = u.shape[-1]
    output = torch.empty_like(u)
    final = (
        qg.new_empty((batch, heads, keys, values), dtype=torch.float32)
        if output_final_state
        else None
    )
    # Limit the live state tile to 4096 floats and retain value-axis parallelism.
    block_v = 16 if keys > 128 or values <= 64 else 32
    block_k = max(16, triton.next_power_of_2(keys))
    # For 16-token tiles, assign one wave per 64 padded key channels.
    num_warps = max(1, block_k // 64) if scores.shape[-1] == 16 else 4
    _state_output_kernel[(triton.cdiv(values, block_v), batch * heads)](
        qg,
        kg,
        w,
        u,
        g,
        scores,
        initial_state,
        final,
        output,
        length,
        heads,
        keys,
        values,
        scores.shape[-1],
        block_k,
        block_v,
        scale,
        initial_state is not None,
        output_final_state,
        compact_decay,
        num_warps=num_warps,
        num_stages=1,
    )
    return output, final
