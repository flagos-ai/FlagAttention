# Copyright 2026 FlagOS Contributors

# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501

import torch
import triton
import triton.language as tl

from flag_attn.FLA.compat import libentry, libtuner
from flag_attn.FLA.index import prepare_chunk_indices, prepare_chunk_offsets
from flag_attn.FLA.utils import exp
from flag_attn.FLA.utils import use_cuda_graph

NUM_WARPS = [2, 4, 8, 16]
# Multiple stages can exceed C550's 64 KiB of shared memory with unrolled K tiles.
NUM_STAGES = [1]


def _prune_state_k_tiles(configs, named_args, **kwargs):
    """Skip wider K tiles when the smallest tile already covers the head."""
    dim_k = kwargs["K"] if "K" in kwargs else named_args["K"]
    max_tile = max(64, triton.next_power_of_2(dim_k))
    project = kwargs["PROJECT_OUTPUT"] if "PROJECT_OUTPUT" in kwargs else named_args["PROJECT_OUTPUT"]
    # Projection keeps Q @ state live alongside the recurrence. Narrow V tiles
    # fit both accumulators on the C550; the standalone recurrence also uses BV=64.
    return [
        config for config in configs if config.kwargs["BK"] <= max_tile
        and (config.kwargs["BV"] <= 32 if project else config.num_warps <= 4)
    ]


@libentry()
@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "SAVE_NEW_VALUE": lambda args: args["v_new"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@libtuner(
    configs=[
        triton.Config({"BV": BV, "BK": BK}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8]
        for num_stages in NUM_STAGES
        for BV in [16, 32, 64]
        for BK in [64, 128]
    ],
    key=[
        "STREAM_BUCKET",
        "CHUNK_BUCKET",
        "H",
        "K",
        "V",
        "BT",
        "IS_VARLEN",
        "USE_INITIAL_STATE",
        "STORE_FINAL_STATE",
        "PROJECT_OUTPUT",
        "WIDE_OFFSETS",
    ],
    prune_configs_by={"early_config_prune": _prune_state_k_tiles},
    use_cuda_graph=use_cuda_graph,
)
@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    q,
    scores,
    o,
    scale,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
    STREAM_BUCKET: tl.constexpr,
    CHUNK_BUCKET: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    PROJECT_OUTPUT: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    if PROJECT_OUTPUT:
        # Traverse batches within each head; state storage remains batch-major.
        batches = tl.num_programs(1) // H
        i_h, i_n = i_nh // batches, i_nh % batches
        i_nh = i_n * H + i_h
    else:
        i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        if WIDE_OFFSETS:
            bos = i_n.to(tl.int64) * T
        else:
            bos = i_n * T
        eos = bos + T
        NT = tl.cdiv(T, BT)
        boh = i_n.to(tl.int64) * NT

    tl.static_assert(K <= 4 * BK)
    # Projected dense prefill is launched only for complete time chunks.
    FULL: tl.constexpr = PROJECT_OUTPUT and K % BK == 0 and V % BV == 0
    CHECK: tl.constexpr = () if FULL else (0, 1)
    PAD: tl.constexpr = "" if FULL else "zero"
    b_h1 = tl.zeros([BK, BV], dtype=tl.float32)
    if K > BK:
        b_h2 = tl.zeros([BK, BV], dtype=tl.float32)
    if K > 2 * BK:
        b_h3 = tl.zeros([BK, BV], dtype=tl.float32)
    if K > 3 * BK:
        b_h4 = tl.zeros([BK, BV], dtype=tl.float32)

    if PROJECT_OUTPUT:
        tl.static_assert(USE_G and not IS_VARLEN)
        q += (bos * Hg + i_h // (H // Hg)).to(tl.int64) * K
        o += (bos * H + i_h).to(tl.int64) * V
        scores += (boh * H + i_h).to(tl.int64) * BT * BT
    else:
        h += (boh.to(tl.int64) * H + i_h) * K * V
    if WIDE_OFFSETS:
        key_base = (bos.to(tl.int64) * Hg + i_h // (H // Hg)) * K
        token_head = bos.to(tl.int64) * H + i_h
    else:
        key_base = ((bos * Hg + i_h // (H // Hg)) * K).to(tl.int64)
        token_head = bos * H + i_h
    k += key_base
    if PROJECT_OUTPUT:
        # Dense W/U scratch has shape [batch, head, time, feature].
        base = i_nh.to(tl.int64) * T
        stride_v = V
        stride_w = K
    else:
        base = token_head
        stride_v = H * V
        stride_w = H * K
    v += (base * V).to(tl.int64)
    w += (base * K).to(tl.int64)
    if SAVE_NEW_VALUE:
        v_new += (bos.to(tl.int64) * H + i_h) * V
    stride_h = H * K * V
    stride_k = Hg * K
    if USE_INITIAL_STATE:
        h0 = h0 + i_nh * K * V
    if STORE_FINAL_STATE:
        ht = ht + i_nh.to(tl.int64) * K * V

    if USE_INITIAL_STATE:
        p_h0_1 = tl.make_block_ptr(h0, (K, V), (V, 1), (0, i_v * BV), (BK, BV), (1, 0))
        b_h1 += tl.load(p_h0_1, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
        if K > BK:
            p_h0_2 = tl.make_block_ptr(
                h0, (K, V), (V, 1), (BK, i_v * BV), (BK, BV), (1, 0)
            )
            b_h2 += tl.load(p_h0_2, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
        if K > 2 * BK:
            p_h0_3 = tl.make_block_ptr(
                h0, (K, V), (V, 1), (2 * BK, i_v * BV), (BK, BV), (1, 0)
            )
            b_h3 += tl.load(p_h0_3, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
        if K > 3 * BK:
            p_h0_4 = tl.make_block_ptr(
                h0, (K, V), (V, 1), (3 * BK, i_v * BV), (BK, BV), (1, 0)
            )
            b_h4 += tl.load(p_h0_4, boundary_check=(0, 1), padding_option="zero").to(tl.float32)

    for i_t in range(NT):
        if PROJECT_OUTPUT:
            # Both projections consume the same rounded boundary state.
            for key_tile in tl.static_range((K + BK - 1) // BK):
                query_ptr = tl.make_block_ptr(
                    q, (T, K), (stride_k, 1), (i_t * BT, key_tile * BK), (BT, BK), (1, 0)
                )
                weight_ptr = tl.make_block_ptr(
                    w, (T, K), (stride_w, 1), (i_t * BT, key_tile * BK), (BT, BK), (1, 0)
                )
                query = tl.load(query_ptr, boundary_check=CHECK, padding_option=PAD)
                weight = tl.load(weight_ptr, boundary_check=CHECK, padding_option=PAD)
                if key_tile == 0:
                    state_tile = b_h1
                elif key_tile == 1:
                    state_tile = b_h2
                elif key_tile == 2:
                    state_tile = b_h3
                else:
                    state_tile = b_h4
                query_product = tl.dot(query, state_tile.to(query.dtype))
                weight_product = tl.dot(weight, state_tile.to(weight.dtype))
                if key_tile == 0:
                    previous = query_product
                    b_v = weight_product
                else:
                    previous += query_product
                    b_v += weight_product
        else:
            p_h1 = tl.make_block_ptr(
                h + i_t * stride_h, (K, V), (V, 1), (0, i_v * BV), (BK, BV), (1, 0)
            )
            tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), boundary_check=(0, 1))
            if K > BK:
                p_h2 = tl.make_block_ptr(
                    h + i_t * stride_h,
                    (K, V),
                    (V, 1),
                    (BK, i_v * BV),
                    (BK, BV),
                    (1, 0),
                )
                tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), boundary_check=(0, 1))
            if K > 2 * BK:
                p_h3 = tl.make_block_ptr(
                    h + i_t * stride_h,
                    (K, V),
                    (V, 1),
                    (2 * BK, i_v * BV),
                    (BK, BV),
                    (1, 0),
                )
                tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), boundary_check=(0, 1))
            if K > 3 * BK:
                p_h4 = tl.make_block_ptr(
                    h + i_t * stride_h,
                    (K, V),
                    (V, 1),
                    (3 * BK, i_v * BV),
                    (BK, BV),
                    (1, 0),
                )
                tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), boundary_check=(0, 1))

            p_w = tl.make_block_ptr(
                w, (T, K), (stride_w, 1), (i_t * BT, 0), (BT, BK), (1, 0)
            )
            b_w = tl.load(p_w, boundary_check=CHECK, padding_option=PAD)
            b_v = tl.dot(b_w, b_h1.to(b_w.dtype))
            if K > BK:
                p_w = tl.make_block_ptr(
                    w, (T, K), (stride_w, 1), (i_t * BT, BK), (BT, BK), (1, 0)
                )
                b_w = tl.load(p_w, boundary_check=CHECK, padding_option=PAD)
                b_v += tl.dot(b_w, b_h2.to(b_w.dtype))
            if K > 2 * BK:
                p_w = tl.make_block_ptr(
                    w, (T, K), (stride_w, 1), (i_t * BT, 2 * BK), (BT, BK), (1, 0)
                )
                b_w = tl.load(p_w, boundary_check=CHECK, padding_option=PAD)
                b_v += tl.dot(b_w, b_h3.to(b_w.dtype))
            if K > 3 * BK:
                p_w = tl.make_block_ptr(
                    w, (T, K), (stride_w, 1), (i_t * BT, 3 * BK), (BT, BK), (1, 0)
                )
                b_w = tl.load(p_w, boundary_check=CHECK, padding_option=PAD)
                b_v += tl.dot(b_w, b_h4.to(b_w.dtype))
        p_v = tl.make_block_ptr(
            v, (T, V), (stride_v, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        b_v = tl.load(p_v, boundary_check=CHECK, padding_option=PAD) - b_v

        if SAVE_NEW_VALUE:
            p_v = tl.make_block_ptr(
                v_new,
                (T, V),
                (stride_v, 1),
                (i_t * BT, i_v * BV),
                (BT, BV),
                (1, 0),
            )
            tl.store(p_v, b_v.to(p_v.dtype.element_ty), boundary_check=(0, 1))

        last_idx = (i_t + 1) * BT - 1 if FULL else min((i_t + 1) * BT, T) - 1
        if USE_G:
            m_t = (i_t * BT + tl.arange(0, BT)) < T
            b_g_last = tl.load(g + bos * H + last_idx * H + i_h).to(tl.float32)
            p_g = tl.make_block_ptr(
                g + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
            )
            b_g = tl.load(p_g, boundary_check=(() if FULL else (0,)), padding_option=PAD).to(tl.float32)
            if PROJECT_OUTPUT:
                t = tl.arange(0, BT)
                if WIDE_OFFSETS:
                    tile = scores + i_t.to(tl.int64) * H * BT * BT
                else:
                    tile = scores + i_t * H * BT * BT
                local = tl.load(tile + t[:, None] * BT + t[None, :])
                output = previous * exp(b_g)[:, None] * scale
                output += tl.dot(local, b_v.to(local.dtype)) * scale
                p_o = tl.make_block_ptr(
                    o, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0),
                )
                tl.store(p_o, output.to(p_o.dtype.element_ty), boundary_check=CHECK)
            decay = exp(b_g_last - b_g)
            if not FULL:
                decay = tl.where(m_t, decay, 0)
            b_v = b_v * decay[:, None]
            b_g_last = exp(b_g_last)
            b_h1 *= b_g_last
            if K > BK:
                b_h2 *= b_g_last
            if K > 2 * BK:
                b_h3 *= b_g_last
            if K > 3 * BK:
                b_h4 *= b_g_last

        if USE_GK:
            o_k1 = tl.arange(0, BK)
            b_gk_last1 = tl.load(
                gk + (bos + last_idx) * H * K + i_h * K + o_k1,
                mask=(o_k1 < K),
                other=0.0,
            ).to(tl.float32)
            b_h1 *= exp(b_gk_last1)[:, None]
            if K > BK:
                o_k2 = BK + o_k1
                b_gk_last2 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k2,
                    mask=(o_k2 < K),
                    other=0.0,
                ).to(tl.float32)
                b_h2 *= exp(b_gk_last2)[:, None]
            if K > 2 * BK:
                o_k3 = 2 * BK + o_k1
                b_gk_last3 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k3,
                    mask=(o_k3 < K),
                    other=0.0,
                ).to(tl.float32)
                b_h3 *= exp(b_gk_last3)[:, None]
            if K > 3 * BK:
                o_k4 = 3 * BK + o_k1
                b_gk_last4 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k4,
                    mask=(o_k4 < K),
                    other=0.0,
                ).to(tl.float32)
                b_h4 *= exp(b_gk_last4)[:, None]
        b_v = b_v.to(k.dtype.element_ty)

        p_k = tl.make_block_ptr(
            k, (K, T), (1, stride_k), (0, i_t * BT), (BK, BT), (0, 1)
        )
        b_k = tl.load(p_k, boundary_check=CHECK, padding_option=PAD)
        b_h1 += tl.dot(b_k, b_v)
        if K > BK:
            p_k = tl.make_block_ptr(
                k, (K, T), (1, stride_k), (BK, i_t * BT), (BK, BT), (0, 1)
            )
            b_k = tl.load(p_k, boundary_check=CHECK, padding_option=PAD)
            b_h2 += tl.dot(b_k, b_v)
        if K > 2 * BK:
            p_k = tl.make_block_ptr(
                k, (K, T), (1, stride_k), (2 * BK, i_t * BT), (BK, BT), (0, 1)
            )
            b_k = tl.load(p_k, boundary_check=CHECK, padding_option=PAD)
            b_h3 += tl.dot(b_k, b_v)
        if K > 3 * BK:
            p_k = tl.make_block_ptr(
                k, (K, T), (1, stride_k), (3 * BK, i_t * BT), (BK, BT), (0, 1)
            )
            b_k = tl.load(p_k, boundary_check=CHECK, padding_option=PAD)
            b_h4 += tl.dot(b_k, b_v)
    if STORE_FINAL_STATE:
        p_ht = tl.make_block_ptr(ht, (K, V), (V, 1), (0, i_v * BV), (BK, BV), (1, 0))
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > BK:
            p_ht = tl.make_block_ptr(
                ht, (K, V), (V, 1), (BK, i_v * BV), (BK, BV), (1, 0)
            )
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 2 * BK:
            p_ht = tl.make_block_ptr(
                ht, (K, V), (V, 1), (2 * BK, i_v * BV), (BK, BV), (1, 0)
            )
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 3 * BK:
            p_ht = tl.make_block_ptr(
                ht, (K, V), (V, 1), (3 * BK, i_v * BV), (BK, BV), (1, 0)
            )
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), boundary_check=(0, 1))


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
    save_new_value: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, Hg, K, V = *k.shape, u.shape[-1]
    H = u.shape[-2]
    BT = chunk_size

    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, chunk_size)
        if cu_seqlens is not None
        else None
    )
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
        chunks_per_sequence = NT
    else:
        N, NT, chunk_offsets = (
            len(cu_seqlens) - 1,
            len(chunk_indices),
            prepare_chunk_offsets(cu_seqlens, BT),
        )
        chunks_per_sequence = triton.cdiv(NT, max(1, N))
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    h = k.new_empty(B, NT, H, K, V)
    final_state = (
        k.new_empty(N, H, K, V, dtype=torch.float32) if output_final_state else None
    )

    v_new = torch.empty_like(u) if save_new_value else None

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), N * H)

    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        q=None, scores=None, o=None, scale=1.0,
        PROJECT_OUTPUT=False, WIDE_OFFSETS=True,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        # Distinguish parallel sequence/head streams from serial chunks per stream.
        STREAM_BUCKET=triton.next_power_of_2(max(1, N * H)),
        CHUNK_BUCKET=triton.next_power_of_2(max(1, chunks_per_sequence)),
    )
    return h, v_new, final_state


# C550 dense prefill: Copyright 2026 FlagOS Contributors (Apache-2.0).
@triton.jit
def _advance_dense_state(state, keys, residual, last, gate, dtype: tl.constexpr):
    update = (residual * exp(last - gate)[:, None]).to(dtype)
    return state * exp(last) + tl.dot(keys, update)


@triton.autotune(
    configs=[
        triton.Config({"BV": width}, num_warps=warps, num_stages=stages)
        for width in (16, 32, 64)
        for warps in (2, 4, 8)
        for stages in (1, 2) if stages == 1 or warps <= 4
    ],
    key=["H", "Hg", "D", "NT", "STORE_FINAL", "PROJECT_OUTPUT", "GATE_HEAD_MAJOR", "VALUE_MAJOR"],
)
@triton.jit
def _dense_state(
    k, w, u, g, history, residuals, final, q, scores, o, scale, NT: tl.constexpr,
    H: tl.constexpr, Hg: tl.constexpr, D: tl.constexpr, BT: tl.constexpr,
    BV: tl.constexpr, STORE_FINAL: tl.constexpr, PROJECT_OUTPUT: tl.constexpr,
    GATE_HEAD_MAJOR: tl.constexpr = False, VALUE_MAJOR: tl.constexpr = False,
):
    batch_head = tl.program_id(1).to(tl.int64)
    batch, head = batch_head // H, batch_head % H
    t = tl.arange(0, BT)
    key_dim = tl.arange(0, D)
    value_dim = tl.program_id(0) * BV + tl.arange(0, BV)
    T: tl.constexpr = NT * BT

    # W is head-major, while keys and residuals are sequence-first.
    packed = batch_head * T + t
    row = (batch * T + t) * H + head
    key_row = (batch * T + t) * Hg + head // (H // Hg)
    w_ptr = w + packed[:, None] * D + key_dim[None, :]
    if VALUE_MAJOR:
        u_ptr = u + batch_head * T * D + value_dim[None, :] * BT + t[:, None]
    else:
        u_ptr = u + packed[:, None] * D + value_dim[None, :]
    k_ptr = k + key_row[:, None] * D + key_dim[None, :]
    if GATE_HEAD_MAJOR:
        gate_row = packed
        gate_base = batch_head * T
        gate_stride: tl.constexpr = 1
    else:
        gate_row = row
        gate_base = batch * T * H + head
        gate_stride: tl.constexpr = H
    state_tile = key_dim[:, None] * D + value_dim[None, :]
    if PROJECT_OUTPUT:
        q_ptr = q + key_row[:, None] * D + key_dim[None, :]
        o_ptr = o + row[:, None] * D + value_dim[None, :]
        score_ptr = scores + (batch * NT * H + head) * BT * BT + t[:, None] * BT + t[None, :]
    else:
        r_ptr = residuals + row[:, None] * D + value_dim[None, :]
        h_ptr = history + (batch * NT * H + head) * D * D + state_tile
    state = tl.full((D, BV), 0, tl.float32)

    # The 64-wide tile can keep the output operands live across the state update.
    EARLY_UPDATE: tl.constexpr = PROJECT_OUTPUT and D == 64
    # Carry the next query tile across the loop on long dense projections.
    PREFETCH_Q: tl.constexpr = PROJECT_OUTPUT and D == 128 and NT >= 32
    if PREFETCH_Q:
        query = tl.load(q_ptr)
    for chunk in range(NT):
        # History and token-major buffers can exceed 2^31 elements per sequence.
        if NT * H * D * D >= 2**31:
            offset = tl.cast(chunk, tl.int64)
        else:
            offset = chunk
        weights = tl.load(w_ptr + offset * BT * D)
        values = tl.load(u_ptr + offset * BT * D)
        gate = tl.load(g + gate_row + offset * BT * gate_stride)
        if EARLY_UPDATE:
            query = tl.load(q_ptr + offset * BT * Hg * D)
            local = tl.load(score_ptr + offset * H * BT * BT)
            last = tl.load(g + gate_base + ((offset + 1) * BT - 1) * gate_stride)
            keys = tl.trans(tl.load(k_ptr + offset * BT * Hg * D))
        if PREFETCH_Q:
            local = tl.load(score_ptr + offset * H * BT * BT)
        residual = values - tl.dot(weights, state.to(weights.dtype))
        previous_state = state
        if EARLY_UPDATE:
            state = _advance_dense_state(state, keys, residual, last, gate, weights.dtype)
        if PROJECT_OUTPUT:
            if not EARLY_UPDATE and not PREFETCH_Q:
                query = tl.load(q_ptr + offset * BT * Hg * D)
            previous = tl.dot(query, previous_state.to(query.dtype))
            if not EARLY_UPDATE and not PREFETCH_Q:
                local = tl.load(score_ptr + offset * H * BT * BT)
            output = previous * exp(gate)[:, None] * scale
            output += tl.dot(local, residual.to(local.dtype)) * scale
            tl.store(o_ptr + offset * BT * H * D, output)
        else:
            tl.store(h_ptr + offset * H * D * D, state)
            tl.store(r_ptr + offset * BT * H * D, residual)
        if not EARLY_UPDATE:
            last = tl.load(g + gate_base + ((offset + 1) * BT - 1) * gate_stride)
            keys = tl.trans(tl.load(k_ptr + offset * BT * Hg * D))
            state = _advance_dense_state(state, keys, residual, last, gate, weights.dtype)
        if PREFETCH_Q:
            next_chunk = tl.minimum(offset + 1, NT - 1)
            query = tl.load(q_ptr + next_chunk * BT * Hg * D)

    if STORE_FINAL:
        tl.store(final + batch_head * D * D + state_tile, state)
