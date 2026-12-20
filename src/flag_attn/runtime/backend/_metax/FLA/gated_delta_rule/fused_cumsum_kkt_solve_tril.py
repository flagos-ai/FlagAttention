# Copyright 2026 FlagOS Contributors

# Copyright (c) 2025 FlagGems. All rights reserved.
# Chunk-local preparation for the staged and fused gated delta rule paths.
# License: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from flag_attn.FLA.compat import libentry, libtuner
from flag_attn.FLA.index import prepare_chunk_indices
from flag_attn.FLA.utils import is_tma_supported
from flag_attn.FLA.utils import exp, make_tensor_descriptor


FLA_TRIL_PRECISION = os.environ.get("FLAG_ATTN_TRIL_PRECISION", "ieee")
ALLOWED_TRIL_PRECISIONS = {"ieee", "tf32", "tf32x3"}
if FLA_TRIL_PRECISION not in ALLOWED_TRIL_PRECISIONS:
    raise ValueError(
        "FLAG_ATTN_TRIL_PRECISION must be one of "
        f"{sorted(ALLOWED_TRIL_PRECISIONS)}, got {FLA_TRIL_PRECISION}"
    )


@triton.jit
def _quadrant(tile, SIDE: tl.constexpr, ROW: tl.constexpr, COL: tl.constexpr):
    half: tl.constexpr = SIDE // 2
    upper, lower = tl.split(tl.permute(tl.reshape(tile, (2, half, SIDE)), (1, 2, 0)))
    if ROW == 0:
        strip = upper
    else:
        strip = lower
    left, right = tl.split(tl.permute(tl.reshape(strip, (half, 2, half)), (0, 2, 1)))
    if COL == 0:
        return left
    else:
        return right


@triton.jit
def _block16(tile, BT: tl.constexpr, ROW: tl.constexpr, COL: tl.constexpr):
    if ROW >= BT or COL >= BT:
        return tl.full((16, 16), 0, tl.float32)
    elif BT == 16:
        return tile
    elif BT == 32:
        return _quadrant(tile, 32, ROW // 16, COL // 16)
    else:
        tl.static_assert(BT == 64)
        part = _quadrant(tile, 64, ROW // 32, COL // 32)
        return _quadrant(part, 32, ROW % 32 // 16, COL % 32 // 16)


@triton.jit
def _join_inverse_columns(left, right, WIDTH: tl.constexpr):
    pairs = tl.join(left, right)
    return tl.reshape(tl.permute(pairs, (0, 2, 1)), (left.shape[0], 2 * WIDTH))


@triton.jit
def _store_inverse_rows(base, rows, T, first_row, H: tl.constexpr, BT: tl.constexpr):
    ptr = tl.make_block_ptr(
        base, (T, BT), (H * BT, 1), (first_row, 0), (16, BT), (1, 0)
    )
    tl.store(
        ptr,
        rows.to(ptr.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )


@triton.jit
def _pivot_column8(block_rows, pivot: tl.constexpr):
    # Each split selects one bit of the compile-time column within an 8-wide row.
    even, odd = tl.split(tl.reshape(block_rows, (32, 4, 2)))
    columns4 = odd if pivot % 2 else even
    low, high = tl.split(tl.reshape(columns4, (32, 2, 2)))
    columns2 = high if (pivot // 2) % 2 else low
    left, right = tl.split(columns2)
    return right if pivot >= 4 else left


@triton.jit
def _inverse_diagonal32(lower, PRECISION: tl.constexpr):
    # Solve the four diagonal 8x8 systems in parallel. The diagonal and
    # first-order terms are already present, so pivot updates affect only
    # entries strictly below the pivot and strictly left of its column.
    ix = tl.arange(0, 32)
    row = ix[:, None]
    col = ix[None, :]
    column = tl.arange(0, 8)[None, :]
    local_row = row % 8
    same_block = row // 8 == col // 8
    # Pack the one active 8-column block per row for the six pivot updates.
    parts = tl.reshape(tl.where(same_block, lower, 0.0), (32, 4, 8))
    diagonal = tl.sum(parts, 1)
    block_inverse = (local_row == column).to(tl.float32) - diagonal
    for pivot in tl.static_range(1, 7):
        coeff = _pivot_column8(diagonal, pivot)
        rows = tl.reshape(tl.where(local_row == pivot, block_inverse, 0.0), (4, 8, 8))
        pivot_row = tl.reshape(tl.broadcast_to(tl.sum(rows, 1)[:, None, :], (4, 8, 8)), (32, 8))
        block_inverse -= tl.where((local_row > pivot) & (column < pivot), coeff[:, None] * pivot_row, 0.0)
    repeated = tl.reshape(tl.broadcast_to(block_inverse[:, None, :], (32, 4, 8)), (32, 32))
    inverse = tl.where(same_block, repeated, 0.0)
    for level in tl.static_range(3, 5):
        half = 1 << level
        siblings = row // (2 * half) == col // (2 * half)
        cross = siblings & ((row & half) != 0) & ((col & half) == 0)
        neg_l10 = tl.where(cross, -lower, 0.0)
        # Merging diagonal inverses adds the lower-left block -S11 @ L10 @ S00.
        right = tl.dot(neg_l10, inverse, input_precision=PRECISION)
        inverse = inverse + tl.dot(inverse, right, input_precision=PRECISION)
    return inverse


@triton.jit
def _inverse_blocks64(lower, PRECISION: tl.constexpr):
    s00 = _inverse_diagonal32(_quadrant(lower, 64, 0, 0), PRECISION)
    s11 = _inverse_diagonal32(_quadrant(lower, 64, 1, 1), PRECISION)
    p10 = -_quadrant(lower, 64, 1, 0)
    s10 = tl.dot(s11, tl.dot(p10, s00, input_precision=PRECISION), input_precision=PRECISION)
    return s00, s10, s11


@triton.jit
def _solve_two_blocks32(lower, PRECISION: tl.constexpr):
    s00, s10, s11 = _inverse_blocks64(lower, PRECISION)
    # Both store paths expect 16x16 tiles in lower-triangular row order.
    return (
        _quadrant(s00, 32, 0, 0), _quadrant(s00, 32, 1, 0), _quadrant(s00, 32, 1, 1),
        _quadrant(s10, 32, 0, 0), _quadrant(s10, 32, 0, 1), _quadrant(s11, 32, 0, 0),
        _quadrant(s10, 32, 1, 0), _quadrant(s10, 32, 1, 1), _quadrant(s11, 32, 1, 0),
        _quadrant(s11, 32, 1, 1),
    )


def _prune_solve_configs(configs, named_args, **kwargs):
    with_scores = kwargs["WITH_SCORES"] if "WITH_SCORES" in kwargs else named_args["WITH_SCORES"]
    if with_scores:
        width = kwargs["K"] if "K" in kwargs else named_args["K"]
        # On C550 the pipelined K loop can reuse a stale key tile when the
        # Gram and score products share it. Keep this two-product loop single-stage.
        return [
            cfg for cfg in configs
            if cfg.kwargs["BK"] <= width and cfg.num_stages == 1 and cfg.num_warps <= 4
        ]
    return [cfg for cfg in configs if cfg.num_stages >= 2]


@libentry()
@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@libtuner(
    configs=[
        triton.Config({"BK": BK}, num_warps=num_warps, num_stages=num_stages)
        for BK in [32, 64, 128]
        for num_warps in [2, 4, 8]
        for num_stages in [1, 2, 3, 4]
    ],
    key=["H", "Hg", "K", "BT", "IS_VARLEN", "WITH_SCORES"],
    prune_configs_by={"early_config_prune": _prune_solve_configs},
)
@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril_kernel(
    q,
    scores,
    g_in,
    g_out,
    k,
    beta,
    A_inv,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_TMA: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    WITH_SCORES: tl.constexpr,
):
    program = tl.program_id(0)
    i_t, i_h = program // H, program % H
    i_b = tl.program_id(1)
    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    p_g_in = tl.make_block_ptr(
        g_in + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
    )
    p_g_out = tl.make_block_ptr(
        g_out + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
    )
    b_g = tl.load(p_g_in, boundary_check=(0,)).to(tl.float32)
    b_g = tl.cumsum(b_g, axis=0)
    tl.store(p_g_out, b_g.to(p_g_out.dtype.element_ty), boundary_check=(0,))

    # Below the diagonal, L[i,j] = beta[i] * dot(k[i], k[j]) * exp(G[i] - G[j]) for prefix sums G.
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    p_beta = tl.make_block_ptr(
        beta + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
    )
    b_beta = tl.load(p_beta, boundary_check=(0,))
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    key_base = (bos.to(tl.int64) * Hg + i_h // (H // Hg)) * K
    if WITH_SCORES:
        local = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(
            k + key_base,
            (T, K),
            (Hg * K, 1),
            (i_t * BT, i_k * BK),
            (BT, BK),
            (1, 0),
        )
        b_k = tl.load(p_k, boundary_check=(0, 1))
        if WITH_SCORES:
            p_q = tl.make_block_ptr(
                q + key_base, (T, K), (Hg * K, 1), (i_t * BT, i_k * BK),
                (BT, BK), (1, 0),
            )
            query = tl.load(p_q, boundary_check=(0, 1))
            local += tl.dot(query, tl.trans(b_k))
        b_kb = b_k * b_beta[:, None]
        b_A += tl.dot(b_kb.to(b_k.dtype), tl.trans(b_k))
    b_g_diff = b_g[:, None] - b_g[None, :]
    decay = exp(b_g_diff)
    b_A = b_A * decay
    if WITH_SCORES:
        # Full dense chunks share the key tile and gate differences with the Gram matrix.
        t = tl.arange(0, BT)
        tile = (i_b.to(tl.int64) * (T // BT) * H + program) * BT * BT
        tl.store(scores + tile + t[:, None] * BT + t[None, :],
                 tl.where(t[:, None] >= t[None, :], local * decay, 0.0))
    m_A_kkt = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A_kkt, b_A, 0)

    # Both solvers consume the FP32 Gram tile on chip.
    A_inv_base = A_inv + (bos.to(tl.int64) * H + i_h) * BT
    if BT == 64:
        (
            b_Ai_11, b_Ai_21, b_Ai_22, b_Ai_31, b_Ai_32, b_Ai_33,
            b_Ai_41, b_Ai_42, b_Ai_43, b_Ai_44,
        ) = _solve_two_blocks32(b_A, DOT_PRECISION)
    elif BT == 32 and WITH_SCORES:
        inverse = _inverse_diagonal32(b_A, DOT_PRECISION)
        b_Ai_11 = _quadrant(inverse, 32, 0, 0)
        b_Ai_21 = _quadrant(inverse, 32, 1, 0)
        b_Ai_22 = _quadrant(inverse, 32, 1, 1)
    else:
        o_i = tl.arange(0, 16)
        m_A = o_i[:, None] > o_i[None, :]
        m_I = o_i[:, None] == o_i[None, :]

        b_A_11 = _block16(b_A, BT, 0, 0)
        b_A_22 = _block16(b_A, BT, 16, 16)
        b_A_33 = _block16(b_A, BT, 32, 32)
        b_A_44 = _block16(b_A, BT, 48, 48)

        b_Ai_11 = -tl.where(m_A, b_A_11, 0)
        b_Ai_22 = -tl.where(m_A, b_A_22, 0)
        b_Ai_33 = -tl.where(m_A, b_A_33, 0)
        b_Ai_44 = -tl.where(m_A, b_A_44, 0)

        for i in range(2, min(16, T - i_t * BT)):
            b_a_11 = tl.sum(tl.where((o_i == i)[:, None], -b_A_11, 0.0), 0)
            b_a_11 += tl.sum(b_a_11[:, None] * b_Ai_11, 0)
            b_Ai_11 = tl.where((o_i == i)[:, None], b_a_11, b_Ai_11)
        for i in range(16 + 2, min(32, T - i_t * BT)):
            b_a_22 = tl.sum(tl.where((o_i == i - 16)[:, None], -b_A_22, 0.0), 0)
            b_a_22 += tl.sum(b_a_22[:, None] * b_Ai_22, 0)
            b_Ai_22 = tl.where((o_i == i - 16)[:, None], b_a_22, b_Ai_22)
        for i in range(32 + 2, min(48, T - i_t * BT)):
            b_a_33 = tl.sum(tl.where((o_i == i - 32)[:, None], -b_A_33, 0.0), 0)
            b_a_33 += tl.sum(b_a_33[:, None] * b_Ai_33, 0)
            b_Ai_33 = tl.where((o_i == i - 32)[:, None], b_a_33, b_Ai_33)
        for i in range(48 + 2, min(64, T - i_t * BT)):
            b_a_44 = tl.sum(tl.where((o_i == i - 48)[:, None], -b_A_44, 0.0), 0)
            b_a_44 += tl.sum(b_a_44[:, None] * b_Ai_44, 0)
            b_Ai_44 = tl.where((o_i == i - 48)[:, None], b_a_44, b_Ai_44)
        b_Ai_11 += m_I
        b_Ai_22 += m_I
        b_Ai_33 += m_I
        b_Ai_44 += m_I

        b_A_21 = _block16(b_A, BT, 16, 0)
        b_A_31 = _block16(b_A, BT, 32, 0)
        b_A_32 = _block16(b_A, BT, 32, 16)
        b_A_41 = _block16(b_A, BT, 48, 0)
        b_A_42 = _block16(b_A, BT, 48, 16)
        b_A_43 = _block16(b_A, BT, 48, 32)

        b_Ai_21 = -tl.dot(
            tl.dot(b_Ai_22, b_A_21, input_precision=DOT_PRECISION),
            b_Ai_11,
            input_precision=DOT_PRECISION,
        )
        b_Ai_32 = -tl.dot(
            tl.dot(b_Ai_33, b_A_32, input_precision=DOT_PRECISION),
            b_Ai_22,
            input_precision=DOT_PRECISION,
        )
        b_Ai_43 = -tl.dot(
            tl.dot(b_Ai_44, b_A_43, input_precision=DOT_PRECISION),
            b_Ai_33,
            input_precision=DOT_PRECISION,
        )
        b_Ai_31 = -tl.dot(
            b_Ai_33,
            tl.dot(b_A_31, b_Ai_11, input_precision=DOT_PRECISION)
            + tl.dot(b_A_32, b_Ai_21, input_precision=DOT_PRECISION),
            input_precision=DOT_PRECISION,
        )
        b_Ai_42 = -tl.dot(
            b_Ai_44,
            tl.dot(b_A_42, b_Ai_22, input_precision=DOT_PRECISION)
            + tl.dot(b_A_43, b_Ai_32, input_precision=DOT_PRECISION),
            input_precision=DOT_PRECISION,
        )
        b_Ai_41 = -tl.dot(
            b_Ai_44,
            tl.dot(b_A_41, b_Ai_11, input_precision=DOT_PRECISION)
            + tl.dot(b_A_42, b_Ai_21, input_precision=DOT_PRECISION)
            + tl.dot(b_A_43, b_Ai_31, input_precision=DOT_PRECISION),
            input_precision=DOT_PRECISION,
        )

    if not USE_TMA:
        if BT == 16:
            row0 = b_Ai_11
        else:
            zero = tl.full((16, 16), 0, tl.float32)
            row0 = _join_inverse_columns(b_Ai_11, zero, 16)
            row1 = _join_inverse_columns(b_Ai_21, b_Ai_22, 16)
            if BT == 64:
                zeros = tl.full((16, 32), 0, tl.float32)
                row0 = _join_inverse_columns(row0, zeros, 32)
                row1 = _join_inverse_columns(row1, zeros, 32)
                row2 = _join_inverse_columns(
                    _join_inverse_columns(b_Ai_31, b_Ai_32, 16),
                    _join_inverse_columns(b_Ai_33, zero, 16),
                    32,
                )
                row3 = _join_inverse_columns(
                    _join_inverse_columns(b_Ai_41, b_Ai_42, 16),
                    _join_inverse_columns(b_Ai_43, b_Ai_44, 16),
                    32,
                )

        first_row = i_t * BT
        _store_inverse_rows(A_inv_base, row0, T, first_row, H, BT)
        if BT >= 32:
            _store_inverse_rows(A_inv_base, row1, T, first_row + 16, H, BT)
        if BT == 64:
            _store_inverse_rows(A_inv_base, row2, T, first_row + 32, H, BT)
            _store_inverse_rows(A_inv_base, row3, T, first_row + 48, H, BT)
    else:
        desc_o = make_tensor_descriptor(A_inv_base, [T, BT], [H * BT, 1], [16, 16])
        desc_o.store(
            [i_t * BT + 0, 0],
            b_Ai_11.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 16, 16],
            b_Ai_22.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 32, 32],
            b_Ai_33.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 48, 48],
            b_Ai_44.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 16, 0],
            b_Ai_21.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 32, 0],
            b_Ai_31.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 32, 16],
            b_Ai_32.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 48, 0],
            b_Ai_41.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 48, 16],
            b_Ai_42.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 48, 32],
            b_Ai_43.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )


def chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril(
    g: torch.Tensor,
    k: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    output_dtype: torch.dtype | None = None,
    *,
    projection: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the FP32 gate prefix sums and the inverse of each unit lower-triangular tile."""
    B, T, Hg, K = k.shape
    H = beta.shape[-1]
    BT = chunk_size
    output_dtype = output_dtype or k.dtype
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    # Rounding the prefix sums before subtraction loses precision in exp(g_i - g_j).
    g_out = torch.empty_like(g, dtype=torch.float32)
    use_tma = is_tma_supported and BT == 64
    # Descriptor stores leave the upper blocks unwritten, so they require zero-initialization.
    allocate_inverse = torch.zeros if use_tma else torch.empty
    A_inv = allocate_inverse((B, T, H, BT), device=g.device, dtype=output_dtype)

    def grid(meta):
        return (NT * H, 1 if cu_seqlens is not None else B)

    chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril_kernel[grid](
        q=projection[0] if projection is not None else None,
        scores=projection[1] if projection is not None else None,
        WITH_SCORES=projection is not None,
        g_in=g,
        g_out=g_out,
        k=k,
        beta=beta,
        A_inv=A_inv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        BT=BT,
        IS_VARLEN=cu_seqlens is not None,
        USE_TMA=use_tma,
        DOT_PRECISION=FLA_TRIL_PRECISION,
    )
    return g_out, A_inv


@triton.jit
def _prepare_dense_chunk_kernel(
    q, k, v, g, beta, w, u, gate, scores,
    T: tl.constexpr, H: tl.constexpr, Hg: tl.constexpr, D: tl.constexpr,
    PRECISION: tl.constexpr, WIDE: tl.constexpr = True, GATE_HEAD_MAJOR: tl.constexpr = False,
    VALUE_MAJOR: tl.constexpr = False,
):
    # Each program owns a full 64-token chunk and one value head.
    program = tl.program_id(0)
    batch = tl.program_id(1)
    if WIDE:
        batch = batch.to(tl.int64)
    # Group neighboring chunks of one head to improve locality of W/U stores.
    if D == 256 and q.dtype.element_ty == tl.float16:
        group: tl.constexpr = 4
    elif q.dtype.element_ty == tl.bfloat16 and H >= 64:
        group: tl.constexpr = 4
    elif q.dtype.element_ty == tl.float16 and H >= 96:
        group: tl.constexpr = 8
    else:
        group: tl.constexpr = 1
    if group > 1 and (T // 64) % group == 0:
        chunk = program // (group * H) * group + program % group
        head = (program // group) % H
    else:
        chunk, head = program // H, program % H
    row = tl.arange(0, 64)
    token = batch * T + chunk * 64 + row
    value_row = token * H + head
    key_row = token * Hg + head // (H // Hg)
    weight = tl.load(beta + value_row)
    prefix = tl.cumsum(tl.load(g + value_row).to(tl.float32), axis=0)
    if GATE_HEAD_MAJOR:
        gate_row = (batch * H + head) * T + chunk * 64 + row
    else:
        gate_row = value_row
    tl.store(gate + gate_row, prefix)
    decay = exp(prefix[:, None] - prefix[None, :])

    local = tl.full((64, 64), 0, tl.float32)
    gram = tl.full((64, 64), 0, tl.float32)
    # Reuse FP16 key tiles for W after the solve. At D=256 only the last
    # tile stays live to limit register pressure during the triangular solve.
    CACHE_KEYS: tl.constexpr = k.dtype.element_ty == tl.float16 and (D == 128 or D == 256)
    FIRST_CACHED: tl.constexpr = 0 if D == 128 else D // 64 - 1
    saved_keys = ()
    for block in tl.static_range(D // 64):
        feature = block * 64 + tl.arange(0, 64)
        offset = key_row[:, None] * D + feature[None, :]
        key = tl.load(k + offset)
        if CACHE_KEYS and block >= FIRST_CACHED:
            saved_keys += (key,)
        query = tl.load(q + offset)
        local += tl.dot(query, tl.trans(key))
        weighted_key = (key * weight[:, None]).to(key.dtype)
        gram += tl.dot(weighted_key, tl.trans(key))

    score_base = ((batch * (T // 64) + chunk) * H + head) * 64 * 64
    score_offset = score_base + row[:, None] * 64 + row[None, :]
    tl.store(scores + score_offset, tl.where(row[:, None] >= row[None, :], local * decay, 0.0))
    lower = tl.where(row[:, None] > row[None, :], gram * decay, 0.0)
    s00, s10, s11 = _inverse_blocks64(lower, PRECISION)
    top = _join_inverse_columns(s00, tl.full((32, 32), 0, tl.float32), 32)
    bottom = _join_inverse_columns(s10, s11, 32)
    # Match the dtype of the staged inverse before using it for either product.
    inverse = tl.reshape(tl.permute(tl.join(top, bottom), (2, 0, 1)), (64, 64)).to(k.dtype.element_ty)
    dst = (batch * H + head) * T + chunk * 64 + row
    for block in tl.static_range(D // 64):
        feature = block * 64 + tl.arange(0, 64)
        if CACHE_KEYS and block >= FIRST_CACHED:
            key = saved_keys[block - FIRST_CACHED]
        else:
            key = tl.load(k + key_row[:, None] * D + feature[None, :])
        value = tl.load(v + value_row[:, None] * D + feature[None, :])
        key_rhs = (key * weight[:, None] * tl.exp(prefix)[:, None]).to(key.dtype)
        value_rhs = (value * weight[:, None]).to(value.dtype)
        offset = dst[:, None] * D + feature[None, :]
        tl.store(w + offset, tl.trans(tl.dot(tl.trans(key_rhs), tl.trans(inverse))))
        if VALUE_MAJOR:
            chunk_base = ((batch * H + head) * T + chunk * 64) * D
            u_offset = chunk_base + feature[None, :] * 64 + row[:, None]
        else:
            u_offset = offset
        tl.store(u + u_offset, tl.trans(tl.dot(tl.trans(value_rhs), tl.trans(inverse))))


def prepare_dense_chunk(q, k, v, g, beta, *, value_major=False):
    """Optionally pack U as [batch, head, chunk, value, token] for the dense state kernel."""
    batch, length, heads, dim = v.shape
    chunks = length // 64
    # The recurrent kernel walks the full time axis of one head.
    head_major = dim == 128 and length >= 4096
    if head_major:
        gate = g.new_empty((batch, heads, length), dtype=torch.float32).transpose(1, 2)
    else:
        gate = torch.empty_like(g, dtype=torch.float32)
    scores = q.new_empty((batch, chunks, heads, 64, 64))
    w = k.new_empty((batch, heads, length, dim))
    u = w.new_empty((batch, heads, chunks, dim, 64)) if value_major else torch.empty_like(w)
    _prepare_dense_chunk_kernel[(chunks * heads, batch)](
        q, k, v, g, beta, w, u, gate, scores,
        length, heads, k.shape[2], dim, FLA_TRIL_PRECISION,
        GATE_HEAD_MAJOR=head_major, VALUE_MAJOR=value_major,
        WIDE=max(k.numel(), v.numel(), scores.numel()) >= 2**31,
        num_warps=2, num_stages=1,
    )
    return gate, scores, w, u
