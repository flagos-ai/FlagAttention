# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed-length K=V=256, BT=64 forward for Ascend.

Process four 64-column value tiles per program, sharing the full-width
loads across tiles. The state recurrence stays in FP32.
"""

from __future__ import annotations

from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.experimental import tle
from triton.experimental.tle.language import raw
from triton.experimental.tle.language.dsa.ascend import (
    PIPE,
    sub_vec_id,
    sync_block_set,
    sync_block_wait,
)
from triton.experimental.tle.raw import dialect

from .fast_launch import fast_launch
from .raw_inverse_dual import _store_wave
from .raw_inverse_dual import launch_inverse64_rawdiag_dual


@triton.jit
def _wide2_stitch_kernel(
    L_FULL, DIAG, A_INV, MID, TEMP,
    H: tl.constexpr, BATCH: tl.constexpr, GROUP: tl.constexpr,
):
    """Stitch a batch of adjacent heads within one physical chunk."""
    tl.static_assert(H % BATCH == 0 and BATCH % GROUP == 0)
    start = tl.program_id(0) * BATCH
    r = tl.arange(0, 32)
    off = r[:, None] * 32 + r[None, :]
    cb = (r[:, None] + 32) * 64 + r[None, :]
    with tle.scope(core_mode="cube"):
        for g in tl.static_range(BATCH // GROUP):
            first = start + g * GROUP
            for j in tl.static_range(GROUP):
                d = tl.load(DIAG + (first + j) * 2112 + 1056 + off)
                c = tl.load(L_FULL + (first + j) * 4096 + cb)
                tl.store(MID + (first + j) * 1024 + off, tl.dot(d, c))
            for j in tl.static_range(GROUP):
                a = tl.load(DIAG + (first + j) * 2112 + off)
                dc = tl.load(MID + (first + j) * 1024 + off)
                tl.store(TEMP + (first + j) * 1024 + off, tl.dot(dc, a))
            sync_block_set("cube", "vector", g, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
    with tle.scope(core_mode="vector"):
        jobs = tl.arange(0, GROUP)[:, None, None]
        stride: tl.constexpr = H * 64
        base = A_INV + (start // H) * (64 * stride) + (start % H) * 64
        pos = r[None, :, None] * stride + r[None, None, :]
        for g in tl.static_range(BATCH // GROUP):
            tile = start + g * GROUP + jobs
            top = base + (g * GROUP + jobs) * 64 + pos
            src = DIAG + tile * 2112 + off[None, :, :]
            # Match 910B4 lowering: only A and D round through FP16. The
            # negated FP32 Schur product converts directly to the output dtype.
            tl.store(top, tl.load(src).to(tl.float16))
            tl.store(top + 32, tl.full((GROUP, 32, 32), 0.0, tl.float16))
            tl.store(top + 32 * stride + 32, tl.load(src + 1056).to(tl.float16))
            sync_block_wait("cube", "vector", g, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            lo = -tl.load(TEMP + tile * 1024 + off[None, :, :])
            tl.store(top + 32 * stride, lo.to(A_INV.dtype.element_ty))


_SRC = str(Path(__file__).with_name("raw_inverse_outer_dual.cpp"))


@dialect(name="cann", file=_SRC,
         extern_func_name="wide2_prefix32", pipeline={"core": "vector", "pipe": "PIPE_V"})
def _prefix32(*args, **kwargs):
    ...


@triton.jit(do_not_specialize=["T"])
def _wide2_packed_factor(g, beta, gc_chunk, beta_out, ex, fac, sf, T,
                         H: tl.constexpr, BT: tl.constexpr, NT: tl.constexpr):
    tl.static_assert(H == 32 and BT == 64)
    t, b = tl.program_id(0), tl.program_id(1)
    r, c = tl.arange(0, BT), tl.arange(0, H)
    src = (b * T + t * BT + r[:, None]) * H + c[None, :]
    dst = ((b * NT + t) * H + c[:, None]) * BT + r[None, :]
    gx = tl.load(g + src).to(tl.float32)
    bx = tl.load(beta + src)
    # Keep the independent 64-wide row reduction; cumsum[-1] is not sum.
    last = tl.sum(tl.trans(gx), axis=1)
    buf = tle.dsa.alloc([BT, H], dtype=tl.uint32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.to_buffer(tl.cast(gx, tl.uint32, bitcast=True),
                      tle.dsa.ascend.UB, bind_buffer=buf)
    gp = raw.call(_prefix32, [tle.dsa.to_tensor(buf, writable=True)],
                      output_indices=[0])
    gc = tl.trans(tl.cast(gp, tl.float32, bitcast=True))
    tl.store(gc_chunk + dst, gc)
    tl.store(beta_out + dst, tl.trans(bx).to(tl.float32))
    tl.store(ex + dst, tl.exp(gc))
    tl.store(fac + dst, tl.exp(last[:, None] - gc))
    b_abs = tl.max(tl.abs(gc), axis=1)
    b_span = tl.max(gc, axis=1) - tl.min(gc, axis=1)
    b_safe = ((b_abs < 60.0) & (b_span < 60.0)).to(tl.float32)
    tl.store(sf + (b * H + c) * NT + t, b_safe)


@triton.jit(do_not_specialize=["T"])
def _wide2_compact_kkt(gc_chunk, beta_out, k, L_full, Scores, T,
                       H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr,
                       BT: tl.constexpr, NT: tl.constexpr, BATCH: tl.constexpr):
    tl.static_assert(BATCH == 8)
    bh, group = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    first = (b * NT + group * BATCH) * H + h
    r = tl.arange(0, BT)
    off = r[:, None] * BT + r[None, :]
    with tle.scope(core_mode="vector"):
        lower = r[:, None] > r[None, :]
        # Two-stage vector pipeline: issue chunk j's score load, then compute
        # the next chunk's decay and the previous chunk's masked result while
        # the score DMA is in flight.  All arithmetic stays per-chunk and in
        # the original left-to-right multiply order.
        tile0 = first
        gc_cur = tl.load(gc_chunk + tile0 * BT + r)
        be_cur = tl.load(beta_out + tile0 * BT + r)
        decay_cur = tl.exp(gc_cur[:, None] - gc_cur[None, :])
        prev_score = None
        prev_be = None
        prev_decay = None
        prev_tile = None
        for j in tl.static_range(BATCH):
            tile = first + j * H
            if j + 1 < BATCH:
                ntile = first + (j + 1) * H
                gc_n = tl.load(gc_chunk + ntile * BT + r)
                be_n = tl.load(beta_out + ntile * BT + r)
                # Force the tiny metadata DMA to complete before issuing the
                # score DMA; only the exp stays in the score-load shadow.
                diff_n = gc_n[:, None] - gc_n[None, :]
            sync_block_wait("cube", "vector", j, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            score = tl.load(Scores + tile * BT * BT + off)
            if j > 0:
                val_p = prev_score * prev_be[:, None] * prev_decay
                tl.store(L_full + prev_tile * BT * BT + off,
                         tl.where(lower, val_p, 0.0))
            if j + 1 < BATCH:
                decay_n = tl.exp(diff_n)
            if j + 1 == BATCH:
                val = score * be_cur[:, None] * decay_cur
                tl.store(L_full + tile * BT * BT + off,
                         tl.where(lower, val, 0.0))
            else:
                prev_score = score
                prev_be = be_cur
                prev_decay = decay_cur
                prev_tile = tile
                be_cur = be_n
                decay_cur = decay_n
    with tle.scope(core_mode="cube"):
        start = (b * T * Hg + h // (H // Hg)) * K
        for j in tl.static_range(BATCH):
            pk = tl.make_block_ptr(k + start, (T, K), (Hg * K, 1),
                                   ((group * BATCH + j) * BT, 0), (BT, K), (1, 0))
            x = tl.load(pk)
            score = tl.dot(x, tl.trans(x)).to(tl.float32)
            tl.store(Scores + (first + j * H) * BT * BT + off, score)
            sync_block_set("cube", "vector", j, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)


def wide2_prep_wu_ascend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    *,
    scale: float | None = None,
):
    B, T, Hg, K = k.shape
    H = beta.shape[-1]
    V = v.shape[-1]
    BT = int(chunk_size)
    if BT != 64 or K != 256 or V != 256 or H != 32 or Hg != H or T == 0 or T % (8 * BT) != 0:
        raise ValueError("wide2 prep requires BT=64, K=V=256, 32 matching heads and T%512==0")
    if (q.dtype not in (torch.float16, torch.bfloat16)
            or any(t.dtype != q.dtype for t in (k, v, g, beta))):
        raise ValueError("wide2 prep requires matching fp16/bf16 inputs")
    if (tuple(q.shape) != (B, T, Hg, K)
            or tuple(k.shape) != (B, T, Hg, K)
            or tuple(v.shape) != (B, T, H, V)
            or tuple(g.shape) != (B, T, H)
            or tuple(beta.shape) != (B, T, H)):
        raise ValueError("wide2 prep requires matching q/k/v/g/beta shapes")
    if not all(t.is_contiguous() for t in (q, k, v, g, beta)):
        raise ValueError("wide2 prep requires contiguous inputs")
    NT = T // BT
    dtype = k.dtype
    gc_chunk = torch.empty(B, NT, H, BT, dtype=torch.float32, device=g.device)
    beta32 = torch.empty(B, NT, H, BT, dtype=torch.float32, device=g.device)
    ex = torch.empty(B, NT, H, BT, dtype=torch.float32, device=g.device)
    fac = torch.empty(B, NT, H, BT, dtype=torch.float32, device=g.device)
    sf = torch.empty(B, H, NT, dtype=torch.float32, device=g.device)
    L_full = torch.empty((B, NT, H, BT, BT), dtype=torch.float32, device=k.device)
    compute_dtype = dtype
    u = torch.empty((B, NT, H, BT, V), dtype=compute_dtype, device=k.device)
    a_out = torch.empty((B, NT, H, BT, BT), dtype=compute_dtype, device=k.device)
    a_inv_out = torch.empty(B, T, H, BT, dtype=dtype, device=k.device)
    if scale is None:
        scale = K ** -0.5
    w = torch.empty((B, NT, H, BT, K), dtype=compute_dtype, device=k.device)
    q_scaled = torch.empty_like(w)
    kkt_batch = 8
    prep_batch = 32 if NT % 32 == 0 else 1

    fast_launch(_wide2_packed_factor, (NT, B), 4, 1)(
        g, beta, gc_chunk, beta32, ex, fac, sf, T, H, BT, NT)
    # Prep only fills u after KKT and inverse. Keep the raw Cube scores
    # distinct from the scaled Vector result throughout this launch.
    scores = u.view(torch.float32).view(-1)[:L_full.numel()].view_as(L_full)
    fast_launch(_wide2_compact_kkt, (B * H, NT // kkt_batch), 4, 2,
                extra_options={"disable_auto_inject_block_sync": True})(
        gc_chunk, beta32, k, L_full, scores, T, H, Hg, K, BT, NT, kkt_batch)
    L_flat = L_full.view(-1, BT, BT)
    jobs = B * NT * H
    grouped = NT % 32 == 0
    if grouped and jobs >= 8192:
        launch_wide2_wave(L_flat, a_inv_out, u, jobs)
    else:
        diag_flat = torch.empty((jobs, 2, 33, 32), dtype=torch.float32, device=k.device)
        launch_inverse64_rawdiag_dual(L_flat, diag_flat)
        # Prep overwrites u only after stitch completes on this stream. Each
        # job has 64*256 half words; reserve two disjoint FP32 32x32 tiles
        # there instead of relying on compiler-allocated MIX workspace.
        mid, temp = u.view(torch.float32).view(-1)[:jobs * 2048].chunk(2)
        batch, group = (32, 8) if grouped else (1, 1)
        fast_launch(
            _wide2_stitch_kernel, (jobs // batch,), 4, 1,
            extra_options={"disable_auto_inject_block_sync": True},
        )(L_flat, diag_flat, a_inv_out, mid, temp, H, batch, group)

    ng = NT // prep_batch
    pids = B * H * ng
    wsb = torch.empty((pids, 4, BT, K), dtype=compute_dtype, device=k.device)
    wsf = torch.empty((pids, 2, BT, BT), dtype=torch.float32, device=k.device)
    fast_launch(
        _wide2_prep_explicit_kernel, (ng, B * H), 4, 2,
        extra_options={"disable_auto_inject_block_sync": True},
    )(
        q, k, v, gc_chunk, beta32, ex,
        w, u, a_out, a_inv_out, q_scaled, scale,
        T, wsb, wsf, H, Hg, K, V, BT, NT, prep_batch,
    )
    return beta32, ex, fac, w, u, a_out, a_inv_out, q_scaled, sf


def wide2_fwd_h_o_ascend(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    ex: torch.Tensor,
    fac: torch.Tensor,
    a_in: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    chunk_size: int = 64,
    *,
    q_scaled: torch.Tensor,
):
    B, T, Hg, K = k.shape
    H = u.shape[2]
    V = u.shape[-1]
    BT = int(chunk_size)
    if BT != 64 or K != 256 or V != 256 or T == 0 or T % BT != 0:
        raise ValueError("wide2 forward requires BT=64, K=V=256, T%64==0")
    NT = T // BT
    if (q.dtype not in (torch.float16, torch.bfloat16)
            or q.dtype != k.dtype
            or tuple(q.shape) != (B, T, Hg, K)
            or tuple(k.shape) != (B, T, Hg, K)
            or tuple(w.shape) != (B, NT, H, BT, K)
            or tuple(u.shape) != (B, NT, H, BT, V)
            or tuple(ex.shape) != (B, NT, H, BT)
            or tuple(fac.shape) != (B, NT, H, BT)
            or tuple(a_in.shape) != (B, NT, H, BT, BT)
            or tuple(q_scaled.shape) != (B, NT, H, BT, K)
            or w.dtype != q.dtype or u.dtype != q.dtype
            or ex.dtype != torch.float32 or fac.dtype != torch.float32
            or a_in.dtype != q.dtype or q_scaled.dtype != q.dtype):
        raise ValueError("wide2 forward requires matching geometry/dtypes")
    if not all(t.is_contiguous()
               for t in (q, k, w, u, ex, fac, a_in, q_scaled)):
        raise ValueError("wide2 forward requires contiguous operands")
    if initial_state is not None and (
        initial_state.dtype != q.dtype or tuple(initial_state.shape) != (B, H, K, V)
        or not initial_state.is_contiguous()
    ):
        raise ValueError("wide2 forward initial_state must be contiguous "
                         "[B,H,K,V] in input dtype")
    o = torch.empty(B, T, H, V, dtype=q.dtype, device=q.device)
    final = (
        torch.empty(B, H, K, V, dtype=torch.float32, device=u.device)
        if output_final_state
        else None
    )
    # Physical V-chunking: one CTA per (b,h) streams all four BVS=64 V chunks
    # through one shared W/QS/A/K load while each FP32 state half stays in its
    # own AIV subblock.  Four separate dot shapes remain [K,BVS]/[BT,BVS], so
    # the per-element reduction order is identical to the two-stream path.

    BV4 = 256
    jobs = B * H * (V // BV4)
    wh = torch.empty((jobs, K + 2 * BT, BV4), dtype=w.dtype, device=w.device)
    wf = torch.empty((jobs, BT + K, BV4), dtype=torch.float32, device=w.device)
    fast_launch(
        _wide2_physical_fwd_kernel, (V // BV4, B * H), 4, 2,
        extra_options={"disable_auto_inject_block_sync": True},
    )(
        k, w, u, ex, fac, a_in, q_scaled, o, initial_state, final, wh, wf,
        T, H, Hg, K, V, BT, BV4, NT, initial_state is not None, output_final_state,
    )
    return o, final


@triton.jit(do_not_specialize=["T"])
def _wide2_unsafe_head_repair_kernel(
    q, k, v, g, beta, SF, o, h0, ht, scale, T,
    H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BV: tl.constexpr, NT: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr, STORE_FINAL_STATE: tl.constexpr,
):
    """FP32 token recurrence for heads whose chunk gate range is unsafe."""
    bh = tl.program_id(0)
    b, h = bh // H, bh % H
    i_hg = h // (H // Hg)
    safe_count = 0.0
    for base in range(0, NT, 256):
        idx = base + tl.arange(0, 256)
        vals = tl.load(SF + bh * NT + idx, mask=idx < NT, other=0.0)
        safe_count += tl.sum(vals.to(tl.float32), axis=0)
    if safe_count == NT:
        return
    kk = tl.arange(0, K)
    for i_v in tl.range(0, V // BV, loop_unroll_factor=1):
        vv = i_v * BV + tl.arange(0, BV)
        state = tl.zeros([K, BV], dtype=tl.float32)
        if USE_INITIAL_STATE:
            state += tl.load(
                h0 + bh * K * V + kk[:, None] * V + vv[None, :]
            ).to(tl.float32)
        for t in tl.range(0, T):
            bt = b * T + t
            b_g = tl.load(g + bt * H + h).to(tl.float32)
            b_beta = tl.load(beta + bt * H + h).to(tl.float32)
            b_k = tl.load(k + (bt * Hg + i_hg) * K + kk).to(tl.float32)
            b_q = tl.load(q + (bt * Hg + i_hg) * K + kk).to(tl.float32)
            b_v = tl.load(v + bt * H * V + h * V + vv).to(tl.float32)
            state = state * tl.exp(b_g)
            b_kh = tl.sum(state * b_k[:, None], axis=0)
            b_delta = (b_v - b_kh) * b_beta
            state = state + b_k[:, None] * b_delta[None, :]
            b_o = tl.sum(state * (b_q * scale)[:, None], axis=0)
            tl.store(o + bt * H * V + h * V + vv,
                     b_o.to(o.dtype.element_ty))
        if STORE_FINAL_STATE:
            tl.store(ht + bh * K * V + kk[:, None] * V + vv[None, :], state)


def repair_wide2_unsafe_heads(q, k, v, g, beta, sf, o, final_state,
                              initial_state, scale):
    """Recompute out-of-range heads using the exact FP32 token recurrence."""
    if sf is None or q.shape[1] == 0:
        return
    B, T, Hg, K = q.shape
    H = v.shape[2]
    V = v.shape[-1]
    NT = T // 64
    h0 = initial_state if initial_state is not None else o
    ht = final_state if final_state is not None else o
    fast_launch(
        _wide2_unsafe_head_repair_kernel, (B * H,), 4, 2,
    )(
        q, k, v, g, beta, sf, o, h0, ht, float(scale), T,
        H, Hg, K, V, 32, NT,
        initial_state is not None, final_state is not None,
    )


# Wide2 wavefront inverse/stitch.


@dialect(name="cann", file=_SRC, extern_func_name="wave_w2",
         pipeline={"core": "vector", "pipe": "PIPE_V"})
def _wave_w2(*args, **kwargs):
    ...


@triton.jit
def _wide2_wave_group(L, MAIL, OUT, WAVES: tl.constexpr, EXTRA: tl.constexpr):
    pid = tl.program_id(0)
    start = (pid * WAVES + tl.minimum(pid, EXTRA)) * 8
    count = WAVES + (pid < EXTRA).to(tl.int32)
    mid = MAIL + 20 * 16 * 2112
    r = tl.arange(0, 32)
    off = r[:, None] * 32 + r[None, :]
    cb = (r[:, None] + 32) * 64 + r[None, :]
    with tle.scope(core_mode="vector"):
        jobs = tl.arange(0, 4)[:, None, None]
        sub = sub_vec_id()
        eye = tl.reshape((tl.arange(0, 1024) % 33 == 0).to(tl.float32), (32, 32))
        for g in tl.range(0, count, loop_unroll_factor=1):
            first = start + g * 8
            slot = (pid * 2 + (g & 1)) * (8 * 2112)
            pl = tl.make_block_ptr(
                L + first * 4096, (512, 64), (64, 1),
                (0, 0), (512, 64), (1, 0),
            )
            arena = tle.dsa.alloc([872, 32], dtype=tl.uint32,
                                  mem_addr_space=tle.dsa.ascend.UB)
            mem = tle.dsa.to_tensor(arena, writable=True)
            result = raw.call(_wave_w2, [pl, eye, mem], output_indices=[2])
            _store_wave(result, MAIL + slot, None, sub, 9216)
            if g > 0:
                sync_block_wait("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            if g > 0:
                pg = g - 1
                pslot = (pid * 2 + (pg & 1)) * (8 * 2112)
                pfirst = start + pg * 8
                vj = sub * 4 + jobs
                top = OUT + (pfirst // 32) * 131072 + (pfirst % 32 + vj) * 64
                pos = r[None, :, None] * 2048 + r[None, None, :]
                src = MAIL + pslot + vj * 2112 + off[None, :, :]
                # Diagonal quadrants retain the baseline's intermediate FP16
                # rounding; the cube lower-left store uses OUT's dtype directly.
                tl.store(top + pos, tl.load(src).to(tl.float16))
                tl.store(top + pos + 32,
                         tl.full((4, 32, 32), 0.0, tl.float16))
                tl.store(top + pos + 65568,
                         (-tl.load(src + 1056)).to(tl.float16))
        sync_block_wait("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
        pg = count - 1
        pslot = (pid * 2 + (pg & 1)) * (8 * 2112)
        pfirst = start + pg * 8
        ej = sub * 4 + jobs
        top = OUT + (pfirst // 32) * 131072 + (pfirst % 32 + ej) * 64
        pos = r[None, :, None] * 2048 + r[None, None, :]
        src = MAIL + pslot + ej * 2112 + off[None, :, :]
        # Same diagonal-quadrant rounding as the pipelined path above.
        tl.store(top + pos, tl.load(src).to(tl.float16))
        tl.store(top + pos + 32, tl.full((4, 32, 32), 0.0, tl.float16))
        tl.store(top + pos + 65568,
                 (-tl.load(src + 1056)).to(tl.float16))
    with tle.scope(core_mode="cube"):
        for cg in tl.range(0, count, loop_unroll_factor=1):
            cfirst = start + cg * 8
            cslot = (pid * 2 + (cg & 1)) * (8 * 2112)
            slot = pid * 16 + (cg & 1) * 8
            sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            for cj in tl.static_range(8):
                d = tl.load(MAIL + cslot + cj * 2112 + 1056 + off)
                c = tl.load(L + (cfirst + cj) * 4096 + cb)
                tl.store(mid + (slot + cj) * 1024 + off, tl.dot(d, c))
            for cj in tl.static_range(8):
                a = tl.load(MAIL + cslot + cj * 2112 + off)
                dc = tl.load(mid + (slot + cj) * 1024 + off)
                # H==32, BT==64 OUT layout: chunk stride 32*64*64,
                # head stride 64, token-row stride 32*64.
                p_lo = tl.make_block_ptr(
                    OUT + (cfirst // 32) * 131072 + (cfirst % 32 + cj) * 64,
                    (64, 64), (2048, 1), (32, 0), (32, 32), (1, 0),
                )
                tl.store(p_lo, tl.dot(dc, a).to(OUT.dtype.element_ty))
            sync_block_set("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)


def launch_wide2_wave(l, inv, o, jobs):
    if jobs <= 0 or jobs % 32 != 0:
        raise ValueError("wide2 wave requires positive jobs divisible by 32")
    if (l.dtype != torch.float32 or not l.is_contiguous()
            or tuple(l.shape) != (jobs, 64, 64)):
        raise ValueError("wide2 wave L must be contiguous float32 [jobs,64,64]")
    if (inv.dtype not in (torch.float16, torch.bfloat16)
            or not inv.is_contiguous() or inv.ndim != 4
            or inv.shape[2:] != (32, 64) or inv.shape[1] % 64 != 0
            or inv.shape[0] * (inv.shape[1] // 64) * 32 != jobs):
        raise ValueError("wide2 wave inverse must be contiguous fp16/bf16 "
                         "[B,T,32,64] matching jobs")
    if (o.dtype not in (torch.float16, torch.bfloat16)
            or not o.is_contiguous()
            or o.numel() * o.element_size() < 20 * 16 * 3136 * 4):
        raise ValueError("wide2 wave output scratch is too small or "
                         "not contiguous fp16/bf16")
    tmp = o.view(torch.float32).view(-1)
    grid = min(20, jobs // 8)
    waves, extra = divmod(jobs // 8, grid)
    fast_launch(
        _wide2_wave_group, (grid,), 4, 1,
        extra_options={
            "disable_auto_inject_block_sync": True,
            "enable_legacy_insert_load_store_for_mix_cv": True,
        },
    )(l, tmp, inv, waves, extra)


# Wide2 explicit prep kernel.
@triton.jit(do_not_specialize=["T"])
def _wide2_prep_explicit_kernel(
    q, k, v, gc_chunk, beta32, ex,
    w, u, a_out, a_inv_out, q_scaled, scale,
    T, wsb, wsf,
    H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, NT: tl.constexpr, BATCH: tl.constexpr,
):
    i_g, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    rep = H // Hg
    i_hg = i_h // rep
    bos = i_b * T
    base_h = bos * H + i_h
    base_k = (bos * Hg + i_hg) * K
    base_v = base_h * V
    full = tl.arange(0, BT)
    causal = full[:, None] >= full[None, :]
    tile_base = i_b * NT * H + i_h
    dt = a_out.dtype.element_ty
    NG: tl.constexpr = NT // BATCH
    pid = i_bh * NG + i_g
    # Two slots; each slot holds kb/vb (input dtype) and the score tile (f32).
    slot_w = 2 * BT * K
    slot_s = BT * BT
    wsb_base = pid * (2 * slot_w)
    wsf_base = pid * (2 * slot_s)
    # Slot mailboxes are reused at fixed addresses across chunks.
    p_kb0 = tl.make_block_ptr(
        wsb + wsb_base, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0)
    )
    p_vb0 = tl.make_block_ptr(
        wsb + wsb_base + BT * K, (BT, V), (V, 1), (0, 0), (BT, V), (1, 0)
    )
    p_kb1 = tl.make_block_ptr(
        wsb + wsb_base + slot_w, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0)
    )
    p_vb1 = tl.make_block_ptr(
        wsb + wsb_base + slot_w + BT * K, (BT, V), (V, 1),
        (0, 0), (BT, V), (1, 0)
    )
    p_sc0 = tl.make_block_ptr(
        wsf + wsf_base, (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0)
    )
    p_sc1 = tl.make_block_ptr(
        wsf + wsf_base + slot_s, (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0)
    )

    with tle.scope(core_mode="vector"):
        sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_set("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        if BATCH == 1:
            i_t = i_g
            t0 = i_t * BT
            tile = tile_base + i_t * H
            chunk_off = tile * BT
            kb_off = wsb_base
            vb_off = kb_off + BT * K
            b_beta = tl.load(beta32 + chunk_off + full).to(tl.float32)
            b_ex = tl.load(ex + chunk_off + full).to(tl.float32)
            b_wfac = b_beta * b_ex
            p_k = tl.make_block_ptr(
                k + base_k, (T, K), (Hg * K, 1),
                (t0, 0), (BT, K), (1, 0),
            )
            p_v = tl.make_block_ptr(
                v + base_v, (T, V), (H * V, 1),
                (t0, 0), (BT, V), (1, 0),
            )
            p_q = tl.make_block_ptr(
                q + base_k, (T, K), (Hg * K, 1),
                (t0, 0), (BT, K), (1, 0),
            )
            b_k_raw = tl.load(p_k)
            b_v_raw = tl.load(p_v)
            b_kb = (b_k_raw.to(tl.float32) * b_wfac[:, None]).to(dt)
            p_kb = tl.make_block_ptr(
                wsb + kb_off, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0)
            )
            tl.store(p_kb, b_kb)
            sync_block_set("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            b_q_raw = tl.load(p_q)
            b_vb = (b_v_raw.to(tl.float32) * b_beta[:, None]).to(dt)
            p_vb = tl.make_block_ptr(
                wsb + vb_off, (BT, V), (V, 1), (0, 0), (BT, V), (1, 0)
            )
            tl.store(p_vb, b_vb)
            sync_block_set("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            b_qf = (b_q_raw.to(tl.float32) * (b_ex * scale)[:, None]).to(dt)
            p_qs = tl.make_block_ptr(
                q_scaled + tile * (BT * K), (BT, K), (K, 1),
                (0, 0), (BT, K), (1, 0),
            )
            tl.store(p_qs, b_qf)
            sync_block_wait("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            p_sc = tl.make_block_ptr(
                wsf + wsf_base, (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0)
            )
            b_score = tl.load(p_sc)
            b_gv = tl.load(gc_chunk + chunk_off + full).to(tl.float32)
            b_diff = b_gv[:, None] - b_gv[None, :]
            b_A = tl.where(causal, b_score * tl.exp(b_diff), 0.0) * scale
            p_a = tl.make_block_ptr(
                a_out + tile * (BT * BT), (BT, BT), (BT, 1),
                (0, 0), (BT, BT), (1, 0),
            )
            tl.store(p_a, b_A.to(dt))
        else:
            # Hoist block pointers out of the dynamic pair loop and advance
            # them two chunks per iteration.
            p_k0 = tl.make_block_ptr(
                k + base_k, (T, K), (Hg * K, 1),
                (i_g * BATCH * BT, 0), (BT, K), (1, 0),
            )
            p_k1 = tl.advance(p_k0, (BT, 0))
            p_v0 = tl.make_block_ptr(
                v + base_v, (T, V), (H * V, 1),
                (i_g * BATCH * BT, 0), (BT, V), (1, 0),
            )
            p_v1 = tl.advance(p_v0, (BT, 0))
            p_q0 = tl.make_block_ptr(
                q + base_k, (T, K), (Hg * K, 1),
                (i_g * BATCH * BT, 0), (BT, K), (1, 0),
            )
            p_q1 = tl.advance(p_q0, (BT, 0))
            cb_rows = i_b * NT * H * BT
            ch0_row = (i_h + i_g * BATCH * H) * BT
            p_qs0 = tl.make_block_ptr(
                q_scaled + cb_rows * K, (NT * H * BT, K), (K, 1),
                (ch0_row, 0), (BT, K), (1, 0),
            )
            p_qs1 = tl.advance(p_qs0, (H * BT, 0))
            p_a0 = tl.make_block_ptr(
                a_out + cb_rows * BT, (NT * H * BT, BT), (BT, 1),
                (ch0_row, 0), (BT, BT), (1, 0),
            )
            # Process two chunks per loop body (slot 0 then slot 1) so the
            # dynamic loop keeps both sync token IDs compile-time constant
            # without materialising 32 unrolled copies of the body.
            chunk_h = H * BT
            chunk_step = 2 * chunk_h
            chunk_off0 = (tile_base + i_g * BATCH * H) * BT
            for p in tl.range(0, BATCH // 2):
                # ---- slot 0: chunk 2*p ----
                b_beta0 = tl.load(beta32 + chunk_off0 + full).to(tl.float32)
                b_ex0 = tl.load(ex + chunk_off0 + full).to(tl.float32)
                b_wfac0 = b_beta0 * b_ex0

                b_k0_raw = tl.load(p_k0).to(tl.float32)
                b_v0_raw = tl.load(p_v0).to(tl.float32)
                b_kb0 = (b_k0_raw * b_wfac0[:, None]).to(dt)
                # Independent slot-0 loads/scaling run in the token-8 shadow;
                # stores remain in the original token intervals.
                b_q0_raw = tl.load(p_q0)
                b_vb0 = (b_v0_raw * b_beta0[:, None]).to(dt)
                b_qf0 = (b_q0_raw.to(tl.float32) * (b_ex0 * scale)[:, None]).to(dt)
                if p > 0:
                    sync_block_wait("cube", "vector", 8, PIPE.PIPE_FIX, PIPE.PIPE_MTE3)
                tl.store(p_kb0, b_kb0)
                sync_block_set("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                tl.store(p_vb0, b_vb0)
                sync_block_set("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                tl.store(p_qs0, b_qf0)

                # Consume the previous chunk's score (slot 1 of p-1).
                if p > 0:
                    pchunk_off = chunk_off0 - chunk_h
                    # Decay table depends only on gc_chunk: evaluate it in the
                    # score-wait shadow; the score multiply/cast stays ordered.
                    b_gv = tl.load(gc_chunk + pchunk_off + full).to(tl.float32)
                    b_diff = b_gv[:, None] - b_gv[None, :]
                    b_exp = tl.exp(b_diff)
                    sync_block_wait("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                    b_score = tl.load(p_sc1)
                    b_A = tl.where(causal, b_score * b_exp, 0.0) * scale
                    p_aprev = tl.advance(p_a0, (-H * BT, 0))
                    tl.store(p_aprev, b_A.to(dt))
                    sync_block_set("vector", "cube", 11, PIPE.PIPE_MTE3, PIPE.PIPE_FIX)

                # ---- slot 1: chunk 2*p+1 ----
                chunk_off1 = chunk_off0 + chunk_h

                b_beta1 = tl.load(beta32 + chunk_off1 + full).to(tl.float32)
                b_ex1 = tl.load(ex + chunk_off1 + full).to(tl.float32)
                b_wfac1 = b_beta1 * b_ex1

                b_k1_raw = tl.load(p_k1).to(tl.float32)
                b_v1_raw = tl.load(p_v1).to(tl.float32)
                b_kb1 = (b_k1_raw * b_wfac1[:, None]).to(dt)
                # Independent slot-1 loads/scaling in the token-9 shadow.
                b_q1_raw = tl.load(p_q1)
                b_vb1 = (b_v1_raw * b_beta1[:, None]).to(dt)
                b_qf1 = (b_q1_raw.to(tl.float32) * (b_ex1 * scale)[:, None]).to(dt)
                if p > 0:
                    sync_block_wait("cube", "vector", 9, PIPE.PIPE_FIX, PIPE.PIPE_MTE3)
                tl.store(p_kb1, b_kb1)
                sync_block_set("vector", "cube", 3, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                tl.store(p_vb1, b_vb1)
                sync_block_set("vector", "cube", 5, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                tl.store(p_qs1, b_qf1)

                # Consume slot-0 chunk score; decay table in the wait shadow.
                b_gv0 = tl.load(gc_chunk + chunk_off0 + full).to(tl.float32)
                b_diff0 = b_gv0[:, None] - b_gv0[None, :]
                b_exp0 = tl.exp(b_diff0)
                sync_block_wait("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                b_score0 = tl.load(p_sc0)
                b_A0 = tl.where(causal, b_score0 * b_exp0, 0.0) * scale
                tl.store(p_a0, b_A0.to(dt))
                if p + 1 < BATCH // 2:
                    sync_block_set("vector", "cube", 10, PIPE.PIPE_MTE3, PIPE.PIPE_FIX)
                chunk_off0 = chunk_off0 + chunk_step
                p_k0 = tl.advance(p_k0, (2 * BT, 0))
                p_k1 = tl.advance(p_k1, (2 * BT, 0))
                p_v0 = tl.advance(p_v0, (2 * BT, 0))
                p_v1 = tl.advance(p_v1, (2 * BT, 0))
                p_q0 = tl.advance(p_q0, (2 * BT, 0))
                p_q1 = tl.advance(p_q1, (2 * BT, 0))
                p_qs0 = tl.advance(p_qs0, (2 * H * BT, 0))
                p_qs1 = tl.advance(p_qs1, (2 * H * BT, 0))
                p_a0 = tl.advance(p_a0, (2 * H * BT, 0))

            # Drain the last chunk's score (last chunk is slot 1).
            last_t = i_g * BATCH + (BATCH - 1)
            last_tile = tile_base + last_t * H
            last_chunk_off = last_tile * BT
            b_gv = tl.load(gc_chunk + last_chunk_off + full).to(tl.float32)
            b_diff = b_gv[:, None] - b_gv[None, :]
            b_exp = tl.exp(b_diff)
            sync_block_wait("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            b_score = tl.load(p_sc1)
            b_A = tl.where(causal, b_score * b_exp, 0.0) * scale
            p_a = tl.make_block_ptr(
                a_out + last_tile * (BT * BT), (BT, BT), (BT, 1),
                (0, 0), (BT, BT), (1, 0),
            )
            tl.store(p_a, b_A.to(dt))

    with tle.scope(core_mode="cube"):
        if BATCH == 1:
            i_t = i_g
            t0 = i_t * BT
            tile = tile_base + i_t * H
            kb_off = wsb_base
            vb_off = kb_off + BT * K
            p_k_full = tl.make_block_ptr(
                k + base_k, (T, K), (Hg * K, 1),
                (t0, 0), (BT, K), (1, 0),
            )
            b_k = tl.load(p_k_full)
            p_q = tl.make_block_ptr(
                q + base_k, (T, K), (Hg * K, 1),
                (t0, 0), (BT, K), (1, 0),
            )
            b_q = tl.load(p_q)
            b_score = tl.dot(b_q, tl.trans(b_k)).to(tl.float32)
            p_sc = tl.make_block_ptr(
                wsf + wsf_base, (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0)
            )
            tl.store(p_sc, b_score)
            sync_block_set("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            p_inv = tl.make_block_ptr(
                a_inv_out + base_h * BT, (T, BT), (H * BT, 1),
                (t0, 0), (BT, BT), (1, 0),
            )
            b_ai = tl.load(p_inv).to(dt)
            sync_block_wait("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            p_kb = tl.make_block_ptr(
                wsb + kb_off, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0)
            )
            b_kb = tl.load(p_kb)
            p_w = tl.make_block_ptr(
                w + tile * (BT * K), (BT, K), (K, 1),
                (0, 0), (BT, K), (1, 0),
            )
            tl.store(p_w, tl.dot(b_ai, b_kb).to(dt))
            sync_block_wait("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            p_vb = tl.make_block_ptr(
                wsb + vb_off, (BT, V), (V, 1), (0, 0), (BT, V), (1, 0)
            )
            b_vb = tl.load(p_vb)
            p_u = tl.make_block_ptr(
                u + tile * (BT * V), (BT, V), (V, 1),
                (0, 0), (BT, V), (1, 0),
            )
            tl.store(p_u, tl.dot(b_ai, b_vb).to(dt))
        else:
            p_k0 = tl.make_block_ptr(
                k + base_k, (T, K), (Hg * K, 1),
                (i_g * BATCH * BT, 0), (BT, K), (1, 0),
            )
            p_k1 = tl.advance(p_k0, (BT, 0))
            p_q0 = tl.make_block_ptr(
                q + base_k, (T, K), (Hg * K, 1),
                (i_g * BATCH * BT, 0), (BT, K), (1, 0),
            )
            p_q1 = tl.advance(p_q0, (BT, 0))
            p_inv0 = tl.make_block_ptr(
                a_inv_out + base_h * BT, (T, BT), (H * BT, 1),
                (i_g * BATCH * BT, 0), (BT, BT), (1, 0),
            )
            p_inv1 = tl.advance(p_inv0, (BT, 0))
            cb_rows = i_b * NT * H * BT
            ch0_row = (i_h + i_g * BATCH * H) * BT
            p_w0 = tl.make_block_ptr(
                w + cb_rows * K, (NT * H * BT, K), (K, 1),
                (ch0_row, 0), (BT, K), (1, 0),
            )
            p_w1 = tl.advance(p_w0, (H * BT, 0))
            p_u0 = tl.make_block_ptr(
                u + cb_rows * V, (NT * H * BT, V), (V, 1),
                (ch0_row, 0), (BT, V), (1, 0),
            )
            p_u1 = tl.advance(p_u0, (H * BT, 0))
            for p in tl.range(0, BATCH // 2):
                # ---- slot 0: chunk 2*p ----
                b_k0 = tl.load(p_k0)
                b_q0 = tl.load(p_q0)
                b_ai0 = tl.load(p_inv0).to(dt)
                b_score0 = tl.dot(b_q0, tl.trans(b_k0)).to(tl.float32)
                if p > 0:
                    sync_block_wait("vector", "cube", 10, PIPE.PIPE_MTE3, PIPE.PIPE_FIX)
                tl.store(p_sc0, b_score0)
                sync_block_set("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                sync_block_wait("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                b_kb0 = tl.load(p_kb0)
                # Prefetch slot-1 operands behind kb0 so their MTE2 transfers
                # overlap the slot-0 W dot/FIX store.
                b_k1 = tl.load(p_k1)
                b_q1 = tl.load(p_q1)
                b_ai1 = tl.load(p_inv1).to(dt)
                tl.store(p_w0, tl.dot(b_ai0, b_kb0).to(dt))
                # Independent slot-1 score dot in the slot-0 vb wait shadow.
                b_score1 = tl.dot(b_q1, tl.trans(b_k1)).to(tl.float32)
                sync_block_wait("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                b_vb0 = tl.load(p_vb0)
                tl.store(p_u0, tl.dot(b_ai0, b_vb0).to(dt))
                if p + 1 < BATCH // 2:
                    sync_block_set("cube", "vector", 8, PIPE.PIPE_FIX, PIPE.PIPE_MTE3)

                # ---- slot 1: chunk 2*p+1 ----
                if p > 0:
                    sync_block_wait("vector", "cube", 11, PIPE.PIPE_MTE3, PIPE.PIPE_FIX)
                tl.store(p_sc1, b_score1)
                sync_block_set("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                sync_block_wait("vector", "cube", 3, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                b_kb1 = tl.load(p_kb1)
                tl.store(p_w1, tl.dot(b_ai1, b_kb1).to(dt))
                sync_block_wait("vector", "cube", 5, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                b_vb1 = tl.load(p_vb1)
                tl.store(p_u1, tl.dot(b_ai1, b_vb1).to(dt))
                if p + 1 < BATCH // 2:
                    sync_block_set("cube", "vector", 9, PIPE.PIPE_FIX, PIPE.PIPE_MTE3)
                p_k0 = tl.advance(p_k0, (2 * BT, 0))
                p_k1 = tl.advance(p_k1, (2 * BT, 0))
                p_q0 = tl.advance(p_q0, (2 * BT, 0))
                p_q1 = tl.advance(p_q1, (2 * BT, 0))
                p_inv0 = tl.advance(p_inv0, (2 * BT, 0))
                p_inv1 = tl.advance(p_inv1, (2 * BT, 0))
                p_w0 = tl.advance(p_w0, (2 * H * BT, 0))
                p_w1 = tl.advance(p_w1, (2 * H * BT, 0))
                p_u0 = tl.advance(p_u0, (2 * H * BT, 0))
                p_u1 = tl.advance(p_u1, (2 * H * BT, 0))
        sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_wait("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)


# Wide2 four-stream physical scan kernel.
@triton.jit(do_not_specialize=["T"])
def _wide2_physical_fwd_kernel(
    k, w, u, ex, fac, a, qs, o, h0, ht, wh, wf, T,
    H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, BV: tl.constexpr, NT: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr, STORE_FINAL_STATE: tl.constexpr,
):
    iv, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    hg = h // (H // Hg)
    row = (b * NT * H + h) * BT
    col = iv * BV
    pid = bh * (V // BV) + iv
    BVS: tl.constexpr = BV // 4
    col0 = col
    col1 = col + BVS
    col2 = col + 2 * BVS
    col3 = col + 3 * BVS
    # Four private BVS-wide mailboxes per program. Event IDs 0/1 are kept
    # for the compiler-inserted shared wh/wf prologue/epilogue handshake.
    # Per stream s: V->C token 2+s is reused strictly alternately for the
    # state and delta publications; C->V token 6+s alternates proj and up.
    wh_stride = (K + 2 * BT) * BVS
    wf_stride = (BT + K) * BVS
    s0_off = (pid * 4) * wh_stride
    s1_off = s0_off + wh_stride
    s2_off = s1_off + wh_stride
    s3_off = s2_off + wh_stride
    d0_off = s0_off + K * BVS
    du0_off = d0_off + BT * BVS
    d1_off = s1_off + K * BVS
    du1_off = d1_off + BT * BVS
    d2_off = s2_off + K * BVS
    du2_off = d2_off + BT * BVS
    d3_off = s3_off + K * BVS
    du3_off = d3_off + BT * BVS
    p0_off = (pid * 4) * wf_stride
    p1_off = p0_off + wf_stride
    p2_off = p1_off + wf_stride
    p3_off = p2_off + wf_stride
    up0_off = p0_off + BT * BVS
    up1_off = p1_off + BT * BVS
    up2_off = p2_off + BT * BVS
    up3_off = p3_off + BT * BVS
    dt = w.dtype.element_ty
    state0 = tl.zeros([K, BVS], tl.float32)
    state1 = tl.zeros([K, BVS], tl.float32)
    state2 = tl.zeros([K, BVS], tl.float32)
    state3 = tl.zeros([K, BVS], tl.float32)

    with tle.scope(core_mode="vector"):
        # Match the compiler-inserted AIC prologue waits for shared wh and wf.
        sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_set("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        if USE_INITIAL_STATE:
            p_h0_0 = tl.make_block_ptr(
                h0 + bh * K * V, (K, V), (V, 1), (0, col0), (K, BVS), (1, 0)
            )
            p_h0_1 = tl.make_block_ptr(
                h0 + bh * K * V, (K, V), (V, 1), (0, col1), (K, BVS), (1, 0)
            )
            p_h0_2 = tl.make_block_ptr(
                h0 + bh * K * V, (K, V), (V, 1), (0, col2), (K, BVS), (1, 0)
            )
            p_h0_3 = tl.make_block_ptr(
                h0 + bh * K * V, (K, V), (V, 1), (0, col3), (K, BVS), (1, 0)
            )
            state0 += tl.load(p_h0_0).to(tl.float32)
            state1 += tl.load(p_h0_1).to(tl.float32)
            state2 += tl.load(p_h0_2).to(tl.float32)
            state3 += tl.load(p_h0_3).to(tl.float32)
        p_s0 = tl.make_block_ptr(
            wh + s0_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
        )
        tl.store(p_s0, state0.to(dt))
        sync_block_set("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        p_s1 = tl.make_block_ptr(
            wh + s1_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
        )
        tl.store(p_s1, state1.to(dt))
        sync_block_set("vector", "cube", 3, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        p_s2 = tl.make_block_ptr(
            wh + s2_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
        )
        tl.store(p_s2, state2.to(dt))
        sync_block_set("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        p_s3 = tl.make_block_ptr(
            wh + s3_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
        )
        tl.store(p_s3, state3.to(dt))
        sync_block_set("vector", "cube", 5, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        for t in tl.range(0, NT, loop_unroll_factor=1):
            r = row + t * (H * BT)
            b_fac = tl.load(fac + r + tl.arange(0, BT)).to(tl.float32)
            gamma = tl.load(ex + r + (BT - 1)).to(tl.float32)
            # Stream 0 delta / scaled delta.
            p_u0 = tl.make_block_ptr(
                u + r * V, (BT, V), (V, 1), (0, col0), (BT, BVS), (1, 0)
            )
            b_u0 = tl.load(p_u0).to(tl.float32)
            sync_block_wait("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            p_proj0 = tl.make_block_ptr(
                wf + p0_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            delta0 = b_u0 - tl.load(p_proj0)
            p_d0 = tl.make_block_ptr(
                wh + d0_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            p_du0 = tl.make_block_ptr(
                wh + du0_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            tl.store(p_d0, delta0.to(dt))
            tl.store(p_du0, (delta0 * b_fac[:, None]).to(dt))
            sync_block_set("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            # Stream 1 delta / scaled delta.
            p_u1 = tl.make_block_ptr(
                u + r * V, (BT, V), (V, 1), (0, col1), (BT, BVS), (1, 0)
            )
            b_u1 = tl.load(p_u1).to(tl.float32)
            sync_block_wait("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            p_proj1 = tl.make_block_ptr(
                wf + p1_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            delta1 = b_u1 - tl.load(p_proj1)
            p_d1 = tl.make_block_ptr(
                wh + d1_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            p_du1 = tl.make_block_ptr(
                wh + du1_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            tl.store(p_d1, delta1.to(dt))
            tl.store(p_du1, (delta1 * b_fac[:, None]).to(dt))
            sync_block_set("vector", "cube", 3, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            # Stream 2 delta / scaled delta.
            p_u2 = tl.make_block_ptr(
                u + r * V, (BT, V), (V, 1), (0, col2), (BT, BVS), (1, 0)
            )
            b_u2 = tl.load(p_u2).to(tl.float32)
            sync_block_wait("cube", "vector", 8, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            p_proj2 = tl.make_block_ptr(
                wf + p2_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            delta2 = b_u2 - tl.load(p_proj2)
            p_d2 = tl.make_block_ptr(
                wh + d2_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            p_du2 = tl.make_block_ptr(
                wh + du2_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            tl.store(p_d2, delta2.to(dt))
            tl.store(p_du2, (delta2 * b_fac[:, None]).to(dt))
            sync_block_set("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            # Stream 3 delta / scaled delta.
            p_u3 = tl.make_block_ptr(
                u + r * V, (BT, V), (V, 1), (0, col3), (BT, BVS), (1, 0)
            )
            b_u3 = tl.load(p_u3).to(tl.float32)
            sync_block_wait("cube", "vector", 9, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            p_proj3 = tl.make_block_ptr(
                wf + p3_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            delta3 = b_u3 - tl.load(p_proj3)
            p_d3 = tl.make_block_ptr(
                wh + d3_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            p_du3 = tl.make_block_ptr(
                wh + du3_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            tl.store(p_d3, delta3.to(dt))
            tl.store(p_du3, (delta3 * b_fac[:, None]).to(dt))
            sync_block_set("vector", "cube", 5, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            # Cube consumes the mailbox only on the next iteration. Keep
            # the final token drain, but skip the unused low-precision copy.
            # Stream 0 state update.
            sync_block_wait("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            state0 = state0 * gamma
            p_up0 = tl.make_block_ptr(
                wf + up0_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
            )
            state0 += tl.load(p_up0)
            if t + 1 < NT:
                tl.store(p_s0, state0.to(dt))
            sync_block_set("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            # Stream 1 state update.
            sync_block_wait("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            state1 = state1 * gamma
            p_up1 = tl.make_block_ptr(
                wf + up1_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
            )
            state1 += tl.load(p_up1)
            if t + 1 < NT:
                tl.store(p_s1, state1.to(dt))
            sync_block_set("vector", "cube", 3, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            # Stream 2 state update.
            sync_block_wait("cube", "vector", 8, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            state2 = state2 * gamma
            p_up2 = tl.make_block_ptr(
                wf + up2_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
            )
            state2 += tl.load(p_up2)
            if t + 1 < NT:
                tl.store(p_s2, state2.to(dt))
            sync_block_set("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            # Stream 3 state update.
            sync_block_wait("cube", "vector", 9, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            state3 = state3 * gamma
            p_up3 = tl.make_block_ptr(
                wf + up3_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
            )
            state3 += tl.load(p_up3)
            if t + 1 < NT:
                tl.store(p_s3, state3.to(dt))
            sync_block_set("vector", "cube", 5, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        if STORE_FINAL_STATE:
            p_ht0 = tl.make_block_ptr(
                ht + bh * K * V, (K, V), (V, 1), (0, col0), (K, BVS), (1, 0)
            )
            p_ht1 = tl.make_block_ptr(
                ht + bh * K * V, (K, V), (V, 1), (0, col1), (K, BVS), (1, 0)
            )
            p_ht2 = tl.make_block_ptr(
                ht + bh * K * V, (K, V), (V, 1), (0, col2), (K, BVS), (1, 0)
            )
            p_ht3 = tl.make_block_ptr(
                ht + bh * K * V, (K, V), (V, 1), (0, col3), (K, BVS), (1, 0)
            )
            tl.store(p_ht0, state0)
            tl.store(p_ht1, state1)
            tl.store(p_ht2, state2)
            tl.store(p_ht3, state3)

    with tle.scope(core_mode="cube"):
        for t in tl.range(0, NT, loop_unroll_factor=1):
            r = row + t * (H * BT)
            p_w = tl.make_block_ptr(
                w + r * K, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0)
            )
            b_w = tl.load(p_w)
            # Stream 0/1 state tile prefetch into the per-stream wait shadows.
            sync_block_wait("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            p_s0 = tl.make_block_ptr(
                wh + s0_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
            )
            st0 = tl.load(p_s0)
            sync_block_wait("vector", "cube", 3, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            p_s1 = tl.make_block_ptr(
                wh + s1_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
            )
            st1 = tl.load(p_s1)
            # Stream 0 projection.
            p_proj0 = tl.make_block_ptr(
                wf + p0_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            tl.store(p_proj0, tl.dot(b_w, st0))
            sync_block_set("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            # Stream 2 state tile prefetch.
            sync_block_wait("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            p_s2 = tl.make_block_ptr(
                wh + s2_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
            )
            st2 = tl.load(p_s2)
            # Stream 1 projection.
            p_proj1 = tl.make_block_ptr(
                wf + p1_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            tl.store(p_proj1, tl.dot(b_w, st1))
            sync_block_set("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            # Stream 3 state tile prefetch.
            sync_block_wait("vector", "cube", 5, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            p_s3 = tl.make_block_ptr(
                wh + s3_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
            )
            st3 = tl.load(p_s3)
            # Shared full-K operands prefetched during the projection dots.
            p_qs = tl.make_block_ptr(
                qs + r * K, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0)
            )
            b_qs = tl.load(p_qs)
            p_a = tl.make_block_ptr(
                a + r * BT, (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0)
            )
            b_a = tl.load(p_a)
            p_k = tl.make_block_ptr(
                k + (b * T * Hg + hg) * K, (K, T), (1, Hg * K),
                (0, t * BT), (K, BT), (0, 1),
            )
            b_k = tl.load(p_k)
            # Stream 2 projection.
            p_proj2 = tl.make_block_ptr(
                wf + p2_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            tl.store(p_proj2, tl.dot(b_w, st2))
            sync_block_set("cube", "vector", 8, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            # Stream 3 projection.
            p_proj3 = tl.make_block_ptr(
                wf + p3_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            tl.store(p_proj3, tl.dot(b_w, st3))
            sync_block_set("cube", "vector", 9, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            # Stream 0/1 delta tiles prefetched into the per-stream wait shadows.
            sync_block_wait("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            p_d0 = tl.make_block_ptr(
                wh + d0_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            p_du0 = tl.make_block_ptr(
                wh + du0_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            b_d0 = tl.load(p_d0)
            b_du0 = tl.load(p_du0)
            sync_block_wait("vector", "cube", 3, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            p_d1 = tl.make_block_ptr(
                wh + d1_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            p_du1 = tl.make_block_ptr(
                wh + du1_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            b_d1 = tl.load(p_d1)
            b_du1 = tl.load(p_du1)
            # Stream 0 update and output.
            p_up0 = tl.make_block_ptr(
                wf + up0_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
            )
            tl.store(p_up0, tl.dot(b_k, b_du0))
            sync_block_set("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            b_o0 = tl.dot(b_qs, st0) + tl.dot(b_a, b_d0).to(tl.float32)
            p_o0 = tl.make_block_ptr(
                o + (b * T * H + h) * V, (T, V), (H * V, 1),
                (t * BT, col0), (BT, BVS), (1, 0),
            )
            tl.store(p_o0, b_o0.to(dt))
            # Stream 2 delta tile prefetch.
            sync_block_wait("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            p_d2 = tl.make_block_ptr(
                wh + d2_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            p_du2 = tl.make_block_ptr(
                wh + du2_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            b_d2 = tl.load(p_d2)
            b_du2 = tl.load(p_du2)
            # Stream 1 update and output.
            p_up1 = tl.make_block_ptr(
                wf + up1_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
            )
            tl.store(p_up1, tl.dot(b_k, b_du1))
            sync_block_set("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            b_o1 = tl.dot(b_qs, st1) + tl.dot(b_a, b_d1).to(tl.float32)
            p_o1 = tl.make_block_ptr(
                o + (b * T * H + h) * V, (T, V), (H * V, 1),
                (t * BT, col1), (BT, BVS), (1, 0),
            )
            tl.store(p_o1, b_o1.to(dt))
            # Stream 3 delta tile prefetch.
            sync_block_wait("vector", "cube", 5, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            p_d3 = tl.make_block_ptr(
                wh + d3_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            p_du3 = tl.make_block_ptr(
                wh + du3_off, (BT, BVS), (BVS, 1), (0, 0), (BT, BVS), (1, 0)
            )
            b_d3 = tl.load(p_d3)
            b_du3 = tl.load(p_du3)
            # Stream 2 update and output.
            p_up2 = tl.make_block_ptr(
                wf + up2_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
            )
            tl.store(p_up2, tl.dot(b_k, b_du2))
            sync_block_set("cube", "vector", 8, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            b_o2 = tl.dot(b_qs, st2) + tl.dot(b_a, b_d2).to(tl.float32)
            p_o2 = tl.make_block_ptr(
                o + (b * T * H + h) * V, (T, V), (H * V, 1),
                (t * BT, col2), (BT, BVS), (1, 0),
            )
            tl.store(p_o2, b_o2.to(dt))
            # Stream 3 update and output.
            p_up3 = tl.make_block_ptr(
                wf + up3_off, (K, BVS), (BVS, 1), (0, 0), (K, BVS), (1, 0)
            )
            tl.store(p_up3, tl.dot(b_k, b_du3))
            sync_block_set("cube", "vector", 9, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            b_o3 = tl.dot(b_qs, st3) + tl.dot(b_a, b_d3).to(tl.float32)
            p_o3 = tl.make_block_ptr(
                o + (b * T * H + h) * V, (T, V), (H * V, 1),
                (t * BT, col3), (BT, BVS), (1, 0),
            )
            tl.store(p_o3, b_o3.to(dt))
        # Drain the final look-ahead state publishes (one extra per stream)
        # and the two compiler-inserted Vector epilogue tokens.
        sync_block_wait("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_wait("vector", "cube", 3, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_wait("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_wait("vector", "cube", 5, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_wait("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
