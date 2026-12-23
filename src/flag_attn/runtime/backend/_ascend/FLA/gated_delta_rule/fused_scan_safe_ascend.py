# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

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
from triton.language.extra.cann.extension import extract_slice

from .fast_launch import fast_launch
from .kernel_opt_ascend import (
    _WAVE_DIAG_FLOATS,
    _decay_ratio_from_split,
    _decay_split,
    _inverse_waves,
)
from .raw_inverse_batch import launch_stitch_inverse_dispatch
from .raw_inverse_dual import _store_wave, launch_inverse64_rawdiag_dual


@triton.jit(do_not_specialize=["T"])
def _kkt_scores_kernel(
    q, k, E1, B1, L_FULL, A_OUT, T,
    H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr,
    NT: tl.constexpr, BT: tl.constexpr,
    REP: tl.constexpr, FACTOR_T: tl.constexpr,
    SQB: tl.constexpr, SQT: tl.constexpr, SQH: tl.constexpr, SQK: tl.constexpr,
    SKB: tl.constexpr, SKT: tl.constexpr, SKH: tl.constexpr, SKK: tl.constexpr,
    B: tl.constexpr, JOBS: tl.constexpr, BATCH: tl.constexpr,
    WRITE_A: tl.constexpr, Scores,
):
    # The output buffer is unused until inverse/scan. Keep KKT and QKT scores in
    # separate slots there until both vector lanes have consumed them.
    tl.static_assert(WRITE_A and JOBS % BATCH == 0 and H % BATCH == 0)
    tl.static_assert(BATCH <= 8)
    pid = tl.program_id(0)
    r = tl.arange(0, BT)
    off = r[:, None] * BT + r[None, :]
    slot = pid * 2 * BATCH * BT * BT
    with tle.scope(core_mode="vector"):
        for group in tl.range(pid, JOBS // BATCH, 20):
            t = group // (B * H // BATCH)
            bh = group * BATCH % (B * H)
            tile = ((bh // H) * NT + t) * H + bh % H
            for j in tl.static_range(BATCH):
                fi = (bh + j) * FACTOR_T + t * BT + r
                e = tl.load(E1 + fi).to(tl.float32)
                beta = tl.load(B1 + fi).to(tl.float32)
                ratio = e[:, None] / tl.maximum(e[None, :], 1e-30)
                sync_block_wait("cube", "vector", j, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                score = tl.load(Scores + slot + j * BT * BT + off)
                qk = tl.load(Scores + slot + (BATCH + j) * BT * BT + off)
                tl.store(L_FULL + (tile + j) * BT * BT + off, score * beta[:, None] * ratio)
                a = tl.where(r[:, None] >= r[None, :], qk * ratio, 0.0)
                tl.store(A_OUT + (tile + j) * BT * BT + off, a.to(A_OUT.dtype.element_ty))
            if group + 20 < JOBS // BATCH:
                sync_block_set("vector", "cube", 8, PIPE.PIPE_MTE3, PIPE.PIPE_FIX)
    with tle.scope(core_mode="cube"):
        for group in tl.range(pid, JOBS // BATCH, 20):
            t = group // (B * H // BATCH)
            bh = group * BATCH % (B * H)
            if group != pid:
                sync_block_wait("vector", "cube", 8, PIPE.PIPE_MTE3, PIPE.PIPE_FIX)
            for j in tl.static_range(BATCH):
                h = (bh % H + j) // REP
                pk = tl.make_block_ptr(k + (bh // H) * SKB + h * SKH, (T, K),
                                       (SKT, SKK), (t * BT, 0), (BT, K), (1, 0))
                pq = tl.make_block_ptr(q + (bh // H) * SQB + h * SQH, (T, K),
                                       (SQT, SQK), (t * BT, 0), (BT, K), (1, 0))
                kv = tl.load(pk)
                qv = tl.load(pq)
                tl.store(Scores + slot + j * BT * BT + off, tl.dot(kv, tl.trans(kv)))
                tl.store(Scores + slot + (BATCH + j) * BT * BT + off, tl.dot(qv, tl.trans(kv)))
                sync_block_set("cube", "vector", j, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)


@triton.jit(do_not_specialize=["T"])
def _factor_kkt_blocks_safe_inplace_kernel(
    g, beta, k, G_CUM, G1, SF, E1, B1, BE1, W1, L_FULL, Scores, T,
    H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr,
    NT: tl.constexpr, BT: tl.constexpr,
    REP: tl.constexpr, FACTOR_T: tl.constexpr,
    SGB: tl.constexpr, SGT: tl.constexpr, SGH: tl.constexpr,
    SBB: tl.constexpr, SBT: tl.constexpr, SBH: tl.constexpr,
    SKB: tl.constexpr, SKT: tl.constexpr, SKH: tl.constexpr, SKK: tl.constexpr,
    B: tl.constexpr, JOBS: tl.constexpr, BATCH: tl.constexpr,
    WRITE_G_CUM: tl.constexpr = True,
):
    """Fused factor and KKT with separate Cube and Vector destinations.

    The Vector scope computes the exact per-token factors for this program's
    BATCH consecutive heads of one chunk (same expressions/order/casts as
    ``_factor_headfirst_safe_kernel``), publishes E1/B1/BE1/W1 (and G_CUM when
    requested) to their existing buffers, and then consumes each Cube raw
    FP32 score tile through the unchanged safe-KKT ratio/mask/cast expression.
    The Cube scope performs the unchanged ``tl.dot(k, trans(k))`` and stores
    the raw FP32 score into the unused output buffer via tokens 0..BATCH-1
    (BATCH is 16 for the default aligned geometry, 8 for the fallback).
    """
    tl.static_assert(BATCH == 8 or BATCH == 16)
    first = tl.program_id(0) * BATCH
    r = tl.arange(0, BT)
    h_ids = tl.arange(0, BATCH)
    rl = tl.arange(0, BT)
    with tle.scope(core_mode="vector"):
        i_t = first // (B * H)
        i_bh0 = first % (B * H)
        i_b = i_bh0 // H
        i_h0 = i_bh0 % H
        rt = i_t * BT + r
        rh = i_h0 + h_ids
        # Factor tile: [BT, BATCH] exactly as _factor_headfirst_safe_kernel,
        # with the aligned H%BATCH==0 / T%BT==0 guard making masks redundant.
        g_off = i_b * SGB + rt[:, None] * SGT + rh[None, :] * SGH
        beta_off = i_b * SBB + rt[:, None] * SBT + rh[None, :] * SBH
        b_g = tl.load(g + g_off).to(tl.float32)
        b_gc = tl.cumsum(b_g, axis=0)
        b_e = tl.exp(b_gc)
        b_beta = tl.load(beta + beta_off).to(tl.float32)
        last_gc = tl.sum(
            tl.where(rl[:, None] == BT - 1, b_gc, 0.0), axis=0,
        )
        b_abs = tl.max(tl.abs(b_gc), axis=0)
        b_last = tl.exp(last_gc)
        b_w = b_last[None, :] / tl.maximum(b_e, 1e-30)
        b_safe = (b_abs < 60.0).to(tl.float32)
        tl.store(SF + (i_b * H + i_h0 + h_ids) * NT + i_t, b_safe)
        if WRITE_G_CUM:
            gc_dst = i_b * T * H + rt[:, None] * H + rh[None, :]
            tl.store(G_CUM + gc_dst, b_gc)
        factor_dst = i_b * H * FACTOR_T + rh[None, :] * FACTOR_T + rt[:, None]
        tl.store(G1 + factor_dst, b_gc)
        tl.store(E1 + factor_dst, b_e)
        tl.store(B1 + factor_dst, b_beta)
        tl.store(BE1 + factor_dst, b_beta * b_e)
        tl.store(W1 + factor_dst, b_w)
        # Extract head columns locally. A GM reload would read factors written
        # by the other vector lane without an intervening cross-lane fence.
        e_cols = tl.trans(b_e)
        beta_cols = tl.trans(b_beta)
        tile0 = (i_b * NT + i_t) * H + i_h0
        for jj in tl.static_range(0, BATCH):
            e = tl.reshape(extract_slice(e_cols, [jj, 0], [1, BT], [1, 1]), (BT,))
            be = tl.reshape(extract_slice(beta_cols, [jj, 0], [1, BT], [1, 1]), (BT,))
            sync_block_wait("cube", "vector", jj, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            off = (tile0 + jj) * (BT * BT) + r[:, None] * BT + r[None, :]
            b_score = tl.load(Scores + off)
            b_ratio = e[:, None] / tl.maximum(e[None, :], 1e-30)
            tl.store(L_FULL + off, b_score * be[:, None] * b_ratio)
    with tle.scope(core_mode="cube"):
        i_t = first // (B * H)
        i_bh0 = first % (B * H)
        i_b = i_bh0 // H
        i_h0 = i_bh0 % H
        tile0 = (i_b * NT + i_t) * H + i_h0
        i_hg = i_h0 // REP
        p_k = tl.make_block_ptr(
            k + i_b * SKB + i_hg * SKH, (T, K), (SKT, SKK),
            (i_t * BT, 0), (BT, K), (1, 0),
        )
        b_k = tl.load(p_k)
        for jj in tl.static_range(0, BATCH):
            if jj + 1 < BATCH:
                i_hg_n = (i_h0 + jj + 1) // REP
                p_k_n = tl.make_block_ptr(
                    k + i_b * SKB + i_hg_n * SKH, (T, K), (SKT, SKK),
                    (i_t * BT, 0), (BT, K), (1, 0),
                )
                b_k_n = tl.load(p_k_n)
            b_score = tl.dot(b_k, tl.trans(b_k)).to(tl.float32)
            off = (tile0 + jj) * (BT * BT) + r[:, None] * BT + r[None, :]
            tl.store(Scores + off, b_score)
            sync_block_set("cube", "vector", jj, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            if jj + 1 < BATCH:
                b_k = b_k_n


def fused_scan_safe_ascend(
    q, k, v, e1, b1, factor_t, rep, chunk_size,
    scale, initial_state, output_final_state,
    *, output_dtype, be1, w1, g1, sf, write_a, fused_factor,
):
    """Run the bounded FP16 scan or the K=64 mailbox for supported tiles."""
    from .fused_ascend import _fast_scratch, _scratch_enabled

    B, T, H, V = v.shape
    K, BV, BT = V, V, int(chunk_size)
    NT = T // BT
    hg = k.shape[2]
    jobs = B * NT * H
    k_strides, q_strides, v_strides = k.stride(), q.stride(), v.stride()
    warps, stages = 4, 2
    batch = 8 if jobs >= 2048 else 4
    explicit = K == 128
    if explicit and (initial_state is not None or not output_final_state or
                     B * H > 256 or (B * H) % 2 or H % 8 or batch != 8):
        return None
    if not explicit and (H % batch or B * T * H * V * 2 < 20 * 2 * batch * BT * BT * 4):
        return None
    g_f, beta_f, *_ = fused_factor
    prezeroed = False
    if _scratch_enabled():
        buf = _fast_scratch(B, T, H, K, v.shape[-1], BT, k.dtype, k.device)
        inv_key = ("safe_inverse", output_dtype, B, NT, H, BT)
        inverse = buf.get(inv_key)
        if inverse is None:
            inverse = torch.zeros(
                (B, NT, H, BT, BT), dtype=output_dtype, device=k.device,
            )
            buf[inv_key] = inverse
        prezeroed = True
    else:
        inverse = torch.empty((B, NT, H, BT, BT),
                              dtype=output_dtype, device=k.device)
    a_out = torch.empty(
        (1,) if explicit else (B, NT, H, BT, BT),
        dtype=output_dtype, device=k.device,
    )
    o = torch.empty((B, T, H, V), dtype=output_dtype, device=k.device)
    final_state = (
        torch.empty((B, H, K, V), dtype=torch.float32, device=k.device)
        if output_final_state else None
    )
    inverse_flat = inverse.view(-1, BT, BT)
    wave_waves = _inverse_waves(jobs)
    score_floats = 20 * 16 * (BT * BT + 1024)
    fused_wave = (
        explicit and not write_a and rep == 1 and prezeroed and wave_waves
        and g_f.dtype == beta_f.dtype == output_dtype == torch.float16
        and o.numel() * o.element_size() >= (score_floats + _WAVE_DIAG_FLOATS) * 4
    )
    if fused_wave:
        # Keep scores and diagonals in the output mailbox until the scan starts.
        scratch = o.view(torch.float32).view(-1)
        factor_chunks = 4 if B >= 2 and H <= 32 and B * H <= 64 and NT % 4 == 0 else 1
        fast_launch(
            _factor_headfirst_safe_nogc_kernel,
            (NT // factor_chunks, B * triton.cdiv(H, 16)), 4, 2,
            extra_options={"inject_barrier_all": True} if factor_chunks > 1 else None,
        )(
            g_f, beta_f, g1, sf, e1, b1, be1, w1, T,
            H, BT, 16, factor_t, NT, *g_f.stride(), *beta_f.stride(),
            H % 16 == 0, factor_chunks,
        )
        grid = min(20, jobs // 8)
        wave_count, wave_extra = divmod(jobs // 8, grid)
        fast_launch(
            _fused_kkt_wave_kernel, (grid,), 4, 1,
            extra_options={
                "disable_auto_inject_block_sync": True,
                "enable_legacy_insert_load_store_for_mix_cv": True,
            },
        )(
            k, e1, g1, sf, b1, scratch[:score_floats],
            scratch[score_floats:score_floats + _WAVE_DIAG_FLOATS],
            inverse_flat, inverse_flat.view(torch.int32), T,
            H, K, NT, BT, factor_t, *k_strides, wave_count, wave_extra,
        )
    else:
        L_full = torch.empty((B, NT, H, BT, BT), dtype=torch.float32, device=k.device)
        L_flat = L_full.view(-1, BT, BT)
        if explicit:
            fused_batch = 16 if H % 16 == 0 else 8
            # This route requires FP16, K=V=128, BT=64: two output words per score.
            scores = o.view(torch.float32).view(-1)
            kkt_opts = {"disable_auto_inject_block_sync": True}
            fast_launch(
                _factor_kkt_blocks_safe_inplace_kernel,
                (triton.cdiv(jobs, fused_batch),), 4, 2,
                extra_options=kkt_opts,
            )(
                g_f, beta_f, k, e1, g1, sf, e1, b1, be1, w1, L_full, scores, T,
                H, hg, K, NT, BT, rep, factor_t,
                g_f.stride(0), g_f.stride(1), g_f.stride(2),
                beta_f.stride(0), beta_f.stride(1), beta_f.stride(2),
                *k_strides, B, jobs, fused_batch, False,
            )
        else:
            from .fused_ascend import _launch_factor_headfirst_safe

            _launch_factor_headfirst_safe(g_f, beta_f, None, g1, sf, e1, b1, be1, w1, T, H, BT, factor_t)
            fast_launch(
                _kkt_scores_kernel, (min(20, jobs // batch),), 4, 2,
                extra_options={"disable_auto_inject_block_sync": True},
            )(
                q, k, e1, b1, L_full, a_out, T,
                H, hg, K, NT, BT, rep, factor_t,
                *q_strides, *k_strides, B, jobs, batch, True, o.view(torch.float32).view(-1),
            )
        pipe_wave = prezeroed and wave_waves != 0 and o.numel() * o.element_size() >= _WAVE_DIAG_FLOATS * 4
        if pipe_wave:
            from .raw_inverse_dual import launch_pipe_group
            # The scan first writes o after this stream's inverse completes.
            diag_flat = o.view(torch.float32).view(-1)[:_WAVE_DIAG_FLOATS].view(-1, 2, 33, 32)
            launch_pipe_group(L_flat, diag_flat, inverse_flat, jobs, waves=wave_waves)
        else:
            diag_flat = torch.empty((jobs, 2, 33, 32), dtype=torch.float32, device=k.device)
            top_written = launch_inverse64_rawdiag_dual(
                L_flat, diag_flat, inverse_flat,
            )
            launch_stitch_inverse_dispatch(
                L_flat, diag_flat, inverse, H, NT, jobs,
                prezeroed=prezeroed, write_top=not top_written,
            )
    if explicit:
        n_pairs = (B * H) // 2
        wh_stride = 73728 + 2 * BT * BT
        wf_stride = 81920
        # The fused route already owns stream-private scratch for this shape.
        scan_scratch = buf.get("lowpar_scan") if fused_wave else None
        if scan_scratch is None:
            Wh = torch.empty((n_pairs * wh_stride,), dtype=torch.float16, device=k.device)
            Wf = torch.empty((n_pairs * wf_stride,), dtype=torch.float32, device=k.device)
            if fused_wave:
                buf["lowpar_scan"] = (Wh, Wf)
        else:
            Wh, Wf = scan_scratch
        fast_launch(
            _fused_scan_safe_explicit_dual_lowpar_kernel,
            (1, n_pairs), warps, stages,
        )(
            q, k, v, e1, g1, sf, b1, be1, w1, inverse, a_out,
            o, final_state, Wh, Wf, scale, T,
            H, K, V, BT, BV, NT, rep, factor_t,
            *q_strides, *k_strides, *v_strides, write_a,
        )
    else:
        from .fused_scan_ascend import _launch_scan_mailbox

        if not _launch_scan_mailbox(
            q, k, v, e1, b1, inverse, a_out, o, initial_state, final_state,
            scale, factor_t, rep, L_flat, be1=be1, w1=w1,
        ):
            return None
    return o, final_state, None, True


# Fused KKT/wave helper kernels.
_SRC = str(Path(__file__).with_name("raw_inverse_outer_dual.cpp"))


@dialect(name="cann", file=_SRC, extern_func_name="wave_pre_fp",
         pipeline={"core": "vector", "pipe": "PIPE_V"})
def _fp_pre(*args, **kwargs):
    ...


@triton.jit
def _scale_quads(E1, G1, SF, fi, B1, LSCR, jb, eb, r32, offA, offC, offD):
    b0 = tl.load(B1 + eb + r32).to(tl.float32)
    b1 = tl.load(B1 + eb + 32 + r32).to(tl.float32)
    if tl.load(SF + fi).to(tl.float32) > 0.5:
        es = tl.load(E1 + eb + tl.arange(0, 64)).to(tl.float32)
        e0 = extract_slice(es, [0], [32], [1])
        e1 = extract_slice(es, [32], [32], [1])
        d0 = tl.where(e0[None, :] > 1e-30, e0[None, :], 1e-30)
        rA = e0[:, None] / d0
        rC = e1[:, None] / d0
        d1 = tl.where(e1[None, :] > 1e-30, e1[None, :], 1e-30)
        rD = e1[:, None] / d1
    else:
        g0 = tl.load(G1 + eb + r32).to(tl.float32)
        g1 = tl.load(G1 + eb + 32 + r32).to(tl.float32)
        mc0, kc0 = _decay_split(g0)
        mc1, kc1 = _decay_split(g1)
        rA = _decay_ratio_from_split(mc0, kc0, mc0, kc0)
        rC = _decay_ratio_from_split(mc1, kc1, mc0, kc0)
        rD = _decay_ratio_from_split(mc1, kc1, mc1, kc1)
    sA = tl.load(LSCR + jb + offA)
    lA = sA * b0[:, None] * rA
    sC = tl.load(LSCR + jb + offC)
    lC = sC * b1[:, None] * rC
    # Append a packed 32x32 scaled C per slot after the 20x16 raw scores.
    c_base = 20 * 16 * 4096 + jb // 4
    tl.store(LSCR + c_base + r32[:, None] * 32 + r32[None, :], lC.to(tl.float32))
    sD = tl.load(LSCR + jb + offD)
    lD = sD * b1[:, None] * rD
    return lA.to(tl.float32), lD.to(tl.float32)


@triton.jit(do_not_specialize=["T"])
def _factor_headfirst_safe_nogc_kernel(
    g, beta, g1, sf, e1, b1, be1, w1, T,
    H: tl.constexpr, BT: tl.constexpr, BH: tl.constexpr,
    FACTOR_T: tl.constexpr, NT: tl.constexpr,
    SGB: tl.constexpr, SGT: tl.constexpr, SGH: tl.constexpr,
    SBB: tl.constexpr, SBT: tl.constexpr, SBH: tl.constexpr,
    ALIGNED: tl.constexpr = False,
    CHUNKS: tl.constexpr = 1,
):
    i_cg, i_bht = tl.program_id(0), tl.program_id(1)
    n_h_tiles: tl.constexpr = tl.cdiv(H, BH)
    i_b = i_bht // n_h_tiles
    i_h0 = (i_bht % n_h_tiles) * BH
    rc = tl.arange(0, CHUNKS)
    rt_local = tl.arange(0, BT)
    rh = i_h0 + tl.arange(0, BH)
    rt = (i_cg * CHUNKS + rc[:, None, None]) * BT + rt_local[None, :, None]
    hr = rh[None, None, :]
    g_offset = i_b * SGB + rt * SGT + hr * SGH
    beta_offset = i_b * SBB + rt * SBT + hr * SBH
    if ALIGNED:
        b_g = tl.load(g + g_offset).to(tl.float32)
        b_beta = tl.load(beta + beta_offset).to(tl.float32)
    else:
        mask = (rt < T) & (hr < H)
        b_g = tl.load(g + g_offset, mask=mask, other=0.0).to(tl.float32)
        b_beta = tl.load(beta + beta_offset, mask=mask, other=0.0).to(tl.float32)
    b_gc = tl.cumsum(b_g, axis=1)
    b_e = tl.exp(b_gc)
    last_gc = tl.sum(
        tl.where(rt_local[None, :, None] == BT - 1, b_gc, 0.0), axis=1,
    )
    b_abs = tl.max(tl.abs(b_gc), axis=1)
    if tl.sum((b_abs < 60.0).to(tl.float32)) == CHUNKS * BH:
        b_last = tl.exp(last_gc)
        b_w = b_last[:, None, :] / tl.where(b_e > 1e-30, b_e, 1e-30)
    else:
        b_w = tl.exp(last_gc[:, None, :] - b_gc)
    factor_dst = i_b * H * FACTOR_T + hr * FACTOR_T + rt
    safe = (b_abs < 60.0).to(tl.float32)
    chunk_ids = i_cg * CHUNKS + rc
    sf_idx = (i_b * H + rh[None, :]) * NT + chunk_ids[:, None]
    tl.store(sf + sf_idx, safe,
             mask=(chunk_ids[:, None] < NT) & (rh[None, :] < H))
    if ALIGNED:
        tl.store(g1 + factor_dst, b_gc)
        tl.store(e1 + factor_dst, b_e)
        tl.store(b1 + factor_dst, b_beta)
        tl.store(be1 + factor_dst, b_beta * b_e)
        tl.store(w1 + factor_dst, b_w)
    else:
        mask = (rt < T) & (hr < H)
        tl.store(g1 + factor_dst, b_gc, mask=mask)
        tl.store(e1 + factor_dst, b_e, mask=mask)
        tl.store(b1 + factor_dst, b_beta, mask=mask)
        tl.store(be1 + factor_dst, b_beta * b_e, mask=mask)
        tl.store(w1 + factor_dst, b_w, mask=mask)


@triton.jit(do_not_specialize=["T"])
def _fused_kkt_wave_kernel(
    k, E1, G1, SF, B1, LSCR, DIAG, OUT, OUT_BITS, T,
    H: tl.constexpr, K: tl.constexpr,
    NT: tl.constexpr, BT: tl.constexpr, FACTOR_T: tl.constexpr,
    SKB: tl.constexpr, SKT: tl.constexpr, SKH: tl.constexpr, SKK: tl.constexpr,
    WAVES: tl.constexpr, EXTRA: tl.constexpr,
):
    pid = tl.program_id(0)
    start = (pid * WAVES + tl.minimum(pid, EXTRA)) * 8
    count = WAVES + (pid < EXTRA).to(tl.int32)
    r = tl.arange(0, BT)
    r32 = tl.arange(0, 32)
    off = r32[:, None] * 32 + r32[None, :]
    cb = (r32[:, None] + 32) * 64 + r32[None, :]
    with tle.scope(core_mode="vector"):
        sub = sub_vec_id()
        eye = tl.reshape((tl.arange(0, 1024) % 33 == 0).to(tl.float32), (32, 32))
        for gidx in tl.range(0, count, loop_unroll_factor=1):
            first = start + gidx * 8
            i_b = first // (NT * H)
            rem = first % (NT * H)
            i_t = rem // H
            i_h0 = rem % H
            # Cube raw scores for this wave are ready.
            sync_block_wait("cube", "vector", 0, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            slot = pid * 16 + (gidx & 1) * 8
            l_base = slot * (BT * BT)
            offA = r32[:, None] * BT + r32[None, :]
            offC = (r32[:, None] + 32) * BT + r32[None, :]
            offD = (r32[:, None] + 32) * BT + 32 + r32[None, :]
            lj0 = sub * 4
            hb0 = i_b * H * FACTOR_T + (i_h0 + lj0) * FACTOR_T + i_t * BT
            a0, d0 = _scale_quads(
                E1, G1, SF, (i_b * H + i_h0 + lj0) * NT + i_t,
                B1, LSCR, l_base + lj0 * (BT * BT), hb0,
                r32, offA, offC, offD)
            lj1 = sub * 4 + 1
            hb1 = i_b * H * FACTOR_T + (i_h0 + lj1) * FACTOR_T + i_t * BT
            a1, d1 = _scale_quads(
                E1, G1, SF, (i_b * H + i_h0 + lj1) * NT + i_t,
                B1, LSCR, l_base + lj1 * (BT * BT), hb1,
                r32, offA, offC, offD)
            lj2 = sub * 4 + 2
            hb2 = i_b * H * FACTOR_T + (i_h0 + lj2) * FACTOR_T + i_t * BT
            a2, d2 = _scale_quads(
                E1, G1, SF, (i_b * H + i_h0 + lj2) * NT + i_t,
                B1, LSCR, l_base + lj2 * (BT * BT), hb2,
                r32, offA, offC, offD)
            lj3 = sub * 4 + 3
            hb3 = i_b * H * FACTOR_T + (i_h0 + lj3) * FACTOR_T + i_t * BT
            a3, d3 = _scale_quads(
                E1, G1, SF, (i_b * H + i_h0 + lj3) * NT + i_t,
                B1, LSCR, l_base + lj3 * (BT * BT), hb3,
                r32, offA, offC, offD)
            arena = tle.dsa.alloc([712, 32], dtype=tl.uint32,
                                  mem_addr_space=tle.dsa.ascend.UB)
            mem = tle.dsa.to_tensor(arena, writable=True)
            tl.static_assert(OUT.dtype.element_ty == tl.float16)
            result = raw.call(_fp_pre, [a0, a1, a2, a3, d0, d1, d2, d3, eye, mem],
                              output_indices=[9])
            _store_wave(result, DIAG + slot * 2112, OUT_BITS + first * 2048, sub, 4096)
            sync_block_set("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            if gidx > 0:
                sync_block_wait("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
        sync_block_wait("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
    with tle.scope(core_mode="cube"):
        for gidx in tl.range(0, count + 1, loop_unroll_factor=1):
            if gidx < count:
                first = start + gidx * 8
                i_b = first // (NT * H)
                rem = first % (NT * H)
                i_t = rem // H
                i_h0 = rem % H
                slot = pid * 16 + (gidx & 1) * 8
                l_base = slot * (BT * BT)
                for j in tl.static_range(0, 8, 4):
                    p_k0 = tl.make_block_ptr(
                        k + i_b * SKB + (i_h0 + j + 0) * SKH,
                        (T, K), (SKT, SKK),
                        (i_t * BT, 0), (BT, K), (1, 0),
                    )
                    b_k0 = tl.load(p_k0)
                    p_k1 = tl.make_block_ptr(
                        k + i_b * SKB + (i_h0 + j + 1) * SKH,
                        (T, K), (SKT, SKK),
                        (i_t * BT, 0), (BT, K), (1, 0),
                    )
                    b_k1 = tl.load(p_k1)
                    p_k2 = tl.make_block_ptr(
                        k + i_b * SKB + (i_h0 + j + 2) * SKH,
                        (T, K), (SKT, SKK),
                        (i_t * BT, 0), (BT, K), (1, 0),
                    )
                    b_k2 = tl.load(p_k2)
                    p_k3 = tl.make_block_ptr(
                        k + i_b * SKB + (i_h0 + j + 3) * SKH,
                        (T, K), (SKT, SKK),
                        (i_t * BT, 0), (BT, K), (1, 0),
                    )
                    b_k3 = tl.load(p_k3)
                    b_s0 = tl.dot(b_k0, tl.trans(b_k0)).to(tl.float32)
                    b_s1 = tl.dot(b_k1, tl.trans(b_k1)).to(tl.float32)
                    b_s2 = tl.dot(b_k2, tl.trans(b_k2)).to(tl.float32)
                    b_s3 = tl.dot(b_k3, tl.trans(b_k3)).to(tl.float32)
                    s_off0 = l_base + (j + 0) * (BT * BT) + r[:, None] * BT + r[None, :]
                    tl.store(LSCR + s_off0, b_s0)
                    s_off1 = l_base + (j + 1) * (BT * BT) + r[:, None] * BT + r[None, :]
                    tl.store(LSCR + s_off1, b_s1)
                    s_off2 = l_base + (j + 2) * (BT * BT) + r[:, None] * BT + r[None, :]
                    tl.store(LSCR + s_off2, b_s2)
                    s_off3 = l_base + (j + 3) * (BT * BT) + r[:, None] * BT + r[None, :]
                    tl.store(LSCR + s_off3, b_s3)
                sync_block_set("cube", "vector", 0, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            if gidx > 0:
                sync_block_wait("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                pfirst = start + (gidx - 1) * 8
                pslot = pid * 16 + ((gidx - 1) & 1) * 8
                pl_base = 20 * 16 * 4096 + pslot * 1024
                d0 = tl.load(DIAG + (pslot + 0) * 2112 + 1056 + off)
                c0 = tl.load(LSCR + pl_base + 0 * 1024 + off)
                d1 = tl.load(DIAG + (pslot + 1) * 2112 + 1056 + off)
                c1 = tl.load(LSCR + pl_base + 1 * 1024 + off)
                d2 = tl.load(DIAG + (pslot + 2) * 2112 + 1056 + off)
                c2 = tl.load(LSCR + pl_base + 2 * 1024 + off)
                d3 = tl.load(DIAG + (pslot + 3) * 2112 + 1056 + off)
                c3 = tl.load(LSCR + pl_base + 3 * 1024 + off)
                d4 = tl.load(DIAG + (pslot + 4) * 2112 + 1056 + off)
                c4 = tl.load(LSCR + pl_base + 4 * 1024 + off)
                d5 = tl.load(DIAG + (pslot + 5) * 2112 + 1056 + off)
                c5 = tl.load(LSCR + pl_base + 5 * 1024 + off)
                d6 = tl.load(DIAG + (pslot + 6) * 2112 + 1056 + off)
                c6 = tl.load(LSCR + pl_base + 6 * 1024 + off)
                d7 = tl.load(DIAG + (pslot + 7) * 2112 + 1056 + off)
                c7 = tl.load(LSCR + pl_base + 7 * 1024 + off)
                dc0 = tl.dot(d0, c0)
                dc1 = tl.dot(d1, c1)
                dc2 = tl.dot(d2, c2)
                dc3 = tl.dot(d3, c3)
                dc4 = tl.dot(d4, c4)
                dc5 = tl.dot(d5, c5)
                dc6 = tl.dot(d6, c6)
                dc7 = tl.dot(d7, c7)
                pl_base = pslot * (BT * BT)
                tl.store(LSCR + pl_base + 0 * (BT * BT) + off, dc0)
                tl.store(LSCR + pl_base + 1 * (BT * BT) + off, dc1)
                tl.store(LSCR + pl_base + 2 * (BT * BT) + off, dc2)
                tl.store(LSCR + pl_base + 3 * (BT * BT) + off, dc3)
                tl.store(LSCR + pl_base + 4 * (BT * BT) + off, dc4)
                tl.store(LSCR + pl_base + 5 * (BT * BT) + off, dc5)
                tl.store(LSCR + pl_base + 6 * (BT * BT) + off, dc6)
                tl.store(LSCR + pl_base + 7 * (BT * BT) + off, dc7)
                a0 = tl.load(DIAG + (pslot + 0) * 2112 + off)
                x0 = tl.load(LSCR + pl_base + 0 * (BT * BT) + off)
                a1 = tl.load(DIAG + (pslot + 1) * 2112 + off)
                x1 = tl.load(LSCR + pl_base + 1 * (BT * BT) + off)
                a2 = tl.load(DIAG + (pslot + 2) * 2112 + off)
                x2 = tl.load(LSCR + pl_base + 2 * (BT * BT) + off)
                a3 = tl.load(DIAG + (pslot + 3) * 2112 + off)
                x3 = tl.load(LSCR + pl_base + 3 * (BT * BT) + off)
                a4 = tl.load(DIAG + (pslot + 4) * 2112 + off)
                x4 = tl.load(LSCR + pl_base + 4 * (BT * BT) + off)
                a5 = tl.load(DIAG + (pslot + 5) * 2112 + off)
                x5 = tl.load(LSCR + pl_base + 5 * (BT * BT) + off)
                a6 = tl.load(DIAG + (pslot + 6) * 2112 + off)
                x6 = tl.load(LSCR + pl_base + 6 * (BT * BT) + off)
                a7 = tl.load(DIAG + (pslot + 7) * 2112 + off)
                x7 = tl.load(LSCR + pl_base + 7 * (BT * BT) + off)
                o0 = tl.dot(x0, a0)
                o1 = tl.dot(x1, a1)
                o2 = tl.dot(x2, a2)
                o3 = tl.dot(x3, a3)
                o4 = tl.dot(x4, a4)
                o5 = tl.dot(x5, a5)
                o6 = tl.dot(x6, a6)
                o7 = tl.dot(x7, a7)
                tl.store(OUT + (pfirst + 0) * (BT * BT) + cb, o0.to(OUT.dtype.element_ty))
                tl.store(OUT + (pfirst + 1) * (BT * BT) + cb, o1.to(OUT.dtype.element_ty))
                tl.store(OUT + (pfirst + 2) * (BT * BT) + cb, o2.to(OUT.dtype.element_ty))
                tl.store(OUT + (pfirst + 3) * (BT * BT) + cb, o3.to(OUT.dtype.element_ty))
                tl.store(OUT + (pfirst + 4) * (BT * BT) + cb, o4.to(OUT.dtype.element_ty))
                tl.store(OUT + (pfirst + 5) * (BT * BT) + cb, o5.to(OUT.dtype.element_ty))
                tl.store(OUT + (pfirst + 6) * (BT * BT) + cb, o6.to(OUT.dtype.element_ty))
                tl.store(OUT + (pfirst + 7) * (BT * BT) + cb, o7.to(OUT.dtype.element_ty))
                sync_block_set("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)


# Explicit, hybrid, and low-parallelism mixed-core scan kernels.
@triton.jit
def _decay_denom(e):
    # Bit-exact maxnumf(e, 1e-30): 0x0DA24260 is float32(1e-30). Positive finite
    # FP32 encodings order as signed int32; clear NaN payloads to 0 so signed
    # max maps NaN and all non-positive values to the floor.
    bits = e.to(tl.int32, bitcast=True)
    nan = (0x7F800000 - (bits & 0x7FFFFFFF)) >> 31
    return tl.maximum(bits & ~nan, 0x0DA24260).to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=["T"])
def _fused_scan_safe_explicit_dual_lowpar_kernel(
    q, k, v, E1, G1, SF, B1, BE1, W1, INVERSE, A_IN,
    o, ht, Wh, Wf, scale,
    T,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, BV: tl.constexpr, NT: tl.constexpr,
    REP: tl.constexpr, FACTOR_T: tl.constexpr,
    SQB: tl.constexpr, SQT: tl.constexpr, SQH: tl.constexpr, SQK: tl.constexpr,
    SKB: tl.constexpr, SKT: tl.constexpr, SKH: tl.constexpr, SKK: tl.constexpr,
    SVB: tl.constexpr, SVT: tl.constexpr, SVH: tl.constexpr, SVV: tl.constexpr,
    WRITE_A: tl.constexpr = True,
):
    tl.static_assert(BT == 64 and K == 2 * BT and BV == K)
    i_blk = tl.program_id(1)
    i_bh0 = i_blk * 2
    i_bh1 = i_bh0 + 1
    i_b0, i_h0 = i_bh0 // H, i_bh0 % H
    i_b1, i_h1 = i_bh1 // H, i_bh1 % H
    i_hg0 = i_h0 // REP
    i_hg1 = i_h1 // REP
    r = tl.arange(0, BT)
    causal = r[:, None] >= r[None, :]
    # Slot-major mailbox layout: each logical slot's CTA planes are contiguous
    # (offset = base_s + i_blk * slot_elems). v161 aliases r1 and vn0/vn1
    # alias kh0/kh1. A0/A1 follow the original 73728-word per-pair region
    # so writes to A never overlap a different lane's r0 stores.
    n_pairs = tl.num_programs(1)

    o_hd0 = i_blk * (K * BV)
    o_hd1 = n_pairs * (K * BV) + i_blk * (K * BV)
    o_r0 = n_pairs * (2 * K * BV) + i_blk * (BT * K)
    o_r1 = n_pairs * (2 * K * BV + BT * K) + i_blk * (BT * K)
    o_v161 = o_r1
    o_v160 = n_pairs * (2 * K * BV + 2 * BT * K) + i_blk * (BT * K)
    o_vs0 = n_pairs * (2 * K * BV + 3 * BT * K) + i_blk * (BT * K)
    o_vs1 = n_pairs * (2 * K * BV + 4 * BT * K) + i_blk * (BT * K)

    o_kh0 = i_blk * (BT * BV)
    o_kh1 = n_pairs * (BT * BV) + i_blk * (BT * BV)
    o_vn0 = o_kh0
    o_vn1 = o_kh1
    o_qh0 = n_pairs * (2 * BT * BV) + i_blk * (BT * BV)
    o_qh1 = n_pairs * (3 * BT * BV) + i_blk * (BT * BV)
    o_oa0 = n_pairs * (4 * BT * BV) + i_blk * (BT * BV)
    o_oa1 = n_pairs * (5 * BT * BV) + i_blk * (BT * BV)
    o_up0 = n_pairs * (6 * BT * BV) + i_blk * (K * BV)
    o_up1 = n_pairs * (6 * BT * BV + K * BV) + i_blk * (K * BV)
    # WRITE_A=False stores each head's raw FP32 q@k^T tile in the first
    # 64x64 half of the previous-output oa0/oa1 slot, then Vector masks/casts
    # it into two dedicated 64x64 A slots and publishes both
    # tiles together on token 15 before the cube OA dots. The raw-score FIX
    # stores are gated by the existing token 2 (vector r0 ready), which is
    # ordered after the previous chunk's output oa loads, so no separate
    # output-slot ack token is needed. up0/up1 stay exclusive to the recurrence
    # state update and its vs inputs are released by tokens 4/11 without A.

    b_h0 = tl.zeros([K, BV], tl.float32)
    b_h1 = tl.zeros([K, BV], tl.float32)

    a_base = n_pairs * 73728 + i_blk * 2 * BT * BT
    with tle.scope(core_mode="vector"):
        p_hd0 = tl.make_block_ptr(Wh + o_hd0, (K, BV), (BV, 1), (0, 0), (K, BV), (1, 0))
        p_hd1 = tl.make_block_ptr(Wh + o_hd1, (K, BV), (BV, 1), (0, 0), (K, BV), (1, 0))
        # Prime the compiler-inserted vector->cube workspace sync tokens
        # (events 0 and 1) before the cube prologue waits consume them.
        sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_set("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        # Publish the initial zero state for the first chunk; later states are
        # published as soon as the recurrence update is ready, ahead of output.
        tl.store(p_hd0, b_h0.to(tl.float16))
        tl.store(p_hd1, b_h1.to(tl.float16))
        sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_set("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        for i_t in tl.range(0, NT, loop_unroll_factor=1):
            e_base0 = (i_b0 * H + i_h0) * FACTOR_T + i_t * BT
            e_base1 = (i_b1 * H + i_h1) * FACTOR_T + i_t * BT
            p_v0 = tl.make_block_ptr(v + i_b0 * SVB + i_h0 * SVH, (T, V), (SVT, SVV),
                                     (i_t * BT, 0), (BT, BV), (1, 0))
            p_v1 = tl.make_block_ptr(v + i_b1 * SVB + i_h1 * SVH, (T, V), (SVT, SVV),
                                     (i_t * BT, 0), (BT, BV), (1, 0))

            # Load both values before the small factor vectors to avoid
            # conflicting MTE2 writes when the compiler recycles UB slots.
            b_v0 = tl.load(p_v0)
            b_v1 = tl.load(p_v1)
            b_beta0 = tl.load(B1 + e_base0 + r).to(tl.float32)
            b_be0 = tl.load(BE1 + e_base0 + r).to(tl.float32)
            b_w0 = tl.load(W1 + e_base0 + r).to(tl.float32)
            b_beta1 = tl.load(B1 + e_base1 + r).to(tl.float32)
            b_be1 = tl.load(BE1 + e_base1 + r).to(tl.float32)
            b_w1 = tl.load(W1 + e_base1 + r).to(tl.float32)
            # Head 0 and head 1 are independent; their six-stage dependency
            # chains are interleaved with separate event tokens so the cube
            # and vector cores work on opposite heads at each stage.
            sync_block_wait("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            # head 0: r = v*beta - (k@h)*be
            p_kh0 = tl.make_block_ptr(Wf + o_kh0, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
            b_kh0 = tl.load(p_kh0)
            p_r0 = tl.make_block_ptr(Wh + o_r0, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0))
            tl.store(p_r0, (b_v0.to(tl.float32) * b_beta0[:, None] - b_kh0 * b_be0[:, None]).to(tl.float16))
            sync_block_set("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

            sync_block_wait("cube", "vector", 8, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            # head 1
            p_kh1 = tl.make_block_ptr(Wf + o_kh1, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
            b_kh1 = tl.load(p_kh1)
            p_r1 = tl.make_block_ptr(Wh + o_r1, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0))
            tl.store(p_r1, (b_v1.to(tl.float32) * b_beta1[:, None] - b_kh1 * b_be1[:, None]).to(tl.float16))
            sync_block_set("vector", "cube", 9, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

            sync_block_wait("cube", "vector", 3, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            # head 0: v16 and vs
            p_vn0 = tl.make_block_ptr(Wf + o_vn0, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
            b_vn0 = tl.load(p_vn0)
            p_v160 = tl.make_block_ptr(Wh + o_v160, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0))
            tl.store(p_v160, b_vn0.to(tl.float16))
            p_vs0 = tl.make_block_ptr(Wh + o_vs0, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0))
            tl.store(p_vs0, (b_vn0 * b_w0[:, None]).to(tl.float16))
            sync_block_set("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

            # QH is ready at event 3 for both heads. The state update is
            # published separately from OA so next chunk KH overlaps output.
            b_last0 = tl.load(E1 + e_base0 + (BT - 1)).to(tl.float32)
            b_e0 = tl.load(E1 + e_base0 + r).to(tl.float32)
            p_qh0 = tl.make_block_ptr(Wf + o_qh0, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
            b_qh0 = tl.load(p_qh0)
            b_o0p = b_qh0 * b_e0[:, None]
            b_last1 = tl.load(E1 + e_base1 + (BT - 1)).to(tl.float32)
            b_e1 = tl.load(E1 + e_base1 + r).to(tl.float32)
            p_qh1 = tl.make_block_ptr(Wf + o_qh1, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
            b_qh1 = tl.load(p_qh1)
            b_o1p = b_qh1 * b_e1[:, None]

            sync_block_wait("cube", "vector", 10, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            # head 1
            p_vn1 = tl.make_block_ptr(Wf + o_vn1, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
            b_vn1 = tl.load(p_vn1)
            p_v161 = tl.make_block_ptr(Wh + o_v161, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0))
            tl.store(p_v161, b_vn1.to(tl.float16))
            p_vs1 = tl.make_block_ptr(Wh + o_vs1, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0))
            tl.store(p_vs1, (b_vn1 * b_w1[:, None]).to(tl.float16))
            sync_block_set("vector", "cube", 11, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            if not WRITE_A:
                # Mask/cast the raw FP32 q@k^T exactly as safe KKT into the
                # two dedicated slots; both vs handoffs have
                # already released the cube recurrence, so token 15 gates
                # both cube OA dots once both halves are stored.
                p_vsc0 = tl.make_block_ptr(Wf + o_oa0, (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0))
                b_vsc0 = tl.load(p_vsc0)
                # Hoist the reciprocal to a length-BT vector: the causal
                # ratio e_i / max(e_j, 1e-30) is algebraically identical to
                # e_i * (1 / max(e_j, 1e-30)) and removes a 64x64 vector
                # divide from the serial scan. FP32 rounding can differ.
                denom1 = _decay_denom(b_e1)[None, :]
                denom0 = _decay_denom(b_e0)
                b_ratio0 = b_e0[:, None] * (1.0 / denom0)[None, :]
                b_aw0 = tl.where(causal, b_vsc0 * b_ratio0, 0.0).to(tl.float16)
                p_aw0 = tl.make_block_ptr(Wh + a_base, (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0))
                tl.store(p_aw0, b_aw0)
                p_vsc1 = tl.make_block_ptr(Wf + o_oa1, (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0))
                b_vsc1 = tl.load(p_vsc1)
                b_ratio1 = b_e1[:, None] / denom1
                b_aw1 = tl.where(causal, b_vsc1 * b_ratio1, 0.0).to(tl.float16)
                p_aw1 = tl.make_block_ptr(Wh + a_base + BT * BT, (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0))
                tl.store(p_aw1, b_aw1)
                sync_block_set("vector", "cube", 15, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

            sync_block_wait("cube", "vector", 5, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            p_up0 = tl.make_block_ptr(Wf + o_up0, (K, BV), (BV, 1), (0, 0), (K, BV), (1, 0))
            b_up0 = tl.load(p_up0)
            b_h0 = b_h0 * b_last0 + b_up0
            tl.store(p_hd0, b_h0.to(tl.float16))
            sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

            sync_block_wait("cube", "vector", 12, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            p_up1 = tl.make_block_ptr(Wf + o_up1, (K, BV), (BV, 1), (0, 0), (K, BV), (1, 0))
            b_up1 = tl.load(p_up1)
            b_h1 = b_h1 * b_last1 + b_up1
            tl.store(p_hd1, b_h1.to(tl.float16))
            sync_block_set("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

            sync_block_wait("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            p_oa0 = tl.make_block_ptr(Wf + o_oa0, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
            b_oa0 = tl.load(p_oa0)
            p_o0 = tl.make_block_ptr(o + i_b0 * (T * H * V) + i_h0 * V, (T, V), (H * V, 1),
                                     (i_t * BT, 0), (BT, BV), (1, 0))
            tl.store(p_o0, ((b_o0p + b_oa0) * scale).to(tl.float16))

            sync_block_wait("cube", "vector", 13, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            p_oa1 = tl.make_block_ptr(Wf + o_oa1, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
            b_oa1 = tl.load(p_oa1)
            p_o1 = tl.make_block_ptr(o + i_b1 * (T * H * V) + i_h1 * V, (T, V), (H * V, 1),
                                     (i_t * BT, 0), (BT, BV), (1, 0))
            tl.store(p_o1, ((b_o1p + b_oa1) * scale).to(tl.float16))
        p_ht0 = tl.make_block_ptr(ht + i_bh0 * K * V, (K, V), (V, 1), (0, 0), (K, BV), (1, 0))
        p_ht1 = tl.make_block_ptr(ht + i_bh1 * K * V, (K, V), (V, 1), (0, 0), (K, BV), (1, 0))
        tl.store(p_ht0, b_h0)
        tl.store(p_ht1, b_h1)

    a_base0 = ((i_b0 * NT) * H + i_h0) * (BT * BT)
    a_base1 = ((i_b1 * NT) * H + i_h1) * (BT * BT)
    with tle.scope(core_mode="cube"):
        for i_t in tl.range(0, NT, loop_unroll_factor=1):
            t0 = i_t * BT
            # Only immutable inputs may be read ahead of the state-ready event.
            p_k0 = tl.make_block_ptr(k + i_b0 * SKB + i_hg0 * SKH, (T, K), (SKT, SKK),
                                     (t0, 0), (BT, K), (1, 0))
            b_k0 = tl.load(p_k0)
            p_k1 = tl.make_block_ptr(k + i_b1 * SKB + i_hg1 * SKH, (T, K), (SKT, SKK),
                                     (t0, 0), (BT, K), (1, 0))
            b_k1 = tl.load(p_k1)
            sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            p_hd0 = tl.make_block_ptr(Wh + o_hd0, (K, BV), (BV, 1), (0, 0), (K, BV), (1, 0))
            b_hd0 = tl.load(p_hd0)
            if not WRITE_A:
                # Immutable query tiles queue behind the state load so they
                # arrive while KH0 is in flight instead of stalling QH0.
                p_q0 = tl.make_block_ptr(q + i_b0 * SQB + i_hg0 * SQH, (T, K), (SQT, SQK),
                                         (t0, 0), (BT, K), (1, 0))
                b_q0 = tl.load(p_q0)
                p_q1 = tl.make_block_ptr(q + i_b1 * SQB + i_hg1 * SQH, (T, K), (SQT, SQK),
                                         (t0, 0), (BT, K), (1, 0))
                b_q1 = tl.load(p_q1)
            p_kh0 = tl.make_block_ptr(Wf + o_kh0, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
            tl.store(p_kh0, tl.dot(b_k0, b_hd0))
            sync_block_set("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            if not WRITE_A:
                p_qh0 = tl.make_block_ptr(Wf + o_qh0, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
                tl.store(p_qh0, tl.dot(b_q0, b_hd0))

            sync_block_wait("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            p_hd1 = tl.make_block_ptr(Wh + o_hd1, (K, BV), (BV, 1), (0, 0), (K, BV), (1, 0))
            b_hd1 = tl.load(p_hd1)
            p_kh1 = tl.make_block_ptr(Wf + o_kh1, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
            tl.store(p_kh1, tl.dot(b_k1, b_hd1))
            sync_block_set("cube", "vector", 8, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

            # Overlap QH and inverse reads with residual production on Vector.
            if WRITE_A:
                p_q0 = tl.make_block_ptr(q + i_b0 * SQB + i_hg0 * SQH, (T, K), (SQT, SQK),
                                         (t0, 0), (BT, K), (1, 0))
                b_q0 = tl.load(p_q0)
                p_q1 = tl.make_block_ptr(q + i_b1 * SQB + i_hg1 * SQH, (T, K), (SQT, SQK),
                                         (t0, 0), (BT, K), (1, 0))
                b_q1 = tl.load(p_q1)
                p_qh0 = tl.make_block_ptr(Wf + o_qh0, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
                tl.store(p_qh0, tl.dot(b_q0, b_hd0))
            p_qh1 = tl.make_block_ptr(Wf + o_qh1, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
            tl.store(p_qh1, tl.dot(b_q1, b_hd1))
            if not WRITE_A:
                # Raw FP32 score dots overlap the r handoff as before, but
                # their stores reuse oa0/oa1 only after token 2. Vector sets
                # token 2 after producing r0 of this chunk, which is strictly
                # after consuming the previous chunk's oa0/oa1 output tiles;
                # token 15 carries both A halves instead of separate A0/A1
                # readiness tokens, so no extra oa ack token is required.
                b_sc0 = tl.dot(b_q0, tl.trans(b_k0))
                b_sc1 = tl.dot(b_q1, tl.trans(b_k1))
            p_i0 = tl.make_block_ptr(INVERSE + ((i_b0 * NT) * H + i_h0) * (BT * BT), (NT * H * BT, BT),
                                     (BT, 1), (i_t * H * BT, 0), (BT, BT), (1, 0))
            b_ai0 = tl.load(p_i0)
            p_i1 = tl.make_block_ptr(INVERSE + ((i_b1 * NT) * H + i_h1) * (BT * BT), (NT * H * BT, BT),
                                     (BT, 1), (i_t * H * BT, 0), (BT, BT), (1, 0))
            b_ai1 = tl.load(p_i1)
            sync_block_wait("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            if not WRITE_A:
                p_sc0 = tl.make_block_ptr(Wf + o_oa0, (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0))
                tl.store(p_sc0, b_sc0)
                p_sc1 = tl.make_block_ptr(Wf + o_oa1, (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0))
                tl.store(p_sc1, b_sc1)
            p_r0 = tl.make_block_ptr(Wh + o_r0, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0))
            b_r0 = tl.load(p_r0)
            p_vn0 = tl.make_block_ptr(Wf + o_vn0, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
            tl.store(p_vn0, tl.dot(b_ai0, b_r0))
            sync_block_set("cube", "vector", 3, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

            sync_block_wait("vector", "cube", 9, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            p_r1 = tl.make_block_ptr(Wh + o_r1, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0))
            b_r1 = tl.load(p_r1)
            p_vn1 = tl.make_block_ptr(Wf + o_vn1, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
            tl.store(p_vn1, tl.dot(b_ai1, b_r1))
            sync_block_set("cube", "vector", 10, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

            if WRITE_A:
                b_a0 = tl.load(A_IN + a_base0 + i_t * (H * BT * BT)
                               + r[:, None] * BT + r[None, :])
                b_a1 = tl.load(A_IN + a_base1 + i_t * (H * BT * BT)
                               + r[:, None] * BT + r[None, :])
            sync_block_wait("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            # Publish the FP32 state updates first; OA follows independently.
            p_vs0 = tl.make_block_ptr(Wh + o_vs0, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0))
            b_vs0 = tl.load(p_vs0)
            if not WRITE_A:
                # v160 was published before token 4; load it in the token-5
                # wait shadow instead of the post-token-15 output tail.
                p_v160 = tl.make_block_ptr(Wh + o_v160, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0))
                b_v160 = tl.load(p_v160)
            p_up0 = tl.make_block_ptr(Wf + o_up0, (K, BV), (BV, 1), (0, 0), (K, BV), (1, 0))
            tl.store(p_up0, tl.dot(tl.trans(b_k0), b_vs0))
            sync_block_set("cube", "vector", 5, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

            sync_block_wait("vector", "cube", 11, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            p_vs1 = tl.make_block_ptr(Wh + o_vs1, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0))
            b_vs1 = tl.load(p_vs1)
            if not WRITE_A:
                # Same prefetch for head 1's v161 in the token-12 wait shadow.
                p_v161 = tl.make_block_ptr(Wh + o_v161, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0))
                b_v161 = tl.load(p_v161)
            p_up1 = tl.make_block_ptr(Wf + o_up1, (K, BV), (BV, 1), (0, 0), (K, BV), (1, 0))
            tl.store(p_up1, tl.dot(tl.trans(b_k1), b_vs1))
            sync_block_set("cube", "vector", 12, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

            if not WRITE_A:
                sync_block_wait("vector", "cube", 15, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                p_a0 = tl.make_block_ptr(Wh + a_base, (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0))
                b_a0 = tl.load(p_a0)
                p_oa0 = tl.make_block_ptr(Wf + o_oa0, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
                tl.store(p_oa0, tl.dot(b_a0, b_v160))
                sync_block_set("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

                p_a1 = tl.make_block_ptr(Wh + a_base + BT * BT, (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0))
                b_a1 = tl.load(p_a1)
                p_oa1 = tl.make_block_ptr(Wf + o_oa1, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
                tl.store(p_oa1, tl.dot(b_a1, b_v161))
                sync_block_set("cube", "vector", 13, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            else:
                p_v160 = tl.make_block_ptr(Wh + o_v160, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0))
                b_v160 = tl.load(p_v160)
                p_oa0 = tl.make_block_ptr(Wf + o_oa0, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
                tl.store(p_oa0, tl.dot(b_a0, b_v160))
                sync_block_set("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

                p_v161 = tl.make_block_ptr(Wh + o_v161, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0))
                b_v161 = tl.load(p_v161)
                p_oa1 = tl.make_block_ptr(Wf + o_oa1, (BT, BV), (BV, 1), (0, 0), (BT, BV), (1, 0))
                tl.store(p_oa1, tl.dot(b_a1, b_v161))
                sync_block_set("cube", "vector", 13, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
        # Drain the vector epilogue workspace sync tokens, including the
        # extra initial-state tokens used to start the first chunk pipeline.
        sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_wait("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_wait("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

__all__ = ["fused_scan_safe_ascend"]
