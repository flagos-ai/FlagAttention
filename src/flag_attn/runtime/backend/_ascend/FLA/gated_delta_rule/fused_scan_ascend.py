# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused prep and scan for fixed-length BT=64 GDN (Ascend).

The kernel fuses affine prep and state/output updates into a single kernel
per ``(b, h, V-tile)``: per chunk it recomputes ``w/u/a`` from the stitched
inverse and folded ``ke/kr`` / source ``q/v`` factors, updates the fp32 state
in registers, and writes ``o``, the requested ``a_out``, and the final state.
No ``qe2/au/cu/mw`` tensors are allocated.

The chunk-major route keeps every internal scratch buffer in contiguous
``[B,H,...]`` order (``[B,H,T,K]`` for ke/kr and ``[B,H,NT,...]`` for
KKT/diag/inverse) so that all chunk tiles read/written by the fold, KKT, Raw
inverse, stitch and scan kernels are sequential in memory.
"""

from __future__ import annotations

from collections import deque

import torch
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

try:
    from triton.experimental import tle
    from triton.experimental.tle.language.dsa.ascend import (
        PIPE,
        sync_block_set,
        sync_block_wait,
    )
except ImportError:
    tle = PIPE = sync_block_set = sync_block_wait = None

from .fast_launch import fast_launch
from .kernel_opt_ascend import (
    _WAVE_DIAG_FLOATS,
    _fold_headfirst_stride_trim_aligned_slice_kernel,
    _inverse_waves,
    _pick_dual_blocks,
    _pick_pow2_batch,
    _stitch_lo,
)
from .raw_inverse_dual import launch_inverse64_rawdiag_dual


@triton.jit(do_not_specialize=["T"])
def _kkt_blocks_chunk_aligned_kernel(
    KE, KR, L_FULL, T,
    K: tl.constexpr, NT: tl.constexpr, BT: tl.constexpr,
    BATCH: tl.constexpr,
):
    """Chunk-major KKT: contiguous [BT,K] ke and row-major kr chunks."""
    i_bh, i_g = tl.program_id(0), tl.program_id(1)
    r = tl.arange(0, BT)
    c = tl.arange(0, BT)
    kk = tl.arange(0, K)
    off_ke = r[:, None] * K + kk[None, :]
    off_kr = kk[:, None] + c[None, :] * K
    off_out = r[:, None] * BT + c[None, :]

    i_t0 = i_g * BATCH
    ke_base0 = i_bh * T * K + i_t0 * (BT * K)
    out_base0 = (i_bh * NT + i_t0) * (BT * BT)
    kb = ke_base0
    b_ke = tl.load(KE + kb + off_ke)
    b_kr = tl.load(KR + kb + off_kr)
    for j in tl.static_range(0, BATCH):
        if j + 1 < BATCH:
            kb_n = kb + BT * K
            b_ke_n = tl.load(KE + kb_n + off_ke)
            b_kr_n = tl.load(KR + kb_n + off_kr)
        # Store straight from Cube. Inverse masks the two diagonal blocks;
        # stitch reads only the strictly lower (bottom-left) quadrant.
        b_l = tl.dot(b_ke, b_kr)
        tl.store(L_FULL + out_base0 + j * (BT * BT) + off_out, b_l)
        if j + 1 < BATCH:
            kb = kb_n
            b_ke = b_ke_n
            b_kr = b_kr_n


@triton.jit(do_not_specialize=["T", "BH0"])
def _kkt_blocks_chunk_aligned_slice_kernel(
    KE, KR, L_FULL, T,
    K: tl.constexpr, NT: tl.constexpr, BT: tl.constexpr,
    BATCH: tl.constexpr, BH0,
):
    """Chunk-major KKT: contiguous [BT,K] ke and row-major kr chunks."""
    i_bh, i_g = tl.program_id(0) + BH0, tl.program_id(1)
    r = tl.arange(0, BT)
    c = tl.arange(0, BT)
    kk = tl.arange(0, K)
    off_ke = r[:, None] * K + kk[None, :]
    off_kr = kk[:, None] + c[None, :] * K
    off_out = r[:, None] * BT + c[None, :]

    i_t0 = i_g * BATCH
    ke_base0 = i_bh * T * K + i_t0 * (BT * K)
    out_base0 = (i_bh * NT + i_t0) * (BT * BT)
    kb = ke_base0
    b_ke = tl.load(KE + kb + off_ke)
    b_kr = tl.load(KR + kb + off_kr)
    for j in tl.static_range(0, BATCH):
        if j + 1 < BATCH:
            kb_n = kb + BT * K
            b_ke_n = tl.load(KE + kb_n + off_ke)
            b_kr_n = tl.load(KR + kb_n + off_kr)
        # Store straight from Cube. Inverse masks the two diagonal blocks;
        # stitch reads only the strictly lower (bottom-left) quadrant.
        b_l = tl.dot(b_ke, b_kr)
        tl.store(L_FULL + out_base0 + j * (BT * BT) + off_out, b_l)
        if j + 1 < BATCH:
            kb = kb_n
            b_ke = b_ke_n
            b_kr = b_kr_n


@triton.jit(do_not_specialize=["T"])
def _fold_kkt_resident_kernel(
    k, r1, be1, ke, kr, L_full, T,
    H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    NT: tl.constexpr, BT: tl.constexpr, FACTOR_T: tl.constexpr,
    SKB: tl.constexpr, SKT: tl.constexpr, SKH: tl.constexpr, SKK: tl.constexpr,
    BATCH: tl.constexpr, SLICE_BH: tl.constexpr, SLICES: tl.constexpr,
):
    """Resident per-slice Fold -> KKT pipeline in one MIX launch.

    Each program owns one local head and chunk group.  The vector scope folds
    slice 0, then overlaps fold(slice s) with KKT(slice s-1) using a
    one-slice-ahead token handshake; the cube scope waits for fold(slice s)
    before reading its ke/kr.  Slices touch disjoint head ranges, so the only
    dependencies are the two explicit cross-core tokens.
    """
    with tle.scope(core_mode="vector"):
        _fold_headfirst_stride_trim_aligned_slice_kernel(
            k, r1, be1, ke, kr, T, H, Hg, K, V, BT, FACTOR_T,
            SKB, SKT, SKH, SKK, 0, BATCH, True, False, True,
        )
        sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        for s in tl.range(1, SLICES, loop_unroll_factor=1):
            _fold_headfirst_stride_trim_aligned_slice_kernel(
                k, r1, be1, ke, kr, T, H, Hg, K, V, BT, FACTOR_T,
                SKB, SKT, SKH, SKK, s * SLICE_BH, BATCH, True, False, True,
            )
            sync_block_wait("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_wait("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
    with tle.scope(core_mode="cube"):
        for s in tl.range(0, SLICES, loop_unroll_factor=1):
            sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            _kkt_blocks_chunk_aligned_slice_kernel(
                ke, kr, L_full, T, K, NT, BT, BATCH, s * SLICE_BH,
            )
            sync_block_set("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)


@triton.jit
def _stitch_chunk_aligned_kernel(
    L_FULL, DIAG, INVERSE,
    NT: tl.constexpr, BATCH: tl.constexpr,
    WRITE_TOP: tl.constexpr = True,
    NEG_CB: tl.constexpr = False,
    WRITE_ZERO: tl.constexpr = True,
):
    """Chunk-major stitch for BATCH adjacent tiles of one (b, h) head."""
    i_g, i_bh = tl.program_id(0), tl.program_id(1)
    r = tl.arange(0, 32)
    c = tl.arange(0, 32)
    off32 = r[:, None] * 32 + c[None, :]
    off_cb = (r[:, None] + 32) * 64 + c[None, :]
    off_shift_same = r[:, None] * 64 + c[None, :]
    odt = INVERSE.dtype.element_ty
    zeros = tl.full((32, 32), 0.0, odt)

    tile0 = i_bh * NT + i_g * BATCH
    diag_base0 = tile0 * 2112
    mat_base0 = tile0 * 4096
    db = diag_base0
    mb = mat_base0
    a = tl.load(DIAG + db + off32)
    d = tl.load(DIAG + db + 1056 + off32)
    cb = tl.load(L_FULL + mb + off_cb)
    for j in tl.static_range(0, BATCH):
        if j + 1 < BATCH:
            db_n = db + 2112
            mb_n = mb + 4096
            a_n = tl.load(DIAG + db_n + off32)
            d_n = tl.load(DIAG + db_n + 1056 + off32)
            cb_n = tl.load(L_FULL + mb_n + off_cb)
        if NEG_CB:
            lo = tl.dot(tl.dot(d, cb), a)
        else:
            lo = _stitch_lo(L_FULL + mb, off32, d, cb, a)
        out_b = INVERSE + mb
        if WRITE_TOP:
            tl.store(out_b + off_shift_same, a.to(odt))
        tl.store(out_b + 32 * 64 + off_shift_same, lo.to(odt))
        if WRITE_ZERO:
            tl.store(out_b + 32 + off_shift_same, zeros)
        if WRITE_TOP:
            tl.store(out_b + 32 * 64 + 32 + off_shift_same, d.to(odt))
        if j + 1 < BATCH:
            db = db_n
            mb = mb_n
            a = a_n
            d = d_n
            cb = cb_n


@triton.jit
def _scan_tile(ptr, M: tl.constexpr, N: tl.constexpr):
    return tl.make_block_ptr(ptr, (M, N), (N, 1), (0, 0), (M, N), (1, 0))


@triton.jit(do_not_specialize=["T"])
def _fused_scan_mailbox_kernel(
    q, k, v, E1, B1, BE1, W1, kr, INVERSE, A, o, h0, ht, Wh, Wf, scale, T,
    H: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, NT: tl.constexpr,
    REP: tl.constexpr, FACTOR_T: tl.constexpr,
    SQB: tl.constexpr, SQT: tl.constexpr, SQH: tl.constexpr, SQK: tl.constexpr,
    SKB: tl.constexpr, SKT: tl.constexpr, SKH: tl.constexpr, SKK: tl.constexpr,
    SVB: tl.constexpr, SVT: tl.constexpr, SVH: tl.constexpr, SVV: tl.constexpr,
    HEADS: tl.constexpr, BLOCKS: tl.constexpr,
    STRIDE_H: tl.constexpr, STRIDE_F: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr, STORE_FINAL_STATE: tl.constexpr,
    SAFE: tl.constexpr, WRITE_A: tl.constexpr,
):
    """One scan per head. Only the rounded operands and FP32 dot results cross cores."""
    pid = tl.program_id(0)
    r = tl.arange(0, BT)
    hv = Wh + pid * STRIDE_H
    fv = Wf + pid * STRIDE_F
    dt: tl.constexpr = Wh.dtype.element_ty
    # V -> C: state, residual, rounded vnew, then either weighted vnew
    # (safe) or folded q and masked attention (raw).
    hd = _scan_tile(hv, K, K)
    residual = _scan_tile(hv + K * K, BT, K)
    vn = _scan_tile(hv + K * K + BT * K, BT, K)
    aux = _scan_tile(hv + K * K + 2 * BT * K, BT, K)
    # C -> V: kh, unrounded vnew, qh, attention output, update, raw score.
    kh = _scan_tile(fv, BT, K)
    vnew = _scan_tile(fv + BT * K, BT, K)
    qh = _scan_tile(fv + 2 * BT * K, BT, K)
    oa = _scan_tile(fv + 3 * BT * K, BT, K)
    upd = _scan_tile(fv + 4 * BT * K, K, K)
    if not SAFE:
        masked = _scan_tile(hv + K * K + 3 * BT * K, BT, BT)
        score = _scan_tile(fv + 4 * BT * K + K * K, BT, BT)

    with tle.scope(core_mode="vector"):
        for bh in tl.range(pid, HEADS, BLOCKS, loop_unroll_factor=1):
            b, h = bh // H, bh % H
            state = tl.zeros((K, K), tl.float32)
            if USE_INITIAL_STATE:
                state += tl.load(_scan_tile(h0 + bh * K * K, K, K)).to(tl.float32)
            for i in tl.range(0, NT, loop_unroll_factor=1):
                t = i * BT
                fr = bh * FACTOR_T + t
                # Event 0 also releases the previous chunk's result slots.
                tl.store(hd, state.to(dt))
                sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                e = tl.load(E1 + fr + r).to(tl.float32)
                beta = tl.load(B1 + fr + r).to(tl.float32)
                last = tl.load(E1 + fr + (BT - 1)).to(tl.float32)
                if SAFE:
                    be = tl.load(BE1 + fr + r).to(tl.float32)
                    w = tl.load(W1 + fr + r).to(tl.float32)
                else:
                    pq = tl.make_block_ptr(q + b * SQB + (h // REP) * SQH, (T, K),
                                           (SQT, SQK), (t, 0), (BT, K), (1, 0))
                    tl.store(aux, (tl.load(pq).to(tl.float32) * e[:, None]).to(dt))
                pv = tl.make_block_ptr(v + b * SVB + h * SVH, (T, K), (SVT, SVV),
                                       (t, 0), (BT, K), (1, 0))
                vb = tl.load(pv).to(tl.float32) * beta[:, None]
                sync_block_wait("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                b_kh = tl.load(kh)
                if SAFE:
                    b_kh = b_kh * be[:, None]
                tl.store(residual, (vb - b_kh).to(dt))
                sync_block_set("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

                sync_block_wait("cube", "vector", 3, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                b_vnew = tl.load(vnew)
                tl.store(vn, b_vnew.to(dt))
                if SAFE:
                    tl.store(aux, (b_vnew * w[:, None]).to(dt))
                else:
                    b_a = tl.where(r[:, None] >= r[None, :], tl.load(score), 0.0).to(dt)
                    tl.store(masked, b_a)
                    if WRITE_A:
                        pa = tl.make_block_ptr(A + (b * T * H + h) * BT, (T, BT),
                                               (H * BT, 1), (t, 0), (BT, BT), (1, 0))
                        tl.store(pa, b_a)
                sync_block_set("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

                sync_block_wait("cube", "vector", 5, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                po = tl.make_block_ptr(o + (b * T * H + h) * K, (T, K),
                                       (H * K, 1), (t, 0), (BT, K), (1, 0))
                if SAFE:
                    b_qh = tl.load(qh) * e[:, None]
                    tl.store(po, ((b_qh + tl.load(oa)) * scale).to(o.dtype.element_ty))
                else:
                    tl.store(po, (tl.load(oa) * scale).to(o.dtype.element_ty))
                if SAFE:
                    state = state * last + tl.load(upd)
                else:
                    state = (state + tl.load(upd)) * last
            if STORE_FINAL_STATE:
                tl.store(_scan_tile(ht + bh * K * K, K, K), state)

    with tle.scope(core_mode="cube"):
        for bh in tl.range(pid, HEADS, BLOCKS, loop_unroll_factor=1):
            b, h = bh // H, bh % H
            for i in tl.range(0, NT, loop_unroll_factor=1):
                t = i * BT
                if SAFE:
                    tile = (b * NT + i) * H + h
                    pk = tl.make_block_ptr(k + b * SKB + (h // REP) * SKH, (T, K),
                                           (SKT, SKK), (t, 0), (BT, K), (1, 0))
                else:
                    tile = bh * NT + i
                    pk = _scan_tile(k + tile * BT * K, BT, K)
                b_k = tl.load(pk)
                sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                b_hd = tl.load(hd)
                tl.store(kh, tl.dot(b_k, b_hd))
                sync_block_set("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                ai = tl.load(_scan_tile(INVERSE + tile * BT * BT, BT, BT))
                if SAFE:
                    pq = tl.make_block_ptr(q + b * SQB + (h // REP) * SQH, (T, K),
                                           (SQT, SQK), (t, 0), (BT, K), (1, 0))
                    b_q = tl.load(pq)
                    b_kr = tl.trans(b_k)
                    b_a = tl.load(_scan_tile(A + tile * BT * BT, BT, BT))
                else:
                    pkr = tl.make_block_ptr(kr + tile * BT * K, (K, BT), (1, K),
                                            (0, 0), (K, BT), (0, 1))
                    b_kr = tl.load(pkr)
                sync_block_wait("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                tl.store(vnew, tl.dot(ai, tl.load(residual)))
                if not SAFE:
                    b_q = tl.load(aux)
                    tl.store(score, tl.dot(b_q, b_kr))
                sync_block_set("cube", "vector", 3, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                if SAFE:
                    tl.store(qh, tl.dot(b_q, b_hd))
                else:
                    b_qh = tl.dot(b_q, b_hd)
                sync_block_wait("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                b_vn = tl.load(vn)
                if not SAFE:
                    b_a = tl.load(masked)
                    tl.store(oa, tl.dot(b_a, b_vn, b_qh))
                    b_vs = b_vn
                else:
                    tl.store(oa, tl.dot(b_a, b_vn))
                    b_vs = tl.load(aux)
                tl.store(upd, tl.dot(b_kr, b_vs))
                sync_block_set("cube", "vector", 5, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)


def _launch_scan_mailbox(
    q, k, v, e1, b1, inverse, a, o, h0, ht, scale, factor_t, rep, L_flat,
    *, be1=None, w1=None, kr=None, write_a=False,
):
    """Partition the retired stitch input; short scans reuse slots across heads."""
    B, T, H, K = v.shape
    BT = 64
    safe = kr is None
    score = 0 if safe else BT * BT
    stride_h = K * K + 3 * BT * K + score
    stride_f = K * K + 4 * BT * K + score
    blocks = min(B * H, L_flat.numel() // (stride_h // 2 + stride_f))
    if not blocks or k.dtype not in (torch.float16, torch.bfloat16) or o.dtype != k.dtype:
        return False
    # L is no longer read after stitch on this stream. The two views are
    # disjoint; each program owns one slot in each and all six events balance
    # within every chunk, including the last chunk before changing heads.
    storage = L_flat.view(-1)
    split = stride_f * blocks
    wf = storage[:split]
    wh = storage[split:split + blocks * (stride_h // 2)].view(k.dtype)
    fast_launch(
        _fused_scan_mailbox_kernel, (blocks,), 4, 1,
        extra_options={"disable_auto_inject_block_sync": True},
    )(
        q, k, v, e1, b1, be1, w1, kr, inverse, a, o, h0, ht, wh, wf, scale, T,
        H, K, BT, T // BT, rep, factor_t, *q.stride(), *k.stride(), *v.stride(),
        B * H, blocks, stride_h, stride_f,
        h0 is not None, ht is not None, safe, write_a,
    )
    return True


_RAW_INTERLEAVED_FALLBACK_SHAPES = deque(maxlen=128)


def fused_scan_raw_ascend(
    q, v, e1, b1, factor_t, rep, ke, kr, chunk_size,
    scale, initial_state, output_final_state,
    output_dtype=None, write_a=True,
    precomputed_l=None,
):
    """Raw KKT/inverse/stitch followed by the fused prep+scan kernel."""
    if q.ndim != 4 or v.ndim != 4:
        raise ValueError("fused scan requires 4-D q/v tensors")
    B, T, Hq, K = q.shape
    H = v.shape[2]
    V = v.shape[-1]
    BT = int(chunk_size)
    if BT != 64 or K != V or K > 128 or T % BT != 0:
        raise ValueError("fused scan supports fixed T%64==0 BT=64 K=V<=128")
    if (v.shape[:2] != (B, T) or Hq == 0
            or H % Hq != 0 or rep != H // Hq):
        raise ValueError("fused scan requires matching q [B,T,Hg,K] and v [B,T,H,K]")
    NT = T // BT
    output_dtype = output_dtype or q.dtype
    prezeroed = False
    kkt_pre = precomputed_l is not None
    if K == 128 and not kkt_pre:
        return None
    from .fused_ascend import _fast_scratch, _scratch_enabled
    L_full = precomputed_l if kkt_pre else torch.empty(
        (B, H, NT, BT, BT), dtype=torch.float32, device=ke.device,
    )
    inverse = None
    if (
        q.dtype == torch.bfloat16
        and ke.dtype == torch.bfloat16
        and (B * NT * H) % 4 == 0
        and B * NT * H >= 4096
        and _scratch_enabled()
    ):
        buf = _fast_scratch(B, T, H, K, V, BT, q.dtype, ke.device)
        need = B * H * NT * BT * BT
        # Materialise the lazy scratch slot when its shape can host inverse so
        # the workspace-free wavefront inverse path follows eager allocation.
        w = buf["w"] if B * T * H * K >= need else None
        if (
            w is not None
            and w.is_contiguous()
            and w.dtype == ke.dtype
            and w.numel() >= need
        ):
            inverse = w.view(-1)[:need].view(B, H, NT, BT, BT)
            if not buf.get("chunk_inv_zeroed", False):
                inverse.zero_()
                buf["chunk_inv_zeroed"] = True
            prezeroed = True
    if inverse is None:
        inverse = torch.empty((B, H, NT, BT, BT),
                              dtype=ke.dtype, device=ke.device)
    # WRITE_A suppresses all A stores; do not allocate a full unused A tensor
    # just to match another implementation's footprint.  A one-element dummy
    # keeps the kernel ABI pointer non-null when A is not requested.
    if write_a:
        a_storage = torch.empty(
            (B, T, H, BT), dtype=output_dtype, device=ke.device,
        )
        a_arg = a_storage
    else:
        a_storage = None
        a_arg = torch.empty((1,), dtype=output_dtype, device=ke.device)
    o = torch.empty((B, T, H, V), dtype=output_dtype, device=ke.device)
    final_state = (
        torch.empty((B, H, K, V), dtype=torch.float32, device=ke.device)
        if output_final_state else None
    )

    jobs = B * NT * H
    if not kkt_pre:
        batch = _pick_pow2_batch(
            NT, 8
        )
        fast_launch(
            _kkt_blocks_chunk_aligned_kernel,
            (B * H, NT // batch),
            4,
            2,
        )(ke, kr, L_full, T, K, NT, BT, batch)
    L_flat = L_full.view(-1, BT, BT)
    inverse_flat = inverse.view(-1, BT, BT)
    # Wavefront inverse+stitch: guarded exact geometry/dtype/sign/layout,
    # with the untouched baseline inverse + stitch path for every other case.
    # Retain the original alignment and raw helper selection gates.
    wave_waves = _inverse_waves(jobs)
    pipe_wave = (
        prezeroed
        and wave_waves != 0
        and L_flat.dtype == torch.float32
        and o.numel() * o.element_size() >= _WAVE_DIAG_FLOATS * 4
        and inverse_flat.dtype == torch.bfloat16
        and L_full.is_contiguous()
        and inverse.is_contiguous()
    )
    if pipe_wave:
        # Raw W64 geometry (jobs < 12288) uses the exact event-barrier
        # wave helper; raw W16 and all safe paths keep the original helper.
        if wave_waves == 64:
            from .raw_inverse_dual import launch_raw_pipe_group as launch_group
        else:
            from .raw_inverse_dual import launch_pipe_group as launch_group
        # The scan first writes o after this stream's inverse completes.
        diag_flat = o.view(torch.float32).view(-1)[:_WAVE_DIAG_FLOATS].view(-1, 2, 33, 32)
        launch_group(L_flat, diag_flat, inverse_flat, jobs, waves=wave_waves)
    else:
        diag = torch.empty((jobs, 2, 33, 32), dtype=torch.float32, device=ke.device)
        # Write the inverse diagonal quadrants during the Raw inverse launch and
        # leave only the Schur complement / zero block for stitch.
        top_written = launch_inverse64_rawdiag_dual(
            L_flat, diag, inverse_flat,
        )
        batch = _pick_pow2_batch(NT, 32)
        fast_launch(
            _stitch_chunk_aligned_kernel,
            (NT // batch, B * H),
            4,
            1,
        )(
            L_flat, diag, inverse_flat, NT, batch,
            not top_written, False, not prezeroed,
        )

    BV = V
    warps = 4
    # The guard above guarantees T%BT==0, K=V and BV=V, so fixed-shape
    # block loads/stores need no boundary-check fill clauses.
    # A compile failure belongs to this specialization, not every device or layout.
    explicit_key = (
        q.device, B, H, NT, K, rep, ke.dtype, output_dtype, factor_t,
        q.stride(), v.stride(), initial_state is not None, output_final_state, write_a,
    )
    dual_shape_ok = not (K == V and K <= 64)
    n_dual = _pick_dual_blocks(B * H, 0.90) if dual_shape_ok else 0
    explicit_ok = bool(
        kkt_pre
        and q.dtype == torch.bfloat16
        and output_dtype == torch.bfloat16
        and ke.dtype == torch.bfloat16
        and kr.dtype == torch.bfloat16
        and inverse.dtype == torch.bfloat16
        and K == 128 and V == 128 and BT == 64 and BV == 128
        and n_dual > 0
        and explicit_key not in _RAW_INTERLEAVED_FALLBACK_SHAPES
    )
    fallback = False
    if explicit_ok:
        n_blocks = B * H - n_dual
        try:
            Wh = torch.empty(
                (n_blocks * 90112,), dtype=torch.bfloat16, device=ke.device,
            )
            Wf = torch.empty(
                (n_blocks * 73728,), dtype=torch.float32, device=ke.device,
            )
            Araw = torch.empty(
                (n_blocks * 2 * BT * BT,), dtype=torch.bfloat16, device=ke.device,
            )
            inter_stages = 1
            fast_launch(
                _fused_scan_raw_interleaved_kernel,
                (1, n_blocks), warps, inter_stages,
            )(
                q, v, e1, b1, ke, kr, inverse,
                a_arg, o, initial_state, final_state, Wh, Wf, Araw, scale,
                T, n_dual, H, K, V, BT, BV, NT, rep, factor_t,
                *q.stride(), *v.stride(),
                initial_state is not None, output_final_state, False,
                write_a,
            )
        except (CompilationError, OutOfResources):
            _RAW_INTERLEAVED_FALLBACK_SHAPES.append(explicit_key)
            fallback = True
    elif K == 64:
        fallback = not _launch_scan_mailbox(
            q, ke, v, e1, b1, inverse, a_arg, o, initial_state, final_state,
            scale, factor_t, rep, L_flat, kr=kr, write_a=write_a,
        )
    else:
        return None
    if fallback:
        return None
    return o, final_state, a_storage if write_a else None


# BF16 interleaved raw scan kernel.
# Per program-slot explicit handoff workspace for K=V=BV=128, BT=64.
# BF16 tiles: 2 hd (K*BV) + 2 qe (BT*K) + 2 r (BT*BV) + 2 masked a (BT*BT)
#             + 2 vn (BT*BV) = 90112 elements.
# Cube rounds raw attention into a separate BF16 buffer (2 * BT * BT)
# and vnew directly into the vn slots. The FP32 handoff only needs
# 2 kh (BT*BV) + 2 delta (K*BV) + 2 o (BT*BV) = 65536 elements.
# Leave one BT*BV tile of padding to stagger adjacent slots by 32 KiB.
WS16_STRIDE = tl.constexpr(90112)
WS32_STRIDE = tl.constexpr(73728)


@triton.jit
def _stage_qe(q_head, e_head, qe, t0, T, K: tl.constexpr, BT: tl.constexpr,
              SQT: tl.constexpr, SQK: tl.constexpr):
    b_e = tl.load(e_head + t0 + tl.arange(0, BT)).to(tl.float32)
    p_q = tl.make_block_ptr(q_head, (T, K), (SQT, SQK), (t0, 0), (BT, K), (1, 0))
    p_qe = tl.make_block_ptr(qe, (BT, K), (K, 1), (0, 0), (BT, K), (1, 0))
    tl.store(p_qe, (tl.load(p_q).to(tl.float32) * b_e[:, None]).to(tl.bfloat16))


@triton.jit(do_not_specialize=["T", "N_DUAL"])
def _fused_scan_raw_interleaved_kernel(
    q, v, E1, B1, ke, kr, INVERSE,
    a_out, o, h0, ht, Wh, Wf, Araw, scale,
    T, N_DUAL,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, BV: tl.constexpr, NT: tl.constexpr,
    REP: tl.constexpr, FACTOR_T: tl.constexpr,
    SQB: tl.constexpr, SQT: tl.constexpr, SQH: tl.constexpr, SQK: tl.constexpr,
    SVB: tl.constexpr, SVT: tl.constexpr, SVH: tl.constexpr, SVV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr, STORE_FINAL_STATE: tl.constexpr,
    KE_NEG: tl.constexpr = True,
    WRITE_A: tl.constexpr = True,
):
    i_v = tl.program_id(0)
    i_blk = tl.program_id(1)
    r = tl.arange(0, BT)
    ws16 = i_blk * WS16_STRIDE
    ws32 = i_blk * WS32_STRIDE
    araw = i_blk * (2 * BT * BT)
    o_ar0 = araw
    o_ar1 = araw + BT * BT

    # BF16 workspace offsets (per pair slot).
    o_hd0 = ws16
    o_hd1 = ws16 + K * BV
    o_qe0 = ws16 + 2 * K * BV
    o_qe1 = ws16 + 2 * K * BV + BT * K
    o_r0 = ws16 + 2 * K * BV + 2 * BT * K
    o_r1 = ws16 + 2 * K * BV + 3 * BT * K
    o_a0 = ws16 + 2 * K * BV + 4 * BT * K
    o_a1 = ws16 + 2 * K * BV + 4 * BT * K + BT * BT
    o_vn0 = ws16 + 2 * K * BV + 4 * BT * K + 2 * BT * BT
    o_vn1 = ws16 + 2 * K * BV + 4 * BT * K + 2 * BT * BT + BT * BV

    # FP32 workspace offsets (per pair slot).
    o_kh0 = ws32
    o_kh1 = ws32 + BT * BV
    o_d0 = ws32 + 2 * BT * BV
    o_d1 = o_d0 + K * BV
    o_o0 = o_d0 + 2 * K * BV
    o_o1 = o_o0 + BT * BV

    with tle.scope(core_mode="vector"):
        causal = r[:, None] >= r[None, :]
        b_zero = tl.zeros([BT, BT], dtype=tl.bfloat16) if not (H * NT > 8192 and H * NT < 16384) else tl.where(causal, -1, 0).to(tl.int16)
        # Prime the compiler-inserted vector->cube workspace tokens.
        sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_set("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        if i_blk < N_DUAL:
            i_bh0 = i_blk * 2
            i_bh1 = i_bh0 + 1
            i_b0, i_h0 = i_bh0 // H, i_bh0 % H
            i_b1, i_h1 = i_bh1 // H, i_bh1 % H
            i_hg0 = i_h0 // REP
            i_hg1 = i_h1 // REP
            b_h0 = tl.zeros([K, BV], tl.float32)
            b_h1 = tl.zeros([K, BV], tl.float32)
            if USE_INITIAL_STATE:
                p_h00 = tl.make_block_ptr(h0 + i_bh0 * K * V, (K, V), (V, 1),
                                          (0, i_v * BV), (K, BV), (1, 0))
                p_h01 = tl.make_block_ptr(h0 + i_bh1 * K * V, (K, V), (V, 1),
                                          (0, i_v * BV), (K, BV), (1, 0))
                b_h0 += tl.load(p_h00).to(tl.float32)
                b_h1 += tl.load(p_h01).to(tl.float32)
            q0 = q + i_b0 * SQB + i_hg0 * SQH
            q1 = q + i_b1 * SQB + i_hg1 * SQH
            e0 = E1 + i_bh0 * FACTOR_T
            e1 = E1 + i_bh1 * FACTOR_T
            if NT > 0:
                _stage_qe(q0, e0, Wh + o_qe0, 0, T, K, BT, SQT, SQK)
                _stage_qe(q1, e1, Wh + o_qe1, 0, T, K, BT, SQT, SQK)
                # Publish chunk 0 states after QE so token 0 covers both tiles.
                p_hd0 = tl.make_block_ptr(Wh + o_hd0, (K, BV), (BV, 1),
                                          (0, 0), (K, BV), (1, 0))
                tl.store(p_hd0, b_h0.to(tl.bfloat16))
                sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                p_hd1 = tl.make_block_ptr(Wh + o_hd1, (K, BV), (BV, 1),
                                          (0, 0), (K, BV), (1, 0))
                tl.store(p_hd1, b_h1.to(tl.bfloat16))
                sync_block_set("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            for i_t in tl.range(0, NT, loop_unroll_factor=1):
                t0 = i_t * BT
                e_base0 = (i_b0 * H + i_h0) * FACTOR_T + t0
                e_base1 = (i_b1 * H + i_h1) * FACTOR_T + t0
                # Per-chunk factors and v tiles are needed only after the
                # cube computes kh/af; load them while both heads run.
                b_beta0 = tl.load(B1 + e_base0 + r).to(tl.float32)
                b_last0 = tl.load(E1 + e_base0 + (BT - 1)).to(tl.float32)
                b_beta1 = tl.load(B1 + e_base1 + r).to(tl.float32)
                b_last1 = tl.load(E1 + e_base1 + (BT - 1)).to(tl.float32)
                p_v0 = tl.make_block_ptr(v + i_b0 * SVB + i_h0 * SVH, (T, V), (SVT, SVV),
                                         (t0, i_v * BV), (BT, BV), (1, 0))
                b_v0 = tl.load(p_v0)
                p_v1 = tl.make_block_ptr(v + i_b1 * SVB + i_h1 * SVH, (T, V), (SVT, SVV),
                                         (t0, i_v * BV), (BT, BV), (1, 0))
                b_v1 = tl.load(p_v1)

                # Drain previous chunk outputs (primed once on cube) while the
                # cube starts the current chunk, then store them.
                sync_block_wait("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                sync_block_wait("cube", "vector", 13, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                if i_t > 0:
                    t0_prev = t0 - BT
                    p_o0w = tl.make_block_ptr(Wf + o_o0, (BT, BV), (BV, 1),
                                              (0, 0), (BT, BV), (1, 0))
                    b_o0w = tl.load(p_o0w)
                    p_o0 = tl.make_block_ptr(o + i_b0 * (T * H * V) + i_h0 * V, (T, V),
                                             (H * V, 1), (t0_prev, i_v * BV), (BT, BV), (1, 0))
                    tl.store(p_o0, (b_o0w * scale).to(tl.bfloat16))
                    p_o1w = tl.make_block_ptr(Wf + o_o1, (BT, BV), (BV, 1),
                                              (0, 0), (BT, BV), (1, 0))
                    b_o1w = tl.load(p_o1w)
                    p_o1 = tl.make_block_ptr(o + i_b1 * (T * H * V) + i_h1 * V, (T, V),
                                             (H * V, 1), (t0_prev, i_v * BV), (BT, BV), (1, 0))
                    tl.store(p_o1, (b_o1w * scale).to(tl.bfloat16))

                # Head 0 residual and masked attention (interleaved tokens 1/2).
                sync_block_wait("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                p_kh0 = tl.make_block_ptr(Wf + o_kh0, (BT, BV), (BV, 1),
                                          (0, 0), (BT, BV), (1, 0))
                b_kh0 = tl.load(p_kh0)
                p_r0 = tl.make_block_ptr(Wh + o_r0, (BT, K), (K, 1),
                                         (0, 0), (BT, K), (1, 0))
                if KE_NEG:
                    b_r0 = (b_v0.to(tl.float32) * b_beta0[:, None] + b_kh0).to(tl.bfloat16)
                else:
                    b_r0 = (b_v0.to(tl.float32) * b_beta0[:, None] - b_kh0).to(tl.bfloat16)
                tl.store(p_r0, b_r0)
                # r0 alone gates cube vnew0; the masked attention tile is
                # only consumed by the output dots after token 9, so publish
                # r0 first and mask/store a0 while the cube starts head 0.
                sync_block_set("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                p_af0 = tl.make_block_ptr(Araw + o_ar0, (BT, BT), (BT, 1),
                                          (0, 0), (BT, BT), (1, 0))
                b_a0 = tl.where(causal, tl.load(p_af0), b_zero) if not (H * NT > 8192 and H * NT < 16384) else (tl.load(p_af0).to(tl.int16, bitcast=True) & b_zero).to(tl.bfloat16, bitcast=True)
                if WRITE_A:  # noqa: SIM102 - constexpr guard before runtime PID
                    if i_v == 0:
                        p_aout0 = tl.make_block_ptr(
                            a_out + (i_b0 * T * H + i_h0) * BT, (T, BT), (H * BT, 1),
                            (t0, 0), (BT, BT), (1, 0))
                        tl.store(p_aout0, b_a0)
                p_a0w = tl.make_block_ptr(Wh + o_a0, (BT, BT), (BT, 1),
                                          (0, 0), (BT, BT), (1, 0))
                tl.store(p_a0w, b_a0)

                # Head 1 residual and masked attention (tokens 8/9).
                sync_block_wait("cube", "vector", 8, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                p_kh1 = tl.make_block_ptr(Wf + o_kh1, (BT, BV), (BV, 1),
                                          (0, 0), (BT, BV), (1, 0))
                b_kh1 = tl.load(p_kh1)
                p_r1 = tl.make_block_ptr(Wh + o_r1, (BT, K), (K, 1),
                                         (0, 0), (BT, K), (1, 0))
                if KE_NEG:
                    b_r1 = (b_v1.to(tl.float32) * b_beta1[:, None] + b_kh1).to(tl.bfloat16)
                else:
                    b_r1 = (b_v1.to(tl.float32) * b_beta1[:, None] - b_kh1).to(tl.bfloat16)
                tl.store(p_r1, b_r1)
                p_af1 = tl.make_block_ptr(Araw + o_ar1, (BT, BT), (BT, 1),
                                          (0, 0), (BT, BT), (1, 0))
                b_a1 = tl.where(causal, tl.load(p_af1), b_zero) if not (H * NT > 8192 and H * NT < 16384) else (tl.load(p_af1).to(tl.int16, bitcast=True) & b_zero).to(tl.bfloat16, bitcast=True)
                if WRITE_A:  # noqa: SIM102 - constexpr guard before runtime PID
                    if i_v == 0:
                        p_aout1 = tl.make_block_ptr(
                            a_out + (i_b1 * T * H + i_h1) * BT, (T, BT), (H * BT, 1),
                            (t0, 0), (BT, BT), (1, 0))
                        tl.store(p_aout1, b_a1)
                p_a1w = tl.make_block_ptr(Wh + o_a1, (BT, BT), (BT, 1),
                                          (0, 0), (BT, BT), (1, 0))
                tl.store(p_a1w, b_a1)
                sync_block_set("vector", "cube", 9, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

                # Tokens 1/8 follow both QE reads for raw attention. Cube reuses
                # those local tiles for output, so stage the next queries while
                # it computes vnew and delta. Tokens 0/7 publish them with HD.
                if i_t + 1 < NT:
                    _stage_qe(q0, e0, Wh + o_qe0, t0 + BT, T, K, BT, SQT, SQK)
                    _stage_qe(q1, e1, Wh + o_qe1, t0 + BT, T, K, BT, SQT, SQK)

                # State updates (delta tokens 5/12). Publish head 0 for the
                # next chunk as soon as its state is ready, before head 1's
                # update, so the cube can start head 0 while head 1 finishes.
                sync_block_wait("cube", "vector", 5, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                p_d0 = tl.make_block_ptr(Wf + o_d0, (K, BV), (BV, 1),
                                         (0, 0), (K, BV), (1, 0))
                b_h0 = (b_h0 + tl.load(p_d0)) * b_last0
                p_hd0 = tl.make_block_ptr(Wh + o_hd0, (K, BV), (BV, 1),
                                          (0, 0), (K, BV), (1, 0))
                tl.store(p_hd0, b_h0.to(tl.bfloat16))
                sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                sync_block_wait("cube", "vector", 12, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                p_d1 = tl.make_block_ptr(Wf + o_d1, (K, BV), (BV, 1),
                                         (0, 0), (K, BV), (1, 0))
                b_h1 = (b_h1 + tl.load(p_d1)) * b_last1
                p_hd1 = tl.make_block_ptr(Wh + o_hd1, (K, BV), (BV, 1),
                                          (0, 0), (K, BV), (1, 0))
                tl.store(p_hd1, b_h1.to(tl.bfloat16))
                sync_block_set("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            # Drain and store the final chunk outputs.
            sync_block_wait("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            sync_block_wait("cube", "vector", 13, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            t0_last = (NT - 1) * BT
            p_o0w = tl.make_block_ptr(Wf + o_o0, (BT, BV), (BV, 1),
                                      (0, 0), (BT, BV), (1, 0))
            b_o0w = tl.load(p_o0w)
            p_o0 = tl.make_block_ptr(o + i_b0 * (T * H * V) + i_h0 * V, (T, V),
                                     (H * V, 1), (t0_last, i_v * BV), (BT, BV), (1, 0))
            tl.store(p_o0, (b_o0w * scale).to(tl.bfloat16))
            p_o1w = tl.make_block_ptr(Wf + o_o1, (BT, BV), (BV, 1),
                                      (0, 0), (BT, BV), (1, 0))
            b_o1w = tl.load(p_o1w)
            p_o1 = tl.make_block_ptr(o + i_b1 * (T * H * V) + i_h1 * V, (T, V),
                                     (H * V, 1), (t0_last, i_v * BV), (BT, BV), (1, 0))
            tl.store(p_o1, (b_o1w * scale).to(tl.bfloat16))
            if STORE_FINAL_STATE:
                p_ht0 = tl.make_block_ptr(ht + i_bh0 * K * V, (K, V), (V, 1),
                                          (0, i_v * BV), (K, BV), (1, 0))
                p_ht1 = tl.make_block_ptr(ht + i_bh1 * K * V, (K, V), (V, 1),
                                          (0, i_v * BV), (K, BV), (1, 0))
                tl.store(p_ht0, b_h0)
                tl.store(p_ht1, b_h1)
        else:
            i_bh = N_DUAL + i_blk
            i_b, i_h = i_bh // H, i_bh % H
            i_hg = i_h // REP
            b_h = tl.zeros([K, BV], tl.float32)
            if USE_INITIAL_STATE:
                p_h0 = tl.make_block_ptr(h0 + i_bh * K * V, (K, V), (V, 1),
                                         (0, i_v * BV), (K, BV), (1, 0))
                b_h += tl.load(p_h0).to(tl.float32)
            q_head = q + i_b * SQB + i_hg * SQH
            e_head = E1 + i_bh * FACTOR_T
            if NT > 0:
                _stage_qe(q_head, e_head, Wh + o_qe0, 0, T, K, BT, SQT, SQK)
            for i_t in tl.range(0, NT, loop_unroll_factor=1):
                t0 = i_t * BT
                e_base = (i_b * H + i_h) * FACTOR_T + t0
                p_hd = tl.make_block_ptr(Wh + o_hd0, (K, BV), (BV, 1),
                                         (0, 0), (K, BV), (1, 0))
                tl.store(p_hd, b_h.to(tl.bfloat16))
                sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

                b_beta = tl.load(B1 + e_base + r).to(tl.float32)
                b_last = tl.load(E1 + e_base + (BT - 1)).to(tl.float32)
                p_v = tl.make_block_ptr(v + i_b * SVB + i_h * SVH, (T, V), (SVT, SVV),
                                        (t0, i_v * BV), (BT, BV), (1, 0))
                b_v = tl.load(p_v)

                # Deferred previous-chunk output (token primed on cube).
                sync_block_wait("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                if i_t > 0:
                    t0_prev = t0 - BT
                    p_ow = tl.make_block_ptr(Wf + o_o0, (BT, BV), (BV, 1),
                                             (0, 0), (BT, BV), (1, 0))
                    b_ow = tl.load(p_ow)
                    p_o = tl.make_block_ptr(o + i_b * (T * H * V) + i_h * V, (T, V),
                                            (H * V, 1), (t0_prev, i_v * BV), (BT, BV), (1, 0))
                    tl.store(p_o, (b_ow * scale).to(tl.bfloat16))

                sync_block_wait("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                p_kh = tl.make_block_ptr(Wf + o_kh0, (BT, BV), (BV, 1),
                                         (0, 0), (BT, BV), (1, 0))
                b_kh = tl.load(p_kh)
                p_r = tl.make_block_ptr(Wh + o_r0, (BT, K), (K, 1),
                                        (0, 0), (BT, K), (1, 0))
                if KE_NEG:
                    b_r = (b_v.to(tl.float32) * b_beta[:, None] + b_kh).to(tl.bfloat16)
                else:
                    b_r = (b_v.to(tl.float32) * b_beta[:, None] - b_kh).to(tl.bfloat16)
                tl.store(p_r, b_r)
                p_af = tl.make_block_ptr(Araw + o_ar0, (BT, BT), (BT, 1),
                                         (0, 0), (BT, BT), (1, 0))
                b_a = tl.where(causal, tl.load(p_af), b_zero) if not (H * NT > 8192 and H * NT < 16384) else (tl.load(p_af).to(tl.int16, bitcast=True) & b_zero).to(tl.bfloat16, bitcast=True)
                if WRITE_A:  # noqa: SIM102 - constexpr guard before runtime PID
                    if i_v == 0:
                        p_aout = tl.make_block_ptr(
                            a_out + (i_b * T * H + i_h) * BT, (T, BT), (H * BT, 1),
                            (t0, 0), (BT, BT), (1, 0))
                        tl.store(p_aout, b_a)
                p_a0w = tl.make_block_ptr(Wh + o_a0, (BT, BT), (BT, 1),
                                          (0, 0), (BT, BT), (1, 0))
                tl.store(p_a0w, b_a)
                sync_block_set("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

                if i_t + 1 < NT:
                    _stage_qe(q_head, e_head, Wh + o_qe0, t0 + BT, T, K, BT, SQT, SQK)

                sync_block_wait("cube", "vector", 5, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                p_d = tl.make_block_ptr(Wf + o_d0, (K, BV), (BV, 1),
                                        (0, 0), (K, BV), (1, 0))
                b_h = (b_h + tl.load(p_d)) * b_last
            # Drain and store the final chunk output.
            sync_block_wait("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            t0_last = (NT - 1) * BT
            p_ow = tl.make_block_ptr(Wf + o_o0, (BT, BV), (BV, 1),
                                     (0, 0), (BT, BV), (1, 0))
            b_ow = tl.load(p_ow)
            p_o = tl.make_block_ptr(o + i_b * (T * H * V) + i_h * V, (T, V),
                                    (H * V, 1), (t0_last, i_v * BV), (BT, BV), (1, 0))
            tl.store(p_o, (b_ow * scale).to(tl.bfloat16))
            if STORE_FINAL_STATE:
                p_ht = tl.make_block_ptr(ht + i_bh * K * V, (K, V), (V, 1),
                                         (0, i_v * BV), (K, BV), (1, 0))
                tl.store(p_ht, b_h)

    with tle.scope(core_mode="cube"):
        if i_blk < N_DUAL:
            i_bh0 = i_blk * 2
            i_bh1 = i_bh0 + 1
            head_k0 = i_bh0 * T * K
            head_k1 = i_bh1 * T * K
            # Prime output-available tokens for the deferred vector drain.
            sync_block_set("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            sync_block_set("cube", "vector", 13, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            for i_t in tl.range(0, NT, loop_unroll_factor=1):
                t0 = i_t * BT
                p_ke0 = tl.make_block_ptr(ke + head_k0 + t0 * K, (BT, K), (K, 1),
                                          (0, 0), (BT, K), (1, 0))
                b_ke0 = tl.load(p_ke0)
                p_kr0 = tl.make_block_ptr(kr + head_k0 + t0 * K, (K, BT), (1, K),
                                          (0, 0), (K, BT), (0, 1))
                b_kr0 = tl.load(p_kr0)
                p_ke1 = tl.make_block_ptr(ke + head_k1 + t0 * K, (BT, K), (K, 1),
                                          (0, 0), (BT, K), (1, 0))
                b_ke1 = tl.load(p_ke1)
                p_kr1 = tl.make_block_ptr(kr + head_k1 + t0 * K, (K, BT), (1, K),
                                          (0, 0), (K, BT), (0, 1))
                b_kr1 = tl.load(p_kr1)

                # Head 0: kh and raw attention.
                sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                p_hd0 = tl.make_block_ptr(Wh + o_hd0, (K, BV), (BV, 1),
                                          (0, 0), (K, BV), (1, 0))
                b_hd0 = tl.load(p_hd0)
                p_qe0 = tl.make_block_ptr(Wh + o_qe0, (BT, K), (K, 1),
                                          (0, 0), (BT, K), (1, 0))
                b_qe0 = tl.load(p_qe0)
                p_kh0 = tl.make_block_ptr(Wf + o_kh0, (BT, BV), (BV, 1),
                                          (0, 0), (BT, BV), (1, 0))
                tl.store(p_kh0, tl.dot(b_ke0, b_hd0))
                p_af0 = tl.make_block_ptr(Araw + o_ar0, (BT, BT), (BT, 1),
                                          (0, 0), (BT, BT), (1, 0))
                tl.store(p_af0, tl.dot(b_qe0, b_kr0).to(tl.bfloat16))
                sync_block_set("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                # Independent partial output dot: run it in the vector
                # residual/state shadow instead of after the deltas.
                b_ow0 = tl.dot(b_qe0, b_hd0)

                # Head 1: kh and raw attention.
                sync_block_wait("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                p_hd1 = tl.make_block_ptr(Wh + o_hd1, (K, BV), (BV, 1),
                                          (0, 0), (K, BV), (1, 0))
                b_hd1 = tl.load(p_hd1)
                p_qe1 = tl.make_block_ptr(Wh + o_qe1, (BT, K), (K, 1),
                                          (0, 0), (BT, K), (1, 0))
                b_qe1 = tl.load(p_qe1)
                p_kh1 = tl.make_block_ptr(Wf + o_kh1, (BT, BV), (BV, 1),
                                          (0, 0), (BT, BV), (1, 0))
                tl.store(p_kh1, tl.dot(b_ke1, b_hd1))
                p_af1 = tl.make_block_ptr(Araw + o_ar1, (BT, BT), (BT, 1),
                                          (0, 0), (BT, BT), (1, 0))
                tl.store(p_af1, tl.dot(b_qe1, b_kr1).to(tl.bfloat16))
                sync_block_set("cube", "vector", 8, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                b_ow1 = tl.dot(b_qe1, b_hd1)

                p_inv0 = tl.make_block_ptr(
                    INVERSE + (i_bh0 * NT + i_t) * (BT * BT), (BT, BT), (BT, 1),
                    (0, 0), (BT, BT), (1, 0))
                b_ai0 = tl.load(p_inv0)
                p_inv1 = tl.make_block_ptr(
                    INVERSE + (i_bh1 * NT + i_t) * (BT * BT), (BT, BT), (BT, 1),
                    (0, 0), (BT, BT), (1, 0))
                b_ai1 = tl.load(p_inv1)

                # Head 0 vnew and delta. Publish head 0's state update before
                # waiting for head 1's residual so the vector can run head 0
                # while the cube continues head 1; token 12 still follows
                # head 1's delta as before.
                sync_block_wait("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                p_r0 = tl.make_block_ptr(Wh + o_r0, (BT, K), (K, 1),
                                         (0, 0), (BT, K), (1, 0))
                b_r0 = tl.load(p_r0)
                p_vn0w = tl.make_block_ptr(Wh + o_vn0, (BT, K), (K, 1),
                                           (0, 0), (BT, K), (1, 0))
                tl.store(p_vn0w, tl.dot(b_ai0, b_r0).to(tl.bfloat16))
                p_vn0 = tl.make_block_ptr(Wh + o_vn0, (BT, K), (K, 1),
                                          (0, 0), (BT, K), (1, 0))
                b_vn0 = tl.load(p_vn0)
                p_d0 = tl.make_block_ptr(Wf + o_d0, (K, BV), (BV, 1),
                                         (0, 0), (K, BV), (1, 0))
                tl.store(p_d0, tl.dot(b_kr0, b_vn0))
                sync_block_set("cube", "vector", 5, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

                # Head 1 vnew and delta.
                sync_block_wait("vector", "cube", 9, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                # Prefetch both masked-attention tiles into L1 now: token 9
                # covers r1 and both masked a stores; overlap these MTE2 loads
                # with head-1 vnew/delta instead of the output tail.
                p_a0w = tl.make_block_ptr(Wh + o_a0, (BT, BT), (BT, 1),
                                          (0, 0), (BT, BT), (1, 0))
                b_a0w = tl.load(p_a0w)
                p_a1w = tl.make_block_ptr(Wh + o_a1, (BT, BT), (BT, 1),
                                          (0, 0), (BT, BT), (1, 0))
                b_a1w = tl.load(p_a1w)
                p_r1 = tl.make_block_ptr(Wh + o_r1, (BT, K), (K, 1),
                                         (0, 0), (BT, K), (1, 0))
                b_r1 = tl.load(p_r1)
                p_vn1w = tl.make_block_ptr(Wh + o_vn1, (BT, K), (K, 1),
                                           (0, 0), (BT, K), (1, 0))
                tl.store(p_vn1w, tl.dot(b_ai1, b_r1).to(tl.bfloat16))
                p_vn1 = tl.make_block_ptr(Wh + o_vn1, (BT, K), (K, 1),
                                          (0, 0), (BT, K), (1, 0))
                b_vn1 = tl.load(p_vn1)
                p_d1 = tl.make_block_ptr(Wf + o_d1, (K, BV), (BV, 1),
                                         (0, 0), (K, BV), (1, 0))
                tl.store(p_d1, tl.dot(b_kr1, b_vn1))
                sync_block_set("cube", "vector", 12, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

                # Head 0 output (fused accumulator dot order).
                b_ow0 = tl.dot(b_a0w, b_vn0, b_ow0)
                p_o0w = tl.make_block_ptr(Wf + o_o0, (BT, BV), (BV, 1),
                                          (0, 0), (BT, BV), (1, 0))
                tl.store(p_o0w, b_ow0)
                sync_block_set("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

                # Head 1 output.
                b_ow1 = tl.dot(b_a1w, b_vn1, b_ow1)
                p_o1w = tl.make_block_ptr(Wf + o_o1, (BT, BV), (BV, 1),
                                          (0, 0), (BT, BV), (1, 0))
                tl.store(p_o1w, b_ow1)
                sync_block_set("cube", "vector", 13, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            # Consume the extra next-state publication from the final chunk.
            sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            sync_block_wait("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        else:
            i_bh = N_DUAL + i_blk
            head_k = i_bh * T * K
            # Prime output-available token for the deferred vector drain.
            sync_block_set("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            for i_t in tl.range(0, NT, loop_unroll_factor=1):
                t0 = i_t * BT
                p_ke = tl.make_block_ptr(ke + head_k + t0 * K, (BT, K), (K, 1),
                                         (0, 0), (BT, K), (1, 0))
                b_ke = tl.load(p_ke)
                p_kr = tl.make_block_ptr(kr + head_k + t0 * K, (K, BT), (1, K),
                                         (0, 0), (K, BT), (0, 1))
                b_kr = tl.load(p_kr)

                sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                p_hd = tl.make_block_ptr(Wh + o_hd0, (K, BV), (BV, 1),
                                         (0, 0), (K, BV), (1, 0))
                b_hd = tl.load(p_hd)
                p_qe = tl.make_block_ptr(Wh + o_qe0, (BT, K), (K, 1),
                                         (0, 0), (BT, K), (1, 0))
                b_qe = tl.load(p_qe)
                p_kh = tl.make_block_ptr(Wf + o_kh0, (BT, BV), (BV, 1),
                                         (0, 0), (BT, BV), (1, 0))
                tl.store(p_kh, tl.dot(b_ke, b_hd))
                p_af = tl.make_block_ptr(Araw + o_ar0, (BT, BT), (BT, 1),
                                         (0, 0), (BT, BT), (1, 0))
                tl.store(p_af, tl.dot(b_qe, b_kr).to(tl.bfloat16))
                sync_block_set("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                b_ow = tl.dot(b_qe, b_hd)

                p_inv = tl.make_block_ptr(
                    INVERSE + (i_bh * NT + i_t) * (BT * BT), (BT, BT), (BT, 1),
                    (0, 0), (BT, BT), (1, 0))
                b_ai = tl.load(p_inv)
                sync_block_wait("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                # Token 2 covers both r and the masked a0w store in the
                # single-head branch; prefetch a0w alongside r.
                p_r = tl.make_block_ptr(Wh + o_r0, (BT, K), (K, 1),
                                        (0, 0), (BT, K), (1, 0))
                b_r = tl.load(p_r)
                p_a0w = tl.make_block_ptr(Wh + o_a0, (BT, BT), (BT, 1),
                                          (0, 0), (BT, BT), (1, 0))
                b_a0w = tl.load(p_a0w)
                p_vnw = tl.make_block_ptr(Wh + o_vn0, (BT, K), (K, 1),
                                          (0, 0), (BT, K), (1, 0))
                tl.store(p_vnw, tl.dot(b_ai, b_r).to(tl.bfloat16))

                p_vn = tl.make_block_ptr(Wh + o_vn0, (BT, K), (K, 1),
                                         (0, 0), (BT, K), (1, 0))
                b_vn = tl.load(p_vn)
                p_d = tl.make_block_ptr(Wf + o_d0, (K, BV), (BV, 1),
                                        (0, 0), (K, BV), (1, 0))
                tl.store(p_d, tl.dot(b_kr, b_vn))
                sync_block_set("cube", "vector", 5, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                b_ow = tl.dot(b_a0w, b_vn, b_ow)
                p_ow = tl.make_block_ptr(Wf + o_o0, (BT, BV), (BV, 1),
                                         (0, 0), (BT, BV), (1, 0))
                tl.store(p_ow, b_ow)
                sync_block_set("cube", "vector", 6, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
        # Drain the compiler-inserted vector workspace tokens.
        sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        sync_block_wait("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)


# Rare-decay repair: heads whose chunk gate span exceeds the range of the
# factorised fast path are recomputed with the exact token recurrence. Safe
# heads return immediately after checking their per-chunk flags.
@triton.jit(do_not_specialize=["T"])
def _bf16_unsafe_head_repair_kernel(
    q, k, v, g, beta, SF, o, h0, ht, scale,
    T,
    H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, KP: tl.constexpr,
    V: tl.constexpr, BV: tl.constexpr, NT: tl.constexpr, REP: tl.constexpr,
    SQB: tl.constexpr, SQT: tl.constexpr, SQH: tl.constexpr, SQK: tl.constexpr,
    SKB: tl.constexpr, SKT: tl.constexpr, SKH: tl.constexpr, SKK: tl.constexpr,
    SVB: tl.constexpr, SVT: tl.constexpr, SVH: tl.constexpr, SVV: tl.constexpr,
    SGB: tl.constexpr, SGT: tl.constexpr, SGH: tl.constexpr,
    SBB: tl.constexpr, SBT: tl.constexpr, SBH: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr, STORE_FINAL_STATE: tl.constexpr,
):
    bh = tl.program_id(0)
    b, h = bh // H, bh % H
    i_hg = h // REP
    safe_count = 0.0
    for base in range(0, NT, 256):
        idx = base + tl.arange(0, 256)
        vals = tl.load(SF + bh * NT + idx, mask=idx < NT, other=0.0)
        safe_count += tl.sum(vals.to(tl.float32), axis=0)
    if safe_count == NT:
        return
    kk = tl.arange(0, KP)
    k_mask = kk < K
    for i_v in tl.range(0, (V + BV - 1) // BV, loop_unroll_factor=1):
        vv = i_v * BV + tl.arange(0, BV)
        v_mask = vv < V
        state = tl.zeros([KP, BV], dtype=tl.float32)
        if USE_INITIAL_STATE:
            p_h0 = (h0 + bh * K * V + kk[:, None] * V + vv[None, :])
            state += tl.load(p_h0, mask=k_mask[:, None] & v_mask[None, :],
                             other=0.0).to(tl.float32)
        for t in tl.range(0, T):
            b_g = tl.load(g + b * SGB + t * SGT + h * SGH).to(tl.float32)
            b_beta = tl.load(beta + b * SBB + t * SBT + h * SBH).to(tl.float32)
            b_k = tl.load(k + b * SKB + t * SKT + i_hg * SKH + kk * SKK,
                          mask=k_mask, other=0.0).to(tl.float32)
            b_q = tl.load(q + b * SQB + t * SQT + i_hg * SQH + kk * SQK,
                          mask=k_mask, other=0.0).to(tl.float32)
            b_v = tl.load(v + b * SVB + t * SVT + h * SVH + vv * SVV,
                          mask=v_mask, other=0.0).to(tl.float32)
            state = state * tl.exp(b_g)
            b_kh = tl.sum(state * b_k[:, None], axis=0)
            b_delta = (b_v - b_kh) * b_beta
            state = state + b_k[:, None] * b_delta[None, :]
            b_o = tl.sum(state * (b_q * scale)[:, None], axis=0)
            tl.store(o + (b * T + t) * H * V + h * V + vv,
                     b_o.to(o.dtype.element_ty), mask=v_mask)
        if STORE_FINAL_STATE:
            p_ht = (ht + bh * K * V + kk[:, None] * V + vv[None, :])
            tl.store(p_ht, state, mask=k_mask[:, None] & v_mask[None, :])

def repair_unsafe_heads(q, k, v, g, beta, sf, o, final_state,
                        initial_state, scale):
    """Recompute heads with out-of-range chunk decay from raw inputs."""
    B, T, Hg, K = q.shape
    H = v.shape[2]
    V = v.shape[-1]
    if sf is None or T == 0:
        return
    NT = triton.cdiv(T, 64)
    KP = triton.next_power_of_2(K)
    BV = 64
    grid = (B * H,)
    h0 = initial_state if initial_state is not None else o
    ht = final_state if final_state is not None else o
    fast_launch(_bf16_unsafe_head_repair_kernel, grid, 4, 2)(
        q, k, v, g, beta, sf, o, h0, ht, float(scale), T,
        H, Hg, K, KP, V, BV, NT, H // Hg,
        *q.stride(), *k.stride(), *v.stride(),
        *g.stride(), *beta.stride(),
        initial_state is not None, final_state is not None,
    )


__all__ = ["fused_scan_raw_ascend", "repair_unsafe_heads"]
