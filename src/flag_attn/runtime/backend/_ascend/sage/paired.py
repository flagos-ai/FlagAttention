# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Overlapped INT8 QK and FP16 PV for pairs of 128-query blocks."""

import torch
import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language.raw as tle_raw
import triton.language as tl
from triton.experimental.tle.raw import dialect

from . import include_dirs, normalize_output, source_key
from .._tle import _bind_compilation_translation

PIPE = tle.dsa.ascend.PIPE
_RAW_KEY = source_key("raw_softmax_paired.cpp")


def _softmax(name):
    @dialect(
        name="cann",
        file="raw_softmax_paired.cpp",
        extern_func_name=name,
        pipeline={"core": "vector", "pipe": "PIPE_V"},
        includes=include_dirs(),
        extra_buffers=(tl.uint8, 98304),
    )
    def op(*args):
        pass

    return op


_first = _softmax("sage_pair_first")
_update = _softmax("sage_pair_update")


@triton.jit
def _paired_product(q, k, s, N: tl.constexpr, D: tl.constexpr):
    # Two independent 128x128 INT32 tiles fit in L0C. A single 256x128
    # result occupies the whole buffer and serializes MMAD and writeback.
    r = tl.arange(0, 128)
    d = tl.arange(0, D)
    lo = tl.load(q + r[:, None] * D + d[None, :])
    hi = tl.load(q + (r[:, None] + 128) * D + d[None, :])
    for part in range(N // 128):
        col = part * 128 + tl.arange(0, 128)
        key = tl.load(k + col[:, None] * D + d[None, :])
        left = tl.dot(lo, tl.trans(key), out_dtype=tl.int32)
        tl.store(s + r[:, None] * N + col[None, :], left)
        right = tl.dot(hi, tl.trans(key), out_dtype=tl.int32)
        tl.store(s + (r[:, None] + 128) * N + col[None, :], right)


@triton.jit
def _merge_pair(
    result,
    partial,
    dest,
    prev,
    scale,
    use_prev,
    finish,
    L: tl.constexpr,
    D: tl.constexpr,
):
    # With 128 rows per Vector, a loop-carried [128, 128] FP32 accumulator
    # plus panel scratch exceeds UB. Use one per-core GM slot in strips.
    ROWS: tl.constexpr = 32
    offsets = tl.arange(0, ROWS)[:, None] * D + tl.arange(0, D)[None, :]
    for block in range(L // ROWS):
        frag = offsets + block * ROWS * D
        value = tl.load(result + frag)
        if use_prev:
            factor = tle.dsa.extract_slice(prev, [block * ROWS, 0], [ROWS, 8], [1, 1])
            value = value + tl.load(partial + frag) * tl.max(factor, 1)[:, None]
        if finish:
            norm = tle.dsa.extract_slice(scale, [block * ROWS], [ROWS], [1])
            tl.store(dest + frag, normalize_output(value, norm, dest.type.element_ty == tl.float16))
        else:
            tl.store(partial + frag, value)


@triton.jit
def _pv(p, v, c, M: tl.constexpr, N: tl.constexpr, D: tl.constexpr, R: tl.constexpr):
    r = tl.arange(0, M)
    d = tl.arange(0, D)
    acc = tl.zeros((M, D), tl.float32)
    for part in range(N // R):
        j = part * R + tl.arange(0, R)
        x = tl.load(p + r[:, None] * N + j[None, :])
        y = tl.load(v + j[:, None] * D + d[None, :])
        acc = tl.dot(x, y, acc=acc)
    tl.store(c + r[:, None] * D + d[None, :], acc)


@triton.jit
def _raw_prob(
    s,
    p,
    soff,
    kvscale,
    sq,
    maximum,
    total,
    step,
    L: tl.constexpr,
    N: tl.constexpr,
):
    # Take the GM base addresses before adding byte offsets. Converting
    # a derived pointer to uint64 can drop its memref offset on this target.
    sb = s.to(tl.uint64) + soff.to(tl.uint64) * 4
    pb = p.to(tl.uint64) + soff.to(tl.uint64) * 2
    sk = tl.load(kvscale + tl.arange(0, N // 64)) * sq
    alpha = tl.full((L, 8), 0.0, tl.float32)
    scale = tl.reshape(tl.broadcast_to(sk[:, None], (N // 64, 64)), (N,))
    if step == 0:
        maximum, total, alpha = tle_raw.call(_first, [sb, pb, scale, maximum, total, alpha], output_indices=[3, 4, 5])
    else:
        maximum, total, alpha = tle_raw.call(_update, [sb, pb, scale, maximum, total, alpha], output_indices=[3, 4, 5])
    return maximum, total, alpha


@triton.jit
def _sage_paired(
    q,
    k,
    v,
    qs,
    ks,
    o,
    s,
    p,
    c,
    lse,
    T,
    K,
    G,
    SAVE_LSE: tl.constexpr,
    WORK,
    GRID: tl.constexpr,
    RAW_KEY: tl.constexpr,
):
    D: tl.constexpr = 128
    M: tl.constexpr = 256
    N: tl.constexpr = 1024
    # Process a strided list of Q pairs, pipelining across head boundaries.
    group = tl.program_id(0)
    steps = K // N
    count = tl.cdiv(WORK - group, GRID) * steps
    L: tl.constexpr = M // 2
    # Slot i uses events i (scores), 2+i (probabilities), 4+i (PV) and
    # 6+i (PV consumed). The two initial credits are drained on Cube exit.
    with tle.scope(core_mode="cube"):
        for it in range(count + 1):
            if it < count:
                slot = it % 2
                job = (group + (it // steps) * GRID).to(tl.int64)
                h = job // (T // M) // G
                step = it % steps
                _paired_product(q + job * M * D, k + (h * K + step * N) * D, s + (group * 2 + slot) * M * N, N, D)
                tle.dsa.ascend.sync_block_set("cube", "vector", slot, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            if it > 0:
                old = it - 1
                b = old % 2
                prev_job = (group + (old // steps) * GRID).to(tl.int64)
                prev_h = prev_job // (T // M) // G
                tle.dsa.ascend.sync_block_wait("vector", "cube", 2 + b, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                tle.dsa.ascend.sync_block_wait("vector", "cube", 6 + b, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
                _pv(
                    p + (group * 2 + b) * M * N,
                    v + (prev_h * K + (old % steps) * N) * D,
                    c + (group * 2 + b) * M * D,
                    M,
                    N,
                    D,
                    256,
                )
                tle.dsa.ascend.sync_block_set("cube", "vector", 4 + b, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
        tle.dsa.ascend.sync_block_wait("vector", "cube", 6, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
        tle.dsa.ascend.sync_block_wait("vector", "cube", 7, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
    with tle.scope(core_mode="vector"):
        sub = tle.dsa.ascend.sub_vec_id()
        tle.dsa.ascend.sync_block_set("vector", "cube", 6, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
        tle.dsa.ascend.sync_block_set("vector", "cube", 7, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
        maximum = tl.full((L, 8), -float("inf"), tl.float32)
        total = tl.zeros((L, 8), tl.float32)
        prev = tl.zeros((L, 8), tl.float32)
        scale = tl.full((L,), 1.0, tl.float32)
        partial = c + ((2 * GRID + group) * M + sub * L) * D
        for it in range(count):
            job = (group + (it // steps) * GRID).to(tl.int64)
            h = job // (T // M) // G
            # QS includes log2(e). Convert back to the natural exponential here.
            sq = tl.load(qs + job * 2 + sub) * 0.6931471805599453
            step = it % steps
            slot = it % 2
            soff = ((group * 2 + slot) * M + sub * L) * N
            tle.dsa.ascend.sync_block_wait("cube", "vector", slot, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            key_scales = ks + (h * K + step * N) // 64
            maximum, new_total, alpha = _raw_prob(s, p, soff, key_scales, sq, maximum, total, step, L, N)
            tle.dsa.ascend.sync_block_set("vector", "cube", 2 + slot, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            if it > 0:
                b = (it - 1) % 2
                prev_job = (group + ((it - 1) // steps) * GRID).to(tl.int64)
                dest = o + (prev_job * M + sub * L) * D
                tle.dsa.ascend.sync_block_wait("cube", "vector", 4 + b, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                tile = c + ((group * 2 + b) * M + sub * L) * D
                _merge_pair(tile, partial, dest, prev, scale, (it - 1) % steps != 0, step == 0, L, D)
                tle.dsa.ascend.sync_block_set("vector", "cube", 6 + b, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
            # PV lags QK by one panel. Save its rescaling factor and normalizer
            # before the next panel overwrites the running softmax state.
            prev = alpha
            total = new_total
            scale = tl.max(new_total, 1)
            if SAVE_LSE:
                if step == steps - 1:
                    value = (tl.max(maximum, 1) + tl.log(scale)) * 1.4426950408889634
                    tl.store(lse + job * M + sub * L + tl.arange(0, L), value)
        last = (count - 1) % 2
        last_job = (group + ((count - 1) // steps) * GRID).to(tl.int64)
        dest = o + (last_job * M + sub * L) * D
        tle.dsa.ascend.sync_block_wait("cube", "vector", 4 + last, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
        tile = c + ((group * 2 + last) * M + sub * L) * D
        _merge_pair(tile, partial, dest, prev, scale, steps > 1, True, L, D)
        tle.dsa.ascend.sync_block_set("vector", "cube", 6 + last, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)


_bind_compilation_translation(_sage_paired, "_sage_paired")


def paired_forward(q, k, v, qs, ks, out, lse, cores):
    t, w = q.shape[2], k.shape[2]
    work = q.numel() // (256 * 128)
    grid = min(work, cores)
    scores = torch.empty((grid, 2, 256, 1024), dtype=torch.int32, device=q.device)
    probs = torch.empty_like(scores, dtype=torch.float16)
    products = torch.empty((grid, 3, 256, 128), dtype=torch.float32, device=q.device)
    _sage_paired[(grid,)](
        q,
        k,
        v,
        qs,
        ks,
        out,
        scores,
        probs,
        products,
        lse,
        t,
        w,
        q.shape[1] // k.shape[1],
        lse is not None,
        work,
        grid,
        _RAW_KEY,
        use_bytecode=False,
        disable_auto_inject_block_sync=True,
        enable_fp_fusion=False,
    )
