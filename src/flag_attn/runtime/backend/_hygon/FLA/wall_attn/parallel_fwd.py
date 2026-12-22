# SPDX-License-Identifier: MIT
# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
# Copyright 2026 FlagOS Contributors
# See src/flag_attn/FLA/wall_attn/parallel.py for the MIT notice and upstream credits.

from functools import lru_cache
from threading import local

import torch
import triton
import triton.language as tl

RCP_LN2 = 1.4426950216


@triton.jit
def gate_block_sums(Gate, Sums, T, NC: tl.constexpr):
    block, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    t = block * 256 + tl.arange(0, 256)
    d = tile * 16 + tl.arange(0, 16)
    offsets = (t[:, None] * 8 + head) * 64 + d[None, :]
    g = tl.load(Gate + offsets, t[:, None] < T, other=0).to(tl.float32)
    tl.store(Sums + (head * NC + block) * 64 + d, tl.sum(g, 0))


@triton.jit
def gate_prefix(Gate, Sums, Prefix, T, NC: tl.constexpr, NP: tl.constexpr,
                SCALE: tl.constexpr):
    block, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    t = block * 256 + tl.arange(0, 256)
    d = tile * 32 + tl.arange(0, 32)
    earlier = tl.arange(0, NP)
    block_sums = tl.load(
        Sums + (head * NC + earlier[:, None]) * 64 + d[None, :],
        earlier[:, None] < block, other=0,
    )
    carry = tl.sum(block_sums, 0)
    offsets = (t[:, None] * 8 + head) * 64 + d[None, :]
    g = tl.load(Gate + offsets, t[:, None] < T, other=0).to(tl.float32)
    p = (tl.cumsum(g, 0) + carry[None, :]) * SCALE
    dest = (head * T + t[:, None]) * 64 + d[None, :]
    tl.store(Prefix + dest, p, t[:, None] < T)


def _unsupported_runtime():
    if triton.__version__ == "3.7.0":
        return False
    try:
        from flagtree import _flagprism
        from triton.runtime.jit import DistributedRtContext
    except ImportError:
        return True
    return _flagprism._registered_components() or DistributedRtContext().is_lite_mode


def _launcher_reuse_allowed():
    try:
        from triton.runtime import _async_compile

        runtime = triton.knobs.runtime
        return not (
            torch.compiler.is_compiling()
            or torch._C._are_functorch_transforms_active()
            or torch.is_autocast_enabled()
            or runtime.interpret
            or runtime.debug
            or runtime.override_arch
            or runtime.jit_cache_hook
            or runtime.jit_post_compile_hook
            or triton.knobs.compilation.instrumentation_mode
            or _async_compile.active_mode.get() is not None
            or _unsupported_runtime()
            or torch.cuda.is_current_stream_capturing()
        )
    except (ImportError, AttributeError):
        return False


@triton.jit
def short_gate_scan(Gate, Prefix, T: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr, SCALE: tl.constexpr):
    d = tl.program_id(0) * BD + tl.arange(0, BD)
    head = tl.program_id(1)
    t = tl.arange(0, BT)
    offset = (t[:, None] * 8 + head) * 64 + d[None, :]
    gate = tl.load(Gate + offset, t[:, None] < T, other=0.).to(tl.float32)
    dest = (head * T + t[:, None]) * 64 + d[None, :]
    tl.store(Prefix + dest, tl.cumsum(gate, 0) * SCALE, t[:, None] < T)


@triton.jit
def summarize_history(K, V, Prefix, Floors, Sums, T, NC: tl.constexpr, H: tl.constexpr):
    # The grid excludes partial blocks, so these loads need no mask.
    b, hq = tl.program_id(0), tl.program_id(1)
    t = b * 256 + tl.arange(0, 256)
    d = tl.arange(0, 64)
    h = hq // (8 // H)
    kv = (t[:, None] * H + h) * 64 + d[None, :]
    p = tl.load(Prefix + (hq * T + t[:, None]) * 64 + d[None, :])
    k = tl.load(K + kv).to(tl.float32)
    valid = (tl.abs(k) <= 8.) & (tl.abs(p) < float("inf"))
    floor = tl.min(tl.where(valid, p, -float("inf")), 0)
    tl.store(Floors + (hq * NC + b) * 64 + d, floor)
    if hq % (8 // H) == 0:
        values = tl.load(V + kv).to(tl.float32)
        tl.store(Sums + (h * NC + b) * 64 + d, tl.sum(values, 0))


@triton.jit
def _online_softmax(scores, values, maximum, denom, acc):
    new_max = tl.maximum(maximum, tl.max(scores, 1))
    safe_max = tl.where(new_max == -float("inf"), 0., new_max)
    rescale = tl.exp2(maximum - safe_max)
    weights = tl.exp2(scores - safe_max[:, None])
    denom = denom * rescale + tl.sum(weights, 1)
    acc = acc * rescale[:, None] + tl.dot(weights.to(values.dtype), values)
    return new_max, denom, acc


@triton.jit
def _dense_attention(Q, K, V, Out, Prefix, scale, Floors, Sums,
                     T, H: tl.constexpr, BT: tl.constexpr):
    BS: tl.constexpr = 32
    LOG2E: tl.constexpr = 1.4426950216
    # Schedule the longest histories first to balance work across tiles.
    pid = tl.program_id(0)
    tile, hq = tl.cdiv(T, BT) - 1 - pid // 8, pid % 8
    h = hq // (8 // H)
    first = tile * BT
    rows = first + tl.arange(0, BT)
    d = tl.arange(0, 64)
    qo = (rows[:, None] * 8 + hq) * 64 + d[None, :]
    q = tl.load(Q + qo, rows[:, None] < T, other=0.)
    Prefix += hq * T * 64
    pq = tl.load(Prefix + rows[:, None] * 64 + d[None, :], rows[:, None] < T, other=0.)
    # Anchoring at the first query keeps later prefixes out of earlier scores.
    ref = tl.load(Prefix + first * 64 + d)
    qt = (q.to(tl.float32) * tl.exp2(pq - ref[None, :])).to(q.dtype)
    acc = tl.zeros((BT, 64), tl.float32)
    maximum = tl.full((BT,), -float("inf"), tl.float32)
    denom = tl.zeros((BT,), tl.float32)
    start = 0
    if Floors is not None:
        # For |K| <= 8, these cutoffs force the rescaled keys to round to zero.
        # Each zero logit still adds V to the numerator and 1 to the denominator.
        cutoff: tl.constexpr = -30. if K.dtype.element_ty == tl.float16 else -139.
        nc = tl.cdiv(T, 256)
        total = tl.zeros((64,), tl.float32)
        active = first >= 256
        while active:
            floor = tl.load(Floors + (hq * nc + start // 256) * 64 + d)
            zero = tl.min(((ref - floor) <= cutoff).to(tl.int32), 0) != 0
            if zero:
                total += tl.load(Sums + (h * nc + start // 256) * 64 + d)
                start += 256
            active = zero & (start + 256 <= first)
        maximum = tl.where(start > 0, 0., maximum)
        denom += start
        acc += total[None, :]

    for pos in range(start, first, BS):
        cols = pos + tl.arange(0, BS)
        kv = (cols[:, None] * H + h) * 64 + d[None, :]
        pk = tl.load(Prefix + cols[:, None] * 64 + d[None, :])
        k = tl.load(K + kv)
        values = tl.load(V + kv)
        kt = (k.to(tl.float32) * tl.exp2(ref[None, :] - pk)).to(k.dtype)
        scores = tl.dot(qt, tl.trans(kt)) * scale * LOG2E
        maximum, denom, acc = _online_softmax(scores, values, maximum, denom, acc)

    for pos in range(first, min(first + BT, T), BS):
        cols = pos + tl.arange(0, BS)
        valid = cols[:, None] < T
        kv = (cols[:, None] * H + h) * 64 + d[None, :]
        local = tl.load(Prefix + pos * 64 + d)
        pk = tl.load(Prefix + cols[:, None] * 64 + d[None, :], valid, other=0.)
        k = tl.load(K + kv, valid, other=0.)
        values = tl.load(V + kv, valid, other=0.)
        q_local = q.to(tl.float32) * tl.exp2(tl.minimum(pq - local[None, :], 0.))
        k_local = k.to(tl.float32) * tl.exp2(tl.minimum(local[None, :] - pk, 110.))
        scores = tl.dot(q_local, tl.trans(k_local)) * scale * LOG2E
        allowed = (rows[:, None] >= cols[None, :]) & (cols[None, :] < T)
        scores = tl.where(allowed, scores, -float("inf"))
        maximum, denom, acc = _online_softmax(scores, values, maximum, denom, acc)
    tl.store(Out + qo, acc / denom[:, None], rows[:, None] < T)


def _use_summary(t, dtype):
    return (t >= 2048 and dtype == torch.float16) or t >= 4096


def can_launch(short, t, dtype):
    if triton.__version__ not in ("3.6.0", "3.7.0") or not _launcher_reuse_allowed():
        return False
    scans = (short_gate_scan,) if short else (gate_block_sums, gate_prefix)
    if _use_summary(t, dtype):
        scans += (summarize_history,)
    return all(callable(getattr(kernel, "run", None)) and not getattr(kernel, "pre_run_hooks", True)
               for kernel in (*scans, _dense_attention))


@lru_cache(maxsize=32)
def _launchers(device, dtype, t, h, short):
    q = torch.empty((1, t, 8, 64), device=device, dtype=dtype)
    k = torch.empty((1, t, h, 64), device=device, dtype=dtype)
    prefix = torch.empty((8, t, 64), device=device, dtype=torch.float32)
    summary = floors = values = None

    if short:
        block = triton.next_power_of_2(t)
        bd = 8 if block <= 512 else 4
        scan_grid = (64 // bd, 8, 1)
        scan_args = (t, block, bd, RCP_LN2)
        scan = short_gate_scan.run(q, prefix, *scan_args, grid=scan_grid,
                                   warmup=True, num_warps=8, num_stages=1)
        gather = None
    else:
        nc = triton.cdiv(t, 256)
        sums = torch.empty((8, nc, 64), device=device, dtype=torch.float32)
        grid = (nc, 8, 4)
        gather = gate_block_sums.run(q, sums, t, nc, grid=grid, warmup=True, num_warps=4)[grid]
        scan_grid = (nc, 8, 2)
        scan_args = (t, nc, triton.next_power_of_2(nc), RCP_LN2)
        scan = gate_prefix.run(q, sums, prefix, *scan_args, grid=scan_grid,
                               warmup=True, num_warps=4, num_stages=1)

        if _use_summary(t, dtype):
            floors = sums
            values = torch.empty((h, nc, 64), device=device, dtype=torch.float32)
            summary_grid = (t // 256, 8, 1)
            summary = summarize_history.run(
                k, k, prefix, floors, values, t, nc, h, grid=summary_grid, warmup=True, num_warps=4,
            )[summary_grid]

    bt = 128 if t >= 4096 and dtype == torch.bfloat16 else 64
    warps = 2 if not short and dtype == torch.float16 else 4
    grid = (triton.cdiv(t, bt) * 8, 1, 1)
    meta = (t, h, bt)
    attn = _dense_attention.run(q, k, k, q, prefix, 0.125, floors, values, *meta,
                                grid=grid, warmup=True, num_warps=warps, num_stages=1)
    return gather, scan[scan_grid], scan_args, summary, attn[grid], meta


_workspace = local()


def _plan(q, h, short, stream):
    """Retain one stream-local set of scratch buffers per host thread."""
    t = q.shape[1]
    key = (q.device, stream, q.dtype, t, h)
    if getattr(_workspace, "key", None) != key:
        gather, scan, scan_args, summary, attention, meta = _launchers(q.device, q.dtype, t, h, short)
        prefix = torch.empty((8, t, 64), device=q.device, dtype=torch.float32)
        chunks = values = None
        if gather is not None:
            nc = triton.cdiv(t, 256)
            chunks = prefix.new_empty((8, nc, 64))
            if summary is not None:
                values = prefix.new_empty((h, nc, 64))
        _workspace.state = (gather, scan, scan_args, summary, attention, meta, prefix, chunks, values)
        _workspace.key = key
    return _workspace.state


def dense_forward(q, k, v, g, scale, *, short):
    t, h = q.shape[1], k.shape[2]
    stream = triton.runtime.driver.active.get_current_stream(q.device.index)
    gather, scan, scan_args, summary, attention, meta, p, chunks, values = _plan(q, h, short, stream)
    floors = None
    if gather is None:
        scan(g, p, *scan_args, stream=stream)
    else:
        nc = chunks.shape[1]
        gather(g, chunks, t, nc, stream=stream)
        scan(g, chunks, p, *scan_args, stream=stream)
        if summary is not None:
            # Same-stream ordering lets floors overwrite the sums after the scan.
            floors = chunks
            summary(k, v, p, floors, values, t, nc, h, stream=stream)
    out = torch.empty_like(q)
    attention(q, k, v, out, p, scale, floors, values, *meta, stream=stream)
    return out
