# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused Ascend stage kernels and host wrappers for the GDN v1 fast path."""

from __future__ import annotations

import os
import sys
import threading
import weakref
from collections import OrderedDict
from enum import Enum

import torch
import triton
import triton.language as tl

from .fast_launch import fast_launch
from .kernel_opt_ascend import (
    _fold_headfirst_stride_trim_aligned_kernel,
    _fold_headfirst_stride_trim_aligned_slice_kernel,
    _pick_pow2_batch,
)


@triton.jit(do_not_specialize=["T"])
def _factor_headfirst_safe_kernel(
    g, beta, g_cum, g1, sf, e1, b1, be1, w1, T,
    H: tl.constexpr, BT: tl.constexpr, BH: tl.constexpr,
    FACTOR_T: tl.constexpr, NT: tl.constexpr,
    SGB: tl.constexpr, SGT: tl.constexpr, SGH: tl.constexpr,
    SBB: tl.constexpr, SBT: tl.constexpr, SBH: tl.constexpr,
    WRITE_G_CUM: tl.constexpr = True,
    RAW_LEGACY: tl.constexpr = False,
):
    i_c, i_bht = tl.program_id(0), tl.program_id(1)
    n_h_tiles: tl.constexpr = tl.cdiv(H, BH)
    i_b = i_bht // n_h_tiles
    i_h0 = (i_bht % n_h_tiles) * BH
    rt = i_c * BT + tl.arange(0, BT)
    rh = i_h0 + tl.arange(0, BH)
    mask = (rt[:, None] < T) & (rh[None, :] < H)
    g_offset = i_b * SGB + rt[:, None] * SGT + rh[None, :] * SGH
    beta_offset = i_b * SBB + rt[:, None] * SBT + rh[None, :] * SBH
    b_g = tl.load(g + g_offset, mask=mask, other=0.0).to(tl.float32)
    b_gc = tl.cumsum(b_g, axis=0)
    b_e = tl.exp(b_gc)
    b_beta = tl.load(beta + beta_offset, mask=mask, other=0.0).to(tl.float32)
    # Per-token decay to chunk end, formed directly from the gate difference
    # so strong cumulative decay cannot underflow a denominator or overflow.
    rt_local = tl.arange(0, BT)
    last_gc = tl.sum(
        tl.where(rt_local[:, None] == BT - 1, b_gc, 0.0), axis=0,
    )
    b_abs = tl.max(tl.abs(b_gc), axis=0)
    if RAW_LEGACY:
        b_w = tl.exp(tl.minimum(-b_gc, 80.0))
    elif tl.max(b_abs, axis=0) < 60.0:
        b_last = tl.exp(last_gc)
        b_w = b_last[None, :] / tl.maximum(b_e, 1e-30)
    else:
        b_w = tl.exp(last_gc[None, :] - b_gc)
    gc_dst = i_b * T * H + rt[:, None] * H + rh[None, :]
    factor_dst = i_b * H * FACTOR_T + rh[None, :] * FACTOR_T + rt[:, None]
    if WRITE_G_CUM:
        tl.store(g_cum + gc_dst, b_gc, mask=mask)
    tl.store(g1 + factor_dst, b_gc, mask=mask)
    if RAW_LEGACY:
        safe = (b_abs < 40.0).to(tl.float32)
    else:
        safe = (b_abs < 60.0).to(tl.float32)
    tl.store(sf + (i_b * H + rh) * NT + i_c, safe, mask=rh < H)
    tl.store(e1 + factor_dst, b_e, mask=mask)
    tl.store(b1 + factor_dst, b_beta, mask=mask)
    tl.store(be1 + factor_dst, b_beta * b_e, mask=mask)
    tl.store(w1 + factor_dst, b_w, mask=mask)


def _head_factors(buf, shape, device):
    """Padded per-head factor rows: e1, wfac/rfac, b1, be1, g1."""
    if buf is None:
        buf = {}
    if "head_factors" not in buf:
        # Publish the group only after all allocations succeed.
        buf["head_factors"] = tuple(
            torch.empty(shape, dtype=torch.float32, device=device) for _ in range(5)
        )
    return buf["head_factors"]


_SMALL_FOLD_PROGRAMS = 64
_STRIDED_MIN_JOBS = 64
_STRIDED_LARGE_JOBS = 512
_FOLD_WARPS = int(os.environ.get("FLAG_ATTN_ASCEND_GDN_F_WARPS", "4"))
_FOLD_STAGES = int(os.environ.get("FLAG_ATTN_ASCEND_GDN_F_STAGES", "2"))


class AscendRoute(str, Enum):
    """Single source of truth for the Ascend GDN forward route."""

    WIDE256 = "wide256"
    FP16_SAFE_SCAN = "fp16_safe_scan"
    BF16_RAW_SCAN = "bf16_raw_scan"
    LEGACY = "legacy"


_FAST_ROUTES = frozenset({
    AscendRoute.FP16_SAFE_SCAN,
    AscendRoute.BF16_RAW_SCAN,
})


def _ascend_route_uses_fast_path(route: AscendRoute) -> bool:
    return route in _FAST_ROUTES


def _ascend_route_uses_strided_layout(route: AscendRoute) -> bool:
    return route in _FAST_ROUTES


def strided_fold_supported(
    B: int,
    T: int,
    H: int,
    Hg: int,
    K: int,
    V: int,
    dtype,
    cu_seqlens,
    chunk_size: int,
) -> bool:
    """Return True when the stride-aware fold is the preferred choice here."""
    if cu_seqlens is not None or int(chunk_size) != 64:
        return False
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    if T < 64 or K != V or not (0 < K <= 128) or H % Hg != 0:
        return False
    nc = (T + 63) // 64
    jobs = B * nc * H
    if jobs < _STRIDED_MIN_JOBS:
        return False
    if T >= 2048 and jobs > _SMALL_FOLD_PROGRAMS:
        return True
    if nc * H <= _SMALL_FOLD_PROGRAMS:
        return True
    return jobs >= _STRIDED_LARGE_JOBS

# Scratch is private to one submitting thread and stream. Different streams
# can execute concurrently, and different host threads can interleave stages
# on the same stream. A process-wide LRU cap retires the oldest entry across
# thread pools; a cross-stream victim's device is synchronized before its
# buffers are released.
_SCRATCH_LIMIT = 8
_scratch_lock = threading.Lock()
_scratch_local = threading.local()
_scratch_pools: weakref.WeakSet[_ScratchPool] = weakref.WeakSet()
_scratch_clock = 0


def _sync_scratch_devices(keys) -> None:
    for dev in {key[8] for key in keys}:
        torch.npu.synchronize(device=dev)


class _Scratch(dict):
    """Lazily materialise only the buffers a route actually reads or writes."""
    __slots__ = ("_allocators",)

    def __init__(self, B, T, H, K, V, dtype, device):
        super().__init__()
        fold_dtype = fold_dtype_for(dtype)
        shapes = {
            "ke": ((B, T, H, K), fold_dtype),
            "kr": ((B, T, H, K), fold_dtype),
            "w": ((B, T, H, K), dtype),
        }
        self._allocators = {
            name: (lambda shape=shape, ty=ty: torch.empty(shape, dtype=ty, device=device))
            for name, (shape, ty) in shapes.items()
        }

    def __missing__(self, key):
        allocate = self._allocators.get(key)
        if allocate is None:
            raise KeyError(key)
        value = allocate()
        self[key] = value
        return value


class _ScratchPool:
    __slots__ = ("__weakref__", "entries", "stamps")

    def __init__(self):
        self.entries: OrderedDict[tuple, dict] = OrderedDict()
        self.stamps: dict[tuple, int] = {}

    def __del__(self):
        entries = getattr(self, "entries", None)
        if entries and not sys.is_finalizing():
            try:
                _sync_scratch_devices(list(entries))
            except Exception:  # noqa: BLE001, S110
                pass


_OFF_VALUES = {"0", "false", "off", "no"}
_SCRATCH_ENABLED = (
    os.environ.get("FLAG_ATTN_ASCEND_GDN_SCRATCH", "1").lower() not in _OFF_VALUES
)

def fold_dtype_for(dtype: torch.dtype) -> torch.dtype:
    if dtype == torch.float16:
        return torch.float32
    return dtype


def _scratch_enabled() -> bool:
    # The graph allocator must own scratch referenced by the captured kernels.
    return _SCRATCH_ENABLED and not torch.npu.is_current_stream_capturing()


def _fast_scratch(B, T, H, K, V, BT, dtype, device) -> dict:
    global _scratch_clock
    stream = torch.npu.current_stream(device).npu_stream
    fdtype = fold_dtype_for(dtype)
    key = (B, T, H, K, V, BT, dtype, fdtype, device, stream)
    with _scratch_lock:
        pool = getattr(_scratch_local, "pool", None)
        if pool is None:
            pool = _ScratchPool()
            _scratch_local.pool = pool
            _scratch_pools.add(pool)
        ent = pool.entries.get(key)
        if ent is not None:
            pool.entries.move_to_end(key)
            _scratch_clock += 1
            pool.stamps[key] = _scratch_clock
            return ent
    ent = _Scratch(B, T, H, K, V, dtype, device)
    victims = []
    with _scratch_lock:
        while True:
            pools = [p for p in list(_scratch_pools) if p.entries]
            if sum(len(p.entries) for p in pools) < _SCRATCH_LIMIT:
                break
            victim_pool = min(
                pools,
                key=lambda p: min(p.stamps.get(k, 0) for k in p.entries),
            )
            old_key = min(
                victim_pool.entries,
                key=lambda k: victim_pool.stamps.get(k, 0),
            )
            old_ent = victim_pool.entries.pop(old_key)
            victim_pool.stamps.pop(old_key, None)
            victims.append((old_key, old_ent))
        pool.entries[key] = ent
        _scratch_clock += 1
        pool.stamps[key] = _scratch_clock
    for old_key, _ in victims:
        if old_key[8] != device or old_key[9] != stream:
            torch.npu.synchronize(device=old_key[8])
    return ent


def clear_scratch_cache() -> None:
    """Drop the scratch pool (e.g. before releasing the device)."""
    with _scratch_lock:
        entries = []
        for pool in list(_scratch_pools):
            entries.extend(pool.entries.items())
            pool.entries.clear()
            pool.stamps.clear()
    if entries:
        _sync_scratch_devices(key for key, _ in entries)


def _fold_config() -> tuple[int, int]:
    return _FOLD_WARPS, _FOLD_STAGES


def fold_headfirst_strided_trim(g, q, k, v, beta, chunk_size,
                                chunk_major=False,
                                precompute_kkt=False, need_g_cum=True):
    """v1 fold trim: write only k_e/k_r plus the fp32 factor buffers.

    Returns ``(g_cum, ke, kr, ctx)`` with
    ``ctx = (q, v, e1, b1, factor_t, rep, g1, sf)``; the fused Raw scan
    recomputes qe/vb from q/v and those factors. ``chunk_major`` selects the
    contiguous ``[B,H,T,K]`` layout; sliced precompute appends its local KKT
    result.
    """
    B, T, Hg, K = q.shape
    H, V = beta.shape[-1], v.shape[-1]
    BT = int(chunk_size)
    NC = triton.cdiv(T, BT)
    # Wider head tile fills the vector lanes of the serial time-axis cumsum:
    # H>=64 uses one 64-head tile (e.g. H=96 -> 2 tiles instead of 6), while
    # H<64 keeps the original 16-head tile.  Per-head arithmetic order is
    # unchanged because every head is an independent cumsum column.
    BH = 64 if H >= 64 else 16
    factor_t = max(triton.cdiv(T, 32) * 32, triton.cdiv(T, int(chunk_size)) * int(chunk_size))
    factor_shape = (B, H, factor_t)
    fdtype = fold_dtype_for(q.dtype)
    g_cum = (torch.empty(B, T, H, dtype=torch.float32, device=g.device)
             if need_g_cum else None)
    scratch = _scratch_enabled()
    if scratch:
        buf = _fast_scratch(B, T, H, K, V, BT, q.dtype, q.device)
        if chunk_major:
            ke = buf["ke"].view(B, H, T, K)
            kr = buf["kr"].view(B, H, T, K)
        else:
            ke, kr = buf["ke"], buf["kr"]
    else:
        out_shape = (B, H, T, K) if chunk_major else (B, T, H, K)
        ke = torch.empty(out_shape, dtype=fdtype, device=q.device)
        kr = torch.empty(out_shape, dtype=fdtype, device=q.device)
        buf = None
    e1, w1, b1, be1, g1 = _head_factors(buf, factor_shape, g.device)
    if buf is not None:
        sf = buf.get("safe_flag")
        if sf is None or tuple(sf.shape) != (B, NC, H):
            sf = torch.empty((B, NC, H), dtype=torch.float32, device=g.device)
            buf["safe_flag"] = sf
    else:
        sf = torch.empty((B, NC, H), dtype=torch.float32, device=g.device)
    warps, stages = _fold_config()
    fast_launch(_factor_headfirst_safe_kernel, (NC, B * triton.cdiv(H, BH)), warps, stages)(
        g, beta, g_cum if need_g_cum else g1, g1, sf, e1, b1, be1, w1, T,
        H, BT, BH, factor_t, NC, *g.stride(), *beta.stride(), need_g_cum, True,
    )
    kkt_pre = False
    batch = _pick_pow2_batch(
        NC, 4
    )
    if (
        precompute_kkt
        and chunk_major
        and scratch
    ):
        bh_total = B * H
        # Keep <=72 MiB of live ke/kr + L_full per interleaved slice so
        # KKT reads the freshly written bf16 folds from L2.
        live_per_head = 2 * T * K * ke.element_size() + NC * BT * BT * 4
        live_total = bh_total * live_per_head
        if live_total > (72 << 20):
            from .fused_scan_ascend import (
                _fold_kkt_resident_kernel,
                _kkt_blocks_chunk_aligned_slice_kernel,
                tle,
            )
            L_full = torch.empty(
                (B, H, NC, BT, BT), dtype=torch.float32, device=q.device,
            )
            kkt_batch = _pick_pow2_batch(
                NC,
                8,
            )
            want = max(
                1,
                (live_total + (72 << 20) - 1) // (72 << 20),
            )
            slices = 1
            while (
                slices < want
                and slices * 2 <= bh_total
                and bh_total % (slices * 2) == 0
            ):
                slices *= 2
            slice_bh = bh_total // slices
            slice_live = slice_bh * live_per_head
            # Resident overlap needs NC divisible by 8 (batch=4, kkt_batch=8)
            # and keeps each slice <=56 MiB so two in-flight slices fit in L2.
            overlap_capable = (
                hasattr(tle, "scope")
                and BT == 64 and K == 128 and batch == 4 and kkt_batch == 8
                and ke.dtype == torch.bfloat16 and k.stride(-1) == 1
            )
            # Subdivide along exact head divisors until two slices fit the
            # 56 MiB overlap budget; otherwise keep non-resident slices.
            if overlap_capable and slices > 2 and slice_live > (56 << 20):
                cand_slices = slices
                while (
                    cand_slices * 2 <= bh_total
                    and bh_total % (cand_slices * 2) == 0
                ):
                    cand_slices *= 2
                    cand_bh = bh_total // cand_slices
                    cand_live = cand_bh * live_per_head
                    if cand_live <= (56 << 20):
                        slices = cand_slices
                        slice_bh = cand_bh
                        slice_live = cand_live
                        break
            overlap = (
                overlap_capable and slices > 2 and slice_live <= (56 << 20)
            )
            resident = None
            if overlap:
                resident = fast_launch(
                    _fold_kkt_resident_kernel, (slice_bh, NC // batch),
                    warps, stages,
                    extra_options={
                        "disable_auto_inject_block_sync": True,
                    },
                )
            if overlap and resident is not None:
                resident(
                    k, w1, be1, ke, kr, L_full, T,
                    H, Hg, K, V, NC, BT, factor_t, *k.stride(),
                    batch, slice_bh, slices,
                )
            else:
                for s in range(slices):
                    bh0 = s * slice_bh
                    fast_launch(
                        _fold_headfirst_stride_trim_aligned_slice_kernel,
                        (NC // batch, slice_bh),
                        warps,
                        stages,
                    )(
                        k, w1, be1, ke, kr, T,
                        H, Hg, K, V, BT, factor_t, *k.stride(),
                        bh0, batch, chunk_major, False, False,
                    )
                    fast_launch(
                        _kkt_blocks_chunk_aligned_slice_kernel,
                        (slice_bh, NC // kkt_batch),
                        4,
                        2,
                    )(
                        ke, kr, L_full, T,
                        K, NC, BT, kkt_batch, bh0,
                    )
            kkt_pre = True
    if not kkt_pre:
        fast_launch(
            _fold_headfirst_stride_trim_aligned_kernel,
            (NC // batch, B * H),
            warps,
            stages,
        )(
            k, w1, be1, ke, kr, T,
            H, Hg, K, V, BT, factor_t, *k.stride(), batch, chunk_major,
            False,
        )
    ctx = (q, v, e1, b1, factor_t, H // Hg, g1, sf)
    if kkt_pre:
        ctx += (L_full,)
    return g_cum, ke, kr, ctx

def _launch_factor_headfirst_safe(g, beta, g_cum, g1, sf, e1, b1, be1, w1,
                                  T, H, BT, factor_t):
    """Launch the baseline head-tiled FP32 factor kernel (unchanged grid)."""
    B = g.shape[0]
    BH = 16
    NC = triton.cdiv(T, BT)
    warps, stages = _fold_config()
    write_g_cum = g_cum is not None
    fast_launch(
        _factor_headfirst_safe_kernel, (NC, B * triton.cdiv(H, BH)),
        warps, stages,
    )(
        g, beta, g_cum if write_g_cum else g1, g1, sf, e1, b1, be1, w1, T,
        H, BT, BH, factor_t, triton.cdiv(T, BT),
        *g.stride(), *beta.stride(), write_g_cum, False,
    )


def factor_headfirst_strided(g, q, k, v, beta, chunk_size,
                             defer_kernel=False, need_g_cum=True):
    """Compute only the fp32 chunk decay/beta factors for the bounded scan.

    ``defer_kernel=True`` allocates the factor buffers but defers the launch
    to the caller. The public safe path passes ``need_g_cum=False`` (it
    discards g_cum); internal callers keep the default and receive g_cum.
    """
    B, T, Hg, K = q.shape
    H = beta.shape[-1]
    BT = int(chunk_size)
    factor_t = max(triton.cdiv(T, 32) * 32, triton.cdiv(T, int(chunk_size)) * int(chunk_size))
    factor_shape = (B, H, factor_t)
    if need_g_cum:
        g_cum = torch.empty(B, T, H, dtype=torch.float32, device=g.device)
    else:
        g_cum = None
    if _scratch_enabled():
        buf = _fast_scratch(B, T, H, K, v.shape[-1], BT, q.dtype, q.device)
    else:
        buf = None
    e1, w1, b1, be1, g1 = _head_factors(buf, factor_shape, g.device)
    nt = triton.cdiv(T, BT)
    if buf is not None:
        sf = buf.get("safe_flag")
        if sf is None or tuple(sf.shape) != (B, nt, H):
            sf = torch.empty((B, nt, H), dtype=torch.float32, device=g.device)
            buf["safe_flag"] = sf
    else:
        sf = torch.empty((B, nt, H), dtype=torch.float32, device=g.device)
    if not defer_kernel:
        _launch_factor_headfirst_safe(
            g, beta, g_cum, g1, sf, e1, b1, be1, w1, T, H, BT, factor_t,
        )
    return g_cum, e1, b1, be1, w1, factor_t, H // Hg, g1, sf
