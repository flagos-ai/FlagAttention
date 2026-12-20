# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MetaX Wall-Attention forward kernels with cached Q/K operands."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_attn.FLA.cumsum import chunk_global_cumsum, chunk_global_cumsum_vector_kernel

RCP_LN2 = 1.4426950216


@triton.jit
def _wall_attn_cached_fwd_kernel(
    q_cache,
    k_cache,
    v,
    output,
    lse,
    scale_log2,
    T: tl.constexpr,
    HQ: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
    OUTPUT_ONLY: tl.constexpr = False,
):
    tile = tl.program_id(0)
    if OUTPUT_ONLY and T >= 3072:
        tile = tl.cdiv(T, BM) - 1 - tile
    head = tl.program_id(1)
    rows = tile * BM + tl.arange(0, BM)
    dims = tl.arange(0, BD)
    cols = tl.arange(0, BN)
    qv = tl.load(
        q_cache + (head * T + rows[:, None]) * D + dims[None, :],
        (rows[:, None] < T) & (dims[None, :] < D),
        0,
    )
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.zeros((BM,), tl.float32)
    # Keep the D128 BF16 PV accumulator in the orientation used by MMA.
    TRANSPOSE_PV: tl.constexpr = D == 128 and v.dtype.element_ty == tl.bfloat16
    SPLIT_QK: tl.constexpr = D == 64
    if TRANSPOSE_PV:
        acc = tl.zeros((BD, BM), tl.float32)
    else:
        acc = tl.zeros((BM, BD), tl.float32)
    for start in range(0, tl.minimum((tile + 1) * BM, T), BN):
        keys = start + cols
        kval = tl.load(
            k_cache + (head * T + keys[None, :]) * D + dims[:, None],
            (keys[None, :] < T) & (dims[:, None] < D),
            0,
        )
        value = tl.load(
            v + (keys[:, None] * H + head // (HQ // H)) * D + dims[None, :],
            (keys[:, None] < T) & (dims[None, :] < D),
            0,
        )
        if SPLIT_QK:
            # Chain two reduction slices into the same FP32 score accumulator.
            # This avoids the full-width Q/K shared-memory staging on C550.
            q0, q1 = tl.split(tl.permute(tl.reshape(qv, (BM, 2, 32)), (0, 2, 1)))
            k0, k1 = tl.split(tl.permute(tl.reshape(kval, (2, 32, BN)), (1, 2, 0)))
            score_acc = tl.dot(q0, k0)
            score = tl.dot(q1, k1, score_acc) * scale_log2
        else:
            score = tl.dot(qv, kval) * scale_log2
        score = tl.where(
            (keys[None, :] <= rows[:, None]) & (keys[None, :] < T), score, -float("inf")
        )
        new_max = tl.maximum(maximum, tl.max(score, 1))
        alpha = tl.exp2(maximum - new_max)
        probability = tl.exp2(score - new_max[:, None])
        denominator = denominator * alpha + tl.sum(probability, 1)
        if TRANSPOSE_PV:
            acc = tl.dot(
                tl.trans(value), tl.trans(probability.to(value.dtype)), acc * alpha[None, :]
            )
        elif SPLIT_QK:
            acc = tl.dot(probability.to(value.dtype), value, acc * alpha[:, None])
        else:
            acc = acc * alpha[:, None] + tl.dot(probability.to(value.dtype), value)
        maximum = new_max
    if TRANSPOSE_PV:
        result = tl.trans(acc) / denominator[:, None]
    else:
        result = acc / denominator[:, None]
    tl.store(
        output + (rows[:, None] * HQ + head) * D + dims[None, :],
        result,
        (rows[:, None] < T) & (dims[None, :] < D),
    )
    if not OUTPUT_ONLY:
        tl.store(lse + rows * HQ + head, maximum + tl.log2(denominator), rows < T)


def _wall_attn_fwd_from_cache(q_cache, k_cache, v, output, lse, scale=None) -> None:
    _, hq, t, d = q_cache.shape
    if scale is None:
        scale = d**-0.5
    _wall_attn_cached_fwd_kernel[(triton.cdiv(t, 64), hq)](
        q_cache,
        k_cache,
        v,
        output,
        lse,
        scale * RCP_LN2,
        T=t,
        HQ=hq,
        H=v.shape[2],
        D=d,
        BM=64,
        BN=64,
        BD=triton.next_power_of_2(d),
        num_warps=4,
        num_stages=1,
    )


@triton.jit
def _anchor_bounds(q, k, p, mask):
    ql = tl.log2(tl.abs(q))
    kl = tl.log2(tl.abs(k))
    lo = tl.maximum(
        p - 125.0,
        tl.maximum(
            tl.where(q != 0, ql + p - 126.0, -float("inf")),
            tl.where(k != 0, p - kl - 125.0, -float("inf")),
        ),
    )
    hi = tl.minimum(
        p + 125.0,
        tl.minimum(
            tl.where(q != 0, ql + p + 125.0, float("inf")),
            tl.where(k != 0, p - kl + 126.0, float("inf")),
        ),
    )
    lo = tl.max(tl.where(mask, lo, -float("inf")), axis=0)
    hi = tl.min(tl.where(mask, hi, float("inf")), axis=0)
    return lo, hi


@triton.jit
def _wall_attn_anchor_bounds_kernel(
    Q,
    K,
    P,
    L,
    U,
    T: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    tile = tl.program_id(0)
    hd = tl.program_id(1)
    batch = tl.program_id(2)
    head = hd // tl.cdiv(D, BD)
    db = hd % tl.cdiv(D, BD)
    t = tile * BT + tl.arange(0, BT)
    d = db * BD + tl.arange(0, BD)
    mask = (t[:, None] < T) & (d[None, :] < D)
    q = tl.load(Q + ((batch * T + t[:, None]) * HQ + head) * D + d[None, :], mask, other=0).to(tl.float32)
    k = tl.load(K + ((batch * T + t[:, None]) * H + head // (HQ // H)) * D + d[None, :], mask, other=0).to(
        tl.float32
    )
    p = tl.load(P + ((batch * T + t[:, None]) * HQ + head) * D + d[None, :], mask, other=0)
    lo, hi = _anchor_bounds(q, k, p, mask)
    off = ((batch * tl.cdiv(T, BT) + tile) * HQ + head) * D + d
    tl.store(L + off, lo, d < D)
    tl.store(U + off, hi, d < D)


@triton.jit
def _wall_attn_anchor_reduce_kernel(
    L, U, A, D: tl.constexpr, HQ: tl.constexpr, NT: tl.constexpr, BN: tl.constexpr
):
    hd = tl.program_id(0)
    batch = tl.program_id(1)
    n = tl.arange(0, BN)
    d = tl.arange(0, 32)
    ch = hd * 32 + d
    off = (batch * NT + n[:, None]) * HQ * D + ch[None, :]
    lo = tl.max(
        tl.load(L + off, (n[:, None] < NT) & (ch[None, :] < HQ * D), other=-float("inf")), axis=0
    )
    hi = tl.min(
        tl.load(U + off, (n[:, None] < NT) & (ch[None, :] < HQ * D), other=float("inf")), axis=0
    )
    # Bounds propose an anchor; the cache guard must still validate actual
    # representability, including when conservative bounds cross.
    tl.store(A + batch * HQ * D + ch, (lo + hi) * 0.5, ch < HQ * D)


@triton.jit
def _wall_attn_cache_kernel(
    q,
    k,
    g,
    prefix,
    anchor,
    q_cache,
    k_cache,
    unsafe,
    T: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BOUND_T: tl.constexpr = 0,
    BOUND_N: tl.constexpr = 1,
):
    block_t = tl.program_id(0)
    block_d = tl.program_id(1)
    bhq = tl.program_id(2)
    batch = bhq // HQ
    query_head = bhq % HQ
    kv_head = query_head // G

    tokens = block_t * BLOCK_T + tl.arange(0, BLOCK_T)
    dims = block_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (tokens[:, None] < T) & (dims[None, :] < D)
    p = tl.load(
        prefix + ((batch * T + tokens[:, None]) * HQ + query_head) * D + dims[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    if BOUND_T:
        # The bounds are stored in two contiguous planes. Reducing the same
        # per-channel extrema here avoids a separate anchor launch.
        nt: tl.constexpr = (T + BOUND_T - 1) // BOUND_T
        chunk = tl.arange(0, BOUND_N)
        offsets = (chunk[:, None] * HQ + query_head) * D + dims[None, :]
        active = (chunk[:, None] < nt) & (dims[None, :] < D)
        lo = tl.max(tl.load(anchor + offsets, active, -float("inf")), 0)
        hi = tl.min(tl.load(anchor + nt * HQ * D + offsets, active, float("inf")), 0)
        reference = (lo + hi) * 0.5
    else:
        reference = tl.load(
            anchor + bhq * D + dims,
            mask=dims < D,
            other=0.0,
        ).to(tl.float32)
    q_value = tl.load(
        q + ((batch * T + tokens[:, None]) * HQ + query_head) * D + dims[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    k_value = tl.load(
        k + ((batch * T + tokens[:, None]) * H + kv_head) * D + dims[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    gate = tl.load(
        g + ((batch * T + tokens[:, None]) * HQ + query_head) * D + dims[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    q_operand = q_value * tl.exp2(p - reference[None, :])
    k_operand = k_value * tl.exp2(reference[None, :] - p)
    q_stored = q_operand.to(q_cache.dtype.element_ty)
    k_stored = k_operand.to(k_cache.dtype.element_ty)
    valid = (
        (gate <= 0.0)
        & (tl.abs(p - reference[None, :]) <= 125.0)
        & (tl.abs(q_stored.to(tl.float32)) < float("inf"))
        & (tl.abs(k_stored.to(tl.float32)) < float("inf"))
        & ((q_value == 0.0) | (q_stored != 0.0))
        & ((k_value == 0.0) | (k_stored != 0.0))
    )
    if tl.sum(tl.sum((mask & ~valid).to(tl.int32), axis=0), axis=0) > 0:
        if BOUND_T:
            index = (bhq * tl.cdiv(T, BLOCK_T) + block_t) * tl.cdiv(D, BLOCK_D) + block_d
            tl.store(unsafe + index, 1)
        else:
            tl.atomic_or(unsafe, 1, sem="relaxed")
    output_offset = ((bhq * T + tokens[:, None]) * D) + dims[None, :]
    tl.store(q_cache + output_offset, q_stored, mask=mask)
    tl.store(k_cache + output_offset, k_stored, mask=mask)


def _build_qk_cache(q, k, g, prefix, q_cache, k_cache, anchor, unsafe) -> None:
    b, t, hq, d = q.shape
    h = k.shape[2]
    # Select per-channel anchors from the representable Q/K ranges.
    # The cache kernel validates the actual converted operands.
    nt = triton.cdiv(t, 256)
    lower = torch.empty((b, nt, hq, d), device=q.device, dtype=torch.float32)
    upper = torch.empty_like(lower)
    _wall_attn_anchor_bounds_kernel[(nt, hq * triton.cdiv(d, 8), b)](
        q,
        k,
        prefix,
        lower,
        upper,
        t,
        h,
        hq,
        d,
        256,
        8,
        num_warps=4,
        num_stages=1,
    )
    _wall_attn_anchor_reduce_kernel[(triton.cdiv(hq * d, 32), b)](
        lower,
        upper,
        anchor,
        d,
        hq,
        nt,
        triton.next_power_of_2(nt),
        num_warps=4,
        num_stages=1,
    )
    _wall_attn_cache_kernel[(triton.cdiv(t, 64), triton.cdiv(d, 32), b * hq)](
        q,
        k,
        g,
        prefix,
        anchor,
        q_cache,
        k_cache,
        unsafe,
        T=t,
        H=h,
        HQ=hq,
        G=hq // h,
        D=d,
        BLOCK_T=64,
        BLOCK_D=32,
        num_warps=4,
        num_stages=2,
    )


def _prepare_qk_cache(q, k, g, q_cache, k_cache, anchor, unsafe) -> torch.Tensor:
    """Compute the log2 prefix, select anchors, and build checked Q/K caches."""
    prefix = chunk_global_cumsum(g, scale=RCP_LN2)
    _build_qk_cache(q, k, g, prefix, q_cache, k_cache, anchor, unsafe)
    return prefix


def _use_compiled_launchers(q, k, v, g):
    # Let the normal JIT honor instrumentation, distribution, custom hooks
    # and alignment specializations. Older Triton runtimes use that path too.
    knobs = getattr(triton, "knobs", None)
    if knobs is None or not hasattr(_wall_attn_anchor_bounds_kernel, "pre_run_hooks"):
        return False
    try:
        use_jit = (
            knobs.runtime.jit_cache_hook
            or knobs.runtime.jit_post_compile_hook
            or knobs.runtime.add_stages_inspection_hook
            or knobs.runtime.debug
            or knobs.compilation.instrumentation_mode
            or knobs.runtime.interpret
            or knobs.compilation.always_compile
            or knobs.compilation.listener
            or getattr(knobs.runtime.launch_enter_hook, "calls", True)
            or getattr(knobs.runtime.launch_exit_hook, "calls", True)
            or _wall_attn_anchor_bounds_kernel.pre_run_hooks
            or _wall_attn_anchor_reduce_kernel.pre_run_hooks
            or _wall_stage_gate.pre_run_hooks
            or _wall_prefix_bounds.pre_run_hooks
            or _wall_attn_cache_kernel.pre_run_hooks
            or _wall_attn_cached_fwd_kernel.pre_run_hooks
            or "flagtree.profiler" in sys.modules
            or "flagtree.debugger" in sys.modules
            or os.environ.get("FLAGTREE_LITE_DIST")
        )
    except AttributeError:
        # Triton versions without these runtime controls use their own JIT.
        return False
    if use_jit:
        return False
    return not ((q.data_ptr() | k.data_ptr() | v.data_ptr() | g.data_ptr()) & 15)


_status_local = threading.local()


@lru_cache(maxsize=1)
def _mapped_pointer_function():
    try:
        fn = ctypes.CDLL("libmcruntime.so").mcHostGetDevicePointer
    except (AttributeError, OSError):
        return None
    fn.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint)
    fn.restype = ctypes.c_int
    return fn


class _MappedStatus:
    def __init__(self, device, count):
        self.device = device
        self.busy = False
        self.flags = torch.empty(count, dtype=torch.uint8, device="cpu", pin_memory=True)
        self.view = self.flags.numpy()
        self.view.fill(0)
        self.ready = torch.cuda.Event()
        ptr = ctypes.c_void_p()
        fn = _mapped_pointer_function()
        self.address = None
        if fn is not None and fn(ctypes.byref(ptr), self.flags.data_ptr(), 0) == 0:
            self.address = ptr.value


def _mapped_status(device, count):
    # One bounded pinned allocation per host thread. Only the pack kernel
    # touches it, and its completion event orders every CPU read and reuse.
    if count > 65536 or getattr(_status_local, "unsupported", None) == device:
        return None
    status = getattr(_status_local, "status", None)
    if status is not None and status.busy:
        return None
    if status is None or status.device != device or status.view.size < count:
        try:
            status = _MappedStatus(device, count)
        except RuntimeError:
            return None
        if not status.address or status.address & 15:
            _status_local.unsupported = device
            return None
        _status_local.status = status
    return status


@triton.jit
def _wall_stage_gate(G, Chunks, T: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr, BT: tl.constexpr):
    tile, head, db = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    r = tl.arange(0, BT)
    d = db * 32 + tl.arange(0, 32)
    rows = tile * BT + r
    src = (rows[:, None] * HQ + head) * D + d[None, :]
    dst = Chunks + (tile * (BT + 16) * HQ + head) * D
    tl.store(dst + r[:, None] * HQ * D + d[None, :], tl.load(G + src, rows[:, None] < T, 0))
    # The first zero of the next block exposes the scan kernel's FP32
    # carry (tl.sum), which can differ from its last inclusive prefix.
    pad = BT + tl.arange(0, 16)
    tl.store(dst + pad[:, None] * HQ * D + d[None, :], 0.0)


@triton.jit
def _wall_prefix_bounds(
    Q, K, Local, Prefix, Bounds, scale,
    T: tl.constexpr, H: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr, BT: tl.constexpr,
):
    tile, head, db = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    d = db * 32 + tl.arange(0, 32)
    rows = tile * BT + tl.arange(0, BT)
    carry = tl.full((32,), 0.0, tl.float32)
    totals = Local + (BT * HQ + head) * D + d
    stride: tl.constexpr = (BT + 16) * HQ * D
    # Unroll the loads while retaining the original left-to-right additions.
    for group in range(tile // 4):
        for lane in tl.static_range(4):
            carry += tl.load(totals + (group * 4 + lane) * stride)
    for lane in range(tile % 4):
        carry += tl.load(totals + (tile // 4 * 4 + lane) * stride)
    local_rows = tile * (BT + 16) + tl.arange(0, BT)
    local = tl.load(Local + (local_rows[:, None] * HQ + head) * D + d[None, :])
    p = (carry[None, :] + local) * scale
    qoff = (rows[:, None] * HQ + head) * D + d[None, :]
    koff = (rows[:, None] * H + head // (HQ // H)) * D + d[None, :]
    active = rows[:, None] < T
    tl.store(Prefix + qoff, p, active)
    q = tl.load(Q + qoff, active, 0).to(tl.float32)
    k = tl.load(K + koff, active, 0).to(tl.float32)
    lo, hi = _anchor_bounds(q, k, p, active)
    off = (tile * HQ + head) * D + d
    plane: tl.constexpr = ((T + BT - 1) // BT) * HQ * D
    tl.store(Bounds + off, lo)
    tl.store(Bounds + plane + off, hi)


def _scan_tuning(g):
    # Autotuning can select a different reduction tree per input dtype.
    # Until the original scan has selected a configuration, use PR36.
    tuner = getattr(chunk_global_cumsum_vector_kernel, "fn", None)
    if tuple(getattr(tuner, "keys", ())) != ("B", "H", "S", "IS_VARLEN", "REVERSE"):
        return None
    cache = getattr(tuner, "cache", None)
    if not isinstance(cache, dict):
        return None
    key = (1, g.shape[2], g.shape[3], False, False, str(g.dtype), str(torch.float32))
    config = cache.get(key)
    if config is None or set(config.kwargs) != {"BT"} or getattr(config, "pre_hook", None):
        return None
    bt = config.kwargs["BT"]
    if bt not in (16, 32, 64, 128) or config.num_warps not in (2, 4, 8) or config.num_stages not in (1, 2, 3, 4):
        return None
    scan = getattr(tuner, "fn", None)
    if getattr(scan, "pre_run_hooks", True) or not hasattr(scan, "warmup"):
        return None
    return scan, bt, config.num_warps, config.num_stages


@lru_cache(maxsize=64)
def _exact_launchers(device, dtype, t, h, hq, d, scan, bt, warps, stages):
    nt = triton.cdiv(t, bt)
    sg = (nt, hq, d // 32)
    cg = (triton.cdiv(t, 64), d // 32, hq)
    ag = (triton.cdiv(t, 64), hq, 1)
    f32, bf = torch.float32, torch.bfloat16
    # Specialize the very same executable as the original contiguous scan.
    # Its T and scale must remain runtime arguments for the virtual batches.
    original = scan.warmup(
        dtype, f32, RCP_LN2, None, t, 1, hq, d, bt, 32, False, True, False, False,
        grid=(d // 32, hq), num_warps=warps, num_stages=stages,
    )
    signature = getattr(getattr(original, "src", None), "signature", {})
    if signature.get("T") != "i32" or signature.get("scale") != "fp32":
        return None
    stage = _wall_stage_gate.warmup(dtype, dtype, t, hq, d, bt, grid=sg, num_warps=4)
    bounds = _wall_prefix_bounds.warmup(
        dtype, dtype, f32, f32, f32, RCP_LN2, t, h, hq, d, bt, grid=sg, num_warps=4, num_stages=1
    )
    pack = _wall_attn_cache_kernel.warmup(
        dtype, dtype, dtype, f32, f32, bf, bf, torch.uint8, t, h, hq, hq // h, d,
        64, 32, bt, triton.next_power_of_2(nt), grid=cg, num_warps=4, num_stages=2,
    )
    att = _wall_attn_cached_fwd_kernel.warmup(
        bf, bf, dtype, dtype, f32, 0.125, t, hq, h, d, 64, 64, d, True,
        grid=ag, num_warps=4, num_stages=1,
    )
    return stage[sg], original[(d // 32, nt * hq, 1)], bounds[sg], pack[cg], att[ag]


def _checked_forward(q, k, v, g, scale):
    """Return the PR36 output or its fallback prefix, or defer to normal JIT dispatch."""
    _, t, hq, d = q.shape
    h = k.shape[2]
    if q.numel() >= 2**29 or not _use_compiled_launchers(q, k, v, g):
        return NotImplemented
    tuning = _scan_tuning(g)
    if tuning is None:
        return NotImplemented
    scan, bt, warps, stages = tuning
    nt = triton.cdiv(t, bt)
    # The virtual batches occupy the Y dimension of the original scan grid.
    if nt * hq > 65535:
        return NotImplemented
    launchers = _exact_launchers(q.device, q.dtype, t, h, hq, d, scan, bt, warps, stages)
    if launchers is None:
        return NotImplemented
    status = _mapped_status(q.device, hq * triton.cdiv(t, 64) * (d // 32))
    if status is None:
        return NotImplemented
    chunks = torch.empty((nt, bt + 16, hq, d), device=q.device, dtype=g.dtype)
    local = torch.empty_like(chunks, dtype=torch.float32)
    prefix = torch.empty_like(g, dtype=torch.float32)
    bounds = torch.empty((2, nt, hq, d), device=q.device, dtype=torch.float32)
    q_cache = torch.empty((1, hq, t, d), device=q.device, dtype=torch.bfloat16)
    k_cache = torch.empty_like(q_cache)
    stage, local_scan, finish, pack, attend = launchers
    q_ptr, k_ptr, g_ptr = q.data_ptr(), k.data_ptr(), g.data_ptr()
    chunk_ptr, local_ptr = chunks.data_ptr(), local.data_ptr()
    p_ptr, bound_ptr = prefix.data_ptr(), bounds.data_ptr()
    a_ptr, b_ptr = q_cache.data_ptr(), k_cache.data_ptr()
    status.busy = True
    try:
        stage(g_ptr, chunk_ptr, t, hq, d, bt)
        local_scan(chunk_ptr, local_ptr, 1.0, None, bt + 16, 1, hq, d, bt, 32, False, True, False, False)
        finish(q_ptr, k_ptr, local_ptr, p_ptr, bound_ptr, RCP_LN2, t, h, hq, d, bt)
        pack(q_ptr, k_ptr, g_ptr, p_ptr, bound_ptr, a_ptr, b_ptr, status.address,
             t, h, hq, hq // h, d, 64, 32, bt, triton.next_power_of_2(nt))
        status.ready.record()
        out = torch.empty(q.shape, device=q.device, dtype=v.dtype)
        # The public inference API does not return LSE. Its store is compiled out.
        attend(a_ptr, b_ptr, v.data_ptr(), out.data_ptr(), p_ptr, scale * RCP_LN2,
               t, hq, h, d, 64, 64, d, True)
        status.ready.synchronize()
        rejected = status.view.any()
        if rejected:
            status.view.fill(0)
    except BaseException:
        torch.cuda.current_stream(q.device).synchronize()
        status.view.fill(0)
        status.busy = False
        raise
    status.busy = False
    return (None, prefix) if rejected else (out, None)


@triton.jit
def _tile_workspace(scratch, dtype: tl.constexpr, T: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr):
    # Two 16-bit operand caches followed by FP32 per-tile gate sums.
    operand_size: tl.constexpr = T * HQ * D
    a = scratch.to(tl.pointer_type(dtype))
    b = a + operand_size
    gates = (b + operand_size).to(tl.pointer_type(tl.float32))
    return a, b, gates


@triton.jit
def _wall_pack_tiles(
    Q,
    K,
    V,
    G,
    Scratch,
    Invalid,
    T: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    A, B, GateSum = _tile_workspace(Scratch, Q.dtype.element_ty, T, HQ, D)
    tile, head, db = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tile * BT + tl.arange(0, BT)
    d = db * BD + tl.arange(0, BD)
    mask = row[:, None] < T
    qoff = (row[:, None] * HQ + head) * D + d[None, :]
    koff = (row[:, None] * H + head // (HQ // H)) * D + d[None, :]
    q = tl.load(Q + qoff, mask, 0).to(tl.float32)
    k = tl.load(K + koff, mask, 0).to(tl.float32)
    v = tl.load(V + koff, mask, 0).to(tl.float32)
    g = tl.load(G + qoff, mask, 0).to(tl.float32)
    log2e: tl.constexpr = 1.4426950408889634
    prefix = tl.cumsum(g, 0) * log2e
    a = (q * tl.exp2(prefix)).to(A.dtype.element_ty)
    step = tl.sum(g, 0) * log2e
    # Anchor FP16 keys at the last token of the tile, so packed keys
    # never grow under nonpositive gates and need no inter-tile scaling.
    if B.dtype.element_ty == tl.float16:
        b = (k * tl.exp2(step[None, :] - prefix)).to(tl.float16)
    else:
        b = (k * tl.exp2(-prefix)).to(tl.bfloat16)
    limit: tl.constexpr = 8.0 if A.dtype.element_ty == tl.float16 else 64.0
    # Large values amplify operand and probability rounding around cancellation.
    # Keep those inputs on the existing magnitude-aware path.
    v_limit: tl.constexpr = 8.0 if V.dtype.element_ty == tl.bfloat16 else 32.0
    valid = (
        (tl.abs(v) <= v_limit)
        & (g <= 0.0)
        & (tl.abs(prefix) < limit)
        & (tl.abs(q) <= 16.0)
        & (tl.abs(k) <= 16.0)
        & ((a != 0.0) | (q == 0.0))
        & ((b != 0.0) | (k == 0.0))
        & (tl.abs(b.to(tl.float32)) < float("inf"))
    )
    off = (head * T + row[:, None]) * D + d[None, :]
    tl.store(A + off, a, mask)
    tl.store(B + off, b, mask)
    meta = (head * tl.cdiv(T, BT) + tile) * D + d
    tl.store(GateSum + meta, step)
    # Sum the budgets of all channel fragments: ||q||, ||k|| <= 16.
    norm_budget: tl.constexpr = 256.0 * BD / D
    valid &= (tl.sum(q * q, 1) <= norm_budget)[:, None] & (tl.sum(k * k, 1) <= norm_budget)[:, None]
    fail = tl.sum(tl.sum((mask & ~valid).to(tl.int32), 1), 0)
    if fail:
        tl.atomic_or(Invalid, 1, sem="relaxed")


@triton.jit
def _tile_score(q, k, shift, scale_log2, BT: tl.constexpr):
    qa = (q.to(tl.float32) * tl.exp2(shift)[None, :]).to(q.dtype)
    q0, q1 = tl.split(tl.permute(tl.reshape(qa, (BT, 2, 32)), (0, 2, 1)))
    k0, k1 = tl.split(tl.permute(tl.reshape(k, (2, 32, BT)), (1, 2, 0)))
    return tl.dot(q1, k1, tl.dot(q0, k0)) * scale_log2


@triton.jit
def _accumulate_wall_tile(
    q, B, V, GS, head, tile, r, d, rows, scale_log2,
    T: tl.constexpr, H: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr,
    BT: tl.constexpr,
):
    acc = tl.full((BT, D), 0, tl.float32)
    denom = tl.full((BT,), 0, tl.float32)
    maximum = tl.full((BT,), -float("inf"), tl.float32)
    nt: tl.constexpr = tl.cdiv(T, BT)
    end_anchor: tl.constexpr = V.dtype.element_ty == tl.float16
    if end_anchor:
        shift = -tl.load(GS + (head * nt + tile) * D + d)
    else:
        shift = tl.full((D,), 0, tl.float32)
    block = tile
    # Visit every causal key block, including ones with strongly decayed scores.
    while block >= 0:
        cols = block * BT + r
        k = tl.load(B + (head * T + cols[None, :]) * D + d[:, None], cols[None, :] < T, 0)
        v = tl.load(V + (cols[:, None] * H + head // (HQ // H)) * D + d[None, :], cols[:, None] < T, 0)
        score = _tile_score(q, k, shift, scale_log2, BT)
        score = tl.where(cols[None, :] <= rows[:, None], score, -float("inf"))
        m = tl.maximum(maximum, tl.max(score, 1))
        alpha = tl.exp2(maximum - m)
        prob = tl.exp2(score - m[:, None])
        acc = tl.dot(prob.to(v.dtype), v, acc * alpha[:, None])
        denom = denom * alpha + tl.sum(prob, 1)
        maximum = m
        if end_anchor:
            shift += tl.load(GS + (head * nt + block) * D + d)
        block -= 1
        if not end_anchor:
            shift += tl.load(GS + (head * nt + tl.maximum(0, block)) * D + d)
    return acc, denom, maximum


@triton.jit
def _wall_tile_attention(
    Scratch,
    V,
    Out,
    LSE,
    scale_log2,
    T: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    A, B, GS = _tile_workspace(Scratch, V.dtype.element_ty, T, HQ, D)
    tile = tl.program_id(0)
    head = tl.program_id(1)
    r = tl.arange(0, BT)
    d = tl.arange(0, D)
    rows = tile * BT + r
    q = tl.load(A + (head * T + rows[:, None]) * D + d[None, :], rows[:, None] < T, 0)
    acc, denom, maximum = _accumulate_wall_tile(
        q, B, V, GS, head, tile, r, d, rows, scale_log2, T, H, HQ, D, BT
    )
    tl.store(Out + (rows[:, None] * HQ + head) * D + d[None, :], acc / denom[:, None], rows[:, None] < T)
    tl.store(LSE + rows * HQ + head, maximum + tl.log2(denom), rows < T)


def _tile_forward(q, k, v, g, scale, unsafe):
    """Use per-tile Q/K anchors when all packed operands pass the range check."""
    _, t, hq, d = q.shape
    h = k.shape[2]
    bt, bd = 64, 32
    nt = triton.cdiv(t, bt)
    scratch_bytes = 4 * hq * d * (t + nt)
    if hq > 65535 or scratch_bytes >= 2**31:
        return None
    scratch = torch.empty(scratch_bytes, device=q.device, dtype=torch.uint8)
    _wall_pack_tiles[(nt, hq, d // bd)](
        q, k, v, g, scratch, unsafe, t, h, hq, d, bt, bd, num_warps=4,
    )
    if unsafe.item():
        return None
    output = torch.empty(q.shape, device=q.device, dtype=v.dtype)
    lse = torch.empty((1, t, hq), device=q.device, dtype=torch.float32)
    _wall_tile_attention[(nt, hq)](
        scratch, v, output, lse, scale * RCP_LN2, t, h, hq, d, bt,
        num_warps=4, num_stages=1,
    )
    return output
