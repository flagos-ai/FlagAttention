# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Persistent SM100 compression with exact online softmax and split-K MMA."""
import math

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import blackwell as bw
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.experimental.gluon.language.nvidia.blackwell import float2 as f2
from ._compat import get_multiprocessor_count
from .utils import IS_NVIDIA_SM100, _env_flag


@gluon.jit
def _tile(j, NTQ, H: gl.constexpr, BQ: gl.constexpr):
    tile = j // H
    return tile // NTQ, j % H, (NTQ - 1 - tile % NTQ) * BQ


@gluon.jit
def _load(
    qd,
    qd2,
    kd,
    kd2,
    vd,
    qs,
    qs2,
    ks,
    ks2,
    vs,
    bars,
    ready,
    free,
    vready,
    vfree,
    qready,
    qfree,
    D: gl.constexpr,
    V: gl.constexpr,
    VSTAGES: gl.constexpr,
    STAGES: gl.constexpr,
    QSTAGES: gl.constexpr,
    TQ,
    TK,
    NTQ,
    TOTAL,
    B,
    H: gl.constexpr,
    BQ: gl.constexpr,
    BC: gl.constexpr,
    BS: gl.constexpr,
):
    n = 0
    it = 0
    for j in range(gl.program_id(0), TOTAL, gl.num_programs(0)):
        b, h, t = _tile(j, NTQ, H, BQ)
        if it >= QSTAGES:
            bw.mbarrier.wait(qfree.index(it % QSTAGES), ((it // QSTAGES) - 1) & 1)
        bw.mbarrier.expect(qready.index(it % QSTAGES), 128 * D * 2)
        bw.tma.async_copy_global_to_shared(
            qd, [b, t, h * (128 // BQ), 0], qready.index(it % QSTAGES), qs.index(it % QSTAGES)
        )
        if D == 192:
            bw.tma.async_copy_global_to_shared(
                qd2, [b, t, h * (128 // BQ), 128], qready.index(it % QSTAGES), qs2.index(it % QSTAGES)
            )
        nc = (gl.minimum(t + BQ, TQ) + TK - TQ) // BS
        for c in range(0, nc, BC):
            if n >= STAGES:
                bw.mbarrier.wait(free.index(n % STAGES), ((n // STAGES) - 1) & 1)
            bw.mbarrier.expect(ready.index(n % STAGES), BC * D * 2)
            bw.tma.async_copy_global_to_shared(kd, [b, c, h, 0], ready.index(n % STAGES), ks.index(n % STAGES))
            if D == 192:
                bw.tma.async_copy_global_to_shared(kd2, [b, c, h, 128], ready.index(n % STAGES), ks2.index(n % STAGES))
            if n >= VSTAGES:
                bw.mbarrier.wait(vfree.index(n % VSTAGES), ((n // VSTAGES) - 1) & 1)
            bw.mbarrier.expect(vready.index(n % VSTAGES), BC * V * 2)
            bw.tma.async_copy_global_to_shared(vd, [b, c, h, 0], vready.index(n % VSTAGES), vs.index(n % VSTAGES))
            n += 1
        it += 1


@gluon.jit
def _mma(
    qs,
    qs2,
    ks,
    ks2,
    vs,
    st,
    pt,
    ot,
    bars,
    ready,
    free,
    vready,
    vfree,
    qready,
    qfree,
    D: gl.constexpr,
    V: gl.constexpr,
    VSTAGES: gl.constexpr,
    STAGES: gl.constexpr,
    QSTAGES: gl.constexpr,
    TQ,
    TK,
    NTQ,
    TOTAL,
    B,
    H: gl.constexpr,
    BQ: gl.constexpr,
    BC: gl.constexpr,
    BS: gl.constexpr,
):
    n = 0
    it = 0
    for j in range(gl.program_id(0), TOTAL, gl.num_programs(0)):
        b, h, t = _tile(j, NTQ, H, BQ)
        bw.mbarrier.wait(qready.index(it % QSTAGES), (it // QSTAGES) & 1)
        nc = (gl.minimum(t + BQ, TQ) + TK - TQ) // BS
        for c in range(0, nc, BC):
            bw.mbarrier.wait(ready.index(n % STAGES), (n // STAGES) & 1)
            bw.tcgen05_mma(
                qs.index(it % QSTAGES).reshape([128, min(D, 128)]),
                ks.index(n % STAGES).reshape([BC, min(D, 128)]).permute([1, 0]),
                st,
                use_acc=False,
                mbarriers=[bars.index(2), free.index(n % STAGES)] if D != 192 else [],
            )
            if D == 192:
                bw.tcgen05_mma(
                    qs2.index(it % QSTAGES).reshape([128, 64]),
                    ks2.index(n % STAGES).reshape([BC, 64]).permute([1, 0]),
                    st,
                    use_acc=True,
                    mbarriers=[bars.index(2), free.index(n % STAGES)],
                )
            bw.mbarrier.wait(bars.index(3), n & 1)
            bw.mbarrier.wait(vready.index(n % VSTAGES), (n // VSTAGES) & 1)
            bw.tcgen05_mma(
                pt,
                vs.index(n % VSTAGES).reshape([BC, V]),
                ot,
                use_acc=c > 0,
                mbarriers=[bars.index(4), vfree.index(n % VSTAGES)],
            )
            # The next QK completion follows this PV in the ordered MMA stream.
            # Softmax waits for PV before rescaling O.
            n += 1
        it += 1


@gluon.jit
def _softmax(
    od,
    lse,
    qs,
    os,
    st,
    pt,
    ot,
    bars,
    scale,
    TQ,
    TK,
    NTQ,
    TOTAL,
    B,
    H: gl.constexpr,
    G: gl.constexpr,
    V: gl.constexpr,
    BQ: gl.constexpr,
    BC: gl.constexpr,
    BS: gl.constexpr,
    SKIP: gl.constexpr,
    SIMD: gl.constexpr,
    qready,
    qfree,
    QSTAGES: gl.constexpr,
):
    sl: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [4, 1], [0, 1])
    ol: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [4, 1], [0, 1])
    rl: gl.constexpr = gl.SliceLayout(1, sl)
    rows = gl.arange(0, 128, layout=rl)
    cols = gl.arange(0, BC, layout=gl.SliceLayout(0, sl))
    n = 0
    it = 0
    for j in range(gl.program_id(0), TOTAL, gl.num_programs(0)):
        b, h, t = _tile(j, NTQ, H, BQ)
        nc = (gl.minimum(t + BQ, TQ) + TK - TQ) // BS
        nr = gl.where(t + rows // G < TQ, (t + rows // G + TK - TQ + 1) // BS, 0)
        m = gl.full([128], float("-inf"), gl.float32, rl)
        acc = gl.full([128], 0, gl.float32, rl)
        for c in range(0, nc, BC):
            bw.mbarrier.wait(bars.index(2), n & 1)
            s = st.load(sl)
            # Only the last KV tile can require a per-row causal mask.
            if c + BC > (t + TK - TQ + 1) // BS or t + BQ > TQ:
                s = gl.where(c + cols[None, :] < nr[:, None], s, float("-inf"))
            mp = m
            m = gl.maximum(m, gl.max(s, 1))
            ms = gl.where(m == float("-inf"), 0.0, m * scale * 1.4426950408889634)
            r = gl.exp2(mp * scale * 1.4426950408889634 - ms)
            if SIMD:
                sp = f2.pack(s, 1)
                shift = -ms[:, None] + gl.full([128, BC], 0.0, gl.float32, sl)
                x = f2.unpack(f2.fma(sp, f2.full_like(sp, scale * 1.4426950408889634), f2.pack(shift, 1)), 1)
            else:
                x = s * scale * 1.4426950408889634 - ms[:, None]
            p = gl.exp2(x)
            acc = acc * r + gl.sum(p, 1)
            # End P register liveness before loading O.
            pt.store(p.to(pt.dtype))
            if c > 0:
                bw.mbarrier.wait(bars.index(4), (n - 1) & 1)
                if not SKIP or gl.max((mp != m).to(gl.int32), 0) != 0:
                    o = ot.load(ol)
                    rr = r[:, None] + gl.full([128, V], 0.0, gl.float32, ol)
                    ot.store(f2.unpack(f2.pack(o, 1) * f2.pack(rr, 1), 1))
            bw.fence_async_shared()
            bw.mbarrier.arrive(bars.index(3))
            n += 1
        if nc > 0:
            bw.mbarrier.wait(bars.index(4), (n - 1) & 1)
            o = ot.load(ol)
            o = gl.where(nr[:, None] > 0, o / gl.maximum(acc[:, None], 1.0e-30), 0.0)
        else:
            o = gl.full([128, V], 0, gl.float32, ol)
        # Q storage becomes the output staging buffer after all QK operations.
        bw.mbarrier.wait(qready.index(it % QSTAGES), (it // QSTAGES) & 1)
        os.index(it % QSTAGES).reshape([128, V]).store(o.to(os.dtype))
        bw.fence_async_shared()
        bw.tma.async_copy_shared_to_global(od, [b, t, h * G, 0], os.index(it % QSTAGES))
        bw.tma.store_wait(0)
        ls = gl.where(nr > 0, m * scale + gl.log(gl.maximum(acc, 1.0e-30)), 0.0)
        gl.store(lse + ((b * TQ + t + rows // G) * H * G + h * G + rows % G), ls, t + rows // G < TQ)
        bw.mbarrier.arrive(qfree.index(it % QSTAGES))
        it += 1


@gluon.jit(do_not_specialize=["TQ", "TK", "B", "NTQ", "TOTAL"])
def compression_gluon_kernel(
    qd,
    qd2,
    kd,
    kd2,
    vd,
    od,
    lse,
    scale,
    TQ,
    TK,
    NTQ,
    TOTAL,
    B,
    H: gl.constexpr,
    G: gl.constexpr,
    BC: gl.constexpr,
    BS: gl.constexpr,
    SKIP: gl.constexpr,
    SIMD: gl.constexpr,
    D: gl.constexpr,
    V: gl.constexpr,
    VSTAGES: gl.constexpr,
    STAGES: gl.constexpr,
    QSTAGES: gl.constexpr,
):
    BQ: gl.constexpr = 128 // G
    dtype: gl.constexpr = qd.dtype
    qs = gl.allocate_shared_memory(dtype, [QSTAGES, 1, BQ, G, min(D, 128)], qd.layout)
    ks = gl.allocate_shared_memory(dtype, [STAGES, 1, BC, 1, min(D, 128)], kd.layout)
    vs = gl.allocate_shared_memory(dtype, [VSTAGES, 1, BC, 1, V], vd.layout)
    if D == 192:
        qs2 = gl.allocate_shared_memory(dtype, [QSTAGES, 1, BQ, G, 64], qd2.layout)
        ks2 = gl.allocate_shared_memory(dtype, [STAGES, 1, BC, 1, 64], kd2.layout)
    else:
        qs2, ks2 = qs, ks
    if min(D, 128) == V:
        os = qs
    elif D == 192 and V == 64:
        os = qs2
    else:
        os = gl.allocate_shared_memory(dtype, [QSTAGES, 1, BQ, G, V], od.layout)
    vready = bw.mbarrier.allocate_mbarrier(batch=VSTAGES)
    vfree = bw.mbarrier.allocate_mbarrier(batch=VSTAGES)
    for i in gl.static_range(VSTAGES):
        bw.mbarrier.init(vready.index(i), count=1)
        bw.mbarrier.init(vfree.index(i), count=1)
    st = bw.allocate_tensor_memory(gl.float32, [128, BC], bw.TensorMemoryLayout([128, BC], 1))
    pt = bw.allocate_tensor_memory(dtype, [128, BC], bw.TensorMemoryLayout([128, BC], 1))
    ot = bw.allocate_tensor_memory(gl.float32, [128, V], bw.TensorMemoryLayout([128, V], 1))
    qready = bw.mbarrier.allocate_mbarrier(batch=QSTAGES)
    qfree = bw.mbarrier.allocate_mbarrier(batch=QSTAGES)
    for i in gl.static_range(QSTAGES):
        bw.mbarrier.init(qready.index(i), count=1)
        bw.mbarrier.init(qfree.index(i), count=1)
    bars = bw.mbarrier.allocate_mbarrier(batch=7)
    ready = bw.mbarrier.allocate_mbarrier(batch=STAGES)
    free = bw.mbarrier.allocate_mbarrier(batch=STAGES)
    for i in gl.static_range(STAGES):
        bw.mbarrier.init(ready.index(i), count=1)
        bw.mbarrier.init(free.index(i), count=1)
    for i in gl.static_range(7):
        bw.mbarrier.init(bars.index(i), count=1)
    gl.warp_specialize(
        [
            (
                _softmax,
                (
                    od,
                    lse,
                    qs,
                    os,
                    st,
                    pt,
                    ot,
                    bars,
                    scale,
                    TQ,
                    TK,
                    NTQ,
                    TOTAL,
                    B,
                    H,
                    G,
                    V,
                    BQ,
                    BC,
                    BS,
                    SKIP,
                    SIMD,
                    qready,
                    qfree,
                    QSTAGES,
                ),
            ),
            (
                _load,
                (
                    qd,
                    qd2,
                    kd,
                    kd2,
                    vd,
                    qs,
                    qs2,
                    ks,
                    ks2,
                    vs,
                    bars,
                    ready,
                    free,
                    vready,
                    vfree,
                    qready,
                    qfree,
                    D,
                    V,
                    VSTAGES,
                    STAGES,
                    QSTAGES,
                    TQ,
                    TK,
                    NTQ,
                    TOTAL,
                    B,
                    H,
                    BQ,
                    BC,
                    BS,
                ),
            ),
            (
                _mma,
                (
                    qs,
                    qs2,
                    ks,
                    ks2,
                    vs,
                    st,
                    pt,
                    ot,
                    bars,
                    ready,
                    free,
                    vready,
                    vfree,
                    qready,
                    qfree,
                    D,
                    V,
                    VSTAGES,
                    STAGES,
                    QSTAGES,
                    TQ,
                    TK,
                    NTQ,
                    TOTAL,
                    B,
                    H,
                    BQ,
                    BC,
                    BS,
                ),
            ),
        ],
        worker_num_warps=[1, 1],
        worker_num_regs=[32, 32],
    )
    for i in gl.static_range(VSTAGES):
        bw.mbarrier.invalidate(vready.index(i))
        bw.mbarrier.invalidate(vfree.index(i))
    for i in gl.static_range(QSTAGES):
        bw.mbarrier.invalidate(qready.index(i))
        bw.mbarrier.invalidate(qfree.index(i))
    for i in gl.static_range(STAGES):
        bw.mbarrier.invalidate(ready.index(i))
        bw.mbarrier.invalidate(free.index(i))
    for i in gl.static_range(7):
        bw.mbarrier.invalidate(bars.index(i))


def can_use_compression_gluon(q, k, v, TK, block_size, scale, cu_seqlens_q=None, cu_seqlens_k=None, fused_topk=False):
    if not IS_NVIDIA_SM100 or not q.is_cuda or _env_flag("FLAG_ATTN_NSA_CMP_GLUON", "FLA_NSA_CMP_GLUON", "1") == "0":
        return False
    if fused_topk or cu_seqlens_q is not None or cu_seqlens_k is not None:
        return False
    if any(x.ndim != 4 for x in (q, k, v)):
        return False
    if (
        q.dtype not in (torch.bfloat16, torch.float16)
        or not q.dtype == k.dtype == v.dtype
        or not q.device == k.device == v.device
    ):
        return False
    B, TQ, HQ, D = q.shape
    H, V = k.shape[2], v.shape[-1]
    if not (B > 0 and TQ > 0 and TK >= TQ and H > 0 and HQ % H == 0):
        return False
    if HQ // H not in (16, 32, 64, 128) or D not in (64, 128, 192) or V not in (64, 128):
        return False
    if (
        block_size < 16
        or k.shape != (B, k.shape[1], H, D)
        or v.shape != (B, k.shape[1], H, V)
        or k.shape[1] < TK // block_size
        or k.shape[1] == 0
    ):
        return False
    if scale is None or not math.isfinite(scale) or scale <= 0 or q.stride(2) != D:
        return False
    return all(
        x.data_ptr() % 16 == 0
        and x.stride(-1) == 1
        and all(s >= 0 and s * x.element_size() % 16 == 0 for s in x.stride()[:-1])
        for x in (q, k, v)
    )


def compression_gluon_fwd(
    q, k, v, TK, block_size, scale, *, return_kernel=False, v_stages=None, maxnreg=128, grid=None, simd=True
):
    """Launch the fixed-shape MMA kernel after dispatch eligibility checks."""
    B, TQ, HQ, D = q.shape
    H, V = k.shape[2], v.shape[-1]
    G = HQ // H
    BQ, BC = 128 // G, 64
    NTQ = triton.cdiv(TQ, BQ)
    TOTAL = B * H * NTQ
    o = torch.empty((B, TQ, HQ, V), device=q.device, dtype=q.dtype)
    lse = torch.empty((B, TQ, HQ), device=q.device, dtype=torch.float32)
    dtype = gl.bfloat16 if q.dtype == torch.bfloat16 else gl.float16

    def desc(x, shape):
        return TensorDescriptor.from_tensor(x, shape, gl.NVMMASharedLayout.get_default_for(shape, dtype))

    qd = desc(q, [1, BQ, G, min(D, 128)])
    kd = desc(k, [1, BC, 1, min(D, 128)])
    qd2 = desc(q, [1, BQ, G, 64]) if D == 192 else qd
    kd2 = desc(k, [1, BC, 1, 64]) if D == 192 else kd
    vd, od = desc(v, [1, BC, 1, V]), desc(o, [1, BQ, G, V])
    if v_stages is None:
        v_stages = 1 if D == 192 and V == 128 else 2
    if grid is None:
        grid = 2 * get_multiprocessor_count(q.device.index)
    ker = compression_gluon_kernel[(min(grid, TOTAL),)](
        qd,
        qd2,
        kd,
        kd2,
        vd,
        od,
        lse,
        scale,
        TQ,
        TK,
        NTQ,
        TOTAL,
        B,
        H,
        G,
        BC,
        block_size,
        True,
        simd,
        D,
        V,
        v_stages,
        2,
        1,
        num_warps=4,
        maxnreg=maxnreg,
        enable_fp_fusion=True,
    )
    return (o, lse, ker) if return_kernel else (o, lse)
