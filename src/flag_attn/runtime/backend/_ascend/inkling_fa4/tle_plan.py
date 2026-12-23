# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build a bounded, per-invocation TLE-Struct execution plan."""

import torch
import triton

from . import tle_kernels as op

# One AIV program works on at most 2048 score elements. More than one
# dense score matrix per call is allowed up to the temporary memory limit.
_SCORE_ELEMENTS = 2048
_MAX_TEMPORARY = 64 << 20
_MAX_GRID = 65535
_DECODE_PAGES = 4
_DECODE_TARGET_AIV = 40
_MERGE_ELEMENTS = 8192
_MERGE_COLUMNS = 32
_MIN_SOFTMAX_ROWS = 4


def in_tile_budget(total, max_q, page, batch, pages):
    if max_q == 1:
        return total == batch and pages <= (_MERGE_ELEMENTS // _MERGE_COLUMNS) * _DECODE_PAGES
    return pages * page * _MIN_SOFTMAX_ROWS <= _SCORE_ELEMENTS


def launch_decode(inputs, scale, left):
    """Plan and launch decode stages without constructing a step list."""
    q, k, v, rel, out, table, lengths, _ = inputs
    total, heads, d = q.shape
    kv, page = k.shape[2], k.shape[1]
    batch, pages = table.shape
    if not in_tile_budget(total, 1, page, batch, pages):
        return False
    group = heads // kv
    bh = batch * heads
    raw_groups = triton.cdiv(pages, _DECODE_PAGES)
    if group == 4:
        bkv = batch * kv
        if pages <= 64 and bkv >= 2 and bkv <= _MAX_GRID:
            op._partial_decode_gqa4[(1, bkv)](
                q, k, v, rel, table, lengths, out, scale,
                heads, kv, d, page, pages, 1, rel.shape[2], left,
                _DECODE_PAGES, 1, True, num_warps=4, num_stages=1,
            )
            return True
        c_pages = 2
        raw_c2 = triton.cdiv(pages, c_pages)
        ns = min(raw_c2, 16)
        padded = max(16, triton.next_power_of_2(ns))
        n = _MERGE_COLUMNS
        if max(ns * bkv, (d // n) * bh) > _MAX_GRID or bh * padded * (d + 2) * 4 > _MAX_TEMPORARY:
            return False
        part = torch.empty(bh * padded * (d + 2), dtype=torch.float32, device=q.device)
        op._partial_decode_gqa4[(ns, bkv)](
            q, k, v, rel, table, lengths, part, scale,
            heads, kv, d, page, pages, padded, rel.shape[2], left,
            c_pages, ns, False, num_warps=4, num_stages=1,
        )
        op._merge_decode[(d // n, bh)](
            part, out, d, ns, padded, n, num_warps=4, num_stages=1,
        )
        return True
    ns = raw_groups
    padded = max(16, triton.next_power_of_2(ns))
    n = _MERGE_COLUMNS
    if bh * max(ns, d // n) > _MAX_GRID or bh * padded * (d + 2) * 4 > _MAX_TEMPORARY:
        return False
    part = torch.empty(bh * padded * (d + 2), dtype=torch.float32, device=q.device)
    op._partial_decode[(ns, bh)](
        q, k, v, rel, table, lengths, part, scale,
        heads, group, kv, d, page, pages, padded, rel.shape[2], left,
        _DECODE_PAGES, ns, num_warps=4, num_stages=1,
    )
    op._merge_decode[(d // n, bh)](
        part, out, d, ns, padded, n, num_warps=4, num_stages=1,
    )
    return True


def make(inputs, max_q, scale, left):
    q, k, v, rel, out, table, lengths, cu = inputs
    total, heads, d = q.shape
    kv, page = k.shape[2], k.shape[1]
    group = heads // kv
    b, pages = table.shape
    extent = rel.shape[2]
    bh = b * heads

    def tmp(n, dt=q.dtype):
        return torch.empty(n, dtype=dt, device=q.device)

    if max_q == 1:
        # Exactly one query per batch item. Explicit user splits stay on
        # the original kernel, including non-power-of-two split counts.
        ns = triton.cdiv(pages, _DECODE_PAGES)
        padded = max(16, triton.next_power_of_2(ns))
        n = _MERGE_COLUMNS
        if bh * max(ns, d // n) > _MAX_GRID or bh * padded * (d + 2) * 4 > _MAX_TEMPORARY:
            return None
        # Keep the partial vector and its two reduction scalars in one
        # per-call allocation. No state is retained between calls.
        part = tmp(bh * padded * (d + 2), torch.float32)
        return [
            (
                op._partial_decode,
                (ns, bh),
                (q, k, v, rel, table, lengths, part, scale),
                (heads, group, kv, d, page, pages, padded, extent, left, _DECODE_PAGES, ns),
            ),
            (op._merge_decode, (d // n, bh), (part, out), (d, ns, padded, n)),
        ]

    w = triton.next_power_of_2(pages * page)
    a = min(16, _SCORE_ELEMENTS // w)
    # Multiples of the Cube tile keep uniform bounds for all three stages.
    m = min(128, max(16, triton.next_power_of_2(max_q)))
    n = min(w, 128)
    t = triton.cdiv(max_q, m) * m
    dense = b == 1 and total == t
    clip = dense and t <= w
    cut = 0
    if clip and w // 2 >= n and m >= 2 * a:
        # Whole query tiles whose largest visible key fits in the first half.
        cut = (max(0, t - w // 2) // m) * m
    rows = (t - cut // 2) // a
    packed = b * kv * w * d
    scores = bh * t * w
    if 4 * packed + 6 * scores > _MAX_TEMPORARY or max(b * kv * (w // page), rows * bh, (t // m) * bh) > _MAX_GRID:
        return None
    x, y = tmp(packed), tmp(packed)
    s, p = tmp(scores, torch.float32), tmp(scores)
    mm = (heads, group, d, m, n, t, w, dense, clip)
    return [
        (op._pack_kv, (w // page, b * kv), (k, v, table, lengths, x, y), (kv, d, page, pages, w)),
        (op._qk, (bh, t // m), (q, x, cu, s), mm),
        (op._relative_softmax, (rows, bh), (s, rel, lengths, cu, p, scale), (heads, w, t, extent, a, dense, left, cut)),
        (op._pv, (bh, t // m), (p, y, cu, out), mm),
    ]
