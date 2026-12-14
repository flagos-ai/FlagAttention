# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed block-sparse forward for power-of-two sequences on Ascend."""

from functools import cache

import torch
import triton

from .packed_kernels import _diag, _merge, _offdiag, _queries, _raw_qk, _state_dot, _tiles, _values


@cache
def _topology(t, k, c, device):
    """Describe the nonzero products independently of data, batch and head.

    A row of U queries consumes local values in order, then one left sibling
    per set bit of its chunk id. Splitting a K-wide state across K/U entries
    lets the same Cube loop contract both kinds of products.
    """
    u = min(k, 128)
    nt = t // c
    steps = c // u
    nk = k // u
    rows, rhs, diag, lower, cross = [0], [], [], [], []
    for q in range(t // u):
        group = q // steps
        for j in range(group * steps, q + 1):
            slot = len(rhs)
            if q == j:
                diag.append(slot)
            else:
                level = u.bit_length() - 1 + (q ^ j).bit_length()
                lower.extend((slot, q, j, level))
            rhs.append(j)
        for ell in range(nt.bit_length() - 1):
            if group & (1 << ell):
                # The preceding levels contain NT - (NT >> ell) even nodes.
                left = nt - (nt >> ell) + (group >> (ell + 1))
                start = group - group % (1 << ell)
                cross.extend((len(rhs), q, c.bit_length() + ell, start))
                rhs.extend(t // u + left * nk + z for z in range(nk))
        rows.append(len(rhs))
    # Complete the only host copy before other streams can reuse these indices.
    flat = torch.tensor(rows + rhs + diag + lower + cross, dtype=torch.int32, device="cpu")
    parts = flat.to(device, non_blocking=False).split([len(rows), len(rhs), len(diag), len(lower), len(cross)])
    return (*parts, len(rhs), len(lower) // 4, len(cross) // 4)


@cache
def _cores(device):
    properties = triton.runtime.driver.active.utils.get_device_properties(device.index)
    return properties["num_aicore"], properties["num_vectorcore"]


# CompiledKernel[grid] obtains the current stream on *each* call. Retain
# only that runner, never input tensors, stream handles or derived values.
_runners = {}


def _launch(kernel, cores, work, tensors, constants):
    grid = min(cores, work)
    constants = (*constants, work, grid)
    # Tensor dtypes and ordering are fixed for each kernel by the public
    # validator. Slices of the same shape may have different alignments.
    key = (kernel, tensors[0].device, tuple(x.data_ptr() % 16 for x in tensors), constants)
    runner = _runners.get(key)
    if runner is None:
        dims = (grid, 1, 1)
        compiled = kernel.warmup(*tensors, *constants, grid=dims)
        if hasattr(compiled, "result"):
            compiled = compiled.result()
        meta = compiled.metadata
        if getattr(meta, "workspace_size", 0) or getattr(meta, "lock_num", 0):
            raise RuntimeError(f"{kernel.__name__} requires an unsupported implicit launcher allocation")
        runner = compiled[dims]
        if len(_runners) >= 512:
            _runners.clear()
        _runners[key] = runner
    runner(*tensors, *constants)


def _packed_forward(q, k, v, g, scales, lut):
    """Run after validation. All mutable tensors belong to this invocation."""
    b, t, h, d = v.shape
    kd = k.shape[-1]
    l = scales.shape[-1]
    dev = v.device
    cube, vector = _cores(dev)
    # At least two chunks. Use a smaller local square for narrow keys.
    c = 128 if kd == 64 or t < 512 else 256
    u = min(128, kd)
    n = min(128, d)
    nt = t // c
    off, idx, diag, low, cross, nl, lc, nc = _topology(t, kd, c, dev)
    nr = t // u + (nt - 1) * (kd // u)

    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    gate = g.reshape(b, nt, c, h).cumsum(2).transpose(2, 3).contiguous()
    prefix = gate[:, :, :, -1].cumsum(1).contiguous()
    pack = scales.reshape(b, nt, c, h, l).permute(0, 1, 3, 4, 2).contiguous()

    # Build the left operand, using the same QK scores for every head.
    raw = torch.empty((b, nt, c, c), dtype=torch.float32, device=dev)
    lhs = torch.empty((b, nl, h, u, u), dtype=q.dtype, device=dev)
    _launch(_raw_qk, cube, b * nt * (c // 128) ** 2, (q, k, raw), (kd, c))
    _launch(_diag, vector, b * t * h // 64, (raw, gate, pack, diag, lut, lhs), (h, c, u, nt, l, nl))
    if u == 128:
        _launch(
            _offdiag,
            vector,
            b * (t // 128) * h,
            (raw, gate, pack, diag, low, lhs),
            (h, c, nt, l, nl, t // 128, u, 64, 64),
        )
    if lc:
        _launch(
            _offdiag, vector, b * lc * h * (u // 64), (raw, gate, pack, diag, low, lhs), (h, c, nt, l, nl, lc, u, u, 64)
        )
    del raw
    _launch(
        _queries, vector, b * nc * h * (kd // 64), (q, gate, prefix, pack, cross, lhs), (h, kd, c, nt, l, nl, nc, 64)
    )
    del pack

    # The right operand contains local V tiles, followed by the compact
    # even-node states. No state corresponding to the root is needed.
    rhs = torch.empty((b, nr, h, u, d), dtype=v.dtype, device=dev)
    scaled = torch.empty((b, nt, h, c, d), dtype=v.dtype, device=dev)
    _launch(_values, vector, b * (t // 64) * h * (d // n), (v, gate, rhs, scaled), (h, d, c, nt, nr, 64, n, u))
    del gate
    src = torch.empty((b, nt, h, kd, d), dtype=torch.float32, device=dev)
    _launch(_state_dot, cube, b * nt * h * (kd // u) * (d // n), (k, scaled, src), (h, kd, d, c, u, n, 128))
    del scaled
    nodes = nt
    strip = 4096
    while nodes > 1:
        fanin = min(nodes, 8)
        # The final group has no external parent write.
        parent = torch.empty((b, nodes // fanin, h, kd, d), dtype=torch.float32, device=dev) if nodes > fanin else src
        work = b * (nodes // fanin) * h * (kd * d // strip)
        _launch(_merge, vector, work, (src, prefix, rhs, parent), (h, kd, d, c, nt, nodes, nr, fanin, strip))
        src = parent
        nodes //= fanin
    del src, parent
    out = torch.empty((b, t, h, d), dtype=v.dtype, device=dev)
    _launch(_tiles, cube, b * h * (t // u) * (d // n), (lhs, rhs, off, idx, out), (h, d, t // u, nl, nr, u, n))
    return out
