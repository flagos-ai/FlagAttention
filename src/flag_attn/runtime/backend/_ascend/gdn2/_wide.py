# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""TLE-Raw fallback for the dense one-, two- and four-panel layouts on 910B.

The public entry selects the Struct kernels for all other layouts. Both stages
are TLE JIT kernels. The library has no separately built device binary.
"""

from functools import lru_cache

import torch
import triton
from triton.experimental.tle.language import raw as tle_raw
from triton.experimental.tle.raw import dialect


_TILE = 64


@lru_cache(maxsize=8)
def _groups(device):
    # wide.cpp targets C220 and pairs one Cube with two Vector cores.
    props = torch.npu.get_device_properties(device)
    if not getattr(props, "name", "").startswith("Ascend910B"):
        return 0
    cubes = getattr(props, "cube_core_num", 0)
    vectors = getattr(props, "vector_core_num", 0)
    return cubes if cubes > 0 and vectors == 2 * cubes else 0


def supports(q, v, scale):
    groups = _groups(q.device)
    if not groups:
        return False
    b, t, heads, k = q.shape
    width = v.shape[-1]
    # Amortize the host gate check and two launches on narrow inputs.
    if k == _TILE and b * t * heads < 16 * groups * _TILE:
        return False
    # L1 holds three inverse tiles, four K panels, 24 V panels and I.
    return (
        k in (_TILE, 2 * _TILE, 4 * _TILE)
        and scale == k ** -0.5
        and 0 < width <= 24 * _TILE
        and width % _TILE == 0
        and t % _TILE == 0
        and heads * max(k, width) < 65536
        and b * t * heads * max(k, width) < 2**31
    )


@lru_cache(maxsize=8)
def _masks(device, keys):
    one = torch.ones((_TILE, _TILE), dtype=torch.float32, device="cpu")
    eye = torch.eye(_TILE, dtype=torch.float32, device="cpu")
    return torch.stack((one.tril() * keys ** -0.5, one.tril(-1), eye)).to(device)


@dialect(name="cann", file="wide.cpp", extern_func_name="gdn2_prep_cube_b",
         pipeline={"core": "cube", "pipe": "PIPE_ALL"})
def gdn2_prep_cube_b(*args):
    pass


@dialect(name="cann", file="wide.cpp", extern_func_name="gdn2_prep_vec_b",
         pipeline={"core": "vector", "pipe": "PIPE_ALL"})
def gdn2_prep_vec_b(*args):
    pass


@triton.jit(do_not_specialize=["B", "T", "H", "V"])
def _gdn2_prep_bf16(Q, Key, Val, Gate, Erase, Gain, W, Kg, U, Aq, G, Masks, Work, B, T, H, V, K):
    tle_raw.call(gdn2_prep_cube_b, [Q, Key, Val, Gate, Erase, Gain, W, Kg, U, Aq, G, Masks, Work, B, T, H, V, K], output_indices=[])
    tle_raw.call(gdn2_prep_vec_b, [Q, Key, Val, Gate, Erase, Gain, W, Kg, U, Aq, G, Masks, Work, B, T, H, V, K], output_indices=[])


@dialect(name="cann", file="wide.cpp", extern_func_name="gdn2_prep_cube_h",
         pipeline={"core": "cube", "pipe": "PIPE_ALL"})
def gdn2_prep_cube_h(*args):
    pass


@dialect(name="cann", file="wide.cpp", extern_func_name="gdn2_prep_vec_h",
         pipeline={"core": "vector", "pipe": "PIPE_ALL"})
def gdn2_prep_vec_h(*args):
    pass


@triton.jit(do_not_specialize=["B", "T", "H", "V"])
def _gdn2_prep_fp16(Q, Key, Val, Gate, Erase, Gain, W, Kg, U, Aq, G, Masks, Work, B, T, H, V, K):
    tle_raw.call(gdn2_prep_cube_h, [Q, Key, Val, Gate, Erase, Gain, W, Kg, U, Aq, G, Masks, Work, B, T, H, V, K], output_indices=[])
    tle_raw.call(gdn2_prep_vec_h, [Q, Key, Val, Gate, Erase, Gain, W, Kg, U, Aq, G, Masks, Work, B, T, H, V, K], output_indices=[])


@dialect(name="cann", file="wide.cpp", extern_func_name="gdn2_scan_cube_b",
         pipeline={"core": "cube", "pipe": "PIPE_ALL"})
def gdn2_scan_cube_b(*args):
    pass


@dialect(name="cann", file="wide.cpp", extern_func_name="gdn2_scan_vec_b",
         pipeline={"core": "vector", "pipe": "PIPE_ALL"})
def gdn2_scan_vec_b(*args):
    pass


@triton.jit(do_not_specialize=["B", "T", "H", "V"])
def _gdn2_scan_bf16(W, Kg, U, Aq, G, Start, End, Out, Work, B, T, H, V, K):
    tle_raw.call(gdn2_scan_cube_b, [W, Kg, U, Aq, G, Start, End, Out, Work, B, T, H, V, K], output_indices=[])
    tle_raw.call(gdn2_scan_vec_b, [W, Kg, U, Aq, G, Start, End, Out, Work, B, T, H, V, K], output_indices=[])


@dialect(name="cann", file="wide.cpp", extern_func_name="gdn2_scan_cube_h",
         pipeline={"core": "cube", "pipe": "PIPE_ALL"})
def gdn2_scan_cube_h(*args):
    pass


@dialect(name="cann", file="wide.cpp", extern_func_name="gdn2_scan_vec_h",
         pipeline={"core": "vector", "pipe": "PIPE_ALL"})
def gdn2_scan_vec_h(*args):
    pass


@triton.jit(do_not_specialize=["B", "T", "H", "V"])
def _gdn2_scan_fp16(W, Kg, U, Aq, G, Start, End, Out, Work, B, T, H, V, K):
    tle_raw.call(gdn2_scan_cube_h, [W, Kg, U, Aq, G, Start, End, Out, Work, B, T, H, V, K], output_indices=[])
    tle_raw.call(gdn2_scan_vec_h, [W, Kg, U, Aq, G, Start, End, Out, Work, B, T, H, V, K], output_indices=[])


def prepare(q, k, v, g, erase, gain):
    b, t, heads, keys = q.shape
    width = v.shape[-1]
    pair = q.new_empty((b, t // _TILE, 2, _TILE, heads, keys))
    ww, qg = pair.unbind(2)
    u = torch.empty_like(v, dtype=torch.float32)
    kg = torch.empty_like(k)
    aq = q.new_empty((b, t, heads, _TILE))
    last = q.new_empty((b * t // _TILE, heads, keys), dtype=torch.float32)
    # Score inputs and inverse scratch share at least six tiles per slot.
    tiles = max(6, 3 * (keys // _TILE)) + keys // _TILE + width // _TILE
    groups = _groups(q.device)
    work = q.new_empty((groups, 2, tiles, _TILE**2), dtype=torch.float32)
    op = _gdn2_prep_bf16 if q.dtype == torch.bfloat16 else _gdn2_prep_fp16
    op[(groups,)](q, k, v, g, erase, gain, ww, kg, u, aq, last, _masks(q.device, keys),
                   work, b, t, heads, width, keys, num_warps=2)
    return ww, u, qg, kg, aq, None, last


def scan(ww, kg, u, aq, last, initial):
    b, t, heads, width = u.shape
    keys = kg.shape[-1]
    out = torch.empty_like(u, dtype=kg.dtype)
    end = torch.empty_like(initial)
    # Per slot, in FP32 tile units: 2 state operand, 1 projection,
    # 1 residual, 1 short residual, 1 score, 4 state update.
    groups = _groups(kg.device)
    work = kg.new_empty((groups, 2, 10 * _TILE**2), dtype=torch.float32)
    op = _gdn2_scan_bf16 if kg.dtype == torch.bfloat16 else _gdn2_scan_fp16
    op[(groups,)](ww, kg, u, aq, last, initial, end, out, work, b, t, heads, width, keys, num_warps=2)
    return out, end
