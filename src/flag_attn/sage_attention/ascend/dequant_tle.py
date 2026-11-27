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

"""Dequantisation of int8 Q/K with an AscendC kernel driven through TLE-raw.

The device code lives in ``dequant_tle.cpp`` next to this file and is compiled at
run time by the AscendC toolchain (bisheng). Toolchain locations come from the
standard CANN environment variables, so no absolute path is hard coded here.

The kernel is experimental: it is exact for tensors up to roughly 2**24 elements
and still produces NaNs above that, therefore it is not the default backend.
"""

import os
import platform
import warnings
from pathlib import Path

import torch

HAS_TLE_DEQUANT = False
_TLE_IMPORT_ERROR = None

try:
    import triton
    import triton.language as tl
    import triton.experimental.tle.language as tle
    import triton.experimental.tle.language.raw as tle_raw
    from triton.experimental.tle.raw import dialect
except ImportError as exc:  # pragma: no cover - depends on the environment
    _TLE_IMPORT_ERROR = exc
    triton = None

_TILE = 128
_TILE_ELEMS = _TILE * _TILE

_CANN_HOME_VARS = ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME")


def _cann_root():
    for name in _CANN_HOME_VARS:
        value = os.environ.get(name)
        if value and Path(value).is_dir():
            return Path(value)
    return None


def _include_paths():
    """AscendC include directories derived from the CANN installation."""
    root = _cann_root()
    if root is None:
        return []
    arch = platform.machine() + "-linux"
    base = root / arch
    candidates = [
        base / "asc",
        base / "asc" / "include",
        base / "asc" / "include" / "basic_api",
        base / "asc" / "include" / "interface",
        base / "asc" / "include" / "adv_api",
        base / "asc" / "include" / "c_api",
        base / "asc" / "impl",
        base / "asc" / "impl" / "basic_api",
        base / "ascendc" / "include",
        base / "ascendc" / "include" / "basic_api",
        base / "ascendc" / "include" / "basic_api" / "impl",
        base / "ascendc" / "include" / "highlevel_api",
        base / "tikcpp" / "tikcfw",
        base / "tikcpp" / "tikcfw" / "include",
    ]
    return [str(p) for p in candidates if p.is_dir()]


def _source_path():
    override = os.environ.get("FLAG_ATTN_SAGE_TLE_CPP")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / "dequant_tle.cpp"


if triton is not None and _include_paths() and _source_path().is_file():
    try:

        @dialect(name="cann", file=_source_path(), extern_func_name="deq128",
                 pipeline={"core": "vector", "pipe": "PIPE_MTE2"}, includes=_include_paths())
        def _deq128(*args, **kwargs):
            pass


        @triton.jit
        def _dequant_tle_kernel(x_ptr, s_ptr, o_ptr, num_blocks):
            pid = tl.program_id(0)
            num_progs = tl.num_programs(0)
            for blk in range(pid, num_blocks, num_progs):
                x = tl.make_block_ptr(x_ptr + blk * 16384, (128, 128), (128, 1),
                                      (0, 0), (128, 128), (1, 0))
                s = tl.make_block_ptr(s_ptr + blk * 128, (128,), (1,), (0,), (128,), (0,))
                o = tl.make_block_ptr(o_ptr + blk * 16384, (128, 128), (128, 1),
                                      (0, 0), (128, 128), (1, 0))
                tle_raw.call(_deq128, [x, s, o])

        HAS_TLE_DEQUANT = True
    except Exception as exc:  # pragma: no cover - depends on the environment
        _TLE_IMPORT_ERROR = exc


def dequant_per_token_i8_tle(x, scale, max_progs=512):
    """Dequantise int8 (batch, head, seq, 128) with per-token scales via AscendC.

    The kernel assumes dim == 128 and seq % 128 == 0, which keeps the device tile
    a fixed 128x128 block.
    """
    if not HAS_TLE_DEQUANT:
        raise RuntimeError(
            "the TLE-raw dequantisation kernel is not available in this environment"
        ) from _TLE_IMPORT_ERROR
    if x.shape[-1] != 128 or x.shape[2] % _TILE != 0 or x.dtype != torch.int8:
        raise ValueError("expected int8 input with dim == 128 and seq % 128 == 0")
    out = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    num_blocks = x.numel() // _TILE_ELEMS
    _dequant_tle_kernel[(min(num_blocks, max_progs),)](x, scale, out, num_blocks)
    return out


def describe():
    """Human readable status of the TLE-raw path, used by tests and benchmarks."""
    if HAS_TLE_DEQUANT:
        return "tle-raw dequantisation: available"
    if triton is None:
        return f"tle-raw dequantisation: triton/tle unavailable ({_TLE_IMPORT_ERROR})"
    if not _include_paths():
        return "tle-raw dequantisation: CANN environment variables not set"
    if not _source_path().is_file():
        return f"tle-raw dequantisation: device source not found ({_source_path()})"
    warnings.warn(str(_TLE_IMPORT_ERROR))
    return f"tle-raw dequantisation: unavailable ({_TLE_IMPORT_ERROR})"
