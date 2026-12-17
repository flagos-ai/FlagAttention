# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0.
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# Helpers derived from flash-linear-attention under MIT; see LICENSE.fla.

"""Self-contained NVIDIA helpers, with safe CPU-only import behavior."""

import functools
import inspect
import os

if not os.environ.get("TRITON_PTXAS_PATH") and os.path.isfile("/usr/local/cuda/bin/ptxas"):
    os.environ["TRITON_PTXAS_PATH"] = "/usr/local/cuda/bin/ptxas"

if os.path.isfile("/usr/local/cuda/include/cuda.h"):
    cuda_include = "/usr/local/cuda/include"
    include_paths = os.environ.get("CPATH", "").split(os.pathsep)
    if cuda_include not in include_paths:
        os.environ["CPATH"] = os.pathsep.join([p for p in include_paths if p] + [cuda_include])
    if not os.environ.get("CUDA_HOME"):
        os.environ["CUDA_HOME"] = "/usr/local/cuda"

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice
from packaging.version import Version

from flag_attn.nsa.utils import input_guard


def contiguous(fn):
    """Extend input_guard to handle paired query and key offsets."""
    def normalize(value):
        if isinstance(value, tuple):
            return tuple(x.contiguous() if isinstance(x, torch.Tensor) else x for x in value)
        return value

    @input_guard
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*(normalize(x) for x in args), **{k: normalize(v) for k, v in kwargs.items()})

    return wrapper


def _cuda_available():
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "" or torch.version.cuda is None:
        return False
    try:
        return torch.cuda.is_available()
    except Exception:
        return False


def _capability():
    if not _cuda_available():
        return (0, 0)
    try:
        return torch.cuda.get_device_capability()
    except Exception:
        return (0, 0)


_CAPABILITY = _capability()
IS_NVIDIA_SM100 = _CAPABILITY[0] == 10
IS_NVIDIA_BLACKWELL = _CAPABILITY[0] in (10, 12)
IS_TMA_SUPPORTED = (
    _CAPABILITY[0] >= 9
    and os.environ.get("FLAG_ATTN_USE_TMA", os.environ.get("FLA_USE_TMA", "0")) == "1"
    and (hasattr(tl, "make_tensor_descriptor") or hasattr(tl, "_experimental_make_tensor_descriptor"))
)
TRITON_ABOVE_3_8_0 = Version(triton.__version__) >= Version("3.8.0")
RCP_LN2 = tl.constexpr(1.4426950216)
autocast_custom_fwd = functools.partial(torch.amp.custom_fwd, device_type="cuda")
autocast_custom_bwd = functools.partial(torch.amp.custom_bwd, device_type="cuda")
autotune_cache_kwargs = (
    {"cache_results": os.environ.get("FLAG_ATTN_CACHE_RESULTS", os.environ.get("FLA_CACHE_RESULTS", "1")) == "1"}
    if "cache_results" in inspect.signature(triton.autotune).parameters
    else {}
)
maxnreg_kwargs = {"maxnreg": 255} if _CAPABILITY[0] else {}


@functools.cache
def get_multiprocessor_count(tensor_idx=0):
    tensor_idx = 0 if tensor_idx is None else int(tensor_idx)
    if not _cuda_available():
        return 1
    try:
        return triton.runtime.driver.active.utils.get_device_properties(tensor_idx or 0)["multiprocessor_count"]
    except Exception:
        return 1


@functools.cache
def check_shared_mem(arch="none", tensor_idx=0):
    if not _cuda_available():
        return False
    required = {"ADA": 101376, "AMPERE": 166912, "HOPPER": 232448}.get(arch.upper(), 102400)
    try:
        available = triton.runtime.driver.active.utils.get_device_properties(tensor_idx or 0)["max_shared_mem"]
        return available >= required
    except Exception:
        return False


def _default_alloc_fn(size, alignment, stream):
    return torch.empty(size, dtype=torch.int8, device="cuda")


@triton.jit
def unflatten_program_id(X: tl.constexpr, Y: tl.constexpr = None):
    pid = tl.program_id(0).to(tl.int64)
    if Y is None:
        return pid % X, pid // X
    else:
        return pid % X, (pid // X) % Y, pid // (X * Y)


if os.environ.get("FLAG_ATTN_USE_FAST_OPS", os.environ.get("FLA_USE_FAST_OPS", "0")) == "1":

    @triton.jit
    def exp2(x):
        return tldevice.exp2(x.to(tl.float32))

    @triton.jit
    def log2(x):
        return tldevice.fast_log2f(x.to(tl.float32))
else:

    @triton.jit
    def exp2(x):
        return tl.math.exp2(x.to(tl.float32))

    @triton.jit
    def log2(x):
        return tl.log2(x.to(tl.float32))


if hasattr(tl, "_experimental_make_tensor_descriptor"):
    make_tensor_descriptor = tl._experimental_make_tensor_descriptor
elif hasattr(tl, "make_tensor_descriptor"):
    make_tensor_descriptor = tl.make_tensor_descriptor
else:

    @triton.jit
    def make_tensor_descriptor(base, shape, strides, block_shape, _builder=None):
        return None
