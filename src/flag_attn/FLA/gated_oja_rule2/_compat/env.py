# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the parent gated_oja_rule2 package.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import ctypes
import inspect
import os
import sys
from functools import cache

import torch
import triton
from packaging import version as package_version


FLA_CI_ENV = os.getenv("FLA_CI_ENV") == "1"
FLA_CACHE_RESULTS = os.getenv('FLA_CACHE_RESULTS', '1') == '1'

FLA_DISABLE_TENSOR_CACHE = os.getenv('FLA_DISABLE_TENSOR_CACHE', '0') == '1'
try:
    FLA_TENSOR_CACHE_SIZE = int(os.getenv('FLA_TENSOR_CACHE_SIZE', "4"))
except ValueError:
    FLA_TENSOR_CACHE_SIZE = 4


@cache
def check_pytorch_version(version_s: str = '2.4') -> bool:
    return package_version.parse(torch.__version__) >= package_version.parse(version_s)


TRITON_ABOVE_3_4_0 = package_version.parse(triton.__version__) >= package_version.parse("3.4.0")
TRITON_ABOVE_3_5_0 = package_version.parse(triton.__version__) >= package_version.parse("3.5.0")
TRITON_ABOVE_3_5_1 = package_version.parse(triton.__version__) >= package_version.parse("3.5.1")
TRITON_ABOVE_3_6_0 = package_version.parse(triton.__version__) >= package_version.parse("3.6.0")
TRITON_ABOVE_3_7_1 = package_version.parse(triton.__version__) >= package_version.parse("3.7.1")
TRITON_ABOVE_3_8_0 = package_version.parse(triton.__version__) >= package_version.parse("3.8.0")

SUPPORTS_AUTOTUNE_CACHE = "cache_results" in inspect.signature(triton.autotune).parameters
autotune_cache_kwargs = {"cache_results": FLA_CACHE_RESULTS} if SUPPORTS_AUTOTUNE_CACHE else {}

CU_LIMIT_STACK_SIZE = 0


@cache
def cuda_driver():
    try:
        return ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    except OSError:
        return None


def cuda_stack_limit() -> int | None:
    """Return the per-thread stack size of the current CUDA context in bytes, or None without one."""
    driver, size = cuda_driver(), ctypes.c_size_t()
    if driver is None or driver.cuCtxGetLimit(ctypes.byref(size), CU_LIMIT_STACK_SIZE) != 0:
        return None
    return size.value


def restore_cuda_stack(do_bench=None):
    """Make an autotune benchmark function give back the stack the CUDA driver grew for the candidate.

    The driver sizes the stack of every thread the device can hold for the largest frame it has launched and
    keeps it, so one candidate that spills its registers leaves gigabytes reserved long after tuning.

    Args:
        do_bench: The benchmark function to wrap. Defaults to the one of the active Triton driver.

    Returns:
        The wrapped benchmark function, or `do_bench` itself where there is no CUDA driver.
    """
    if cuda_driver() is None:
        return do_bench

    def bench(kernel_call, quantiles):
        limit = cuda_stack_limit()
        try:
            return (do_bench or triton.runtime.driver.active.get_benchmarker())(kernel_call, quantiles=quantiles)
        finally:
            if limit is not None and (cuda_stack_limit() or 0) > limit:
                cuda_driver().cuCtxSetLimit(CU_LIMIT_STACK_SIZE, ctypes.c_size_t(limit))
    return bench


if "do_bench" in inspect.signature(triton.autotune).parameters:
    autotune_cache_kwargs["do_bench"] = restore_cuda_stack()
