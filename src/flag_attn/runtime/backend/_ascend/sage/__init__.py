# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional TLE kernels for the 910B Cube/Vector layout."""

import hashlib
from functools import cache
from pathlib import Path

import torch


@cache
def include_dirs():
    try:
        from triton.backends.ascend import compiler
        from triton.experimental.tle.language.raw import call
        from triton.experimental.tle.raw.runtime import registry
        from triton.runtime.jit import JITFunction
    except ImportError:
        return []
    if not (
        "cann" in registry
        and callable(call)
        and hasattr(JITFunction, "_do_compile")
        and hasattr(compiler, "_parse_linalg_metadata")
    ):
        return []

    try:
        from ..msa.index_topk import _ascendc_include_dirs
    except ImportError:
        return []
    return _ascendc_include_dirs()


def source_key(filename):
    # Include the AscendC source in the Triton specialization key.
    return int.from_bytes(hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).digest()[:7], "big")


def device_properties(device):
    if device.type != "npu":
        return None
    props = torch.npu.get_device_properties(device)
    if not getattr(props, "name", "").startswith("Ascend910B"):
        return None
    if props.cube_core_num <= 0 or props.vector_core_num != 2 * props.cube_core_num:
        return None
    return props if include_dirs() else None
