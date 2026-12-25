# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA dispatch for portable Triton and optional Hopper Inkling FA4."""

import os
from functools import lru_cache
from importlib import import_module
from typing import Any

import torch

from flag_attn.inkling_fa4.inkling_fa4_rel_attention import (
    _TLE_ALIASES,
    _TRITON_ALIASES,
    inkling_fa4_rel_attention_triton,
)


@lru_cache(maxsize=None)
def _is_hopper(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0)


@lru_cache(maxsize=1)
def _tle_dependency() -> tuple[bool, str]:
    try:
        tle = import_module("triton.experimental.tle.language")
    except ImportError as exc:
        return False, f"{type(exc).__name__}: {exc}"
    required = (
        "alloc", "alloc_barriers", "READY", "copy", "barrier_wait",
        "barrier_arrive", "warp_specialize", "wgmma", "wgmma_wait",
    )
    gpu = getattr(tle, "gpu", None)
    missing = [name for name in required if not hasattr(gpu, name)]
    if missing:
        return False, f"TLE GPU API is missing: {', '.join(missing)}"
    return True, ""


def tle_available() -> tuple[bool, str]:
    """Check the current device before probing the optional extension."""
    if not torch.cuda.is_available() or not _is_hopper(torch.device("cuda", torch.cuda.current_device())):
        return False, "Inkling FA4 TLE requires NVIDIA Hopper SM90"
    return _tle_dependency()


@lru_cache(maxsize=1)
def _hopper_impl():
    return import_module(".hopper.inkling_fa4.inkling_fa4_rel_attention", __package__)


def inkling_fa4_rel_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    backend: str | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Select Hopper only for compatible hardware, dependencies and shapes."""
    selected = (backend or os.getenv("INKLING_FA4_BACKEND", "auto")).strip().lower()
    if selected != "auto" and selected not in _TRITON_ALIASES and selected not in _TLE_ALIASES:
        choices = ", ".join(sorted(_TRITON_ALIASES | _TLE_ALIASES | {"auto"}))
        raise ValueError(f"unknown Inkling FA4 backend={selected!r}; choose from {choices}")

    if not isinstance(q, torch.Tensor) or not _is_hopper(q.device):
        if selected in _TLE_ALIASES:
            raise RuntimeError("Inkling FA4 TLE requires NVIDIA Hopper SM90")
        return inkling_fa4_rel_attention_triton(q, key_cache, value_cache, **kwargs)

    compatible = (
        isinstance(key_cache, torch.Tensor)
        and isinstance(value_cache, torch.Tensor)
        and q.ndim == 3 and key_cache.ndim == value_cache.ndim == 4
        and key_cache.shape[1] == value_cache.shape[1] == 16
        and q.shape[2] == key_cache.shape[3] == value_cache.shape[3] == 128
        and q.is_contiguous()
        and key_cache.is_contiguous()
        and value_cache.is_contiguous()
        and (q.data_ptr() | key_cache.data_ptr() | value_cache.data_ptr()) % 16 == 0
    )
    if not compatible:
        if selected in _TLE_ALIASES:
            raise NotImplementedError(
                "Hopper Inkling FA4 requires block_size=16, Q/K/V head_dim=128, "
                "and contiguous, 16-byte aligned Q/K/V tensors"
            )
        return inkling_fa4_rel_attention_triton(q, key_cache, value_cache, **kwargs)

    # The single-split Triton launch can process up to 128 full query tiles
    # in one H100 wave. Full causal GQA prefills also benefit at two waves
    # because the earlier query tiles visit fewer KV pages.
    single_split = kwargs.get("num_splits", 1) == 1
    if selected == "auto":
        rows = q.shape[0] * q.shape[1]
        prefer_triton = single_split and rows <= 4096
        if single_split and 4096 < rows <= 8192:
            table = kwargs.get("block_table")
            max_q = kwargs.get("max_seqlen_q", 0)
            prefer_triton = (
                q.shape[1] > key_cache.shape[2]
                and kwargs.get("causal")
                and kwargs.get("window_size") == (-1, -1)
                and max_q > 512
                and isinstance(table, torch.Tensor)
                and table.ndim == 2
                and table.shape[1] == (max_q + 15) // 16
            )
        use_tle = not prefer_triton
    else:
        use_tle = selected in _TLE_ALIASES

    if use_tle:
        available, reason = _tle_dependency()
        if not available:
            if selected in _TLE_ALIASES:
                raise RuntimeError(reason)
            use_tle = False
    if not use_tle and not single_split:
        return inkling_fa4_rel_attention_triton(q, key_cache, value_cache, **kwargs)

    launch = _hopper_impl().inkling_fa4_rel_attention_hopper
    if q.device.index == torch.cuda.current_device():
        return launch(q, key_cache, value_cache, use_tle=use_tle, **kwargs)
    with torch.cuda.device(q.device):
        return launch(q, key_cache, value_cache, use_tle=use_tle, **kwargs)
