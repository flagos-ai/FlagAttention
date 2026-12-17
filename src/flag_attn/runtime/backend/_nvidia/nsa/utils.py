# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0.
# NVIDIA NSA kernels derived from flash-linear-attention (MIT); see LICENSE.fla.
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Implements argsort based on bitonic sort.
# [What is bitonic sort?](https://en.wikipedia.org/wiki/Bitonic_sorter)

# Code adapted from https://github.com/triton-lang/triton/issues/3698#issuecomment-2067681396


import inspect
import os
from functools import lru_cache, wraps

import torch
import triton
import triton.language as tl

from ._compat import RCP_LN2 as _RCP_LN2
from ._compat import exp2, log2
from ._compat import (
    IS_NVIDIA_BLACKWELL,
    IS_NVIDIA_SM100,
    IS_TMA_SUPPORTED,
    TRITON_ABOVE_3_8_0,
)
from ._compat import _default_alloc_fn


def _env_flag(primary: str, fallback: str, default: str) -> str:
    return os.environ.get(primary, os.environ.get(fallback, default))


# Exact FP32 log2(e) and ln(2) as tl.constexpr for Triton 3.7+ JIT global access.
RCP_LN2 = _RCP_LN2
LN2 = tl.constexpr(0.6931471824645996)

# FlashAttention-4 (arXiv:2603.05451) conditional online softmax rescaling threshold in base-2.
# B200 Triton 3.7 ablation showed branchless rescaling is 7-10% faster because it preserves
# software pipelining; default off ('0'), set FLA_NSA_COND_RESCALE=1 to enable for A/B.
NSA_RESCALE_THRESHOLD = tl.constexpr(8.0)
SUPPORTS_NSA_COND_RESCALE = _env_flag("FLAG_ATTN_NSA_COND_RESCALE", "FLA_NSA_COND_RESCALE", "0") == "1"

# Triton < 3.8 can race at 8 warps on Blackwell (triton-lang/triton#10590).
BLACKWELL_8_WARP_RACE = IS_NVIDIA_BLACKWELL and not TRITON_ABOVE_3_8_0

# Enable TMA tensor descriptors automatically on Blackwell (SM100/SM120, where FLA already registers
# the global_scratch allocator in fla/utils/hardware.py) or when FLA_USE_TMA=1 is set on Hopper+.
# Set FLA_NSA_TMA=0 to disable for A/B benchmarking.
_HAS_TENSOR_DESCRIPTOR = hasattr(tl, "make_tensor_descriptor") or hasattr(tl, "_experimental_make_tensor_descriptor")
SUPPORTS_NSA_TMA = (
    (IS_NVIDIA_BLACKWELL or IS_TMA_SUPPORTED)
    and _HAS_TENSOR_DESCRIPTOR
    and _env_flag("FLAG_ATTN_NSA_TMA", "FLA_NSA_TMA", "1") != "0"
)

# Automatic warp specialization in `tl.range(..., warp_specialize=True)` for SM100 (B200) TMA+tcgen05 pipelines.
# Set FLA_NSA_WARP_SPEC=0 to disable for A/B benchmarking.
_HAS_RANGE_WARP_SPEC = "warp_specialize" in inspect.signature(tl.range).parameters
SUPPORTS_NSA_WARP_SPEC = (
    IS_NVIDIA_SM100
    and SUPPORTS_NSA_TMA
    and _HAS_RANGE_WARP_SPEC
    and _env_flag("FLAG_ATTN_NSA_WARP_SPEC", "FLA_NSA_WARP_SPEC", "1") != "0"
)

# FlashAttention-4 dual-pipe SFU+FMA exp2 emulation for Blackwell SM100.
# B200 Triton 3.7 ablation showed hardware MUFU.EX2 ('hw') beats tl.split/join ('hybrid') at M<=128,
# so default to 'hw'; set FLA_NSA_EXP2_MODE=poly|hybrid to benchmark emulated modes.
_HAS_SPLIT_JOIN = hasattr(tl, "split") and hasattr(tl, "join")
_HAS_NATIVE_TOPK = hasattr(tl, "topk") and _HAS_SPLIT_JOIN
_EXP2_MODE_MAP = {"hw": 0, "0": 0, "poly": 1, "1": 1, "hybrid": 2, "2": 2}


def select_nsa_exp2_mode(use_tma: bool, tile_elems: int) -> int:
    """Select exp2 implementation mode (0=hw, 1=poly, 2=hybrid)."""
    env = _env_flag("FLAG_ATTN_NSA_EXP2_MODE", "FLA_NSA_EXP2_MODE", "hw").lower()
    if env in _EXP2_MODE_MAP:
        mode = _EXP2_MODE_MAP[env]
        if mode == 2 and not _HAS_SPLIT_JOIN:
            return 1
        return mode
    return 0


@triton.jit
def exp2_poly(x):
    """FlashAttention-4 style FMA-emulated 2^x for Blackwell SM100.

    Uses IEEE-754 magic-bias range reduction (r in [-0.5, 0.5], zero floor/F2I SFU ops)
    plus a degree-3 Chebyshev minimax Horner polynomial on FP32 FMA units
    (max relative error ~1e-4, ~75x finer than BF16 1-ULP).
    """
    x_c = tl.minimum(tl.maximum(x.to(tl.float32), -127.0), 127.0)
    # 12583039.0 = 1.5 * 2^23 + 127 (0x4B40007F): rounds x_c to nearest integer n in [-127, 127]
    # and stores biased exponent (n + 127) in the low 8 bits (0 -> +0.0 exact for x <= -127 / -inf).
    z = x_c + 12583039.0
    n = z - 12583039.0
    r = x_c - n
    p = 0.0559220288 * r + 0.2426400656
    p = p * r + 0.6931210340
    p = p * r + 0.9999244822
    scale = (z.to(tl.int32, bitcast=True) << 23).to(tl.float32, bitcast=True)
    return p * scale


@triton.jit
def nsa_exp2(x, EXP2_MODE: tl.constexpr):
    """Dispatch 2^x across hardware SFU (0), pure FMA polynomial (1), or 50/50 dual-pipe hybrid (2)."""
    if EXP2_MODE == 0:
        return exp2(x)
    elif EXP2_MODE == 1:
        return exp2_poly(x)
    else:
        if len(x.shape) == 2:
            x_sfu, x_fma = tl.split(tl.reshape(x, [x.shape[0], x.shape[1] // 2, 2]))
            return tl.reshape(tl.join(exp2(x_sfu), exp2_poly(x_fma)), x.shape)
        else:
            x_sfu, x_fma = tl.split(tl.reshape(x, [x.shape[0], x.shape[1], x.shape[2] // 2, 2]))
            return tl.reshape(tl.join(exp2(x_sfu), exp2_poly(x_fma)), x.shape)


@triton.jit
def scalar_max_1d(x):
    """Reduce a 1D tensor to scalar via 2D reshape to avoid Triton 3.7 SM100 TMem SliceEncodingAttr crash."""
    return tl.max(tl.reshape(x, [1, x.shape[0]]))


def ensure_triton_allocator() -> None:
    """Register Triton's thread-local global_scratch allocator on the current thread (needed in autograd bwd threads)."""
    if IS_NVIDIA_BLACKWELL or IS_TMA_SUPPORTED:
        triton.set_allocator(_default_alloc_fn)


def can_use_tma(*tensors: torch.Tensor, max_block_dim: int = 0) -> bool:
    """Return True if hardware TMA tensor descriptors are safe to use for all given `[..., D]` tensors."""
    if not SUPPORTS_NSA_TMA or max_block_dim > 256:
        return False
    for t in tensors:
        if t is None:
            continue
        if not t.is_cuda or not t.is_contiguous() or t.numel() == 0:
            return False
        if t.dtype not in (torch.float16, torch.bfloat16):
            return False
        if (t.data_ptr() % 16) != 0:
            return False
        if any((stride * t.element_size()) % 16 != 0 for stride in t.stride()[:-1]):
            return False
        if (t.shape[-1] * t.element_size()) % 16 != 0:
            return False
    return True


def nsa_num_warps(candidates: tuple[int, ...] = (1, 2, 4, 8)) -> list[int]:
    """Filter warp counts to avoid the Triton < 3.8 Blackwell 8-warp race."""
    if BLACKWELL_8_WARP_RACE:
        return [w for w in candidates if w < 8]
    return list(candidates)


@triton.jit
def _compare_and_swap(
    x,
    ids,
    flip,
    i: tl.constexpr,
    n_dims: tl.constexpr,
):
    n_outer: tl.constexpr = x.numel >> n_dims
    shape: tl.constexpr = [n_outer * 2**i, 2, 2 ** (n_dims - i - 1)]
    y = tl.reshape(x, shape)
    # slice left/right with 'stride' 2**(n_dims - i - 1)
    mask = tl.arange(0, 2)[None, :, None]
    left = tl.broadcast_to(tl.sum(y * (1 - mask), 1)[:, None, :], shape).to(y.dtype)
    right = tl.broadcast_to(tl.sum(y * mask, 1)[:, None, :], shape).to(y.dtype)
    left = tl.reshape(left, x.shape)
    right = tl.reshape(right, x.shape)
    # idx
    y_idx = tl.reshape(ids, shape)
    left_idx = tl.broadcast_to(tl.sum(y_idx * (1 - mask), 1)[:, None, :], shape)
    right_idx = tl.broadcast_to(tl.sum(y_idx * mask, 1)[:, None, :], shape)
    left_idx = tl.reshape(left_idx, x.shape).to(y_idx.dtype)
    right_idx = tl.reshape(right_idx, x.shape).to(y_idx.dtype)
    # actual compare-and-swap
    idtype = tl.core.get_int_dtype(bitwidth=x.dtype.primitive_bitwidth, signed=True)
    ileft = left.to(idtype, bitcast=True)
    iright = right.to(idtype, bitcast=True)
    ix = x.to(idtype, bitcast=True)

    cond = (left > right) != flip
    ret = ix ^ tl.where(cond, ileft ^ iright, tl.zeros_like(ix))
    new_ids = ids ^ tl.where(cond, left_idx ^ right_idx, tl.zeros_like(ids))
    return ret.to(x.dtype, bitcast=True), new_ids


@triton.jit
def _bitonic_merge(
    x,
    ids,
    stage: tl.constexpr,
    order: tl.constexpr,
    n_dims: tl.constexpr,
):
    n_outer: tl.constexpr = x.numel >> n_dims
    tl.static_assert(stage <= n_dims)
    # flip denotes whether to re-arrange sub-sequences of elements in ascending or
    # descending order.
    # if flip = 00000000... then all elements will be re-arranged ascendingly at this stage
    # if flip = 00110011... then all the elements will be re-arranged alternatingly (with
    # a stride of 2) at this stage
    if order == 2:
        shape: tl.constexpr = [n_outer * 2 ** (n_dims - 1 - stage), 2, 2**stage]
        flip = tl.reshape(tl.broadcast_to(tl.arange(0, 2)[None, :, None], shape), x.shape)
    else:
        flip = order
    # perform `stage` rounds of `compare-and-swap`
    for i in tl.static_range(stage):
        x, ids = _compare_and_swap(x, ids, flip, i + (n_dims - stage), n_dims)
    return x, ids


@triton.jit
def argsort(
    x,
    ids,
    dim: tl.constexpr = None,
    descending: tl.constexpr = tl.core.CONSTEXPR_0,
):
    # handle default dimension or check that it is the most minor dim
    _dim: tl.constexpr = len(x.shape) - 1 if dim is None else dim
    tl.static_assert(_dim == len(x.shape) - 1, "only minor dimension is currently supported")
    # iteratively run bitonic merge-sort steps
    n_dims: tl.constexpr = log2(x.shape[_dim])

    for i in tl.static_range(1, n_dims + 1):
        x, ids = _bitonic_merge(x, ids, i, 2 if i < n_dims else descending, n_dims)
    return x, ids


def _stream_key(t: torch.Tensor) -> int:
    return torch.cuda.current_stream(t.device).cuda_stream if t.is_cuda else 0


@lru_cache(maxsize=16)
def _cached_metadata(fn, tensor_id, version, stream_id, *args):
    # Keep the tensor alive and compare its id first so cache lookups never invoke tensor equality.
    return fn(*args)


def _cache_metadata(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if kwargs:
            args = inspect.signature(fn).bind(*args, **kwargs).args
        t = args[0]
        # Inference tensors have no version counter to detect in-place changes.
        if t.is_inference():
            return fn(*args)
        return _cached_metadata(fn, id(t), t._version, _stream_key(t), *args)

    return wrapped


@_cache_metadata
def nvidia_prepare_lens(cu_seqlens: torch.Tensor) -> torch.Tensor:
    return cu_seqlens[1:] - cu_seqlens[:-1]


@_cache_metadata
def prepare_chunk_offsets_and_total(cu_k: torch.Tensor, block_size: int) -> tuple[torch.Tensor, int | None]:
    counts = torch.div(nvidia_prepare_lens(cu_k) + block_size - 1, block_size, rounding_mode="floor")
    offsets = cu_k.new_zeros(counts.numel() + 1)
    torch.cumsum(counts, dim=0, out=offsets[1:])
    if offsets.numel() <= 1:
        expected_tc = 0
    elif cu_k.is_cuda and torch.cuda.is_current_stream_capturing():
        expected_tc = None
    else:
        expected_tc = int(offsets[-1].item())
    return offsets, expected_tc


def _packed_indices(counts: torch.Tensor) -> torch.Tensor:
    seq_ids = torch.repeat_interleave(counts.long())
    starts = counts.cumsum(0) - counts
    positions = torch.arange(seq_ids.numel(), device=counts.device) - starts.index_select(0, seq_ids)
    return torch.stack((seq_ids, positions), dim=1)


@_cache_metadata
def nvidia_prepare_chunk_indices(cu_seqlens: torch.Tensor, chunk_size: int) -> torch.Tensor:
    counts = torch.div(nvidia_prepare_lens(cu_seqlens) + chunk_size - 1, chunk_size, rounding_mode="floor")
    return _packed_indices(counts).to(cu_seqlens)


@_cache_metadata
def nvidia_prepare_token_indices(cu_seqlens: torch.Tensor) -> torch.Tensor:
    return _packed_indices(nvidia_prepare_lens(cu_seqlens))


def validate_compressed_layout(q, k, tk, block_size, cu_q, cu_k, v=None):
    if v is not None and k.shape[:3] != v.shape[:3]:
        raise ValueError("Compressed keys and values must match in batch, length and heads")
    if k.shape[0] != q.shape[0]:
        raise ValueError("Query and compressed key batch sizes must match")
    if cu_q is None and cu_k is None:
        if not tk // block_size <= k.shape[1] <= triton.cdiv(tk, block_size):
            raise ValueError("Compressed length must include all full blocks and at most one partial block")
        return None
    if (
        cu_q is None
        or cu_k is None
        or k.shape[0] != 1
        or cu_q.ndim != 1
        or cu_k.ndim != 1
        or len(cu_q) != len(cu_k)
        or len(cu_k) < 1
    ):
        raise ValueError("Packed compression requires batch size one and matching query and key offsets")

    offsets, expected_tc = prepare_chunk_offsets_and_total(cu_k, block_size)
    if expected_tc is not None and k.shape[1] != expected_tc:
        raise ValueError(f"Expected {expected_tc} packed compressed blocks, got {k.shape[1]}")
    return offsets
