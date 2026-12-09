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


"""MSA latency benchmarks; select an entry point from the repository root.

Original BF16-Q benchmark, optional vLLM baseline::

    pytest -q -s benchmark/test_minimax_sparse_attention_benchmark.py::test_msa_benchmark

Manual SM100 matrix, MiniMax baseline (120 configs, attention + full chain)::

    pytest -q -s benchmark/test_minimax_sparse_attention_benchmark.py::test_msa_minimax_benchmark

Use existing --stage/--dtype/-k filters and --record json --output PATH.
The SM100 entry requires MiniMax-AI/MSA installed from source (including
submodules), its CUDA C++/CuTe dependencies, and TE NVFP4Quantizer. Validated:
MSA 80434d7f67877c6570ca19cac444b84bc9855dac, CUTLASS DSL 4.5.3, Quack 0.5.0,
CUDA 13.4, TE 2.19.0, FlagTree 0.7.0+git317a0249 (Triton 3.6.0), NGC 26.09.
Disable forced TF32 for shared reference Top-K preparation. Dependencies
are never installed automatically; ordinary SM90 CI does not need MiniMax.
In non-root containers, point MINFER_FMHA_CACHE_DIR, MM_SPARSE_ATTN_AOT_CACHE,
XDG_CACHE_HOME and PyTorch/CUDA compiler caches at writable directories.
"""

from __future__ import annotations


import ast
import inspect
import math
import sys
import textwrap
import warnings
from dataclasses import dataclass, replace
from typing import Any, Callable

import pytest
import torch
import triton
import triton.knobs

try:
    from benchmark.recording import BenchmarkRecorder
except ModuleNotFoundError:  # Direct script execution.
    from recording import BenchmarkRecorder

from flag_attn.testing import backend as test_backend
from flag_attn import minimax_m3_sparse_attn, runtime
from flag_attn import (
    SPARSE_BLOCK_SIZE,
    minimax_m3_index_decode,
    minimax_m3_index_score,
    minimax_m3_index_topk,
)
from flag_attn import minimax_m3_sparse_attn_decode
from functools import partial

try:
    if runtime.device.vendor_name == "ascend":
        # Initialize ops before the model package to avoid v0.32 circular imports.
        import vllm_ascend.ops  # noqa: F401
        from vllm_ascend.models.minimax_m3.ops import msa_m3_npu as vllm_msa_npu
        from vllm_ascend.attention.attention_mask import AttentionMaskBuilder

        vllm_index_decode = vllm_msa_npu.minimax_m3_index_decode
        vllm_index_score = vllm_index_topk = None  # Native Index owns both stages.
        vllm_sparse_attn = vllm_msa_npu.minimax_m3_sparse_attn
        vllm_sparse_attn_decode = vllm_msa_npu.minimax_m3_sparse_attn_decode
    else:
        from vllm.models.minimax_m3.common.ops.index_topk import (
            minimax_m3_index_decode as vllm_index_decode,
        )
        from vllm.models.minimax_m3.common.ops.index_topk import (
            minimax_m3_index_score as vllm_index_score,
        )
        from vllm.models.minimax_m3.common.ops.index_topk import (
            minimax_m3_index_topk as vllm_index_topk,
        )
        from vllm.models.minimax_m3.common.ops.sparse_attn import (
            minimax_m3_sparse_attn as vllm_sparse_attn,
        )
        from vllm.models.minimax_m3.common.ops.sparse_attn import (
            minimax_m3_sparse_attn_decode as vllm_sparse_attn_decode,
        )
    VLLM_AVAILABLE = True
    VLLM_IMPORT_ERROR = ""
except Exception as exc:  # vLLM is an optional benchmark baseline.
    vllm_index_decode = None
    vllm_index_score = None
    vllm_index_topk = None
    vllm_sparse_attn = None
    vllm_sparse_attn_decode = None
    VLLM_AVAILABLE = False
    VLLM_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

# vLLM M3 prefill is validated on these vendors; other vLLM installs may
# dispatch to a different backend and are not a trustworthy baseline.
VLLM_BASELINE_VENDORS = {"nvidia", "hygon", "ascend"}

warnings.filterwarnings("ignore", message="tl.make_block_ptr is deprecated")
triton.knobs.autotuning.adjust_block_size = False


class _CachedPlatform:
    """Cache the PDL decision while retaining the platform's other methods."""

    def __init__(self, platform: Any):
        self._platform = platform
        self._supports_pdl = platform.is_arch_support_pdl()

    def is_arch_support_pdl(self) -> bool:
        return self._supports_pdl

    def __getattr__(self, name: str) -> Any:
        return getattr(self._platform, name)


if runtime.device.vendor_name != "ascend":
    _flag_attn_index_module = sys.modules[minimax_m3_index_decode.__module__]
    _flag_attn_sparse_module = sys.modules[minimax_m3_sparse_attn_decode.__module__]
    _flag_attn_platform = _CachedPlatform(_flag_attn_index_module.current_platform)
    _flag_attn_index_module.current_platform = _flag_attn_platform
    _flag_attn_sparse_module.current_platform = _flag_attn_platform

if VLLM_AVAILABLE and runtime.device.vendor_name in {"nvidia", "hygon"}:
    _vllm_index_module = sys.modules[vllm_index_decode.__module__]
    _vllm_sparse_module = sys.modules[vllm_sparse_attn_decode.__module__]
    _vllm_platform = _CachedPlatform(_vllm_index_module.current_platform)
    _vllm_index_module.current_platform = _vllm_platform
    _vllm_sparse_module.current_platform = _vllm_platform


BLOCK = SPARSE_BLOCK_SIZE
HEAD_DIM = 128
FP8_DTYPE = getattr(torch, "float8_e4m3fn", None)
DEFAULT_WARMUP = 200
DEFAULT_REP = 300
KV_SCALE = 0.5
BF16_ATOL = BF16_RTOL = 2e-2
FP8_ATOL, FP8_RTOL = 6e-2, 8e-2
OUTPUT_CHECK_CHUNK_ELEMENTS = 1 << 20

# Shape tuple: (batch, query, KV length, KV heads, Q heads).
PREFILL_SHAPES = [
    (1, 128, 4096, 1, 8),
    (1, 512, 4096, 1, 8),
    (1, 1024, 4096, 1, 8),
    (1, 4096, 4096, 1, 8),
    (1, 128, 16384, 1, 8),
    (1, 512, 16384, 1, 8),
    (1, 1024, 16384, 1, 8),
    (1, 4096, 16384, 1, 8),
    (1, 8192, 16384, 1, 8),
    (1, 12288, 16384, 1, 8),  # Hopper KV-outer crossover.
    (1, 128, 131072, 1, 8),  # Wide-row radix TopK crossover.
    (1, 128, 65536, 1, 8),
    (1, 1024, 65536, 1, 8),
    (4, 128, 4096, 1, 8),
    (4, 512, 4096, 1, 8),
    (4, 1024, 4096, 1, 8),
    (8, 128, 4096, 1, 8),
    (8, 512, 4096, 1, 8),
    (8, 1024, 4096, 1, 8),
    (16, 128, 4096, 1, 8),
    (16, 512, 4096, 1, 8),
    (32, 128, 4096, 1, 8),
    (64, 128, 4096, 1, 8),
]

# Shapes: (batch, query_length, kv_length, num_kv_heads, num_heads).
DECODE_SHAPES = [
    (1, 1, 4096, 1, 8),
    (1, 1, 16384, 1, 8),
    (1, 1, 65536, 1, 8),
    (1, 1, 131072, 1, 8),
    (4, 1, 4096, 1, 8),
    (4, 1, 16384, 1, 8),
    (4, 1, 65536, 1, 8),
    (16, 1, 4096, 1, 8),
    (16, 1, 16384, 1, 8),
    (32, 1, 4096, 1, 8),
    (32, 1, 16384, 1, 8),
    (64, 1, 4096, 1, 8),
    (64, 1, 16384, 1, 8),
    (128, 1, 4096, 1, 8),
    (128, 1, 8192, 1, 8),
    (256, 1, 4096, 1, 8),
    (512, 1, 3072, 1, 8),
    (1024, 1, 3072, 1, 8),
]

@dataclass
class MSABenchmarkArgs:
    dtype: str = "all"
    stage: str = "all"
    shape: str | None = None
    topk: int = 16
    init_blocks: int = 1
    local_blocks: int = 2
    all_shapes: bool = False
    per_step: bool = True
    identity_pages: bool = False
    prefill_only: bool = False
    decode_only: bool = False
    decode_qlen: int = 1
    warmup: int = DEFAULT_WARMUP
    rep: int = DEFAULT_REP
    seed: int = 0
    no_vllm: bool = False
    decode: bool = False


@dataclass
class MSAData:
    q: torch.Tensor
    idx_q: torch.Tensor
    kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    index_kv_cache: torch.Tensor
    block_table: torch.Tensor
    cu_q: torch.Tensor
    seq_lens: torch.Tensor
    prefix_lens: torch.Tensor
    sm_scale: float
    k_scale: torch.Tensor | None
    v_scale: torch.Tensor | None


class AscendMSABaseline:
    """Prepare immutable metadata once; time native Index and Attention together.

    Use the vLLM-Ascend 0.32 public API for the validation baseline. The ops
    module owns Index and Attention dispatch; Decode passes the returned
    indices and counts directly to the 0.32 Attention entry.
    """

    def __init__(
        self,
        ops: Any,
        data: Any,
        *,
        causal_mask: torch.Tensor,
        output: torch.Tensor,
        seq_len: int,
        num_kv_heads: int,
        topk: int,
        init_blocks: int,
        local_blocks: int,
        decode: bool,
        decode_query_len: int,
    ) -> None:
        self.decode = decode
        self.data = data
        self.index = (
            ops.minimax_m3_index_decode if decode else ops.minimax_m3_index_prefill
        )
        self.attention = (
            ops.minimax_m3_sparse_attn_decode if decode else ops.minimax_m3_sparse_attn
        )
        cu_q = data.cu_q.to(dtype=torch.int32).contiguous()
        seq_lens = data.seq_lens.to(dtype=torch.int32).contiguous()
        context_lens = data.prefix_lens.to(dtype=torch.int32).contiguous()
        block_table = data.block_table.to(dtype=torch.int32).contiguous()
        # Match the model metadata builder: floor(context tokens / KV page size).
        start_loc = torch.div(context_lens, 128, rounding_mode="floor")
        query_len = data.q.shape[0] // seq_lens.numel()
        self.index_kwargs = dict(
            idx_q=data.idx_q,
            index_kv_cache=data.index_kv_cache,
            block_table=block_table,
            cu_seqlens_q=cu_q,
            seq_lens=seq_lens,
            context_lens=context_lens,
            start_loc=start_loc,
            causal_mask=causal_mask,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
        )
        self.attention_kwargs = dict(
            q=data.q,
            kv_cache=data.kv_cache,
            block_table=block_table,
            seq_lens=seq_lens,
            num_kv_heads=num_kv_heads,
            sm_scale=data.sm_scale,
            output=output,
        )
        if decode:
            self.index_kwargs["decode_query_len"] = decode_query_len
            self.attention_kwargs["decode_query_len"] = decode_query_len
        else:
            self.index_kwargs.update(max_query_len=query_len, max_seq_len=seq_len)
            self.attention_kwargs.update(
                cu_seqlens_q=cu_q,
                prefix_lens=context_lens,
                max_query_len=query_len,
            )
            # These scheduling arguments are part of the 0.32 prefill API.
            # Match model-side metadata preparation outside per-layer timing.
            block_lens = torch.div(seq_lens + BLOCK - 1, BLOCK, rounding_mode="floor")
            self.attention_kwargs.update(
                total_kv_blocks=int(block_lens.sum().item()),
                max_kv_blocks=int(block_lens.max().item()),
            )

    def __call__(self) -> None:
        # Conversion belongs to the measured invocation, on both providers.
        from flag_attn.runtime.backend._ascend.msa.index_topk import to_bf16
        from flag_attn.runtime.backend._ascend.msa.sparse_attn import prepare_kv_cache

        index_kwargs = dict(self.index_kwargs)
        attention_kwargs = dict(self.attention_kwargs)
        index_kwargs["idx_q"] = to_bf16(self.data.idx_q)
        index_kwargs["index_kv_cache"] = to_bf16(self.data.index_kv_cache)
        attention_kwargs["q"] = to_bf16(self.data.q)
        packed = (
            prepare_kv_cache(self.data.kv_cache, self.data.k_scale, self.data.v_scale)
            if isinstance(self.data.kv_cache, torch.Tensor) else self.data.kv_cache
        )
        if isinstance(packed, torch.Tensor):
            head_dim = self.data.q.shape[-1]
            attention_kwargs["kv_cache"] = (
                packed[..., :head_dim].permute(0, 2, 1, 3).contiguous(),
                packed[..., head_dim:].permute(0, 2, 1, 3).contiguous(),
            )
        if self.decode:
            indices, counts = self.index(**index_kwargs)
            self.attention(
                topk_idx=indices,
                select_num_idx=counts,
                **attention_kwargs,
            )
        else:
            indices = self.index(**index_kwargs)
            self.attention(topk_idx=indices, **attention_kwargs)

def _require_cuda() -> None:
    if not (test_backend.supports_operator("minimax_m3_sparse_attn") or test_backend.supports_operator("minimax_m3_sparse_attn_decode")):
        raise RuntimeError("This benchmark requires an available accelerator.")


def _encode_fp8(value: torch.Tensor, scale: float) -> torch.Tensor:
    if FP8_DTYPE is None:
        raise RuntimeError("This PyTorch build does not provide float8_e4m3fn.")
    if runtime.device.vendor_name == "ascend":
        # Input generation is outside timing; transfer bytes to avoid native FP8 casts.
        encoded = (value.cpu() / scale).to(FP8_DTYPE)
        return encoded.view(torch.uint8).to(value.device).view(FP8_DTYPE)
    return (value / scale).to(FP8_DTYPE)


def _random_storage(
    shape: tuple[int, ...],
    device: torch.device,
    fp8: bool,
    scale: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    # Generate in BF16 because torch.randn support for FP8 is version-dependent.
    value = (
        torch.randn(
            shape,
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.5
    )
    return _encode_fp8(value, scale) if fp8 else value


def make_data(
    batch: int,
    seq_len: int,
    num_kv_heads: int,
    num_heads: int,
    device: torch.device,
    dtype_name: str,
    *,
    decode: bool,
    decode_qlen: int,
    query_len: int | None = None,
    randomize_pages: bool = True,
    generator: torch.Generator | None = None,
) -> MSAData:
    if num_heads % num_kv_heads != 0:
        raise ValueError("num_heads must be divisible by num_kv_heads")
    if dtype_name not in {"bf16", "fp8"}:
        raise ValueError(f"unsupported dtype: {dtype_name}")
    if dtype_name == "fp8" and FP8_DTYPE is None:
        raise RuntimeError("FP8 was requested but float8_e4m3fn is unavailable.")

    storage_dtype = torch.bfloat16 if dtype_name == "bf16" else FP8_DTYPE
    blocks_per_request = (seq_len + BLOCK - 1) // BLOCK
    total_blocks = batch * blocks_per_request
    q_stride = decode_qlen if decode else (seq_len if query_len is None else query_len)
    total_q = batch * q_stride

    q = (
        torch.randn(
            (total_q, num_heads, HEAD_DIM),
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.5
    )
    idx_q = _random_storage(
        (total_q, num_kv_heads, HEAD_DIM),
        device,
        dtype_name == "fp8",
        generator=generator,
    )
    k_cont = _random_storage(
        (total_blocks * BLOCK, num_kv_heads, HEAD_DIM),
        device,
        dtype_name == "fp8",
        KV_SCALE,
        generator,
    )
    v_cont = _random_storage(
        (total_blocks * BLOCK, num_kv_heads, HEAD_DIM),
        device,
        dtype_name == "fp8",
        KV_SCALE,
        generator,
    )
    index_k_cont = _random_storage(
        (total_blocks * BLOCK, HEAD_DIM),
        device,
        dtype_name == "fp8",
        generator=generator,
    )

    kv_cache = torch.empty(
        (total_blocks, num_kv_heads, BLOCK, 2 * HEAD_DIM),
        device=device,
        dtype=storage_dtype,
    )
    k_paged = k_cont.reshape(total_blocks, BLOCK, num_kv_heads, HEAD_DIM).permute(
        0, 2, 1, 3
    )
    v_paged = v_cont.reshape(total_blocks, BLOCK, num_kv_heads, HEAD_DIM).permute(
        0, 2, 1, 3
    )
    if dtype_name == "fp8" and runtime.device.vendor_name == "ascend":
        kv_cache.view(torch.uint8)[..., :HEAD_DIM] = k_paged.view(torch.uint8)
        kv_cache.view(torch.uint8)[..., HEAD_DIM:] = v_paged.view(torch.uint8)
    else:
        kv_cache[..., :HEAD_DIM] = k_paged
        kv_cache[..., HEAD_DIM:] = v_paged
    index_kv_cache = index_k_cont.reshape(total_blocks, BLOCK, HEAD_DIM)

    physical_pages = torch.randperm(total_blocks, device=device, generator=generator)
    if not randomize_pages:
        physical_pages = torch.arange(total_blocks, device=device)
    # Force identity page ordering for FP8 inputs.
    if dtype_name == "fp8":
        physical_pages = torch.arange(total_blocks, device=device)
        randomize_pages = False  # Skip the page-remapping step below.
    block_table = physical_pages.reshape(batch, blocks_per_request).to(torch.int32)
    if randomize_pages:
        kv_cache = kv_cache[physical_pages.argsort()].contiguous()
        index_kv_cache = index_kv_cache[physical_pages.argsort()].contiguous()

    cu_q = torch.arange(
        0,
        (batch + 1) * q_stride,
        q_stride,
        device=device,
        dtype=torch.int32,
    )
    seq_lens = torch.full((batch,), seq_len, device=device, dtype=torch.int32)
    prefix_lens = torch.full_like(seq_lens, seq_len - q_stride)
    if dtype_name == "fp8":
        k_scale = torch.tensor([KV_SCALE], device=device, dtype=torch.float32)
        v_scale = torch.tensor([KV_SCALE], device=device, dtype=torch.float32)
    else:
        k_scale = v_scale = None
    return MSAData(
        q,
        idx_q,
        kv_cache,
        index_kv_cache,
        block_table,
        cu_q,
        seq_lens,
        prefix_lens,
        HEAD_DIM**-0.5,
        k_scale,
        v_scale,
    )


def _call_sparse(
    fn: Callable,
    data: MSAData,
    topk_idx: torch.Tensor,
    output: torch.Tensor,
    *,
    decode: bool,
    max_query_len: int,
    num_kv_heads: int,
    decode_qlen: int,
) -> None:
    common = dict(
        q=data.q,
        kv_cache=data.kv_cache,
        topk_idx=topk_idx,
        block_table=data.block_table,
        sm_scale=data.sm_scale,
        output=output,
    )
    if decode:
        common.update(
            seq_lens=data.seq_lens,
            num_kv_heads=num_kv_heads,
            decode_query_len=decode_qlen,
        )
    else:
        common.update(
            cu_seqlens_q=data.cu_q,
            seq_lens=data.seq_lens,
            prefix_lens=data.prefix_lens,
            max_query_len=max_query_len,
            num_kv_heads=num_kv_heads,
        )
    if data.k_scale is not None:
        common.update(k_scale=data.k_scale, v_scale=data.v_scale)
    fn(**common)


def run_prefill(
    index_score: Callable,
    index_topk: Callable,
    sparse_attn: Callable,
    data: MSAData,
    seq_len: int,
    num_kv_heads: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    output: torch.Tensor,
) -> None:
    query_len = data.q.shape[0] // data.seq_lens.numel()
    scores = index_score(
        data.idx_q,
        data.index_kv_cache,
        data.block_table,
        data.cu_q,
        data.seq_lens,
        data.prefix_lens,
        query_len,
        seq_len,
        num_kv_heads,
    )
    topk_idx = index_topk(
        scores,
        data.cu_q,
        data.prefix_lens,
        query_len,
        topk,
        init_blocks,
        local_blocks,
    )
    _call_sparse(
        sparse_attn,
        data,
        topk_idx,
        output,
        decode=False,
        max_query_len=query_len,
        num_kv_heads=num_kv_heads,
        decode_qlen=1,
    )


def run_decode(
    index_decode: Callable,
    sparse_attn_decode: Callable,
    data: MSAData,
    seq_len: int,
    num_kv_heads: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    decode_qlen: int,
    output: torch.Tensor,
) -> None:
    topk_idx = index_decode(
        data.idx_q,
        data.index_kv_cache,
        data.block_table,
        data.seq_lens,
        seq_len,
        topk,
        init_blocks,
        local_blocks,
        num_kv_heads,
        decode_qlen,
        decode_qlen,
    )
    _call_sparse(
        sparse_attn_decode,
        data,
        topk_idx,
        output,
        decode=True,
        max_query_len=1,
        num_kv_heads=num_kv_heads,
        decode_qlen=decode_qlen,
    )


def bench_fn(fn: Callable, warmup: int, rep: int) -> float:
    for _ in range(3):
        fn()
    test_backend.device_fn.synchronize()
    return float(
        test_backend.do_bench(fn, warmup=warmup, rep=rep, return_mode="median")
    )


def _supports_fp8_scales() -> bool:
    if not VLLM_AVAILABLE:
        return False
    if runtime.device.vendor_name == "ascend":
        return True  # The timed adapter dequantizes FP8 storage for the 0.32 BF16 API.
    try:
        prefill_params = inspect.signature(vllm_sparse_attn).parameters
        decode_params = inspect.signature(vllm_sparse_attn_decode).parameters
    except (TypeError, ValueError):
        return False
    return (
        "k_scale" in prefill_params
        and "v_scale" in prefill_params
        and ("k_scale" in decode_params and "v_scale" in decode_params)
    )


def _sparse_kv_layout(fn: Callable) -> str:
    """Infer the cache contract from the actual vLLM wrapper's stride accesses."""
    try:
        source = inspect.getsource(inspect.unwrap(fn))
        tree = ast.parse(textwrap.dedent(source))
    except (OSError, TypeError, SyntaxError) as exc:
        raise RuntimeError(
            f"Cannot inspect vLLM {fn.__name__} KV cache layout; refusing to "
            "report an unverified speedup."
        ) from exc

    indices: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if not (
            isinstance(node.func.value, ast.Name)
            and node.func.value.id == "kv_cache"
            and node.func.attr == "stride"
        ):
            continue
        if (
            len(node.args) != 1
            or node.keywords
            or not isinstance(node.args[0], ast.Constant)
            or type(node.args[0].value) is not int
        ):
            raise RuntimeError(
                f"Ambiguous vLLM {fn.__name__} KV cache stride access; "
                "cannot select a safe cache layout."
            )
        indices.add(node.args[0].value)

    layouts = {
        frozenset(range(4)): "packed4d",
        frozenset(range(5)): "split5d",
    }
    layout = layouts.get(frozenset(indices))
    if layout is None:
        raise RuntimeError(
            f"Unknown vLLM {fn.__name__} KV cache stride indices "
            f"{sorted(indices)}; cannot select a safe cache layout."
        )
    return layout


def _vllm_kv_layout(prefill: Callable, decode: Callable) -> str:
    prefill_layout = _sparse_kv_layout(prefill)
    decode_layout = _sparse_kv_layout(decode)
    if prefill_layout != decode_layout:
        raise RuntimeError(
            "vLLM prefill/decode KV cache layouts differ: "
            f"{prefill_layout} vs {decode_layout}."
        )
    return prefill_layout


def _vllm_data(data: MSAData, layout: str) -> MSAData:
    if layout == "packed4d":
        return data
    if layout == "ascend":
        if data.kv_cache.dtype in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)):
            return data
        # Explicit K/V tensors avoid ambiguity when both page count and the
        # K/V axis happen to have size two. Prepare native storage before timing.
        cache = data.kv_cache
        key = cache[..., :HEAD_DIM].permute(0, 2, 1, 3).contiguous()
        value = cache[..., HEAD_DIM:].permute(0, 2, 1, 3).contiguous()
        return replace(data, kv_cache=(key, value))
    if layout != "split5d":
        raise ValueError(f"Unsupported vLLM KV cache layout: {layout}")
    cache = data.kv_cache
    if cache.ndim != 4 or cache.shape[-1] != 2 * HEAD_DIM:
        raise ValueError(f"Unexpected FlagAttention KV cache shape: {tuple(cache.shape)}")
    blocks, heads, tokens, _ = cache.shape
    # 4D: [block, head, token, K|V] -> 5D: [block, K/V, token, head, dim].
    # Convert after physical pages are randomized, preserving block_table indices.
    legacy_cache = (
        cache.reshape(blocks, heads, tokens, 2, HEAD_DIM)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
    )
    return replace(data, kv_cache=legacy_cache)


def _check_outputs(
    flag_output: torch.Tensor,
    vllm_output: torch.Tensor,
    *,
    shape: tuple[int, int, int, int, int],
    dtype_name: str,
    mode: str,
    layout: str,
) -> float:
    context = f"{mode}, {dtype_name}, shape={shape}, vLLM layout={layout}"
    # Keep the benchmark outputs on GPU, but do the accuracy work on CPU. A
    # full-size GPU assert_close can need several times the output's size in
    # temporary tensors, even when the two outputs match.
    flag_cpu = flag_output.detach().cpu()
    vllm_cpu = vllm_output.detach().cpu()
    for provider, output in (("FlagAttention", flag_cpu), ("vLLM", vllm_cpu)):
        for chunk in output.reshape(-1).split(OUTPUT_CHECK_CHUNK_ELEMENTS):
            if not torch.isfinite(chunk).all().item():
                raise AssertionError(f"{provider} produced NaN or Inf ({context})")

    atol, rtol = (
        (FP8_ATOL, FP8_RTOL) if dtype_name == "fp8" else (BF16_ATOL, BF16_RTOL)
    )
    if (
        flag_output.shape != vllm_output.shape
        or flag_output.dtype != vllm_output.dtype
        or flag_output.device != vllm_output.device
        or flag_output.layout != vllm_output.layout
    ):
        raise AssertionError(
            f"FlagAttention/vLLM output mismatch ({context}); "
            f"metadata differs: shape={tuple(flag_output.shape)}/{tuple(vllm_output.shape)}, "
            f"dtype={flag_output.dtype}/{vllm_output.dtype}, "
            f"device={flag_output.device}/{vllm_output.device}, "
            f"layout={flag_output.layout}/{vllm_output.layout}"
        )

    flag_flat = flag_cpu.reshape(-1)
    vllm_flat = vllm_cpu.reshape(-1)
    try:
        for flag_chunk, vllm_chunk in zip(
            flag_flat.split(OUTPUT_CHECK_CHUNK_ELEMENTS),
            vllm_flat.split(OUTPUT_CHECK_CHUNK_ELEMENTS),
        ):
            torch.testing.assert_close(flag_chunk, vllm_chunk, atol=atol, rtol=rtol)
    except AssertionError as exc:
        max_abs_diff = 0.0
        for flag_chunk, vllm_chunk in zip(
            flag_flat.split(OUTPUT_CHECK_CHUNK_ELEMENTS),
            vllm_flat.split(OUTPUT_CHECK_CHUNK_ELEMENTS),
        ):
            if flag_chunk.numel():
                diff = (flag_chunk.float() - vllm_chunk.float()).abs()
                max_abs_diff = max(max_abs_diff, diff.max().item())
        raise AssertionError(
            f"FlagAttention/vLLM output mismatch ({context}); "
            f"max_abs_diff={max_abs_diff:.6g}, atol={atol}, rtol={rtol}"
        ) from exc

    dot = flag_norm_sq = vllm_norm_sq = 0.0
    for flag_chunk, vllm_chunk in zip(
        flag_flat.split(OUTPUT_CHECK_CHUNK_ELEMENTS),
        vllm_flat.split(OUTPUT_CHECK_CHUNK_ELEMENTS),
    ):
        flag_values = flag_chunk.float().double()
        vllm_values = vllm_chunk.float().double()
        dot += torch.dot(flag_values, vllm_values).item()
        flag_norm_sq += torch.dot(flag_values, flag_values).item()
        vllm_norm_sq += torch.dot(vllm_values, vllm_values).item()
    if flag_norm_sq == 0 and vllm_norm_sq == 0:
        return 1.0
    denominator = max(
        math.sqrt(flag_norm_sq) * math.sqrt(vllm_norm_sq),
        torch.finfo(torch.float32).tiny,
    )
    return max(-1.0, min(1.0, dot / denominator))


def _bench_steps(
    data: MSAData,
    decode: bool,
    args: MSABenchmarkArgs,
    shape: tuple[int, int, int, int, int],
) -> dict[str, float]:
    batch, query_len, seq_len, num_kv_heads, _ = shape
    output = torch.empty_like(data.q)
    if decode:

        def index_decode() -> torch.Tensor:
            return minimax_m3_index_decode(
                data.idx_q,
                data.index_kv_cache,
                data.block_table,
                data.seq_lens,
                seq_len,
                args.topk,
                args.init_blocks,
                args.local_blocks,
                num_kv_heads,
                args.decode_qlen,
                args.decode_qlen,
            )

        topk_idx = index_decode()

        def attention() -> None:
            _call_sparse(
                partial(minimax_m3_sparse_attn, stage="decode"),
                data,
                topk_idx,
                output,
                decode=True,
                max_query_len=1,
                num_kv_heads=num_kv_heads,
                decode_qlen=args.decode_qlen,
            )

        attention()
        test_backend.device_fn.synchronize()
        return {
            "index_decode": bench_fn(index_decode, args.warmup, args.rep),
            "attention_decode": bench_fn(attention, args.warmup, args.rep),
        }

    scores: torch.Tensor | None = None
    topk_idx: torch.Tensor | None = None

    def index_score() -> None:
        nonlocal scores
        scores = minimax_m3_index_score(
            data.idx_q,
            data.index_kv_cache,
            data.block_table,
            data.cu_q,
            data.seq_lens,
            data.prefix_lens,
            query_len,
            seq_len,
            num_kv_heads,
        )

    def index_topk() -> None:
        nonlocal topk_idx
        assert scores is not None
        topk_idx = minimax_m3_index_topk(
            scores,
            data.cu_q,
            data.prefix_lens,
            query_len,
            args.topk,
            args.init_blocks,
            args.local_blocks,
        )

    def attention() -> None:
        assert topk_idx is not None
        _call_sparse(
            minimax_m3_sparse_attn,
            data,
            topk_idx,
            output,
            decode=False,
            max_query_len=query_len,
            num_kv_heads=num_kv_heads,
            decode_qlen=1,
        )

    index_score()
    index_topk()
    attention()
    test_backend.device_fn.synchronize()
    return {
        "index_score": bench_fn(index_score, args.warmup, args.rep),
        "index_topk": bench_fn(index_topk, args.warmup, args.rep),
        "attention": bench_fn(attention, args.warmup, args.rep),
    }


def _parse_shape(value: str) -> tuple[int, int, int, int]:
    try:
        shape = tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise ValueError(
            "--shape must contain four comma-separated integers: "
            "batch,seq_len,num_kv_heads,num_heads"
        ) from exc
    if len(shape) != 4 or any(item <= 0 for item in shape):
        raise ValueError(
            "--shape must contain four positive integers: "
            "batch,seq_len,num_kv_heads,num_heads"
        )
    return shape


def _get_shapes(args: MSABenchmarkArgs) -> list[tuple[int, int, int, int, int]]:
    shapes = DECODE_SHAPES if args.decode else PREFILL_SHAPES
    return [(b, args.decode_qlen if args.decode else q, seq, kh, h) for b, q, seq, kh, h in shapes]


def _format_columns(columns: list[tuple[str, int]]) -> str:
    return "  ".join(f"{value:>{width}s}" for value, width in columns)


def _run_dtype(
    args: MSABenchmarkArgs,
    dtype_name: str,
    record_property: Callable[[str, object], None] | None = None,
) -> None:
    run_vllm = (
        VLLM_AVAILABLE
        and runtime.device.vendor_name in VLLM_BASELINE_VENDORS
        and not args.no_vllm
    )
    if dtype_name == "fp8" and run_vllm and not _supports_fp8_scales():
        print("[baseline] vLLM FP8 skipped: k_scale/v_scale are unavailable")
        run_vllm = False
    vllm_layout = None
    if run_vllm:
        vllm_layout = (
            "ascend" if runtime.device.vendor_name == "ascend"
            else _vllm_kv_layout(vllm_sparse_attn, vllm_sparse_attn_decode)
        )

    check_outputs = runtime.device.vendor_name != "ascend"
    mode = f"decode qlen={args.decode_qlen}" if args.decode else "prefill"
    use_identity_pages = args.identity_pages or dtype_name == "fp8"
    page_mode = "identity" if use_identity_pages else "random"
    print(f"\nMiniMax M3 paged sparse attention ({mode})")
    print(
        f"dtype={dtype_name}, topk={args.topk}, "
        f"init/local={args.init_blocks}/{args.local_blocks}, "
        f"pages={page_mode}, seed={args.seed}, "
        f"warmup={args.warmup}ms, rep={args.rep}ms"
    )
    print("Timing: eager execution with backend device events")
    if run_vllm:
        if check_outputs:
            print(f"vLLM KV cache layout: {vllm_layout}; outputs checked before timing")
        else:
            print(f"vLLM KV cache layout: {vllm_layout}")
        print("Provider order: alternates by shape")
    else:
        print("vLLM baseline: unavailable; FlagAttn only")

    headers = [("Shape [B,Q,S,KVH,H]", 28), ("FlagAttn(ms)", 13)]
    if run_vllm:
        headers.extend([("vLLM(ms)", 10), ("vLLM/ours", 10)])
        if check_outputs:
            headers.extend([("Cosine", 9), ("Match", 6)])
    if args.per_step:
        if args.decode:
            headers.extend([("IdxDec(ms)", 11), ("AttnDec(ms)", 11)])
        else:
            headers.extend([("Score(ms)", 10), ("TopK(ms)", 10), ("Attn(ms)", 10)])
    separator = "-" * len(_format_columns(headers))
    print(separator)
    print(_format_columns(headers))
    print(separator)

    device = torch.device(test_backend.device)
    ascend_native = run_vllm and runtime.device.vendor_name == "ascend"
    # The model also prepares this reusable CANN mask outside per-layer calls.
    causal_mask = (
        AttentionMaskBuilder(device).get_splitfuse_attn_mask() if ascend_native else None
    )
    recorder = BenchmarkRecorder(
        record_property,
        op_name="minimax_m3_sparse_attn",
        dtype=str(torch.bfloat16 if dtype_name == "bf16" else FP8_DTYPE),
        baseline=("vLLM-Ascend" if runtime.device.vendor_name == "ascend" else "vLLM") if run_vllm else None,
        baseline_module=vllm_sparse_attn.__module__ if run_vllm else None,
        baseline_index_module=vllm_index_decode.__module__ if run_vllm else None,
        **(
            {"baseline_api": "vllm-ascend-public", "baseline_source_file": vllm_msa_npu.__file__}
            if ascend_native else {}
        ),
        vllm_kv_layout=vllm_layout,
        phase="decode" if args.decode else "prefill",
        topk=args.topk,
        decode_qlen=args.decode_qlen if args.decode else None,
    )
    for shape_index, shape in enumerate(_get_shapes(args)):
        batch, query_len, seq_len, num_kv_heads, num_heads = shape
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"Invalid shape {shape}: num_heads must be divisible by " "num_kv_heads"
            )
        if args.decode and args.decode_qlen > seq_len:
            raise ValueError(
                f"Invalid shape {shape}: decode_qlen={args.decode_qlen} "
                "cannot exceed seq_len"
            )

        generator = torch.Generator(device="cpu" if device.type == "gcu" else device)
        generator.manual_seed(args.seed + shape_index + (100_000 if args.decode else 0))
        data = make_data(
            batch,
            seq_len,
            num_kv_heads,
            num_heads,
            device,
            dtype_name,
            decode=args.decode,
            decode_qlen=args.decode_qlen,
            query_len=query_len,
            randomize_pages=not use_identity_pages,
            generator=generator,
        )
        vllm_data = _vllm_data(data, vllm_layout) if run_vllm and vllm_layout else None
        flag_attn_output = torch.empty_like(data.q)
        vllm_output = torch.empty_like(data.q) if run_vllm else None

        def flag_attn_run() -> None:
            if args.decode:
                run_decode(
                    minimax_m3_index_decode,
                    partial(minimax_m3_sparse_attn, stage="decode"),
                    data,
                    seq_len,
                    num_kv_heads,
                    args.topk,
                    args.init_blocks,
                    args.local_blocks,
                    args.decode_qlen,
                    flag_attn_output,
                )
            else:
                run_prefill(
                    minimax_m3_index_score,
                    minimax_m3_index_topk,
                    minimax_m3_sparse_attn,
                    data,
                    seq_len,
                    num_kv_heads,
                    args.topk,
                    args.init_blocks,
                    args.local_blocks,
                    flag_attn_output,
                )

        ascend_baseline = None
        if ascend_native and run_vllm:
            assert vllm_data is not None and vllm_output is not None
            assert causal_mask is not None
            ascend_baseline = AscendMSABaseline(
                vllm_msa_npu,
                vllm_data,
                causal_mask=causal_mask,
                output=vllm_output,
                seq_len=seq_len,
                num_kv_heads=num_kv_heads,
                topk=args.topk,
                init_blocks=args.init_blocks,
                local_blocks=args.local_blocks,
                decode=args.decode,
                decode_query_len=args.decode_qlen,
            )

        def vllm_run() -> None:
            assert vllm_output is not None
            assert vllm_data is not None
            if args.decode:
                run_decode(
                    vllm_index_decode,
                    vllm_sparse_attn_decode,
                    vllm_data,
                    seq_len,
                    num_kv_heads,
                    args.topk,
                    args.init_blocks,
                    args.local_blocks,
                    args.decode_qlen,
                    vllm_output,
                )
            else:
                run_prefill(
                    vllm_index_score,
                    vllm_index_topk,
                    vllm_sparse_attn,
                    vllm_data,
                    seq_len,
                    num_kv_heads,
                    args.topk,
                    args.init_blocks,
                    args.local_blocks,
                    vllm_output,
                )

        if ascend_baseline is not None:
            vllm_run = ascend_baseline

        vllm_ms = None
        accuracy = None
        can_compare = run_vllm
        if can_compare:
            flag_attn_run()
            try:
                vllm_run()
                test_backend.device_fn.synchronize()
            except Exception as error:
                print(f"[baseline] vLLM skipped: {error}")
                run_vllm = can_compare = False
        if can_compare:
            if check_outputs:
                assert vllm_output is not None and vllm_layout is not None
                accuracy = _check_outputs(
                    flag_attn_output,
                    vllm_output,
                    shape=shape,
                    dtype_name=dtype_name,
                    mode=mode,
                    layout=vllm_layout,
                )
            providers = (
                (("flag_attn", flag_attn_run), ("vllm", vllm_run))
                if shape_index % 2 == 0
                else (("vllm", vllm_run), ("flag_attn", flag_attn_run))
            )
            timings = {
                name: bench_fn(fn, args.warmup, args.rep) for name, fn in providers
            }
            flag_attn_ms = timings["flag_attn"]
            vllm_ms = timings["vllm"]
        else:
            flag_attn_ms = bench_fn(flag_attn_run, args.warmup, args.rep)

        steps = _bench_steps(data, args.decode, args, shape) if args.per_step else {}
        row = [
            (f"{batch}x{query_len}x{seq_len}x{num_kv_heads}x{num_heads}", 28),
            (f"{flag_attn_ms:.4f}", 13),
        ]
        if vllm_layout is not None:
            row.extend(
                [
                    (f"{vllm_ms:.4f}" if can_compare else "N/A", 10),
                    (f"{vllm_ms / flag_attn_ms:.2f}x" if can_compare else "N/A", 10),
                ]
            )
            if check_outputs:
                row.extend([
                    (f"{accuracy:.6f}" if can_compare else "N/A", 9),
                    ("pass" if can_compare else "N/A", 6),
                ])
        if args.per_step:
            if args.decode:
                row.extend(
                    [
                        (f"{steps['index_decode']:.4f}", 11),
                        (f"{steps['attention_decode']:.4f}", 11),
                    ]
                )
            else:
                row.extend(
                    [
                        (f"{steps['index_score']:.4f}", 10),
                        (f"{steps['index_topk']:.4f}", 10),
                        (f"{steps['attention']:.4f}", 10),
                    ]
                )
        print(_format_columns(row))
        sys.stdout.flush()
        recorder.add(
            shape_detail=shape,
            latency_base=vllm_ms,
            latency=flag_attn_ms,
            steps=steps,
            **({"accuracy": accuracy} if check_outputs else {}),
        )

        # Release this shape before make_data allocates the next one. The
        # closures and provider tuple also hold references to GPU tensors.
        if can_compare:
            del providers, timings
        del ascend_baseline
        del flag_attn_run, vllm_run, flag_attn_output, vllm_output, vllm_data, data, generator
        test_backend.device_fn.empty_cache()

    recorder.record()


def _selected_modes(stage: str) -> tuple[bool, ...]:
    if stage == "all": return (False, True)
    if stage == "prefill": return (False,)
    if stage == "decode": return (True,)
    raise ValueError("stage must be all, prefill or decode")


def run_benchmark(
    args: MSABenchmarkArgs,
    record_property: Callable[[str, object], None] | None = None,
) -> None:
    _require_cuda()
    if args.topk < 1:
        raise ValueError("--topk must be positive")
    if args.decode_qlen < 1:
        raise ValueError("--decode-qlen must be positive")
    if args.warmup < 0 or args.rep <= 0:
        raise ValueError("--warmup must be non-negative and --rep must be positive")
    capability = test_backend.cuda_capability()
    print(
        f"[device] {test_backend.get_device_name()} "
        f"capability={capability[0]}.{capability[1]}"
    )
    modes = _selected_modes(args.stage)
    if args.dtype not in {"all", "both", "bf16", "fp8"}:
        raise ValueError("MSA supports dtype all, bf16 or fp8")
    if args.dtype in {"fp8", "both", "all"} and not test_backend.supports_msa_fp8():
        print("[FP8] unavailable on this backend; benchmarking supported dtype only")
    if args.dtype == "fp8" and not test_backend.supports_msa_fp8():
        return
    dtypes = (
        ("bf16", "fp8")
        if args.dtype in {"all", "both"} and test_backend.supports_msa_fp8()
        else ("bf16",) if args.dtype in {"all", "both"} else (args.dtype,)
    )

    if args.no_vllm:
        print("[baseline] vLLM disabled (--no-vllm)")
    elif runtime.device.vendor_name not in VLLM_BASELINE_VENDORS:
        print(f"[baseline] no validated vLLM MSA baseline for {runtime.device.vendor_name}")
    elif VLLM_AVAILABLE:
        print("[baseline] vLLM enabled")
    else:
        print(f"[baseline] vLLM unavailable ({VLLM_IMPORT_ERROR})")

    for mode_index, decode in enumerate(modes):
        args.decode = decode
        if mode_index:
            print()
        for dtype_name in dtypes:
            _run_dtype(args, dtype_name, record_property)


# This shared benchmark runs both prefill and decode.
@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(
    not (test_backend.supports_operator("minimax_m3_sparse_attn") or test_backend.supports_operator("minimax_m3_sparse_attn_decode")), reason="requires an available accelerator"
)
def test_msa_benchmark(request, record_property) -> None:
    """Run the MSA benchmark through pytest using benchmark CLI timing options."""
    args = MSABenchmarkArgs(
        dtype=request.config.getoption("--dtype"),
        stage=request.config.getoption("--stage"),
        topk=int(request.config.getoption("--topk", default=16)),
        warmup=int(request.config.getoption("--warmup", default=DEFAULT_WARMUP)),
        rep=int(request.config.getoption("--iter", default=DEFAULT_REP)),
    )
    run_benchmark(args, record_property)


def pytest_generate_tests(metafunc):
    if "msa_benchmark_case" not in metafunc.fixturenames:
        return
    from test_minimax_sparse_attention import msa_cases

    cases = msa_cases(stage=metafunc.config.getoption("--stage"),
                      dtype=metafunc.config.getoption("--dtype"))
    if metafunc.config.getoption("--quick"):
        cases = [c for c in cases if c.tp == 4 and c.label in ("P1", "D1")]
    metafunc.parametrize("msa_benchmark_case", cases, ids=lambda case: case.id)


def _minimax_functions(data, selected):
    """Public MiniMax APIs, automatic backend choice, native input layouts."""
    import fmha_sm100 as mm
    from fmha_sm100.sparse import (
        build_k2q_csr, fp4_indexer_block_scores, sparse_atten_func, sparse_atten_nvfp4_kv_func,
    )

    c = data.case
    nb = data.pages.shape[1]
    cuk = torch.arange(c.batch + 1, device="cuda", dtype=torch.int32) * c.kv
    cup = torch.arange(c.batch + 1, device="cuda", dtype=torch.int32) * nb
    flat_pages = data.pages.flatten().contiguous()
    qlens = torch.full((c.batch,), c.q, dtype=torch.int32)
    klens = torch.full((c.batch,), c.kv, dtype=torch.int32)
    if c.packed:
        def scores():
            return fp4_indexer_block_scores(
                data.iq, data.ik, data.iqs, data.iks, data.cuq, cuk, cup,
                max_seqlen_q=c.q, max_seqlen_k=c.kv, kv_indices=flat_pages,
                fp4_format="nvfp4", causal=True, scale_layout="public")
    else:
        index_plan = mm.fmha_sm100_plan(qlens, klens, c.heads, causal=True, page_size=128, output_maxscore=True)
        index_k = data.ik.unsqueeze(1).contiguous()

        def scores():
            return mm.fmha_sm100(data.iq, index_k, index_k, index_plan, sm_scale=1.,
                                 kv_indices=flat_pages, output_o=False, output_maxscore=True)[1]

    def select():
        return mm.sparse_topk_select(scores(), c.topk, num_valid_pages=nb)

    if c.dtype in ("bf16", "fp8"):
        plan = mm.fmha_sm100_plan(qlens, klens, c.heads * c.gqa, num_kv_heads=c.heads,
                                 qo_offset=klens-qlens, page_size=128, kv_block_num=c.topk,
                                 causal=True, use_fp8_kvcache=c.dtype == "fp8")
        output = torch.empty_like(data.output)

        def attention(ids):
            return mm.fmha_sm100(data.q, data.k, data.v, plan, kv_indices=flat_pages,
                                 kv_block_indexes=ids, sm_scale=128**-.5, out=output,
                                 output_maxscore=False, output_o=True)[0]

        fixed = selected.permute(1, 0, 2).contiguous()
        return lambda: attention(fixed), lambda: attention(select()), "fmha_sm100(auto)"

    def attention(ids):
        ptr, rows, schedule = build_k2q_csr(
            ids, data.cuq, cuk, 128, total_k=c.batch*c.kv, max_seqlen_k=c.kv,
            max_seqlen_q=c.q, total_rows=c.batch*nb, qhead_per_kv=c.gqa, return_schedule=True)
        kwargs = dict(cu_seqlens_q=data.cuq, cu_seqlens_k=cuk, max_seqlen_q=c.q,
                      max_seqlen_k=c.kv, causal=True, softmax_scale=128**-.5,
                      page_table=data.pages, seqused_k=data.seq, schedule=schedule,
                      return_softmax_lse=False)
        if c.packed:
            return sparse_atten_nvfp4_kv_func(data.q, data.k, data.v, data.ks_storage, data.vs_storage,
                                             data.kg, data.vg, ptr, rows, c.topk, **kwargs)
        return sparse_atten_func(data.q, data.k, data.v, ptr, rows, c.topk, **kwargs)

    return (lambda: attention(selected), lambda: attention(select().permute(1, 0, 2).contiguous()),
            "sparse_atten_nvfp4_kv_func" if c.packed else "sparse_atten_func")


@pytest.mark.minimax_m3_sparse_attn
def test_msa_minimax_benchmark(msa_benchmark_case, request, record_property):
    """Manual SM100 matrix: performance only, no reference-result filtering."""
    if not test_backend.is_nvidia() or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("MiniMax MSA benchmark requires NVIDIA SM100")
    # Selecting this entry point requires a working MiniMax installation.
    import fmha_sm100
    from test_minimax_sparse_attention import DTYPES, make_msa_inputs
    from flag_attn.testing.minimax_sparse_attention import reference_selection

    c = msa_benchmark_case
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        data = make_msa_inputs(c)
        # Shared reference-owned Top-K is preparation, not a correctness gate.
        # Each timed full chain recomputes its own native selection.
        selected = reference_selection(data)
        minimax_attention, minimax_chain, entry = _minimax_functions(data, selected)
        functions = {
            "flag_attention": lambda: data.attention(selected), "minimax_attention": minimax_attention,
            "flag_chain": lambda: data.attention(data.select()), "minimax_chain": minimax_chain,
        }
        values = {name: bench_fn(fn, DEFAULT_WARMUP, DEFAULT_REP) for name, fn in functions.items()}
        for phase in ("attention", "chain"):
            recorder = BenchmarkRecorder(record_property, op_name="minimax_m3_sparse_attn",
                                         dtype=DTYPES[c.dtype], mode=c.stage, baseline="MiniMax MSA",
                                         baseline_entry=entry, baseline_module=fmha_sm100.__file__)
            shape = (c.batch, c.q, c.kv, c.heads, c.heads * c.gqa)
            recorder.add(shape_detail=[shape, {"phase": phase}], case_id=c.id,
                         latency=values["flag_" + phase], latency_base=values["minimax_" + phase])
            recorder.record()
        print(c.id, {name + "_us": round(value * 1000, 3) for name, value in values.items()}, flush=True)
    finally:
        torch.set_float32_matmul_precision(previous)
