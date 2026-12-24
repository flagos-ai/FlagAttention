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

"""Gated delta rule benchmarks against vLLM on NVIDIA and T-Head PPU, and FLA on Ascend."""

import importlib
from contextlib import contextmanager, nullcontext
from functools import lru_cache, partial
from typing import Callable

import pytest
import torch
import triton

from benchmark.recording import BenchmarkRecorder
from gdn_utils import benchmark_callable, graph_benchmark_enabled

from flag_attn.testing import backend as test_backend
from flag_attn import chunk_gated_delta_rule
from flag_attn.utils import has_triton_tle

_fla_gdn = None
if test_backend.device == "npu":
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_gdn
    except ImportError:
        pass

_IS_PPU = test_backend.runtime.device.vendor_name == "thead"
ASSERT_RATIO = 0.01
WARMUP = 10
REPETITIONS = 50
SHAPES = [
    (1, 8192, 96, 128, 128),
    (2, 16384, 16, 128, 128),
    (4, 2048, 16, 128, 128),
    (4, 4096, 64, 128, 128),
    (8, 1024, 8, 64, 64),
    (8, 2048, 32, 256, 256),
]
DTYPES = (torch.float16, torch.bfloat16)


def _cuda_tle_available() -> bool:
    return test_backend.is_nvidia() and has_triton_tle(3, 6, 0)


@lru_cache(maxsize=1)
def _require_vllm_reference():
    if not (test_backend.is_nvidia() or _IS_PPU):
        return None
    try:
        return importlib.import_module("vllm.third_party.flash_linear_attention.ops.chunk").chunk_gated_delta_rule_fwd
    except (ImportError, RuntimeError) as exc:
        # Optional native baselines can be absent or incompatible with the
        # installed CUDA runtime. Candidate timings must still be recorded.
        print(f"[GDN baseline unavailable] {exc}")
        return None


@contextmanager
def _use_optimized_tle():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("FLAG_ATTN_CHUNK_GATED_DELTA_RULE_TLE", "1")
        patch.setenv("FLAG_ATTN_CHUNK_GDR_RECOMPUTE_TLE", "0")
        patch.setenv("FLAG_ATTN_CHUNK_GDR_TWO_KERNEL_TLE", "1")
        patch.setenv("FLAG_ATTN_CHUNK_GDR_HYBRID_TLE", "1")
        yield


def _make_inputs(shape: tuple[int, int, int, int, int], dtype: torch.dtype):
    B, T, H, K, V = shape
    q = torch.randn(B, T, H, K, device=test_backend.device, dtype=dtype) / (K**0.5)
    k = torch.randn(B, T, H, K, device=test_backend.device, dtype=dtype) / (K**0.5)
    v = torch.randn(B, T, H, V, device=test_backend.device, dtype=dtype)
    g = (-torch.rand(B, T, H, device=test_backend.device, dtype=torch.float32) * 0.1).to(dtype)
    beta = torch.rand(B, T, H, device=test_backend.device, dtype=dtype).sigmoid()
    return q, k, v, g, beta, K**-0.5


def _call_vllm_reference(inputs):
    q, k, v, g, beta, scale = inputs
    value = _require_vllm_reference()(q, k, v, g, beta, scale=scale, initial_state=None, output_final_state=True)
    return value[1], value[3]


def _call_flag_attn(inputs):
    q, k, v, g, beta, scale = inputs
    o, state = chunk_gated_delta_rule(q, k, v, beta, g, head_first=False, scale=scale, output_final_state=True)
    if test_backend.device == "npu":
        return o, state
    return o, state.transpose(-1, -2).contiguous()


def _assert_close(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert torch.isfinite(actual).all(), f"{name}: non-finite candidate values"
    assert torch.isfinite(expected).all(), f"{name}: non-finite baseline values"
    actual = actual.float()
    expected = expected.float()
    absolute_error = (actual - expected).abs().max().item()
    if absolute_error <= 1e-6:
        return
    error = (expected - actual).flatten().square().mean().sqrt().item()
    baseline = expected.flatten().square().mean().sqrt().item()
    ratio = error / (baseline + 1e-8)
    assert ratio < ASSERT_RATIO, f"{name} diff: abs={absolute_error:.6f} ratio={ratio:.6f} limit={ASSERT_RATIO}"


@torch.inference_mode()
def _benchmark_case(dtype: torch.dtype, shape: tuple[int, int, int, int, int]):
    torch.manual_seed(42)
    inputs = _make_inputs(shape, dtype)
    reference = None
    compare_vllm = _require_vllm_reference() is not None
    if compare_vllm and test_backend.is_nvidia():
        triton.set_allocator(
            lambda size, alignment, stream: torch.empty(size, device=inputs[0].device, dtype=torch.uint8)
        )
    if compare_vllm:
        reference = partial(_call_vllm_reference, inputs)
        expected_o, expected_final_state = reference()
    elif _fla_gdn is not None:
        q, k, v, g, beta, scale = inputs
        reference = partial(_fla_gdn, q, k, v, g, beta, scale=scale, output_final_state=True)

    baseline_ms = None
    if reference is not None:
        baseline_ms = test_backend.do_bench(
            benchmark_callable(reference),
            warmup=WARMUP, rep=REPETITIONS, return_mode="median"
        )
    with _use_optimized_tle() if _cuda_tle_available() else nullcontext():
        candidate = partial(_call_flag_attn, inputs)
        if test_backend.device != "npu":
            actual_o, actual_final_state = candidate()
            if compare_vllm:
                _assert_close("o", actual_o, expected_o)
                _assert_close("final_state", actual_final_state, expected_final_state)
            else:
                assert torch.isfinite(actual_o).all()
                assert torch.isfinite(actual_final_state).all()
        flag_attn_ms = test_backend.do_bench(
            benchmark_callable(candidate),
            warmup=WARMUP, rep=REPETITIONS, return_mode="median"
        )
    return baseline_ms, flag_attn_ms


def _shape_name(shape: tuple[int, int, int, int, int]) -> str:
    return f"B{shape[0]}_T{shape[1]}_H{shape[2]}_K{shape[3]}_V{shape[4]}"


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _speedup(baseline_ms: float | None, flag_attn_ms: float):
    return baseline_ms / flag_attn_ms if baseline_ms is not None and flag_attn_ms > 0 else None


def _print_header() -> None:
    print(f"\n{'=' * 92}")
    print("  chunk_gated_delta_rule benchmark — FWD ONLY")
    print(f"  warmup={WARMUP}ms  rep={REPETITIONS}ms")
    print(f"{'=' * 92}")
    print(
        f"{'B':>3} {'T':>6} {'H':>4} {'K':>4} {'V':>4} {'dtype':>8} "
        f"{'baseline(ms)':>12} {'flag_attn(ms)':>14} {'speedup':>9}"
    )


def _print_row(dtype, shape, baseline_ms, flag_attn_ms) -> None:
    B, T, H, K, V = shape
    baseline = "N/A" if baseline_ms is None else f"{baseline_ms:.3f}"
    ratio = _speedup(baseline_ms, flag_attn_ms)
    speedup = "N/A" if ratio is None else f"{ratio:.2f}x"
    print(
        f"{B:>3} {T:>6} {H:>4} {K:>4} {V:>4} {_dtype_name(dtype):>8} {baseline:>12} {flag_attn_ms:>14.3f} {speedup:>9}"
    )


def _print_footer() -> None:
    print(f"\n{'=' * 92}")
    print("  All done.")
    print(f"{'=' * 92}\n")


def _record_result(
    record_property: Callable[[str, object], None] | None,
    dtype: torch.dtype,
    shape: tuple[int, int, int, int, int],
    baseline_ms: float | None,
    flag_attn_ms: float,
) -> None:
    if record_property is None:
        return
    prefix = f"{_shape_name(shape)}_{_dtype_name(dtype)}"
    record_property(f"{prefix}.baseline_ms", baseline_ms)
    record_property(f"{prefix}.flagattention_ms", flag_attn_ms)
    record_property(f"{prefix}.speedup_vs_baseline", _speedup(baseline_ms, flag_attn_ms))


@pytest.mark.op_timeout(1200)
@pytest.mark.chunk_gated_delta_rule
@pytest.mark.skipif(not test_backend.is_available(), reason="requires an available accelerator")
def test_chunk_gated_delta_rule_benchmark(
    record_property: Callable[[str, object], None],
) -> None:
    run_benchmark(record_property)


def run_benchmark(
    record_property: Callable[[str, object], None] | None = None,
) -> None:
    if not test_backend.is_available():
        raise RuntimeError("GDN benchmark requires an available accelerator")
    baseline = None
    if _require_vllm_reference() is not None:
        baseline = "vLLM"
    elif _fla_gdn is not None:
        baseline = "FLA"

    if record_property is not None:
        record_property("scope", "operator_only")
        record_property("baseline", baseline)

    _print_header()
    for dtype in DTYPES:
        recorder = BenchmarkRecorder(
            record_property,
            op_name="chunk_gated_delta_rule",
            dtype=str(dtype),
            mode="operator_gpu_graph" if graph_benchmark_enabled() else "kernel",
            baseline=baseline,
            phase="forward",
        )
        print("\ndtype:", dtype)
        for shape in SHAPES:
            baseline_ms, flag_attn_ms = _benchmark_case(dtype, shape)
            _print_row(dtype, shape, baseline_ms, flag_attn_ms)
            recorder.add(shape_detail=shape, latency_base=baseline_ms, latency=flag_attn_ms)
            _record_result(record_property, dtype, shape, baseline_ms, flag_attn_ms)
            test_backend.device_fn.empty_cache()
        recorder.record()
    _print_footer()
