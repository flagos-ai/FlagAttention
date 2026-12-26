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

"""Benchmarks for `chunk_gated_delta_product` (prefill) and `fused_recurrent_gated_delta_product` (decode)."""

from __future__ import annotations

import argparse

import pytest
import torch
import torch.nn.functional as F

import flag_attn
from flag_attn.testing import backend as test_backend

try:
    from benchmark.recording import BenchmarkRecorder
except ModuleNotFoundError:
    from recording import BenchmarkRecorder

# (B, T, H, K, V, num_householder)
PREFILL_SHAPES = [
    (1, 2048, 8, 64, 64, 2),
    (2, 1024, 16, 128, 128, 2),
    (2, 2048, 16, 128, 128, 2),
    (1, 4096, 8, 128, 128, 2),
    (2, 1024, 8, 64, 64, 4),
    (1, 2048, 8, 128, 128, 4),
]

DECODE_SHAPES = [
    (1, 1, 16, 128, 128, 2),
    (8, 1, 16, 128, 128, 2),
    (32, 1, 16, 128, 128, 2),
    (64, 1, 16, 64, 64, 2),
    (32, 1, 8, 64, 64, 4),
]


def _make_inputs(
    shape: tuple[int, int, int, int, int, int],
    dtype: torch.dtype,
    with_state: bool = False,
):
    B, T, H, K, V, n_h = shape
    device = test_backend.device
    T_dp = T * n_h
    q = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1).to(dtype)
    k = F.normalize(torch.randn(B, T_dp, H, K, device=device, dtype=torch.float32), dim=-1).to(dtype)
    v = (torch.randn(B, T_dp, H, V, device=device, dtype=torch.float32) * 0.5).to(dtype)
    g = F.logsigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32) + 2.0).to(dtype)
    beta = torch.rand(B, T_dp, H, device=device, dtype=torch.float32).sigmoid().to(dtype)
    h0 = torch.randn(B, H, K, V, device=device, dtype=torch.float32) * 0.1 if with_state else None
    return q, k, v, g, beta, h0


def _load_fla_gdp():
    if not test_backend.is_nvidia():
        return None
    try:
        from fla.ops.gated_delta_product import chunk_gated_delta_product as fla_fn

        return fla_fn
    except (ImportError, OSError):
        return None


def run_benchmark(argv: list[str] = (), record_property=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--mode", choices=["prefill", "decode", "both"], default="both")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rep", type=int, default=100)
    args = parser.parse_args(argv)

    if not test_backend.supports_operator("chunk_gated_delta_product"):
        raise RuntimeError("Gated DeltaProduct benchmark requires an available accelerator")
    dtype = getattr(torch, args.dtype)
    print(f"GPU: {test_backend.get_device_name()} | dtype: {args.dtype}")

    if args.mode in ("prefill", "both"):
        fla_fn = _load_fla_gdp()
        baseline_name = "fla.ops.gated_delta_product.chunk_gated_delta_product" if fla_fn is not None else None
        recorder = BenchmarkRecorder(
            record_property,
            op_name="chunk_gated_delta_product",
            dtype=str(dtype),
            baseline=baseline_name,
            phase="forward",
        )
        print("\n[chunk_gated_delta_product prefill]")
        print(f"baseline: {baseline_name or 'unavailable'}")
        print("B,T,H,K,V,n_h                   base_ms   public_ms   base/public")
        print("-" * 68)
        for shape in PREFILL_SHAPES:
            n_h = shape[-1]
            torch.manual_seed(42)
            q, k, v, g, beta, _ = _make_inputs(shape, dtype, with_state=False)

            def fn():
                return flag_attn.chunk_gated_delta_product(q, k, v, g, beta, num_householder=n_h)

            with torch.inference_mode():
                base_ms = None
                if fla_fn is not None:

                    def base_fn():
                        return fla_fn(q=q, k=k, v=v, g=g, beta=beta, num_householder=n_h)

                    base_fn()
                    test_backend.device_fn.synchronize()
                    base_ms = test_backend.do_bench(base_fn, warmup=args.warmup, rep=args.rep)
                fn()
                test_backend.device_fn.synchronize()
                ms = test_backend.do_bench(fn, warmup=args.warmup, rep=args.rep)
            base_text = "N/A" if base_ms is None else f"{base_ms:.4f}"
            speedup_text = "N/A" if base_ms is None else f"{base_ms / ms:.3f}x"
            print(f"{','.join(map(str, shape)):<30} {base_text:>9} {ms:>11.4f} {speedup_text:>11}")
            recorder.add(shape_detail=shape, latency_base=base_ms, latency=ms)
            del q, k, v, g, beta
            test_backend.device_fn.empty_cache()
        recorder.record()

    if args.mode in ("decode", "both"):
        recorder = BenchmarkRecorder(
            record_property,
            op_name="fused_recurrent_gated_delta_product",
            dtype=str(dtype),
            baseline=None,
            phase="forward",
        )
        print("\n[fused_recurrent_gated_delta_product decode]")
        print("B,T,H,K,V,n_h                 public_ms")
        print("-" * 42)
        for shape in DECODE_SHAPES:
            n_h = shape[-1]
            torch.manual_seed(42)
            q, k, v, g, beta, h0 = _make_inputs(shape, dtype, with_state=True)

            def fn():
                return flag_attn.fused_recurrent_gated_delta_product(
                    q, k, v, g, beta, num_householder=n_h, initial_state=h0, output_final_state=True
                )

            with torch.inference_mode():
                fn()
                test_backend.device_fn.synchronize()
                ms = test_backend.do_bench(fn, warmup=args.warmup, rep=args.rep)
            print(f"{','.join(map(str, shape)):<30} {ms:>9.4f}")
            recorder.add(shape_detail=shape, latency_base=None, latency=ms)
            del q, k, v, g, beta, h0
            test_backend.device_fn.empty_cache()
        recorder.record()


@pytest.mark.chunk_gated_delta_product
@pytest.mark.benchmark
@pytest.mark.skipif(
    not test_backend.supports_operator("chunk_gated_delta_product"),
    reason=test_backend.skip_reason("chunk_gated_delta_product"),
)
def test_chunk_gated_delta_product_benchmark(record_property) -> None:
    run_benchmark(["--mode", "prefill"], record_property)


@pytest.mark.chunk_gated_delta_product
@pytest.mark.benchmark
@pytest.mark.skipif(
    not test_backend.supports_operator("chunk_gated_delta_product"),
    reason=test_backend.skip_reason("chunk_gated_delta_product"),
)
def test_fused_recurrent_gated_delta_product_benchmark(record_property) -> None:
    run_benchmark(["--mode", "decode"], record_property)
