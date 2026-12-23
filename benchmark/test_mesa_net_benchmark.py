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

"""Benchmarks for `chunk_mesa_net` (prefill) and `mesa_net_decoding_one_step` (decode)."""

from __future__ import annotations

import argparse
import math

import pytest
import torch
import torch.nn.functional as F

import flag_attn
from flag_attn.testing import backend as test_backend

try:
    from benchmark.recording import BenchmarkRecorder
except ModuleNotFoundError:
    from recording import BenchmarkRecorder

PREFILL_SHAPES = [
    (1, 2048, 8, 64, 64),
    (2, 2048, 16, 128, 128),
    (2, 4096, 16, 128, 128),
    (1, 8192, 16, 128, 128),
    (4, 2048, 16, 64, 64),
]

DECODE_SHAPES = [
    (1, 16, 128, 128),
    (8, 16, 128, 128),
    (32, 16, 128, 128),
    (64, 16, 128, 128),
    (32, 16, 64, 64),
]


def _make_prefill_inputs(shape: tuple[int, int, int, int, int], dtype: torch.dtype):
    B, T, H, K, V = shape
    device = test_backend.device
    q = (torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1).to(dtype)
    k = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = (torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1).to(dtype)
    g = torch.empty(B, T, H, device=device, dtype=torch.float32).uniform_(0.8, 0.99).log()
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32))
    lamb = F.softplus(torch.rand(H, K, device=device, dtype=torch.float32)) + 0.25
    return q, k, v, g, beta, lamb


def _make_decode_inputs(shape: tuple[int, int, int, int], dtype: torch.dtype):
    B, H, K, V = shape
    device = test_backend.device
    q = (torch.randn(B, H, K, device=device, dtype=torch.float32) * 0.1).to(dtype)
    k = F.normalize(torch.randn(B, H, K, device=device, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = (torch.randn(B, H, V, device=device, dtype=torch.float32) * 0.1).to(dtype)
    g = torch.empty(B, H, device=device, dtype=torch.float32).uniform_(0.95, 0.99).log()
    lamb = F.softplus(torch.rand(H, K, device=device, dtype=torch.float32)) + 0.25
    beta = torch.sigmoid(torch.randn(B, H, device=device, dtype=torch.float32))
    a = torch.randn(B, H, K, K, device=device, dtype=torch.float32) / math.sqrt(K)
    prev_h_kk = torch.matmul(a, a.transpose(-1, -2))
    prev_h_kv = torch.randn(B, H, K, V, device=device, dtype=torch.float32) * 0.1
    return q, k, v, g, lamb, beta, prev_h_kk, prev_h_kv


def _load_fla_mesa(symbol: str):
    if not test_backend.is_nvidia():
        return None
    try:
        from fla.ops import mesa_net as fla_mesa

        return getattr(fla_mesa, symbol, None)
    except (ImportError, OSError):
        return None


def run_benchmark(argv: list[str] = (), record_property=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--mode", choices=["prefill", "decode", "both"], default="both")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rep", type=int, default=100)
    args = parser.parse_args(argv)

    if not test_backend.supports_operator("chunk_mesa_net"):
        raise RuntimeError("MesaNet benchmark requires an available accelerator")
    dtype = getattr(torch, args.dtype)
    print(f"GPU: {test_backend.get_device_name()} | dtype: {args.dtype}")

    if args.mode in ("prefill", "both"):
        fla_chunk_mesa = _load_fla_mesa("chunk_mesa_net")
        baseline_name = "fla.ops.mesa_net.chunk_mesa_net" if fla_chunk_mesa is not None else None
        recorder = BenchmarkRecorder(
            record_property,
            op_name="chunk_mesa_net",
            dtype=str(dtype),
            baseline=baseline_name,
            phase="forward",
        )
        print("\n[chunk_mesa_net prefill]")
        print(f"baseline: {baseline_name or 'unavailable'}")
        print("B,T,H,K,V                       base_ms   public_ms   base/public")
        print("-" * 66)
        for shape in PREFILL_SHAPES:
            torch.manual_seed(42)
            q, k, v, g, beta, lamb = _make_prefill_inputs(shape, dtype)
            fn = lambda: flag_attn.chunk_mesa_net(q, k, v, g, beta, lamb)
            with torch.inference_mode():
                base_ms = None
                if fla_chunk_mesa is not None:
                    base_fn = lambda: fla_chunk_mesa(q, k, v, g, beta, lamb)
                    base_fn()
                    test_backend.device_fn.synchronize()
                    base_ms = test_backend.do_bench(base_fn, warmup=args.warmup, rep=args.rep)
                fn()
                test_backend.device_fn.synchronize()
                ms = test_backend.do_bench(fn, warmup=args.warmup, rep=args.rep)
            base_text = "N/A" if base_ms is None else f"{base_ms:.4f}"
            speedup_text = "N/A" if base_ms is None else f"{base_ms / ms:.3f}x"
            print(f"{','.join(map(str, shape)):<28} {base_text:>10} {ms:>11.4f} {speedup_text:>11}")
            recorder.add(shape_detail=shape, latency_base=base_ms, latency=ms)
            del q, k, v, g, beta, lamb
            test_backend.device_fn.empty_cache()
        recorder.record()

    if args.mode in ("decode", "both"):
        fla_decode_mesa = _load_fla_mesa("mesa_net_decoding_one_step")
        baseline_name = "fla.ops.mesa_net.mesa_net_decoding_one_step" if fla_decode_mesa is not None else None
        recorder = BenchmarkRecorder(
            record_property,
            op_name="mesa_net_decoding_one_step",
            dtype=str(dtype),
            baseline=baseline_name,
            phase="forward",
        )
        print("\n[mesa_net_decoding_one_step decode]")
        print(f"baseline: {baseline_name or 'unavailable'}")
        print("B,H,K,V                         base_ms   public_ms   base/public")
        print("-" * 66)
        for shape in DECODE_SHAPES:
            torch.manual_seed(42)
            q, k, v, g, lamb, beta, prev_h_kk, prev_h_kv = _make_decode_inputs(shape, dtype)
            fn = lambda: flag_attn.mesa_net_decoding_one_step(q, k, v, g, lamb, beta, prev_h_kk, prev_h_kv)
            with torch.inference_mode():
                base_ms = None
                if fla_decode_mesa is not None:
                    base_fn = lambda: fla_decode_mesa(q, k, v, g, lamb, beta, prev_h_kk, prev_h_kv)
                    base_fn()
                    test_backend.device_fn.synchronize()
                    base_ms = test_backend.do_bench(base_fn, warmup=args.warmup, rep=args.rep)
                fn()
                test_backend.device_fn.synchronize()
                ms = test_backend.do_bench(fn, warmup=args.warmup, rep=args.rep)
            base_text = "N/A" if base_ms is None else f"{base_ms:.4f}"
            speedup_text = "N/A" if base_ms is None else f"{base_ms / ms:.3f}x"
            print(f"{','.join(map(str, shape)):<28} {base_text:>10} {ms:>11.4f} {speedup_text:>11}")
            recorder.add(shape_detail=shape, latency_base=base_ms, latency=ms)
            del q, k, v, g, lamb, beta, prev_h_kk, prev_h_kv
            test_backend.device_fn.empty_cache()
        recorder.record()


@pytest.mark.chunk_mesa_net
@pytest.mark.skipif(
    not test_backend.supports_operator("chunk_mesa_net"),
    reason=test_backend.skip_reason("chunk_mesa_net"),
)
def test_mesa_net_benchmark(record_property) -> None:
    run_benchmark(["--mode", "prefill"], record_property)


@pytest.mark.chunk_mesa_net
@pytest.mark.skipif(
    not test_backend.supports_operator("chunk_mesa_net"),
    reason=test_backend.skip_reason("chunk_mesa_net"),
)
def test_mesa_net_decode_benchmark(record_property) -> None:
    run_benchmark(["--mode", "decode"], record_property)
