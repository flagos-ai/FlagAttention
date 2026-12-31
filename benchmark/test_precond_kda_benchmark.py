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

"""Benchmarks for `chunk_precond_kda` (prefill) and `fused_recurrent_precond_kda` (decode)."""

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

PREFILL_SHAPES = [
    (1, 2048, 8, 64, 64),
    (2, 2048, 16, 128, 128),
    (2, 4096, 16, 128, 128),
    (1, 8192, 16, 128, 128),
    (4, 2048, 16, 64, 64),
]

DECODE_SHAPES = [
    (1, 1, 16, 128, 128),
    (8, 1, 16, 128, 128),
    (32, 1, 16, 128, 128),
    (64, 1, 16, 128, 128),
    (32, 1, 16, 64, 64),
]


def _make_inputs(shape: tuple[int, int, int, int, int], dtype: torch.dtype, with_state: bool = False):
    B, T, H, K, V = shape
    device = test_backend.device
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = (torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.5).to(dtype)
    g = F.logsigmoid(torch.randn(B, T, H, K, device=device, dtype=torch.float32) + 2.0).to(dtype)
    g_atk = F.logsigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32) + 2.0).to(dtype)
    beta_atk = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32)).to(dtype)
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32)).to(dtype)
    if with_state:
        h0 = torch.randn(B, H, K, V, device=device, dtype=torch.float32) * 0.1
        a0 = torch.rand(B, H, K, device=device, dtype=torch.float32) * 0.5 + 0.05
    else:
        h0, a0 = None, None
    return q, k, v, g, g_atk, beta_atk, beta, h0, a0


def _load_fla_precond_kda(symbol: str):
    if not test_backend.is_nvidia():
        return None
    try:
        from fla.ops import precond_kda as fla_pk

        return getattr(fla_pk, symbol, None)
    except (ImportError, OSError):
        return None


def run_benchmark(argv: list[str] = (), record_property=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--mode", choices=["prefill", "decode", "both"], default="both")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rep", type=int, default=100)
    args = parser.parse_args(argv)

    if not test_backend.supports_operator("chunk_precond_kda"):
        raise RuntimeError("Preconditioned KDA benchmark requires an available accelerator")
    dtype = getattr(torch, args.dtype)
    print(f"GPU: {test_backend.get_device_name()} | dtype: {args.dtype}")

    if args.mode in ("prefill", "both"):
        fla_chunk = _load_fla_precond_kda("chunk_precond_kda")
        baseline_name = "fla.ops.precond_kda.chunk_precond_kda" if fla_chunk is not None else None
        recorder = BenchmarkRecorder(
            record_property,
            op_name="chunk_precond_kda",
            dtype=str(dtype),
            baseline=baseline_name,
            phase="forward",
        )
        print("\n[chunk_precond_kda prefill]")
        print(f"baseline: {baseline_name or 'unavailable'}")
        print("B,T,H,K,V                       base_ms   public_ms   base/public")
        print("-" * 66)
        for shape in PREFILL_SHAPES:
            torch.manual_seed(42)
            q, k, v, g, g_atk, beta_atk, beta, _, _ = _make_inputs(shape, dtype, with_state=False)
            fn = lambda: flag_attn.chunk_precond_kda(q, k, v, g, g_atk, beta_atk, beta)
            with torch.inference_mode():
                base_ms = None
                if fla_chunk is not None:
                    base_fn = lambda: fla_chunk(q, k, v, g, g_atk, beta_atk, beta)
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
            del q, k, v, g, g_atk, beta_atk, beta
            test_backend.device_fn.empty_cache()
        recorder.record()

    if args.mode in ("decode", "both"):
        fla_rec = _load_fla_precond_kda("fused_recurrent_precond_kda")
        baseline_name = "fla.ops.precond_kda.fused_recurrent_precond_kda" if fla_rec is not None else None
        recorder = BenchmarkRecorder(
            record_property,
            op_name="fused_recurrent_precond_kda",
            dtype=str(dtype),
            baseline=baseline_name,
            phase="forward",
        )
        print("\n[fused_recurrent_precond_kda decode]")
        print(f"baseline: {baseline_name or 'unavailable'}")
        print("B,T,H,K,V                       base_ms   public_ms   base/public")
        print("-" * 66)
        for shape in DECODE_SHAPES:
            torch.manual_seed(42)
            q, k, v, g, g_atk, beta_atk, beta, h0, a0 = _make_inputs(shape, dtype, with_state=True)
            fn = lambda: flag_attn.fused_recurrent_precond_kda(
                q,
                k,
                v,
                g,
                g_atk,
                beta_atk,
                beta,
                initial_state=h0,
                initial_A_state=a0,
                output_final_state=True,
            )
            with torch.inference_mode():
                base_ms = None
                if fla_rec is not None:
                    base_fn = lambda: fla_rec(
                        q,
                        k,
                        v,
                        g,
                        g_atk,
                        beta_atk,
                        beta,
                        initial_state=h0,
                        initial_A_state=a0,
                        output_final_state=True,
                    )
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
            del q, k, v, g, g_atk, beta_atk, beta, h0, a0
            test_backend.device_fn.empty_cache()
        recorder.record()


@pytest.mark.chunk_precond_kda
@pytest.mark.benchmark
@pytest.mark.skipif(
    not test_backend.supports_operator("chunk_precond_kda"),
    reason=test_backend.skip_reason("chunk_precond_kda"),
)
def test_precond_kda_benchmark(record_property) -> None:
    run_benchmark(["--mode", "prefill"], record_property)


@pytest.mark.chunk_precond_kda
@pytest.mark.benchmark
@pytest.mark.skipif(
    not test_backend.supports_operator("chunk_precond_kda"),
    reason=test_backend.skip_reason("chunk_precond_kda"),
)
def test_precond_kda_decode_benchmark(record_property) -> None:
    run_benchmark(["--mode", "decode"], record_property)
