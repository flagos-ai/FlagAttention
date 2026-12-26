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

"""Benchmarks for `chunk_cyfa` (prefill) and `fused_recurrent_cyfa` (decode)."""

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

# (B, T, H, K, V, M)
PREFILL_SHAPES = [
    (1, 2048, 4, 128, 128, 128),
    (2, 2048, 4, 128, 128, 128),
    (1, 4096, 4, 128, 128, 128),
    (2, 2048, 4, 64, 64, 64),
    (1, 2048, 4, 256, 256, 128),
]

DECODE_SHAPES = [
    (1, 1, 4, 128, 128, 128),
    (8, 1, 4, 128, 128, 128),
    (32, 1, 4, 128, 128, 128),
    (64, 1, 4, 128, 128, 128),
    (16, 1, 4, 256, 256, 128),
]


def _make_inputs(
    shape: tuple[int, int, int, int, int, int],
    dtype: torch.dtype,
    with_state: bool = False,
):
    B, T, H, K, V, M = shape
    C = M - 1
    device = test_backend.device
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.5
    g = F.logsigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32) + 2.0).to(dtype)
    delta = torch.rand(B, T, H, device=device, dtype=torch.float32).to(dtype) * 2.0
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32)).to(dtype)
    readout = (torch.randn(H, C, C, device=device, dtype=torch.float32) * (C**-0.5)).to(dtype)
    q_norm_weight = torch.ones(K, device=device, dtype=dtype)
    k_norm_weight = torch.ones(K, device=device, dtype=dtype)
    if with_state:
        hk0 = torch.randn(B, H, K, M, device=device, dtype=torch.float32) * 0.05
        hv0 = torch.randn(B, H, M, V, device=device, dtype=torch.float32) * 0.05
        lam0 = torch.randn(B, H, device=device, dtype=torch.float32) * 4.0
        initial_state = (hk0, hv0, lam0)
    else:
        initial_state = None
    return q, k, v, g, delta, beta, readout, q_norm_weight, k_norm_weight, initial_state


def _load_fla_cyfa(symbol: str):
    if not test_backend.is_nvidia():
        return None
    try:
        from fla.ops import cyfa as fla_cyfa

        return getattr(fla_cyfa, symbol, None)
    except (ImportError, OSError):
        return None


def run_benchmark(argv: list[str] = (), record_property=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--mode", choices=["prefill", "decode", "both"], default="both")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rep", type=int, default=100)
    args = parser.parse_args(argv)

    if not test_backend.supports_operator("chunk_cyfa"):
        raise RuntimeError("CyFA benchmark requires an available accelerator")
    dtype = getattr(torch, args.dtype)
    print(f"GPU: {test_backend.get_device_name()} | dtype: {args.dtype}")

    if args.mode in ("prefill", "both"):
        fla_chunk_cyfa = _load_fla_cyfa("chunk_cyfa")
        baseline_name = "fla.ops.cyfa.chunk_cyfa" if fla_chunk_cyfa is not None else None
        recorder = BenchmarkRecorder(
            record_property,
            op_name="chunk_cyfa",
            dtype=str(dtype),
            baseline=baseline_name,
            phase="forward",
        )
        print("\n[chunk_cyfa prefill]")
        print(f"baseline: {baseline_name or 'unavailable'}")
        print("B,T,H,K,V,M                      base_ms   public_ms   base/public")
        print("-" * 68)
        for shape in PREFILL_SHAPES:
            torch.manual_seed(42)
            q, k, v, g, delta, beta, readout, q_nw, k_nw, _ = _make_inputs(shape, dtype, with_state=False)
            fn = lambda: flag_attn.chunk_cyfa(
                q, k, v, g, delta, beta, readout, q_nw, k_nw, 1e-6, 1e-6
            )
            with torch.inference_mode():
                base_ms = None
                if fla_chunk_cyfa is not None:
                    base_fn = lambda: fla_chunk_cyfa(
                        q, k, v, g, delta, beta, readout, q_nw, k_nw, 1e-6, 1e-6
                    )
                    base_fn()
                    test_backend.device_fn.synchronize()
                    base_ms = test_backend.do_bench(base_fn, warmup=args.warmup, rep=args.rep)
                fn()
                test_backend.device_fn.synchronize()
                ms = test_backend.do_bench(fn, warmup=args.warmup, rep=args.rep)
            base_text = "N/A" if base_ms is None else f"{base_ms:.4f}"
            speedup_text = "N/A" if base_ms is None else f"{base_ms / ms:.3f}x"
            print(f"{','.join(map(str, shape)):<30} {base_text:>10} {ms:>11.4f} {speedup_text:>11}")
            recorder.add(shape_detail=shape, latency_base=base_ms, latency=ms)
            del q, k, v, g, delta, beta, readout, q_nw, k_nw
            test_backend.device_fn.empty_cache()
        recorder.record()

    if args.mode in ("decode", "both"):
        fla_recurrent_cyfa = _load_fla_cyfa("fused_recurrent_cyfa")
        baseline_name = "fla.ops.cyfa.fused_recurrent_cyfa" if fla_recurrent_cyfa is not None else None
        recorder = BenchmarkRecorder(
            record_property,
            op_name="fused_recurrent_cyfa",
            dtype=str(dtype),
            baseline=baseline_name,
            phase="forward",
        )
        print("\n[fused_recurrent_cyfa decode]")
        print(f"baseline: {baseline_name or 'unavailable'}")
        print("B,T,H,K,V,M                      base_ms   public_ms   base/public")
        print("-" * 68)
        for shape in DECODE_SHAPES:
            torch.manual_seed(42)
            q, k, v, g, delta, beta, readout, q_nw, k_nw, init_state = _make_inputs(shape, dtype, with_state=True)
            fn = lambda: flag_attn.fused_recurrent_cyfa(
                q,
                k,
                v,
                g,
                delta,
                beta,
                readout,
                q_nw,
                k_nw,
                1e-6,
                1e-6,
                initial_state=init_state,
                output_final_state=True,
            )
            with torch.inference_mode():
                base_ms = None
                if fla_recurrent_cyfa is not None:
                    base_fn = lambda: fla_recurrent_cyfa(
                        q,
                        k,
                        v,
                        g,
                        delta,
                        beta,
                        readout,
                        q_nw,
                        k_nw,
                        1e-6,
                        1e-6,
                        initial_state=init_state,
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
            print(f"{','.join(map(str, shape)):<30} {base_text:>10} {ms:>11.4f} {speedup_text:>11}")
            recorder.add(shape_detail=shape, latency_base=base_ms, latency=ms)
            del q, k, v, g, delta, beta, readout, q_nw, k_nw, init_state
            test_backend.device_fn.empty_cache()
        recorder.record()


@pytest.mark.chunk_cyfa
@pytest.mark.skipif(not test_backend.supports_operator("chunk_cyfa"), reason=test_backend.skip_reason("chunk_cyfa"))
def test_cyfa_benchmark(record_property) -> None:
    run_benchmark(["--mode", "prefill"], record_property)


@pytest.mark.chunk_cyfa
@pytest.mark.skipif(not test_backend.supports_operator("chunk_cyfa"), reason=test_backend.skip_reason("chunk_cyfa"))
def test_cyfa_decode_benchmark(record_property) -> None:
    run_benchmark(["--mode", "decode"], record_property)
