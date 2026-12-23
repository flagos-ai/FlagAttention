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

"""Benchmarks for `parallel_path_attn` (forward, forward+backward, and KV-cache prefill)."""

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

SHAPES = [
    (2, 1024, 4, 16, 128, True),
    (2, 2048, 4, 16, 128, True),
    (2, 4096, 4, 16, 128, True),
    (1, 8192, 4, 16, 128, True),
    (2, 4096, 8, 8, 128, False),
    (2, 4096, 4, 16, 64, True),
]


def _make_inputs(shape: tuple[int, int, int, int, int, bool], dtype: torch.dtype, requires_grad: bool = False):
    B, T, H, HQ, D, use_g = shape
    device = test_backend.device
    torch.manual_seed(42)
    q = torch.randn((B, T, HQ, D), device=device, dtype=dtype)
    k = torch.randn((B, T, H, D), device=device, dtype=dtype)
    v = torch.randn((B, T, H, D), device=device, dtype=dtype)
    w = F.normalize(torch.randn((B, T, H, D), device=device, dtype=torch.float32), dim=-1, p=2)
    beta = torch.empty((B, T, H), device=device, dtype=torch.float32).uniform_(1.5, 2.0)
    g = (
        torch.empty((B, T, HQ), device=device, dtype=torch.float32).uniform_(0.95, 1.0).log()
        if use_g
        else None
    )
    if requires_grad:
        q = q.detach().requires_grad_(True)
        k = k.detach().requires_grad_(True)
        v = v.detach().requires_grad_(True)
        w = w.detach().requires_grad_(True)
        beta = beta.detach().requires_grad_(True)
        if g is not None:
            g = g.detach().requires_grad_(True)
    return q, k, v, w, beta, g


def _load_fla_op():
    if not test_backend.is_nvidia():
        return None
    try:
        from fla.ops.path_attn import parallel_path_attn

        return parallel_path_attn
    except (ImportError, OSError):
        return None


def run_benchmark(argv: list[str] = (), record_property=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--mode", choices=["fwd", "fwd_bwd", "cache", "all"], default="fwd")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--rep", type=int, default=100)
    args = parser.parse_args(argv)

    if not test_backend.supports_operator("parallel_path_attn"):
        raise RuntimeError("parallel_path_attn benchmark requires an available accelerator")

    dtype = getattr(torch, args.dtype)
    fla_op = _load_fla_op()
    baseline_name = "fla.ops.path_attn.parallel_path_attn" if fla_op is not None else None
    print(f"GPU: {test_backend.get_device_name()} | dtype: {args.dtype} | baseline: {baseline_name}")

    modes = ["fwd", "fwd_bwd", "cache"] if args.mode == "all" else [args.mode]
    for mode in modes:
        recorder = BenchmarkRecorder(
            record_property,
            op_name="parallel_path_attn",
            dtype=str(dtype),
            baseline=baseline_name,
            phase=mode,
        )
        print(f"\n--- Mode: {mode} ---")
        for shape in SHAPES:
            B, T, H, HQ, D, use_g = shape
            scale = D**-0.5
            requires_grad = mode == "fwd_bwd"
            use_cache = mode == "cache"
            q, k, v, w, beta, g = _make_inputs(shape, dtype, requires_grad=requires_grad)
            do = torch.randn_like(q) if requires_grad else None

            if requires_grad:
                def run_flag():
                    o, _ = flag_attn.parallel_path_attn(q, k, v, w, beta, g=g, scale=scale)
                    o.backward(do)
                    q.grad = k.grad = v.grad = w.grad = beta.grad = None
                    if g is not None:
                        g.grad = None

                def run_fla():
                    o, _ = fla_op(q, k, v, w, beta, g=g, scale=scale)
                    o.backward(do)
                    q.grad = k.grad = v.grad = w.grad = beta.grad = None
                    if g is not None:
                        g.grad = None
            else:
                def run_flag():
                    with torch.inference_mode():
                        return flag_attn.parallel_path_attn(q, k, v, w, beta, g=g, scale=scale, use_cache=use_cache)

                def run_fla():
                    with torch.inference_mode():
                        return fla_op(q, k, v, w, beta, g=g, scale=scale, use_cache=use_cache)

            latency_ms = test_backend.do_bench(run_flag, warmup=args.warmup, rep=args.rep, return_mode="median")
            base_ms = (
                test_backend.do_bench(run_fla, warmup=args.warmup, rep=args.rep, return_mode="median")
                if fla_op is not None
                else None
            )
            speedup = (base_ms / latency_ms) if base_ms is not None else None
            shape_detail = {"B": B, "T": T, "H": H, "HQ": HQ, "D": D, "use_g": int(use_g)}
            recorder.add(shape_detail=shape_detail, latency=latency_ms, latency_base=base_ms)
            base_str = f"{base_ms:.3f}ms" if base_ms is not None else "N/A"
            spd_str = f"{speedup:.2f}x" if speedup is not None else "N/A"
            print(f"B={B} T={T:4d} H={H} HQ={HQ:2d} D={D:3d} g={int(use_g)} | flag={latency_ms:.3f}ms base={base_str} speedup={spd_str}")
        recorder.record()


@pytest.mark.parallel_path_attn
@pytest.mark.benchmark
@pytest.mark.skipif(
    not test_backend.supports_operator("parallel_path_attn"),
    reason=test_backend.skip_reason("parallel_path_attn"),
)
def test_parallel_path_attn_benchmark(record_property) -> None:
    run_benchmark(argv=["--mode", "fwd"], record_property=record_property)


@pytest.mark.parallel_path_attn
@pytest.mark.benchmark
@pytest.mark.skipif(
    not test_backend.supports_operator("parallel_path_attn"),
    reason=test_backend.skip_reason("parallel_path_attn"),
)
def test_parallel_path_attn_cache_benchmark(record_property) -> None:
    run_benchmark(argv=["--mode", "cache"], record_property=record_property)


@pytest.mark.parallel_path_attn
@pytest.mark.benchmark
@pytest.mark.skipif(
    not test_backend.supports_operator("parallel_path_attn"),
    reason=test_backend.skip_reason("parallel_path_attn"),
)
def test_parallel_path_attn_fwd_bwd_benchmark(record_property) -> None:
    run_benchmark(argv=["--mode", "fwd_bwd"], record_property=record_property)
