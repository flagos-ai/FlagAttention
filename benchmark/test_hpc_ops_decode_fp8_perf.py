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

"""Benchmark FP8 static and dynamic decode against the official CUDA op."""

from __future__ import annotations

import gc
import math
import statistics
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest
import torch
import triton

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

try:
    from benchmark.recording import benchmark_metric, record_benchmark_result
except ModuleNotFoundError:
    from recording import benchmark_metric, record_benchmark_result

from flag_attn import (
    HY3_DECODE_CASES as OFFICIAL_CASES,
)
from flag_attn import (
    Hy3FP8DecodeInputs as FP8DecodeInputs,
)
from flag_attn import (
    hy3_attention,
    hy3_attention_prepare,
    hy3_attention_workspace_is_reset,
)
from flag_attn.hpc_ops_attention import _generic_hy3_attention_prepare  # noqa: E402
from flag_attn.hpc_ops_attention.decode import (  # noqa: E402
    attention_decode_pure_triton_mtp,
    attention_decode_pure_triton_mtp1,
)
from flag_attn.testing import backend as test_backend

BLOCK_SIZE = 64
HEAD_DIM = 128
SUPPORTED_MTP = (1, 2, 4)
QUANT_TYPES = {
    "qkpertoken_perhead_vperhead": 0,
    "qpertoken_perhead_kvpertensor": 1,
}

# Fixed pytest benchmark matrix.  Select a subset with a pytest node ID or
# ``-k`` instead of command-line benchmark arguments.
BENCH_MTP = SUPPORTED_MTP
BENCH_QUANT_TYPES = tuple(QUANT_TYPES)
BENCH_SCHEDULES = ("static", "dynamic")
BENCH_CASES = tuple(OFFICIAL_CASES)
BENCH_LAYOUTS = ("NHD", "HND")
BENCH_NUM_HEAD_KV = 1
BENCH_NUM_HEAD_Q = 8
BENCH_WARMUP = 50
BENCH_ITERS = 300
BENCH_REPEAT = 5
BENCH_MIN_PROCESS_LEN = 512
BENCH_GRAPH = True
BENCH_CHECK = False
PERF_RESULTS = []


@dataclass
class Panel:
    q: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    block_ids: torch.Tensor
    kv_lens: torch.Tensor
    q_scale: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor


def _load_hpc():
    if not test_backend.is_nvidia():
        return None
    try:
        import hpc

        return hpc
    except (ImportError, OSError, AssertionError):
        # A source-tree ``hpc`` package may shadow the built extension and
        # assert because no local _C*.so lives beside its __init__.py.
        sys.modules.pop("hpc", None)
    build_roots = (REPO_ROOT / "build", REPO_ROOT.parent / "build")
    build_libs = sorted(
        path for build_root in build_roots for path in build_root.glob("lib.*") if list((path / "hpc").glob("_C*.so"))
    )
    if not build_libs:
        searched = ", ".join(str(path) for path in build_roots)
        print(f"hpc CUDA baseline unavailable ({searched}); omitting CUDA columns", file=sys.stderr)
        return None
    sys.path.insert(0, str(build_libs[0]))
    try:
        import hpc
    except (ImportError, OSError, AssertionError) as error:
        sys.modules.pop("hpc", None)
        print(f"hpc CUDA baseline unavailable ({error}); omitting CUDA columns", file=sys.stderr)
        return None
    return hpc


def _as_hnd_view(cache: torch.Tensor) -> torch.Tensor:
    return cache.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)


def _quantize_k_per_token(storage: torch.Tensor) -> torch.Tensor:
    blocks, _, heads, dim = storage.shape
    scale = storage[:, :BLOCK_SIZE].float().abs().amax(-1).clamp_min(1e-6) / 448.0
    result = torch.empty_like(storage, dtype=torch.float8_e4m3fn)
    result[:, :BLOCK_SIZE] = (storage[:, :BLOCK_SIZE] / scale[..., None]).to(torch.float8_e4m3fn)
    packed = (
        scale.permute(0, 2, 1)
        .contiguous()
        .view(torch.float8_e4m3fn)
        .reshape(blocks, heads, -1, dim)
        .permute(0, 2, 1, 3)
        .contiguous()
    )
    result[:, BLOCK_SIZE:] = packed
    return result


def _quantize_v_per_head(
    storage: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads = storage.shape[2]
    scale = (
        storage[:, :BLOCK_SIZE].float().abs().permute(2, 0, 1, 3).reshape(heads, -1).amax(-1).clamp_min(1e-6) / 448.0
    )
    quantized = (storage.float() / scale[None, None, :, None]).to(torch.float8_e4m3fn)
    return quantized, scale


def make_inputs(
    lengths,
    mtp: int,
    hkv: int,
    hq: int,
    layout: str,
    quant_type: str,
) -> Panel:
    torch.manual_seed(41)
    torch.manual_seed(41)
    kv_lens = torch.tensor(lengths, dtype=torch.int32, device=test_backend.device)
    block_counts = (kv_lens + BLOCK_SIZE - 1) // BLOCK_SIZE
    total_blocks = int(block_counts.sum().item())
    capacity = int(total_blocks * 1.2) + len(lengths) + 8

    # Match the official benchmark's seeded RNG order exactly:
    # Q -> K/V -> scales -> block IDs.
    q_bf16 = torch.randn(
        (len(lengths) * mtp, hq, HEAD_DIM),
        dtype=torch.bfloat16,
        device=test_backend.device,
    ) / math.sqrt(HEAD_DIM)
    q_scale = q_bf16.float().abs().amax(-1).clamp_min(1e-6)
    q = (q_bf16 / q_scale[..., None]).to(torch.float8_e4m3fn)

    if QUANT_TYPES[quant_type] == 0:
        raw_k = torch.randn(
            (capacity, BLOCK_SIZE + 2, hkv, HEAD_DIM),
            dtype=torch.bfloat16,
            device=test_backend.device,
        )
        raw_v = torch.randn_like(raw_k)
        k_storage = _quantize_k_per_token(raw_k)
        v_storage, v_scale = _quantize_v_per_head(raw_v)
        if layout == "HND":
            k_storage = _as_hnd_view(k_storage)
            v_storage = _as_hnd_view(v_storage)
        k_cache = k_storage[:, :BLOCK_SIZE]
        v_cache = v_storage[:, :BLOCK_SIZE]
        k_scale = k_storage[:, BLOCK_SIZE:]
    else:
        k_cache = (
            torch.randn(
                (capacity, BLOCK_SIZE, hkv, HEAD_DIM),
                dtype=torch.bfloat16,
                device=test_backend.device,
            )
            / math.sqrt(HEAD_DIM)
        ).to(torch.float8_e4m3fn)
        v_cache = torch.randn(
            (capacity, BLOCK_SIZE, hkv, HEAD_DIM),
            dtype=torch.bfloat16,
            device=test_backend.device,
        ).to(torch.float8_e4m3fn)
        if layout == "HND":
            k_cache = _as_hnd_view(k_cache)
            v_cache = _as_hnd_view(v_cache)
        k_scale = torch.rand((1,), dtype=torch.float32, device=test_backend.device).clamp_min(1e-6)
        v_scale = torch.rand((1,), dtype=torch.float32, device=test_backend.device).clamp_min(1e-6)

    packed_ids = torch.randperm(capacity, device=test_backend.device)[:total_blocks].int()
    block_ids = torch.empty(
        (len(lengths), int(block_counts.max().item())),
        dtype=torch.int32,
        device=test_backend.device,
    )
    offset = 0
    for batch, count in enumerate(block_counts.cpu().tolist()):
        block_ids[batch, :count] = packed_ids[offset : offset + count]
        offset += count

    return Panel(
        q,
        k_cache,
        v_cache,
        block_ids,
        kv_lens,
        q_scale,
        k_scale,
        v_scale,
    )


def _inputs(panel: Panel) -> FP8DecodeInputs:
    return FP8DecodeInputs(
        panel.q,
        panel.k_cache,
        panel.v_cache,
        panel.block_ids,
        panel.kv_lens,
        panel.q_scale,
        panel.k_scale,
        panel.v_scale,
    )


def _cuda_quant_type(hpc, quant_type: str):
    return (
        hpc.QuantType.QPERTOKEN_PERHEAD_KPERTOKEN_PERHEAD_VPERHEAD
        if QUANT_TYPES[quant_type] == 0
        else hpc.QuantType.QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR
    )


def _cuda_task_map(hpc, panel: Panel, mtp: int, min_process_len: int):
    task_map = hpc.get_attention_decode_task_workspace(
        len(panel.kv_lens),
        int(panel.kv_lens.max()),
        panel.k_cache.shape[2],
        min_process_len=min_process_len,
    )
    hpc.assign_attention_decode_task(
        panel.kv_lens,
        task_map,
        panel.k_cache.shape[2],
        mtp,
        True,
        min_process_len=min_process_len,
    )
    return task_map


def _run_cuda(
    hpc,
    panel: Panel,
    output: torch.Tensor,
    mtp: int,
    quant_type: str,
    task_map,
):
    return hpc.attention_decode_fp8(
        panel.q,
        panel.k_cache,
        panel.v_cache,
        panel.block_ids,
        panel.kv_lens,
        panel.q_scale,
        panel.k_scale,
        panel.v_scale,
        mtp=mtp - 1,
        new_kv_included=True,
        quant_type=_cuda_quant_type(hpc, quant_type),
        splitk=True,
        task_map=task_map,
        output=output,
    )


def _bench_ms(call, warmup: int, iters: int, graph_mode: bool) -> float:
    if not test_backend.graph_available() or not hasattr(test_backend.device_fn, "Event"):
        return test_backend.do_bench(call, warmup=warmup, rep=iters, return_mode="median")
    for _ in range(warmup):
        call()
    test_backend.device_fn.synchronize()
    if graph_mode:
        stream = test_backend.device_fn.Stream()
        stream.wait_stream(test_backend.device_fn.current_stream())
        with test_backend.device_fn.stream(stream):
            graph = test_backend.device_fn.CUDAGraph()
            with test_backend.device_fn.graph(graph, stream=stream):
                call()
        test_backend.device_fn.current_stream().wait_stream(stream)
        for _ in range(warmup):
            graph.replay()
        test_backend.device_fn.synchronize()
        call = graph.replay
    events = [
        (test_backend.device_fn.Event(enable_timing=True), test_backend.device_fn.Event(enable_timing=True))
        for _ in range(iters)
    ]
    for start, end in events:
        start.record()
        call()
        end.record()
    test_backend.device_fn.synchronize()
    values = sorted(start.elapsed_time(end) for start, end in events)
    return values[len(values) // 2]


def _measure(calls, warmup, iters, repeat, graph_mode):
    names = list(calls)
    samples = {name: [] for name in names}
    for index in range(repeat):
        order = names[index % len(names) :] + names[: index % len(names)]
        if index & 1:
            order.reverse()
        for name in order:
            samples[name].append(_bench_ms(calls[name], warmup, iters, graph_mode))
    return {name: (statistics.median(values), min(values), max(values)) for name, values in samples.items()}


@pytest.fixture(scope="module")
def hpc_baseline():
    triton.set_allocator(lambda size, _align, _stream: torch.empty(size, dtype=torch.int8, device=test_backend.device))
    return _load_hpc()


def _print_performance_table():
    if not PERF_RESULTS:
        return
    headers = (
        "Case",
        "Schedule",
        "MTP",
        "Layout",
        "Quant Type",
        "FlagAttention Impl",
        "FlagAttention (ms)",
        "Baseline",
        "Baseline (ms)",
        "Baseline/FlagAttention",
    )
    rows = [headers]
    for result in PERF_RESULTS:
        rows.append(
            (
                result["case"],
                result["schedule"],
                str(result["mtp"]),
                result["layout"],
                result["quant_type"],
                result["flagattention_impl"],
                f"{result['flagattention_ms']:.4f}",
                result["baseline"] or "N/A",
                (f"{result['baseline_ms']:.4f}" if result["baseline_ms"] is not None else "N/A"),
                (f"{result['baseline_ms'] / result['flagattention_ms']:.3f}x"
                 if result["baseline_ms"] is not None else "N/A"),
            )
        )

    widths = [max(len(row[index]) for row in rows) for index in range(len(headers))]
    separator = "+-" + "-+-".join("-" * width for width in widths) + "-+"

    def format_row(row):
        return "| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) + " |"

    print("\n\nHPC-Opc Decode Attention FP8 performance summary (Graph replay median)")
    print(f"Warmup replays: {BENCH_WARMUP}; Timed samples: {BENCH_ITERS}; Repeats: {BENCH_REPEAT}")
    print(separator)
    print(format_row(rows[0]))
    print(separator)
    for row in rows[1:]:
        print(format_row(row))
    print(separator)
    print("A Baseline/FlagAttention ratio above 1 indicates lower FlagAttention latency.")


@pytest.fixture(scope="module", autouse=True)
def report_performance_results():
    yield
    _print_performance_table()


@pytest.mark.hy3_attention
@pytest.mark.skipif(not test_backend.is_available(), reason="requires an available accelerator")
@pytest.mark.parametrize("mtp", BENCH_MTP, ids=lambda value: f"mtp{value}")
@pytest.mark.parametrize("quant_type", BENCH_QUANT_TYPES)
@pytest.mark.parametrize("schedule", BENCH_SCHEDULES)
@pytest.mark.parametrize("case", BENCH_CASES)
@pytest.mark.parametrize("layout", BENCH_LAYOUTS)
def test_attention_decode_fp8_perf(
    hpc_baseline,
    mtp,
    quant_type,
    schedule,
    case,
    layout,
    record_property,
):
    variant = ("fp8_qk_" if quant_type == "qkpertoken_perhead_vperhead" else "fp8_kv_") + schedule
    if not test_backend.supports_operator(f"hy3_attention_decode_{variant}"):
        pytest.skip("selected Hy3 decode variant is unavailable on this device")

    hpc = hpc_baseline
    panel = make_inputs(
        OFFICIAL_CASES[case],
        mtp,
        BENCH_NUM_HEAD_KV,
        BENCH_NUM_HEAD_Q,
        layout,
        quant_type,
    )
    inputs = _inputs(panel)
    workspace = hy3_attention_prepare(inputs, variant=variant)
    cuda_output = torch.empty_like(panel.q, dtype=torch.bfloat16) if hpc is not None else None
    task_map = (
        _cuda_task_map(hpc, panel, mtp, BENCH_MIN_PROCESS_LEN) if hpc is not None and schedule == "dynamic" else None
    )
    tle_call = lambda: hy3_attention(
        inputs,
        workspace,
        stage="decode",
        variant=("fp8_qk_" if quant_type == "qkpertoken_perhead_vperhead" else "fp8_kv_") + schedule,
    )
    cuda_call = None if hpc is None else lambda: _run_cuda(hpc, panel, cuda_output, mtp, quant_type, task_map)

    if BENCH_CHECK:
        actual = tle_call().detach().clone()
        test_backend.device_fn.synchronize()
        reset = hy3_attention_workspace_is_reset(workspace, variant=variant)
        assert torch.isfinite(actual).all()
        assert reset, "decode workspace was not reset"
        if cuda_call is not None:
            expected = cuda_call().detach().clone()
            torch.testing.assert_close(actual, expected, atol=0.2, rtol=0.2)

    baseline_call = cuda_call
    baseline_name = "hpc CUDA" if cuda_call is not None else None
    if getattr(workspace, "route", None) == "hygon_split_k":
        if not test_backend.graph_available():
            pytest.skip("HIP graph timing required")
        portable_workspace = _generic_hy3_attention_prepare(inputs, variant=variant)
        portable_decode = attention_decode_pure_triton_mtp1 if mtp == 1 else attention_decode_pure_triton_mtp
        baseline_call = partial(portable_decode, inputs, portable_workspace)
        baseline_name = "portable Triton"
        actual, expected = tle_call(), baseline_call()
        test_backend.device_fn.synchronize()
        assert torch.isfinite(actual).all()
        assert torch.isfinite(expected).all()
        torch.testing.assert_close(actual, expected, atol=0.032, rtol=1e-5)

    calls = {"flagattention": tle_call}
    if baseline_call is not None:
        calls["baseline"] = baseline_call
    timing = _measure(
        calls,
        BENCH_WARMUP,
        BENCH_ITERS,
        BENCH_REPEAT,
        BENCH_GRAPH,
    )
    flagattention_ms = timing["flagattention"][0]
    baseline_ms = timing["baseline"][0] if baseline_call is not None else None
    PERF_RESULTS.append(
        {
            "case": case,
            "schedule": schedule,
            "mtp": mtp,
            "layout": layout,
            "quant_type": quant_type,
            "flagattention_impl": "Triton"
            if type(workspace).__module__ == "flag_attn.hpc_ops_attention.decode"
            else "backend",
            "flagattention_ms": flagattention_ms,
            "baseline": baseline_name,
            "baseline_ms": baseline_ms,
        }
    )

    record_benchmark_result(
        record_property,
        op_name="hy3_attention",
        dtype=str(torch.float8_e4m3fn),
        result=[
            benchmark_metric(
                shape_detail={
                    "variant": "decode_fp8",
                    "case": case,
                    "mtp": mtp,
                    "quant_type": quant_type,
                    "schedule": schedule,
                    "layout": layout,
                },
                latency=flagattention_ms,
                latency_base=baseline_ms,
            )
        ],
        baseline=baseline_name,
    )

    del panel, inputs, workspace, cuda_output, task_map
    gc.collect()
    test_backend.device_fn.empty_cache()
