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

"""Compare the selected Forgetting Attention backend with ACP using backend timing."""
from __future__ import annotations

import math
import statistics

import pytest
import torch
import torch.nn.functional as F

try:
    from benchmark.recording import benchmark_metric, record_benchmark_result
except ModuleNotFoundError:  # Execution from the benchmark directory.
    from recording import benchmark_metric, record_benchmark_result

from flag_attn.testing import backend as test_backend
from flag_attn.testing.forgetting import (
    ForgettingCase,
    call_optimized,
    case_id,
    make_inputs,
)

DEFAULT_CASES = [
    ForgettingCase(*row) for row in (
        ("S001", 1, 63, 63, 1, 1, 64, "float16", 1.0),
        ("S003", 3, 1024, 1024, 8, 2, 60, "float16", 0.1),
        ("S011", 4, 4096, 4096, 32, 32, 64, "bfloat16", 1.3),
        ("S024", 4, 4096, 4096, 32, 32, 128, "bfloat16", 1.3),
        ("S031", 2, 1, 1, 8, 8, 64, "bfloat16", 1.3),
        ("S034", 2, 65, 65, 8, 8, 64, "bfloat16", 1.3),
        ("S064", 4, 1020, 2098, 2, 2, 64, "bfloat16", 1.3),
    )
]


def official_native():
    """Load the author implementation and adapt benchmark inputs to its API."""
    if not test_backend.is_nvidia():
        return None
    try:
        from forgetting_transformer import forgetting_attention
    except (ImportError, OSError, RuntimeError):
        return None

    def official_acp(q, k, v, gate, *, scale, threshold):
        d = q.shape[-1]
        padded = 1 << (d - 1).bit_length()
        if d != padded:
            q, k, v = (F.pad(t, (0, padded - d)) for t in (q, k, v))
        groups = q.shape[2] // k.shape[2]
        if groups != 1:
            k, v = (t.repeat_interleave(groups, dim=2) for t in (k, v))
        out = forgetting_attention(
            q, k, v, gate, head_first=False, seq_start=None,
            sm_scale=scale, adaptive_threshold=threshold,
        )
        return out if d == padded else out[..., :d].contiguous()

    return official_acp


pytestmark = [
    pytest.mark.parallel_forgetting_attn,
    pytest.mark.skipif(not test_backend.supports_operator("parallel_forgetting_attn"), reason="selected Forgetting Attention implementation is unavailable"),
]


def benchmark_samples(fn, warmup, rep):
    if warmup < 1 or rep < 1:
        raise ValueError("warmup and rep must both be positive millisecond budgets")
    samples = test_backend.do_bench(fn, warmup=warmup, rep=rep, return_mode="all")
    if not isinstance(samples, (list, tuple)):
        samples = [samples]
    if not all(math.isfinite(x) and x > 0 for x in samples):
        raise RuntimeError("invalid benchmark timing")
    return samples


@torch.inference_mode()
def benchmark_case(case, warmup=40, rep=400, rounds=3, seed=0):
    if rounds < 1:
        raise ValueError("rounds must be positive")
    inputs = make_inputs(case, seed)
    providers = {"flag_attn": lambda: call_optimized(inputs, case)}
    official = official_native()
    compare_official = official is not None
    if compare_official:
        def official_call():
            return official(*inputs, scale=case.scale, threshold=-10.0)

        expected = official_call()
        torch.testing.assert_close(call_optimized(inputs, case).float(), expected.float(), atol=0.01, rtol=0.01)
        del expected
        providers["official"] = official_call
    measurements = []
    for index in range(rounds):
        order = list(providers)
        if (index + int(case.id[1:])) % 2:
            order.reverse()
        result = {"round": index, "provider_order": order}
        for name in order:
            values = benchmark_samples(providers[name], warmup, rep)
            result[name] = {"median_ms": statistics.median(values), "samples_ms": values}
        measurements.append(result)
    baseline = statistics.median(r["official"]["median_ms"] for r in measurements) if compare_official else None
    candidate = statistics.median(r["flag_attn"]["median_ms"] for r in measurements)
    return {"case": case, "baseline": ("official_acp" if case.reference_kind == "native" else "official_acp_adapted") if compare_official else None,
            "latency_base": baseline, "latency": candidate, "speedup": baseline / candidate if baseline is not None else None,
            "accuracy": "close_pass" if compare_official else "not_checked", "rounds": measurements}


def print_row(row):
    case = row["case"]
    shape = ",".join(str(dim) for dim in case.shape)
    baseline = "N/A" if row["latency_base"] is None else f'{row["latency_base"]:.6f}'
    speedup = "N/A" if row["speedup"] is None else f'{row["speedup"]:.3f}x'
    print(f'{case.id:<5} {shape:<28} {case.dtype:<9} {case.reference_kind:<7} {baseline:>10} {row["latency"]:>10.6f} {speedup:>9}', flush=True)


def metric_for(row):
    case = row["case"]
    return benchmark_metric(
        shape_detail=[
            list(case.shape),
            {"scale": case.scale, "threshold": -10.0},
        ],
        latency_base=row["latency_base"], latency=row["latency"],
        speedup=row["speedup"], accuracy=row["accuracy"],
    )


@pytest.mark.parametrize("case", DEFAULT_CASES, ids=case_id)
def test_forgetting_attention_benchmark(case, record_property):
    row = benchmark_case(case)
    print_row(row)
    record_benchmark_result(
        record_property,
        op_name="parallel_forgetting_attn",
        dtype=str(getattr(torch, case.dtype)),
        mode="forward",
        level="end_to_end",
        result=[metric_for(row)],
    )
