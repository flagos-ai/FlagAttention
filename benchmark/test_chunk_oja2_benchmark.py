# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Oja2 operator timing; these measurements are not whole-GSA2 training."""

import os

import pytest
import torch

from baseline.chunk_oja2 import DTYPES, SHAPES, build_inputs, native
from benchmark.recording import BenchmarkRecorder
from flag_attn import chunk_oja2
from flag_attn.testing import backend as test_backend


pytestmark = [
    pytest.mark.chunk_oja2,
    pytest.mark.skipif(not test_backend.is_nvidia(), reason="This port is validated only on NVIDIA H20"),
]


@pytest.mark.parametrize("phase", ["forward", "forward_backward"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_chunk_oja2_benchmark(phase, dtype, record_property):
    baseline = native()
    baseline_sha = os.environ.get("FLAG_ATTN_OJA2_BASELINE_COMMIT")
    baseline_source = f"fanwenyue12345/gsa2@{baseline_sha}" if baseline is not None else None
    print(f"Oja2 {phase} baseline source: {baseline_source or 'none (candidate latency only)'}")
    recorder = BenchmarkRecorder(
        record_property, op_name="chunk_oja2", dtype=str(dtype), mode="operator", phase=phase,
        baseline=baseline_source,
    )
    for shape in SHAPES:
        torch.manual_seed(42)
        inputs, kwargs = build_inputs(shape, dtype, test_backend.device)
        backward = phase == "forward_backward"
        for tensor in inputs:
            tensor.requires_grad_(backward)
        do = torch.randn(shape, device=test_backend.device, dtype=dtype) if backward else None

        def measure(operator):
            def run():
                if backward:
                    for tensor in inputs:
                        tensor.grad = None
                output, _ = operator(*inputs, **kwargs)
                if backward:
                    output.backward(do)

            return test_backend.do_bench(run, warmup=25, rep=100, return_mode="median")

        base_ms = measure(baseline) if baseline is not None else None
        candidate_ms = measure(chunk_oja2)
        recorder.add(
            shape_detail=shape, latency_base=base_ms, latency=candidate_ms,
            case_id=f"chunk_oja2::{phase}::{dtype}::{'x'.join(map(str, shape))}",
        )
        print(f"{phase} {shape}: baseline={base_ms} ms, candidate={candidate_ms:.4f} ms")
    recorder.record()
