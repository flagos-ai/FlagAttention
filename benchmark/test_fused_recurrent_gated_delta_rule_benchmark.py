# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import pytest
import torch

from flag_attn.testing import backend as test_backend
from gdn_utils import (
    benchmark_writer,
    load_vllm_recurrent,
    make_case,
    measure_decode_providers,
    record_decode_result,
)


def _cases():
    # Single-token decode and speculative multi-token updates.
    shapes = [
        (1, 1, 16, 32),
        (2, 1, 16, 32),
        (4, 1, 16, 32),
        (64, 1, 16, 32),
        (64, 1, 16, 64),
        (2, 1, 4, 8),
        (4, 1, 4, 8),
        (32, 1, 4, 8),
        (128, 1, 4, 8),
        (2, 2, 4, 8),
        (2, 4, 4, 8),
        (2, 8, 4, 8),
        (1, 8, 4, 8),
        (4, 8, 4, 8),
        (8, 8, 4, 8),
    ]
    for shape in shapes:
        for dtype in (torch.float16, torch.bfloat16):
            yield shape, dtype, torch.float32, "warm"
    for shape in [(1, 1, 4, 8), (4, 4, 4, 8), (128, 1, 4, 12)]:
        for state_dtype in (torch.float32, torch.bfloat16):
            for cache in ("warm", "cold"):
                yield shape, torch.bfloat16, state_dtype, cache


@pytest.mark.fused_recurrent_gated_delta_rule_fwd
@pytest.mark.benchmark
@pytest.mark.skipif(not test_backend.is_available(), reason="requires an available accelerator")
@pytest.mark.parametrize("shape,dtype,state_dtype,cache", [
    pytest.param(shape, dtype, state_dtype, cache, id=(
        "N{}_L{}_H{}_HV{}".format(*shape)
        + f"-{dtype}-{state_dtype}-state-{cache}"
    ))
    for shape, dtype, state_dtype, cache in dict.fromkeys(_cases())
])
@torch.inference_mode()
def test_fused_recurrent_gated_delta_rule_fwd_benchmark(shape, dtype, state_dtype, cache, record_property, request):
    from flag_attn import fused_recurrent_gated_delta_rule_fwd

    n, length, h, hv = shape
    # Both providers time the same contiguous inputs, prepared before measurement.
    case = make_case(
        n, length, h, hv, state_dtype=state_dtype, dtype=dtype,
        strided=False, spec=length > 1, seed=2026,
    )
    write = benchmark_writer(request.config)
    vllm_gdn = load_vllm_recurrent("fused_recurrent_gated_delta_rule_fwd", write)
    providers = {}
    if vllm_gdn is not None:
        providers["vllm"] = lambda: vllm_gdn.fused_recurrent_gated_delta_rule_fwd(**case)
    providers["candidate"] = lambda: fused_recurrent_gated_delta_rule_fwd(**case)
    latency, measurement = measure_decode_providers(
        providers, case["initial_state"], active_rows=n * length + 1, cache=cache
    )
    record_decode_result(
        record_property, "fused_recurrent_gated_delta_rule_fwd", shape, dtype, state_dtype,
        vllm_gdn, latency, measurement, write,
    )
