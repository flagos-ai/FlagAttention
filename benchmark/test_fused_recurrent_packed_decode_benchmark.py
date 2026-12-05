# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import pytest
import torch

from flag_attn.testing import backend as test_backend
from gdn_utils import (
    benchmark_writer,
    load_vllm_recurrent,
    make_packed_case,
    measure_decode_providers,
    record_decode_result,
)


def _cases():
    # Decode batch sweep with grouped value heads and two state cache types.
    for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        for hv in (8, 16):
            for state_dtype in (torch.float32, torch.bfloat16):
                yield (n, 1, 4, hv), torch.bfloat16, state_dtype, "warm"
    for shape in [(1, 1, 4, 8), (24, 1, 4, 8), (512, 1, 2, 8)]:
        for state_dtype in (torch.float32, torch.bfloat16):
            for cache in ("warm", "cold"):
                yield shape, torch.bfloat16, state_dtype, cache


@pytest.mark.fused_recurrent_gated_delta_rule_packed_decode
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
def test_fused_recurrent_gated_delta_rule_packed_decode_benchmark(shape, dtype, state_dtype, cache, record_property, request):
    from flag_attn import fused_recurrent_gated_delta_rule_packed_decode

    n, length, h, hv = shape
    case = make_packed_case(n, h, hv, state_dtype=state_dtype, dtype=dtype, seed=2026)
    write = benchmark_writer(request.config)
    vllm_gdn = load_vllm_recurrent("fused_recurrent_gated_delta_rule_packed_decode", write)
    providers = {}
    if vllm_gdn is not None:
        providers["vllm"] = lambda: vllm_gdn.fused_recurrent_gated_delta_rule_packed_decode(**case)
    providers["candidate"] = lambda: fused_recurrent_gated_delta_rule_packed_decode(**case)
    latency, measurement = measure_decode_providers(
        providers, case["initial_state"], active_rows=n + 1, cache=cache
    )
    record_decode_result(
        record_property, "fused_recurrent_gated_delta_rule_packed_decode", shape, dtype, state_dtype,
        vllm_gdn, latency, measurement, write,
    )
