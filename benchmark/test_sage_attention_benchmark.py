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

"""SageAttention causal accuracy and end-to-end benchmark."""

import math
import statistics

import pytest
import torch

from flag_attn import sage_attention
from flag_attn.sage_attention import quant_per_block
from flag_attn.sage_attention.native.quantization import KEY_SCALE_BLOCK, QUERY_SCALE_BLOCK


SEQUENCE_LENGTHS = (1024, 2048, 4096, 8192, 16384, 24576, 32704)


def _device():
    try:
        import torch_npu  # noqa: F401

        if torch.npu.is_available():
            return "npu"
    except ImportError:
        pass
    if torch.cuda.is_available():
        return "cuda"
    return None


def _measure(fn, device):
    events = torch.npu.Event if device == "npu" else torch.cuda.Event
    start = events(enable_timing=True)
    end = events(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def _time(fn, device, warmup, iters):
    fn()  # Initialize the kernel cache before measuring the warmup budget.
    elapsed = 0.0
    for count in range(max(warmup, 100)):
        elapsed += _measure(fn, device)
        if count + 1 >= warmup and elapsed >= 200.0:
            break
    return statistics.median(_measure(fn, device) for _ in range(iters))


def _inputs(shape, device, dtype):
    batch, heads, kv_heads, length, dim = shape
    torch.manual_seed(42)
    q = torch.randn((batch, heads, length, dim), dtype=dtype, device=device)
    k = torch.randn((batch, kv_heads, length, dim), dtype=dtype, device=device)
    return q, k, torch.randn_like(k)


def _forward(quantized, v):
    q, q_scale, k, k_scale = quantized
    return sage_attention(q, k, v, q_scale, k_scale)


def _check_sample(quantized, value, output):
    q, q_scale, k, k_scale = quantized
    batch, heads, length, _ = q.shape
    groups = heads // k.shape[1]
    rows = torch.tensor(sorted({0, 63, 64, 127, 128, length // 2, length - 1}))
    positions = torch.arange(length)
    masked = positions[None, :] > rows[:, None]
    for b, h in {(0, 0), (0, heads - 1), (batch - 1, 0), (batch - 1, heads - 1)}:
        kv_h = h // groups
        query = q[b, h].cpu()[rows].float() * q_scale[b, h].cpu()[rows // QUERY_SCALE_BLOCK, None]
        key = k[b, kv_h].cpu().float() * k_scale[b, kv_h].cpu()[positions // KEY_SCALE_BLOCK, None]
        scores = (query @ key.T * math.log(2)).masked_fill(masked, -torch.inf)
        expected = (scores.softmax(-1) @ value[b, kv_h].cpu().float()).to(value.dtype)
        torch.testing.assert_close(output[b, h].cpu()[rows], expected, atol=0.02, rtol=0.02)


@pytest.mark.sage_attention
@pytest.mark.parametrize("length", SEQUENCE_LENGTHS)
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16), ids=("fp16", "bf16"))
@torch.inference_mode()
def test_r10_sage_attention(length, dtype):
    device = _device()
    if device is None:
        pytest.skip("no accelerator available")
    shape = (4, 32, 32, length, 64)
    q, k, v = _inputs(shape, device, dtype)
    quantized = quant_per_block(q, k)
    output = _forward(quantized, v)
    _check_sample(quantized, v, output)
    path = "framework"
    if device == "npu":
        from flag_attn.sage_attention.ascend import r10

        if r10.is_available(quantized[0]):
            path = "r10"

    del output, quantized
    if dtype == torch.float16:
        elapsed = _time(lambda: _forward(quant_per_block(q, k), v), device, warmup=3, iters=9)
        assert math.isfinite(elapsed) and elapsed > 0
        print(f"SAGE_E2E device={device} path={path} S={length} dtype=fp16 median_ms={elapsed:.6f}")
    else:
        print(f"SAGE_ACCURACY device={device} path={path} S={length} dtype=bf16")
