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


import math

import pytest
import torch

import flag_attn
from flag_attn import chunk_log_linear_attn, log_linear_attn
from flag_attn.runtime.backend import resolve_operator
from flag_attn.testing import backend as test_backend
from flag_attn.testing.log_linear_attn import log_linear_attn_reference

pytestmark = pytest.mark.log_linear_attn


def _make_inputs(batch, sequence, heads, dim):
    levels = math.ceil(math.log2(sequence)) + 1
    q = torch.randn(batch, sequence, 1, dim, device=test_backend.device, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(batch, sequence, heads, dim, device=test_backend.device, dtype=torch.bfloat16)
    g = -0.05 * torch.rand(batch, sequence, heads, device=test_backend.device, dtype=torch.float32)
    level_scales = torch.sigmoid(
        torch.randn(
            batch,
            sequence,
            heads,
            levels,
            device=test_backend.device,
            dtype=torch.float32,
        )
    ).to(torch.bfloat16)
    return q, k, v, g, level_scales


def _assert_close(name, expected, actual, ratio=0.004):
    assert actual.shape == expected.shape, f"{name}: shape {actual.shape} != {expected.shape}"
    assert torch.isfinite(actual).all(), f"{name}: NaN/Inf detected"
    assert torch.isfinite(expected).all(), f"{name}: reference contains NaN/Inf"
    error = (expected - actual.to(expected.dtype)).square().mean().sqrt()
    reference = expected.square().mean().sqrt()
    error_ratio = (error / (reference + 1e-8)).item()
    assert error_ratio < ratio, (
        f"{name}: shape={tuple(actual.shape)}, RMS error ratio={error_ratio:.9f}, threshold={ratio}"
    )


def _reference_dtype():
    # NVIDIA supports FP64; retain FP32 for backends without double support.
    return torch.float64 if test_backend.is_nvidia() else torch.float32


def test_chunk_log_linear_attn_public_export():
    assert "log_linear_attn" in flag_attn.__all__
    assert "chunk_log_linear_attn" in flag_attn.__all__
    assert callable(log_linear_attn)
    assert callable(chunk_log_linear_attn)
    assert log_linear_attn is resolve_operator(
        "log_linear_attn", "flag_attn.FLA.log_linear_attn.chunk_tle", "log_linear_attn"
    )
    assert chunk_log_linear_attn is resolve_operator(
        "chunk_log_linear_attn", "flag_attn.FLA.log_linear_attn", "chunk_log_linear_attn"
    )


@pytest.mark.skipif(
    not test_backend.supports_operator("log_linear_attn", tle=True),
    reason="selected Log-Linear implementation is unavailable",
)
@pytest.mark.parametrize(
    ("batch", "sequence", "heads", "dim"),
    [
        (1, 64, 2, 64),
        (1, 128, 2, 128),
        (1, 256, 2, 256),
    ],
)
@pytest.mark.parametrize("seed", [0, 42])
@torch.inference_mode()
def test_chunk_log_linear_attn_matches_reference(batch, sequence, heads, dim, seed):
    torch.manual_seed(seed)
    inputs = _make_inputs(batch, sequence, heads, dim)
    expected = log_linear_attn_reference(*inputs, compute_dtype=_reference_dtype())

    actual = log_linear_attn(*inputs)
    _assert_close("output", expected, actual)


@pytest.mark.skipif(
    not test_backend.supports_operator("log_linear_attn", tle=True),
    reason="selected Log-Linear implementation is unavailable",
)
@pytest.mark.parametrize(
    ("batch", "sequence", "heads", "dim"),
    [
        (1, 8192, 96, 128),
        (2, 16384, 16, 128),
        (4, 2048, 16, 128),
        (4, 4096, 64, 128),
        (8, 2048, 32, 256),
        (8, 1024, 8, 64),
    ],
)
@torch.inference_mode()
def test_log_linear_attn_benchmark_shapes_match_reference(batch, sequence, heads, dim):
    """Validate every benchmark output against PyTorch, independently of FLA."""
    torch.manual_seed(0)
    inputs = _make_inputs(batch, sequence, heads, dim)
    expected = log_linear_attn_reference(*inputs, compute_dtype=_reference_dtype())
    actual = log_linear_attn(*inputs)
    _assert_close("benchmark shape", expected, actual)


@pytest.mark.parametrize("compute_dtype", [torch.float32, torch.float64])
@torch.inference_mode()
def test_log_linear_attn_reference_matches_scalar_sum(compute_dtype):
    """Check blocking and level boundaries against a separate scalar formula."""
    generator = torch.Generator().manual_seed(17)
    batch, sequence, heads, dim = 2, 8, 2, 3
    q = torch.randn(batch, sequence, 1, dim, generator=generator, dtype=torch.float64)
    k = torch.randn(q.shape, generator=generator, dtype=torch.float64)
    v = torch.randn(batch, sequence, heads, 4, generator=generator, dtype=torch.float64)
    g = -0.2 * torch.rand(batch, sequence, heads, generator=generator, dtype=torch.float64)
    scales = torch.rand(batch, sequence, heads, 4, generator=generator, dtype=torch.float64)
    expected = torch.zeros_like(v)
    for b in range(batch):
        for t in range(sequence):
            for h in range(heads):
                for j in range(t + 1):
                    level = 0
                    if j != t:
                        for candidate in range(1, sequence.bit_length()):
                            half = 1 << (candidate - 1)
                            anchor = t - t % half
                            if t % (2 * half) >= half and anchor - half <= j < anchor:
                                level = candidate
                                break
                    decay = g[b, j + 1:t + 1, h].sum().exp()
                    score = (q[b, t, 0] * k[b, j, 0]).sum()
                    expected[b, t, h] += score * decay * scales[b, t, h, level] * v[b, j, h]
    actual = log_linear_attn_reference(
        q, k, v, g, scales, compute_dtype=compute_dtype,
        query_block_size=3, head_block_size=1,
    )
    assert actual.dtype == compute_dtype
    tolerance = 1e-5 if compute_dtype == torch.float32 else 1e-12
    torch.testing.assert_close(actual, expected.to(compute_dtype), rtol=tolerance, atol=tolerance)
