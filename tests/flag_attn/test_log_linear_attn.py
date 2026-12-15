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

_REFERENCE_CASES = [
    # Small shapes across two seeds
    (1, 64, 2, 64, 0),
    (1, 64, 2, 64, 42),
    (1, 128, 2, 128, 0),
    (1, 128, 2, 128, 42),
    (1, 256, 2, 256, 0),
    (1, 256, 2, 256, 42),
    # Benchmark shapes
    (1, 8192, 96, 128, 0),
    (2, 16384, 16, 128, 0),
    (4, 2048, 16, 128, 0),
    (4, 4096, 64, 128, 0),
    (8, 2048, 32, 256, 0),
    (8, 1024, 8, 64, 0),
]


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
    error = (expected - actual.to(expected.dtype)).square().mean().sqrt()
    reference = expected.square().mean().sqrt()
    error_ratio = (error / (reference + 1e-8)).item()
    assert error_ratio < ratio, (
        f"{name}: shape={tuple(actual.shape)}, RMS error ratio={error_ratio:.6f}, threshold={ratio}"
    )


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
@pytest.mark.parametrize(("batch", "sequence", "heads", "dim", "seed"), _REFERENCE_CASES)
@torch.inference_mode()
def test_chunk_log_linear_attn_matches_reference(batch, sequence, heads, dim, seed):
    torch.manual_seed(seed)
    inputs = _make_inputs(batch, sequence, heads, dim)
    compute_dtype = torch.float64 if test_backend.is_nvidia() else torch.float32
    expected = log_linear_attn_reference(*inputs, compute_dtype=compute_dtype)

    actual = log_linear_attn(*inputs)
    _assert_close("output", expected, actual)
