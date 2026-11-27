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

"""Tests for the AscendC dequantisation kernel driven through TLE-raw.

The module is skipped when the Triton TLE extension, the accelerator runtime or
the CANN AscendC headers are missing, so CPU and CUDA CI jobs stay green.
"""

import pytest
import torch

pytest.importorskip("triton.experimental.tle")
pytest.importorskip("torch_npu")

from flag_attn.sage_attention import quant_per_token  # noqa: E402
from flag_attn.sage_attention.ascend import (  # noqa: E402
    HAS_TLE_DEQUANT,
    dequant_per_token_i8_tle,
    describe,
)
from flag_attn.sage_attention.native.dequant import dequant_per_token_i8  # noqa: E402

ATOL = 1e-3
RTOL = 1e-3

# (batch, heads, seq, dim); dim is fixed at 128 by the device tile.
TLE_TEST_SHAPES = [
    (1, 1, 128, 128),
    (1, 2, 256, 128),
    (2, 4, 512, 128),
    (1, 8, 1024, 128),
]


def _device():
    if torch.npu.is_available():
        return "npu"
    pytest.skip("no Ascend device available")


def _require(device):
    if not HAS_TLE_DEQUANT:
        pytest.skip(describe())


@pytest.mark.parametrize("batch,heads,seq,dim", TLE_TEST_SHAPES)
def test_dequant_tle_matches_triton(batch, heads, seq, dim):
    device = _device()
    _require(device)
    torch.manual_seed(0)
    x = torch.randn((batch, heads, seq, dim), dtype=torch.float16, device=device)
    x_i8, scale = quant_per_token(x)
    out = dequant_per_token_i8_tle(x_i8, scale)
    ref = dequant_per_token_i8(x_i8, scale)
    torch.testing.assert_close(out, ref, atol=ATOL, rtol=RTOL)


def test_dequant_tle_scale_one():
    device = _device()
    _require(device)
    x = torch.randint(-127, 128, (1, 2, 256, 128), dtype=torch.int8, device=device)
    scale = torch.ones((1, 2, 256), dtype=torch.float32, device=device)
    out = dequant_per_token_i8_tle(x, scale)
    ref = x.float().half()
    torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0)


def test_dequant_tle_rejects_bad_shape():
    device = _device()
    _require(device)
    x = torch.zeros((1, 1, 64, 64), dtype=torch.int8, device=device)
    scale = torch.ones((1, 1, 64), dtype=torch.float32, device=device)
    with pytest.raises(ValueError):
        dequant_per_token_i8_tle(x, scale)


def test_dequant_tle_large_tensor():
    """8192 tiles, the size used by the large-sequence benchmark shapes."""
    device = _device()
    _require(device)
    torch.manual_seed(0)
    x = torch.randn((4, 32, 8192, 128), dtype=torch.float16, device=device)
    x_i8, scale = quant_per_token(x)
    out = dequant_per_token_i8_tle(x_i8, scale)
    ref = dequant_per_token_i8(x_i8, scale)
    assert not torch.isnan(out).any()
    torch.testing.assert_close(out, ref, atol=ATOL, rtol=RTOL)


def test_operator_backend_tle_matches_triton():
    device = _device()
    _require(device)
    from flag_attn import sage_attention

    torch.manual_seed(0)
    q = torch.randn((1, 4, 512, 128), dtype=torch.float16, device=device)
    k = torch.randn((1, 2, 512, 128), dtype=torch.float16, device=device)
    v = torch.randn((1, 2, 512, 128), dtype=torch.float16, device=device)
    q_i8, q_scale = quant_per_token(q)
    k_i8, k_scale = quant_per_token(k)
    out_tle = sage_attention(q_i8, k_i8, v, q_scale, k_scale, causal=True, backend="tle")
    out_ref = sage_attention(q_i8, k_i8, v, q_scale, k_scale, causal=True, backend="triton")
    torch.testing.assert_close(out_tle, out_ref, atol=1e-3, rtol=1e-3)
