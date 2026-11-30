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

"""Correctness tests for the sage attention operator."""

import math

import pytest
import torch
import torch.nn.functional as F

from flag_attn import sage_attention
from flag_attn.sage_attention import dequant_per_token_i8, quant_per_token

ATOL = 2e-2
RTOL = 2e-2

# (batch, heads, kv_heads, seq, dim, dtype)
SAGE_TEST_SHAPES = [
    (1, 1, 1, 128, 128, torch.float16),
    (1, 2, 2, 256, 128, torch.float16),
    (2, 4, 4, 512, 128, torch.float16),
    (2, 4, 1, 512, 128, torch.float16),
    (1, 8, 2, 1024, 64, torch.float16),
    (2, 2, 2, 1024, 128, torch.float16),
    (1, 4, 4, 2048, 128, torch.float16),
    (2, 8, 2, 2048, 128, torch.float16),
    (1, 2, 2, 4096, 128, torch.float16),
    (1, 1, 1, 8192, 128, torch.float16),
    (4, 32, 8, 1024, 128, torch.float16),
    (2, 16, 16, 2048, 64, torch.float16),
    (1, 3, 3, 512, 256, torch.float16),
    (2, 4, 4, 1024, 128, torch.bfloat16),
    (1, 8, 8, 2048, 128, torch.bfloat16),
]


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


DEVICE = _device()


def _reference(q, k, v, q_scale, k_scale, causal):
    query = (q.float() * q_scale[..., None]).to(v.dtype)
    key = (k.float() * k_scale[..., None]).to(v.dtype)
    if query.shape[1] != key.shape[1]:
        return F.scaled_dot_product_attention(query, key, v, is_causal=causal, enable_gqa=True)
    return F.scaled_dot_product_attention(query, key, v, is_causal=causal)


@pytest.mark.skipif(DEVICE is None, reason="no accelerator available")
@pytest.mark.parametrize("batch,heads,kv_heads,seq,dim,dtype", SAGE_TEST_SHAPES)
@pytest.mark.parametrize("causal", [True, False])
def test_sage_attention_correctness(batch, heads, kv_heads, seq, dim, dtype, causal):
    torch.manual_seed(0)
    q = torch.randn((batch, heads, seq, dim), dtype=dtype, device=DEVICE)
    k = torch.randn((batch, kv_heads, seq, dim), dtype=dtype, device=DEVICE)
    v = torch.randn((batch, kv_heads, seq, dim), dtype=dtype, device=DEVICE)

    q_i8, q_scale = quant_per_token(q)
    k_i8, k_scale = quant_per_token(k)
    assert q_i8.dtype == torch.int8 and q_scale.shape == (batch, heads, seq)

    out = sage_attention(q_i8, k_i8, v, q_scale, k_scale, causal=causal)
    ref = _reference(q_i8, k_i8, v, q_scale, k_scale, causal)
    torch.testing.assert_close(out, ref, atol=ATOL, rtol=RTOL)


@pytest.mark.skipif(DEVICE is None, reason="no accelerator available")
@pytest.mark.parametrize("batch,heads,kv_heads,seq,dim,dtype", SAGE_TEST_SHAPES[:6])
def test_dequant_roundtrip(batch, heads, kv_heads, seq, dim, dtype):
    torch.manual_seed(0)
    x = torch.randn((batch, heads, seq, dim), dtype=dtype, device=DEVICE)
    x_i8, scale = quant_per_token(x)
    out = dequant_per_token_i8(x_i8, scale)
    ref = x_i8.float() * scale[..., None]
    torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(DEVICE is None, reason="no accelerator available")
def test_quant_error_bounded():
    torch.manual_seed(0)
    x = torch.randn((1, 2, 256, 128), dtype=torch.float16, device=DEVICE)
    x_i8, scale = quant_per_token(x)
    out = dequant_per_token_i8(x_i8, scale)
    rel = (out.float() - x.float()).abs().max() / x.float().abs().max()
    assert rel < 1e-2, f"quantisation error too large: {rel}"


@pytest.mark.sage_attention
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_block_attention_defaults_to_causal(dtype):
    from importlib import import_module

    package = import_module("flag_attn.sage_attention")
    quantize = getattr(package, "quant_per_block", None)
    assert callable(quantize), "The public block quantizer is required for R10."

    shape = (1, 2, 129, 64)
    query = torch.zeros(shape, dtype=dtype)
    key = torch.zeros((1, 1, 129, 64), dtype=dtype)
    value = (torch.arange(129, dtype=torch.float32) / 128).to(dtype)
    value = value.view(1, 1, 129, 1).expand(1, 1, 129, 64).contiguous()
    qi, qs, ki, ks = quantize(query, key)

    out = sage_attention(qi, ki, value, qs, ks)
    expected = (value.float().cumsum(2) / torch.arange(1, 130)[None, None, :, None]).to(dtype)
    torch.testing.assert_close(out, expected.expand(shape), atol=ATOL, rtol=RTOL)


@pytest.mark.sage_attention
@pytest.mark.skipif(DEVICE != "npu", reason="requires Ascend")
def test_block_attention_falls_back_without_tle(monkeypatch):
    from flag_attn.sage_attention import quant_per_block
    from flag_attn.sage_attention.ascend import r10

    monkeypatch.setattr(r10, "tle", None)

    def unexpected_launch(*args, **kwargs):
        pytest.fail("The R10 kernel was selected without TLE.")

    monkeypatch.setattr(r10, "forward", unexpected_launch)
    torch.manual_seed(42)
    query = torch.randn((1, 4, 257, 64), dtype=torch.float16, device=DEVICE)
    key = torch.randn((1, 2, 257, 64), dtype=torch.float16, device=DEVICE)
    value = torch.randn_like(key)
    qi, qs, ki, ks = quant_per_block(query, key)

    out = sage_attention(qi, ki, value, qs, ks)
    q_scales = qs.cpu()[..., torch.arange(257) // 128, None]
    k_scales = ks.cpu()[..., torch.arange(257) // 64, None]
    q_ref = (qi.cpu().float() * q_scales).half()
    k_ref = (ki.cpu().float() * k_scales).half().repeat_interleave(2, dim=1)
    v_ref = value.cpu().repeat_interleave(2, dim=1)
    ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=True, scale=math.log(2))
    torch.testing.assert_close(out.cpu(), ref, atol=ATOL, rtol=RTOL)
