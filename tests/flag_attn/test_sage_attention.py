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
from types import SimpleNamespace

import pytest
import torch

from benchmark import test_sage_attention_benchmark as bench
from flag_attn.testing import backend as test_backend
from flag_attn import sage_attention
from flag_attn.sageattention import per_block_int8


pytestmark = pytest.mark.skipif(
    not test_backend.supports_operator("sage_attention"),
    reason=test_backend.skip_reason("sage_attention"),
)

_REQUIRES_CAUSAL = pytest.mark.skipif(
    bench.CAUSAL_PARAM is None, reason="Selected SageAttention implementation has no native causal mode",
)


def _expand_scale(scale, block_size, length):
    return scale.repeat_interleave(block_size, dim=-1)[..., :length, None]


def _headwise_matmul(left, right):
    return torch.stack(
        [
            torch.stack([left[batch, head] @ right[batch, head] for head in range(left.shape[1])])
            for batch in range(left.shape[0])
        ]
    )


def _reference(q, k, v, q_scale, k_scale, tensor_layout, attn_mask=None, is_causal=False):
    if tensor_layout == "NHD":
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

    q = q.float() * _expand_scale(q_scale, 128, q.shape[-2])
    k = k.float() * _expand_scale(k_scale, 64, k.shape[-2])

    num_groups = q.shape[1] // k.shape[1]
    k = torch.repeat_interleave(k, num_groups, dim=1)
    v = torch.repeat_interleave(v, num_groups, dim=1)

    logits_log2 = _headwise_matmul(q, k.transpose(-1, -2))
    if is_causal:
        causal_mask = torch.ones(q.shape[-2], k.shape[-2], device=q.device, dtype=torch.bool).tril()
        logits_log2 = logits_log2.masked_fill(~causal_mask, float("-inf"))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            logits_log2 = logits_log2.masked_fill(~attn_mask, float("-inf"))
        else:
            logits_log2 = logits_log2 + attn_mask

    probabilities = torch.softmax(logits_log2 * math.log(2.0), dim=-1)
    output = _headwise_matmul(probabilities, v.float())
    lse = torch.logsumexp(logits_log2 * math.log(2.0), dim=-1) / math.log(2.0)

    if tensor_layout == "NHD":
        output = output.transpose(1, 2)
    return output, lse


@pytest.mark.sage_attention
@pytest.mark.parametrize("tensor_layout", ["HND", "NHD"])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_forward_matches_dequantized_reference(tensor_layout, num_kv_heads):
    torch.manual_seed(2026)
    batch_size, num_query_heads, seq_len, head_dim = 1, 2, 128, 64
    q = torch.randn(batch_size, num_query_heads, seq_len, head_dim, device=test_backend.device, dtype=torch.float16)
    k = torch.randn(batch_size, num_kv_heads, seq_len, head_dim, device=test_backend.device, dtype=torch.float16)
    v = torch.randn_like(k)

    if tensor_layout == "NHD":
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()

    q_int8, q_scale, k_int8, k_scale = per_block_int8(q, k, tensor_layout=tensor_layout)
    actual, actual_lse = bench.call_sage_attention(
        q_int8,
        k_int8,
        v,
        q_scale,
        k_scale,
        tensor_layout=tensor_layout,
        return_lse=True,
    )
    expected, expected_lse = _reference(
        q_int8,
        k_int8,
        v,
        q_scale,
        k_scale,
        tensor_layout,
    )

    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual_lse, expected_lse, atol=2e-2, rtol=2e-2)


@pytest.mark.sage_attention
@pytest.mark.parametrize("tensor_layout", ["HND", "NHD"])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("output_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tuned", [False, True] if test_backend.is_nvidia() else [False])
@pytest.mark.parametrize("is_causal", [False, True] if bench.CAUSAL_PARAM is not None else [False])
def test_causal_matches_dequantized_reference(
    tensor_layout, num_kv_heads, head_dim, output_dtype, tuned, is_causal
):
    torch.manual_seed(2026)
    batch_size, num_query_heads, seq_len = 1, 2, 128
    q = torch.randn(batch_size, num_query_heads, seq_len, head_dim, device=test_backend.device, dtype=torch.float16)
    k = torch.randn(batch_size, num_kv_heads, seq_len, head_dim, device=test_backend.device, dtype=torch.float16)
    v = torch.randn_like(k)

    if tensor_layout == "NHD":
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()

    q_int8, q_scale, k_int8, k_scale = per_block_int8(q, k, tensor_layout=tensor_layout)
    actual, actual_lse = bench.call_sage_attention(
        q_int8,
        k_int8,
        v,
        q_scale,
        k_scale,
        tensor_layout=tensor_layout,
        return_lse=True,
        output_dtype=output_dtype,
        maxnreg=(168 if head_dim == 64 else 128) if tuned else None,
        is_causal=is_causal,
    )
    expected, expected_lse = _reference(
        q_int8,
        k_int8,
        v,
        q_scale,
        k_scale,
        tensor_layout,
        is_causal=is_causal,
    )

    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual_lse, expected_lse, atol=2e-2, rtol=2e-2)


@pytest.mark.sage_attention
@pytest.mark.skipif(test_backend.device != "npu", reason="Ascend paired attention")
@pytest.mark.parametrize("output_dtype", [torch.float16, torch.bfloat16])
def test_ascend_paired_softmax(output_dtype):
    torch.manual_seed(42)
    q = torch.randn((1, 8, 1024, 128), device=test_backend.device, dtype=torch.float16)
    k = torch.randn((1, 4, 2048, 128), device=q.device, dtype=q.dtype)
    v = torch.randn_like(k)

    # Two KV panels per head. Exercise cancellation, FP16 limits and ordinary GQA.
    q[:, :6] = 0.125
    k[:, 0, :1024], k[:, 0, 1024:] = 0.00039, 0.00031113
    v[:, 0, :1024], v[:, 0, 1024:] = 64.0, -64.0
    k[:, 1] = 0.000424
    k[:, 2] = -0.48974609375
    k[:, 2, 0] = 0.0
    v[:, 1:3] = torch.finfo(v.dtype).max
    v[:, 1:3, :, 1::2] = -torch.finfo(v.dtype).max

    qi, qs, ki, ks = per_block_int8(q, k)
    out, lse = sage_attention(qi, ki, v, qs, ks, output_dtype=output_dtype, return_lse=True)
    expected, expected_lse = _reference(qi, ki, v, qs, ks, "HND")
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse, expected_lse, atol=2e-4, rtol=2e-4)


@pytest.mark.sage_attention
@pytest.mark.skipif(test_backend.device != "npu", reason="Ascend strided fallback")
def test_ascend_strided_inputs():
    def strided(x):
        storage = x.new_zeros((*x.shape[:-1], 2 * x.shape[-1]))
        storage[..., ::2] = x
        return storage[..., ::2]

    torch.manual_seed(42)
    q = torch.randn((1, 2, 256, 64), device=test_backend.device, dtype=torch.float16)
    k = torch.randn((1, 1, 128, 64), device=q.device, dtype=q.dtype)
    v = torch.randn_like(k)
    qi, qs, ki, ks = per_block_int8(q, k)
    inputs = (qi, ki, v, qs, ks)
    out, lse = sage_attention(*(strided(x) for x in inputs), return_lse=True)
    expected, expected_lse = _reference(*inputs, "HND")
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse, expected_lse, atol=2e-4, rtol=2e-4)


@pytest.mark.sage_attention
@pytest.mark.skipif(not test_backend.is_nvidia(), reason="Hopper-specific SageAttention path")
@pytest.mark.parametrize("is_causal, q_len, kv_len", [(True, 1088, 1088), (False, 1031, 1088), (False, 1031, 1089)])
@pytest.mark.parametrize("output_dtype", [torch.float16, torch.bfloat16])
def test_hopper_long_sequence_tiles(is_causal, q_len, kv_len, output_dtype):
    from flag_attn.FLA.utils import is_nvidia_hopper_device

    if not is_nvidia_hopper_device():
        pytest.skip("Requires NVIDIA Hopper")

    # Exercise a half-full final Q tile, aligned KV, and a one-token KV tail.
    torch.manual_seed(42)
    q = torch.randn((1, 2, q_len, 128), device=test_backend.device, dtype=torch.float16)
    k = torch.randn((1, 1, kv_len, 128), device=q.device, dtype=q.dtype)
    v = torch.randn_like(k)
    qi, qs, ki, ks = per_block_int8(q, k)
    actual, lse = sage_attention(
        qi, ki, v, qs, ks, is_causal=is_causal, output_dtype=output_dtype, return_lse=True,
    )
    expected, expected_lse = _reference(qi, ki, v, qs, ks, "HND", is_causal=is_causal)
    assert actual.dtype == output_dtype
    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse, expected_lse, atol=2e-4, rtol=2e-4)


@pytest.mark.sage_attention
def test_forward_rejects_non_positive_maxnreg():
    q = torch.zeros((1, 1, 128, 64), device=test_backend.device, dtype=torch.int8)
    k = torch.zeros_like(q)
    v = torch.zeros(q.shape, device=test_backend.device, dtype=torch.float16)
    q_scale = torch.ones((1, 1, 1), device=test_backend.device)
    k_scale = torch.ones((1, 1, 2), device=test_backend.device)

    with pytest.raises(ValueError, match="maxnreg must be positive"):
        bench.call_sage_attention(q, k, v, q_scale, k_scale, maxnreg=0)


@pytest.mark.sage_attention
@pytest.mark.parametrize("mask_kind", ["bool", "additive"])
@pytest.mark.parametrize("kv_len", [70, 257])
def test_forward_supports_masks_and_partial_blocks(mask_kind, kv_len):
    torch.manual_seed(7)
    q = torch.randn((1, 1, 129, 128), device=test_backend.device, dtype=torch.float16)
    k = torch.randn((1, 1, kv_len, 128), device=test_backend.device, dtype=torch.float16)
    v = torch.randn_like(k)

    if mask_kind == "bool":
        attn_mask = torch.ones((1, 1, 129, kv_len), device=test_backend.device, dtype=torch.bool)
        attn_mask[..., ::3] = False
    else:
        attn_mask = torch.zeros((1, 1, 129, kv_len), device=test_backend.device, dtype=torch.float32)
        attn_mask[..., ::3] = -2.0

    q_int8, q_scale, k_int8, k_scale = per_block_int8(q, k)
    actual, actual_lse = bench.call_sage_attention(
        q_int8,
        k_int8,
        v,
        q_scale,
        k_scale,
        attn_mask=attn_mask,
        return_lse=True,
    )
    expected, expected_lse = _reference(
        q_int8,
        k_int8,
        v,
        q_scale,
        k_scale,
        "HND",
        attn_mask,
    )

    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual_lse, expected_lse, atol=2e-2, rtol=2e-2)


@pytest.mark.sage_attention
@pytest.mark.parametrize("length", [64, 129, 257])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("output_dtype", [torch.float16, torch.bfloat16])
def test_default_and_partial_tiles(length, head_dim, output_dtype):
    torch.manual_seed(42)
    q = torch.randn((1, 2, length, head_dim), device=test_backend.device, dtype=torch.float16)
    k, v = torch.randn_like(q), torch.randn_like(q)
    qi, qs, ki, ks = per_block_int8(q, k)
    actual, actual_lse = sage_attention(qi, ki, v, qs, ks, output_dtype=output_dtype, return_lse=True)
    expected, expected_lse = _reference(qi, ki, v, qs, ks, "HND", is_causal=bench.DEFAULT_CAUSAL)
    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual_lse, expected_lse, atol=2e-2, rtol=2e-2)


@pytest.mark.sage_attention
@_REQUIRES_CAUSAL
def test_causal_future_values_do_not_affect_prefix():
    torch.manual_seed(7)
    q = torch.randn((2, 2, 256, 64), device=test_backend.device, dtype=torch.float16)
    k, v = torch.randn_like(q), torch.randn_like(q)
    qi, qs, ki, ks = per_block_int8(q, k)
    actual, _ = sage_attention(qi, ki, v, qs, ks, is_causal=True)
    changed_v = v.clone()
    changed_v[..., 64:, :] += 10
    changed, _ = sage_attention(qi, ki, changed_v, qs, ks, is_causal=True)
    torch.testing.assert_close(actual[..., :64, :], changed[..., :64, :], atol=0, rtol=0)


@pytest.mark.sage_attention
@_REQUIRES_CAUSAL
def test_causal_rejects_unequal_lengths_and_explicit_mask():
    q = torch.ones((1, 1, 128, 64), device=test_backend.device, dtype=torch.int8)
    k = torch.ones((1, 1, 64, 64), device=test_backend.device, dtype=torch.int8)
    v = torch.ones(k.shape, device=test_backend.device, dtype=torch.float16)
    qs, ks = torch.ones((1, 1, 1), device=test_backend.device), torch.ones((1, 1, 1), device=test_backend.device)
    with pytest.raises(ValueError, match="equal"):
        sage_attention(q, k, v, qs, ks, is_causal=True)
    with pytest.raises(ValueError, match="attn_mask"):
        sage_attention(
            q,
            q,
            v,
            qs,
            ks,
            is_causal=True,
            attn_mask=torch.ones((1, 1, 128, 128), device=test_backend.device, dtype=torch.bool),
        )


@pytest.mark.sage_attention
def test_benchmark_defaults_and_causal_overrides():
    args = bench.parse_args([])
    assert bench.parse_args(["--no-is-causal"]).is_causal is False
    shapes = tuple((args.batch_size, args.num_heads, length, args.head_dim) for length in args.seq_lens)
    assert shapes == tuple((4, 32, length, 128) for length in (1024, 2048, 4096, 8192, 16384, 32768))
    assert args.is_causal is False
    assert bench.parse_args(["--is-causal"]).is_causal is True
    assert args.output_dtype == "bfloat16"
    assert (args.warmup, args.rep, args.maxnreg) == (25, 100, None)


@pytest.mark.sage_attention
@pytest.mark.parametrize("is_causal", [False, True] if bench.CAUSAL_PARAM is not None else [False])
@pytest.mark.parametrize("maxnreg", [None, 128])
def test_benchmark_times_quantization_and_attention(monkeypatch, capsys, is_causal, maxnreg):
    state = {"timed": False, "provider": 0}
    quant_calls, attention_calls, baseline_calls = [], [], []

    def quantize(q, k):
        assert q.dtype == k.dtype == torch.float16
        quant_calls.append((state["timed"], state["provider"]))
        scale = torch.ones((1, 1, 1), device=q.device)
        return q.to(torch.int8), scale, k.to(torch.int8), scale

    def attention(q, k, v, q_scale, k_scale, **kwargs):
        assert q.dtype == k.dtype == torch.int8
        assert kwargs.get("is_causal", False) is is_causal
        assert kwargs["maxnreg"] == maxnreg
        attention_calls.append((state["timed"], state["provider"]))
        return v.to(kwargs["output_dtype"]), None

    def baseline(q, k, v, **kwargs):
        assert kwargs == {
            "is_causal": is_causal,
            "tensor_layout": "HND",
            "qk_quant_gran": "per_warp",
            "pv_accum_dtype": "fp16+fp32",
            "smooth_k": False,
            "smooth_v": False,
            "return_lse": False,
        }
        baseline_calls.append((state["timed"], state["provider"]))
        return v

    def timer(function, **kwargs):
        state["provider"] += 1
        state["timed"] = True
        try:
            for _ in range(2):
                function()
        finally:
            state["timed"] = False
        return 1.0

    monkeypatch.setattr(bench, "per_block_int8", quantize)
    monkeypatch.setattr(bench, "sage_attention", attention)
    monkeypatch.setattr(test_backend.runtime, "device", SimpleNamespace(vendor_name="nvidia"))
    monkeypatch.setattr(bench, "_load_official_fp16_cuda", lambda: baseline)
    monkeypatch.setattr(bench.test_backend, "do_bench", timer)
    monkeypatch.delenv("FLAG_ATTN_BENCHMARK_LOG_PATH", raising=False)
    args = bench.parse_args(["--batch-size", "1", "--num-heads", "1", "--seq-lens", "128", "--head-dim", "64"])
    args.is_causal, args.maxnreg = is_causal, maxnreg
    records = {}
    bench.benchmark(args, records.__setitem__)
    result = records["flag_attn_benchmark_result"]
    assert "Sage CUDA FP16 (fp16+fp32) (ms)" in capsys.readouterr().out
    assert result["baseline"] == "Sage CUDA FP16 (fp16+fp32)"
    assert result["scope"] == "quantization_and_attention"
    assert result["is_causal"] is is_causal
    assert result["result"][0]["speedup"] == 1.0
    assert [call for call in quant_calls if call[0]] == [(True, 2), (True, 2)]
    assert [call for call in attention_calls if call[0]] == [(True, 2), (True, 2)]
    assert [call for call in baseline_calls if call[0]] == [(True, 1), (True, 1)]


@pytest.mark.sage_attention
def test_benchmark_falls_back_to_sdpa_without_fp16_cuda(monkeypatch):
    monkeypatch.setattr(test_backend.runtime, "device", SimpleNamespace(vendor_name="nvidia"))
    monkeypatch.setattr(bench, "_load_official_fp16_cuda", lambda: None)
    monkeypatch.setattr(bench, "_run_cases", lambda args, record, name, fn: (name, fn))
    assert bench.benchmark(bench.parse_args([])) == ("PyTorch SDPA", bench.F.scaled_dot_product_attention)


@pytest.mark.sage_attention
def test_benchmark_without_backend_baseline(monkeypatch, capsys):
    monkeypatch.setattr(test_backend.runtime, "device", SimpleNamespace(vendor_name="unregistered"))
    monkeypatch.setattr(bench, "_load_official_fp16_cuda", lambda: pytest.fail("unexpected CUDA import"))
    monkeypatch.setattr(bench.F, "scaled_dot_product_attention", lambda *a, **kw: pytest.fail("unexpected SDPA call"))
    monkeypatch.delenv("FLAG_ATTN_BENCHMARK_LOG_PATH", raising=False)
    args = bench.parse_args(["--batch-size", "1", "--num-heads", "1", "--seq-lens", "128", "--head-dim", "64",
                             "--warmup", "1", "--rep", "5"])
    records = {}
    bench.benchmark(args, records.__setitem__)

    result = records["flag_attn_benchmark_result"]
    row, = result["result"]
    assert result["baseline"] is None
    assert row["latency"] > 0
    assert row["latency_base"] is row["speedup"] is None
    table = capsys.readouterr().out
    assert "FlagAttn (ms)" in table and "Baseline / FlagAttn" not in table
