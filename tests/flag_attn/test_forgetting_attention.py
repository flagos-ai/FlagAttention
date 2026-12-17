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

"""Forgetting Attention correctness and launch tests."""

import os

import pytest
import torch

from flag_attn import capture_forgetting_attention, parallel_forgetting_attn, prepare_forgetting_attention
from flag_attn.testing import backend as test_backend
from flag_attn.testing.forgetting import (
    ForgettingCase,
    assert_bitwise,
    call_optimized,
    case_id,
    make_inputs,
)
from flag_attn.utils import has_triton_tle


def _torch_acp_reference(inputs, case, threshold=-10.0, scale=None):
    """PyTorch causal Forgetting Attention using ACP key-block pruning."""
    q, k, v, gate = inputs
    b, m, hq, d = q.shape
    n = k.shape[1]
    groups = hq // k.shape[2]
    if groups != 1:
        k = k.repeat_interleave(groups, dim=2)
        v = v.repeat_interleave(groups, dim=2)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    q_low, k_low = q, k
    q = q.float()
    k = k.float()
    v = v.float().transpose(1, 2)
    prefix = gate.transpose(1, 2).cumsum(-1, dtype=torch.float32)
    block_m = 1 if m == 1 else 128
    block_n = 16 if m == 1 else (64 if test_backend.runtime.device.vendor_name == "ascend" or d <= 64 else 128)
    key_ends = torch.arange(block_n - 1, n + block_n - 1, block_n, device=q.device).clamp_max(n - 1)
    end_prefix = prefix.index_select(-1, key_ends)
    output = torch.empty((b, hq, m, d), device=q.device, dtype=torch.float32)
    sm_scale = case.scale if scale is None else scale

    for query_start in range(0, m, block_m):
        query_end = min(query_start + block_m, m)
        positions = n - m + torch.arange(query_start, query_end, device=q.device)
        anchor = prefix[..., n - m + query_start]
        first_key = ((anchor[..., None] - end_prefix) < threshold).sum(-1) * block_n
        key_start = int(first_key.min().item())
        key_end = min(n, n - m + query_end)
        keys = torch.arange(key_start, key_end, device=q.device)
        if m == 1:
            # Decode multiplies in the input dtype, then accumulates in FP32.
            scores = (
                q_low[:, :, query_start:query_end].unsqueeze(-2)
                * k_low[:, :, key_start:key_end].unsqueeze(-3)
            ).float().sum(-1)
        else:
            scores = torch.matmul(q[:, :, query_start:query_end], k[:, :, key_start:key_end].transpose(-1, -2))
        scores = scores * sm_scale
        scores = scores + prefix.index_select(-1, positions)[..., :, None] - prefix.index_select(-1, keys)[..., None, :]
        valid = (keys[None, None, None, :] >= first_key[..., None, None]) & (
            keys[None, None, None, :] <= positions[None, None, :, None]
        )
        scores = scores.masked_fill(~valid, -float("inf"))
        probabilities = torch.softmax(scores, dim=-1)
        output[:, :, query_start:query_end] = torch.matmul(probabilities, v[:, :, key_start:key_end])
    return output.transpose(1, 2).to(inputs[0].dtype)


def _assert_matches_torch_acp(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.isfinite(actual).all().item()
    assert torch.isfinite(expected).all().item()
    reference = expected.float()
    difference = actual.float() - reference
    error_rms = difference.square().mean().sqrt().item()
    reference_rms = reference.square().mean().sqrt().item()
    error_ratio = error_rms / (reference_rms + 1e-8)
    assert error_ratio < 0.005, f"relative RMS error {error_ratio:.6f} exceeds 0.005"


def _case(
    case_id,
    query_len,
    *,
    batch=2,
    heads=8,
    kv_len=None,
    kv_heads=None,
    head_dim=64,
    dtype="bfloat16",
    scale=1.3,
):
    return ForgettingCase(
        id=case_id,
        batch=batch,
        query_len=query_len,
        kv_len=query_len if kv_len is None else kv_len,
        query_heads=heads,
        kv_heads=heads if kv_heads is None else kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        scale=scale,
    )


CASES = [
    # Padded dimensions and grouped queries.
    _case("S002", 111, batch=3, heads=2, head_dim=100, dtype="float16", scale=1.0),
    _case("S003", 1024, batch=3, kv_heads=2, head_dim=60, dtype="float16", scale=0.1),
    _case("S004", 1024, batch=3, kv_heads=2, head_dim=128, dtype="float16", scale=0.1),
    # Full and partial tiles around 64 and 128 tokens.
    _case("S001", 63, batch=1, heads=1, dtype="float16", scale=1.0),
    _case("S033", 64),
    _case("S034", 65),
    _case("S035", 127),
    _case("S036", 128),
    _case("S037", 129),
    # Small head dimensions and long prefill.
    _case("S049", 1025, head_dim=16, dtype="float16"),
    _case("S054", 1025, head_dim=32),
    _case("S011", 4096, batch=4, heads=32),
    _case("S024", 4096, batch=4, heads=32, head_dim=128),
    _case("S048", 8193),
    # Single-token decode and queries with a cached prefix.
    _case("S031", 1),
    _case("S062", 1, kv_len=63),
    _case("S064", 1020, batch=4, heads=2, kv_len=2098),
    _case("S089", 1024, batch=4, heads=2, kv_len=2048, head_dim=128, dtype="float16"),
]


TLE_AVAILABLE = has_triton_tle(3, 6, 0, required_api=("gpu.wgmma", "gpu.copy", "gpu.set_layout"))
CUDA_SM90 = test_backend.is_nvidia() and test_backend.cuda_capability() == (9, 0)
HOPPER_EXPECTED = CUDA_SM90 and TLE_AVAILABLE and os.environ.get("FLAG_ATTN_FORCE_GENERIC", "0") != "1"
pytestmark = [
    pytest.mark.parallel_forgetting_attn,
    pytest.mark.skipif(
        not test_backend.supports_operator("parallel_forgetting_attn"),
        reason="selected Forgetting Attention implementation is unavailable",
    ),
]


@pytest.mark.parametrize("case", CASES, ids=case_id)
@pytest.mark.parametrize("seed", [0, 1])
@torch.inference_mode()
def test_forgetting_attention_matches_torch_acp(case, seed):
    inputs = make_inputs(case, seed)
    expected = _torch_acp_reference(inputs, case)
    cold = call_optimized(inputs, case)
    warm = call_optimized(inputs, case)
    _assert_matches_torch_acp(cold, expected)
    _assert_matches_torch_acp(warm, expected)
    assert_bitwise(cold, warm)


@pytest.mark.parametrize(
    "case",
    [c for c in CASES if c.id in {"S001", "S003", "S011", "S024", "S031", "S034", "S064"}],
    ids=case_id,
)
@torch.inference_mode()
def test_forgetting_attention_prefix_and_boundaries(case):
    inputs = make_inputs(case)
    m, n = case.query_len, case.kv_len
    prefix, starts, _, _, bn = prepare_forgetting_attention(*inputs, False, None, case.scale, -10.0, 1, True)
    expected_prefix = torch.cumsum(inputs[3].transpose(1, 2), -1, dtype=torch.float32)
    assert torch.equal(prefix, expected_prefix)
    qm = 1 if m == 1 else 128
    qpos = n - m + torch.arange(0, m, qm, device=test_backend.device)
    kpos = torch.arange(bn - 1, n + bn - 1, bn, device=test_backend.device).clamp_max(n - 1)
    anchors = expected_prefix[..., qpos]
    ends = expected_prefix[..., kpos]
    expected_starts = ((anchors[..., :, None] - ends[..., None, :]) < -10.0).sum(-1) * bn
    assert torch.equal(starts, expected_starts)


def _reuse_case(dtype="bfloat16"):
    return _case("reuse", 65, kv_len=129, heads=4, scale=0.125, dtype=dtype)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@torch.inference_mode()
def test_forgetting_attention_launch_reuse(dtype):
    case = _reuse_case(dtype)
    inputs = make_inputs(case, 37)
    for threshold, scale in [(-10.0, 1), (-5.0, 1.0), (-10.0, 0.125), (0.0, 0.125)]:
        output = call_optimized(inputs, case, threshold, scale)
        assert_bitwise(output, call_optimized(inputs, case, threshold, scale))
        _assert_matches_torch_acp(output, _torch_acp_reference(inputs, case, threshold, scale))
    fresh = tuple(t.clone() for t in inputs)
    _assert_matches_torch_acp(call_optimized(fresh, case), _torch_acp_reference(fresh, case))
    fresh[0].mul_(0.5)
    fresh[2].neg_()
    fresh[3].mul_(1.125)
    _assert_matches_torch_acp(call_optimized(fresh, case), _torch_acp_reference(fresh, case))


@pytest.mark.parametrize("offset", [0, 1, 2, 3])
@torch.inference_mode()
def test_forgetting_attention_gate_alignment(offset):
    case = _reuse_case()
    q, k, v, gate = make_inputs(case, 5)
    storage = torch.empty(gate.numel() + offset, device=test_backend.device, dtype=gate.dtype)
    shifted = storage[offset:].view_as(gate)
    shifted.copy_(gate)
    inputs = (q, k, v, shifted)
    _assert_matches_torch_acp(call_optimized(inputs, case), _torch_acp_reference(inputs, case))


@torch.inference_mode()
def test_forgetting_attention_nondefault_stream():
    if not all(hasattr(test_backend.device_fn, name) for name in ("Stream", "stream")):
        pytest.skip("backend does not expose streams")
    case = _reuse_case()
    for _ in range(2):
        stream = test_backend.device_fn.Stream()
        with test_backend.device_fn.stream(stream):
            inputs = make_inputs(case, 8)
            expected = _torch_acp_reference(inputs, case)
            out = call_optimized(inputs, case)
            _assert_matches_torch_acp(out, expected)
        stream.synchronize()


@pytest.mark.parametrize("problem", ["head_first", "seq_start", "threshold_none", "threshold_positive",
                                    "threshold_nan", "scale_inf", "gate_dtype", "q_dtype", "noncontiguous"])
@torch.inference_mode()
def test_forgetting_attention_rejects_unsupported(problem):
    if not HOPPER_EXPECTED and problem in ("head_first", "seq_start", "threshold_none", "noncontiguous"):
        pytest.skip("this restriction applies only to the Hopper specialization")
    case = _reuse_case()
    q, k, v, gate = make_inputs(case)
    kwargs = dict(head_first=False, seq_start=None, sm_scale=0.125, adaptive_threshold=-10.0)
    if problem == "head_first":
        kwargs["head_first"] = True
    elif problem == "seq_start":
        kwargs["seq_start"] = torch.zeros(2, device=test_backend.device, dtype=torch.int32)
    elif problem == "threshold_none":
        kwargs["adaptive_threshold"] = None
    elif problem == "threshold_positive":
        kwargs["adaptive_threshold"] = 1.0
    elif problem == "threshold_nan":
        kwargs["adaptive_threshold"] = float("nan")
    elif problem == "scale_inf":
        kwargs["sm_scale"] = float("inf")
    elif problem == "gate_dtype":
        gate = gate.half()
    elif problem == "q_dtype":
        q = q.float()
    else:
        q = torch.empty((*q.shape[:-1], q.shape[-1] * 2), device=test_backend.device, dtype=q.dtype)[..., ::2]
    with pytest.raises((NotImplementedError, ValueError)):
        parallel_forgetting_attn(q, k, v, gate, **kwargs)


@pytest.mark.parametrize("id", ["S031", "S034", "S024"])
@torch.inference_mode()
def test_forgetting_attention_explicit_async_and_hot_launch(id):
    case = next(c for c in CASES if c.id == id)
    inputs = make_inputs(case)
    call_optimized(inputs, case)
    with capture_forgetting_attention() as records:
        call_optimized(inputs, case)
    test_backend.device_fn.synchronize()
    if HOPPER_EXPECTED:
        attention = [r for r in records if "cp.async.bulk.tensor" in r[1].asm.get("ptx", "")]
        assert len(attention) == 1
        _, compiled, _, _, cache_hit = attention[0]
        assert cache_hit
        assert ("wgmma.mma_async" in compiled.asm["ptx"]) == (case.query_len > 1)
    else:
        assert any(r[0].__name__ == "_fwd_kernel" for r in records)
