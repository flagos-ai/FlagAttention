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


import importlib
import torch
import pytest

from flag_attn.testing import backend as test_backend
import flag_attn

torch.random.manual_seed(10086)

pytestmark = pytest.mark.skipif(not test_backend.is_available(), reason="requires an available accelerator")

def max_diff(a, b):
    return (a - b).abs().max().item()

def zero_percent(a, b):
    diff = (a - b).abs()
    num_non_zeros = diff.nonzero().shape[0]
    return (1.0 - num_non_zeros/ diff.numel()) * 100.0

def report(name, actual, expected):
    print(f"{name}: \tmax_difference: {max_diff(actual, expected):0.6f}\tzero_diff elements: {zero_percent(actual, expected):0.3f}%")


@pytest.mark.parametrize("seed", [17, 35, 36, 68, 77])
@pytest.mark.parametrize("operator", ["flash_attention", "flash_attention_split_kv"])
def test_splitkv_large_logits(seed, operator):
    # These inputs expose early rounding of split outputs and cancellation in
    # the softmax/combine steps. Keep the same accuracy bound as the main suite.
    generator = torch.Generator(device=test_backend.device).manual_seed(seed)
    q = torch.randn((1, 2, 4, 16), generator=generator, device=test_backend.device, dtype=torch.float16) * 10
    k = torch.randn((1, 1, 8202, 16), generator=generator, device=test_backend.device, dtype=torch.float16) * 10
    v = torch.randn(k.shape, generator=generator, device=test_backend.device, dtype=torch.float16) * 10
    expected = flag_attn.testing.flash_attention(q, k, v, False, upcast=True)
    baseline = flag_attn.testing.flash_attention(q, k, v, False, upcast=False)
    actual = getattr(flag_attn, operator)(q, k, v)
    assert actual.dtype == q.dtype
    assert max_diff(actual, expected) <= 2 * max_diff(baseline, expected) + 1e-5


def test_splitkv_single_split_preserves_dtype():
    generator = torch.Generator(device=test_backend.device).manual_seed(2026)
    q, k, v = [
        torch.randn((1, 1, 16, 16), generator=generator, device=test_backend.device, dtype=torch.bfloat16)
        for _ in range(3)
    ]
    actual = flag_attn.flash_attention_split_kv(q, k, v)
    expected = flag_attn.testing.flash_attention(q, k, v, False, upcast=True)
    assert actual.dtype == q.dtype
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("operator", ["flash_attention", "flash_attention_split_kv"])
def test_splitkv_independent_kv_strides(operator):
    generator = torch.Generator(device=test_backend.device).manual_seed(2026)
    q = torch.randn((2, 4, 1, 32), generator=generator, device=test_backend.device, dtype=torch.float16)
    k = torch.randn((2, 2, 257, 32), generator=generator, device=test_backend.device, dtype=torch.float16)
    v = torch.randn((2, 257, 2, 32), generator=generator, device=test_backend.device, dtype=torch.float16).transpose(1, 2)
    assert k.stride() != v.stride()
    actual = getattr(flag_attn, operator)(q, k, v)
    expected = flag_attn.testing.flash_attention(q, k, v, False, upcast=True)
    baseline = flag_attn.testing.flash_attention(q, k, v, False, upcast=False)
    assert max_diff(actual, expected) <= 2 * max_diff(baseline, expected) + 1e-5


def _splitkv_masked_reference(q, k, v, causal):
    groups = q.shape[1] // k.shape[1]
    k = k.double().repeat_interleave(groups, dim=1)
    v = v.double().repeat_interleave(groups, dim=1)
    scores = q.double() @ k.transpose(-1, -2) * q.shape[-1]**-0.5
    m, n = q.shape[-2], k.shape[-2]
    rows = torch.arange(m, device=q.device)[:, None] + n - m
    cols = torch.arange(n, device=q.device)[None, :]
    mask = (rows >= cols) if causal else torch.ones((m, n), device=q.device, dtype=torch.bool)
    scores = scores.masked_fill(~mask, float("-inf"))
    # Empty rows have zero probability rather than softmax(-inf, ..., -inf).
    safe_scores = torch.where(mask.any(-1)[:, None], scores, 0.0)
    probabilities = safe_scores.softmax(-1).masked_fill(~mask, 0.0)
    return probabilities @ v, scores.logsumexp(-1)


def _force_kv_splits(monkeypatch, splits):
    for name in ("flag_attn.flash", "flag_attn.split_kv"):
        monkeypatch.setattr(importlib.import_module(name), "num_splits_herustic", lambda *args: splits)


@pytest.mark.parametrize("operator", ["flash_attention", "flash_attention_split_kv"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("head_size", [16, 64], ids=["d16", "d64"])
@pytest.mark.parametrize("m,n", [(256, 256), (257, 257), (129, 385), (257, 129)])
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "noncausal"])
def test_splitkv_empty_causal_partitions(monkeypatch, operator, dtype, head_size, m, n, causal):
    # Force both public launchers onto the split path regardless of GPU SM count.
    _force_kv_splits(monkeypatch, 2)
    generator = torch.Generator(device=test_backend.device).manual_seed(145)
    q = torch.randn((1, 2, m, head_size), device=test_backend.device, dtype=dtype, generator=generator)
    k = torch.randn((1, 1, n, head_size), device=test_backend.device, dtype=dtype, generator=generator)
    v = torch.randn(k.shape, device=test_backend.device, dtype=dtype, generator=generator)
    expected, expected_lse = _splitkv_masked_reference(q, k, v, causal)
    if operator == "flash_attention":
        actual, lse, *_ = flag_attn.flash_attention(q, k, v, causal=causal, return_log_normalizer=True)
        torch.testing.assert_close(lse.double(), expected_lse, atol=2e-3, rtol=2e-3)
    else:
        actual = flag_attn.flash_attention_split_kv(q, k, v, causal=causal)
    assert actual.dtype == dtype and actual.shape == q.shape
    assert torch.isfinite(actual).all()
    tolerance = 2e-3 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(actual.double(), expected, atol=tolerance, rtol=tolerance)
    if causal and m > n:
        assert torch.count_nonzero(actual[:, :, :m-n]) == 0


@pytest.mark.parametrize("operator", ["flash_attention", "flash_attention_split_kv"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("splits", [0, 1], ids=["auto", "single"])
def test_splitkv_empty_causal_dispatch(monkeypatch, operator, dtype, splits):
    if splits:
        _force_kv_splits(monkeypatch, splits)
    generator = torch.Generator(device=test_backend.device).manual_seed(145)
    q, k, v = [torch.randn((1, 1, 256, 16), device=test_backend.device, dtype=dtype, generator=generator) for _ in range(3)]
    expected, _ = _splitkv_masked_reference(q, k, v, True)
    actual = getattr(flag_attn, operator)(q, k, v, causal=True)
    tolerance = 2e-3 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(actual.double(), expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("m,n", [(256, 256), (257, 129)])
def test_splitkv_empty_causal_gradients(monkeypatch, dtype, m, n):
    _force_kv_splits(monkeypatch, 2)
    generator = torch.Generator(device=test_backend.device).manual_seed(145)
    q = torch.randn((1, 2, m, 16), device=test_backend.device, dtype=dtype, generator=generator).requires_grad_()
    k = torch.randn((1, 1, n, 16), device=test_backend.device, dtype=dtype, generator=generator).requires_grad_()
    v = torch.randn(k.shape, device=test_backend.device, dtype=dtype, generator=generator).requires_grad_()
    ref_inputs = [x.detach().double().requires_grad_() for x in (q, k, v)]
    expected, _ = _splitkv_masked_reference(*ref_inputs, True)
    actual = flag_attn.flash_attention(q, k, v, causal=True)
    grad = torch.randn(q.shape, device=test_backend.device, dtype=dtype, generator=generator)
    actual_gradients = torch.autograd.grad(actual, (q, k, v), grad)
    expected_gradients = torch.autograd.grad(expected, ref_inputs, grad.double())
    tolerance = 2e-3 if dtype == torch.float16 else 2e-2
    for actual_grad, expected_grad in zip(actual_gradients, expected_gradients):
        assert torch.isfinite(actual_grad).all()
        torch.testing.assert_close(actual_grad.double(), expected_grad, atol=tolerance, rtol=2e-2)


@pytest.mark.parametrize('device_id', list(range(test_backend.device_fn.device_count())))
@pytest.mark.parametrize('scale', [1.0, 2.0, 3.0, 4.0])
@pytest.mark.parametrize('B, Hq, Hk, M, N, D', [
    (2, 4, 4, 512, 612, 128),
    (2, 4, 4, 1024, 1034, 64),
    (2, 4, 4, 2048, 2048, 32),
    (2, 4, 4, 4096, 4096, 16),
    (2, 4, 4, 4001, 4001, 32),
    (2, 4, 4, 4001, 4096, 64),
    (2, 4, 4, 4096, 4000, 128),
    (1, 2, 2, 8192, 8202, 16),
    (1, 2, 2, 8192, 8192, 32),
    # test for mqa/gqa
    (2, 4, 2, 512, 612, 128),
    (2, 4, 1, 1024, 1034, 64),
    (2, 4, 2, 2048, 2048, 32),
    (2, 4, 1, 4096, 4096, 16),
    (2, 4, 2, 4001, 4001, 32),
    (2, 4, 1, 4001, 4096, 64),
    (2, 4, 2, 4096, 4000, 128),
    (1, 2, 1, 8192, 8202, 16),
    (1, 2, 1, 8192, 8192, 32),
])
@pytest.mark.parametrize('causal', [True, False])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('stride_order', ['BHTD', 'BTHD'])
def test_attention_fwd(B, Hq, Hk, M, N, D, causal, stride_order, dtype, scale, device_id):
    device = f"{test_backend.device}:{device_id}"
    if stride_order == "BHTD":
        q = torch.empty((B, Hq, M, D), dtype=dtype, device=device).normal_(mean=0., std=scale)
        k = torch.empty((B, Hk, N, D), dtype=dtype, device=device).normal_(mean=0., std=scale)
        v = torch.empty((B, Hk, N, D), dtype=dtype, device=device).normal_(mean=0., std=scale)
    else:
        q = torch.empty((B, M, Hq, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2)
        k = torch.empty((B, N, Hk, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2)
        v = torch.empty((B, N, Hk, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2)

    o_ref = flag_attn.testing.flash_attention(q, k, v, causal, upcast=True)
    o_torch = flag_attn.testing.flash_attention(q, k, v, causal, upcast=False)
    o_hyp = flag_attn.flash_attention(q, k, v, causal)

    torch_max_diff = max_diff(o_torch, o_ref)
    triton_max_diff = max_diff(o_hyp, o_ref)
    report("o hyp", o_hyp, o_ref)
    report("o torch", o_torch, o_ref)
    assert triton_max_diff <= 2 * torch_max_diff + 1e-5


@pytest.mark.parametrize('device_id', list(range(test_backend.device_fn.device_count())))
@pytest.mark.parametrize('scale', [10.0])
@pytest.mark.parametrize('B, Hq, Hk, M, N, D', [
    (2, 4, 4, 1, 612, 128),
    (2, 4, 4, 1, 1034, 64),
    (2, 4, 4, 1, 2048, 32),
    (2, 4, 4, 1, 4096, 16),
    (2, 4, 4, 1, 4001, 32),
    (2, 4, 4, 1, 4096, 64),
    (2, 4, 4, 2, 4000, 128),
    (1, 2, 2, 4, 8202, 16),
    (1, 2, 2, 1, 8192, 32),
    # test for mqa/gqa
    (2, 4, 2, 1, 612, 128),
    (2, 4, 1, 1, 1034, 64),
    (2, 4, 2, 1, 2048, 32),
    (2, 4, 1, 1, 4096, 16),
    (2, 4, 2, 1, 4001, 32),
    (2, 4, 1, 1, 4096, 64),
    (2, 4, 2, 2, 4000, 128),
    (1, 2, 1, 4, 8202, 16),
    (1, 2, 1, 1, 8192, 32),
])
@pytest.mark.parametrize('causal', [True, False])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('stride_order', ['BHTD', 'BTHD'])
def test_attention_splitkv(B, Hq, Hk, M, N, D, causal, stride_order, dtype, scale, device_id):
    device = f"{test_backend.device}:{device_id}"
    if stride_order == "BHTD":
        q = torch.empty((B, Hq, M, D), dtype=dtype, device=device).normal_(mean=0., std=scale)
        k = torch.empty((B, Hk, N, D), dtype=dtype, device=device).normal_(mean=0., std=scale)
        v = torch.empty((B, Hk, N, D), dtype=dtype, device=device).normal_(mean=0., std=scale)
    else:
        q = torch.empty((B, M, Hq, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2)
        k = torch.empty((B, N, Hk, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2)
        v = torch.empty((B, N, Hk, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2)

    o_ref = flag_attn.testing.flash_attention(q, k, v, causal, upcast=True)
    o_torch = flag_attn.testing.flash_attention(q, k, v, causal, upcast=False)
    o_hyp = flag_attn.flash_attention(q, k, v, causal)

    torch_max_diff = max_diff(o_torch, o_ref)
    triton_max_diff = max_diff(o_hyp, o_ref)
    report("o hyp", o_hyp, o_ref)
    report("o torch", o_torch, o_ref)
    assert triton_max_diff <= 2 * torch_max_diff + 1e-5

@pytest.mark.parametrize('device_id', list(range(test_backend.device_fn.device_count())))
@pytest.mark.parametrize('scale', [1.0, 2.0, 3.0, 4.0])
@pytest.mark.parametrize('B, Hq, Hk, M, N, D', [
    (2, 4, 4, 512, 612, 128),
    (2, 4, 4, 1024, 1034, 64),
    (2, 4, 4, 2048, 2048, 32),
    (2, 4, 4, 4096, 4096, 16),
    (2, 4, 4, 4001, 4001, 32),
    (2, 4, 4, 4001, 4096, 64),
    (2, 4, 4, 4096, 4001, 128),
    (1, 2, 2, 8192, 8202, 16),
    (1, 2, 2, 8192, 8192, 32),
    (2, 4, 4, 10006, 10, 128),
    # test for mqa/gqa
    (2, 4, 2, 512, 612, 128),
    (2, 4, 1, 1024, 1034, 64),
    (2, 4, 2, 2048, 2048, 32),
    (2, 4, 1, 4096, 4096, 16),
    (2, 4, 2, 4001, 4001, 32),
    (2, 4, 1, 4001, 4096, 64),
    (2, 4, 2, 4096, 4001, 128),
    (1, 2, 1, 8192, 8202, 16),
    (1, 2, 1, 8192, 8192, 32),
    (2, 4, 2, 10006, 10, 128),
])
@pytest.mark.parametrize('causal', [True, False])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('stride_order', ['BHTD', 'BTHD'])
def test_attention_bwd(B, Hq, Hk, M, N, D, causal, stride_order, dtype, scale, device_id):
    device = f"{test_backend.device}:{device_id}"
    if stride_order == "BHTD":
        q = torch.empty((B, Hq, M, D), dtype=dtype, device=device).normal_(mean=0., std=scale).requires_grad_()
        k = torch.empty((B, Hk, N, D), dtype=dtype, device=device).normal_(mean=0., std=scale).requires_grad_()
        v = torch.empty((B, Hk, N, D), dtype=dtype, device=device).normal_(mean=0., std=scale).requires_grad_()
        do = torch.randn((B, Hq, M, D), dtype=dtype, device=device)
    else:
        q = torch.empty((B, M, Hq, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2).requires_grad_()
        k = torch.empty((B, N, Hk, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2).requires_grad_()
        v = torch.empty((B, N, Hk, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2).requires_grad_()
        do = torch.randn((B, M, Hq, D), dtype=dtype, device=device).transpose(1, 2)

    o_ref = flag_attn.testing.flash_attention(q, k, v, causal=causal, upcast=True)
    o_torch = flag_attn.testing.flash_attention(q, k, v, causal=causal, upcast=False)
    o_hyp = flag_attn.flash_attention(q, k, v, causal=causal)

    gq_ref, gk_ref, gv_ref = torch.autograd.grad(o_ref, (q, k, v), do)
    gq_torch, gk_torch, gv_torch = torch.autograd.grad(o_torch, (q, k, v), do)
    gq_hyp, gk_hyp, gv_hyp = torch.autograd.grad(o_hyp, (q, k, v), do)

    o_torch_max_diff = max_diff(o_torch, o_ref)
    gq_torch_max_diff = max_diff(gq_torch, gq_ref)
    gk_torch_max_diff = max_diff(gk_torch, gk_ref)
    gv_torch_max_diff = max_diff(gv_torch, gv_ref)

    o_triton_max_diff = max_diff(o_hyp, o_ref)
    gq_triton_max_diff = max_diff(gq_hyp, gq_ref)
    gk_triton_max_diff = max_diff(gk_hyp, gk_ref)
    gv_triton_max_diff = max_diff(gv_hyp, gv_ref)

    assert o_triton_max_diff < 2 * o_torch_max_diff + 1e-5
    assert gq_triton_max_diff < 2 * gq_torch_max_diff + 1e-5
    assert gk_triton_max_diff < 2 * gk_torch_max_diff + 1e-5
    assert gv_triton_max_diff < 2 * gv_torch_max_diff + 1e-5


@pytest.mark.parametrize('device_id', list(range(test_backend.device_fn.device_count())))
@pytest.mark.parametrize('seed', [55, 94])
def test_attention_bwd_dropout_bfloat16_precision(device_id, seed):
    # These seeds expose dQ error from rounding scaled output gradients and O.
    # Reuse the full gradient checks and their existing accuracy bounds.
    with torch.random.fork_rng(devices=[device_id]):
        torch.manual_seed(seed)
        test_attention_bwd_dropout(
            B=2, H=4, M=4096, N=4096, D=16, causal=True, dropout_p=0.8,
            stride_order='BTHD', dtype=torch.bfloat16, scale=1.0,
            device_id=device_id,
        )


@pytest.mark.parametrize('device_id', list(range(test_backend.device_fn.device_count())))
@pytest.mark.parametrize('scale', [1.0, 2.0, 3.0, 4.0])
@pytest.mark.parametrize('B, H, M, N, D', [
    (2, 4, 512, 612, 128),
    (2, 4, 1024, 1034, 64),
    (2, 4, 2048, 2048, 32),
    (2, 4, 4096, 4096, 16),
    (2, 4, 4001, 4001, 32),
    (2, 4, 4001, 4096, 64),
    (2, 4, 4096, 4001, 128),
    (1, 2, 8192, 8202, 16),
    (1, 2, 8192, 8192, 32),
])
@pytest.mark.parametrize('causal', [False])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('stride_order', ['BHTD', 'BTHD'])
def test_attention_with_aux_outs(B, H, M, N, D, causal, stride_order, dtype, scale, device_id):
    device = f"{test_backend.device}:{device_id}"
    if stride_order == "BHTD":
        q = torch.empty((B, H, M, D), dtype=dtype, device=device).normal_(mean=0., std=scale)
        k = torch.empty((B, H, N, D), dtype=dtype, device=device).normal_(mean=0., std=scale)
        v = torch.empty((B, H, N, D), dtype=dtype, device=device).normal_(mean=0., std=scale)
    else:
        q = torch.empty((B, M, H, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2)
        k = torch.empty((B, N, H, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2)
        v = torch.empty((B, N, H, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2)

    o_ref, log_norm_ref, tot_attn_ref = flag_attn.testing.flash_attention(q, k, v, causal, return_log_normalizer=True, return_total_attention=True, upcast=True)
    o_torch, log_norm_torch, tot_attn_torch = flag_attn.testing.flash_attention(q, k, v, causal, return_log_normalizer=True, return_total_attention=True, upcast=False)
    o_hyp, log_norm_hyp, tot_attn_hyp, *_ = flag_attn.flash_attention(q, k, v, causal, return_log_normalizer=True, return_total_attention=True)


    torch_max_diff = max_diff(o_torch, o_ref)
    triton_max_diff = max_diff(o_hyp, o_ref)
    assert triton_max_diff <= 2 * torch_max_diff + 1e-5

    torch_max_diff = max_diff(log_norm_torch, log_norm_ref)
    triton_max_diff = max_diff(log_norm_hyp, log_norm_ref)
    assert triton_max_diff <= 2 * torch_max_diff + 1e-5

    torch_max_diff = max_diff(tot_attn_torch, tot_attn_ref)
    triton_max_diff = max_diff(tot_attn_hyp, tot_attn_ref)
    assert triton_max_diff <= 2 * torch_max_diff + 1e-5


@pytest.mark.parametrize('device_id', list(range(test_backend.device_fn.device_count())))
@pytest.mark.parametrize('scale', [1.0, 2.0])
@pytest.mark.parametrize('B, H, M, N, D', [
    (2, 4, 512, 612, 128),
    (2, 4, 1024, 1034, 64),
    (2, 4, 2048, 2048, 32),
    (2, 4, 4096, 4096, 16),
    (2, 4, 4001, 4001, 32),
    (2, 4, 4001, 4096, 64),
    (2, 4, 4096, 4000, 128),
    (1, 2, 8192, 8202, 16),
    (1, 2, 8192, 8192, 32),
])
@pytest.mark.parametrize('causal', [False, True])
@pytest.mark.parametrize('dropout_p', [0.5, 0.8])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('stride_order', ['BHTD', 'BTHD'])
def test_attention_fwd_dropout(B, H, M, N, D, causal, dropout_p, stride_order, dtype, scale, device_id):
    device = f"{test_backend.device}:{device_id}"
    if stride_order == "BHTD":
        q = torch.empty((B, H, M, D), dtype=dtype, device=device).normal_(mean=0., std=scale)
        k = torch.empty((B, H, N, D), dtype=dtype, device=device).normal_(mean=0., std=scale)
        v = torch.empty((B, H, N, D), dtype=dtype, device=device).normal_(mean=0., std=scale)
    else:
        q = torch.empty((B, M, H, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2)
        k = torch.empty((B, N, H, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2)
        v = torch.empty((B, N, H, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2)

    o_hyp, _, _, seed, offset = flag_attn.flash_attention(q, k, v, causal, dropout_p=dropout_p, return_seed_offset=True)
    mask = flag_attn.testing.recompute_mask(B, H, M, N, dropout_p, seed, offset, device)
    o_ref = flag_attn.testing.flash_attention(q, k, v, causal, dropout_p=dropout_p, dropout_mask=mask, upcast=True)
    o_torch = flag_attn.testing.flash_attention(q, k, v, causal, dropout_p=dropout_p, dropout_mask=mask, upcast=False)

    torch_max_diff = max_diff(o_torch, o_ref)
    triton_max_diff = max_diff(o_hyp, o_ref)
    report("o hyp", o_hyp, o_ref)
    report("o torch", o_torch, o_ref)
    assert triton_max_diff <= 2 * torch_max_diff + 1e-5


# @pytest.mark.parametrize('increment', [random.randint(0, 1000000000) for i in range(100)])
@pytest.mark.parametrize('device_id', list(range(test_backend.device_fn.device_count())))
@pytest.mark.parametrize('scale', [1.0, 2.0])
@pytest.mark.parametrize('B, H, M, N, D', [
    (2, 4, 512, 612, 128),
    (2, 4, 1024, 1034, 64),
    (2, 4, 2048, 2048, 32),
    (2, 4, 4096, 4096, 16),
    (2, 4, 4001, 4001, 32),
    (2, 4, 4001, 4096, 64),
    (2, 4, 4096, 4000, 128),
    (1, 2, 8192, 8202, 16),
    (1, 2, 8192, 8192, 32),
])
@pytest.mark.parametrize('causal', [True, False])
@pytest.mark.parametrize('dropout_p', [0.5, 0.8])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('stride_order', ['BHTD', 'BTHD'])
def test_attention_bwd_dropout(B, H, M, N, D, causal, dropout_p, stride_order, dtype, scale, device_id):
    device = f"{test_backend.device}:{device_id}"
    if stride_order == "BHTD":
        q = torch.empty((B, H, M, D), dtype=dtype, device=device).normal_(mean=0., std=scale).requires_grad_()
        k = torch.empty((B, H, N, D), dtype=dtype, device=device).normal_(mean=0., std=scale).requires_grad_()
        v = torch.empty((B, H, N, D), dtype=dtype, device=device).normal_(mean=0., std=scale).requires_grad_()
        do = torch.randn((B, H, M, D), dtype=dtype, device=device)
    else:
        q = torch.empty((B, M, H, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2).requires_grad_()
        k = torch.empty((B, N, H, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2).requires_grad_()
        v = torch.empty((B, N, H, D), dtype=dtype, device=device).normal_(mean=0., std=scale).transpose(1, 2).requires_grad_()
        do = torch.randn((B, M, H, D), dtype=dtype, device=device).transpose(1, 2)

    # from flag_attn.dropout import philox_cuda_seed_offset
    o_hyp, _, _, seed, offset = flag_attn.flash_attention(q, k, v, causal=causal, dropout_p=dropout_p, return_seed_offset=True)
    mask = flag_attn.testing.recompute_mask(B, H, M, N, dropout_p, seed, offset, device)
    o_ref = flag_attn.testing.flash_attention(q, k, v, causal=causal, dropout_p=dropout_p, dropout_mask=mask, upcast=True)
    o_torch = flag_attn.testing.flash_attention(q, k, v, causal=causal, dropout_p=dropout_p, dropout_mask=mask, upcast=False)

    gq_ref, gk_ref, gv_ref = torch.autograd.grad(o_ref, (q, k, v), do)
    gq_torch, gk_torch, gv_torch = torch.autograd.grad(o_torch, (q, k, v), do)
    gq_hyp, gk_hyp, gv_hyp = torch.autograd.grad(o_hyp, (q, k, v), do)

    o_torch_max_diff = max_diff(o_torch, o_ref)
    gq_torch_max_diff = max_diff(gq_torch, gq_ref)
    gk_torch_max_diff = max_diff(gk_torch, gk_ref)
    gv_torch_max_diff = max_diff(gv_torch, gv_ref)

    o_triton_max_diff = max_diff(o_hyp, o_ref)
    gq_triton_max_diff = max_diff(gq_hyp, gq_ref)
    gk_triton_max_diff = max_diff(gk_hyp, gk_ref)
    gv_triton_max_diff = max_diff(gv_hyp, gv_ref)

    assert o_triton_max_diff < 2 * o_torch_max_diff + 1e-5
    assert gq_triton_max_diff < 2 * gq_torch_max_diff + 1e-5
    assert gk_triton_max_diff < 2 * gk_torch_max_diff + 1e-5
    assert gv_triton_max_diff < 2 * gv_torch_max_diff + 1e-5
