# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 FlagOS Contributors

import pytest
import torch

import flag_attn
from flag_attn import runtime
from flag_attn.testing import backend as test_backend
from gdn_utils import check_close, make_packed_case, reference_packed


pytestmark = pytest.mark.fused_recurrent_gated_delta_rule_packed_decode


def _expected_public_beta(b):
    # The T-Head specialization follows vLLM's FP32 sigmoid. Other dispatch
    # paths (including forced generic on T-Head) retain input-dtype rounding.
    beta = torch.sigmoid(b.float())
    packed = flag_attn.fused_recurrent_gated_delta_rule_packed_decode
    if packed.__module__.startswith("flag_attn.runtime.backend._thead."):
        return beta
    return beta.to(b.dtype).float()


def _assert_close(name, actual, expected, dtype=None):
    dtype = actual.dtype if dtype is None else dtype
    atol, rtol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 1e-2)
    torch.testing.assert_close(
        actual, expected, atol=atol, rtol=rtol,
        msg=lambda message: f"{name}: {message}",
    )

@pytest.mark.skipif(not test_backend.is_available(), reason="requires an accelerator")
@pytest.mark.parametrize("batch,H,HV,dtype,state_dtype,strided_mixed_qkv", [
    (1, 16, 64, torch.bfloat16, torch.float32, False),
    (32, 4, 8, torch.float16, torch.float16, True),
])
@torch.inference_mode()
def test_fused_recurrent_packed_decode_matches_reference(
    batch, H, HV, dtype, state_dtype, strided_mixed_qkv,
):
    ordinary = flag_attn.fused_recurrent_gated_delta_rule_fwd
    packed = flag_attn.fused_recurrent_gated_delta_rule_packed_decode
    device = test_backend.device
    generator = torch.Generator(device=device).manual_seed(0)
    K = V = 128
    qkv_dim = 2 * H * K + HV * V
    if strided_mixed_qkv:
        projection = torch.randn(
            batch, qkv_dim + 64, device=device, dtype=dtype, generator=generator,
        )
        mixed_qkv = projection[:, :qkv_dim]
        assert mixed_qkv.stride(0) == qkv_dim + 64
    else:
        mixed_qkv = torch.randn(
            batch, qkv_dim, device=device, dtype=dtype, generator=generator,
        )
    a = torch.randn(batch, HV, device=device, dtype=dtype, generator=generator)
    b = torch.randn(batch, HV, device=device, dtype=dtype, generator=generator)
    A_log = torch.randn(HV, device=device, dtype=dtype, generator=generator)
    dt_bias = torch.randn(HV, device=device, dtype=dtype, generator=generator)
    indices = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    if batch > 3:
        indices[-3:] = -1
        indices[-1] = 0
    state0 = torch.randn(
        batch + 1, HV, V, K, device=device, dtype=state_dtype, generator=generator,
    )
    state_ref, state_packed = state0.clone(), state0.clone()
    # NaN sentinels expose output rows that the packed implementation fails to write.
    out_packed = torch.full((batch, 1, HV, V), float("nan"), device=device, dtype=dtype)

    q, k, v = torch.split(mixed_qkv, (H * K, H * K, HV * V), dim=-1)
    q = q.view(batch, H, K).unsqueeze(1).contiguous()
    k = k.view(batch, H, K).unsqueeze(1).contiguous()
    v = v.view(batch, HV, V).unsqueeze(1).contiguous()
    x = a.float() + dt_bias.float()
    softplus_x = torch.where(
        x <= 20.0, torch.log1p(torch.exp(torch.clamp(x, max=20.0))), x,
    )
    g = (-torch.exp(A_log.float()) * softplus_x).unsqueeze(1)
    beta = _expected_public_beta(b).unsqueeze(1)
    out_ref, final_ref = ordinary(
        q=q, k=k, v=v, g=g, beta=beta, scale=K**-0.5,
        initial_state=state_ref, inplace_final_state=True,
        cu_seqlens=None, ssm_state_indices=indices,
        use_qk_l2norm_in_kernel=True,
    )
    returned_out, returned_state = packed(
        mixed_qkv=mixed_qkv, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
        scale=K**-0.5, initial_state=state_packed, out=out_packed,
        ssm_state_indices=indices, use_qk_l2norm_in_kernel=True,
    )
    test_backend.device_fn.synchronize()
    valid = indices > 0
    _assert_close("output", out_packed[valid], out_ref[valid])
    _assert_close("state", state_packed, final_ref, dtype)
    # Check the packed output contract separately on padding rows.
    assert torch.count_nonzero(out_packed[~valid]).item() == 0
    touched = torch.zeros(batch + 1, device=device, dtype=torch.bool)
    touched[indices[valid].long()] = True
    assert torch.equal(state_packed[~touched], state0[~touched]), "unused state slots changed"
    assert returned_out.data_ptr() == out_packed.data_ptr()
    assert returned_state.data_ptr() == state_packed.data_ptr()


@torch.inference_mode()
def test_packed_decode_keeps_beta_in_fp32():
    if not test_backend.is_available() or runtime.device.vendor_name != "thead":
        pytest.skip("T-Head packed decode keeps sigmoid beta in FP32")
    from flag_attn.runtime.backend._thead.FLA.gated_delta_rule.fused_recurrent_packed_decode import (
        fused_recurrent_gated_delta_rule_packed_decode as packed,
    )
    device = test_backend.device
    dtype = torch.bfloat16
    mixed_qkv = torch.ones(1, 3, device=device, dtype=dtype)
    a = torch.zeros(1, 1, device=device, dtype=dtype)
    b = torch.full((1, 1), 0.5, device=device, dtype=dtype)
    params = torch.zeros(1, device=device, dtype=dtype)
    indices = torch.ones(1, device=device, dtype=torch.int32)
    state = torch.zeros(2, 1, 1, 1, device=device, dtype=torch.float32)
    out = torch.full((1, 1, 1, 1), float("nan"), device=device, dtype=dtype)
    packed(
        mixed_qkv=mixed_qkv, a=a, b=b, A_log=params, dt_bias=params,
        scale=1.0, initial_state=state, out=out, ssm_state_indices=indices,
    )
    # With k=v=1, zero state and no normalization, state equals sigmoid(b.fp32).
    torch.testing.assert_close(
        state[1, 0, 0, 0], torch.sigmoid(b.float()).squeeze(), atol=1e-6, rtol=1e-6,
    )
    assert torch.count_nonzero(state[0]).item() == 0


# Exact GDN configurations from PLA run_correctness(), including its repeats.
@pytest.mark.skipif(not test_backend.is_available(), reason="requires an accelerator")
class TestPackedGatedDeltaRule:
    @pytest.mark.parametrize("dtype,dims", [
        (torch.bfloat16, (1, 2, 128, 128)),
        (torch.float16, (2, 6, 60, 80)),
    ])
    @torch.inference_mode()
    def test_packed_reference(self, dtype, dims):
        c = make_packed_case(n=3, h=dims[0], hv=dims[1], kdim=dims[2], vdim=dims[3], dtype=dtype, seed=0)
        expected = reference_packed(c, beta=_expected_public_beta(c["b"]))
        state0 = c["initial_state"].clone()
        previous = None
        for _ in range(3):
            c["initial_state"].copy_(state0)
            c["out"].fill_(float("nan"))
            result = flag_attn.fused_recurrent_gated_delta_rule_packed_decode(**c)
            assert result[0] is c["out"] and result[1] is c["initial_state"]
            check_close(*result, *expected)
            if previous is not None:
                assert torch.equal(result[0], previous[0]) and torch.equal(result[1], previous[1])
            previous = [x.clone() for x in result]

    @torch.inference_mode()
    def test_strided_gate_views_match_contiguous(self):
        # vLLM decode can split b and a from a single projection buffer.
        case = make_packed_case(n=9)
        b, a = torch.cat((case["b"], case["a"]), dim=-1).chunk(2, dim=-1)
        contiguous = dict(case, a=a.contiguous(), b=b.contiguous(),
                          initial_state=case["initial_state"].clone(), out=torch.empty_like(case["out"]))
        expected = flag_attn.fused_recurrent_gated_delta_rule_packed_decode(**contiguous)
        actual = flag_attn.fused_recurrent_gated_delta_rule_packed_decode(**dict(case, a=a, b=b))
        for result, reference_value in zip(actual, expected):
            torch.testing.assert_close(result, reference_value, rtol=0, atol=0)

    @torch.inference_mode()
    def test_packed_beta_precision_in_fp32_cache(self):
        dtype = torch.bfloat16
        c = make_packed_case(n=1, h=1, hv=1, kdim=1, vdim=1, dtype=dtype)
        c["mixed_qkv"].fill_(1)
        c["initial_state"].zero_()
        c["b"].fill_(0.1)
        c["scale"] = 1.0
        c["use_qk_l2norm_in_kernel"] = False
        expected = _expected_public_beta(c["b"])
        _, state = flag_attn.fused_recurrent_gated_delta_rule_packed_decode(**c)
        slot = c["ssm_state_indices"].long()
        torch.testing.assert_close(state[slot, 0, 0, 0], expected[:, 0], rtol=2e-4, atol=2e-5)
        untouched = state.clone()
        untouched[slot] = 0
        assert torch.count_nonzero(untouched) == 0

    @torch.inference_mode()
    def test_public_exports_and_untouched_padding(self):
        assert callable(flag_attn.chunk_gated_delta_rule_fwd)
        assert callable(flag_attn.fused_recurrent_gated_delta_rule_fwd)
        c = make_packed_case(n=3)
        c["ssm_state_indices"][0] = 0
        c["ssm_state_indices"][2] = -1
        original = c["initial_state"].clone()
        c["out"].fill_(float("nan"))
        out, _ = flag_attn.fused_recurrent_gated_delta_rule_packed_decode(**c)
        padded = c["ssm_state_indices"] <= 0
        assert torch.count_nonzero(out[padded]).item() == 0
        untouched = torch.ones(original.shape[0], dtype=torch.bool, device=test_backend.device)
        untouched[c["ssm_state_indices"][1].long()] = False
        assert torch.equal(c["initial_state"][untouched], original[untouched])
