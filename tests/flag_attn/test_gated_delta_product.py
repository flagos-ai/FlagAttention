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

"""Correctness tests for Gated DeltaProduct (`chunk_gated_delta_product` & `fused_recurrent_gated_delta_product`)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import flag_attn
from flag_attn.FLA.gated_delta_product.naive import naive_recurrent_gated_delta_product
from flag_attn.testing import backend as test_backend

pytestmark = [
    pytest.mark.chunk_gated_delta_product,
    pytest.mark.skipif(
        not test_backend.supports_operator("chunk_gated_delta_product"),
        reason=test_backend.skip_reason("chunk_gated_delta_product"),
    ),
]


def _make_inputs(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    num_householder: int,
    dtype: torch.dtype,
    *,
    use_g: bool = True,
    use_init: bool = False,
    num_seqs: int | None = None,
    requires_grad: bool = False,
    seed: int = 42,
):
    device = test_backend.device
    torch.manual_seed(seed)
    T_dp = T * num_householder
    q = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1).to(dtype)
    k = F.normalize(torch.randn(B, T_dp, H, K, device=device, dtype=torch.float32), dim=-1).to(dtype)
    v = (torch.randn(B, T_dp, H, V, device=device, dtype=torch.float32) * 0.5).to(dtype)
    g = (
        F.logsigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32) + 1.5).to(dtype)
        if use_g
        else None
    )
    beta = torch.rand(B, T_dp, H, device=device, dtype=torch.float32).sigmoid().to(dtype)
    N = B if num_seqs is None else num_seqs
    h0 = torch.randn(N, H, K, V, device=device, dtype=torch.float32) * 0.1 if use_init else None

    if requires_grad:
        q = q.detach().requires_grad_(True)
        k = k.detach().requires_grad_(True)
        v = v.detach().requires_grad_(True)
        beta = beta.detach().requires_grad_(True)
        if g is not None:
            g = g.detach().requires_grad_(True)
        if h0 is not None:
            h0 = h0.detach().requires_grad_(True)
    return q, k, v, g, beta, h0


def _tol(base: float, dtype: torch.dtype) -> float:
    if dtype == torch.bfloat16:
        return base * 8.0
    if dtype == torch.float16:
        return base * 2.0
    return base


def _assert_close(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    ratio_limit: float = 0.015,
    atol: float = 1e-4,
):
    assert actual.shape == expected.shape, f"{name}: shape mismatch {actual.shape} vs {expected.shape}"
    actual_f = actual.float()
    expected_f = expected.float()
    assert torch.isfinite(actual_f).all(), f"{name}: non-finite values in actual"
    assert torch.isfinite(expected_f).all(), f"{name}: non-finite values in expected"
    diff = (actual_f - expected_f).abs()
    max_abs = diff.max().item()
    rel_l2 = diff.square().mean().sqrt().item() / (expected_f.square().mean().sqrt().item() + 1e-8)
    assert max_abs <= atol or rel_l2 <= ratio_limit, (
        f"{name}: max_abs={max_abs:.6f} (atol={atol}), rel_l2={rel_l2:.6f} (limit={ratio_limit})"
    )


def _clone_grad(t: torch.Tensor | None):
    if t is None:
        return None
    return t.detach().clone().requires_grad_(True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_householder", [1, 2, 3, 4])
@pytest.mark.parametrize("use_g", [True, False])
@pytest.mark.parametrize("B,T,H,K,V", [(2, 37, 2, 64, 64), (1, 130, 2, 64, 64)])
def test_chunk_fwd_matches_naive(B, T, H, K, V, num_householder, use_g, dtype):
    q, k, v, g, beta, h0 = _make_inputs(B, T, H, K, V, num_householder, dtype, use_g=use_g, use_init=True)
    o, ht = flag_attn.chunk_gated_delta_product(
        q, k, v, g, beta, num_householder=num_householder, initial_state=h0, output_final_state=True
    )
    o_ref, ht_ref = naive_recurrent_gated_delta_product(
        q, k, v, g, beta, num_householder=num_householder, initial_state=h0, output_final_state=True
    )
    _assert_close("o", o, o_ref, ratio_limit=_tol(0.005, dtype), atol=_tol(2e-3, dtype))
    _assert_close("ht", ht, ht_ref, ratio_limit=_tol(0.005, dtype), atol=_tol(2e-3, dtype))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("K,V", [(48, 56), (96, 80), (128, 128)])
@pytest.mark.parametrize("num_householder", [2, 3])
def test_chunk_non_pow2_and_large_d(K, V, num_householder, dtype):
    q, k, v, g, beta, h0 = _make_inputs(2, 45, 2, K, V, num_householder, dtype, use_g=True, use_init=True)
    o, ht = flag_attn.chunk_gated_delta_product(
        q, k, v, g, beta, num_householder=num_householder, initial_state=h0, output_final_state=True
    )
    o_ref, ht_ref = naive_recurrent_gated_delta_product(
        q, k, v, g, beta, num_householder=num_householder, initial_state=h0, output_final_state=True
    )
    _assert_close("o", o, o_ref, ratio_limit=_tol(0.006, dtype), atol=_tol(3e-3, dtype))
    _assert_close("ht", ht, ht_ref, ratio_limit=_tol(0.006, dtype), atol=_tol(3e-3, dtype))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_householder", [1, 2, 3])
@pytest.mark.parametrize("use_g", [True, False])
def test_chunk_bwd_matches_naive(num_householder, use_g, dtype):
    B, T, H, K, V = 2, 35, 2, 64, 64
    q, k, v, g, beta, h0 = _make_inputs(
        B, T, H, K, V, num_householder, dtype, use_g=use_g, use_init=True, requires_grad=True, seed=7
    )
    o, ht = flag_attn.chunk_gated_delta_product(
        q, k, v, g, beta, num_householder=num_householder, initial_state=h0, output_final_state=True
    )
    do = torch.randn_like(o)
    dht = torch.randn_like(ht)
    loss = (o.float() * do.float()).sum() + (ht.float() * dht.float()).sum()
    loss.backward()

    q_r, k_r, v_r, g_r, b_r, h0_r = (_clone_grad(t) for t in (q, k, v, g, beta, h0))
    o_r, ht_r = naive_recurrent_gated_delta_product(
        q_r,
        k_r,
        v_r,
        g_r,
        b_r,
        num_householder=num_householder,
        initial_state=h0_r,
        output_final_state=True,
        compute_dtype=torch.float32,
    )
    loss_r = (o_r.float() * do.float()).sum() + (ht_r.float() * dht.float()).sum()
    loss_r.backward()

    _assert_close("o", o, o_r, ratio_limit=_tol(0.006, dtype), atol=_tol(3e-3, dtype))
    _assert_close("ht", ht, ht_r, ratio_limit=_tol(0.006, dtype), atol=_tol(3e-3, dtype))
    _assert_close("dq", q.grad, q_r.grad, ratio_limit=_tol(0.01, dtype), atol=_tol(5e-3, dtype))
    _assert_close("dk", k.grad, k_r.grad, ratio_limit=_tol(0.01, dtype), atol=_tol(5e-3, dtype))
    _assert_close("dv", v.grad, v_r.grad, ratio_limit=_tol(0.01, dtype), atol=_tol(5e-3, dtype))
    _assert_close("db", beta.grad, b_r.grad, ratio_limit=_tol(0.012, dtype), atol=_tol(6e-3, dtype))
    _assert_close("dh0", h0.grad, h0_r.grad, ratio_limit=_tol(0.01, dtype), atol=_tol(5e-3, dtype))
    if use_g:
        _assert_close("dg", g.grad, g_r.grad, ratio_limit=_tol(0.012, dtype), atol=_tol(6e-3, dtype))


@pytest.mark.parametrize("num_householder", [2, 3])
def test_chunk_l2norm_fwd_bwd(num_householder):
    B, T, H, K, V = 2, 24, 2, 64, 64
    dtype = torch.float16
    q, k, v, g, beta, h0 = _make_inputs(
        B, T, H, K, V, num_householder, dtype, use_g=True, use_init=True, requires_grad=True, seed=99
    )
    q_r, k_r, v_r, g_r, b_r, h0_r = (_clone_grad(t) for t in (q, k, v, g, beta, h0))

    o, ht = flag_attn.chunk_gated_delta_product(
        q,
        k,
        v,
        g,
        beta,
        num_householder=num_householder,
        initial_state=h0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    o_r, ht_r = naive_recurrent_gated_delta_product(
        q_r,
        k_r,
        v_r,
        g_r,
        b_r,
        num_householder=num_householder,
        initial_state=h0_r,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        compute_dtype=torch.float32,
    )
    do = torch.randn_like(o)
    dht = torch.randn_like(ht)
    ((o.float() * do.float()).sum() + (ht.float() * dht.float()).sum()).backward()
    ((o_r.float() * do.float()).sum() + (ht_r.float() * dht.float()).sum()).backward()

    _assert_close("o", o, o_r, ratio_limit=0.01, atol=5e-3)
    _assert_close("dq", q.grad, q_r.grad, ratio_limit=0.02, atol=1e-2)
    _assert_close("dk", k.grad, k_r.grad, ratio_limit=0.02, atol=1e-2)
    _assert_close("dv", v.grad, v_r.grad, ratio_limit=0.02, atol=1e-2)
    _assert_close("db", beta.grad, b_r.grad, ratio_limit=0.025, atol=1e-2)
    _assert_close("dg", g.grad, g_r.grad, ratio_limit=0.025, atol=1e-2)


@pytest.mark.parametrize("num_householder", [1, 2, 3])
@pytest.mark.parametrize("use_g", [True, False])
def test_chunk_varlen_fwd_bwd(num_householder, use_g):
    device = test_backend.device
    cu_seqlens = torch.tensor([0, 17, 18, 89], dtype=torch.long, device=device)
    total_T = int(cu_seqlens[-1].item())
    num_seqs = len(cu_seqlens) - 1
    H, K, V = 2, 64, 64
    dtype = torch.float16
    q, k, v, g, beta, h0 = _make_inputs(
        1,
        total_T,
        H,
        K,
        V,
        num_householder,
        dtype,
        use_g=use_g,
        use_init=True,
        num_seqs=num_seqs,
        requires_grad=True,
        seed=17,
    )
    o, ht = flag_attn.chunk_gated_delta_product(
        q,
        k,
        v,
        g,
        beta,
        num_householder=num_householder,
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    do = torch.randn_like(o)
    dht = torch.randn_like(ht)
    ((o.float() * do.float()).sum() + (ht.float() * dht.float()).sum()).backward()

    q_r, k_r, v_r, g_r, b_r, h0_r = (_clone_grad(t) for t in (q, k, v, g, beta, h0))
    o_r, ht_r = naive_recurrent_gated_delta_product(
        q_r,
        k_r,
        v_r,
        g_r,
        b_r,
        num_householder=num_householder,
        initial_state=h0_r,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        compute_dtype=torch.float32,
    )
    ((o_r.float() * do.float()).sum() + (ht_r.float() * dht.float()).sum()).backward()

    _assert_close("o", o, o_r, ratio_limit=0.01, atol=5e-3)
    _assert_close("ht", ht, ht_r, ratio_limit=0.01, atol=5e-3)
    _assert_close("dq", q.grad, q_r.grad, ratio_limit=0.02, atol=1e-2)
    _assert_close("dk", k.grad, k_r.grad, ratio_limit=0.02, atol=1e-2)
    _assert_close("dv", v.grad, v_r.grad, ratio_limit=0.02, atol=1e-2)
    _assert_close("db", beta.grad, b_r.grad, ratio_limit=0.025, atol=1e-2)
    _assert_close("dh0", h0.grad, h0_r.grad, ratio_limit=0.02, atol=1e-2)
    if use_g:
        _assert_close("dg", g.grad, g_r.grad, ratio_limit=0.025, atol=1e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_householder", [1, 2, 3, 4])
@pytest.mark.parametrize("use_g", [True, False])
def test_fused_recurrent_decode_and_multistep(num_householder, use_g, dtype):
    B, T, H, K, V = 4, 1, 4, 64, 64
    q, k, v, g, beta, h0 = _make_inputs(B, T, H, K, V, num_householder, dtype, use_g=use_g, use_init=True)
    o, ht = flag_attn.fused_recurrent_gated_delta_product(
        q, k, v, g, beta, num_householder=num_householder, initial_state=h0, output_final_state=True
    )
    o_r, ht_r = naive_recurrent_gated_delta_product(
        q, k, v, g, beta, num_householder=num_householder, initial_state=h0, output_final_state=True
    )
    _assert_close("o", o, o_r, ratio_limit=_tol(0.005, dtype), atol=_tol(2e-3, dtype))
    _assert_close("ht", ht, ht_r, ratio_limit=_tol(0.005, dtype), atol=_tol(2e-3, dtype))

    # Multi-step inplace state cache update consistency
    h_cache = h0.clone()
    q2, k2, v2, g2, b2, _ = _make_inputs(B, 5, H, K, V, num_householder, dtype, use_g=use_g, seed=101)
    o_chunk, ht_chunk = flag_attn.chunk_gated_delta_product(
        q2, k2, v2, g2, b2, num_householder=num_householder, initial_state=h0, output_final_state=True
    )
    outs = []
    for t in range(5):
        o_t, h_cache = flag_attn.fused_recurrent_gated_delta_product(
            q2[:, t : t + 1],
            k2[:, t * num_householder : (t + 1) * num_householder],
            v2[:, t * num_householder : (t + 1) * num_householder],
            None if g2 is None else g2[:, t : t + 1],
            b2[:, t * num_householder : (t + 1) * num_householder],
            num_householder=num_householder,
            initial_state=h_cache,
            output_final_state=True,
            inplace_final_state=True,
        )
        outs.append(o_t)
    o_dec = torch.cat(outs, dim=1)
    _assert_close("o_dec", o_dec, o_chunk, ratio_limit=_tol(0.006, dtype), atol=_tol(3e-3, dtype))
    _assert_close("ht_dec", h_cache, ht_chunk, ratio_limit=_tol(0.006, dtype), atol=_tol(3e-3, dtype))


def test_chunk_invalid_inputs_rejected():
    q, k, v, g, beta, _ = _make_inputs(2, 16, 2, 64, 64, 2, torch.bfloat16)
    with pytest.raises(ValueError):
        flag_attn.chunk_gated_delta_product(q, k, v, g, beta, num_householder=0)
    with pytest.raises(ValueError):
        flag_attn.chunk_gated_delta_product(q, k[:, :-1], v, g, beta, num_householder=2)
    with pytest.raises(ValueError):
        cu = torch.tensor([0, 8, 16], dtype=torch.long, device=q.device)
        flag_attn.chunk_gated_delta_product(q, k, v, g, beta, num_householder=2, cu_seqlens=cu)


def test_optional_fla_parity():
    try:
        from fla.ops.gated_delta_product import chunk_gated_delta_product as fla_gdp
    except (ImportError, OSError):
        pytest.skip("upstream fla.ops.gated_delta_product not available")
    B, T, H, K, V, n_h = 2, 64, 4, 64, 64, 2
    q, k, v, g, beta, h0 = _make_inputs(B, T, H, K, V, n_h, torch.bfloat16, use_g=True, use_init=True)
    o, ht = flag_attn.chunk_gated_delta_product(
        q, k, v, g, beta, num_householder=n_h, initial_state=h0, output_final_state=True
    )
    o_f, ht_f = fla_gdp(
        q=q, k=k, v=v, g=g, beta=beta, num_householder=n_h, initial_state=h0, output_final_state=True
    )
    _assert_close("o_vs_fla", o, o_f, ratio_limit=0.02, atol=1e-2)
    _assert_close("ht_vs_fla", ht, ht_f, ratio_limit=0.02, atol=1e-2)
