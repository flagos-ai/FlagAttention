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

"""Correctness tests for MesaNet (`chunk_mesa_net` and `mesa_net_decoding_one_step`)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import flag_attn
from flag_attn.FLA.mesa_net.naive import naive_mesa_net_decoding_one_step, naive_mesa_net_exact
from flag_attn.testing import backend as test_backend

pytestmark = [
    pytest.mark.chunk_mesa_net,
    pytest.mark.skipif(
        not test_backend.supports_operator("chunk_mesa_net"),
        reason=test_backend.skip_reason("chunk_mesa_net"),
    ),
]


def _assert_close(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    ratio_limit: float = 0.008,
    atol: float = 1e-4,
) -> None:
    assert actual.shape == expected.shape, f"{name}: shape mismatch {actual.shape} vs {expected.shape}"
    actual_f = actual.float()
    expected_f = expected.float()
    assert torch.isfinite(actual_f).all(), f"{name}: non-finite values in actual"
    assert torch.isfinite(expected_f).all(), f"{name}: non-finite values in expected"
    diff = (actual_f - expected_f).abs()
    max_abs = diff.max().item()
    rel_l2 = diff.square().mean().sqrt().item() / (expected_f.square().mean().sqrt().item() + 1e-8)
    assert max_abs <= atol or rel_l2 <= ratio_limit, (
        f"{name} mismatch: max_abs={max_abs:.6f}, rel_l2={rel_l2:.6f} "
        f"(limits: atol={atol}, rel_l2={ratio_limit})"
    )


def _make_chunk_inputs(
    B: int,
    T: int,
    H: int,
    D: int,
    gate_range: tuple[float, float],
    dtype: torch.dtype,
    *,
    num_seqs: int | None = None,
    use_init: bool = True,
    l2norm_inputs: bool = False,
    requires_grad: bool = True,
    seed: int = 42,
):
    device = test_backend.device
    torch.manual_seed(seed)
    if l2norm_inputs:
        q = torch.randn(B, T, H, D, device=device, dtype=dtype) / 10
        k = torch.randn(B, T, H, D, device=device, dtype=dtype) / 10
    else:
        q = torch.rand(B, T, H, D, device=device, dtype=dtype) / 10
        k = F.normalize(torch.rand(B, T, H, D, device=device, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.rand(B, T, H, D, device=device, dtype=dtype) / 10
    beta = torch.rand(B, T, H, device=device, dtype=torch.float32).sigmoid()
    lower_gate, upper_gate = gate_range
    g = torch.empty(B, T, H, device=device, dtype=torch.float32).uniform_(lower_gate, upper_gate).log()
    lamb = torch.rand(H, D, device=device, dtype=torch.float32).sigmoid() * 0.75 + 0.25

    N = B if num_seqs is None else num_seqs
    h_kk_init = h_kv_init = None
    if use_init:
        k_init_rand = F.normalize(torch.rand(N, H, D, device=device, dtype=torch.float32), dim=-1, p=2)
        h_kk_init = (k_init_rand.unsqueeze(-1) * k_init_rand.unsqueeze(-2)).detach().clone()
        h_kv_init = torch.rand(N, H, D, D, device=device, dtype=torch.float32) / 10

    if requires_grad:
        q = q.detach().requires_grad_(True)
        k = k.detach().requires_grad_(True)
        v = v.detach().requires_grad_(True)
        g = g.detach().requires_grad_(True)
        beta = beta.detach().requires_grad_(True)
        lamb = lamb.detach().requires_grad_(True)
        if h_kk_init is not None:
            h_kk_init = h_kk_init.detach().requires_grad_(True)
            h_kv_init = h_kv_init.detach().requires_grad_(True)

    return q, k, v, g, beta, lamb, h_kk_init, h_kv_init


def _tol(base: float, dtype: torch.dtype) -> float:
    return base * 1.5 if dtype == torch.bfloat16 else base


@pytest.mark.parametrize(
    "B,T,H,D,gate_range,grad_scale,dtype",
    [
        pytest.param(1, 63, 1, 64, (0.8, 0.99), 1.0, torch.float16, id="B1-T63-H1-D64-g0.8_0.99-s1-fp16"),
        pytest.param(2, 500, 4, 60, (0.8, 0.99), 1.0, torch.float16, id="B2-T500-H4-D60-g0.8_0.99-s1-fp16"),
        pytest.param(2, 256, 4, 128, (0.8, 0.99), 1.0, torch.float16, id="B2-T256-H4-D128-g0.8_0.99-s1-fp16"),
        pytest.param(2, 256, 4, 128, (0.01, 0.1), 1.0, torch.float16, id="B2-T256-H4-D128-g0.01_0.1-s1-fp16"),
        pytest.param(2, 256, 4, 128, (1.0, 1.0), 1.0, torch.float16, id="B2-T256-H4-D128-g1_1-s1-fp16"),
        pytest.param(2, 256, 4, 128, (0.8, 0.99), 2**-10, torch.float16, id="B2-T256-H4-D128-g0.8_0.99-s2m10-fp16"),
        pytest.param(1, 63, 1, 64, (0.8, 0.99), 1.0, torch.bfloat16, id="B1-T63-H1-D64-g0.8_0.99-s1-bf16"),
        pytest.param(2, 500, 4, 60, (0.8, 0.99), 2**-20, torch.bfloat16, id="B2-T500-H4-D60-g0.8_0.99-s2m20-bf16"),
        pytest.param(2, 256, 4, 128, (0.8, 0.99), 1.0, torch.bfloat16, id="B2-T256-H4-D128-g0.8_0.99-s1-bf16"),
        pytest.param(2, 256, 4, 128, (0.01, 0.1), 2**-20, torch.bfloat16, id="B2-T256-H4-D128-g0.01_0.1-s2m20-bf16"),
        pytest.param(2, 256, 4, 128, (1.0, 1.0), 1.0, torch.bfloat16, id="B2-T256-H4-D128-g1_1-s1-bf16"),
        pytest.param(1, 63, 1, 64, (0.8, 0.99), 1.0, torch.float32, id="B1-T63-H1-D64-g0.8_0.99-s1-fp32"),
        pytest.param(2, 256, 4, 128, (0.8, 0.99), 2**-20, torch.float32, id="B2-T256-H4-D128-g0.8_0.99-s2m20-fp32"),
    ],
)
def test_chunk_mesa_net_fwd_bwd(
    B: int,
    T: int,
    H: int,
    D: int,
    gate_range: tuple[float, float],
    grad_scale: float,
    dtype: torch.dtype,
):
    q, k, v, g, beta, lamb, h_kk_init, h_kv_init = _make_chunk_inputs(
        B, T, H, D, gate_range, dtype, use_init=True, requires_grad=True
    )
    do = torch.rand_like(v) * grad_scale
    d_h_kk_final = torch.rand_like(h_kk_init) * grad_scale
    d_h_kv_final = torch.rand_like(h_kv_init) * grad_scale

    tri, tri_kk_final, tri_kv_final = flag_attn.chunk_mesa_net(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        lamb=lamb,
        h_kk_init=h_kk_init,
        h_kv_init=h_kv_init,
        output_final_state=True,
        max_CG_iteration=D,
    )
    ((tri * do).sum() + (tri_kk_final * d_h_kk_final).sum() + (tri_kv_final * d_h_kv_final).sum()).backward()
    tri_grads = (q.grad, k.grad, v.grad, g.grad, beta.grad, lamb.grad, h_kk_init.grad, h_kv_init.grad)
    for t in (q, k, v, g, beta, lamb, h_kk_init, h_kv_init):
        t.grad = None

    ref, ref_kk_final, ref_kv_final = naive_mesa_net_exact(
        q=q,
        k=k,
        v=v,
        g=g,
        lamb=lamb,
        beta=beta,
        h_kk_init=h_kk_init,
        h_kv_init=h_kv_init,
    )
    ((ref * do).sum() + (ref_kk_final * d_h_kk_final).sum() + (ref_kv_final * d_h_kv_final).sum()).backward()
    ref_grads = (q.grad, k.grad, v.grad, g.grad, beta.grad, lamb.grad, h_kk_init.grad, h_kv_init.grad)

    _assert_close("o", tri, ref, ratio_limit=_tol(0.008, dtype))
    _assert_close("h_kk_final", tri_kk_final, ref_kk_final, ratio_limit=0.008)
    _assert_close("h_kv_final", tri_kv_final, ref_kv_final, ratio_limit=_tol(0.008, dtype))

    names = ("dq", "dk", "dv", "dg", "dbeta", "dlamb", "dh_kk_init", "dh_kv_init")
    for name, tri_g, ref_g in zip(names, tri_grads, ref_grads):
        assert tri_g is not None and ref_g is not None, f"{name}: missing gradient"
        base_lim = 0.015 if name == "dlamb" else 0.008
        _assert_close(name, tri_g.float() / grad_scale, ref_g.float() / grad_scale, ratio_limit=_tol(base_lim, dtype))


@pytest.mark.parametrize(
    "dtype,use_initial_state,grad_scale",
    [
        pytest.param(torch.bfloat16, False, 1.0, id="bf16-no-init-unit"),
        pytest.param(torch.bfloat16, False, 2**-20, id="bf16-no-init-small"),
        pytest.param(torch.float16, True, 1.0, id="fp16-init-unit"),
        pytest.param(torch.float16, True, 2**-10, id="fp16-init-small"),
        pytest.param(torch.float32, True, 1.0, id="fp32-init-unit"),
        pytest.param(torch.float32, True, 2**-20, id="fp32-init-small"),
    ],
)
def test_chunk_mesa_net_l2norm_in_kernel(dtype: torch.dtype, use_initial_state: bool, grad_scale: float):
    B, T, H, D = 1, 67, 1, 64
    q, k, v, g, beta, lamb, h_kk_init, h_kv_init = _make_chunk_inputs(
        B,
        T,
        H,
        D,
        (0.8, 0.99),
        dtype,
        use_init=use_initial_state,
        l2norm_inputs=True,
        requires_grad=True,
    )
    inputs = (q, k, v, g, beta, lamb) + ((h_kk_init, h_kv_init) if use_initial_state else ())
    do = torch.rand_like(v) * grad_scale

    tri, _, _ = flag_attn.chunk_mesa_net(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        lamb=lamb,
        h_kk_init=h_kk_init,
        h_kv_init=h_kv_init,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
    )
    (tri * do).sum().backward()
    tri_grads = tuple(t.grad for t in inputs)
    for t in inputs:
        t.grad = None

    q_ref = q.float() * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + 1e-6)
    k_ref = k.float() * torch.rsqrt(k.float().square().sum(-1, keepdim=True) + 1e-6)
    ref, _, _ = naive_mesa_net_exact(
        q=q_ref,
        k=k_ref,
        v=v,
        g=g,
        lamb=lamb,
        beta=beta,
        h_kk_init=h_kk_init,
        h_kv_init=h_kv_init,
    )
    (ref * do).sum().backward()
    ref_grads = tuple(t.grad for t in inputs)

    _assert_close("o", tri, ref, ratio_limit=_tol(0.008, dtype))
    names = ("dq", "dk", "dv", "dg", "dbeta", "dlamb", "dh_kk_init", "dh_kv_init")
    for name, tri_g, ref_g in zip(names, tri_grads, ref_grads):
        assert tri_g is not None and ref_g is not None, f"{name}: missing gradient"
        base_lim = 0.015 if name == "dlamb" else 0.008
        _assert_close(name, tri_g.float() / grad_scale, ref_g.float() / grad_scale, ratio_limit=_tol(base_lim, dtype))


@pytest.mark.parametrize("inference_only", [True, False], ids=["inference", "training"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_chunk_mesa_net_without_final_state(inference_only: bool, dtype: torch.dtype):
    B, T, H, D = 1, 15, 2, 64
    q, k, v, g, beta, lamb, _, _ = _make_chunk_inputs(
        B, T, H, D, (0.8, 0.99), dtype, use_init=False, requires_grad=not inference_only
    )
    ctx = torch.inference_mode() if inference_only else torch.enable_grad()
    with ctx:
        o, h_kk_final, h_kv_final = flag_attn.chunk_mesa_net(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            lamb=lamb,
            output_final_state=False,
        )
    ref, _, _ = naive_mesa_net_exact(q=q, k=k, v=v, g=g, lamb=lamb, beta=beta)
    assert h_kk_final is None
    assert h_kv_final is None
    _assert_close("o", o, ref, ratio_limit=_tol(0.008, dtype))
    if not inference_only:
        o.sum().backward()
        assert q.grad is not None and torch.isfinite(q.grad).all()


@pytest.mark.parametrize(
    "H,D,gate_range,cu_seqlens,dtype",
    [
        pytest.param(3, 50, (0.8, 0.99), [0, 15], torch.float16, id="H3-D50-L15-fp16"),
        pytest.param(4, 64, (0.8, 0.99), [0, 14, 121, 421, 500], torch.float16, id="H4-D64-var4-fp16"),
        pytest.param(4, 64, (0.01, 0.1), [0, 67, 197, 242], torch.bfloat16, id="H4-D64-var3-bf16"),
        pytest.param(4, 100, (1.0, 1.0), [0, 15, 100, 300], torch.float16, id="H4-D100-var3-fp16"),
        pytest.param(2, 128, (0.8, 0.99), [0, 67, 197, 242], torch.bfloat16, id="H2-D128-var3-bf16"),
        pytest.param(2, 64, (0.8, 0.99), [0, 14, 121, 180], torch.float32, id="H2-D64-var3-fp32"),
    ],
)
def test_chunk_mesa_net_varlen(
    H: int,
    D: int,
    gate_range: tuple[float, float],
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    device = test_backend.device
    cu_t = torch.tensor(cu_seqlens, dtype=torch.long, device=device)
    T = int(cu_t[-1].item())
    N = len(cu_seqlens) - 1
    q, k, v, g, beta, lamb, h_kk_init, h_kv_init = _make_chunk_inputs(
        1, T, H, D, gate_range, dtype, num_seqs=N, use_init=True, requires_grad=True
    )
    do = torch.rand_like(v) / 10
    d_h_kk_final = torch.rand_like(h_kk_init)
    d_h_kv_final = torch.rand_like(h_kv_init)

    tri, tri_h_kk_final, tri_h_kv_final = flag_attn.chunk_mesa_net(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        lamb=lamb,
        h_kk_init=h_kk_init,
        h_kv_init=h_kv_init,
        output_final_state=True,
        max_CG_iteration=D,
        cu_seqlens=cu_t,
    )
    ((tri * do).sum() + (tri_h_kk_final * d_h_kk_final).sum() + (tri_h_kv_final * d_h_kv_final).sum()).backward()
    tri_grads = (q.grad, k.grad, v.grad, g.grad, beta.grad, lamb.grad, h_kk_init.grad, h_kv_init.grad)
    for t in (q, k, v, g, beta, lamb, h_kk_init, h_kv_init):
        t.grad = None

    ref_o, ref_h_kk_t, ref_h_kv_t = [], [], []
    for i in range(N):
        sl = slice(cu_seqlens[i], cu_seqlens[i + 1])
        r_o, r_kk, r_kv = naive_mesa_net_exact(
            q=q[:, sl],
            k=k[:, sl],
            v=v[:, sl],
            g=g[:, sl],
            lamb=lamb,
            beta=beta[:, sl],
            h_kk_init=h_kk_init[i],
            h_kv_init=h_kv_init[i],
        )
        ref_o.append(r_o)
        ref_h_kk_t.append(r_kk)
        ref_h_kv_t.append(r_kv)
    ref = torch.cat(ref_o, dim=1)
    ref_kk = torch.cat(ref_h_kk_t, dim=0)
    ref_kv = torch.cat(ref_h_kv_t, dim=0)
    ((ref * do).sum() + (ref_kk * d_h_kk_final).sum() + (ref_kv * d_h_kv_final).sum()).backward()
    ref_grads = (q.grad, k.grad, v.grad, g.grad, beta.grad, lamb.grad, h_kk_init.grad, h_kv_init.grad)

    _assert_close("o", tri, ref, ratio_limit=_tol(0.008, dtype))
    _assert_close("h_kk_final", tri_h_kk_final, ref_kk, ratio_limit=0.008)
    _assert_close("h_kv_final", tri_h_kv_final, ref_kv, ratio_limit=_tol(0.008, dtype))
    names = ("dq", "dk", "dv", "dg", "dbeta", "dlamb", "dh_kk_init", "dh_kv_init")
    for name, tri_g, ref_g in zip(names, tri_grads, ref_grads):
        base_lim = 0.015 if name in ("dg", "dbeta", "dlamb") else 0.008
        _assert_close(name, tri_g, ref_g, ratio_limit=_tol(base_lim, dtype))


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_chunk_mesa_net_state_continuation(D: int, dtype: torch.dtype):
    B, T, H = 2, 192, 4
    mid = 96
    q, k, v, g, beta, lamb, h_kk_init, h_kv_init = _make_chunk_inputs(
        B, T, H, D, (0.85, 0.99), dtype, use_init=True, requires_grad=False
    )

    full_o, full_kk, full_kv = flag_attn.chunk_mesa_net(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        lamb=lamb,
        h_kk_init=h_kk_init,
        h_kv_init=h_kv_init,
        output_final_state=True,
        max_CG_iteration=D,
    )
    pre_o, pre_kk, pre_kv = flag_attn.chunk_mesa_net(
        q=q[:, :mid],
        k=k[:, :mid],
        v=v[:, :mid],
        g=g[:, :mid],
        beta=beta[:, :mid],
        lamb=lamb,
        h_kk_init=h_kk_init,
        h_kv_init=h_kv_init,
        output_final_state=True,
        max_CG_iteration=D,
    )
    suf_o, suf_kk, suf_kv = flag_attn.chunk_mesa_net(
        q=q[:, mid:],
        k=k[:, mid:],
        v=v[:, mid:],
        g=g[:, mid:],
        beta=beta[:, mid:],
        lamb=lamb,
        h_kk_init=pre_kk,
        h_kv_init=pre_kv,
        output_final_state=True,
        max_CG_iteration=D,
    )

    lim = _tol(0.008, dtype)
    _assert_close("prefix_o", pre_o, full_o[:, :mid], ratio_limit=lim)
    _assert_close("suffix_o", suf_o, full_o[:, mid:], ratio_limit=lim * 1.5)
    _assert_close("final_h_kk", suf_kk, full_kk, ratio_limit=0.005)
    _assert_close("final_h_kv", suf_kv, full_kv, ratio_limit=lim)


@pytest.mark.parametrize(
    "B,H,K,V,gate_range,max_CG_step,dtype",
    [
        pytest.param(1, 3, 50, 50, (0.95, 0.99), 1, torch.float16, id="B1-H3-D50-CG1-fp16"),
        pytest.param(2, 4, 60, 60, (0.95, 0.99), 5, torch.float16, id="B2-H4-D60-CG5-fp16"),
        pytest.param(2, 8, 64, 128, (0.95, 0.99), 15, torch.bfloat16, id="B2-H8-K64_V128-CG15-bf16"),
        pytest.param(2, 8, 128, 128, (0.95, 0.99), 1, torch.bfloat16, id="B2-H8-D128-CG1-bf16"),
        pytest.param(2, 8, 128, 128, (0.95, 0.99), 5, torch.float16, id="B2-H8-D128-CG5-fp16"),
        pytest.param(2, 8, 128, 128, (0.95, 0.99), 30, torch.bfloat16, id="B2-H8-D128-CG30-bf16"),
        pytest.param(2, 4, 64, 64, (0.95, 0.99), 30, torch.float32, id="B2-H4-D64-CG30-fp32"),
    ],
)
@torch.inference_mode()
def test_mesa_net_decoding_one_step(
    B: int,
    H: int,
    K: int,
    V: int,
    gate_range: tuple[float, float],
    max_CG_step: int,
    dtype: torch.dtype,
):
    device = test_backend.device
    torch.manual_seed(42)
    q = torch.rand((B, H, K), device=device, dtype=dtype)
    k = F.normalize(torch.randn(B, H, K, device=device, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.rand((B, H, V), device=device, dtype=dtype)
    lower_gate, upper_gate = gate_range
    g = torch.empty(B, H, device=device, dtype=torch.float32).uniform_(lower_gate, upper_gate).log()
    lamb = torch.rand(H, K, device=device, dtype=torch.float32).sigmoid() * 0.75 + 0.25
    beta = torch.rand(B, H, device=device, dtype=torch.float32).sigmoid()

    a = torch.randn(B, H, K, K, device=device, dtype=torch.float32) / math.sqrt(K)
    prev_h_kk = torch.matmul(a, a.transpose(-1, -2))
    prev_h_kv = torch.rand(B, H, K, V, device=device, dtype=torch.float32)

    o, curr_h_kk, curr_h_kv = flag_attn.mesa_net_decoding_one_step(
        q=q,
        k=k,
        v=v,
        g=g,
        lamb=lamb,
        beta=beta,
        prev_h_kk=prev_h_kk,
        prev_h_kv=prev_h_kv,
        max_CG_iteration=max_CG_step,
    )
    o_ref, curr_h_kk_ref, curr_h_kv_ref = naive_mesa_net_decoding_one_step(
        q=q,
        k=k,
        v=v,
        g=g,
        lamb=lamb,
        beta=beta,
        prev_h_kk=prev_h_kk,
        prev_h_kv=prev_h_kv,
        max_CG_iteration=max_CG_step,
    )

    lim = _tol(0.005, dtype)
    _assert_close("o", o, o_ref, ratio_limit=lim)
    _assert_close("curr_h_kk", curr_h_kk, curr_h_kk_ref, ratio_limit=lim)
    _assert_close("curr_h_kv", curr_h_kv, curr_h_kv_ref, ratio_limit=lim)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_mesa_net_matches_fla_baseline(dtype: torch.dtype):
    if not test_backend.is_nvidia():
        pytest.skip("Upstream fla.ops.mesa_net comparison runs only on NVIDIA")
    try:
        from fla.ops.mesa_net import chunk_mesa_net as fla_chunk_mesa_net
        from fla.ops.mesa_net import mesa_net_decoding_one_step as fla_decoding_one_step
    except (ImportError, OSError):
        pytest.skip("fla.ops.mesa_net is unavailable")

    # Dense prefill + backward comparison (D=128 exercises Hopper TLE and avoids FlagTree Dec-2 BK=64 w=4 bug in fla)
    B, T, H, D = 2, 192, 4, 128
    q, k, v, g, beta, lamb, h_kk_init, h_kv_init = _make_chunk_inputs(
        B, T, H, D, (0.8, 0.99), dtype, use_init=True, requires_grad=True
    )
    do = torch.rand_like(v)
    dh_kk = torch.rand_like(h_kk_init)
    dh_kv = torch.rand_like(h_kv_init)

    tri_o, tri_kk, tri_kv = flag_attn.chunk_mesa_net(
        q=q, k=k, v=v, g=g, beta=beta, lamb=lamb,
        h_kk_init=h_kk_init, h_kv_init=h_kv_init, output_final_state=True, max_CG_iteration=30,
    )
    ((tri_o * do).sum() + (tri_kk * dh_kk).sum() + (tri_kv * dh_kv).sum()).backward()
    tri_grads = (q.grad, k.grad, v.grad, g.grad, beta.grad, lamb.grad, h_kk_init.grad, h_kv_init.grad)
    for t in (q, k, v, g, beta, lamb, h_kk_init, h_kv_init):
        t.grad = None

    ref_o, ref_kk, ref_kv = fla_chunk_mesa_net(
        q=q, k=k, v=v, g=g, beta=beta, lamb=lamb,
        h_kk_init=h_kk_init, h_kv_init=h_kv_init, output_final_state=True, max_CG_iteration=30,
    )
    ((ref_o * do).sum() + (ref_kk * dh_kk).sum() + (ref_kv * dh_kv).sum()).backward()
    ref_grads = (q.grad, k.grad, v.grad, g.grad, beta.grad, lamb.grad, h_kk_init.grad, h_kv_init.grad)

    _assert_close("fla_o", tri_o, ref_o, ratio_limit=_tol(0.005, dtype))
    _assert_close("fla_h_kk", tri_kk, ref_kk, ratio_limit=0.002)
    _assert_close("fla_h_kv", tri_kv, ref_kv, ratio_limit=_tol(0.005, dtype))
    for name, tri_g, ref_g in zip(("dq", "dk", "dv", "dg", "dbeta", "dlamb", "dh0_kk", "dh0_kv"), tri_grads, ref_grads):
        _assert_close(f"fla_{name}", tri_g, ref_g, ratio_limit=_tol(0.008, dtype))

    # Varlen comparison
    cu = torch.tensor([0, 35, 110, 192], dtype=torch.long, device=test_backend.device)
    qv, kv, vv, gv, betav, lambv, hkkv, hkvv = _make_chunk_inputs(
        1, 192, H, D, (0.8, 0.99), dtype, num_seqs=3, use_init=True, requires_grad=False
    )
    with torch.inference_mode():
        to_v, tkk_v, tkv_v = flag_attn.chunk_mesa_net(
            qv, kv, vv, gv, betav, lambv, h_kk_init=hkkv, h_kv_init=hkvv, output_final_state=True, cu_seqlens=cu
        )
        ro_v, rkk_v, rkv_v = fla_chunk_mesa_net(
            qv, kv, vv, gv, betav, lambv, h_kk_init=hkkv, h_kv_init=hkvv, output_final_state=True, cu_seqlens=cu
        )
        _assert_close("fla_varlen_o", to_v, ro_v, ratio_limit=_tol(0.005, dtype))
        _assert_close("fla_varlen_kk", tkk_v, rkk_v, ratio_limit=0.002)
        _assert_close("fla_varlen_kv", tkv_v, rkv_v, ratio_limit=_tol(0.005, dtype))

        # Decode one step comparison
        qd = torch.rand(4, H, D, device=test_backend.device, dtype=dtype)
        kd = F.normalize(torch.randn(4, H, D, device=test_backend.device, dtype=torch.float32), p=2, dim=-1).to(dtype)
        vd = torch.rand(4, H, D, device=test_backend.device, dtype=dtype)
        gd = torch.empty(4, H, device=test_backend.device, dtype=torch.float32).uniform_(0.95, 0.99).log()
        betad = torch.rand(4, H, device=test_backend.device, dtype=torch.float32).sigmoid()
        lambd = torch.rand(H, D, device=test_backend.device, dtype=torch.float32).sigmoid() * 0.75 + 0.25
        a = torch.randn(4, H, D, D, device=test_backend.device, dtype=torch.float32) / math.sqrt(D)
        phkk = torch.matmul(a, a.transpose(-1, -2))
        phkv = torch.rand(4, H, D, D, device=test_backend.device, dtype=torch.float32)

        td_o, td_kk, td_kv = flag_attn.mesa_net_decoding_one_step(qd, kd, vd, gd, lambd, betad, phkk, phkv, 30)
        rd_o, rd_kk, rd_kv = fla_decoding_one_step(qd, kd, vd, gd, lambd, betad, phkk, phkv, 30)
        _assert_close("fla_dec_o", td_o, rd_o, ratio_limit=_tol(0.005, dtype))
        _assert_close("fla_dec_kk", td_kk, rd_kk, ratio_limit=0.002)
        _assert_close("fla_dec_kv", td_kv, rd_kv, ratio_limit=0.002)


def test_mesa_net_input_validation():
    device = test_backend.device
    q = torch.randn(2, 16, 4, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(2, 16, 4, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn(2, 16, 4, 64, device=device, dtype=torch.bfloat16)
    g = torch.randn(2, 16, 4, device=device, dtype=torch.float32)
    beta = torch.sigmoid(torch.randn(2, 16, 4, device=device, dtype=torch.float32))
    lamb = torch.rand(4, 64, device=device, dtype=torch.float32) + 0.25

    with pytest.raises(ValueError, match="max_CG_iteration"):
        flag_attn.chunk_mesa_net(q, k, v, g, beta, lamb, max_CG_iteration=0)

    v_diff = torch.randn(2, 16, 4, 128, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="`v` must have shape"):
        flag_attn.chunk_mesa_net(q, k, v_diff, g, beta, lamb)

    q_big = torch.randn(1, 16, 2, 256, device=device, dtype=torch.bfloat16)
    g_big = torch.randn(1, 16, 2, device=device, dtype=torch.float32)
    beta_big = torch.sigmoid(g_big)
    lamb_big = torch.rand(2, 256, device=device, dtype=torch.float32) + 0.25
    with pytest.raises(ValueError, match="K <= 128"):
        flag_attn.chunk_mesa_net(q_big, q_big, q_big, g_big, beta_big, lamb_big)

    with pytest.raises(ValueError, match="float32"):
        bad_init = torch.zeros(2, 4, 64, 64, device=device, dtype=torch.bfloat16)
        flag_attn.chunk_mesa_net(q, k, v, g, beta, lamb, h_kk_init=bad_init)

    with pytest.raises(ValueError, match="batch size is expected to be 1"):
        cu = torch.tensor([0, 8, 16], device=device, dtype=torch.long)
        flag_attn.chunk_mesa_net(q, k, v, g, beta, lamb, cu_seqlens=cu)

    qd = torch.randn(2, 4, 64, device=device, dtype=torch.bfloat16)
    gd = torch.randn(2, 4, device=device, dtype=torch.float32)
    betad = torch.sigmoid(gd)
    hkk = torch.zeros(2, 4, 64, 64, device=device, dtype=torch.float32)
    hkv = torch.zeros(2, 4, 64, 64, device=device, dtype=torch.float32)
    with pytest.raises(ValueError, match="max_CG_iteration"):
        flag_attn.mesa_net_decoding_one_step(qd, qd, qd, gd, lamb, betad, hkk, hkv, max_CG_iteration=0)

    qd_big = torch.randn(1, 2, 256, device=device, dtype=torch.bfloat16)
    gd_big = torch.randn(1, 2, device=device, dtype=torch.float32)
    hkk_big = torch.zeros(1, 2, 256, 256, device=device, dtype=torch.float32)
    with pytest.raises(ValueError, match="K <= 128"):
        flag_attn.mesa_net_decoding_one_step(qd_big, qd_big, qd_big, gd_big, lamb_big, gd_big, hkk_big, hkk_big)
