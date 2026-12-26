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

"""Correctness tests for Preconditioned KDA (`chunk_precond_kda` and `fused_recurrent_precond_kda`)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import flag_attn
from flag_attn.FLA.precond_kda.naive import naive_recurrent_precond_kda
from flag_attn.testing import backend as test_backend

pytestmark = [
    pytest.mark.chunk_precond_kda,
    pytest.mark.skipif(
        not test_backend.supports_operator("chunk_precond_kda"),
        reason=test_backend.skip_reason("chunk_precond_kda"),
    ),
]


def _l2norm_ref(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.to(torch.float32)
    return xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)


def _make_inputs(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    dtype: torch.dtype,
    *,
    use_init: bool = False,
    num_seqs: int | None = None,
    use_gate_in_kernel: bool = False,
    lower_bound: float | None = None,
    transpose_state_layout: bool = False,
    requires_grad: bool = False,
    seed: int = 42,
):
    device = test_backend.device
    torch.manual_seed(seed)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = (torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.5).to(dtype)

    if use_gate_in_kernel:
        g = torch.randn(B, T, H, K, device=device, dtype=dtype)
        A_log = torch.randn(H, device=device, dtype=torch.float32) * 0.2
        dt_bias = torch.randn(H * K, device=device, dtype=torch.float32) * 0.2
    else:
        g = F.logsigmoid(torch.randn(B, T, H, K, device=device, dtype=torch.float32) + 2.0).to(dtype)
        A_log = None
        dt_bias = None

    g_atk = F.logsigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32) + 2.0).to(dtype)
    beta_atk = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32)).to(dtype)
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32)).to(dtype)
    log_atk_scale = torch.full((H,), -0.2, device=device, dtype=torch.float32)

    n = num_seqs if num_seqs is not None else B
    if use_init:
        h0_shape = (n, H, V, K) if transpose_state_layout else (n, H, K, V)
        h0 = torch.randn(*h0_shape, device=device, dtype=torch.float32) * 0.1
        a0 = torch.rand(n, H, K, device=device, dtype=torch.float32) * 0.5 + 0.05
    else:
        h0 = None
        a0 = None

    if requires_grad:
        for t in (q, k, v, g, g_atk, beta_atk, beta, log_atk_scale):
            t.requires_grad_(True)
        if A_log is not None:
            A_log.requires_grad_(True)
        if dt_bias is not None:
            dt_bias.requires_grad_(True)
        if h0 is not None:
            h0.requires_grad_(True)
        if a0 is not None:
            a0.requires_grad_(True)

    return q, k, v, g, g_atk, beta_atk, beta, h0, a0, log_atk_scale, A_log, dt_bias


def _compute_ref_gate(
    g: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    lower_bound: float | None,
) -> torch.Tensor:
    gf = g.to(torch.float32)
    if A_log is None:
        return gf
    H, K = g.shape[2], g.shape[3]
    A = A_log.to(torch.float32).exp().view(1, 1, H, 1)
    if dt_bias is not None:
        gf = gf + dt_bias.to(torch.float32).view(1, 1, H, K)
    if lower_bound is not None:
        return lower_bound * torch.sigmoid(A * gf)
    return -A * F.softplus(gf)


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype, name: str):
    if dtype == torch.bfloat16:
        atol, rtol = 3e-2, 3e-2
    elif dtype == torch.float16:
        atol, rtol = 1.5e-2, 1.5e-2
    else:
        atol, rtol = 2e-3, 2e-3
    torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=rtol, msg=f"{name} mismatch")


def _load_fla_op(symbol: str):
    if not test_backend.is_nvidia():
        return None
    try:
        from fla.ops import precond_kda as fla_pk

        return getattr(fla_pk, symbol, None)
    except (ImportError, OSError):
        return None


@pytest.mark.parametrize("B,T,H,K,V", [(2, 64, 2, 64, 64), (1, 130, 3, 48, 64), (2, 128, 2, 128, 128)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_chunk_precond_kda_fwd_vs_naive(B, T, H, K, V, dtype):
    q, k, v, g, g_atk, beta_atk, beta, h0, a0, log_atk_scale, _, _ = _make_inputs(
        B, T, H, K, V, dtype, use_init=True
    )
    o, ht, at = flag_attn.chunk_precond_kda(
        q,
        k,
        v,
        g,
        g_atk,
        beta_atk,
        beta,
        initial_state=h0,
        initial_A_state=a0,
        output_final_state=True,
        log_atk_scale=log_atk_scale,
    )
    o_ref, ht_ref, at_ref = naive_recurrent_precond_kda(
        _l2norm_ref(q),
        _l2norm_ref(k),
        v,
        g,
        g_atk,
        beta_atk,
        beta,
        initial_state=h0,
        initial_A_state=a0,
        output_final_state=True,
        log_atk_scale=log_atk_scale,
    )
    _assert_close(o, o_ref, dtype, "o")
    _assert_close(ht, ht_ref, dtype, "ht")
    _assert_close(at, at_ref, dtype, "at")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("disable_recompute", [False, True])
def test_chunk_precond_kda_bwd_vs_naive(dtype, disable_recompute):
    B, T, H, K, V = 2, 70, 2, 64, 64
    q, k, v, g, g_atk, beta_atk, beta, h0, a0, log_atk_scale, _, _ = _make_inputs(
        B, T, H, K, V, dtype, use_init=True, requires_grad=True, seed=7
    )
    o, ht, at = flag_attn.chunk_precond_kda(
        q,
        k,
        v,
        g,
        g_atk,
        beta_atk,
        beta,
        initial_state=h0,
        initial_A_state=a0,
        output_final_state=True,
        log_atk_scale=log_atk_scale,
        disable_recompute=disable_recompute,
    )
    torch.manual_seed(123)
    do = torch.randn_like(o)
    dht = torch.randn_like(ht)
    dat = torch.randn_like(at)
    loss = (o * do).sum() + (ht * dht).sum() + (at * dat).sum()
    loss.backward()

    q_ref = q.detach().clone().float().requires_grad_(True)
    k_ref = k.detach().clone().float().requires_grad_(True)
    v_ref = v.detach().clone().float().requires_grad_(True)
    g_ref = g.detach().clone().float().requires_grad_(True)
    g_atk_ref = g_atk.detach().clone().float().requires_grad_(True)
    beta_atk_ref = beta_atk.detach().clone().float().requires_grad_(True)
    beta_ref = beta.detach().clone().float().requires_grad_(True)
    h0_ref = h0.detach().clone().float().requires_grad_(True)
    a0_ref = a0.detach().clone().float().requires_grad_(True)
    ls_ref = log_atk_scale.detach().clone().float().requires_grad_(True)

    o_ref, ht_ref, at_ref = naive_recurrent_precond_kda(
        _l2norm_ref(q_ref),
        _l2norm_ref(k_ref),
        v_ref,
        g_ref,
        g_atk_ref,
        beta_atk_ref,
        beta_ref,
        initial_state=h0_ref,
        initial_A_state=a0_ref,
        output_final_state=True,
        log_atk_scale=ls_ref,
    )
    loss_ref = (o_ref * do.float()).sum() + (ht_ref * dht.float()).sum() + (at_ref * dat.float()).sum()
    loss_ref.backward()

    tol = 6e-2 if dtype == torch.bfloat16 else 3e-2
    for name, actual, expected in (
        ("dq", q.grad, q_ref.grad),
        ("dk", k.grad, k_ref.grad),
        ("dv", v.grad, v_ref.grad),
        ("dg", g.grad, g_ref.grad),
        ("dg_atk", g_atk.grad, g_atk_ref.grad),
        ("dbeta_atk", beta_atk.grad, beta_atk_ref.grad),
        ("dbeta", beta.grad, beta_ref.grad),
        ("dh0", h0.grad, h0_ref.grad),
        ("da0", a0.grad, a0_ref.grad),
        ("d_log_atk_scale", log_atk_scale.grad, ls_ref.grad),
    ):
        torch.testing.assert_close(actual.float(), expected.float(), atol=tol, rtol=tol, msg=f"{name} mismatch")


def test_chunk_precond_kda_varlen():
    H, K, V = 2, 64, 64
    dtype = torch.bfloat16
    seqlens = [37, 64, 71]
    cu_seqlens = torch.tensor([0, 37, 101, 172], device=test_backend.device, dtype=torch.long)
    total_T = sum(seqlens)
    q, k, v, g, g_atk, beta_atk, beta, h0, a0, log_atk_scale, _, _ = _make_inputs(
        1, total_T, H, K, V, dtype, use_init=True, num_seqs=len(seqlens), seed=99
    )
    o, ht, at = flag_attn.chunk_precond_kda(
        q,
        k,
        v,
        g,
        g_atk,
        beta_atk,
        beta,
        initial_state=h0,
        initial_A_state=a0,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        log_atk_scale=log_atk_scale,
    )
    for i in range(len(seqlens)):
        bos, eos = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
        o_ref, ht_ref, at_ref = naive_recurrent_precond_kda(
            _l2norm_ref(q[:, bos:eos]),
            _l2norm_ref(k[:, bos:eos]),
            v[:, bos:eos],
            g[:, bos:eos],
            g_atk[:, bos:eos],
            beta_atk[:, bos:eos],
            beta[:, bos:eos],
            initial_state=h0[i : i + 1],
            initial_A_state=a0[i : i + 1],
            output_final_state=True,
            log_atk_scale=log_atk_scale,
        )
        _assert_close(o[:, bos:eos], o_ref, dtype, f"varlen_o[{i}]")
        _assert_close(ht[i : i + 1], ht_ref, dtype, f"varlen_ht[{i}]")
        _assert_close(at[i : i + 1], at_ref, dtype, f"varlen_at[{i}]")


@pytest.mark.parametrize("safe_gate,lower_bound", [(False, None), (True, -5.0)])
def test_chunk_precond_kda_gate_in_kernel_and_safe_gate(safe_gate, lower_bound):
    B, T, H, K, V = 1, 96, 2, 64, 64
    dtype = torch.bfloat16
    q, k, v, g, g_atk, beta_atk, beta, h0, a0, log_atk_scale, A_log, dt_bias = _make_inputs(
        B, T, H, K, V, dtype, use_init=True, use_gate_in_kernel=True, lower_bound=lower_bound, requires_grad=True, seed=11
    )
    o, ht, at = flag_attn.chunk_precond_kda(
        q,
        k,
        v,
        g,
        g_atk,
        beta_atk,
        beta,
        initial_state=h0,
        initial_A_state=a0,
        output_final_state=True,
        use_gate_in_kernel=True,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        A_log=A_log,
        dt_bias=dt_bias,
        log_atk_scale=log_atk_scale,
    )
    g_eff = _compute_ref_gate(g.detach(), A_log.detach(), dt_bias.detach(), lower_bound)
    o_ref, ht_ref, at_ref = naive_recurrent_precond_kda(
        _l2norm_ref(q.detach()),
        _l2norm_ref(k.detach()),
        v.detach(),
        g_eff,
        g_atk.detach(),
        beta_atk.detach(),
        beta.detach(),
        initial_state=h0.detach(),
        initial_A_state=a0.detach(),
        output_final_state=True,
        log_atk_scale=log_atk_scale.detach(),
    )
    _assert_close(o, o_ref, dtype, "gate_in_kernel_o")
    _assert_close(ht, ht_ref, dtype, "gate_in_kernel_ht")
    _assert_close(at, at_ref, dtype, "gate_in_kernel_at")

    (o.sum() + ht.sum() + at.sum()).backward()
    assert A_log.grad is not None and torch.isfinite(A_log.grad).all()
    assert dt_bias.grad is not None and torch.isfinite(dt_bias.grad).all()


def test_chunk_precond_kda_transpose_state_and_inference_intermediates():
    B, T, H, K, V = 1, 96, 2, 64, 64
    dtype = torch.bfloat16
    q, k, v, g, g_atk, beta_atk, beta, h0, a0, log_atk_scale, _, _ = _make_inputs(
        B, T, H, K, V, dtype, use_init=True, transpose_state_layout=True, seed=21
    )
    with torch.inference_mode():
        o, ht, at, h = flag_attn.chunk_precond_kda(
            q,
            k,
            v,
            g,
            g_atk,
            beta_atk,
            beta,
            initial_state=h0,
            initial_A_state=a0,
            output_final_state=True,
            transpose_state_layout=True,
            return_intermediate_states=True,
            log_atk_scale=log_atk_scale,
        )
    o_ref, ht_ref, at_ref = naive_recurrent_precond_kda(
        _l2norm_ref(q),
        _l2norm_ref(k),
        v,
        g,
        g_atk,
        beta_atk,
        beta,
        initial_state=h0.transpose(-1, -2),
        initial_A_state=a0,
        output_final_state=True,
        log_atk_scale=log_atk_scale,
    )
    _assert_close(o, o_ref, dtype, "transpose_o")
    _assert_close(ht, ht_ref.transpose(-1, -2), dtype, "transpose_ht")
    _assert_close(at, at_ref, dtype, "transpose_at")
    assert h.shape == (B, (T + 63) // 64, H, V, K)


@pytest.mark.parametrize("B,T,H,K,V", [(4, 1, 4, 64, 64), (2, 17, 2, 48, 64), (2, 8, 4, 128, 128)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_recurrent_precond_kda_vs_naive(B, T, H, K, V, dtype):
    q, k, v, g, g_atk, beta_atk, beta, h0, a0, log_atk_scale, _, _ = _make_inputs(
        B, T, H, K, V, dtype, use_init=True, seed=31
    )
    o, ht, at = flag_attn.fused_recurrent_precond_kda(
        q,
        k,
        v,
        g,
        g_atk,
        beta_atk,
        beta,
        initial_state=h0,
        initial_A_state=a0,
        output_final_state=True,
        log_atk_scale=log_atk_scale,
    )
    o_ref, ht_ref, at_ref = naive_recurrent_precond_kda(
        _l2norm_ref(q),
        _l2norm_ref(k),
        v,
        g,
        g_atk,
        beta_atk,
        beta,
        initial_state=h0,
        initial_A_state=a0,
        output_final_state=True,
        log_atk_scale=log_atk_scale,
    )
    _assert_close(o, o_ref, dtype, "rec_o")
    _assert_close(ht, ht_ref, dtype, "rec_ht")
    _assert_close(at, at_ref, dtype, "rec_at")


def test_chunk_precond_kda_matches_fla_if_available():
    fla_chunk = _load_fla_op("chunk_precond_kda")
    if fla_chunk is None:
        pytest.skip("upstream fla.ops.precond_kda is not installed")
    q, k, v, g, g_atk, beta_atk, beta, h0, a0, log_atk_scale, _, _ = _make_inputs(
        2, 128, 4, 64, 64, torch.bfloat16, use_init=True, seed=55
    )
    o, ht, at = flag_attn.chunk_precond_kda(
        q, k, v, g, g_atk, beta_atk, beta,
        initial_state=h0, initial_A_state=a0, output_final_state=True, log_atk_scale=log_atk_scale,
    )
    o_fla, ht_fla, at_fla = fla_chunk(
        q, k, v, g, g_atk, beta_atk, beta,
        initial_state=h0, initial_A_state=a0, output_final_state=True, log_atk_scale=log_atk_scale,
    )
    torch.testing.assert_close(o.float(), o_fla.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ht.float(), ht_fla.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(at.float(), at_fla.float(), atol=1e-4, rtol=1e-4)


def test_chunk_precond_kda_invalid_inputs():
    q, k, v, g, g_atk, beta_atk, beta, _, _, _, _, _ = _make_inputs(2, 64, 2, 64, 64, torch.bfloat16)
    with pytest.raises(NotImplementedError):
        flag_attn.chunk_precond_kda(q, k, v, g, g_atk, beta_atk, beta, cp_context=object())
    with pytest.raises(ValueError):
        flag_attn.chunk_precond_kda(
            q, k, v, g, g_atk, beta_atk, beta,
            cu_seqlens=torch.tensor([0, 64, 128], device=q.device, dtype=torch.long),
        )
    with pytest.raises(AssertionError):
        flag_attn.chunk_precond_kda(
            q, k, v, g, g_atk, beta_atk, beta,
            initial_state=torch.zeros(2, 2, 64, 64, device=q.device, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError):
        flag_attn.chunk_precond_kda(
            q, k, v, g, g_atk, beta_atk, beta,
            use_gate_in_kernel=True, safe_gate=True, lower_bound=None,
            A_log=torch.zeros(2, device=q.device, dtype=torch.float32),
        )
