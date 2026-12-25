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

"""Correctness tests for Cyclic Flow Attention (`chunk_cyfa` and `fused_recurrent_cyfa`)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import flag_attn
from flag_attn.FLA.cyfa.naive import naive_recurrent_cyfa
from flag_attn.testing import backend as test_backend

pytestmark = [
    pytest.mark.chunk_cyfa,
    pytest.mark.skipif(
        not test_backend.supports_operator("chunk_cyfa"),
        reason=test_backend.skip_reason("chunk_cyfa"),
    ),
]


def _make_inputs(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    M: int,
    dtype: torch.dtype,
    *,
    use_init: bool = False,
    num_seqs: int | None = None,
    requires_grad: bool = False,
    seed: int = 42,
):
    device = test_backend.device
    torch.manual_seed(seed)
    C = M - 1
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.5
    g = F.logsigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32) + 2.0).to(dtype)
    delta = torch.rand(B, T, H, device=device, dtype=torch.float32).to(dtype) * 2.0
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32)).to(dtype)
    readout = (torch.randn(H, C, C, device=device, dtype=torch.float32) * (C**-0.5)).to(dtype)
    q_norm_weight = torch.randn(K, device=device, dtype=torch.float32).mul(0.1).add(1.0).to(dtype)
    k_norm_weight = torch.randn(K, device=device, dtype=torch.float32).mul(0.1).add(1.0).to(dtype)

    N = B if num_seqs is None else num_seqs
    if use_init:
        hk0 = torch.randn(N, H, K, M, device=device, dtype=torch.float32) * 0.05
        hv0 = torch.randn(N, H, M, V, device=device, dtype=torch.float32) * 0.05
        lam0 = torch.randn(N, H, device=device, dtype=torch.float32) * 4.0
        initial_state = (hk0, hv0, lam0)
    else:
        initial_state = None

    if requires_grad:
        q = q.detach().requires_grad_(True)
        k = k.detach().requires_grad_(True)
        v = v.detach().requires_grad_(True)
        g = g.detach().requires_grad_(True)
        delta = delta.detach().requires_grad_(True)
        beta = beta.detach().requires_grad_(True)
        readout = readout.detach().requires_grad_(True)
        q_norm_weight = q_norm_weight.detach().requires_grad_(True)
        k_norm_weight = k_norm_weight.detach().requires_grad_(True)
        if initial_state is not None:
            initial_state = tuple(x.detach().requires_grad_(True) for x in initial_state)
    return q, k, v, g, delta, beta, readout, q_norm_weight, k_norm_weight, initial_state


def _tol(base: float, dtype: torch.dtype) -> float:
    return base * 8.0 if dtype == torch.bfloat16 else base


def _assert_close(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    ratio_limit: float = 0.02,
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
        f"{name} mismatch: max_abs={max_abs:.6f}, rel_l2={rel_l2:.6f} (limits: atol={atol}, rel_l2={ratio_limit})"
    )


@pytest.mark.parametrize(
    "B,T,H,K,V,M,dtype,use_init",
    [
        (2, 128, 4, 64, 64, 32, torch.bfloat16, False),
        (2, 130, 4, 64, 64, 64, torch.bfloat16, True),
        (1, 96, 2, 128, 128, 128, torch.bfloat16, True),
        (2, 100, 2, 64, 64, 64, torch.float16, True),
        (1, 128, 2, 128, 128, 128, torch.float16, False),
        (2, 100, 2, 64, 64, 32, torch.float32, True),
        (1, 128, 2, 128, 128, 64, torch.float32, False),
    ],
)
@torch.inference_mode()
def test_chunk_cyfa_fwd_matches_naive_reference(B, T, H, K, V, M, dtype, use_init):
    q, k, v, g, delta, beta, readout, q_nw, k_nw, init_state = _make_inputs(
        B, T, H, K, V, M, dtype, use_init=use_init
    )
    out, state = flag_attn.chunk_cyfa(
        q,
        k,
        v,
        g,
        delta,
        beta,
        readout,
        q_nw,
        k_nw,
        1e-6,
        1e-6,
        initial_state=init_state,
        output_final_state=True,
    )
    ref_out, ref_state = naive_recurrent_cyfa(
        q,
        k,
        v,
        g,
        delta,
        beta,
        readout,
        q_nw,
        k_nw,
        1e-6,
        1e-6,
        initial_state=init_state,
        output_final_state=True,
    )

    lim = _tol(0.01, dtype)
    atol = 5e-3 if dtype != torch.float32 else 2e-4
    _assert_close("output", out, ref_out, ratio_limit=lim, atol=atol)
    _assert_close("hk", state[0], ref_state[0], ratio_limit=lim, atol=atol)
    _assert_close("hv", state[1], ref_state[1], ratio_limit=lim, atol=atol)
    _assert_close("lambda", state[2], ref_state[2], ratio_limit=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_chunk_cyfa_varlen_matches_dense(dtype):
    lengths = [67, 130, 45]
    T_total = sum(lengths)
    H, K, V, M = 4, 64, 64, 64
    q, k, v, g, delta, beta, readout, q_nw, k_nw, init_state = _make_inputs(
        1, T_total, H, K, V, M, dtype, use_init=True, num_seqs=len(lengths)
    )
    cu_seqlens = torch.tensor([0, 67, 197, T_total], device=q.device, dtype=torch.long)

    out_var, state_var = flag_attn.chunk_cyfa(
        q,
        k,
        v,
        g,
        delta,
        beta,
        readout,
        q_nw,
        k_nw,
        1e-6,
        1e-6,
        initial_state=init_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )

    offset = 0
    lim = _tol(0.01, dtype)
    for seq_idx, seq_len in enumerate(lengths):
        sl = slice(offset, offset + seq_len)
        seq_init = tuple(x[seq_idx : seq_idx + 1] for x in init_state)
        ref_out, ref_state = naive_recurrent_cyfa(
            q[:, sl],
            k[:, sl],
            v[:, sl],
            g[:, sl],
            delta[:, sl],
            beta[:, sl],
            readout,
            q_nw,
            k_nw,
            1e-6,
            1e-6,
            initial_state=seq_init,
            output_final_state=True,
        )
        _assert_close(f"varlen_out[{seq_idx}]", out_var[:, sl], ref_out, ratio_limit=lim, atol=5e-3)
        _assert_close(f"varlen_hk[{seq_idx}]", state_var[0][seq_idx : seq_idx + 1], ref_state[0], ratio_limit=lim, atol=5e-3)
        _assert_close(f"varlen_hv[{seq_idx}]", state_var[1][seq_idx : seq_idx + 1], ref_state[1], ratio_limit=lim, atol=5e-3)
        _assert_close(f"varlen_lam[{seq_idx}]", state_var[2][seq_idx : seq_idx + 1], ref_state[2], ratio_limit=1e-4, atol=1e-4)
        offset += seq_len


@torch.inference_mode()
def test_chunk_cyfa_state_continuation():
    B, T, H, K, V, M = 2, 192, 2, 64, 64, 64
    q, k, v, g, delta, beta, readout, q_nw, k_nw, init_state = _make_inputs(
        B, T, H, K, V, M, torch.bfloat16, use_init=True
    )
    mid = T // 2

    full_out, full_state = flag_attn.chunk_cyfa(
        q, k, v, g, delta, beta, readout, q_nw, k_nw, 1e-6, 1e-6, initial_state=init_state, output_final_state=True
    )
    pre_out, pre_state = flag_attn.chunk_cyfa(
        q[:, :mid],
        k[:, :mid],
        v[:, :mid],
        g[:, :mid],
        delta[:, :mid],
        beta[:, :mid],
        readout,
        q_nw,
        k_nw,
        1e-6,
        1e-6,
        initial_state=init_state,
        output_final_state=True,
    )
    suf_out, suf_state = flag_attn.chunk_cyfa(
        q[:, mid:],
        k[:, mid:],
        v[:, mid:],
        g[:, mid:],
        delta[:, mid:],
        beta[:, mid:],
        readout,
        q_nw,
        k_nw,
        1e-6,
        1e-6,
        initial_state=pre_state,
        output_final_state=True,
    )

    _assert_close("prefix", pre_out, full_out[:, :mid], ratio_limit=0.02, atol=5e-3)
    _assert_close("suffix", suf_out, full_out[:, mid:], ratio_limit=0.03, atol=5e-3)
    _assert_close("final_hk", suf_state[0], full_state[0], ratio_limit=0.02, atol=5e-3)
    _assert_close("final_hv", suf_state[1], full_state[1], ratio_limit=0.02, atol=5e-3)
    _assert_close("final_lam", suf_state[2], full_state[2], ratio_limit=1e-4, atol=1e-4)


@pytest.mark.parametrize("checkpoint_level", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chunk_cyfa_backward_matches_exact_reference(checkpoint_level, dtype):
    B, T, H, K, V, M = 2, 96, 2, 64, 64, 32
    q, k, v, g, delta, beta, readout, q_nw, k_nw, init_state = _make_inputs(
        B, T, H, K, V, M, dtype, use_init=True, requires_grad=True
    )
    do = torch.randn(B, T, H, V, device=q.device, dtype=dtype) * 0.5
    dhk = torch.randn(B, H, K, M, device=q.device, dtype=torch.float32) * 0.05
    dhv = torch.randn(B, H, M, V, device=q.device, dtype=torch.float32) * 0.05
    dl = torch.randn(B, H, device=q.device, dtype=torch.float32) * 0.05

    # Compute the exact float64 reference on CPU so backends with limited/emulated
    # FP64 support (e.g. CoreX BI-V150, Ascend NPU) still validate against IEEE-754 FP64.
    q_ref = q.detach().cpu().double().requires_grad_(True)
    k_ref = k.detach().cpu().double().requires_grad_(True)
    v_ref = v.detach().cpu().double().requires_grad_(True)
    g_ref = g.detach().cpu().double().requires_grad_(True)
    delta_ref = delta.detach().cpu().double().requires_grad_(True)
    beta_ref = beta.detach().cpu().double().requires_grad_(True)
    readout_ref = readout.detach().cpu().double().requires_grad_(True)
    q_nw_ref = q_nw.detach().cpu().double().requires_grad_(True)
    k_nw_ref = k_nw.detach().cpu().double().requires_grad_(True)
    init_ref = tuple(x.detach().cpu().double().requires_grad_(True) for x in init_state)

    ref_out, ref_state = naive_recurrent_cyfa(
        q_ref,
        k_ref,
        v_ref,
        g_ref,
        delta_ref,
        beta_ref,
        readout_ref,
        q_nw_ref,
        k_nw_ref,
        1e-6,
        1e-6,
        initial_state=init_ref,
        output_final_state=True,
    )
    ref_loss = (
        (ref_out * do.detach().cpu().double()).sum()
        + (ref_state[0] * dhk.detach().cpu().double()).sum()
        + (ref_state[1] * dhv.detach().cpu().double()).sum()
        + (ref_state[2] * dl.detach().cpu().double()).sum()
    )
    ref_loss.backward()
    # Cast IEEE-754 float64 results to float32 on CPU before moving to accelerator
    # (CoreX BI-V150 warns/zeros on torch.double H2D copies).
    ref_out = ref_out.float().to(q.device)
    q_ref_grad = q_ref.grad.float().to(q.device)
    k_ref_grad = k_ref.grad.float().to(q.device)
    v_ref_grad = v_ref.grad.float().to(q.device)
    g_ref_grad = g_ref.grad.float().to(q.device)
    delta_ref_grad = delta_ref.grad.float().to(q.device)
    beta_ref_grad = beta_ref.grad.float().to(q.device)
    readout_ref_grad = readout_ref.grad.float().to(q.device)
    q_nw_ref_grad = q_nw_ref.grad.float().to(q.device)
    k_nw_ref_grad = k_nw_ref.grad.float().to(q.device)
    init_ref_grads = tuple(x.grad.float().to(q.device) for x in init_ref)

    out, state = flag_attn.chunk_cyfa(
        q,
        k,
        v,
        g,
        delta,
        beta,
        readout,
        q_nw,
        k_nw,
        1e-6,
        1e-6,
        initial_state=init_state,
        output_final_state=True,
        checkpoint_level=checkpoint_level,
    )
    loss = (
        (out * do).sum()
        + (state[0] * dhk).sum()
        + (state[1] * dhv).sum()
        + (state[2] * dl).sum()
    )
    loss.backward()

    lim = _tol(0.02, dtype)
    atol = 2e-2 if dtype == torch.bfloat16 else 2e-3
    _assert_close("out", out, ref_out, ratio_limit=lim, atol=atol)
    _assert_close("dq", q.grad, q_ref_grad, ratio_limit=lim, atol=atol)
    _assert_close("dk", k.grad, k_ref_grad, ratio_limit=lim, atol=atol)
    _assert_close("dv", v.grad, v_ref_grad, ratio_limit=lim, atol=atol)
    _assert_close("dg", g.grad, g_ref_grad, ratio_limit=lim * 1.5, atol=atol * 2)
    _assert_close("ddelta", delta.grad, delta_ref_grad, ratio_limit=lim * 2.0, atol=atol * 3)
    _assert_close("dbeta", beta.grad, beta_ref_grad, ratio_limit=lim * 1.5, atol=atol * 2)
    _assert_close("dreadout", readout.grad, readout_ref_grad, ratio_limit=lim * 1.5, atol=atol * 2)
    _assert_close("dq_norm_weight", q_nw.grad, q_nw_ref_grad, ratio_limit=lim * 1.5, atol=atol * 2)
    _assert_close("dk_norm_weight", k_nw.grad, k_nw_ref_grad, ratio_limit=lim * 1.5, atol=atol * 2)
    _assert_close("dhk0", init_state[0].grad, init_ref_grads[0], ratio_limit=lim, atol=atol)
    _assert_close("dhv0", init_state[1].grad, init_ref_grads[1], ratio_limit=lim, atol=atol)
    _assert_close("dlam0", init_state[2].grad, init_ref_grads[2], ratio_limit=lim * 2.0, atol=atol * 2)


@pytest.mark.parametrize("B,T,H,K,V,M", [(4, 1, 4, 64, 64, 64), (4, 1, 4, 128, 128, 128), (2, 16, 2, 64, 64, 64)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("use_init", [False, True])
@torch.inference_mode()
def test_fused_recurrent_cyfa_matches_reference(B, T, H, K, V, M, dtype, use_init):
    q, k, v, g, delta, beta, readout, q_nw, k_nw, init_state = _make_inputs(
        B, T, H, K, V, M, dtype, use_init=use_init
    )
    out, state = flag_attn.fused_recurrent_cyfa(
        q,
        k,
        v,
        g,
        delta,
        beta,
        readout,
        q_nw,
        k_nw,
        1e-6,
        1e-6,
        initial_state=init_state,
        output_final_state=True,
    )
    ref_out, ref_state = naive_recurrent_cyfa(
        q,
        k,
        v,
        g,
        delta,
        beta,
        readout,
        q_nw,
        k_nw,
        1e-6,
        1e-6,
        initial_state=init_state,
        output_final_state=True,
    )

    lim = _tol(0.01, dtype)
    atol = 5e-3 if dtype != torch.float32 else 2e-4
    _assert_close("rec_out", out, ref_out, ratio_limit=lim, atol=atol)
    _assert_close("rec_hk", state[0], ref_state[0], ratio_limit=lim, atol=atol)
    _assert_close("rec_hv", state[1], ref_state[1], ratio_limit=lim, atol=atol)
    _assert_close("rec_lam", state[2], ref_state[2], ratio_limit=1e-4, atol=1e-4)


def test_cyfa_input_validation():
    q, k, v, g, delta, beta, readout, q_nw, k_nw, _ = _make_inputs(
        2, 16, 2, 64, 64, 32, torch.bfloat16, use_init=False
    )
    # Odd num_slots (readout C even => M = C+1 odd)
    bad_readout = torch.randn(2, 30, 30, device=q.device, dtype=q.dtype)
    with pytest.raises(ValueError, match="positive even"):
        flag_attn.chunk_cyfa(q, k, v, g, delta, beta, bad_readout, q_nw, k_nw, 1e-6, 1e-6)

    # Invalid checkpoint_level
    with pytest.raises(ValueError, match="checkpoint_level"):
        flag_attn.chunk_cyfa(q, k, v, g, delta, beta, readout, q_nw, k_nw, 1e-6, 1e-6, checkpoint_level=2)

    # Packed varlen requires batch size 1
    cu = torch.tensor([0, 8, 16], device=q.device, dtype=torch.long)
    with pytest.raises(ValueError, match="batch size 1"):
        flag_attn.chunk_cyfa(q, k, v, g, delta, beta, readout, q_nw, k_nw, 1e-6, 1e-6, cu_seqlens=cu)

    # fused_recurrent_cyfa rejects inputs requiring grad
    q_grad = q.detach().requires_grad_(True)
    with pytest.raises(NotImplementedError, match="inference-only"):
        flag_attn.fused_recurrent_cyfa(q_grad, k, v, g, delta, beta, readout, q_nw, k_nw, 1e-6, 1e-6)
