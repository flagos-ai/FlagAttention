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

"""Correctness tests for Gated KalmaNet (`chunk_gka` and `fused_recurrent_gka`)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import flag_attn
from flag_attn.FLA.gka.naive import naive_recurrent_gka, naive_recurrent_gka_chebyshev
from flag_attn.testing import backend as test_backend

pytestmark = [
    pytest.mark.chunk_gka,
    pytest.mark.skipif(
        not test_backend.supports_operator("chunk_gka"),
        reason=test_backend.skip_reason("chunk_gka"),
    ),
]


def _make_inputs(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    dtype: torch.dtype,
    *,
    use_g: bool = True,
    separate_gk: bool = False,
    use_alpha: bool = True,
    use_init: bool = False,
    num_seqs: int | None = None,
    requires_grad: bool = False,
    seed: int = 42,
):
    device = test_backend.device
    torch.manual_seed(seed)
    q = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1).to(dtype)
    k = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1).to(dtype)
    v = (torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.5).to(dtype)

    g = (
        F.logsigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32) + 2.0).to(dtype)
        if use_g
        else None
    )
    if separate_gk:
        gk = F.logsigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32) + 2.0).to(dtype)
    else:
        gk = g
    alpha = (
        torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32)).to(dtype)
        if use_alpha
        else None
    )

    N = B if num_seqs is None else num_seqs
    if use_init:
        a = torch.randn(N, H, K, K, device=device, dtype=torch.float32) * (1.0 / math.sqrt(K))
        h_kk0 = torch.matmul(a, a.transpose(-1, -2))
        h_kv0 = torch.randn(N, H, K, V, device=device, dtype=torch.float32) * 0.1
        initial_state = (h_kk0, h_kv0)
    else:
        initial_state = None

    if requires_grad:
        q = q.detach().requires_grad_(True)
        k = k.detach().requires_grad_(True)
        v = v.detach().requires_grad_(True)
        if g is not None:
            g = g.detach().requires_grad_(True)
        if separate_gk and gk is not None:
            gk = gk.detach().requires_grad_(True)
        elif not separate_gk:
            gk = g
        if alpha is not None:
            alpha = alpha.detach().requires_grad_(True)
        if initial_state is not None:
            initial_state = (
                initial_state[0].detach().requires_grad_(True),
                initial_state[1].detach().requires_grad_(True),
            )
    return q, k, v, g, gk, alpha, initial_state


def _tol(base: float, dtype: torch.dtype) -> float:
    # bf16 has 7 mantissa bits vs 10 in fp16 (8x coarser rounding).
    return base * 8.0 if dtype == torch.bfloat16 else base


def _assert_close(
    name: str, actual: torch.Tensor, expected: torch.Tensor, ratio_limit: float = 0.015, atol: float = 1e-4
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
    "B,T,H,K,V,dtype,use_g,separate_gk,use_alpha",
    [
        (2, 128, 4, 64, 64, torch.bfloat16, True, False, True),
        (2, 192, 4, 128, 128, torch.bfloat16, True, False, True),
        (2, 128, 4, 64, 64, torch.bfloat16, True, True, False),
        (1, 100, 2, 96, 64, torch.float16, True, False, True),
        (2, 192, 4, 128, 128, torch.float16, True, False, True),
        (2, 128, 4, 64, 64, torch.float16, False, False, True),
        (2, 128, 4, 64, 64, torch.float32, True, True, True),
        (2, 192, 4, 128, 128, torch.float32, True, False, True),
    ],
)
@torch.inference_mode()
def test_chunk_gka_fwd_matches_chebyshev_reference(B, T, H, K, V, dtype, use_g, separate_gk, use_alpha):
    q, k, v, g, gk, alpha, initial_state = _make_inputs(
        B, T, H, K, V, dtype, use_g=use_g, separate_gk=separate_gk, use_alpha=use_alpha, use_init=True
    )
    out, final_state = flag_attn.chunk_gka(
        q, k, v, g=g, gk=gk, alpha=alpha, initial_state=initial_state, output_final_state=True
    )
    ref_out, ref_state = naive_recurrent_gka_chebyshev(
        q, k, v, g=g, gk=gk, alpha=alpha, initial_state=initial_state, output_final_state=True
    )

    _assert_close("output", out, ref_out, ratio_limit=_tol(0.01, dtype), atol=5e-3 if dtype != torch.float32 else 1e-4)
    _assert_close("h_kk", final_state[0], ref_state[0], ratio_limit=_tol(0.005, dtype), atol=5e-3 if dtype != torch.float32 else 1e-4)
    _assert_close("h_kv", final_state[1], ref_state[1], ratio_limit=_tol(0.005, dtype), atol=5e-3 if dtype != torch.float32 else 1e-4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_chunk_gka_varlen_matches_dense(dtype):
    lengths = [67, 130, 45]
    T_total = sum(lengths)
    H, K, V = 4, 128, 128
    q, k, v, g, gk, alpha, initial_state = _make_inputs(
        1, T_total, H, K, V, dtype, use_g=True, separate_gk=False, use_alpha=True, use_init=True, num_seqs=len(lengths)
    )
    cu_seqlens = torch.tensor([0, 67, 197, T_total], device=q.device, dtype=torch.long)

    out_var, state_var = flag_attn.chunk_gka(
        q, k, v, g=g, gk=gk, alpha=alpha, initial_state=initial_state, output_final_state=True, cu_seqlens=cu_seqlens
    )

    offset = 0
    for seq_idx, seq_len in enumerate(lengths):
        sl = slice(offset, offset + seq_len)
        seq_init = (initial_state[0][seq_idx : seq_idx + 1], initial_state[1][seq_idx : seq_idx + 1])
        ref_out, ref_state = naive_recurrent_gka_chebyshev(
            q[:, sl],
            k[:, sl],
            v[:, sl],
            g=g[:, sl],
            gk=gk[:, sl],
            alpha=alpha[:, sl],
            initial_state=seq_init,
            output_final_state=True,
        )
        _assert_close(f"varlen_out[{seq_idx}]", out_var[:, sl], ref_out, ratio_limit=_tol(0.01, dtype), atol=5e-3)
        _assert_close(f"varlen_h_kk[{seq_idx}]", state_var[0][seq_idx : seq_idx + 1], ref_state[0], ratio_limit=_tol(0.005, dtype), atol=5e-3)
        _assert_close(f"varlen_h_kv[{seq_idx}]", state_var[1][seq_idx : seq_idx + 1], ref_state[1], ratio_limit=_tol(0.005, dtype), atol=5e-3)
        offset += seq_len


@pytest.mark.parametrize("K,V", [(64, 64), (128, 128)])
@torch.inference_mode()
def test_chunk_gka_state_continuation(K, V):
    B, T, H = 2, 256, 4
    q, k, v, g, gk, alpha, initial_state = _make_inputs(B, T, H, K, V, torch.bfloat16, use_init=True)
    mid = T // 2

    full_out, full_state = flag_attn.chunk_gka(
        q, k, v, g=g, gk=gk, alpha=alpha, initial_state=initial_state, output_final_state=True
    )
    pre_out, pre_state = flag_attn.chunk_gka(
        q[:, :mid], k[:, :mid], v[:, :mid], g=g[:, :mid], gk=gk[:, :mid], alpha=alpha[:, :mid],
        initial_state=initial_state, output_final_state=True,
    )
    suf_out, suf_state = flag_attn.chunk_gka(
        q[:, mid:], k[:, mid:], v[:, mid:], g=g[:, mid:], gk=gk[:, mid:], alpha=alpha[:, mid:],
        initial_state=pre_state, output_final_state=True,
    )

    _assert_close("prefix", pre_out, full_out[:, :mid], ratio_limit=0.02, atol=5e-3)
    _assert_close("suffix", suf_out, full_out[:, mid:], ratio_limit=0.04, atol=5e-3)
    _assert_close("final_h_kk", suf_state[0], full_state[0], ratio_limit=0.02, atol=5e-3)
    _assert_close("final_h_kv", suf_state[1], full_state[1], ratio_limit=0.02, atol=5e-3)


@pytest.mark.parametrize("K,V", [(64, 64), (128, 128)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("separate_gk", [False, True])
def test_chunk_gka_backward_matches_exact_reference(K, V, dtype, separate_gk):
    B, T, H = 2, 128, 2
    q, k, v, g, gk, alpha, initial_state = _make_inputs(
        B, T, H, K, V, dtype, use_g=True, separate_gk=separate_gk, use_alpha=True, use_init=True, requires_grad=True
    )
    do = torch.randn(B, T, H, V, device=q.device, dtype=dtype) * 0.5
    dht_kk = torch.randn(B, H, K, K, device=q.device, dtype=torch.float32) * 0.05
    dht_kv = torch.randn(B, H, K, V, device=q.device, dtype=torch.float32) * 0.05

    q_ref = q.detach().double().requires_grad_(True)
    k_ref = k.detach().double().requires_grad_(True)
    v_ref = v.detach().double().requires_grad_(True)
    g_ref = g.detach().double().requires_grad_(True)
    gk_ref = gk.detach().double().requires_grad_(True) if separate_gk else g_ref
    alpha_ref = alpha.detach().double().requires_grad_(True)
    h0_ref = (
        initial_state[0].detach().double().requires_grad_(True),
        initial_state[1].detach().double().requires_grad_(True),
    )

    ref_out, ref_state = naive_recurrent_gka(
        q_ref, k_ref, v_ref, g=g_ref, gk=gk_ref, alpha=alpha_ref, initial_state=h0_ref, output_final_state=True,
    )
    ref_loss = (
        (ref_out * do.double()).sum()
        + (ref_state[0] * dht_kk.double()).sum()
        + (ref_state[1] * dht_kv.double()).sum()
    )
    ref_loss.backward()

    out, state = flag_attn.chunk_gka(
        q, k, v, g=g, gk=gk, alpha=alpha, initial_state=initial_state, output_final_state=True, num_iter=35
    )
    loss = (out * do).sum() + (state[0] * dht_kk).sum() + (state[1] * dht_kv).sum()
    loss.backward()

    lim = _tol(0.015, dtype)
    atol = 1e-2 if dtype == torch.bfloat16 else 2e-3
    _assert_close("out", out, ref_out, ratio_limit=lim, atol=atol)
    _assert_close("dq", q.grad, q_ref.grad, ratio_limit=lim, atol=atol)
    _assert_close("dk", k.grad, k_ref.grad, ratio_limit=lim, atol=atol)
    _assert_close("dv", v.grad, v_ref.grad, ratio_limit=lim, atol=atol)
    _assert_close("dg", g.grad, g_ref.grad, ratio_limit=lim * 1.5, atol=atol * 2)
    if separate_gk:
        _assert_close("dgk", gk.grad, gk_ref.grad, ratio_limit=lim * 1.5, atol=atol * 2)
    _assert_close("dalpha", alpha.grad, alpha_ref.grad, ratio_limit=lim, atol=atol)
    _assert_close("dh_kk0", initial_state[0].grad, h0_ref[0].grad, ratio_limit=lim, atol=atol)
    _assert_close("dh_kv0", initial_state[1].grad, h0_ref[1].grad, ratio_limit=lim, atol=atol)


@pytest.mark.parametrize("B,T,H,K,V", [(4, 1, 8, 64, 64), (4, 1, 8, 128, 128), (2, 16, 4, 128, 128)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("use_alpha", [True, False])
@torch.inference_mode()
def test_fused_recurrent_gka_matches_reference(B, T, H, K, V, dtype, use_alpha):
    q, k, v, g, gk, alpha, initial_state = _make_inputs(
        B, T, H, K, V, dtype, use_g=True, separate_gk=False, use_alpha=use_alpha, use_init=True
    )
    out, state = flag_attn.fused_recurrent_gka(
        q, k, v, g=g, gk=gk, alpha=alpha, initial_state=initial_state, output_final_state=True
    )
    ref_out, ref_state = naive_recurrent_gka_chebyshev(
        q, k, v, g=g, gk=gk, alpha=alpha, initial_state=initial_state, output_final_state=True
    )

    lim = _tol(0.01, dtype)
    atol = 5e-3 if dtype != torch.float32 else 1e-4
    _assert_close("decode_out", out, ref_out, ratio_limit=lim, atol=atol)
    _assert_close("decode_h_kk", state[0], ref_state[0], ratio_limit=lim, atol=atol)
    _assert_close("decode_h_kv", state[1], ref_state[1], ratio_limit=lim, atol=atol)


def test_gka_input_validation():
    device = test_backend.device
    q = torch.randn(2, 16, 4, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(2, 16, 4, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn(2, 16, 4, 64, device=device, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="num_iter"):
        flag_attn.chunk_gka(q, k, v, num_iter=0)

    q_big = torch.randn(1, 16, 2, 256, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="at most 128"):
        flag_attn.chunk_gka(q_big, q_big, q_big)

    with pytest.raises(ValueError, match="batch size is expected to be 1"):
        cu = torch.tensor([0, 8, 16], device=device, dtype=torch.long)
        flag_attn.chunk_gka(q, k, v, cu_seqlens=cu)
