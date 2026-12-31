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

"""Correctness tests for Triadic Gated DeltaNet (`chunk_triadic_gdn`, `fused_recurrent_triadic_gdn`)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import flag_attn
from flag_attn.FLA.triadic_gdn.naive import naive_chunk_triadic_gdn, naive_recurrent_triadic_gdn
from flag_attn.testing import backend as test_backend

pytestmark = [
    pytest.mark.chunk_triadic_gdn,
    pytest.mark.skipif(
        not test_backend.supports_operator("chunk_triadic_gdn"),
        reason=test_backend.skip_reason("chunk_triadic_gdn"),
    ),
]


def _make_inputs(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    E: int,
    dtype: torch.dtype,
    *,
    use_init: bool = False,
    num_seqs: int | None = None,
    requires_grad: bool = False,
    g_dtype: torch.dtype = torch.float32,
    seed: int = 42,
):
    device = test_backend.device
    torch.manual_seed(seed)
    q = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1).to(dtype)
    k = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1).to(dtype)
    v = (torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.5).to(dtype)
    k2 = F.normalize(torch.randn(B, T, H, E, device=device, dtype=torch.float32), dim=-1).to(dtype)
    q2 = F.normalize(torch.randn(B, T, H, E, device=device, dtype=torch.float32), dim=-1).to(dtype)
    g = F.logsigmoid(torch.randn(B, T, H, E, device=device, dtype=torch.float32) + 2.0).to(g_dtype)
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32)).to(dtype)

    N = B if num_seqs is None else num_seqs
    h0 = torch.randn(N, H, E, K, V, device=device, dtype=torch.float32) * 0.1 if use_init else None

    if requires_grad:
        q = q.detach().requires_grad_(True)
        k = k.detach().requires_grad_(True)
        v = v.detach().requires_grad_(True)
        k2 = k2.detach().requires_grad_(True)
        q2 = q2.detach().requires_grad_(True)
        g = g.detach().requires_grad_(True)
        beta = beta.detach().requires_grad_(True)
        if h0 is not None:
            h0 = h0.detach().requires_grad_(True)
    return q, k, v, k2, q2, g, beta, h0


def _tol(base: float, dtype: torch.dtype) -> float:
    return base * 8.0 if dtype == torch.bfloat16 else base


def _ref_dtype() -> torch.dtype:
    # Iluvatar CoreX 5.0 returns zeros for torch.einsum in float64.
    return torch.float32 if flag_attn.runtime.device.vendor_name == "iluvatar" else torch.float64


def _assert_close(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    ratio_limit: float = 0.015,
    atol: float = 1e-3,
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
    "B,T,H,K,V,E,dtype,use_init,disable_recompute",
    [
        (2, 128, 4, 64, 64, 1, torch.bfloat16, True, False),
        (2, 128, 4, 64, 64, 4, torch.bfloat16, True, False),
        (2, 192, 4, 128, 128, 2, torch.bfloat16, False, True),
        (1, 100, 2, 96, 64, 3, torch.float16, True, False),
        (2, 130, 4, 128, 128, 4, torch.float16, True, True),
        (1, 67, 2, 64, 64, 8, torch.bfloat16, False, False),
        (2, 128, 2, 64, 64, 4, torch.float32, True, False),
        (1, 130, 2, 32, 48, 5, torch.float32, True, True),
    ],
)
@torch.inference_mode()
def test_chunk_triadic_gdn_fwd_matches_reference(B, T, H, K, V, E, dtype, use_init, disable_recompute):
    q, k, v, k2, q2, g, beta, h0 = _make_inputs(B, T, H, K, V, E, dtype, use_init=use_init)
    out, ht = flag_attn.chunk_triadic_gdn(
        q,
        k,
        v,
        k2,
        q2,
        g,
        beta,
        initial_state=h0,
        output_final_state=True,
        disable_recompute=disable_recompute,
    )
    ref_out, ref_ht = naive_recurrent_triadic_gdn(
        q,
        k,
        v,
        k2,
        q2,
        g,
        beta,
        initial_state=h0,
        output_final_state=True,
    )
    atol = 5e-3 if dtype != torch.float32 else 5e-4
    _assert_close("output", out, ref_out, ratio_limit=_tol(0.01, dtype), atol=atol)
    _assert_close("final_state", ht, ref_ht, ratio_limit=_tol(0.008, dtype), atol=atol)


@torch.inference_mode()
def test_chunk_triadic_gdn_naive_chunk_matches_naive_recurrent():
    q, k, v, k2, q2, g, beta, h0 = _make_inputs(2, 100, 2, 32, 48, 3, torch.float32, use_init=True)
    o_rec, h_rec = naive_recurrent_triadic_gdn(q, k, v, k2, q2, g, beta, initial_state=h0, output_final_state=True)
    o_chk, h_chk = naive_chunk_triadic_gdn(q, k, v, k2, q2, g, beta, initial_state=h0, output_final_state=True)
    _assert_close("naive_chunk_out", o_chk, o_rec, ratio_limit=1e-4, atol=1e-4)
    _assert_close("naive_chunk_ht", h_chk, h_rec, ratio_limit=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_chunk_triadic_gdn_varlen_matches_dense(dtype):
    lengths = [67, 130, 45]
    T_total = sum(lengths)
    H, K, V, E = 4, 64, 64, 4
    q, k, v, k2, q2, g, beta, h0 = _make_inputs(
        1,
        T_total,
        H,
        K,
        V,
        E,
        dtype,
        use_init=True,
        num_seqs=len(lengths),
    )
    cu_seqlens = torch.tensor([0, 67, 197, T_total], device=q.device, dtype=torch.long)

    out_var, ht_var = flag_attn.chunk_triadic_gdn(
        q,
        k,
        v,
        k2,
        q2,
        g,
        beta,
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )

    offset = 0
    for idx, seq_len in enumerate(lengths):
        sl = slice(offset, offset + seq_len)
        ref_out, ref_ht = naive_recurrent_triadic_gdn(
            q[:, sl],
            k[:, sl],
            v[:, sl],
            k2[:, sl],
            q2[:, sl],
            g[:, sl],
            beta[:, sl],
            initial_state=h0[idx : idx + 1],
            output_final_state=True,
        )
        _assert_close(f"varlen_out[{idx}]", out_var[:, sl], ref_out, ratio_limit=_tol(0.01, dtype), atol=5e-3)
        _assert_close(f"varlen_ht[{idx}]", ht_var[idx : idx + 1], ref_ht, ratio_limit=_tol(0.008, dtype), atol=5e-3)
        offset += seq_len


@pytest.mark.parametrize("K,V,E", [(64, 64, 4), (128, 128, 2)])
@torch.inference_mode()
def test_chunk_triadic_gdn_state_continuation(K, V, E):
    B, T, H = 2, 192, 4
    q, k, v, k2, q2, g, beta, h0 = _make_inputs(B, T, H, K, V, E, torch.bfloat16, use_init=True)
    mid = 96

    full_out, full_ht = flag_attn.chunk_triadic_gdn(
        q, k, v, k2, q2, g, beta, initial_state=h0, output_final_state=True
    )
    pre_out, pre_ht = flag_attn.chunk_triadic_gdn(
        q[:, :mid],
        k[:, :mid],
        v[:, :mid],
        k2[:, :mid],
        q2[:, :mid],
        g[:, :mid],
        beta[:, :mid],
        initial_state=h0,
        output_final_state=True,
    )
    suf_out, suf_ht = flag_attn.chunk_triadic_gdn(
        q[:, mid:],
        k[:, mid:],
        v[:, mid:],
        k2[:, mid:],
        q2[:, mid:],
        g[:, mid:],
        beta[:, mid:],
        initial_state=pre_ht,
        output_final_state=True,
    )

    _assert_close("prefix", pre_out, full_out[:, :mid], ratio_limit=0.02, atol=5e-3)
    _assert_close("suffix", suf_out, full_out[:, mid:], ratio_limit=0.04, atol=5e-3)
    _assert_close("final_state", suf_ht, full_ht, ratio_limit=0.02, atol=5e-3)


@pytest.mark.parametrize(
    "K,V,E,T,dtype,disable_recompute",
    [
        (64, 64, 4, 128, torch.float32, False),
        (64, 64, 4, 128, torch.bfloat16, False),
        (128, 128, 2, 130, torch.float16, True),
        (32, 48, 3, 100, torch.float32, True),
    ],
)
def test_chunk_triadic_gdn_backward_matches_reference(K, V, E, T, dtype, disable_recompute):
    B, H = 2, 2
    q, k, v, k2, q2, g, beta, h0 = _make_inputs(B, T, H, K, V, E, dtype, use_init=True, requires_grad=True)
    do = torch.randn(B, T, H, V, device=q.device, dtype=dtype) * 0.5
    dht = torch.randn(B, H, E, K, V, device=q.device, dtype=torch.float32) * 0.05

    ref_dt = _ref_dtype()
    q_r = q.detach().to(ref_dt).requires_grad_(True)
    k_r = k.detach().to(ref_dt).requires_grad_(True)
    v_r = v.detach().to(ref_dt).requires_grad_(True)
    k2_r = k2.detach().to(ref_dt).requires_grad_(True)
    q2_r = q2.detach().to(ref_dt).requires_grad_(True)
    g_r = g.detach().to(ref_dt).requires_grad_(True)
    beta_r = beta.detach().to(ref_dt).requires_grad_(True)
    h0_r = h0.detach().to(ref_dt).requires_grad_(True)

    ref_out, ref_ht = naive_recurrent_triadic_gdn(
        q_r, k_r, v_r, k2_r, q2_r, g_r, beta_r, initial_state=h0_r, output_final_state=True
    )
    ref_loss = (ref_out * do.to(ref_dt)).sum() + (ref_ht * dht.to(ref_dt)).sum()
    ref_loss.backward()

    out, ht = flag_attn.chunk_triadic_gdn(
        q,
        k,
        v,
        k2,
        q2,
        g,
        beta,
        initial_state=h0,
        output_final_state=True,
        disable_recompute=disable_recompute,
    )
    loss = (out * do).sum() + (ht * dht).sum()
    loss.backward()

    lim = _tol(0.015, dtype)
    atol = 1e-2 if dtype == torch.bfloat16 else (2e-3 if dtype == torch.float16 else 1e-3)
    _assert_close("out", out, ref_out, ratio_limit=lim, atol=atol)
    _assert_close("ht", ht, ref_ht, ratio_limit=lim, atol=atol)
    _assert_close("dq", q.grad, q_r.grad, ratio_limit=lim, atol=atol)
    _assert_close("dk", k.grad, k_r.grad, ratio_limit=lim, atol=atol)
    _assert_close("dv", v.grad, v_r.grad, ratio_limit=lim, atol=atol)
    _assert_close("dk2", k2.grad, k2_r.grad, ratio_limit=lim, atol=atol)
    _assert_close("dq2", q2.grad, q2_r.grad, ratio_limit=lim, atol=atol)
    _assert_close("dg", g.grad, g_r.grad, ratio_limit=lim * 1.5, atol=atol * 2)
    _assert_close("dbeta", beta.grad, beta_r.grad, ratio_limit=lim, atol=atol)
    _assert_close("dh0", h0.grad, h0_r.grad, ratio_limit=lim, atol=atol)


def test_chunk_triadic_gdn_varlen_backward_matches_dense():
    lengths = [67, 70]
    T_total = sum(lengths)
    H, K, V, E = 2, 64, 64, 2
    q, k, v, k2, q2, g, beta, h0 = _make_inputs(
        1,
        T_total,
        H,
        K,
        V,
        E,
        torch.float32,
        use_init=True,
        num_seqs=len(lengths),
        requires_grad=True,
    )
    do = torch.randn(1, T_total, H, V, device=q.device, dtype=torch.float32) * 0.5
    dht = torch.randn(len(lengths), H, E, K, V, device=q.device, dtype=torch.float32) * 0.05
    cu_seqlens = torch.tensor([0, 67, T_total], device=q.device, dtype=torch.long)

    out, ht = flag_attn.chunk_triadic_gdn(
        q,
        k,
        v,
        k2,
        q2,
        g,
        beta,
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    ((out * do).sum() + (ht * dht).sum()).backward()

    ref_dt = _ref_dtype()
    offset = 0
    for idx, seq_len in enumerate(lengths):
        sl = slice(offset, offset + seq_len)
        q_r = q[:, sl].detach().to(ref_dt).requires_grad_(True)
        k_r = k[:, sl].detach().to(ref_dt).requires_grad_(True)
        v_r = v[:, sl].detach().to(ref_dt).requires_grad_(True)
        k2_r = k2[:, sl].detach().to(ref_dt).requires_grad_(True)
        q2_r = q2[:, sl].detach().to(ref_dt).requires_grad_(True)
        g_r = g[:, sl].detach().to(ref_dt).requires_grad_(True)
        beta_r = beta[:, sl].detach().to(ref_dt).requires_grad_(True)
        h0_r = h0[idx : idx + 1].detach().to(ref_dt).requires_grad_(True)

        ro, rht = naive_recurrent_triadic_gdn(
            q_r, k_r, v_r, k2_r, q2_r, g_r, beta_r, initial_state=h0_r, output_final_state=True
        )
        ((ro * do[:, sl].to(ref_dt)).sum() + (rht * dht[idx : idx + 1].to(ref_dt)).sum()).backward()

        _assert_close(f"varlen_dq[{idx}]", q.grad[:, sl], q_r.grad, ratio_limit=0.01, atol=1e-3)
        _assert_close(f"varlen_dk[{idx}]", k.grad[:, sl], k_r.grad, ratio_limit=0.01, atol=1e-3)
        _assert_close(f"varlen_dv[{idx}]", v.grad[:, sl], v_r.grad, ratio_limit=0.01, atol=1e-3)
        _assert_close(f"varlen_dk2[{idx}]", k2.grad[:, sl], k2_r.grad, ratio_limit=0.01, atol=1e-3)
        _assert_close(f"varlen_dq2[{idx}]", q2.grad[:, sl], q2_r.grad, ratio_limit=0.01, atol=1e-3)
        _assert_close(f"varlen_dg[{idx}]", g.grad[:, sl], g_r.grad, ratio_limit=0.015, atol=2e-3)
        _assert_close(f"varlen_dbeta[{idx}]", beta.grad[:, sl], beta_r.grad, ratio_limit=0.01, atol=1e-3)
        _assert_close(f"varlen_dh0[{idx}]", h0.grad[idx : idx + 1], h0_r.grad, ratio_limit=0.01, atol=1e-3)
        offset += seq_len


@pytest.mark.parametrize(
    "B,T,H,K,V,E",
    [
        (4, 1, 8, 64, 64, 4),
        (4, 1, 8, 128, 128, 4),
        (2, 16, 4, 128, 128, 2),
        (2, 12, 4, 64, 48, 3),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_fused_recurrent_triadic_gdn_matches_reference(B, T, H, K, V, E, dtype):
    q, k, v, k2, q2, g, beta, h0 = _make_inputs(B, T, H, K, V, E, dtype, use_init=True)
    out, ht = flag_attn.fused_recurrent_triadic_gdn(
        q, k, v, k2, q2, g, beta, initial_state=h0, output_final_state=True
    )
    ref_out, ref_ht = naive_recurrent_triadic_gdn(
        q, k, v, k2, q2, g, beta, initial_state=h0, output_final_state=True
    )
    atol = 5e-3 if dtype != torch.float32 else 1e-4
    _assert_close("decode_out", out, ref_out, ratio_limit=_tol(0.01, dtype), atol=atol)
    _assert_close("decode_ht", ht, ref_ht, ratio_limit=_tol(0.008, dtype), atol=atol)


@torch.inference_mode()
def test_fused_recurrent_triadic_gdn_varlen_matches_dense():
    lengths = [5, 11, 1]
    T_total = sum(lengths)
    H, K, V, E = 4, 64, 64, 4
    q, k, v, k2, q2, g, beta, h0 = _make_inputs(
        1,
        T_total,
        H,
        K,
        V,
        E,
        torch.bfloat16,
        use_init=True,
        num_seqs=len(lengths),
    )
    cu_seqlens = torch.tensor([0, 5, 16, T_total], device=q.device, dtype=torch.long)
    out_var, ht_var = flag_attn.fused_recurrent_triadic_gdn(
        q, k, v, k2, q2, g, beta, initial_state=h0, output_final_state=True, cu_seqlens=cu_seqlens
    )
    offset = 0
    for idx, seq_len in enumerate(lengths):
        sl = slice(offset, offset + seq_len)
        ro, rht = naive_recurrent_triadic_gdn(
            q[:, sl],
            k[:, sl],
            v[:, sl],
            k2[:, sl],
            q2[:, sl],
            g[:, sl],
            beta[:, sl],
            initial_state=h0[idx : idx + 1],
            output_final_state=True,
        )
        _assert_close(f"rec_varlen_out[{idx}]", out_var[:, sl], ro, ratio_limit=0.08, atol=5e-3)
        _assert_close(f"rec_varlen_ht[{idx}]", ht_var[idx : idx + 1], rht, ratio_limit=0.06, atol=5e-3)
        offset += seq_len


def test_fused_recurrent_triadic_gdn_backward_raises():
    q, k, v, k2, q2, g, beta, h0 = _make_inputs(1, 4, 2, 32, 32, 2, torch.float32, use_init=True, requires_grad=True)
    out, _ = flag_attn.fused_recurrent_triadic_gdn(q, k, v, k2, q2, g, beta, initial_state=h0)
    with pytest.raises(NotImplementedError, match="inference-only"):
        out.sum().backward()


def test_triadic_gdn_input_validation():
    q, k, v, k2, q2, g, beta, _ = _make_inputs(2, 16, 4, 64, 64, 4, torch.bfloat16)

    with pytest.raises(ValueError, match="same shape"):
        flag_attn.chunk_triadic_gdn(q[..., :32], k, v, k2, q2, g, beta)

    with pytest.raises(ValueError, match="v must have shape"):
        flag_attn.chunk_triadic_gdn(q, k, v[:, :8], k2, q2, g, beta)

    with pytest.raises(ValueError, match="k2, q2 and g must have shape"):
        flag_attn.chunk_triadic_gdn(q, k, v, k2, q2[..., :2], g, beta)

    with pytest.raises(ValueError, match="beta must have shape"):
        flag_attn.chunk_triadic_gdn(q, k, v, k2, q2, g, beta[:, :8])

    q_big = torch.randn(1, 16, 2, 512, device=q.device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="up to 256"):
        flag_attn.chunk_triadic_gdn(q_big, q_big, q_big, k2[:1, :, :2], q2[:1, :, :2], g[:1, :, :2], beta[:1, :, :2])

    cu = torch.tensor([0, 8, 16], device=q.device, dtype=torch.long)
    with pytest.raises(ValueError, match="batch size is expected to be 1"):
        flag_attn.chunk_triadic_gdn(q, k, v, k2, q2, g, beta, cu_seqlens=cu)

    h0_bad = torch.zeros(3, 4, 4, 64, 64, device=q.device, dtype=torch.float32)
    with pytest.raises(ValueError, match="number of initial states"):
        flag_attn.chunk_triadic_gdn(
            q[:1], k[:1], v[:1], k2[:1], q2[:1], g[:1], beta[:1], initial_state=h0_bad, cu_seqlens=cu
        )
