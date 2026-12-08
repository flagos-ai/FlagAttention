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

"""Correctness tests for PaTH Attention (`parallel_path_attn`)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import flag_attn
from flag_attn.FLA.path_attn import naive_path_attn
from flag_attn.runtime.backend import resolve_operator
from flag_attn.testing import backend as test_backend

pytestmark = [
    pytest.mark.parallel_path_attn,
    pytest.mark.skipif(
        not test_backend.supports_operator("parallel_path_attn"),
        reason=test_backend.skip_reason("parallel_path_attn"),
    ),
]


def _assert_close(name: str, ref: torch.Tensor, actual: torch.Tensor, ratio: float) -> None:
    assert actual.shape == ref.shape, f"{name}: shape mismatch {actual.shape} != {ref.shape}"
    assert torch.isfinite(actual).all(), f"{name}: non-finite values detected"
    diff = (ref.float() - actual.float()).abs()
    denom = ref.float().abs().max().clamp_min(1e-6)
    rel_max = (diff.max() / denom).item()
    rms_ref = ref.float().square().mean().sqrt().clamp_min(1e-6)
    rms_err = diff.square().mean().sqrt()
    rel_rms = (rms_err / rms_ref).item()
    assert rel_rms <= ratio, (
        f"{name}: rel_rms={rel_rms:.6f} > {ratio}, rel_max={rel_max:.6f}, max_abs={diff.max().item():.6f}"
    )


def _make_inputs(
    B: int,
    T: int,
    H: int,
    HQ: int,
    D: int,
    dtype: torch.dtype,
    *,
    use_forget_gate: bool = True,
    requires_grad: bool = False,
    seed: int = 42,
):
    device = test_backend.device
    torch.manual_seed(seed)
    q = torch.randn((B, T, HQ, D), dtype=dtype, device=device)
    k = torch.randn((B, T, H, D), dtype=dtype, device=device)
    v = torch.randn((B, T, H, D), dtype=dtype, device=device)
    w = F.normalize(torch.randn((B, T, H, D), dtype=torch.float32, device=device), dim=-1, p=2)
    beta = torch.empty((B, T, H), dtype=torch.float32, device=device).uniform_(1.5, 2.0)
    g = (
        torch.empty((B, T, HQ), dtype=torch.float32, device=device).uniform_(0.95, 1.0).log()
        if use_forget_gate
        else None
    )
    if requires_grad:
        q = q.detach().requires_grad_(True)
        k = k.detach().requires_grad_(True)
        v = v.detach().requires_grad_(True)
        w = w.detach().requires_grad_(True)
        beta = beta.detach().requires_grad_(True)
        if g is not None:
            g = g.detach().requires_grad_(True)
    return q, k, v, w, beta, g


def test_parallel_path_attn_public_export():
    assert "parallel_path_attn" in flag_attn.__all__
    assert callable(flag_attn.parallel_path_attn)
    assert flag_attn.parallel_path_attn is resolve_operator(
        "parallel_path_attn", "flag_attn.FLA.path_attn.parallel", "parallel_path_attn"
    )


@pytest.mark.parametrize(
    ("B", "T", "H", "HQ", "D", "use_forget_gate", "dtype"),
    [
        pytest.param(2, 62, 2, 8, 128, True, torch.bfloat16, id="B2-T62-GQA-D128-g1-bf16"),
        pytest.param(2, 128, 2, 4, 64, False, torch.bfloat16, id="B2-T128-GQA-D64-g0-bf16"),
        pytest.param(2, 512, 2, 8, 128, True, torch.bfloat16, id="B2-T512-GQA-D128-g1-bf16"),
        pytest.param(2, 600, 4, 4, 64, True, torch.bfloat16, id="B2-T600-MHA-D64-g1-bf16"),
        pytest.param(1, 1024, 2, 8, 128, False, torch.bfloat16, id="B1-T1024-GQA-D128-g0-bf16"),
        pytest.param(1, 1024, 2, 8, 64, True, torch.float16, id="B1-T1024-GQA-D64-g1-fp16"),
        pytest.param(1, 1024, 2, 8, 128, True, torch.float16, id="B1-T1024-GQA-D128-g1-fp16"),
        pytest.param(1, 300, 2, 4, 32, True, torch.bfloat16, id="B1-T300-GQA-D32-g1-bf16"),
    ],
)
def test_parallel_path_attn_fwd_bwd(B, T, H, HQ, D, use_forget_gate, dtype):
    q, k, v, w, beta, g = _make_inputs(B, T, H, HQ, D, dtype, use_forget_gate=use_forget_gate, requires_grad=True)
    scale = D**-0.5
    do = torch.randn_like(q)

    ref = naive_path_attn(q, k, v, w, beta, g, scale)
    ref.backward(do)
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_dw, w.grad = w.grad.clone(), None
    ref_db, beta.grad = beta.grad.clone(), None
    ref_dg = None
    if use_forget_gate:
        ref_dg, g.grad = g.grad.clone(), None

    out, k_cache = flag_attn.parallel_path_attn(q=q, k=k, v=v, w=w, beta=beta, g=g, scale=scale)
    assert k_cache is None
    out.backward(do)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_dw, w.grad = w.grad.clone(), None
    tri_db, beta.grad = beta.grad.clone(), None
    tri_dg = None
    if use_forget_gate:
        tri_dg, g.grad = g.grad.clone(), None

    tol_o = 0.015 if dtype == torch.bfloat16 else 0.005
    tol_qkv = 0.025 if dtype == torch.bfloat16 else 0.01
    tol_wb = 0.04 if dtype == torch.bfloat16 else 0.02
    _assert_close("o", ref, out, tol_o)
    _assert_close("dq", ref_dq, tri_dq, tol_qkv)
    _assert_close("dk", ref_dk, tri_dk, tol_qkv)
    _assert_close("dv", ref_dv, tri_dv, tol_qkv)
    _assert_close("dw", ref_dw, tri_dw, tol_wb)
    _assert_close("dbeta", ref_db, tri_db, tol_wb)
    if use_forget_gate:
        _assert_close("dg", ref_dg, tri_dg, tol_wb)


@pytest.mark.parametrize(
    ("H", "HQ", "D", "use_forget_gate", "cu_seqlens", "dtype"),
    [
        pytest.param(2, 4, 128, False, [0, 15, 333, 1024], torch.float16, id="varlen-D128-g0-fp16"),
        pytest.param(2, 4, 128, True, [0, 15, 333, 1024], torch.float16, id="varlen-D128-g1-fp16"),
        pytest.param(2, 8, 64, True, [0, 62, 189, 777], torch.bfloat16, id="varlen-D64-g1-bf16"),
        pytest.param(2, 8, 128, True, [0, 128, 640, 1200], torch.bfloat16, id="varlen-D128-g1-bf16"),
    ],
)
def test_parallel_path_attn_varlen(H, HQ, D, use_forget_gate, cu_seqlens, dtype):
    T = cu_seqlens[-1]
    cu = torch.tensor(cu_seqlens, dtype=torch.int32, device=test_backend.device)
    q, k, v, w, beta, g = _make_inputs(1, T, H, HQ, D, dtype, use_forget_gate=use_forget_gate, requires_grad=True)
    scale = D**-0.5
    do = torch.randn_like(q)

    ref_chunks = []
    for bos, eos in zip(cu_seqlens[:-1], cu_seqlens[1:]):
        g_seg = None if g is None else g[:, bos:eos]
        ref_chunks.append(naive_path_attn(q[:, bos:eos], k[:, bos:eos], v[:, bos:eos], w[:, bos:eos], beta[:, bos:eos], g_seg, scale))
    ref = torch.cat(ref_chunks, dim=1)
    ref.backward(do)
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_dw, w.grad = w.grad.clone(), None
    ref_db, beta.grad = beta.grad.clone(), None
    ref_dg = None
    if use_forget_gate:
        ref_dg, g.grad = g.grad.clone(), None

    out, k_cache = flag_attn.parallel_path_attn(q=q, k=k, v=v, w=w, beta=beta, g=g, scale=scale, cu_seqlens=cu)
    assert k_cache is None
    out.backward(do)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_dw, w.grad = w.grad.clone(), None
    tri_db, beta.grad = beta.grad.clone(), None
    tri_dg = None
    if use_forget_gate:
        tri_dg, g.grad = g.grad.clone(), None

    tol_o = 0.015 if dtype == torch.bfloat16 else 0.005
    tol_qkv = 0.025 if dtype == torch.bfloat16 else 0.01
    tol_wb = 0.04 if dtype == torch.bfloat16 else 0.02
    _assert_close("o", ref, out, tol_o)
    _assert_close("dq", ref_dq, tri_dq, tol_qkv)
    _assert_close("dk", ref_dk, tri_dk, tol_qkv)
    _assert_close("dv", ref_dv, tri_dv, tol_qkv)
    _assert_close("dw", ref_dw, tri_dw, tol_wb)
    _assert_close("dbeta", ref_db, tri_db, tol_wb)
    if use_forget_gate:
        _assert_close("dg", ref_dg, tri_dg, tol_wb)


@pytest.mark.parametrize(
    ("B", "T", "H", "HQ", "D", "dtype"),
    [
        pytest.param(2, 512, 2, 8, 128, torch.bfloat16, id="cache-B2-T512-D128-bf16"),
        pytest.param(1, 700, 4, 8, 64, torch.float16, id="cache-B1-T700-D64-fp16"),
    ],
)
@torch.inference_mode()
def test_parallel_path_attn_use_cache(B, T, H, HQ, D, dtype):
    q, k, v, w, beta, g = _make_inputs(B, T, H, HQ, D, dtype, use_forget_gate=True)
    scale = D**-0.5
    ref_o, ref_k_cache = naive_path_attn(q, k, v, w, beta, g, scale, use_cache=True)
    out, k_cache = flag_attn.parallel_path_attn(q=q, k=k, v=v, w=w, beta=beta, g=g, scale=scale, use_cache=True)
    assert k_cache is not None
    tol = 0.02 if dtype == torch.bfloat16 else 0.008
    _assert_close("o", ref_o, out, tol)
    _assert_close("k_cache", ref_k_cache, k_cache, tol)


@torch.inference_mode()
def test_parallel_path_attn_varlen_use_cache():
    cu_list = [0, 70, 320, 640]
    T = cu_list[-1]
    cu = torch.tensor(cu_list, dtype=torch.int32, device=test_backend.device)
    q, k, v, w, beta, g = _make_inputs(1, T, 2, 4, 64, torch.float16, use_forget_gate=True)
    scale = 64**-0.5
    ref_o_list, ref_kc_list = [], []
    for bos, eos in zip(cu_list[:-1], cu_list[1:]):
        ro, rkc = naive_path_attn(
            q[:, bos:eos], k[:, bos:eos], v[:, bos:eos], w[:, bos:eos], beta[:, bos:eos], g[:, bos:eos], scale, use_cache=True
        )
        ref_o_list.append(ro)
        ref_kc_list.append(rkc)
    ref_o = torch.cat(ref_o_list, dim=1)
    ref_kc = torch.cat(ref_kc_list, dim=1)
    out, kc = flag_attn.parallel_path_attn(q=q, k=k, v=v, w=w, beta=beta, g=g, scale=scale, cu_seqlens=cu, use_cache=True)
    assert kc is not None
    _assert_close("o", ref_o, out, 0.008)
    _assert_close("k_cache", ref_kc, kc, 0.008)


def test_parallel_path_attn_invalid_args():
    q, k, v, w, beta, g = _make_inputs(2, 64, 2, 4, 64, torch.bfloat16)
    with pytest.raises(ValueError, match="batch size"):
        cu = torch.tensor([0, 32, 64], dtype=torch.int32, device=q.device)
        flag_attn.parallel_path_attn(q, k, v, w, beta, g, cu_seqlens=cu)
    with pytest.raises(ValueError, match="float32"):
        flag_attn.parallel_path_attn(q, k, v, w.to(torch.bfloat16), beta, g)
    with pytest.raises(ValueError, match="head_dim"):
        q_bad = torch.randn((1, 64, 4, 48), dtype=torch.bfloat16, device=q.device)
        k_bad = torch.randn((1, 64, 2, 48), dtype=torch.bfloat16, device=q.device)
        w_bad = torch.randn((1, 64, 2, 48), dtype=torch.float32, device=q.device)
        flag_attn.parallel_path_attn(q_bad, k_bad, v[:1], w_bad, beta[:1], g[:1])
    with pytest.raises(ValueError, match="divisible"):
        q_bad = torch.randn((2, 64, 5, 64), dtype=torch.bfloat16, device=q.device)
        flag_attn.parallel_path_attn(q_bad, k, v, w, beta, None)
