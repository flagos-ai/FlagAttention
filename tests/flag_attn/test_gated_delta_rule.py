# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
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

"""Representative chunk GDN prefill correctness cases."""

import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from flag_attn import chunk_gated_delta_rule, chunk_gated_delta_rule_fwd
from flag_attn.testing import backend as test_backend


def rms_close(actual, expected):
    assert torch.isfinite(actual).all()
    error = (actual.float() - expected.float()).square().mean().sqrt()
    assert error / (expected.float().square().mean().sqrt() + 1e-8) < 0.01


@contextmanager
def _record_calls():
    """Observe automatic dispatch without importing or selecting a backend."""
    calls = set()
    previous = sys.getprofile()

    def record(frame, event, arg):
        if event == "call":
            calls.add((frame.f_globals.get("__name__", ""), frame.f_code.co_name))

    sys.setprofile(record)
    try:
        yield calls
    finally:
        sys.setprofile(previous)


def _chunk_reference(q, k, v, g, beta, scale, initial_state=None, cu_seqlens=None, normalize=False):
    """Independent FP32 token recurrence; state layout is [N, H, K, V]."""
    q, k, v, g, beta = [x.float() for x in (q, k, v, g, beta)]
    if normalize:
        q = torch.nn.functional.normalize(q, dim=-1, eps=1e-6)
        k = torch.nn.functional.normalize(k, dim=-1, eps=1e-6)
    B, T, Hg, K = q.shape
    H, V = v.shape[2:]
    q, k = [x.repeat_interleave(H // Hg, dim=2) for x in (q, k)]
    out = torch.empty_like(v)
    if cu_seqlens is None:
        state = torch.zeros(B, H, K, V, device=q.device) if initial_state is None else initial_state.float().clone()
        for t in range(T):
            state *= g[:, t].exp()[..., None, None]
            delta = (v[:, t] - (state * k[:, t, :, :, None]).sum(-2)) * beta[:, t, :, None]
            state += k[:, t, :, :, None] * delta[:, :, None, :]
            out[:, t] = (state * q[:, t, :, :, None]).sum(-2) * scale
        return out, state
    offsets = cu_seqlens.cpu().tolist()
    states = []
    for n, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        o, state = _chunk_reference(
            q[:, begin:end],
            k[:, begin:end],
            v[:, begin:end],
            g[:, begin:end],
            beta[:, begin:end],
            scale,
            None if initial_state is None else initial_state[n : n + 1],
        )
        out[:, begin:end] = o
        states.append(state)
    return out, torch.cat(states)


def _chunk_inputs(shape, dtype, *, fp32_gates=False):
    B, T, Hg, H, K, V = shape
    torch.manual_seed(42)
    q, k = [torch.randn(B, T, Hg, K, device=test_backend.device, dtype=dtype) / K**0.5 for _ in range(2)]
    v = torch.randn(B, T, H, V, device=test_backend.device, dtype=dtype)
    gate_dtype = torch.float32 if fp32_gates else dtype
    g = -torch.rand(B, T, H, device=test_backend.device, dtype=gate_dtype) * 0.1
    beta = torch.rand_like(g).sigmoid()
    return q, k, v, g, beta


@pytest.mark.chunk_gated_delta_rule
@pytest.mark.skipif(not test_backend.is_available(), reason="requires an accelerator")
@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        ((1, 64, 2, 2, 64, 64), torch.float16),
        ((1, 65, 2, 4, 64, 32), torch.bfloat16),
        ((2, 512, 4, 8, 128, 128), torch.bfloat16),
    ],
)
@torch.inference_mode()
def test_prefill_accuracy(shape, dtype):
    q, k, v, g, beta = _chunk_inputs(shape, dtype)
    scale = q.shape[-1] ** -0.5
    expected_o, expected_state = _chunk_reference(q, k, v, g, beta, scale)
    o, state = chunk_gated_delta_rule(q, k, v, beta, g, scale=scale, head_first=False, output_final_state=True)
    assert o.shape == expected_o.shape and state.shape == expected_state.shape
    rms_close(o, expected_o)
    rms_close(state, expected_state)


@pytest.mark.chunk_gated_delta_rule
@pytest.mark.skipif(not test_backend.is_available(), reason="requires an accelerator")
class TestChunkGatedDeltaRule:
    @torch.inference_mode()
    def test_ppu_fp16_residual_overflow(self):
        if test_backend.runtime.device.vendor_name != "thead":
            pytest.skip("T-Head fused W/U and state update")
        k = torch.zeros((2, 192, 8, 64), device=test_backend.device, dtype=torch.float16)
        k[..., 0] = 1
        v = torch.zeros_like(k)
        g = k.new_zeros(k.shape[:-1])
        beta = torch.zeros_like(g)
        # Chunk 2 starts at +40000. Its raw residual reaches -80000 at
        # token 65, but the preceding reset keeps the solved update at -40000.
        beta[:, 63:66] = 1
        v[:, 63] = 40000
        v[:, 65] = -40000
        expected = _chunk_reference(k, k, v, g, beta, 64**-0.5)
        out, state = chunk_gated_delta_rule(k, k, v, beta, g, head_first=False, output_final_state=True)
        rms_close(out, expected[0])
        rms_close(state, expected[1])

    @torch.inference_mode()
    def test_layout_normalization_and_varlen(self):
        dtype = torch.bfloat16
        q, k, v, g, beta = _chunk_inputs((1, 193, 2, 6, 64, 80), dtype)
        cu = torch.tensor([0, 1, 64, 129, 193], device=q.device, dtype=torch.long)
        initial = torch.randn(4, 6, 64, 80, device=q.device, dtype=dtype) * 0.01
        original = initial.clone()
        expected = _chunk_reference(q, k, v, g, beta, 0.2, initial, cu, normalize=True)
        inputs = []
        for x in (q, k, v, beta, g):
            padded = torch.empty((*x.shape[:-1], x.shape[-1] * 2), device=x.device, dtype=x.dtype)
            padded[..., ::2] = x
            x = padded[..., ::2]
            inputs.append(x.transpose(1, 2))
        o, state = chunk_gated_delta_rule(
            *inputs,
            head_first=True,
            scale=0.2,
            initial_state=initial,
            output_final_state=True,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
        )
        rms_close(o.transpose(1, 2), expected[0])
        rms_close(state, expected[1])
        assert torch.equal(initial, original)

    @torch.inference_mode()
    def test_prefill_and_automatic_dispatch(self):
        shape = (1, 2048, 8, 32, 128, 128)
        dtype = torch.bfloat16
        q, k, v, g, beta = _chunk_inputs(shape, dtype)
        expected = _chunk_reference(q, k, v, g, beta, shape[-2] ** -0.5)
        with _record_calls() as calls:
            actual = chunk_gated_delta_rule(q, k, v, beta, g, head_first=False, output_final_state=True)
        for a, e in zip(actual, expected):
            rms_close(a, e)
        generic = os.environ.get("FLAG_ATTN_FORCE_GENERIC", "0").lower() in {"1", "true", "yes", "on"}
        if generic:
            assert not any("runtime.backend" in module for module, name in calls if "gated_delta" in module)
        elif test_backend.is_nvidia() and torch.cuda.get_device_capability()[0] == 9:
            from flag_attn.utils import has_triton_tle

            if has_triton_tle(3, 6, 0):
                assert any("._nvidia.hopper.gated_delta_rule" in module for module, name in calls)
                if shape[-2:] == (128, 128) and os.environ.get("FLAG_ATTN_GDN_RECOMPUTE_SUPPRESS_LEVEL", "0") != "3":
                    assert any(name == "_tle_chunk_gated_delta_rule_fwd" for module, name in calls)
        raw = chunk_gated_delta_rule_fwd(q, k, v, g, beta, shape[-2] ** -0.5, None, True)
        rms_close(raw[1], expected[0])
        rms_close(raw[3], expected[1])


@pytest.mark.chunk_gated_delta_rule
def test_portable_import_without_tle():
    import subprocess

    script = """
import importlib.abc
import os
import sys
os.environ['FLAG_ATTN_FORCE_GENERIC'] = '1'
class NoTLE(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('triton.experimental.tle'):
            raise ModuleNotFoundError(fullname, name=fullname)
sys.meta_path.insert(0, NoTLE())
import flag_attn
for name in ('chunk_gated_delta_rule', 'chunk_gated_delta_rule_fwd',
             'fused_recurrent_gated_delta_rule_fwd',
             'fused_recurrent_gated_delta_rule_packed_decode'):
    fn = getattr(flag_attn, name)
    assert fn.__module__.startswith('flag_attn.FLA.gated_delta_rule'), fn.__module__
assert not any('triton.experimental.tle' in name for name in sys.modules)
"""
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join([src_dir, pythonpath]) if pythonpath else src_dir
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=60)
