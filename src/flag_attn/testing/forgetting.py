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

"""Shared Forgetting Attention inputs, ACP adapter and bitwise checks."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

import flag_attn
from flag_attn.testing import backend as test_backend


@dataclass(frozen=True)
class ForgettingCase:
    id: str
    batch: int
    query_len: int
    kv_len: int
    query_heads: int
    kv_heads: int
    head_dim: int
    dtype: str
    scale: float

    @property
    def shape(self):
        return self.batch, self.query_len, self.kv_len, self.query_heads, self.kv_heads, self.head_dim

    @property
    def reference_kind(self):
        native = self.head_dim in (16, 32, 64, 128) and self.query_heads == self.kv_heads
        return "native" if native else "adapted"


def case_id(case):
    return f"{case.id}-{case.dtype}-{case.reference_kind}"


def make_inputs(case, seed=0):
    device = test_backend.device
    generator = torch.Generator(device=device).manual_seed(seed)
    b, m, n, hq, hkv, d = case.shape
    dtype = getattr(torch, case.dtype)
    q = torch.randn((b, m, hq, d), device=device, dtype=dtype, generator=generator)
    k = torch.randn((b, n, hkv, d), device=device, dtype=dtype, generator=generator)
    v = torch.randn((b, n, hkv, d), device=device, dtype=dtype, generator=generator)
    gate = F.logsigmoid(
        torch.empty((b, n, hq), device=device, dtype=torch.float32)
        .uniform_(0.0, 10.0, generator=generator)
    )
    return q, k, v, gate


def call_optimized(inputs, case, threshold=-10.0, scale=None):
    return flag_attn.parallel_forgetting_attn(
        *inputs,
        head_first=False,
        seq_start=None,
        sm_scale=case.scale if scale is None else scale,
        adaptive_threshold=threshold,
    )


def call_official(inputs, case, threshold=-10.0, scale=None):
    q, k, v, gate = inputs
    # Include padding, GQA expansion and cropping in the measured ACP call.
    d = case.head_dim
    padded = 1 << (d - 1).bit_length()
    if d != padded:
        q, k, v = (F.pad(t, (0, padded - d)) for t in (q, k, v))
    groups = case.query_heads // case.kv_heads
    if groups != 1:
        k, v = (t.repeat_interleave(groups, dim=2) for t in (k, v))
    out = flag_attn.naive_forgetting_attention(
        q, k, v, gate,
        head_first=False,
        seq_start=None,
        sm_scale=case.scale if scale is None else scale,
        adaptive_threshold=threshold,
    )
    return out if d == padded else out[..., :d].contiguous()


def assert_bitwise(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.isfinite(actual).all().item(), "non-finite optimized output"
    assert torch.isfinite(expected).all().item(), "non-finite reference output"
    assert torch.equal(actual.contiguous().view(torch.int16),
                       expected.contiguous().view(torch.int16)), (
        f"outputs differ; max_abs={(actual.float() - expected.float()).abs().max().item()}"
    )
