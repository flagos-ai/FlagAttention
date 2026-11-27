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

"""SageAttention: int8 quantised Q/K with per-token scales and fp16 V.

The quantised tensors stay in int8 in device memory (half the Q/K traffic), are
dequantised on the fly by a fused Triton pass, and the attention core is the
platform implementation. On Ascend the platform implementation is
aclnnFlashAttention, which is reached through ``scaled_dot_product_attention``
and is also the reference baseline used in the benchmarks.
"""

import torch

from .native.dequant import dequant_per_token_i8, quant_per_token

_BACKENDS = ("auto", "triton", "tle")

__all__ = ["sage_attention", "dequant_per_token_i8", "quant_per_token"]


def _sdpa(query, key, value, causal):
    kwargs = {"is_causal": causal}
    if query.shape[1] != key.shape[1]:
        try:
            return torch.nn.functional.scaled_dot_product_attention(
                query, key, value, enable_gqa=True, **kwargs
            )
        except TypeError:
            groups = query.shape[1] // key.shape[1]
            key = key.repeat_interleave(groups, dim=1)
            value = value.repeat_interleave(groups, dim=1)
    return torch.nn.functional.scaled_dot_product_attention(query, key, value, **kwargs)


def sage_attention(q, k, v, q_scale, k_scale, *, causal=False, is_causal=None,
                   output_dtype=None, backend="triton", **_):
    """Attention over int8 Q/K with per-token scales and fp16 V.

    Args:
        q: int8 query tensor of shape (batch, heads, seq, dim).
        k: int8 key tensor of shape (batch, kv_heads, seq, dim).
        v: fp16 value tensor of shape (batch, kv_heads, seq, dim).
        q_scale: fp32 per-token query scales of shape (batch, heads, seq).
        k_scale: fp32 per-token key scales of shape (batch, kv_heads, seq).
        causal: apply a causal mask.
        is_causal: alias of ``causal`` kept for API compatibility.
        output_dtype: optional cast of the result.
        backend: ``"triton"`` (default, backend neutral), ``"tle"`` (AscendC
            kernel driven through TLE-raw, experimental) or ``"auto"``.

    Returns:
        The attention output, fp16 unless ``output_dtype`` is given.
    """
    if is_causal is not None:
        causal = bool(is_causal)
    if backend not in _BACKENDS:
        raise ValueError(f"unknown backend {backend!r}, expected one of {_BACKENDS}")
    dequant = dequant_per_token_i8
    if backend in ("auto", "tle"):
        try:
            from .ascend import HAS_TLE_DEQUANT, dequant_per_token_i8_tle

            if HAS_TLE_DEQUANT and q.shape[-1] == 128 and q.shape[2] % 128 == 0:
                dequant = dequant_per_token_i8_tle
            elif backend == "tle":
                raise RuntimeError("the TLE-raw dequantisation kernel is unavailable")
        except ImportError:
            if backend == "tle":
                raise
    query = dequant(q, q_scale)
    key = dequant(k, k_scale)
    if query.dtype != v.dtype:
        query = query.to(v.dtype)
        key = key.to(v.dtype)
    out = _sdpa(query, key, v, causal)
    if output_dtype is not None and out.dtype != output_dtype:
        out = out.to(output_dtype)
    return out
