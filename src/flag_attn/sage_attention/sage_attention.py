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

"""SageAttention for block- and token-quantized HND tensors."""

import math

import torch

from .native.dequant import dequant_per_token_i8, quant_per_token
from .native.quantization import KEY_SCALE_BLOCK, QUERY_SCALE_BLOCK, dequantize, scale_shape

_BACKENDS = ("auto", "triton", "tle")

__all__ = ["sage_attention", "dequant_per_token_i8", "quant_per_token"]


def _sdpa(query, key, value, causal, scale=None):
    kwargs = {"is_causal": causal, "scale": scale}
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


def _block_attention(q, k, v, q_scale, k_scale, output_dtype, backend):
    if q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:] or k.shape != v.shape:
        raise ValueError("expected matching batch, sequence, and head dimensions for causal HND tensors")
    if not k.shape[1] or not q.shape[1] or q.shape[1] % k.shape[1]:
        raise ValueError("query head count must be a positive multiple of the key head count")
    if not q.shape[2]:
        raise ValueError("causal attention requires a nonempty sequence")
    if q.dtype != torch.int8 or k.dtype != torch.int8:
        raise TypeError("block-quantized Q and K must be int8")
    if q_scale.dtype != torch.float32 or k_scale.dtype != torch.float32:
        raise TypeError("block-quantization scales must be float32")
    if any(tensor.device != q.device for tensor in (k, v, q_scale, k_scale)):
        raise ValueError("Q, K, V, and scales must be on the same device")
    if q.device.type == "npu" and backend != "triton":
        from .ascend import r10

        if r10.is_available(q):
            return r10.forward(q, k, v, q_scale, k_scale, output_dtype)
    query = dequantize(q, q_scale, QUERY_SCALE_BLOCK, v.dtype)
    key = dequantize(k, k_scale, KEY_SCALE_BLOCK, v.dtype)
    # The block quantizer includes the original attention scale and log2(e).
    return _sdpa(query, key, v, causal=True, scale=math.log(2)).to(output_dtype)


def sage_attention(q, k, v, q_scale, k_scale, *, causal=True, is_causal=None,
                   output_dtype=None, backend=None, **_):
    """Return causal attention over quantized Q and K in HND layout.

    Use quant_per_block for the fused Ascend path. If TLE is unavailable, the
    block path dequantizes into framework SDPA. One scale per token continues
    to use the existing per-token path.
    """
    if is_causal is not None:
        causal = bool(is_causal)
    if backend is not None and backend not in _BACKENDS:
        raise ValueError(f"unknown backend {backend!r}, expected one of {_BACKENDS}")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Q, K, and V must be four-dimensional HND tensors")
    if q_scale.shape == scale_shape(q, QUERY_SCALE_BLOCK) and k_scale.shape == scale_shape(k, KEY_SCALE_BLOCK):
        if not causal:
            raise ValueError("block-quantized SageAttention requires causal attention")
        return _block_attention(q, k, v, q_scale, k_scale, output_dtype or v.dtype, backend or "auto")
    if q_scale.shape != q.shape[:-1] or k_scale.shape != k.shape[:-1]:
        raise ValueError("expected block scales for both Q and K or token scales for both")
    backend = backend or "triton"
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
