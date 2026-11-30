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

"""Block quantization shared by the fused and framework SageAttention paths."""

import math

import torch
import torch.nn.functional as F


QUERY_SCALE_BLOCK = 128
KEY_SCALE_BLOCK = 64


def scale_shape(tensor, block_size):
    batch, heads, length, _ = tensor.shape
    return batch, heads, (length + block_size - 1) // block_size


def _quantize(tensor, block_size, multiplier):
    batch, heads, length, width = tensor.shape
    _, _, blocks = scale_shape(tensor, block_size)
    padded_length = blocks * block_size
    if padded_length != length:
        tensor = F.pad(tensor, (0, 0, 0, padded_length - length))
    block = (tensor.float() * multiplier).reshape(batch, heads, blocks, block_size, width)
    scale = block.abs().amax(dim=(-1, -2)).clamp_min(1e-8) / 127.0
    quantized = (block / scale[..., None, None]).round().clamp(-128, 127).to(torch.int8)
    return quantized.reshape(batch, heads, padded_length, width)[:, :, :length], scale


def quant_per_block(query, key):
    """Quantize HND Q and K for SageAttention with 128- and 64-token blocks."""
    if query.ndim != 4 or key.ndim != 4 or query.shape[-1] != key.shape[-1]:
        raise ValueError("expected HND query and key with the same head dimension")
    q_int8, q_scale = _quantize(query, QUERY_SCALE_BLOCK, math.log2(math.e) / math.sqrt(query.shape[-1]))
    k_int8, k_scale = _quantize(key, KEY_SCALE_BLOCK, 1.0)
    return q_int8, q_scale, k_int8, k_scale


def dequantize(tensor, scale, block_size, dtype):
    """Dequantize using one scale per sequence block."""
    rows = scale.repeat_interleave(block_size, dim=-1)[..., :tensor.shape[2]]
    return (tensor.float() * rows[..., None]).to(dtype)
