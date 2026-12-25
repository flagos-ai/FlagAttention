# Copyright 2024 SageAttention Team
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

import torch
import torch.nn.functional as F
import torch_npu

QUERY_SCALE_BLOCK = 128
KEY_SCALE_BLOCK = 64


def _quantize(x, block_size, sm_scale):
    batch, heads, seq_len, head_dim = x.shape
    blocks = (seq_len + block_size - 1) // block_size
    padded_len = blocks * block_size
    if padded_len != seq_len:
        x = F.pad(x, (0, 0, 0, padded_len - seq_len))
    # Each row is a quantization block with its own FP32 scale.
    x = x.reshape(batch * heads * blocks, block_size * head_dim)
    amax = torch.linalg.vector_norm(x, ord=float("inf"), dim=1)
    scale = (amax.float() * abs(sm_scale)).clamp_min(1e-8) / 127.0
    if sm_scale != 1.0 or x.dtype != torch.float16:
        # A 1-D FP32 multiplier promotes the product without a full-size cast of x.
        x = x * scale.new_full((1,), sm_scale)
    x_int8 = torch_npu.npu_quantize(x, scale, None, torch.qint8, axis=0, div_mode=True)
    return x_int8.view(batch, heads, padded_len, head_dim)[..., :seq_len, :], scale.view(batch, heads, blocks)


def quant_per_block_int8(
    q,
    k,
    km=None,
    BLKQ=QUERY_SCALE_BLOCK,
    BLKK=KEY_SCALE_BLOCK,
    sm_scale=None,
    tensor_layout="HND",
):
    if tensor_layout == "HND":
        q_hnd, k_hnd = q, k
        restore = False
    elif tensor_layout == "NHD":
        q_hnd, k_hnd = q.transpose(1, 2), k.transpose(1, 2)
        restore = True
    else:
        raise ValueError(f"Unknown tensor layout: {tensor_layout}")
    if BLKQ <= 0 or BLKK <= 0:
        raise ValueError("BLKQ and BLKK must be positive")
    if q_hnd.shape[-1] != k_hnd.shape[-1]:
        raise ValueError("q and k must have the same head dimension")
    if (
        tensor_layout == "HND"
        and q.ndim == k.ndim == 4
        and km is None
        and sm_scale is None
        and (BLKQ, BLKK) == (QUERY_SCALE_BLOCK, KEY_SCALE_BLOCK)
        and q.dtype == k.dtype == torch.float16
        and q.shape[-1] == 128
        and q.shape[2] % BLKQ == 0
        and k.shape[2] % BLKK == 0
        and q.numel()
        and k.numel()
        and q.device == k.device
        and q.is_contiguous()
        and k.is_contiguous()
    ):
        from ..sage import device_properties

        props = device_properties(q.device)
        if props is not None:
            from ..sage.quant import quant_pair

            with torch.npu.device(q.device):
                return quant_pair(q, k, q.shape[-1] ** -0.5 * 1.44269504, props.vector_core_num)

    if sm_scale is None:
        sm_scale = q_hnd.shape[-1] ** -0.5
    if km is not None:
        if tensor_layout == "NHD" and km.ndim == 3:
            km = km.transpose(1, 2)
        k_hnd = k_hnd - km
    q_int8, q_scale = _quantize(q_hnd, BLKQ, sm_scale * 1.44269504)
    k_int8, k_scale = _quantize(k_hnd, BLKK, 1.0)
    if restore:
        q_int8 = q_int8.transpose(1, 2)
        k_int8 = k_int8.transpose(1, 2)
    return q_int8, q_scale, k_int8, k_scale
