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

"""CUDA baseline collection contract for chunk_gated_delta_product."""

from __future__ import annotations

import torch
import torch.nn.functional as F

OP_NAME = "chunk_gated_delta_product"
DTYPES = [torch.float16, torch.bfloat16]
IS_INPLACE = False

# (B, T, H, K, V, num_householder)
SHAPES = (
    (1, 2048, 8, 64, 64, 2),
    (2, 1024, 16, 128, 128, 2),
    (2, 2048, 16, 128, 128, 2),
    (1, 4096, 8, 128, 128, 2),
    (2, 1024, 8, 64, 64, 4),
    (1, 2048, 8, 128, 128, 4),
)


def native():
    try:
        from fla.ops.gated_delta_product import chunk_gated_delta_product
    except (ImportError, OSError):
        return None
    return chunk_gated_delta_product


def grid():
    return list(SHAPES)


def build_inputs(binding, dtype, device):
    b, t, h, k_size, v_size, n_h = binding
    torch.manual_seed(42)
    q = F.normalize(torch.randn(b, t, h, k_size, device=device, dtype=torch.float32), dim=-1).to(dtype)
    k = F.normalize(torch.randn(b, t * n_h, h, k_size, device=device, dtype=torch.float32), dim=-1).to(dtype)
    v = torch.randn(b, t * n_h, h, v_size, device=device, dtype=dtype)
    g = F.logsigmoid(torch.randn(b, t, h, device=device, dtype=torch.float32) + 2.0).to(dtype)
    beta = torch.rand(b, t * n_h, h, device=device, dtype=dtype).sigmoid()
    return (q, k, v, g, beta, n_h), {
        "scale": k_size**-0.5,
        "output_final_state": True,
    }


def key_shape(binding):
    return list(binding)


def config(binding, dtype):
    b, t, h, k_size, v_size, n_h = binding

    def tensor(shape):
        return {"shape": shape, "dtype": str(dtype)}

    return {
        "op": OP_NAME,
        "dtype": str(dtype),
        "dims": dict(zip(("B", "T", "H", "K", "V", "num_householder"), binding)),
        "inputs": {
            "q": tensor([b, t, h, k_size]),
            "k": tensor([b, t * n_h, h, k_size]),
            "v": tensor([b, t * n_h, h, v_size]),
            "g": tensor([b, t, h]),
            "beta": tensor([b, t * n_h, h]),
            "num_householder": {"scalar": n_h},
            "scale": {"scalar": k_size**-0.5},
            "output_final_state": {"scalar": True},
        },
        "outputs": {
            "output": tensor([b, t, h, v_size]),
            "final_state": {
                "shape": [b, h, k_size, v_size],
                "dtype": str(torch.float32),
            },
        },
        "mutation": "none",
        "graph": False,
    }
