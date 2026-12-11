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

"""CUDA FLA forward baseline for fused_recurrent_gka (decode)."""

import math

import torch
import torch.nn.functional as F

OP_NAME = "fused_recurrent_gka"
DTYPES = [torch.bfloat16]
IS_INPLACE = False

SHAPES = (
    (1, 1, 16, 128, 128),
    (8, 1, 16, 128, 128),
    (32, 1, 16, 128, 128),
    (64, 1, 16, 128, 128),
    (32, 1, 16, 64, 64),
)


def native():
    try:
        from fla.ops.gka import fused_recurrent_gka
    except (ImportError, OSError):
        return None
    return fused_recurrent_gka


def grid():
    return list(SHAPES)


def build_inputs(binding, dtype, device):
    b, t, h, k_dim, v_dim = binding
    torch.manual_seed(42)
    q = F.normalize(torch.randn(b, t, h, k_dim, device=device, dtype=torch.float32), dim=-1).to(dtype)
    k = F.normalize(torch.randn(b, t, h, k_dim, device=device, dtype=torch.float32), dim=-1).to(dtype)
    v = (torch.randn(b, t, h, v_dim, device=device, dtype=torch.float32) * 0.5).to(dtype)
    g = F.logsigmoid(torch.randn(b, t, h, device=device, dtype=torch.float32) + 2.0).to(dtype)
    alpha = torch.sigmoid(torch.randn(b, t, h, device=device, dtype=torch.float32)).to(dtype)
    a = torch.randn(b, h, k_dim, k_dim, device=device, dtype=torch.float32) * (1.0 / math.sqrt(k_dim))
    h_kk0 = torch.matmul(a, a.transpose(-1, -2))
    h_kv0 = torch.randn(b, h, k_dim, v_dim, device=device, dtype=torch.float32) * 0.1
    return (q, k, v), {
        "g": g,
        "gk": g,
        "alpha": alpha,
        "scale": k_dim**-0.5,
        "ridge_ratio": 0.02,
        "num_iter": 30,
        "initial_state": (h_kk0, h_kv0),
        "output_final_state": True,
        "cu_seqlens": None,
    }


def key_shape(binding):
    return list(binding)


def config(binding, dtype):
    b, t, h, k_dim, v_dim = binding
    return {
        "op": OP_NAME,
        "dtype": str(dtype),
        "phase": "forward",
        "dims": dict(zip(("B", "T", "H", "K", "V"), binding)),
        "inputs": {
            "q": {"shape": [b, t, h, k_dim], "dtype": str(dtype)},
            "k": {"shape": [b, t, h, k_dim], "dtype": str(dtype)},
            "v": {"shape": [b, t, h, v_dim], "dtype": str(dtype)},
            "g": {"shape": [b, t, h], "dtype": str(dtype)},
            "gk": {"shape": [b, t, h], "dtype": str(dtype)},
            "alpha": {"shape": [b, t, h], "dtype": str(dtype)},
            "h_kk0": {"shape": [b, h, k_dim, k_dim], "dtype": str(torch.float32)},
            "h_kv0": {"shape": [b, h, k_dim, v_dim], "dtype": str(torch.float32)},
        },
        "outputs": {"output": {"shape": [b, t, h, v_dim], "dtype": str(dtype)}},
        "mutation": "none",
        "graph": False,
    }
