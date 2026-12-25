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

"""CUDA FLA forward baseline for fused_recurrent_precond_kda (decode)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

OP_NAME = "fused_recurrent_precond_kda"
DTYPES = [torch.bfloat16, torch.float16]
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
        from fla.ops.precond_kda import fused_recurrent_precond_kda
    except (ImportError, OSError):
        return None
    return fused_recurrent_precond_kda


def grid():
    return list(SHAPES)


def build_inputs(binding, dtype, device):
    b, t, h, k_dim, v_dim = binding
    torch.manual_seed(42)
    q = torch.randn(b, t, h, k_dim, device=device, dtype=dtype)
    k = torch.randn(b, t, h, k_dim, device=device, dtype=dtype)
    v = (torch.randn(b, t, h, v_dim, device=device, dtype=torch.float32) * 0.5).to(dtype)
    g = F.logsigmoid(torch.randn(b, t, h, k_dim, device=device, dtype=torch.float32) + 2.0).to(dtype)
    g_atk = F.logsigmoid(torch.randn(b, t, h, device=device, dtype=torch.float32) + 2.0).to(dtype)
    beta_atk = torch.sigmoid(torch.randn(b, t, h, device=device, dtype=torch.float32)).to(dtype)
    beta = torch.sigmoid(torch.randn(b, t, h, device=device, dtype=torch.float32)).to(dtype)
    h0 = torch.randn(b, h, k_dim, v_dim, device=device, dtype=torch.float32) * 0.1
    a0 = torch.rand(b, h, k_dim, device=device, dtype=torch.float32) * 0.5 + 0.05
    return (q, k, v, g, g_atk, beta_atk, beta), {
        "scale": k_dim**-0.5,
        "initial_state": h0,
        "initial_A_state": a0,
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
            "g": {"shape": [b, t, h, k_dim], "dtype": str(dtype)},
            "g_atk": {"shape": [b, t, h], "dtype": str(dtype)},
            "beta_atk": {"shape": [b, t, h], "dtype": str(dtype)},
            "beta": {"shape": [b, t, h], "dtype": str(dtype)},
            "initial_state": {"shape": [b, h, k_dim, v_dim], "dtype": str(torch.float32)},
            "initial_A_state": {"shape": [b, h, k_dim], "dtype": str(torch.float32)},
        },
        "outputs": {
            "output": {"shape": [b, t, h, v_dim], "dtype": str(dtype)},
            "final_state": {"shape": [b, h, k_dim, v_dim], "dtype": str(torch.float32)},
            "final_A_state": {"shape": [b, h, k_dim], "dtype": str(torch.float32)},
        },
        "mutation": "none",
        "graph": False,
    }
