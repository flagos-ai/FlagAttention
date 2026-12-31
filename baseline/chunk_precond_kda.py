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

"""CUDA FLA forward baseline for chunk_precond_kda."""

from __future__ import annotations

import torch
import torch.nn.functional as F

OP_NAME = "chunk_precond_kda"
DTYPES = [torch.bfloat16, torch.float16]
IS_INPLACE = False

SHAPES = (
    (1, 2048, 8, 64, 64),
    (2, 2048, 16, 128, 128),
    (2, 4096, 16, 128, 128),
    (1, 8192, 16, 128, 128),
    (4, 2048, 16, 64, 64),
)


def native():
    try:
        from fla.ops.precond_kda import chunk_precond_kda
    except (ImportError, OSError):
        return None
    return chunk_precond_kda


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
    return (q, k, v, g, g_atk, beta_atk, beta), {
        "scale": k_dim**-0.5,
        "initial_state": None,
        "initial_A_state": None,
        "output_final_state": False,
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
        },
        "outputs": {"output": {"shape": [b, t, h, v_dim], "dtype": str(dtype)}},
        "mutation": "none",
        "graph": False,
    }
