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

"""CUDA FLA forward baseline for mesa_net_decoding_one_step."""

import math

import torch
import torch.nn.functional as F

OP_NAME = "mesa_net_decoding_one_step"
DTYPES = [torch.bfloat16, torch.float16]
IS_INPLACE = False

SHAPES = (
    (1, 16, 128, 128),
    (8, 16, 128, 128),
    (32, 16, 128, 128),
    (64, 16, 128, 128),
    (32, 16, 64, 64),
)


def native():
    try:
        from fla.ops.mesa_net import mesa_net_decoding_one_step
    except (ImportError, OSError):
        return None
    return mesa_net_decoding_one_step


def grid():
    return list(SHAPES)


def build_inputs(binding, dtype, device):
    b, h, k_dim, v_dim = binding
    torch.manual_seed(42)
    q = (torch.randn(b, h, k_dim, device=device, dtype=torch.float32) * 0.1).to(dtype)
    k = F.normalize(torch.randn(b, h, k_dim, device=device, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = (torch.randn(b, h, v_dim, device=device, dtype=torch.float32) * 0.1).to(dtype)
    g = torch.empty(b, h, device=device, dtype=torch.float32).uniform_(0.95, 0.99).log()
    lamb = F.softplus(torch.rand(h, k_dim, device=device, dtype=torch.float32)) + 0.25
    beta = torch.sigmoid(torch.randn(b, h, device=device, dtype=torch.float32))
    a = torch.randn(b, h, k_dim, k_dim, device=device, dtype=torch.float32) / math.sqrt(k_dim)
    prev_h_kk = torch.matmul(a, a.transpose(-1, -2))
    prev_h_kv = torch.randn(b, h, k_dim, v_dim, device=device, dtype=torch.float32) * 0.1
    return (q, k, v, g, lamb, beta, prev_h_kk, prev_h_kv), {
        "max_CG_iteration": 30,
    }


def key_shape(binding):
    return list(binding)


def config(binding, dtype):
    b, h, k_dim, v_dim = binding
    return {
        "op": OP_NAME,
        "dtype": str(dtype),
        "phase": "forward",
        "dims": dict(zip(("B", "H", "K", "V"), binding)),
        "inputs": {
            "q": {"shape": [b, h, k_dim], "dtype": str(dtype)},
            "k": {"shape": [b, h, k_dim], "dtype": str(dtype)},
            "v": {"shape": [b, h, v_dim], "dtype": str(dtype)},
            "g": {"shape": [b, h], "dtype": str(torch.float32)},
            "lamb": {"shape": [h, k_dim], "dtype": str(torch.float32)},
            "beta": {"shape": [b, h], "dtype": str(torch.float32)},
            "prev_h_kk": {"shape": [b, h, k_dim, k_dim], "dtype": str(torch.float32)},
            "prev_h_kv": {"shape": [b, h, k_dim, v_dim], "dtype": str(torch.float32)},
        },
        "outputs": {"output": {"shape": [b, h, v_dim], "dtype": str(dtype)}},
        "mutation": "none",
        "graph": False,
    }
