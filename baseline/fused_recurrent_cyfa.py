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

"""CUDA FLA forward baseline for fused_recurrent_cyfa (decode)."""

import torch
import torch.nn.functional as F

OP_NAME = "fused_recurrent_cyfa"
DTYPES = [torch.bfloat16]
IS_INPLACE = False

# (B, T, H, K, V, M)
SHAPES = (
    (1, 1, 4, 128, 128, 128),
    (8, 1, 4, 128, 128, 128),
    (32, 1, 4, 128, 128, 128),
    (64, 1, 4, 128, 128, 128),
    (16, 1, 4, 256, 256, 128),
)


def native():
    try:
        from fla.ops.cyfa import fused_recurrent_cyfa
    except (ImportError, OSError):
        return None
    return fused_recurrent_cyfa


def grid():
    return list(SHAPES)


def build_inputs(binding, dtype, device):
    b, t, h, k_dim, v_dim, m_slots = binding
    c = m_slots - 1
    torch.manual_seed(42)
    q = torch.randn(b, t, h, k_dim, device=device, dtype=dtype)
    k = torch.randn(b, t, h, k_dim, device=device, dtype=dtype)
    v = torch.randn(b, t, h, v_dim, device=device, dtype=dtype) * 0.5
    g = F.logsigmoid(torch.randn(b, t, h, device=device, dtype=torch.float32) + 2.0).to(dtype)
    delta = torch.rand(b, t, h, device=device, dtype=torch.float32).to(dtype) * 2.0
    beta = torch.sigmoid(torch.randn(b, t, h, device=device, dtype=torch.float32)).to(dtype)
    readout = (torch.randn(h, c, c, device=device, dtype=torch.float32) * (c**-0.5)).to(dtype)
    q_norm_weight = torch.ones(k_dim, device=device, dtype=dtype)
    k_norm_weight = torch.ones(k_dim, device=device, dtype=dtype)
    hk0 = torch.randn(b, h, k_dim, m_slots, device=device, dtype=torch.float32) * 0.05
    hv0 = torch.randn(b, h, m_slots, v_dim, device=device, dtype=torch.float32) * 0.05
    lam0 = torch.randn(b, h, device=device, dtype=torch.float32) * 4.0
    return (q, k, v), {
        "g": g,
        "delta": delta,
        "beta": beta,
        "readout": readout,
        "q_norm_weight": q_norm_weight,
        "k_norm_weight": k_norm_weight,
        "q_norm_eps": 1e-6,
        "k_norm_eps": 1e-6,
        "scale": k_dim**-0.5,
        "initial_state": (hk0, hv0, lam0),
        "output_final_state": True,
        "cu_seqlens": None,
    }


def key_shape(binding):
    return list(binding)


def config(binding, dtype):
    b, t, h, k_dim, v_dim, m_slots = binding
    c = m_slots - 1
    return {
        "op": OP_NAME,
        "dtype": str(dtype),
        "phase": "forward",
        "dims": dict(zip(("B", "T", "H", "K", "V", "M"), binding)),
        "inputs": {
            "q": {"shape": [b, t, h, k_dim], "dtype": str(dtype)},
            "k": {"shape": [b, t, h, k_dim], "dtype": str(dtype)},
            "v": {"shape": [b, t, h, v_dim], "dtype": str(dtype)},
            "g": {"shape": [b, t, h], "dtype": str(dtype)},
            "delta": {"shape": [b, t, h], "dtype": str(dtype)},
            "beta": {"shape": [b, t, h], "dtype": str(dtype)},
            "readout": {"shape": [h, c, c], "dtype": str(dtype)},
            "q_norm_weight": {"shape": [k_dim], "dtype": str(dtype)},
            "k_norm_weight": {"shape": [k_dim], "dtype": str(dtype)},
            "hk0": {"shape": [b, h, k_dim, m_slots], "dtype": str(torch.float32)},
            "hv0": {"shape": [b, h, m_slots, v_dim], "dtype": str(torch.float32)},
            "lambda0": {"shape": [b, h], "dtype": str(torch.float32)},
        },
        "outputs": {"output": {"shape": [b, t, h, v_dim], "dtype": str(dtype)}},
        "mutation": "none",
        "graph": False,
    }
