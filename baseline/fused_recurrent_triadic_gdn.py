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

"""CUDA FLA forward baseline for fused_recurrent_triadic_gdn (decode)."""

import torch
import torch.nn.functional as F

OP_NAME = "fused_recurrent_triadic_gdn"
DTYPES = [torch.bfloat16]
IS_INPLACE = False

SHAPES = (
    (1, 1, 8, 128, 128, 4),
    (8, 1, 8, 128, 128, 4),
    (16, 1, 8, 128, 128, 4),
    (32, 1, 8, 128, 128, 2),
    (16, 1, 8, 128, 128, 8),
    (32, 1, 8, 64, 64, 8),
)


def native():
    try:
        from fla.ops.triadic_gdn import fused_recurrent_triadic_gdn
    except (ImportError, OSError):
        return None
    return fused_recurrent_triadic_gdn


def grid():
    return list(SHAPES)


def build_inputs(binding, dtype, device):
    b, t, h, k_dim, v_dim, e_dim = binding
    torch.manual_seed(42)
    q = F.normalize(torch.randn(b, t, h, k_dim, device=device, dtype=torch.float32), dim=-1).to(dtype)
    k = F.normalize(torch.randn(b, t, h, k_dim, device=device, dtype=torch.float32), dim=-1).to(dtype)
    v = (torch.randn(b, t, h, v_dim, device=device, dtype=torch.float32) * 0.5).to(dtype)
    k2 = F.normalize(torch.randn(b, t, h, e_dim, device=device, dtype=torch.float32), dim=-1).to(dtype)
    q2 = F.normalize(torch.randn(b, t, h, e_dim, device=device, dtype=torch.float32), dim=-1).to(dtype)
    g = F.logsigmoid(torch.randn(b, t, h, e_dim, device=device, dtype=torch.float32) + 2.0).to(torch.float32)
    beta = torch.sigmoid(torch.randn(b, t, h, device=device, dtype=torch.float32)).to(dtype)
    h0 = torch.randn(b, h, e_dim, k_dim, v_dim, device=device, dtype=torch.float32) * 0.1
    return (q, k, v, k2, q2, g, beta), {
        "scale": k_dim**-0.5,
        "initial_state": h0,
        "output_final_state": True,
        "cu_seqlens": None,
    }


def key_shape(binding):
    return list(binding)


def config(binding, dtype):
    b, t, h, k_dim, v_dim, e_dim = binding
    return {
        "op": OP_NAME,
        "dtype": str(dtype),
        "phase": "forward",
        "dims": dict(zip(("B", "T", "H", "K", "V", "E"), binding)),
        "inputs": {
            "q": {"shape": [b, t, h, k_dim], "dtype": str(dtype)},
            "k": {"shape": [b, t, h, k_dim], "dtype": str(dtype)},
            "v": {"shape": [b, t, h, v_dim], "dtype": str(dtype)},
            "k2": {"shape": [b, t, h, e_dim], "dtype": str(dtype)},
            "q2": {"shape": [b, t, h, e_dim], "dtype": str(dtype)},
            "g": {"shape": [b, t, h, e_dim], "dtype": str(torch.float32)},
            "beta": {"shape": [b, t, h], "dtype": str(dtype)},
            "initial_state": {"shape": [b, h, e_dim, k_dim, v_dim], "dtype": str(torch.float32)},
        },
        "outputs": {
            "output": {"shape": [b, t, h, v_dim], "dtype": str(dtype)},
            "final_state": {"shape": [b, h, e_dim, k_dim, v_dim], "dtype": str(torch.float32)},
        },
        "mutation": "none",
        "graph": False,
    }
