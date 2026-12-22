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

"""CUDA FLA forward baseline contract for parallel_path_attn."""

import torch
import torch.nn.functional as F

OP_NAME = "parallel_path_attn"
DTYPES = [torch.bfloat16]
IS_INPLACE = False

SHAPES = (
    (2, 1024, 4, 16, 128, True),
    (2, 2048, 4, 16, 128, True),
    (2, 4096, 4, 16, 128, True),
    (1, 8192, 4, 16, 128, True),
    (2, 4096, 8, 8, 128, False),
    (2, 4096, 4, 16, 64, True),
)


def native():
    try:
        from fla.ops.path_attn import parallel_path_attn
    except (ImportError, OSError):
        return None
    return parallel_path_attn


def grid():
    return list(SHAPES)


def build_inputs(binding, dtype, device):
    b, t, h, hq, d, use_g = binding
    torch.manual_seed(42)
    q = torch.randn((b, t, hq, d), device=device, dtype=dtype)
    k = torch.randn((b, t, h, d), device=device, dtype=dtype)
    v = torch.randn((b, t, h, d), device=device, dtype=dtype)
    w = F.normalize(torch.randn((b, t, h, d), device=device, dtype=torch.float32), dim=-1, p=2)
    beta = torch.empty((b, t, h), device=device, dtype=torch.float32).uniform_(1.5, 2.0)
    g = (
        torch.empty((b, t, hq), device=device, dtype=torch.float32).uniform_(0.95, 1.0).log()
        if use_g
        else None
    )
    return (q, k, v, w, beta), {"g": g, "scale": d**-0.5, "cu_seqlens": None, "use_cache": False}


def key_shape(binding):
    b, t, h, hq, d, use_g = binding
    return [b, t, h, hq, d, int(use_g)]


def config(binding, dtype):
    b, t, h, hq, d, use_g = binding
    inputs = {
        "q": {"shape": [b, t, hq, d], "dtype": str(dtype)},
        "k": {"shape": [b, t, h, d], "dtype": str(dtype)},
        "v": {"shape": [b, t, h, d], "dtype": str(dtype)},
        "w": {"shape": [b, t, h, d], "dtype": str(torch.float32)},
        "beta": {"shape": [b, t, h], "dtype": str(torch.float32)},
    }
    if use_g:
        inputs["g"] = {"shape": [b, t, hq], "dtype": str(torch.float32)}
    return {
        "op": OP_NAME,
        "dtype": str(dtype),
        "phase": "forward",
        "dims": {"B": b, "T": t, "H": h, "HQ": hq, "D": d, "use_g": bool(use_g)},
        "inputs": inputs,
        "outputs": {"output": {"shape": [b, t, hq, d], "dtype": str(dtype)}},
        "mutation": "none",
        "graph": False,
    }
