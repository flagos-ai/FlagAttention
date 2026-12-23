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

"""Official SageAttention FP16 CUDA baseline, including Q/K quantization."""

import torch


OP_NAME = "sage_attention"
DTYPES = [torch.bfloat16]
IS_INPLACE = False

NATIVE_UNAVAILABLE_REASON = None

SHAPES = tuple((4, 32, length, 128) for length in (1024, 2048, 4096, 8192, 16384, 32768))

# Match the benchmark explicitly: automatic dispatch uses FP8 PV on Hopper.
REFERENCE_OPTIONS = {
    "tensor_layout": "HND",
    "qk_quant_gran": "per_warp",
    "pv_accum_dtype": "fp16+fp32",
    "smooth_k": False,
    "smooth_v": False,
    "return_lse": False,
    "is_causal": False,
}


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        from sageattention import core
        from sageattention.core import sageattn_qk_int8_pv_fp16_cuda
    except (ImportError, OSError) as exc:
        NATIVE_UNAVAILABLE_REASON = repr(exc)
        return None

    if not core.SM80_ENABLED:
        NATIVE_UNAVAILABLE_REASON = "SageAttention FP16 CUDA extension (SM80) unavailable"
        return None

    NATIVE_UNAVAILABLE_REASON = None

    def sage_forward(q, k, v, *, output_dtype):
        return sageattn_qk_int8_pv_fp16_cuda(q, k, v, **REFERENCE_OPTIONS).to(output_dtype)

    return sage_forward


def grid():
    return list(SHAPES)


def build_inputs(binding, dtype, device):
    torch.manual_seed(42)
    q = torch.randn(binding, device=device, dtype=torch.float16)
    k = torch.randn(binding, device=device, dtype=torch.float16)
    v = torch.randn(binding, device=device, dtype=torch.float16)
    return (q, k, v), {"output_dtype": dtype}


def key_shape(binding):
    return list(binding)


def config(binding, dtype):
    batch, heads, sequence, dim = binding
    input_tensor = {"shape": list(binding), "dtype": str(torch.float16)}
    return {
        "op": OP_NAME,
        "dtype": str(dtype),
        "phase": "forward",
        "dims": {"B": batch, "H": heads, "T": sequence, "D": dim},
        "inputs": {
            "q": dict(input_tensor),
            "k": dict(input_tensor),
            "v": dict(input_tensor),
            **{name: {"scalar": value} for name, value in REFERENCE_OPTIONS.items()},
            "output_dtype": {"scalar": str(dtype)},
        },
        "outputs": {"output": {"shape": list(binding), "dtype": str(dtype)}},
        "mutation": "none",
        "graph": False,
    }
