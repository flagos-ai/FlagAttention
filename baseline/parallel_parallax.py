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

"""NVIDIA baselines for Parallax forward and decode pytest workloads."""

from functools import lru_cache
from importlib import import_module

import torch


OP_NAME = "parallel_parallax"
DTYPES = [torch.bfloat16]
IS_INPLACE = False

PREFILL_CASES = (
    (1, 15, 2, 2, 64), (1, 63, 1, 1, 64), (1, 111, 2, 2, 64),
    (2, 200, 2, 8, 64), (2, 256, 2, 8, 64), (2, 512, 2, 8, 64),
    (2, 1024, 2, 2, 64), (2, 2048, 2, 8, 64), (2, 4096, 2, 2, 64),
    (2, 8192, 2, 8, 64), (3, 111, 2, 2, 100), (3, 1024, 2, 8, 128),
    (2, 2048, 2, 8, 128), (2, 8192, 8, 16, 128),
)
DECODE_CASES = (
    (1, 512, 8, 8, 64),
    (1, 2048, 8, 8, 128),
    (2, 2048, 8, 2, 128),
    (1, 8192, 8, 2, 128),
)


@lru_cache(maxsize=1)
def _load_cute_decode():
    try:
        op = import_module("parallax.cute.parallax_decode").parallax_decode
    except Exception as exc:
        return None, f"Parallax CuTe decode unavailable: {type(exc).__name__}: {exc}"
    if not callable(op):
        return None, "Parallax CuTe decode unavailable: parallax_decode is not callable"
    return op, None


def native():
    try:
        from fla.ops.parallax.parallel import parallel_parallax_fwd
    except (ImportError, OSError):
        return None

    def parallax_reference(q, r, k, v, scale, *, variant, window_size_left=-1, out=None):
        if variant == "prefill":
            return parallel_parallax_fwd(q, r, k, v, scale, None, None, window_size_left)
        decode_op, reason = _load_cute_decode()
        if decode_op is None:
            raise RuntimeError(reason)
        return decode_op(q, r, k, v, scale, window_size_left=window_size_left, out=out)

    return parallax_reference


def unsupported_reason(binding, dtype):
    if binding["variant"] == "decode":
        _, reason = _load_cute_decode()
        return reason
    return None


def grid():
    return [
        {"variant": "prefill", **dict(zip(("B", "T", "H", "HQ", "D"), case))}
        for case in PREFILL_CASES
    ] + [
        {"variant": "decode", **dict(zip(("B", "L", "HQ", "H", "D"), case))}
        for case in DECODE_CASES
    ]


def _prefill_seed(binding, dtype):
    values = [
        binding["B"], binding["T"], binding["H"], binding["HQ"],
        binding["D"], -1, 0 if dtype == torch.float16 else 1,
    ]
    seed = 42
    for value in values:
        seed = (seed * 1_000_003 + value) % (2**63 - 1)
    return seed


def build_inputs(binding, dtype, device):
    b, h, hq, d = (binding[key] for key in ("B", "H", "HQ", "D"))
    if binding["variant"] == "prefill":
        t = binding["T"]
        generator = torch.Generator(device=device).manual_seed(
            _prefill_seed(binding, dtype)
        )
        q_shape, kv_shape = (b, t, hq, d), (b, t, h, d)
    else:
        length = binding["L"]
        seed = 2026 + b * 1_000_003 + length * 10_007 + hq * 101 + h * 17 + d
        generator = torch.Generator(device=device).manual_seed(seed)
        q_shape, kv_shape = (b, 1, hq, d), (b, length, h, d)
    q = torch.randn(q_shape, dtype=dtype, device=device, generator=generator)
    r = torch.randn(q_shape, dtype=dtype, device=device, generator=generator)
    if binding["variant"] == "decode":
        r = r * 0.5
    k = torch.randn(kv_shape, dtype=dtype, device=device, generator=generator)
    v = torch.randn(kv_shape, dtype=dtype, device=device, generator=generator)
    kwargs = {
        "variant": binding["variant"], "window_size_left": -1,
    }
    if binding["variant"] == "decode":
        kwargs["out"] = torch.empty_like(q)
    return (q, r, k, v, d**-0.5), kwargs


def key_shape(binding):
    keys = (
        ("B", "T", "H", "HQ", "D") if binding["variant"] == "prefill"
        else ("B", "L", "HQ", "H", "D")
    )
    return [binding["variant"], *(binding[key] for key in keys)]


def config(binding, dtype):
    b, h, hq, d = (binding[key] for key in ("B", "H", "HQ", "D"))
    variant = binding["variant"]
    if variant == "prefill":
        t = binding["T"]
        q_shape, kv_shape = [b, t, hq, d], [b, t, h, d]
        dims = {key: binding[key] for key in ("B", "T", "H", "HQ", "D")}
        outputs = {
            "o": {"shape": q_shape, "dtype": str(dtype)},
            "barv": {"shape": q_shape, "dtype": str(dtype)},
            **{
                name: {"shape": [b, t, hq], "dtype": str(torch.float32)}
                for name in ("d1", "bart", "m")
            },
        }
    else:
        length = binding["L"]
        q_shape, kv_shape = [b, 1, hq, d], [b, length, h, d]
        dims = {key: binding[key] for key in ("B", "L", "HQ", "H", "D")}
        outputs = {"out": {"shape": q_shape, "dtype": str(dtype)}}

    def tensor(shape):
        return {"shape": shape, "dtype": str(dtype)}
    return {
        "op": OP_NAME,
        "dtype": str(dtype),
        "phase": "forward" if variant == "prefill" else "decode",
        "dims": dims,
        "inputs": {
            "q": tensor(q_shape), "r": tensor(q_shape),
            "k": tensor(kv_shape), "v": tensor(kv_shape),
            "scale": {"scalar": d**-0.5},
            "window_size_left": {"scalar": -1},
            **({"out": tensor(q_shape)} if variant == "decode" else {}),
        },
        "outputs": outputs,
        "mutation": "out" if variant == "decode" else "none",
        "graph": False,
    }
