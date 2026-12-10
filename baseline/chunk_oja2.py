# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Explicit-source baseline for the Oja2 training component of GSA2."""

import inspect
import os
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F


OP_NAME = "chunk_oja2"
DTYPES = [torch.bfloat16]
IS_INPLACE = False
SHAPES = (
    (1, 8192, 96, 128), (2, 16384, 16, 128), (4, 2048, 16, 128),
    (4, 4096, 64, 128), (8, 2048, 32, 256), (8, 1024, 8, 64),
)


def native():
    """Only compare against an explicitly selected, clean source checkout.

    Put that checkout on PYTHONPATH and set FLAG_ATTN_OJA2_BASELINE_COMMIT
    to its full commit SHA. Without it, report candidate latency only.
    """
    expected = os.environ.get("FLAG_ATTN_OJA2_BASELINE_COMMIT")
    if not expected:
        return None
    from fla.ops.gated_oja_rule2 import chunk_gated_oja_rule2

    source = Path(inspect.getfile(inspect.unwrap(chunk_gated_oja_rule2))).resolve().parent
    actual = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True,
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True,
    ).strip()
    if actual != expected or dirty:
        raise RuntimeError(f"Oja2 baseline must be clean at {expected}; got {actual}, dirty={bool(dirty)}")
    return chunk_gated_oja_rule2


def grid():
    return list(SHAPES)


def build_inputs(binding, dtype, device):
    b_size, seq_len, heads, dim = binding
    shape = (b_size, seq_len, heads, dim)
    q = torch.randn(shape, device=device, dtype=dtype)
    k = torch.randn(shape, device=device, dtype=dtype)
    v = F.normalize(torch.randn(shape, device=device, dtype=torch.float32), dim=-1)
    gv = F.logsigmoid(torch.randn(shape, device=device, dtype=torch.float32))
    b = torch.rand(shape, device=device, dtype=dtype)
    c = torch.rand(shape, device=device, dtype=dtype)
    return (q, k, v, gv, b, c), {
        "use_q_l2norm": True, "use_k_l2norm": True,
        "initial_state": None, "output_final_state": False,
    }


def key_shape(binding):
    return list(binding)


def config(binding, dtype):
    shape = list(binding)
    return {
        "op": OP_NAME, "dtype": str(dtype), "phase": "forward",
        "dims": dict(zip(("B", "T", "H", "D"), binding)),
        "inputs": {
            name: {"shape": shape, "dtype": str(torch.float32 if name in ("v", "gv") else dtype)}
            for name in ("q", "k", "v", "gv", "b", "c")
        },
        "outputs": {"output": {"shape": shape, "dtype": str(dtype)}},
        "mutation": "none", "graph": False,
    }
