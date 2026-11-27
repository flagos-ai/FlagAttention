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

"""Latency benchmark for sage attention against the platform attention baseline.

The baseline is the platform implementation reached through
``scaled_dot_product_attention`` (on Ascend this is aclnnFlashAttention).
Reported columns:
  base   - fp16 attention baseline
  attn   - sage_attention (int8 Q/K dequantisation + attention)
  e2e    - per-token quantisation + sage_attention
"""

from __future__ import annotations

import argparse
import statistics

import torch
import torch.nn.functional as F

from flag_attn import sage_attention
from flag_attn.sage_attention import quant_per_token

# (batch, heads, kv_heads, seq, dim)
ALL_SHAPES = [
    (4, 32, 8, 1024, 128),
    (4, 32, 8, 2048, 128),
    (4, 32, 8, 4096, 128),
    (4, 32, 8, 8192, 128),
    (4, 32, 8, 16384, 128),
    (4, 32, 8, 32768, 128),
    (2, 16, 16, 2048, 128),
    (1, 8, 2, 4096, 64),
    (2, 4, 4, 1024, 256),
]


def _device():
    try:
        import torch_npu  # noqa: F401

        if torch.npu.is_available():
            return "npu"
    except ImportError:
        pass
    if torch.cuda.is_available():
        return "cuda"
    raise RuntimeError("no accelerator available")


DEVICE = None


def _sync():
    if DEVICE == "npu":
        torch.npu.synchronize()
    else:
        torch.cuda.synchronize()


def _event():
    if DEVICE == "npu":
        return torch.npu.Event(enable_timing=True)
    return torch.cuda.Event(enable_timing=True)


def _time(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    _sync()
    samples = []
    for _ in range(iters):
        start = _event()
        end = _event()
        start.record()
        fn()
        end.record()
        _sync()
        samples.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(samples)


def run(batch, heads, kv_heads, seq, dim, warmup, iters):
    torch.manual_seed(0)
    q = torch.randn((batch, heads, seq, dim), dtype=torch.float16, device=DEVICE)
    k = torch.randn((batch, kv_heads, seq, dim), dtype=torch.float16, device=DEVICE)
    v = torch.randn((batch, kv_heads, seq, dim), dtype=torch.float16, device=DEVICE)
    q_i8, q_scale = quant_per_token(q)
    k_i8, k_scale = quant_per_token(k)

    def base():
        if heads != kv_heads:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def attn():
        return sage_attention(q_i8, k_i8, v, q_scale, k_scale, causal=True)

    def e2e():
        a, sa = quant_per_token(q)
        b, sb = quant_per_token(k)
        return sage_attention(a, b, v, sa, sb, causal=True)

    base_us = _time(base, warmup, iters)
    attn_us = _time(attn, warmup, iters)
    e2e_us = _time(e2e, warmup, iters)
    return base_us, attn_us, e2e_us


def main():
    global DEVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--max-seq", type=int, default=8192)
    args = parser.parse_args()
    DEVICE = _device()

    print("| shape (b, h, kv, s, d) | base us | attn us | e2e us | base/attn | base/e2e |")
    print("|---|---|---|---|---|---|")
    for shape in ALL_SHAPES:
        if shape[3] > args.max_seq:
            continue
        batch, heads, kv_heads, seq, dim = shape
        base_us, attn_us, e2e_us = run(batch, heads, kv_heads, seq, dim, args.warmup, args.iters)
        print("| (%d, %d, %d, %d, %d) | %.1f | %.1f | %.1f | %.3f | %.3f |"
              % (batch, heads, kv_heads, seq, dim, base_us, attn_us, e2e_us,
                 base_us / attn_us, base_us / e2e_us))


if __name__ == "__main__":
    main()
