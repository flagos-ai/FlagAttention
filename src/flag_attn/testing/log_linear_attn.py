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

import torch


@torch.no_grad()
def log_linear_attn_reference(
    q, k, v, g, level_scales, *, compute_dtype=torch.float32,
    query_block_size=256, head_block_size=16,
):
    """Direct causal Log-Linear Attention in PyTorch, with scale=1.

    Block queries and heads to bound temporary memory without truncating the
    causal sum. Return compute_dtype rather than rounding the reference to the
    input dtype. Use float64 where supported for high-precision validation.
    Q/K must have one shared head, as required by the public TLE operator.
    """
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError("compute_dtype must be float32 or float64")
    if query_block_size <= 0 or head_block_size <= 0:
        raise ValueError("reference block sizes must be positive")
    if q.shape[2] != 1 or k.shape != q.shape:
        raise ValueError("reference requires one shared Q/K head")

    batch, sequence = q.shape[:2]
    heads = v.shape[2]
    output = torch.empty(v.shape, device=v.device, dtype=compute_dtype)
    for b in range(batch):
        queries = q[b, :, 0].to(compute_dtype)
        keys = k[b, :, 0].to(compute_dtype)
        for h0 in range(0, heads, head_block_size):
            h1 = min(heads, h0 + head_block_size)
            values = v[b, :, h0:h1].permute(1, 0, 2).to(compute_dtype).contiguous()
            gates = g[b, :, h0:h1].T.to(compute_dtype).cumsum(dim=-1)
            for t0 in range(0, sequence, query_block_size):
                t1 = min(sequence, t0 + query_block_size)
                rows = torch.arange(t0, t1, device=q.device)[:, None]
                cols = torch.arange(t1, device=q.device)[None, :]
                xor = rows ^ cols
                # bit_length(t XOR j), with level zero on the diagonal.
                # Integer comparisons avoid log2 rounding at powers of two.
                levels = torch.zeros_like(xor)
                for bit in range(sequence.bit_length()):
                    levels += (xor >= (1 << bit)).long()

                scores = queries[t0:t1] @ keys[:t1].T
                weights = gates[:, t0:t1, None] - gates[:, None, :t1]
                weights.masked_fill_(cols[None] > rows[None], -torch.inf)
                weights.exp_()
                scales = level_scales[b, t0:t1, h0:h1].permute(1, 0, 2).to(compute_dtype)
                index = levels[None].expand(h1 - h0, -1, -1)
                weights.mul_(scales.gather(dim=2, index=index))
                weights.mul_(scores[None])
                block = torch.bmm(weights, values[:, :t1])
                output[b, t0:t1, h0:h1] = block.permute(1, 0, 2)
    return output


__all__ = ["log_linear_attn_reference"]
