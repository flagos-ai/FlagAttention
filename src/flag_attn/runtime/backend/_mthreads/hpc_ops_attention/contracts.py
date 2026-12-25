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

"""Tensor contracts for the MUSA implementation of Tencent paged attention."""

import torch


def check_paged(q, k, v, table, lengths, dtype, pages, *extra):
    if q.device.type != "musa":
        raise ValueError("q must be an accelerator tensor on MUSA")
    if any(t is not None and t.device != q.device for t in (k, v, table, lengths, *extra)):
        raise ValueError("HY3 tensors must reside on the same MUSA device")
    if any(t.dtype != dtype for t in (q, k, v)):
        raise NotImplementedError(f"expected {dtype} for Q, K and V")
    if q.ndim != 3 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError("expected [tokens, heads, dim] Q and matching paged K/V")
    if q.size(-1) != 128 or k.size(-1) != 128 or k.size(1) not in pages:
        raise NotImplementedError(f"HY3 requires head dimension 128 and page size in {pages}")
    if not k.size(0) or not k.size(2) or not q.size(1) or q.size(1) % k.size(2):
        raise ValueError("expected nonempty KV cache and whole GQA groups")
    if table.ndim != 2 or not table.size(0) or not table.size(1) or lengths.shape != (table.size(0),):
        raise ValueError("expected [batch, pages] block_ids and [batch] KV lengths")
    if table.dtype != torch.int32 or lengths.dtype != torch.int32:
        raise TypeError("page table and lengths must be int32")
    return q.size(1) // k.size(2)


def destination(q, output):
    if output is None:
        return torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    if output.shape != q.shape or output.dtype != torch.bfloat16 or not output.is_contiguous():
        raise ValueError("output must be contiguous BF16 with the shape of Q")
    return output


def compiler_options(**options):
    """Older FlagTree builds expose only a subset of the MP31 options."""
    try:
        from triton.backends.mthreads.compiler import MUSAOptions
    except ImportError:
        return {}
    return {key: value for key, value in options.items() if hasattr(MUSAOptions, key)}
