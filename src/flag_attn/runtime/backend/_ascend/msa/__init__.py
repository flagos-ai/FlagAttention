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


"""Ascend MiniMax M3 attention with packed KV or separate BF16 K and V views."""

import torch

from .separate_kv import separate_kv_attention

__all__ = [
    "SPARSE_BLOCK_SIZE",
    "minimax_m3_index_score",
    "minimax_m3_index_topk",
    "minimax_m3_index_decode_score",
    "minimax_m3_index_decode",
    "minimax_m3_sparse_attn",
    "minimax_m3_sparse_attn_decode",
]


def __getattr__(name):
    # Only the index and packed attention kernels require the TLE MLIR bindings.
    if name not in __all__:
        raise AttributeError(name)
    from . import index_topk

    value = getattr(index_topk, name)
    globals()[name] = value
    return value


def minimax_m3_sparse_attn(
    q: torch.Tensor,
    kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor],
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_query_len: int,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> None:
    """Run Prefill attention, decoding optional FP8 KV storage before BF16 compute."""
    if isinstance(kv_cache, (tuple, list)):
        if k_scale is not None or v_scale is not None:
            raise ValueError("Separate K/V views require unscaled BF16 storage")
        return separate_kv_attention(
            q, kv_cache, topk_idx, block_table, cu_seqlens_q, seq_lens, prefix_lens, max_query_len,
            num_kv_heads, sm_scale, output, decode=False,
        )
    from .sparse_attn import minimax_m3_sparse_attn as packed_attention

    return packed_attention(
        q, kv_cache, topk_idx, block_table, cu_seqlens_q, seq_lens, prefix_lens,
        max_query_len, num_kv_heads, sm_scale, output,
        k_scale, v_scale,
    )


def minimax_m3_sparse_attn_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor],
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,
    decode_query_len: int,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> None:
    """Run fixed-length Decode attention, preserving the supplied output dtype."""
    if isinstance(kv_cache, (tuple, list)):
        if k_scale is not None or v_scale is not None:
            raise ValueError("Separate K/V views require unscaled BF16 storage")
        return separate_kv_attention(
            q, kv_cache, topk_idx, block_table, seq_lens, seq_lens, seq_lens, decode_query_len,
            num_kv_heads, sm_scale, output, decode=True,
        )
    from .sparse_attn import minimax_m3_sparse_attn_decode as packed_attention

    return packed_attention(
        q, kv_cache, topk_idx, block_table, seq_lens, num_kv_heads, sm_scale, output, decode_query_len,
        k_scale, v_scale,
    )
