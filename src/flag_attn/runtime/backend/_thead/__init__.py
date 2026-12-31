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

"""T-Head PPU attention backend."""

from __future__ import annotations

import importlib

_OPERATOR_EXPORTS = {
    "hy3_attention_prepare": (".hpc_ops_attention", "hy3_attention_prepare"),
    "hy3_attention_decode_bf16_dynamic": (".hpc_ops_attention.attention_decode_bf16_dynamic", "attention_decode"),
    "sage_attention": (".sageattention.attn_qk_int8_per_block", "forward"),
    "sage_attention_forward": (".sageattention.attn_qk_int8_per_block", "forward"),
    "sage_attention_per_block_int8": (".sageattention.quant_per_block", "per_block_int8"),
    "chunk_gdn2": (".FLA.gdn2", "chunk_gdn2"),
    "fused_attnres": (".FLA.attnres", "fused_attnres"),
    "diffkv_attention": (".diffkv.diffkv_attention", "diffkv_attention"),
    "chunk_gla": (".FLA.gated_linear_attention", "chunk_gla"),
    "chunk_gated_delta_rule": (".FLA.gated_delta_rule", "chunk_gated_delta_rule"),
    "fused_recurrent_gated_delta_rule_fwd": (
        ".FLA.gated_delta_rule",
        "fused_recurrent_gated_delta_rule_fwd",
    ),
    "fused_recurrent_gated_delta_rule_packed_decode": (
        ".FLA.gated_delta_rule",
        "fused_recurrent_gated_delta_rule_packed_decode",
    ),
    "parallel_forgetting_attn": (".forgetting.parallel", "parallel_forgetting_attn"),
    "parallel_parallax": (".FLA.parallax.parallel", "parallel_parallax"),
    "parallax_decode": (".FLA.parallax.decode", "parallax_decode"),
    "parallax_attn_with_kvcache": (".FLA.parallax.decode", "parallax_attn_with_kvcache"),
    "inkling_fa4_rel_attention": (".inkling_fa4.inkling_fa4_rel_attention", "inkling_fa4_rel_attention"),
    "SPARSE_BLOCK_SIZE": (".minimax_sparse_attention.index_topk", "SPARSE_BLOCK_SIZE"),
    "infllmv2_attention": (".infllmv2", "infllmv2_attention"),
    "infllmv2_decode": (".infllmv2", "infllmv2_decode"),
    "minimax_m3_index_decode": (".minimax_sparse_attention.index_topk", "minimax_m3_index_decode"),
    "minimax_m3_index_decode_score": (
        ".minimax_sparse_attention.index_topk",
        "minimax_m3_index_decode_score",
    ),
    "minimax_m3_index_score": (".minimax_sparse_attention.index_topk", "minimax_m3_index_score"),
    "minimax_m3_index_topk": (".minimax_sparse_attention.index_topk", "minimax_m3_index_topk"),
    "minimax_m3_sparse_attn": (".minimax_sparse_attention.sparse_attn", "minimax_m3_sparse_attn"),
    "minimax_m3_sparse_attn_decode": (
        ".minimax_sparse_attention.sparse_attn",
        "minimax_m3_sparse_attn_decode",
    ),
    "parallel_moba": (".FLA.moba", "parallel_moba"),
    "parallel_wall_attn": (
        ".FLA.wall_attn.parallel",
        "parallel_wall_attn",
    ),
    "log_linear_attn": (
        ".FLA.log_linear_attn.log_linear_attn",
        "log_linear_attn",
    ),
    "chunk_log_linear_attn": (
        ".FLA.log_linear_attn.log_linear_attn",
        "chunk_log_linear_attn",
    ),
    "parallel_path_attn": (
        ".FLA.path_attn.parallel",
        "parallel_path_attn",
    ),
    "chunk_gka": (".FLA.gka", "chunk_gka"),
    "fused_recurrent_gka": (".FLA.gka", "fused_recurrent_gka"),
    "chunk_triadic_gdn": (".FLA.triadic_gdn", "chunk_triadic_gdn"),
    "fused_recurrent_triadic_gdn": (".FLA.triadic_gdn", "fused_recurrent_triadic_gdn"),
}


def __getattr__(name: str):
    try:
        module_name, symbol = _OPERATOR_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(importlib.import_module(module_name, __name__), symbol)
    globals()[name] = value
    return value


__all__ = sorted(_OPERATOR_EXPORTS)
