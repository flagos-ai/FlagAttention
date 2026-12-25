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

"""MetaX attention backend."""

from __future__ import annotations

import importlib

_OPERATOR_EXPORTS = {
    "parallel_wall_attn": (".FLA.wall_attn.parallel", "parallel_wall_attn"),
    "parallel_wall_attn_decode": (".FLA.wall_attn.decode", "parallel_wall_attn_decode"),
    "wall_attn_build_kv_cache": (".FLA.wall_attn.decode", "build_wall_kv_cache"),
    "wall_attn_get_last_route": (".FLA.wall_attn.parallel", "get_last_route"),
    "wall_attn_select_route": (".FLA.wall_attn.parallel", "select_route"),
    "SPARSE_BLOCK_SIZE": (".msa.index_topk", "SPARSE_BLOCK_SIZE"),
    "chunk_gated_delta_rule": (".FLA.gated_delta_rule.api", "chunk_gated_delta_rule"),
    "chunk_gated_delta_rule_fwd": (".FLA.gated_delta_rule.chunk", "chunk_gated_delta_rule_fwd"),
    "chunk_gdn2": (".FLA.gdn2", "chunk_gdn2"),
    "chunk_gla": (".FLA.gla", "chunk_gla"),
    "chunk_kda": (".FLA.kda", "chunk_kda"),
    "chunk_kda_fwd_infer": (".FLA.kda.chunk", "chunk_kda_fwd_infer"),
    "chunk_log_linear_attn": (".FLA.log_linear_attn", "chunk_log_linear_attn"),
    "diffkv_attention": (".diffkv_attention", "diffkv_attention"),
    "forgetting_attention_fwd_config": (".forgetting_attention.parallel", "get_fwd_config"),
    "fused_attnres": (".FLA.attnres.fused", "fused_attnres"),
    "hy3_attention_prepare": ("flag_attn.hpc_ops_attention", "_generic_hy3_attention_prepare"),
    "hy3_attention_decode_bf16_static": (".hpc_ops_attention", "attention_decode_bf16"),
    "hy3_attention_decode_bf16_dynamic": (".hpc_ops_attention", "attention_decode_bf16"),
    "infllmv2_attention": (".infllmv2", "infllmv2_attention"),
    "infllmv2_compress_k": (".infllmv2.forward", "compress_k"),
    "infllmv2_decode": (".infllmv2", "infllmv2_decode"),
    "infllmv2_select_blocks": (".infllmv2.forward", "select_blocks"),
    "infllmv2_stage1": (".infllmv2.forward", "stage1"),
    "inkling_fa4_get_backend": (".inkling_fa4", "get_backend"),
    "inkling_fa4_rel_attention": (".inkling_fa4", "inkling_fa4_rel_attention"),
    "inkling_fa4_rel_attention_tle": (".inkling_fa4.relative_attention", "_unsupported_tle"),
    "inkling_fa4_rel_attention_triton": (".inkling_fa4", "inkling_fa4_rel_attention_triton"),
    "inkling_fa4_tle_available": (".inkling_fa4", "tle_available"),
    "log_linear_attn": (".FLA.log_linear_attn", "log_linear_attn"),
    "minimax_m3_index_decode": (".msa", "minimax_m3_index_decode"),
    "minimax_m3_index_decode_score": (".msa", "minimax_m3_index_decode_score"),
    "minimax_m3_index_score": (".msa", "minimax_m3_index_score"),
    "minimax_m3_index_topk": (".msa", "minimax_m3_index_topk"),
    "minimax_m3_sparse_attn": (".msa", "minimax_m3_sparse_attn"),
    "minimax_m3_sparse_attn_decode": (".msa", "minimax_m3_sparse_attn_decode"),
    "parallax_attn_with_kvcache": (".FLA.parallax", "parallax_attn_with_kvcache"),
    "parallax_decode": (".FLA.parallax", "parallax_decode"),
    "parallel_forgetting_attn": (".forgetting_attention", "parallel_forgetting_attn"),
    "parallel_moba": (".FLA.moba.parallel", "parallel_moba"),
    "parallel_parallax": (".FLA.parallax", "parallel_parallax"),
    "parallel_nsa": (".FLA.nsa.parallel", "parallel_nsa"),
    "parallel_nsa_compression": (".FLA.nsa.compression", "parallel_nsa_compression"),
    "sage_attention": (".sageattention.attn_qk_int8_per_block", "forward"),
    "sage_attention_forward": (".sageattention.attn_qk_int8_per_block", "forward"),
    "sage_attention_per_block_int8": (".sageattention.quant_per_block", "per_block_int8"),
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
