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

"""Lazy NVIDIA overrides; public stage facades remain in the generic package."""

import importlib

_OPERATOR_EXPORTS = {
    "infllmv2_decode": (".infllmv2", "infllmv2_decode"),
    "infllmv2_stage1": (".infllmv2", "stage1"),
    "infllmv2_select_blocks": (".infllmv2", "select_blocks"),
    "infllmv2_sparse_attention": (".infllmv2", "sparse_attention"),
    "infllmv2_dense_packed": (".infllmv2", "_dense_packed"),
    "parallel_parallax": (".parallax", "parallel_parallax"),
    "parallax_decode": (".parallax", "parallax_decode"),
    "parallax_attn_with_kvcache": (".parallax", "parallax_attn_with_kvcache"),
    "parallel_forgetting_attn": (".hopper.forgetting.dispatch", "parallel_forgetting_attn"),
    "prepare_forgetting_attention": (".hopper.forgetting.dispatch", "prepare_forgetting_attention"),
    "forgetting_attention_fwd_config": (".forgetting.config", "get_fwd_config"),
    "inkling_fa4_rel_attention": (".inkling_fa4", "inkling_fa4_rel_attention"),
    "inkling_fa4_tle_available": (".inkling_fa4", "tle_available"),
    "chunk_gated_delta_rule": (".gated_delta_rule", "chunk_gated_delta_rule"),
    "chunk_gated_delta_rule_fwd": (".gated_delta_rule", "chunk_gated_delta_rule_fwd"),
    "fused_recurrent_gated_delta_rule_fwd": (".gated_delta_rule", "fused_recurrent_gated_delta_rule_fwd"),
    "fused_recurrent_gated_delta_rule_packed_decode": (".gated_delta_rule", "fused_recurrent_gated_delta_rule_packed_decode"),

    **{
        name: (".hopper.hpc_ops_attention.dispatch", name)
        for name in (
            "hy3_attention", "hy3_attention_prepare",
            "hy3_attention_workspace_is_reset",
            "hy3_attention_decode_bf16_static", "hy3_attention_decode_bf16_dynamic",
            "hy3_attention_decode_fp8_qk_static", "hy3_attention_decode_fp8_qk_dynamic",
            "hy3_attention_decode_fp8_kv_static", "hy3_attention_decode_fp8_kv_dynamic",
        )
    },
    "chunk_gdn2": (".gdn2.chunk", "chunk_gdn2"),
    "parallel_path_attn": (".path_attn.parallel", "parallel_path_attn"),
    "chunk_gka": (".gka.chunk", "chunk_gka"),
    "fused_recurrent_gka": (".gka.fused_recurrent", "fused_recurrent_gka"),
    "chunk_mesa_net": (".mesa_net.chunk", "chunk_mesa_net"),
    "mesa_net_decoding_one_step": (".mesa_net.decoding_one_step", "mesa_net_decoding_one_step"),
    "chunk_triadic_gdn": (".triadic_gdn.chunk", "chunk_triadic_gdn"),
    "fused_recurrent_triadic_gdn": (".triadic_gdn.fused_recurrent", "fused_recurrent_triadic_gdn"),
    "minimax_m3_index_topk": (".minimax_sparse_attention.index_topk", "minimax_m3_index_topk"),
    "minimax_m3_index_score": (".minimax_sparse_attention.index_topk", "minimax_m3_index_score"),
    "minimax_m3_index_decode_score": (".minimax_sparse_attention.index_topk", "minimax_m3_index_decode_score"),
    "minimax_m3_index_decode": (".minimax_sparse_attention.index_topk", "minimax_m3_index_decode"),
    "minimax_m3_sparse_attn": (".minimax_sparse_attention.sparse_attn", "minimax_m3_sparse_attn"),
    "minimax_m3_sparse_attn_decode": (".minimax_sparse_attention.sparse_attn", "minimax_m3_sparse_attn_decode"),
    "parallel_nsa": (".nsa", "parallel_nsa"),
    "parallel_nsa_compression": (".nsa", "parallel_nsa_compression"),
}


def __getattr__(name):
    try:
        module, symbol = _OPERATOR_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(importlib.import_module(module, __name__), symbol)
    globals()[name] = value
    return value


__all__ = sorted(_OPERATOR_EXPORTS)
