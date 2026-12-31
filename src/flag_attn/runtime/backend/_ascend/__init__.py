# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
import importlib

_OPERATOR_EXPORTS = {
    "infllmv2_attention": (".infllmv2", "infllmv2_attention"),
    "infllmv2_decode": (".infllmv2", "infllmv2_decode"),
    "infllmv2_stage1": (".infllmv2.forward", "stage1"),
    "infllmv2_select_blocks": (".infllmv2.forward", "select_blocks"),
    "SPARSE_BLOCK_SIZE": (".msa", "SPARSE_BLOCK_SIZE"),
    "minimax_m3_index_score": (".msa", "minimax_m3_index_score"),
    "minimax_m3_index_topk": (".msa", "minimax_m3_index_topk"),
    "minimax_m3_index_decode_score": (".msa", "minimax_m3_index_decode_score"),
    "minimax_m3_index_decode": (".msa", "minimax_m3_index_decode"),
    "minimax_m3_sparse_attn": (".msa", "minimax_m3_sparse_attn"),
    "minimax_m3_sparse_attn_decode": (".msa", "minimax_m3_sparse_attn_decode"),
    "chunk_gated_delta_rule": (".FLA.gated_delta_rule.api", "chunk_gated_delta_rule"),
    "chunk_gated_delta_rule_fwd": (".FLA.gated_delta_rule.chunk", "chunk_gated_delta_rule_fwd"),
    "fused_recurrent_gated_delta_rule_fwd": (
        ".FLA.gated_delta_rule.fused_recurrent",
        "fused_recurrent_gated_delta_rule_fwd",
    ),
    "fused_recurrent_gated_delta_rule_packed_decode": (
        ".FLA.gated_delta_rule.fused_recurrent",
        "fused_recurrent_gated_delta_rule_packed_decode",
    ),
    "chunk_gdn2": (".gdn2", "chunk_gdn2"),
    "diffkv_attention": (".diffkv.api", "diffkv_attention"),
    "inkling_fa4_rel_attention": (".inkling_fa4.api", "inkling_fa4_rel_attention"),
    "log_linear_attn": (".FLA.log_linear_attn.chunk", "log_linear_attn"),
    "chunk_log_linear_attn": (".FLA.log_linear_attn.chunk", "chunk_log_linear_attn"),
    "parallel_moba": (".FLA.moba.parallel", "parallel_moba"),
    "parallel_path_attn": (".FLA.path_attn.parallel", "parallel_path_attn"),
    "parallel_forgetting_attn": (".forgetting_attention", "parallel_forgetting_attn"),
    "forgetting_attention_fwd_config": (".forgetting_attention", "get_fwd_config"),
    "chunk_gla": (".FLA.gated_linear_attention.api", "chunk_gla"),
    "chunk_gka": (".gka.chunk", "chunk_gka"),
    "fused_recurrent_gka": (".gka.fused_recurrent", "fused_recurrent_gka"),
    "chunk_mesa_net": (".mesa_net.chunk", "chunk_mesa_net"),
    "mesa_net_decoding_one_step": (".mesa_net.decoding_one_step", "mesa_net_decoding_one_step"),
    "chunk_triadic_gdn": (".triadic_gdn.chunk", "chunk_triadic_gdn"),
    "fused_recurrent_triadic_gdn": (".triadic_gdn.fused_recurrent", "fused_recurrent_triadic_gdn"),
    "parallel_parallax": (".parallax", "parallel_parallax"),
    "parallax_decode": (".parallax", "parallax_decode"),
    "parallax_attn_with_kvcache": (".parallax", "parallax_attn_with_kvcache"),
    "forward": (".attn_qk_int8_per_block", "forward"),
    "hy3_attention": (
        ".hpc_ops_attention.prefill.attention_blocksparse_prefill_bf16",
        "attention_with_kvcache_blocksparse_prefill_bf16",
    ),
    "hy3_attention_decode_bf16_static": (
        ".hpc_ops_attention.decode.static.bf16_static", "attention_decode_bf16_tle"),
    "hy3_attention_decode_bf16_dynamic": (
        ".hpc_ops_attention.decode.dynamic.bf16_dynamic", "attention_decode_bf16_dynamic"),
    "hy3_attention_prepare": (".hpc_ops_attention.api", "hy3_attention_prepare"),
    "fused_attnres": (".FLA.attnres", "fused_attnres"),
    "per_block_int8": (".ops", "quant_per_block_int8"),
    "quant_per_block_int8": (".ops", "quant_per_block_int8"),
    "sage_attention": (".attn_qk_int8_per_block", "forward"),
    "sage_attention_forward": (".attn_qk_int8_per_block", "forward"),
    "sage_attention_per_block_int8": (".ops", "quant_per_block_int8"),
    "parallel_wall_attn": (".FLA.wall_attn.api", "parallel_wall_attn"),
}

__all__ = sorted(_OPERATOR_EXPORTS)


def __getattr__(name):
    try:
        module_name, attribute_name = _OPERATOR_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(importlib.import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value
