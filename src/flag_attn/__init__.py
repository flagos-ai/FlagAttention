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

from importlib import import_module

from flag_attn import runtime

device = runtime.device.name
vendor_name = runtime.device.vendor_name
vendor = vendor_name
backend_info = runtime.device

try:
    from ._version import version as __version__
    from ._version import version_tuple
except ImportError:
    __version__ = "0.0.0"
    version_tuple = (0, 0, 0)

# Entries are (module, attribute, backend operator). Omitted fields default
# to the public name. A None backend operator lets the entry handle dispatch.
_OPERATOR_EXPORTS = {
    "chunk_gated_delta_rule_fwd": ("FLA.gated_delta_rule.chunk",),
    "fused_recurrent_gated_delta_rule_packed_decode": ("FLA.gated_delta_rule.packed_decode",),
    "fused_recurrent_gated_delta_rule_fwd": ("FLA.gated_delta_rule.fused_recurrent",),
    "sage_attention": ("sageattention.attn_qk_int8_per_block", "forward"),
    "parallel_nsa": ("nsa", "parallel_nsa", None),
    "parallel_nsa_compression": ("nsa.compression",),
    "parallel_moba": ("FLA.moba.parallel",),
    "parallel_forgetting_attn": ("forgetting.parallel", "parallel_forgetting_attn", None),
    "prepare_forgetting_attention": ("forgetting.parallel", "prepare", None),
    "capture_forgetting_attention": ("forgetting.launch", "capture", None),
    "log_linear_attn": ("FLA.log_linear_attn.chunk_tle",),
    "diffkv_attention": ("diffkv.api",),
    "hy3_attention": ("hpc_ops_attention", "hy3_attention", None),
    "hy3_attention_prepare": ("hpc_ops_attention", "hy3_attention_prepare", None),
    "hy3_attention_workspace_is_reset": ("hpc_ops_attention", "hy3_attention_workspace_is_reset", None),
    "Hy3StaticBF16Inputs": ("hpc_ops_attention.decode.inputs", "StaticBF16Inputs", None),
    "Hy3DynamicBF16Inputs": ("hpc_ops_attention.decode.inputs", "DynamicBF16Inputs", None),
    "Hy3FP8DecodeInputs": ("hpc_ops_attention.decode.inputs", "FP8DecodeInputs", None),
    "HY3_DECODE_CASES": ("hpc_ops_attention.decode.inputs", "OFFICIAL_CASES", None),
    "parallel_parallax": ("FLA.parallax", "parallel_parallax", None),
    "fused_attnres": ("FLA.attnres",),
    "inkling_fa4_rel_attention": ("inkling_fa4",),
    "piecewise_attention": ("piecewise", "attention"),
    "flash_attention": ("flash", "attention"),
    "flash_attention_split_kv": ("split_kv", "attention"),
    "paged_attention": ("paged", "attention"),
    "chunk_log_linear_attn": ("FLA.log_linear_attn",),
    "chunk_gated_delta_rule": ("FLA.gated_delta_rule",),
    "chunk_gla": ("FLA.gated_linear_attention.chunk",),
    "chunk_gka": ("FLA.gka.chunk",),
    "fused_recurrent_gka": ("FLA.gka.fused_recurrent",),
    "chunk_mesa_net": ("FLA.mesa_net.chunk",),
    "mesa_net_decoding_one_step": ("FLA.mesa_net.decoding_one_step",),
    "chunk_gdn2": ("gdn2.chunk",),
    "chunk_kda": ("FLA.chunk_kda", "chunk_kda_fwd_infer", "chunk_kda_fwd_infer"),
    "infllmv2_compress_k": ("infllmv2.forward", "compress_k"),
    "infllmv2_stage1": ("infllmv2.forward", "stage1"),
    "infllmv2_pool_scores": ("infllmv2.forward", "pool_scores"),
    "infllmv2_select_blocks": ("infllmv2.forward", "select_blocks"),
    "infllmv2_sparse_attention": ("infllmv2.forward", "sparse_attention"),
    "InfLLMV2Config": ("infllmv2",),
    "infllmv2_attention": ("infllmv2", "infllmv2_attention", None),
    "infllmv2_decode": ("infllmv2",),
    "SPARSE_BLOCK_SIZE": ("minimax_sparse_attention.index_topk",),
    "minimax_m3_index_decode": ("minimax_sparse_attention.index_topk",),
    "minimax_m3_index_decode_score": ("minimax_sparse_attention.index_topk",),
    "minimax_m3_index_score": ("minimax_sparse_attention.index_topk",),
    "minimax_m3_index_topk": ("minimax_sparse_attention.index_topk",),
    "minimax_m3_sparse_attn": ("minimax_sparse_attention", "minimax_m3_sparse_attn", None),
    "minimax_m3_sparse_attn_decode": ("minimax_sparse_attention.sparse_attn",),
    "parallel_wall_attn": ("FLA.wall_attn",),
    "parallel_path_attn": ("FLA.path_attn.parallel",),
    "attention_with_kvcache_prefill_bf16": (
        "hpc_ops_attention.prefill.attention_prefill_bf16",
        "attention_with_kvcache_prefill_bf16",
        None,
    ),
    "attention_prefill_bf16": (
        "hpc_ops_attention.prefill.attention_prefill_bf16",
        "attention_prefill_bf16",
        None,
    ),
    "attention_with_kvcache_blocksparse_prefill_fp8": (
        "hpc_ops_attention.prefill.attention_blocksparse_prefill_fp8",
        "attention_with_kvcache_blocksparse_prefill_fp8",
        "hy3_attention",
    ),
    "attention_decode_bf16_static": (
        "hpc_ops_attention.decode.static.bf16_static",
        "attention_decode_bf16_static",
        "hy3_attention_decode_bf16_static",
    ),
    "attention_decode_bf16_dynamic": (
        "hpc_ops_attention.decode.dynamic.bf16_dynamic",
        "attention_decode_bf16_dynamic",
        "hy3_attention_decode_bf16_dynamic",
    ),
    "attention_decode_fp8": (
        "hpc_ops_attention.decode.static.fp8_qkpertoken_perhead_vperhead_static",
        "attention_decode_fp8",
        "hy3_attention_decode_fp8_qk_static",
    ),
    "chunk_kda_fwd_infer": ("FLA.chunk_kda",),
    "forgetting_attention": ("forgetting.parallel", "forgetting_attention", "parallel_forgetting_attn"),
    "parallax_decode": ("FLA.parallax", "parallax_decode", None),
    "parallax_attn_with_kvcache": ("FLA.parallax", "parallax_attn_with_kvcache", None),
    "forgetting_attention": ("forgetting.parallel", "forgetting_attention", None),
    "parallax_decode": ("FLA.parallax.decode",),
    "parallax_attn_with_kvcache": ("FLA.parallax.decode",),
}


def __getattr__(name: str):
    """Load optional attention kernels and test helpers only when accessed."""
    if name == "testing":
        value = import_module(f"{__name__}.testing")
        globals()[name] = value
        return value
    try:
        module, *options = _OPERATOR_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

    module = f"{__name__}.{module}"
    attribute = options[0] if options else name
    operator = options[1] if len(options) > 1 else name
    if operator is None:
        value = getattr(import_module(module), attribute)
    else:
        value = runtime.backend.resolve_operator(operator, module, attribute)
    globals()[name] = value
    return value


__all__ = [*_OPERATOR_EXPORTS, "device", "vendor", "vendor_name", "backend_info"]
