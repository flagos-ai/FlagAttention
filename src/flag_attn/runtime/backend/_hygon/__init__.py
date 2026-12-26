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

from types import SimpleNamespace

import torch
import importlib
# Hygon PyTorch exposes its device through the CUDA-compatible API.
device = SimpleNamespace(vendor_name="hygon", name="cuda")
torch_device_fn = torch.cuda


class _Error:
    @staticmethod
    def backend_not_support(device_name):
        raise RuntimeError(f"Backend {device_name!r} is not supported")


error = _Error()




_OPERATOR_EXPORTS = {
    "hy3_attention": (".hpc_ops_attention", "attention_prefill"),
    "hy3_attention_prepare": (".hpc_ops_attention", "hy3_attention_prepare"),
    "hy3_attention_decode_fp8_qk_static": (".hpc_ops_attention", "attention_decode_static"),
    "hy3_attention_decode_fp8_kv_static": (".hpc_ops_attention", "attention_decode_static"),
    "hy3_attention_decode_bf16_dynamic": (".hpc_ops_attention", "attention_decode_dynamic"),
    "hy3_attention_decode_fp8_qk_dynamic": (".hpc_ops_attention", "attention_decode_dynamic"),
    "hy3_attention_decode_fp8_kv_dynamic": (".hpc_ops_attention", "attention_decode_dynamic"),
    "infllmv2_attention": (".infllmv2.operator", "infllmv2_attention"),
    "infllmv2_decode": (".infllmv2.operator", "infllmv2_decode"),
    "infllmv2_dense_packed": (".infllmv2.operator", "_dense_packed"),
    "infllmv2_sparse_attention": (".infllmv2.forward", "sparse_attention"),
    "infllmv2_stage1": (".infllmv2.forward", "stage1"),
    "infllmv2_select_blocks": (".infllmv2.forward", "select_blocks"),
    "parallel_parallax": (".FLA.parallax.parallel", "parallel_parallax"),
    "parallax_decode": (".FLA.parallax.decode", "parallax_decode"),
    "parallax_attn_with_kvcache": (".FLA.parallax.decode", "parallax_attn_with_kvcache"),
    "chunk_gdn2": (".FLA.gdn2", "chunk_gdn2"),
    "sage_attention": (".sageattention.attn_qk_int8_per_block", "forward"),
    "sage_attention_forward": (".sageattention.attn_qk_int8_per_block", "forward"),
    "inkling_fa4_get_backend": (".inkling_fa4", "get_backend"),
    "inkling_fa4_rel_attention": (".inkling_fa4", "inkling_fa4_rel_attention"),
    "inkling_fa4_rel_attention_tle": (".inkling_fa4.inkling_fa4", "_unsupported_tle"),
    "inkling_fa4_rel_attention_triton": (".inkling_fa4", "inkling_fa4_rel_attention_triton"),
    "inkling_fa4_tle_available": (".inkling_fa4", "tle_available"),
    "SPARSE_BLOCK_SIZE": (".msa.index_topk", "SPARSE_BLOCK_SIZE"),
    "chunk_kda_fwd_infer": (".FLA.kda.chunk_kda", "chunk_kda_fwd_infer"),
    "parallel_nsa": (".FLA.nsa.parallel_nsa", "parallel_nsa"),
    "parallel_moba": (".FLA.moba.parallel", "parallel_moba"),
    "parallel_nsa_compression": (".FLA.nsa.parallel_nsa_compression", "parallel_nsa_compression"),
    "chunk_kda_fwd_infer": (".FLA.kda.chunk", "chunk_kda_fwd_infer"),
    "parallel_nsa": (".FLA.nsa.parallel", "parallel_nsa"),
    "parallel_nsa_compression": (".FLA.nsa.compression", "parallel_nsa_compression"),
    "parallel_wall_attn": (".FLA.wall_attn.parallel", "parallel_wall_attn"),
    "parallel_wall_attn_decode": (".FLA.wall_attn.decode", "parallel_wall_attn_decode"),
    "wall_attn_build_kv_cache": (".FLA.wall_attn.decode", "build_wall_kv_cache"),
    "chunk_gated_delta_rule": (".FLA.gated_delta_rule.api", "chunk_gated_delta_rule"),
    "chunk_gla": (".FLA.gla", "chunk_gla"),
    "chunk_log_linear_attn": (".FLA.log_linear_attn", "chunk_log_linear_attn"),
    "log_linear_attn": (".FLA.log_linear_attn", "log_linear_attn"),
    "forgetting_attention_fwd_config": (".forgetting_attention.parallel", "get_fwd_config"),
    "parallel_forgetting_attn": (".forgetting_attention", "parallel_forgetting_attn"),
    "fused_attnres": (".FLA.attnres", "fused_attnres"),
    "minimax_m3_index_decode": (".msa", "minimax_m3_index_decode"),
    "minimax_m3_index_decode_score": (".msa", "minimax_m3_index_decode_score"),
    "minimax_m3_index_score": (".msa", "minimax_m3_index_score"),
    "minimax_m3_index_topk": (".msa", "minimax_m3_index_topk"),
    "minimax_m3_sparse_attn": (".msa", "minimax_m3_sparse_attn"),
    # The public minimax_m3_sparse_attn is a stage facade that resolves its
    # prefill primitive under this private name, so the plain key above never
    # reaches the prefill path on its own.
    "_minimax_m3_sparse_attn_prefill": (".msa", "minimax_m3_sparse_attn"),
    "minimax_m3_sparse_attn_decode": (".msa", "minimax_m3_sparse_attn_decode"),
    "diffkv_attention": (".diffkv.api", "diffkv_attention"),
    "chunk_triadic_gdn": (".triadic_gdn.chunk", "chunk_triadic_gdn"),
}


def __getattr__(name: str):
    try:
        module, symbol = _OPERATOR_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(importlib.import_module(module, __name__), symbol)
    globals()[name] = value
    return value


__all__ = ["device", "torch_device_fn", "error", *sorted(_OPERATOR_EXPORTS)]
