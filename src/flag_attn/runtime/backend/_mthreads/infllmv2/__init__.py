# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""MThreads InfLLMV2 attention."""

from .forward import (
    blockmask_to_uint64,
    max_pooling_1d,
    max_pooling_1d_varlen,
    select_kv_blocks,
    topk_to_uint64,
    uint64_to_bool,
)
from .infllmv2_attention import (
    InfLLMV2AttentionFunction,
    infllmv2_attention,
    infllmv2_attn_stage1,
    infllmv2_attn_varlen_func,
    infllmv2_attn_with_kvcache,
    infllmv2_decode,
)

__all__ = [
    "InfLLMV2AttentionFunction",
    "blockmask_to_uint64",
    "infllmv2_attention",
    "infllmv2_attn_stage1",
    "infllmv2_attn_varlen_func",
    "infllmv2_attn_with_kvcache",
    "infllmv2_decode",
    "max_pooling_1d",
    "max_pooling_1d_varlen",
    "select_kv_blocks",
    "topk_to_uint64",
    "uint64_to_bool",
]
