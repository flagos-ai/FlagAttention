# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Blackwell-optimized NVIDIA Native Sparse Attention."""

from .compression import (
    parallel_nsa_compression,
    parallel_nsa_compression_bwd,
    parallel_nsa_compression_fwd,
)
from .ops import (
    fused_nsa_gate_combine,
    fused_nsa_gate_combine_fwd_kernel,
    fused_nsa_gate_combine_backward_with_delta,
    nvidia_attn_bwd_preprocess,
    nvidia_mean_pooling,
    nvidia_mean_pooling_kv,
    nvidia_mean_pooling_kv_fwd,
    nvidia_mean_pooling_kv_bwd,
    parallel_attn_bwd_preprocess,
)
from .parallel import (
    FusedParallelNSACombinedFunction,
    parallel_nsa,
    parallel_nsa_bwd,
    parallel_nsa_fwd,
)
from .topk import (
    parallel_nsa_topk,
    parallel_nsa_kernel_topk,
    parallel_nsa_topk_scores_kernel,
    parallel_nsa_topk_select_kernel,
)

__all__ = [
    "can_use_compression_gluon",
    "compression_gluon_fwd",
    "parallel_nsa",
    "parallel_nsa_fwd",
    "parallel_nsa_bwd",
    "parallel_nsa_compression",
    "parallel_nsa_compression_fwd",
    "parallel_nsa_compression_bwd",
    "FusedParallelNSACombinedFunction",
    "nvidia_mean_pooling",
    "nvidia_attn_bwd_preprocess",
    "parallel_attn_bwd_preprocess",
    "nvidia_mean_pooling_kv",
    "nvidia_mean_pooling_kv_fwd",
    "nvidia_mean_pooling_kv_bwd",
    "fused_nsa_gate_combine",
    "fused_nsa_gate_combine_fwd_kernel",
    "fused_nsa_gate_combine_backward_with_delta",
    "parallel_nsa_topk",
    "parallel_nsa_kernel_topk",
    "parallel_nsa_topk_scores_kernel",
    "parallel_nsa_topk_select_kernel",
]

from .compression_gluon import can_use_compression_gluon, compression_gluon_fwd
