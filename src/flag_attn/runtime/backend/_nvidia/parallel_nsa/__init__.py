# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Blackwell-optimized NVIDIA Native Sparse Attention."""

from .compression import (
    parallel_nsa_compression,
    parallel_nsa_compression_bwd,
    parallel_nsa_compression_fwd,
)
from .parallel import (
    fused_nsa_gate_combine,
    parallel_nsa,
    parallel_nsa_bwd,
    parallel_nsa_fwd,
    parallel_nsa_topk,
)

__all__ = [
    'parallel_nsa', 'parallel_nsa_compression', 'parallel_nsa_topk',
    'parallel_nsa_fwd', 'parallel_nsa_bwd', 'parallel_nsa_compression_fwd',
    'parallel_nsa_compression_bwd', 'fused_nsa_gate_combine',
]
