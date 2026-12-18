# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""MThreads Inkling relative attention."""

from .inkling_fa4_rel_attention import (
    get_backend,
    inkling_fa4_rel_attention,
    inkling_fa4_rel_attention_triton,
)

__all__ = [
    "get_backend",
    "inkling_fa4_rel_attention",
    "inkling_fa4_rel_attention_triton",
]
