# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Ascend GDN2 implementation, separate from backend-wide common ops."""

from .chunk_fwd_infer import chunk_gdn2_fwd_infer


def chunk_gdn2(*args, **kwargs):
    # Keep explicit chunk_size choices. The dense C64 entry checks eligibility
    # and falls back to the original C16 path for all other inference modes.
    if len(args) <= 16:
        kwargs.setdefault("chunk_size", 64)
    return chunk_gdn2_fwd_infer(*args, **kwargs)


__all__ = ["chunk_gdn2"]
