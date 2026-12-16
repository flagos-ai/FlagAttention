# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Lazily imported Ascend InfLLM-V2 entries.

The registry imports this package when an operator name is resolved, so the
implementation modules stay unimported until the operator is actually called.
The signatures mirror the generic entries so callers and introspection see the
same public API.
"""


def infllmv2_attention(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *, config=None, softmax_scale=None,
):
    from .operator import infllmv2_attention as implementation

    return implementation(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        config=config, softmax_scale=softmax_scale,
    )


def infllmv2_decode(q, k_cache, v_cache, cu_seqlens_k, max_seqlen_k, *, config=None, softmax_scale=None):
    from .operator import infllmv2_decode as implementation

    return implementation(
        q, k_cache, v_cache, cu_seqlens_k, max_seqlen_k,
        config=config, softmax_scale=softmax_scale,
    )


__all__ = ["infllmv2_attention", "infllmv2_decode"]
