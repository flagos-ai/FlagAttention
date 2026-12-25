# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

from flag_attn.hpc_ops_attention import _generic_hy3_attention_prepare
from flag_attn.hpc_ops_attention.prefill.attention_blocksparse_prefill_fp8 import (
    attention_with_kvcache_blocksparse_prefill_fp8_triton,
)

from .decode import (
    attention_decode_dynamic as attention_decode_dynamic,
    attention_decode_static as attention_decode_static,
    try_prepare_hygon_decode,
)
from .fp8 import attention_prefill_hygon


def hy3_attention_prepare(inputs, *, variant):
    workspace = try_prepare_hygon_decode(inputs, variant=variant)
    if workspace is not None:
        return workspace
    return _generic_hy3_attention_prepare(inputs, variant=variant)


def attention_prefill(q, *args, **kwargs):
    if q.device.type == "cuda" and torch.version.hip is not None:
        return attention_prefill_hygon(q, *args, **kwargs)
    return attention_with_kvcache_blocksparse_prefill_fp8_triton(q, *args, **kwargs)
