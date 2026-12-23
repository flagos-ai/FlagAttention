# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flag_attn.hpc_ops_attention import _generic_hy3_attention_prepare
from flag_attn.hpc_ops_attention.decode import (
    PureTritonMTPWorkspace,
    attention_decode_pure_triton_mtp,
    attention_decode_pure_triton_mtp1,
)
from flag_attn.hpc_ops_attention.prefill.attention_blocksparse_prefill_fp8 import (
    attention_with_kvcache_blocksparse_prefill_fp8_triton,
)

from .decode import HygonDecodeWorkspace, attention_decode_hygon, is_gfx936, prepare_hygon_decode, tle
from .fp8 import _gfx936_decode_e4m3, _gfx936_round_probability_e4m3


_DYNAMIC_QUANTIZATION = {"bf16_dynamic": -1, "fp8_qk_dynamic": 0, "fp8_kv_dynamic": 1}


def hy3_attention_prepare(inputs, *, variant):
    if variant in _DYNAMIC_QUANTIZATION and tle is not None and hasattr(tle, "cumsum") and is_gfx936(inputs.q.device):
        return prepare_hygon_decode(inputs, _DYNAMIC_QUANTIZATION[variant])
    return _generic_hy3_attention_prepare(inputs, variant=variant)


def attention_decode_dynamic(inputs, workspace):
    if isinstance(workspace, HygonDecodeWorkspace):
        return attention_decode_hygon(inputs, workspace)
    if isinstance(workspace, PureTritonMTPWorkspace):
        return attention_decode_pure_triton_mtp(inputs, workspace)
    return attention_decode_pure_triton_mtp1(inputs, workspace)


def attention_prefill(q, *args, **kwargs):
    if is_gfx936(q.device):
        return attention_with_kvcache_blocksparse_prefill_fp8_triton(
            q, *args, **kwargs,
            _block_m=64,
            _decode_fp8=_gfx936_decode_e4m3,
            _round_fp8=_gfx936_round_probability_e4m3,
        )
    return attention_with_kvcache_blocksparse_prefill_fp8_triton(q, *args, **kwargs)
