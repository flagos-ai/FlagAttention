# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from .attention_decode_bf16_dynamic import (
    PPUDynamicBF16Inputs,
    assign_attention_decode_task,
    attention_decode_bf16,
    get_attention_decode_task_workspace,
    prepare_decode,
)


def hy3_attention_prepare(inputs, *, variant):
    if variant == "bf16_dynamic":
        return prepare_decode(inputs)

    # The shared prepare entry point also serves unrelated decode variants.
    from flag_attn.hpc_ops_attention import _generic_hy3_attention_prepare

    return _generic_hy3_attention_prepare(inputs, variant=variant)


__all__ = [
    "hy3_attention_prepare",
    "PPUDynamicBF16Inputs",
    "attention_decode_bf16",
    "get_attention_decode_task_workspace",
    "assign_attention_decode_task",
]
