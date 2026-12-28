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

"""Portable HY3 attention with automatic runtime backend selection."""

from importlib import import_module
import os
from typing import Literal

from flag_attn.runtime.backend import resolve_operator

from . import decode, prefill

_HY3_DECODE_DISPATCH = {}

_HY3_DECODE_IMPLEMENTATIONS = {
    "bf16_static": ("static.bf16_static", "attention_decode_bf16_static"),
    "bf16_dynamic": ("dynamic.bf16_dynamic", "attention_decode_bf16_dynamic"),
    "fp8_qk_static": ("static.fp8_qkpertoken_perhead_vperhead_static", "attention_decode_fp8"),
    "fp8_qk_dynamic": ("dynamic.fp8_qkpertoken_perhead_vperhead_dynamic", "attention_decode_fp8"),
    "fp8_kv_static": ("static.fp8_qpertoken_perhead_kvpertensor_static", "attention_decode_fp8"),
    "fp8_kv_dynamic": ("dynamic.fp8_qpertoken_perhead_kvpertensor_dynamic", "attention_decode_fp8"),
}


def hy3_attention_prepare(inputs, *, stage: Literal["decode"] = "decode", variant):
    """Prepare a decode workspace using the same backend as hy3_attention."""
    if stage != "decode":
        raise ValueError("Hy3 workspace preparation only supports stage='decode'")
    if variant not in _HY3_DECODE_IMPLEMENTATIONS:
        raise ValueError(f"Unsupported Hy3 decode variant: {variant!r}")
    return resolve_operator(
        "hy3_attention_prepare",
        __name__,
        "_generic_hy3_attention_prepare",
    )(inputs, variant=variant)


def _generic_hy3_attention_prepare(inputs, *, variant):
    module_name, _ = _HY3_DECODE_IMPLEMENTATIONS[variant]
    function_name = {
        "bf16_static": "prepare_static_bf16_workspace",
        "bf16_dynamic": "prepare_dynamic_bf16_workspace",
    }.get(variant, "prepare_decode_workspace")
    return getattr(import_module(f"{__name__}.decode.{module_name}"), function_name)(inputs)


def hy3_attention_workspace_is_reset(workspace, *, variant):
    """Report whether a decode workspace can be safely replayed."""
    if variant not in _HY3_DECODE_IMPLEMENTATIONS:
        raise ValueError(f"Unsupported Hy3 decode variant: {variant!r}")
    if isinstance(workspace, (decode.PureTritonMTP1Workspace, decode.PureTritonMTPWorkspace)):
        return True
    if hasattr(workspace, "is_reset"):
        return workspace.is_reset()
    return resolve_operator(
        "hy3_attention_workspace_is_reset",
        __name__,
        "_generic_workspace_is_reset",
    )(workspace, variant=variant)


def _generic_workspace_is_reset(workspace, *, variant):
    raise TypeError(f"Not a portable HY3 decode workspace: {type(workspace)!r}")


def hy3_attention(
    *args,
    stage: Literal["prefill", "decode"] = "prefill",
    variant: Literal[
        "bf16", "bf16_paged",
        "bf16_static", "bf16_dynamic", "fp8_qk_static", "fp8_qk_dynamic", "fp8_kv_static", "fp8_kv_dynamic"
    ]
    | None = None,
    **kwargs,
):
    """Run Hy3 prefill or an explicitly selected decode implementation.

    Prefill defaults to block-sparse FP8. Use variant="bf16" for packed
    Q/K/V or "bf16_paged" for BF16 with a paged KV cache.
    Decode requires variant and forwards (inputs, workspace)
    unchanged. qk denotes per-token Q/K with per-head V quantization;
    kv denotes per-token Q with per-tensor K/V quantization. Prepare the
    workspace with hy3_attention_prepare using the same variant before calling.
    """
    if stage == "prefill":
        if variant == "bf16_paged":
            return prefill.attention_with_kvcache_prefill_bf16(*args, **kwargs)
        if variant == "bf16":
            return prefill.attention_prefill_bf16(*args, **kwargs)
        if variant is not None:
            raise ValueError("Hy3 prefill does not accept a decode variant")
        return resolve_operator(
            "hy3_attention",
            "flag_attn.hpc_ops_attention.prefill.attention_blocksparse_prefill_fp8",
            "attention_with_kvcache_blocksparse_prefill_fp8",
        )(*args, **kwargs)
    if stage != "decode":
        raise ValueError(f"Unsupported Hy3 stage: {stage!r}; expected 'prefill' or 'decode'")
    if os.environ.get("FLAG_ATTN_FORCE_GENERIC", "0") == "0":
        implementation = _HY3_DECODE_DISPATCH.get(variant)
        if implementation is None:
            try:
                module_name, function_name = _HY3_DECODE_IMPLEMENTATIONS[variant]
            except KeyError as exc:
                raise ValueError(
                    f"Hy3 decode requires variant in {tuple(_HY3_DECODE_IMPLEMENTATIONS)}; got {variant!r}"
                ) from exc
            implementation = resolve_operator(
                f"hy3_attention_decode_{variant}", f"{__name__}.decode.{module_name}", function_name
            )
            _HY3_DECODE_DISPATCH[variant] = implementation
        return implementation(*args, **kwargs)
    try:
        module_name, function_name = _HY3_DECODE_IMPLEMENTATIONS[variant]
    except KeyError as exc:
        raise ValueError(
            f"Hy3 decode requires variant in {tuple(_HY3_DECODE_IMPLEMENTATIONS)}; got {variant!r}"
        ) from exc
    implementation = resolve_operator(
        f"hy3_attention_decode_{variant}", f"{__name__}.decode.{module_name}", function_name
    )
    return implementation(*args, **kwargs)


__all__ = ["hy3_attention", "hy3_attention_prepare", "hy3_attention_workspace_is_reset", "decode", "prefill"]
