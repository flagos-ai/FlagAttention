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

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl


@triton.jit
def _row_sum(x, BD: tl.constexpr):
    # Reduce adjacent elements locally before the cross-warp reduction.
    partials = tl.sum(tl.reshape(x, (BD // 8, 8)), axis=1)
    return tl.sum(partials, axis=0)


@triton.jit
def _fused_attnres_fwd_kernel(
    query,
    residuals,
    rms_weight,
    output_rms_weight,
    output,
    logit,
    lse,
    SHAPE: tl.constexpr,
    eps: tl.constexpr,
    scale: tl.constexpr,
):
    L: tl.constexpr = SHAPE[0]
    D: tl.constexpr = SHAPE[1]
    BD: tl.constexpr = SHAPE[2]
    HAS_ONORM: tl.constexpr = output_rms_weight is not None
    RETURN_WEIGHTS: tl.constexpr = logit is not None
    N = tl.num_programs(0).to(tl.int64)
    row = tl.program_id(0).to(tl.int64)
    offsets_d = tl.arange(0, BD)
    mask_d = offsets_d < D

    query_values = tl.load(query + offsets_d, mask=mask_d, other=0.0).to(tl.float32)
    weight_values = tl.load(rms_weight + offsets_d, mask=mask_d, other=0.0).to(tl.float32)
    query_weight = query_values * weight_values

    output_values = tl.zeros([BD], dtype=tl.float32)
    maximum = -float("inf")
    denominator = 0.0
    # Unroll only pointer selection so just one residual vector stays live at a time.
    for source in range(L):
        ptr = residuals[0]
        for i in tl.static_range(1, L):
            ptr = tl.where(source == i, residuals[i], ptr)
        residual_values = tl.load(ptr + row * D + offsets_d, mask=mask_d, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(_row_sum(residual_values * residual_values, BD) / D + eps)
        source_logit = _row_sum(residual_values * query_weight, BD) * rstd
        if RETURN_WEIGHTS:
            tl.store(logit + source * N + row, source_logit)

        score = source_logit * scale
        new_maximum = tl.maximum(maximum, score)
        rescale = tl.exp(maximum - new_maximum)
        weight = tl.exp(score - new_maximum)
        denominator = denominator * rescale + weight
        output_values = output_values * rescale + weight * residual_values
        maximum = new_maximum
    output_values /= denominator

    if HAS_ONORM:
        output_rstd = tl.rsqrt(_row_sum(output_values * output_values, BD) / D + eps)
        output_weight = tl.load(output_rms_weight + offsets_d, mask=mask_d, other=0.0).to(tl.float32)
        output_values *= output_rstd * output_weight

    tl.store(output + row * D + offsets_d, output_values.to(output.dtype.element_ty), mask=mask_d)
    if RETURN_WEIGHTS:
        tl.store(lse + row, maximum + tl.log(denominator))


def _validate_inputs(
    query: torch.Tensor,
    residuals: Sequence[torch.Tensor],
    rms_weight: torch.Tensor,
    output_rms_weight: torch.Tensor | None,
) -> None:
    if not residuals:
        raise ValueError("residuals must contain at least one tensor")
    if len(residuals) > 16:
        raise ValueError(f"fused_attnres supports at most 16 residual sources, got {len(residuals)}")

    reference = residuals[0]
    if reference.device.type != "musa":
        raise ValueError("fused_attnres requires MUSA tensors")
    if reference.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"fused_attnres supports float16 and bfloat16 residuals, got {reference.dtype}")
    if reference.ndim == 0:
        raise ValueError("residual tensors must have at least one dimension")
    hidden_size = reference.shape[-1]
    if not 0 < hidden_size <= 8192:
        raise ValueError(f"fused_attnres requires 0 < hidden_size <= 8192, got {hidden_size}")

    for index, residual in enumerate(residuals):
        if residual.shape != reference.shape:
            raise ValueError(
                f"residual {index} has shape {tuple(residual.shape)}, expected {tuple(reference.shape)}"
            )
        if residual.device != reference.device or residual.dtype != reference.dtype:
            raise ValueError("all residual tensors must have the same device and dtype")

    for name, tensor in (("query", query), ("rms_weight", rms_weight)):
        if tensor.device != reference.device or tensor.dtype != reference.dtype:
            raise ValueError(f"{name} must have the same device and dtype as residuals")
        if tensor.numel() != hidden_size:
            raise ValueError(f"{name} must contain {hidden_size} elements, got {tensor.numel()}")
    if output_rms_weight is not None:
        if output_rms_weight.device != reference.device or output_rms_weight.dtype != reference.dtype:
            raise ValueError("output_rms_weight must have the same device and dtype as residuals")
        if output_rms_weight.numel() != hidden_size:
            raise ValueError(
                f"output_rms_weight must contain {hidden_size} elements, got {output_rms_weight.numel()}"
            )


def fused_attnres(
    query: torch.Tensor,
    residuals: Sequence[torch.Tensor],
    rms_weight: torch.Tensor,
    output_rms_weight: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
    scale: float = 1.0,
    return_weights: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply forward-only Attention Residuals aggregation.

    Each residual source is RMS-normalized for scoring against ``query``. A
    running softmax mixes the original residuals in a single pass.
    ``output_rms_weight`` optionally fuses the RMSNorm for the following sublayer.

    This API is intended for inference and does not provide an autograd formula.
    It is optimized for Kimi K3 shapes (``hidden_size=7168``, up to 9 sources),
    and supports up to 16 sources and hidden sizes up to 8192.
    """
    _validate_inputs(query, residuals, rms_weight, output_rms_weight)

    output_shape = residuals[0].shape
    hidden_size = output_shape[-1]
    contiguous_residuals = tuple(residual.contiguous() for residual in residuals)
    num_rows = contiguous_residuals[0].numel() // hidden_size

    output = torch.empty_like(contiguous_residuals[0])
    if return_weights:
        logit = torch.empty((len(residuals), num_rows), device=output.device, dtype=torch.float32)
        lse = torch.empty((num_rows,), device=output.device, dtype=torch.float32)
    else:
        logit = lse = None

    if num_rows == 0:
        if return_weights:
            return output, logit.view(len(residuals), *output_shape[:-1])
        return output

    _fused_attnres_fwd_kernel[(num_rows,)](
        query=query.contiguous(),
        residuals=contiguous_residuals,
        rms_weight=rms_weight.contiguous(),
        output_rms_weight=None if output_rms_weight is None else output_rms_weight.contiguous(),
        output=output,
        logit=logit,
        lse=lse,
        SHAPE=(len(residuals), hidden_size, max(8, triton.next_power_of_2(hidden_size))),
        eps=rms_eps,
        scale=scale,
        num_warps=8,
        num_stages=1,
    )

    if return_weights:
        probability = (logit * scale - lse[None, :]).exp()
        return output, probability.view(len(residuals), *output_shape[:-1])
    return output

