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

"""Ascend correctness implementation of HY3 BF16 dynamic decode."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..bf16 import (
    AscendBF16MTP1Workspace,
    attention_decode_ascend_bf16_mtp1,
    attention_decode_ascend_bf16_mtp2,
    attention_decode_ascend_bf16_mtp3,
    attention_decode_ascend_bf16_mtp4,
    prepare_ascend_bf16_mtp1_workspace,
    prepare_ascend_bf16_mtp2_workspace,
    prepare_ascend_bf16_mtp3_workspace,
    prepare_ascend_bf16_mtp4_workspace,
    refresh_ascend_bf16_mtp1_task_map,
)


BLOCK_SIZE = 64
HEAD_DIM = 128


@dataclass
class DynamicBF16Inputs:
    q: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    block_ids: torch.Tensor
    kv_lens: torch.Tensor
    layout: str

    @property
    def batch(self) -> int:
        return int(self.kv_lens.numel())

    @property
    def mtp(self) -> int:
        if self.batch == 0 or self.q.shape[0] % self.batch:
            raise ValueError("q leading dimension must equal batch * MTP")
        return int(self.q.shape[0] // self.batch)


DynamicBF16Workspace = AscendBF16MTP1Workspace


def _validate(inputs: DynamicBF16Inputs) -> tuple[int, int, int]:
    q = inputs.q
    k_cache = inputs.k_cache
    v_cache = inputs.v_cache
    block_ids = inputs.block_ids
    kv_lens = inputs.kv_lens
    layout = inputs.layout

    if layout not in ("NHD", "HND"):
        raise ValueError("layout must be 'NHD' or 'HND'")
    if q.dtype != torch.bfloat16 or q.ndim != 3 or q.shape[-1] != HEAD_DIM:
        raise ValueError("q must be BF16 [batch * MTP, Hq, 128]")
    if q.stride(2) != 1:
        raise ValueError("q head dimension must be contiguous")

    batch = kv_lens.numel()
    q_leading = q.shape[0]
    if batch == 0 or q_leading % batch:
        raise ValueError("q leading dimension must equal batch * MTP")
    mtp = q_leading // batch
    if mtp not in (1, 2, 3, 4):
        raise NotImplementedError("Ascend BF16 dynamic decode supports MTP=1, MTP=2, MTP=3, or MTP=4")

    dev = q.device
    if dev.type != "npu":
        raise ValueError("Ascend BF16 dynamic decode requires NPU tensors")
    if (
        k_cache.device != dev
        or v_cache.device != dev
        or block_ids.device != dev
        or kv_lens.device != dev
    ):
        raise ValueError("all inputs must be on the same NPU device")

    if k_cache.dtype != torch.bfloat16:
        raise ValueError("k_cache must be bfloat16")
    if k_cache.ndim != 4 or k_cache.shape[1] != BLOCK_SIZE or k_cache.shape[3] != HEAD_DIM:
        raise ValueError("k_cache must have logical shape [block,64,Hkv,128]")
    if k_cache.stride(3) != 1:
        raise ValueError("k_cache head dimension must be contiguous")
    if v_cache.dtype != torch.bfloat16:
        raise ValueError("v_cache must be bfloat16")
    if v_cache.ndim != 4 or v_cache.shape[1] != BLOCK_SIZE or v_cache.shape[3] != HEAD_DIM:
        raise ValueError("v_cache must have logical shape [block,64,Hkv,128]")
    if v_cache.stride(3) != 1:
        raise ValueError("v_cache head dimension must be contiguous")

    if block_ids.dtype != torch.int32 or block_ids.ndim != 2:
        raise ValueError("block_ids must be rank-2 int32")
    if kv_lens.dtype != torch.int32 or kv_lens.ndim != 1:
        raise ValueError("kv_lens must be rank-1 int32")

    hq = int(q.shape[1])
    hkv = int(k_cache.shape[2])
    if (hkv, hq) not in ((1, 8), (4, 32)):
        raise ValueError("BF16 dynamic decode requires official GQA8 heads")
    if v_cache.shape[2] != hkv:
        raise ValueError("K and V caches must have the same number of heads")
    if hkv > 1:
        inferred_k = "HND" if k_cache.stride(2) > k_cache.stride(1) else "NHD"
        inferred_v = "HND" if v_cache.stride(2) > v_cache.stride(1) else "NHD"
        if inferred_k != layout or inferred_v != layout:
            raise ValueError("explicit layout does not match cache strides")
    return mtp, hq, hkv


def prepare_dynamic_bf16_workspace(
    inputs: DynamicBF16Inputs,
) -> DynamicBF16Workspace:
    mtp, _, _ = _validate(inputs)
    if mtp == 1:
        ws = prepare_ascend_bf16_mtp1_workspace(inputs)
    elif mtp == 2:
        ws = prepare_ascend_bf16_mtp2_workspace(inputs)
    elif mtp == 3:
        ws = prepare_ascend_bf16_mtp3_workspace(inputs)
    else:
        ws = prepare_ascend_bf16_mtp4_workspace(inputs)
    ws._validated_key = (
        inputs.q,
        inputs.k_cache,
        inputs.v_cache,
        inputs.block_ids,
        inputs.kv_lens,
        inputs.layout,
    )
    ws._validated_mtp = mtp
    return ws


def attention_decode_bf16_dynamic(
    inputs: DynamicBF16Inputs,
    workspace: DynamicBF16Workspace,
) -> torch.Tensor:
    vkey = getattr(workspace, "_validated_key", None)
    if (
        vkey is not None
        and inputs.q is vkey[0]
        and inputs.k_cache is vkey[1]
        and inputs.v_cache is vkey[2]
        and inputs.block_ids is vkey[3]
        and inputs.kv_lens is vkey[4]
        and inputs.layout == vkey[5]
    ):
        mtp = workspace._validated_mtp
    else:
        mtp, _, _ = _validate(inputs)
        workspace._validated_key = (
            inputs.q,
            inputs.k_cache,
            inputs.v_cache,
            inputs.block_ids,
            inputs.kv_lens,
            inputs.layout,
        )
        workspace._validated_mtp = mtp
    if mtp == 1:
        return attention_decode_ascend_bf16_mtp1(inputs, workspace)
    if mtp == 2:
        return attention_decode_ascend_bf16_mtp2(inputs, workspace)
    if mtp == 3:
        return attention_decode_ascend_bf16_mtp3(inputs, workspace)
    return attention_decode_ascend_bf16_mtp4(inputs, workspace)


def refresh_dynamic_bf16_task_map(
    inputs: DynamicBF16Inputs,
    workspace: DynamicBF16Workspace,
) -> None:
    _validate(inputs)
    refresh_ascend_bf16_mtp1_task_map(inputs, workspace)


def bf16_dynamic_workspace_is_reset(
    workspace: DynamicBF16Workspace,
) -> bool:
    del workspace
    return True
