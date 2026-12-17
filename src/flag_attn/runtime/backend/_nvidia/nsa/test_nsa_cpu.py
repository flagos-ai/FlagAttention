# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for NVIDIA NSA input and launch handling."""

from unittest.mock import MagicMock

import pytest
import torch

from . import compression, topk
from ._compat import contiguous
from .utils import validate_compressed_layout


def test_contiguous_offset_pair():
    offsets = torch.tensor([[0, 0], [1, 64], [3, 129]])
    pair = offsets[:, 0], offsets[:, 1]
    assert not any(x.is_contiguous() for x in pair)

    @contiguous
    def capture(cu_seqlens):
        return cu_seqlens

    for result in (capture(pair), capture(cu_seqlens=pair)):
        for actual, expected in zip(result, pair):
            assert actual.is_contiguous()
            assert torch.equal(actual, expected)


def test_compressed_layout():
    q = torch.empty(2, 129, 4, 16)
    k = torch.empty(2, 4, 1, 16)
    for tc in (2, 3):
        validate_compressed_layout(q, k[:, :tc], 129, 64, None, None)
    for tc in (1, 4):
        with pytest.raises(ValueError, match="Compressed length"):
            validate_compressed_layout(q, k[:, :tc], 129, 64, None, None)
    with pytest.raises(ValueError, match="keys and values"):
        compression.parallel_nsa_compression_fwd(q, k[:, :2], k[:, :3], 129, 64, 1.0)
    cu = torch.tensor([0, 129])
    with pytest.raises(ValueError, match="batch size one"):
        validate_compressed_layout(q, k, 129, 64, cu, cu)


def test_dkv_only_registers_allocator(monkeypatch):
    q = torch.empty(2, 129, 4, 16)
    k = torch.empty(2, 2, 1, 16)
    lse = torch.empty(q.shape[:3])
    calls = []
    kernel = MagicMock()
    kernel.__getitem__.return_value.side_effect = lambda **kw: calls.append(kw["USE_TMA"])
    monkeypatch.setattr(compression, "parallel_nsa_compression_bwd_kernel_dkv", kernel)
    monkeypatch.setattr(compression, "can_use_tma", lambda *args, **kwargs: True)
    monkeypatch.setattr(compression, "ensure_triton_allocator", lambda: calls.append("allocator"))
    monkeypatch.setenv("FLAG_ATTN_NSA_CMP_BWD_Q_TMA", "1")
    compression.parallel_nsa_compression_bwd(q, k, k, q, lse, q, delta=lse, need_dq=False)
    assert calls == ["allocator", True]


@pytest.mark.parametrize("dtype,tc,native", [(torch.float32, 257, False), (torch.float16, 256, False),
                                             (torch.bfloat16, 257, True)])
def test_streaming_topk_precision(monkeypatch, dtype, tc, native):
    kernel = MagicMock()
    monkeypatch.setattr(topk, "parallel_nsa_kernel_topk", kernel)
    monkeypatch.setattr(topk, "_HAS_NATIVE_TOPK", True)
    monkeypatch.setenv("FLAG_ATTN_NSA_NATIVE_TOPK", "1")
    monkeypatch.setenv("FLAG_ATTN_NSA_TWO_STAGE_TOPK", "0")
    q = torch.empty(1, 1, 16, 16, dtype=dtype)
    k = torch.empty(1, tc, 1, 16, dtype=dtype)
    topk.parallel_nsa_topk(q, k, tc * 64, None, 4)
    assert kernel.__getitem__.return_value.call_args.kwargs["USE_NATIVE_TOPK"] is native
