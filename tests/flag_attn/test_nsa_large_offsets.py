# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0.

"""Exercise the first rows beyond the signed 32-bit element offset."""

import math

import pytest
import torch

from flag_attn.testing import backend as test_backend
from flag_attn.nsa.index import prepare_chunk_indices, prepare_chunk_offsets, prepare_token_indices
from flag_attn.nsa.bwd_preprocess import parallel_attn_bwd_preprocess
from flag_attn.nsa.compression import (
    parallel_nsa_compression_bwd_kernel_dkv,
    parallel_nsa_compression_bwd_kernel_dq,
    parallel_nsa_compression_fwd_kernel,
)

pytestmark = [
    pytest.mark.parallel_nsa,
    pytest.mark.skipif(not test_backend.is_nvidia(), reason="requires NVIDIA CUDA"),
]


def _require_memory(gib):
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < gib * 2**30:
        pytest.skip(f"needs {gib} GiB of free GPU memory")


def _guarded(shape, fill):
    # Keep even a regressed signed offset inside this allocation.
    boundary = 1 << 31
    storage = torch.zeros(boundary + torch.Size(shape).numel(), device="cuda", dtype=torch.bfloat16)
    return storage[boundary:].view(shape).fill_(fill)


def test_preprocess_large_offset():
    _require_memory(10)
    x = _guarded((8, 65537, 32, 128), 1)
    delta = parallel_attn_bwd_preprocess(x, x)
    assert (delta == 128).all()


@pytest.mark.parametrize("packed", [False, True])
def test_compression_large_offset(packed):
    _require_memory(20)
    # Batch 512 starts exactly at 2**31 elements. Use the same data for
    # Q and dO, and reuse the output buffer for dQ to bound peak memory.
    b, t, h, hq, d = 513, 128, 16, 256, 128
    q = _guarded((b, t, hq, d), 0)
    q[..., -1] = 1
    out = _guarded(q.shape, -1)
    k = q.new_zeros(b, 2, h, d)
    v = torch.zeros_like(k)
    k[:, 0, :, 0] = 1
    v[:, 0, :, -1] = 1
    lse = torch.empty(b, t, hq, device=q.device, dtype=torch.float32)
    cu = offsets = tokens = chunks = None
    if packed:
        cu = torch.arange(b + 1, device=q.device) * t
        offsets = prepare_chunk_offsets(cu, 64)
        tokens = prepare_token_indices(cu)
        chunks = prepare_chunk_indices(offsets, 64)
    batch, length = (1, b * t) if packed else (b, t)
    grid = (length, 1, batch * h)
    args = dict(
        q=q, k=k, v=v, lse=lse, scale=1.0, cu_seqlens=cu, chunk_offsets=offsets,
        T=length, H=h, HQ=hq, G=hq // h, K=d, V=d, BS=64, BK=d, BV=d,
    )
    parallel_nsa_compression_fwd_kernel[grid](o=out, token_indices=tokens, **args)
    # The last query sees two equally weighted blocks with distinct values.
    last_o = out[-1, -1, :, -1].clone()

    # Supply independent reference statistics to isolate both backward kernels.
    lse.zero_()
    lse[:, -1] = math.log(2)
    delta = torch.zeros_like(lse)
    delta[:, 63:-1] = 1
    delta[:, -1] = 0.5
    args.update(do=q, delta=delta, B=batch, BC=64)
    out.fill_(-1)
    parallel_nsa_compression_bwd_kernel_dq[grid](dq=out, token_indices=tokens, **args)

    dk, dv = torch.empty_like(k), torch.empty_like(v)
    parallel_nsa_compression_bwd_kernel_dkv[(1, b if packed else 1, batch * h)](
        dk=dk, dv=dv, TC=2 * b if packed else 2, chunk_indices=chunks, **args
    )
    torch.testing.assert_close(last_o, q.new_full((hq,), 0.5))
    torch.testing.assert_close(out[-1, -1, :, 0], q.new_full((hq,), 0.25))
    # Each KV head gets 16 contributions. Block 0 alone is visible for
    # 64 queries, then each block gets half the weight on the last query.
    torch.testing.assert_close(dk[-1, :, :, -1], q.new_tensor([4, -4])[:, None].expand(2, h))
    torch.testing.assert_close(dv[-1, :, :, -1], q.new_tensor([1032, 8])[:, None].expand(2, h))
