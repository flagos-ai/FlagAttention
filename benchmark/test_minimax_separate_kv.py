# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Time Ascend separate paged K/V against PyTorch selected-page attention."""

import pytest
import torch

import flag_attn
from flag_attn.testing import backend
from benchmark.recording import BenchmarkRecorder

pytestmark = [
    pytest.mark.minimax_m3_sparse_attn,
    pytest.mark.skipif(flag_attn.runtime.device.vendor_name != "ascend", reason="Requires Ascend BF16 paged K/V"),
]


def _attention(q, cache, ids, table, seq, prefix, scale, output):
    # These benchmark cases have one request and one KV head.
    pages = table[0, ids[0].long()]
    key, value = (view[pages, :, 0].flatten(1, 2).float() for view in cache)
    scores = q.float() @ key.transpose(1, 2) * scale
    offsets = torch.arange(128, device=q.device)
    positions = (ids[0, :, :, None] * 128 + offsets).flatten(1)
    ends = torch.minimum(prefix + torch.arange(len(q), device=q.device), seq - 1)
    scores.masked_fill_(positions[:, None, :] > ends[:, None, None], -torch.inf)
    output.copy_(scores.softmax(-1) @ value)


@pytest.mark.parametrize("rows,length", [(1, 128), (1, 16384), (32, 4096)])
def test_separate_kv(request, record_property, rows, length):
    q = torch.randn(rows, 4, 128, dtype=torch.bfloat16, device="npu")
    pages = length // 128
    cache = torch.randn(pages, 2, 128, 1, 128, device=q.device, dtype=q.dtype).unbind(1)
    table = torch.arange(pages, device=q.device, dtype=torch.int32)[None, :]
    ids = torch.linspace(0, pages - 1, min(pages, 16), device=q.device).int().view(1, 1, -1).expand(1, rows, -1)
    seq = torch.full((1,), length, device=q.device, dtype=torch.int32)
    cu = torch.tensor([0, rows], device=q.device, dtype=torch.int32)
    prefix = seq - rows
    scale = 128**-0.5
    output = torch.empty_like(q)
    expected = torch.empty_like(q)

    def reference():
        _attention(q, cache, ids, table, seq, prefix, scale, expected)

    def run():
        if rows == 1:
            flag_attn.minimax_m3_sparse_attn_decode(q, cache, ids, table, seq, 1, scale, output, rows)
        else:
            flag_attn.minimax_m3_sparse_attn(q, cache, ids, table, cu, seq, prefix, rows, 1, scale, output)

    reference()
    run()
    torch.testing.assert_close(output.cpu(), expected.cpu(), atol=0.01, rtol=0.02)
    warmup = int(request.config.getoption("--warmup", default=25))
    rep = int(request.config.getoption("--iter", default=100))
    recorder = BenchmarkRecorder(record_property, op_name="minimax_m3_sparse_attn", dtype=q.dtype,
                                 mode="decode" if rows == 1 else "prefill", baseline="PyTorch")
    recorder.add(shape_detail=[rows, length, 4, 1, 128],
                 latency_base=backend.do_bench(reference, warmup=warmup, rep=rep, return_mode="median"),
                 latency=backend.do_bench(run, warmup=warmup, rep=rep, return_mode="median"))
    recorder.record()
