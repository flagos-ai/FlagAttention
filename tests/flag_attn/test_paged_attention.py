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


import torch
import pytest

from flag_attn.testing import backend as test_backend
import flag_attn

NUM_BLOCKS = 1000


pytestmark = pytest.mark.skipif(not test_backend.is_available(), reason="requires an available accelerator")

def base_paged_attention(
    num_seqs,
    num_query_heads,
    query_group_size,
    head_size,
    block_size,
    max_seq_len,
    num_splits=0,
    dtype=torch.float16,
    device=test_backend.device,
):
    torch.set_default_dtype(dtype)
    torch.set_default_device(device=device)

    num_kv_heads = num_query_heads // query_group_size

    context_lens = torch.randint(1, max_seq_len, [num_seqs], dtype=torch.int32)
    context_lens[0] = max_seq_len
    max_context_len = context_lens.max().item()
    max_num_blocks_per_seq = (max_context_len + block_size - 1) // block_size

    attn_scale = head_size**-0.5
    q = torch.empty(num_seqs, num_query_heads, head_size)
    q.uniform_(-attn_scale, attn_scale)

    k_cache = torch.empty(NUM_BLOCKS, num_kv_heads, block_size, head_size)
    k_cache.uniform_(-attn_scale, attn_scale)
    v_cache = torch.empty_like(k_cache)
    v_cache.uniform_(-attn_scale, attn_scale)

    # (NUM_SEQS, MAX_NUM_BLOCKS_PER_SEQ)
    block_tables = torch.randint(0, NUM_BLOCKS, (num_seqs, max_num_blocks_per_seq))

    out = flag_attn.paged_attention(
        q,
        k_cache,
        v_cache,
        context_lens,
        block_tables,
        attn_scale,
        max_context_len,
        num_splits,
    )

    ref_out = flag_attn.testing.paged_attention(
        q,
        k_cache,
        v_cache,
        block_tables,
        context_lens,
        attn_scale,
    )
    print(torch.abs(out - ref_out).max())
    assert torch.allclose(out, ref_out, atol=2e-3, rtol=1e-5)


@pytest.mark.parametrize("num_seqs", [1, 32])
@pytest.mark.parametrize("num_query_heads", [64])
@pytest.mark.parametrize("query_group_size", [1, 8])
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("block_size", [16, 128, 256])
@pytest.mark.parametrize("max_seq_len", [512, 4096])
def test_paged_attention_default(
    num_seqs,
    num_query_heads,
    query_group_size,
    head_size,
    block_size,
    max_seq_len,
    dtype=torch.float16,
    device=test_backend.device,
):
    base_paged_attention(
        num_seqs,
        num_query_heads,
        query_group_size,
        head_size,
        block_size,
        max_seq_len,
    )


@pytest.mark.parametrize("num_seqs", [1, 16])
@pytest.mark.parametrize("num_query_heads", [64])
@pytest.mark.parametrize("query_group_size", [1, 8])
@pytest.mark.parametrize("head_size", [32, 64])
@pytest.mark.parametrize("block_size", [16])
@pytest.mark.parametrize("max_seq_len", [2048])
@pytest.mark.parametrize("num_splits", [1, 2, 3, 4, 5, 6, 7, 8])
def test_paged_attention_by_num_splits(
    num_seqs,
    num_query_heads,
    query_group_size,
    head_size,
    block_size,
    max_seq_len,
    num_splits,
    dtype=torch.float16,
    device=test_backend.device,
):
    base_paged_attention(
        num_seqs,
        num_query_heads,
        query_group_size,
        head_size,
        block_size,
        max_seq_len,
        num_splits=num_splits,
    )

@pytest.mark.parametrize("num_seqs, num_query_heads, query_group_size, head_size, block_size, max_seq_len, num_splits", [
    (1, 12, 1, 64, 16, 2, 0),
    (16, 64, 8, 32, 16, 2048, 2),
    (16, 64, 1, 64, 16, 2048, 6),
])
def test_paged_attention_by_case(
    num_seqs,
    num_query_heads,
    query_group_size,
    head_size,
    block_size,
    max_seq_len,
    num_splits,
    dtype=torch.float16,
    device=test_backend.device,
):
    base_paged_attention(
        num_seqs,
        num_query_heads,
        query_group_size,
        head_size,
        block_size,
        max_seq_len,
        num_splits,
    )


@pytest.mark.parametrize("num_splits", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_paged_attention_mha_qk_fp32_accumulation(num_splits, dtype, device=test_backend.device):
    num_seqs, num_heads, head_size, block_size, context_len = 1, 1, 128, 16, 32
    num_blocks = context_len // block_size
    attn_scale = head_size**-0.5

    q = torch.zeros((num_seqs, num_heads, head_size), dtype=dtype, device=device)
    k_cache = torch.zeros((num_blocks, num_heads, block_size, head_size), dtype=dtype, device=device)
    v_cache = torch.zeros((num_blocks, num_heads, block_size, head_size), dtype=dtype, device=device)

    # Outlier channel whose raw product/sum overflows FP16 (260*260=67600 > 65504)
    # and loses precision in BF16 (256*256+16*16 rounds back to 65536).
    if dtype == torch.float16:
        q[0, 0, 0] = 260.0
        k_cache[:, 0, :, 0] = 260.0
        q[0, 0, 1] = 1.0
        k_cache[0, 0, 0, 1] = 2.0
    else:
        q[0, 0, 0] = 256.0
        k_cache[:, 0, :, 0] = 256.0
        q[0, 0, 1] = 16.0
        k_cache[0, 0, 0, 1] = 16.0

    v_cache[0, 0, 0, 0] = 1.0
    v_cache[0, 0, 1:, 0] = 0.25
    v_cache[1, 0, :, 0] = 0.25

    context_lens = torch.tensor([context_len], dtype=torch.int32, device=device)
    block_tables = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0)

    out = flag_attn.paged_attention(
        q,
        k_cache,
        v_cache,
        context_lens,
        block_tables,
        attn_scale,
        context_len,
        num_splits=num_splits,
    )
    ref_out = flag_attn.testing.paged_attention(
        q,
        k_cache,
        v_cache,
        block_tables,
        context_lens,
        attn_scale,
    )
    assert torch.isfinite(out).all()
    assert torch.allclose(out, ref_out, atol=2e-3, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_splits", [1, 2])
def test_paged_attention_mha_regular_values(dtype, num_splits, device=test_backend.device):
    gen = torch.Generator(device=device).manual_seed(0)
    num_seqs, num_heads, head_size, block_size, context_len = 2, 4, 64, 16, 48
    num_blocks = (context_len + block_size - 1) // block_size * num_seqs
    attn_scale = head_size**-0.5

    q = torch.empty((num_seqs, num_heads, head_size), dtype=dtype, device=device).uniform_(
        -attn_scale, attn_scale, generator=gen
    )
    k_cache = torch.empty((num_blocks, num_heads, block_size, head_size), dtype=dtype, device=device).uniform_(
        -attn_scale, attn_scale, generator=gen
    )
    v_cache = torch.empty_like(k_cache).uniform_(-attn_scale, attn_scale, generator=gen)
    context_lens = torch.tensor([context_len, 23], dtype=torch.int32, device=device)
    block_tables = torch.arange(num_blocks, dtype=torch.int32, device=device).view(num_seqs, -1)

    out = flag_attn.paged_attention(
        q,
        k_cache,
        v_cache,
        context_lens,
        block_tables,
        attn_scale,
        context_len,
        num_splits=num_splits,
    )
    ref_out = flag_attn.testing.paged_attention(
        q,
        k_cache,
        v_cache,
        block_tables,
        context_lens,
        attn_scale,
    )
    assert torch.allclose(out, ref_out, atol=2e-3, rtol=1e-5)
