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

"""Official CUDA packed-varlen baseline for InfLLM-V2 forward stages."""

from functools import partial

import torch


OP_NAME = "infllmv2_attention"
DTYPES = [torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# Matches PREFILL_CASES and DECODE_CASES in the InfLLM-V2 benchmark.
CASES = (
    ("dense-1x1024-d64", 1, 1024, 1024, 64, True),
    ("full-1x8192-d64", 1, 8192, 8192, 64, False),
    ("full-1x8192-d128", 1, 8192, 8192, 128, False),
    ("full-1x32768-d64", 1, 32768, 32768, 64, False),
    ("full-1x32768-d128", 1, 32768, 32768, 128, False),
    ("full-1x65536-d64", 1, 65536, 65536, 64, False),
    ("full-1x65536-d128", 1, 65536, 65536, 128, False),
    ("chunk-1x128x16384-d64", 1, 128, 16384, 64, False),
    ("chunk-1x128x65536-d128", 1, 128, 65536, 128, False),
    ("decode-1x8192-d64", 1, 1, 8192, 64, False),
    ("decode-1x8192-d128", 1, 1, 8192, 128, False),
    ("decode-1x65536-d64", 1, 1, 65536, 64, False),
    ("decode-1x65536-d128", 1, 1, 65536, 128, False),
    ("decode-8x32768-d64", 8, 1, 32768, 64, False),
    ("decode-8x32768-d128", 8, 1, 32768, 128, False),
)


def _official_forward(attention, stage1, pool, q, k, v, cu_q, cu_k, q_length, kv_length, *, dense_len):
    """Raw packed Q/K/V to output for the equal-length sequences in each benchmark case."""
    if kv_length < dense_len:
        return attention(q, k, v, cu_q, cu_k, q_length, kv_length, causal=True)

    batch = cu_k.numel() - 1
    keys = k.reshape(batch, kv_length, *k.shape[1:])
    offsets = torch.arange(batch + 1, dtype=torch.int32, device=k.device)

    def compress(window, stride):
        # Sliding means stay within each sequence, including in batched decode.
        pooled = keys.unfold(1, window, stride).mean(dim=-1)
        length = pooled.size(1)
        return pooled.flatten(0, 1).contiguous(), offsets * length, length

    k1, cu_k1, len_k1 = compress(32, 16)
    k2, cu_k2, _ = compress(128, 64)
    causal = q_length > 1
    scores = stage1(q, k1, k2, cu_q, cu_k1, cu_k2, q_length, len_k1, causal=causal)
    # Stage 1 right-aligns causal Q against compressed K. Pooling and the
    # block mask need the same suffix offset, expressed in raw KV tokens.
    prefix = cu_k.diff() - cu_q.diff()
    block_scores = pool(
        scores[:, :q.size(0), :].contiguous(), cu_q, cu_k1, prefix, q_length, len_k1,
        local_blocks=32, init_blocks=1, block_size=64, stride=16,
    )
    q_pos = prefix[:, None] + torch.arange(q_length, dtype=torch.int32, device=q.device)
    last_block = q_pos.flatten() // 64
    indices = block_scores.topk(min(64, block_scores.size(-1)), dim=-1).indices
    indices = indices.sort(dim=-1).values
    topk_idx = indices.masked_fill(indices > last_block[None, :, None], -1).to(torch.int32)
    return attention(q, k, v, cu_q, cu_k, q_length, kv_length, causal=causal, topk_idx=topk_idx)


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        from infllm_v2 import infllmv2_attn_stage1, infllmv2_attn_varlen_func, max_pooling_1d_varlen
    except (ImportError, OSError) as exc:
        NATIVE_UNAVAILABLE_REASON = repr(exc)
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return partial(_official_forward, infllmv2_attn_varlen_func, infllmv2_attn_stage1, max_pooling_1d_varlen)


def grid():
    return [
        {
            "case": name,
            "batch": batch,
            "q_length": q_length,
            "kv_length": kv_length,
            "head_dim": head_dim,
            "dense": dense,
        }
        for name, batch, q_length, kv_length, head_dim, dense in CASES
    ]


def build_inputs(binding, dtype, device):
    batch = binding["batch"]
    q_length = binding["q_length"]
    kv_length = binding["kv_length"]
    head_dim = binding["head_dim"]
    generator = torch.Generator(device=device).manual_seed(31)
    q = torch.randn(
        (batch * q_length, 32, head_dim), generator=generator,
        device=device, dtype=dtype,
    )
    k = torch.randn(
        (batch * kv_length, 2, head_dim), generator=generator,
        device=device, dtype=dtype,
    )
    v = torch.randn(
        (batch * kv_length, 2, head_dim), generator=generator,
        device=device, dtype=dtype,
    )
    cu_q = torch.arange(batch + 1, device=device, dtype=torch.int32) * q_length
    cu_k = torch.arange(batch + 1, device=device, dtype=torch.int32) * kv_length

    return (q, k, v, cu_q, cu_k, q_length, kv_length), {
        "dense_len": kv_length + 1 if binding["dense"] else 8192,
    }


def key_shape(binding):
    return [
        binding["batch"], binding["q_length"],
        binding["kv_length"], binding["head_dim"],
    ]


def config(binding, dtype):
    from flag_attn.infllmv2.operator import InfLLMV2Config

    batch = binding["batch"]
    q_length = binding["q_length"]
    kv_length = binding["kv_length"]
    head_dim = binding["head_dim"]
    op_config = InfLLMV2Config(
        topk=64, dense_len=kv_length + 1 if binding["dense"] else 8192
    )

    def tensor(shape, tensor_dtype=dtype):
        return {"shape": shape, "dtype": str(tensor_dtype)}

    return {
        "op": OP_NAME,
        "dtype": str(dtype),
        "phase": "forward",
        "stage": "decode" if binding["case"].startswith("decode-") else "prefill",
        "dims": {
            "measurement_scope": "end_to_end",
            **{
                key: binding[key]
                for key in ("case", "batch", "q_length", "kv_length", "head_dim")
            },
        },
        "inputs": {
            "q": tensor([batch * q_length, 32, head_dim]),
            "k": tensor([batch * kv_length, 2, head_dim]),
            "v": tensor([batch * kv_length, 2, head_dim]),
            "cu_seqlens_q": tensor([batch + 1], torch.int32),
            "cu_seqlens_k": tensor([batch + 1], torch.int32),
            "max_seqlen_q": {"scalar": q_length},
            "max_seqlen_k": {"scalar": kv_length},
            "dense_len": {"scalar": op_config.dense_len},
        },
        "outputs": {"output": tensor([batch * q_length, 32, head_dim])},
        "input_seed": 31,
        "selector": {
            "k1_kernel_size": op_config.k1_kernel_size,
            "k1_stride": op_config.k1_stride,
            "k2_kernel_size": op_config.k2_kernel_size,
            "k2_stride": op_config.k2_stride,
            "block_size": op_config.block_size,
            "topk": op_config.topk,
            "init_blocks": op_config.init_blocks,
            "local_blocks": op_config.local_blocks,
            "dense_len": op_config.dense_len,
        },
        "measurement_scope": "end_to_end",
        "mutation": "none",
        "graph": False,
    }
