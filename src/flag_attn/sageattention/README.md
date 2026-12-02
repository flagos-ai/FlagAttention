# Ascend causal SageAttention

The Ascend backend exposes causal SageAttention through the existing SageAttention registry.
The causal kernel skips masked tiles, loads K and V with TLE, and uses FP16
output accumulation with FP32 softmax statistics. The existing Ascend block
quantizer is shared by the optimized and framework implementations.

```python
from flag_attn import sage_attention
from flag_attn.sageattention import per_block_int8

q_int8, q_scale, k_int8, k_scale = per_block_int8(q, k)
out, lse = sage_attention(q_int8, k_int8, v, q_scale, k_scale, is_causal=True)
```

Use equal query and key lengths for causal attention. The public Ascend entry
point keeps the upstream default mask behavior. Pass `is_causal=True` to
select causal SageAttention. If TLE is unavailable, the same inputs use framework attention.
The optional LSE is expressed in log base two.

```bash
PYTHONPATH=src:$PYTHONPATH python -m pytest -q -s -m sage_attention \
  tests/flag_attn/test_sage_attention.py benchmark/test_sage_attention_benchmark.py
```

The Ascend causal benchmark covers batch 4, 32 heads, head dimension 64, and
sequence lengths 1024, 2048, 4096, 8192, 16384, 24576 and 32704. It checks
FP16 and BF16 outputs. The shared benchmark timer reports median FP16 latency
for Q/K quantization and causal attention together. Set
`FLAG_ATTN_BENCHMARK_LOG_PATH` to write structured results.
