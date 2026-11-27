# SageAttention (Ascend backend)

Int8 Q/K with per-token scales and fp16 V. Q/K stay quantised in device memory
(half the traffic) and are dequantised on the fly; the attention core is the
platform implementation, which on Ascend is `aclnnFlashAttention` (reached
through `torch.nn.functional.scaled_dot_product_attention`) and is also the
reference baseline for this backend.

## Layout

```
src/flag_attn/sage_attention/
├── __init__.py            public entry points
├── sage_attention.py      sage_attention() = dequantise + platform attention
└── native/dequant.py      Triton quantise / dequantise kernels (backend neutral)
benchmark/sage_attention_benchmark.py
tests/flag_attn/test_sage_attention.py
```

## API

```python
from flag_attn import sage_attention
out = sage_attention(q_int8, k_int8, v_fp16, q_scale, k_scale, causal=True)
```

* `q`, `k`: int8 `(batch, heads, seq, dim)` / `(batch, kv_heads, seq, dim)`
* `q_scale`, `k_scale`: fp32 `(batch, heads, seq)` / `(batch, kv_heads, seq)`,
  one scale per token (`quant_per_token` produces them)
* `v`: fp16 `(batch, kv_heads, seq, dim)`, GQA is supported
* `seq` must be a multiple of 32, `dim` must be a power of two

## Measured performance

Ascend 910B, batch 4, heads 32, kv heads 8, dim 128, causal, single device.
`attn` is `sage_attention`, `e2e` additionally includes per-token quantisation.

| seq | baseline us | attn us | e2e us | base/attn | base/e2e |
|---|---|---|---|---|---|
| 1024 | 520.0 | 758.3 | 1244.8 | 0.686 | 0.418 |
| 2048 | 1415.5 | 1859.6 | 2785.2 | 0.761 | 0.508 |
| 4096 | 4707.6 | 5574.2 | 7359.3 | 0.845 | 0.640 |
| 8192 | 20496.6 | 20601.5 | 23288.1 | 0.995 | 0.880 |
| 16384 | 79980.5 | 82091.6 | 86812.1 | 0.974 | 0.921 |
| 32768 | 342613.5 | 343182.1 | 356426.4 | 0.998 | 0.961 |

The dequantisation pass is memory bound, so its relative cost shrinks with
sequence length. Small sequences are dominated by the extra memory passes.

## AscendC dequantisation kernel (experimental)

```
src/flag_attn/sage_attention/ascend/
├── dequant_tle.cpp   AscendC kernel: int8 -> fp16, per-token scales, 128x128 tile
└── dequant_tle.py    TLE-raw dialect wrapper; include paths come from ASCEND_HOME_PATH
```

* The kernel is driven through TLE-raw (`@dialect` + `tle_raw.call`), one 128x128
  tile per program, and is built at run time by the AscendC toolchain.
* Status: matches the Triton path exactly up to 8192 tiles (4x32x8192x128),
  which is the largest shape in the benchmark suite, including the per-token
  scale application and the int8 -> fp16 conversion. An earlier revision that
  converted 16384 elements per instruction produced NaNs; the current kernel
  converts 8192 elements at a time and works in two 64-row halves.
* The default backend remains `backend="triton"`. Opt in with
  `sage_attention(..., backend="tle")`.
* Requirements: a Triton build with the TLE extension, `torch_npu`, and the CANN
  AscendC headers (`ASCEND_HOME_PATH` or `ASCEND_TOOLKIT_HOME`). Without them the
  module reports itself as unavailable and the tests skip, so CPU and CUDA jobs
  are unaffected.
* Device sources ship with the package through
  `[tool.setuptools.package-data]` in `pyproject.toml`.

```bash
pytest tests/flag_attn/test_sage_attention_ascend.py -q
```

## Reproduce

```bash
pytest tests/flag_attn/test_sage_attention.py -q
python benchmark/sage_attention_benchmark.py --max-seq 8192
```

## Attempts that did not land

A TLE-raw variant of the dequantisation kernel was implemented with the
AscendC basic API (`TPipe` / `TBuf` / `DataCopy` / `Cast` / `Muls`) inside a TLE
dialect function and is functionally correct for small inputs
(`maxdiff 0.000000` up to 256 blocks), but produced NaNs for large tensors
(`4 x 32 x 8192 x 128`) regardless of the grid size. Two usage issues were
found and fixed on the way: `Cast<float, int8_t>` has no overload on this
architecture (an explicit `int8 -> half -> float` chain is required), and a
single vconv instruction group is limited to 255 repeats, so a 16384 element
tile overran and produced NaNs (fixed by processing 8192 elements at a time).
The remaining NaN is still open, so the Triton path is the default.

A fully fused TLE-raw attention kernel (own `asc_mmad` QK / PV plus vector
softmax) was also measured: on 910B the `asc_*` C API exposes only
`asc_copy_l0c2gm` for the L0C output (the `asc_copy_l0c2ub` /
`asc_copy_l0c2l1` declarations are guarded by `__NPU_ARCH__ == 3510`), so the
score, probability and output tiles must round-trip through HBM. That costs
about 128 KB per 128x128 tile, which puts the fused variant at 0.14-0.16x of
the platform baseline; it is therefore not part of this operator.
