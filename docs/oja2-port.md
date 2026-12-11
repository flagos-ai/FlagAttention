# Oja2 training kernels used by GSA2 (draft)

This port adds the Oja2 chunk operator used by the first memory in GSA2,
including backward, optional initial/final states, normalization and packed
variable-length sequences. The project objective is complete GSA2 training
optimization on one NVIDIA H20. This operator port is one component of that
objective: it does not yet integrate GSA2's second GDN2 memory, model layers,
loss or optimizer step. No whole-model speedup or other-device validation is
claimed.

## Source and integration

The source is [fanwenyue12345/gsa2 at 0afac6e3](https://github.com/fanwenyue12345/gsa2/tree/0afac6e3ba81eebdaad3fa4e8c20955b534c4e44).
Its [review draft](https://github.com/fanwenyue12345/gsa2/pull/1) contains the
five commits being ported:

| Commit | Change |
| --- | --- |
| `30c65b4a` | Enumerate only strict lower-triangular KKT blocks and fuse two FP32 gradient-add chains. |
| `53fcfe92` | Replace backward KKT diagonal serial accumulations with two dots. |
| `a3eac1ef` | Replace the forward output diagonal loop with an IEEE dot. |
| `254d3a5a` | Replace the backward value-output diagonal loop with an IEEE dot. |
| `0afac6e3` | Use guarded asymmetric WY tiles for medium dimensions; retain the existing autotune candidates. |

The self-contained `src/flag_attn/FLA/gated_oja_rule2` package vendors the
chunk implementation, the required Oja state/output kernels, and their helper
closure. It preserves arithmetic and autotune configuration. Imports are
package-local; unused inference APIs and unrelated helper functions are
omitted. The external FLA backend-dispatch decorators are removed, while the
public export uses FlagAttention dispatch. The default configuration-cache
directory is package-local; `FLA_CONFIG_DIR` remains available. Tensor-cache
module lookup uses the vendored package.

Original shared-memory thresholds, FP32 exponential conversion, AMP behavior,
L2-normalization epsilon and opt-in TMA behavior are preserved. Reusing
similarly named FlagAttention helpers would change some of these semantics.
No existing shared helper or vendor backend is changed. The vendored files
retain their MIT attribution and [complete MIT license](../src/flag_attn/FLA/gated_oja_rule2/LICENSE).
New integration glue uses Apache-2.0. The operator does not require an
installed `fla` package at runtime.

## Interface

```python
from flag_attn import chunk_oja2

output, final_state = chunk_oja2(
    q, k, v, gv, b, c,
    initial_state=h0,
    output_final_state=True,
    use_q_l2norm=True,
    use_k_l2norm=True,
)
```

`q`, `k`, `c` have shape `[B,T,H,K]`; `v`, `gv`, `b` have shape
`[B,T,H,M]`. `gv` is the natural logarithm of the decay. The output is
`[B,T,H,M]`; the state is `[N,H,K,M]`. Packed variable-length input uses
`B=1`, CUDA `cu_seqlens` and optional CPU `cu_seqlens_cpu`.

## Validation

Development hardware is NVIDIA H20, with PyTorch 2.13.0+cu130 and
Triton/FlagTree 3.6.0. Run each precision validation in a fresh process:
other tests may change `TRITON_F32_DEFAULT`.

```bash
CUDA_VISIBLE_DEVICES=0 FLA_CI_ENV=0 PYTHONPATH=src \
  python -m pytest tests/flag_attn/test_chunk_oja2.py -q
```

The ported suite has 28 chunk cases covering outputs, final states, input
and initial-state gradients, FP16/BF16/FP32, tails, dimension boundaries,
normalization, chunk sizes and packed sequences. Original assertions and
tolerances are preserved. Fused-recurrent inference tests are excluded
because that API is not included. The existing FP16 failure is retained as
a normal test, not marked xfail.

Port-specific validation on 2026-12-10:

- The 28-case GPU suite completed: **27 passed, 1 failed** in 577 seconds.
  The failure is the retained `B4,T1024,H4,K128,M64` FP16 case: output
  RMS error ratio 0.379891 against the unchanged 0.005 threshold.
- Direct source-versus-port comparisons passed for BF16 T65 K=M128,
  FP32 T40 K60 M64, BF16 packed T100 K128 M64 with offsets `[0,37,100]`,
  and the known FP16 failure shape. Output, final state and seven gradients
  were checked with `torch.testing.assert_close(rtol=5e-3, atol=1e-5)` and
  finiteness assertions. The packed case was bitwise identical; other cases
  had small differences (largest absolute difference 6.11e-5), consistent
  with different autotune choices. Source parity does not establish accuracy
  against the recurrence when the source itself fails.
- Three host-only recorder regression tests passed, including rejection of
  a forward NV baseline for forward+backward timing.
- The SHA-checked source baseline adapter and both benchmark phases passed
  a B1/T65/H1/K=M128 smoke run. It is not a performance acceptance run.
- Source-file non-Ruff pre-commit hooks passed. YAML/TOML parsing and
  `git diff --check` passed. Ruff 0.14.10 found only three duplicate export
  keys also present in upstream `2f23f44`; no new-file findings. The pinned
  Ruff 0.1.14 hook installation was stopped after a prolonged download,
  so the complete pinned pre-commit run is not reported as passing.

The source repository already has a failing FP16 case at
`B4,T1024,H4,K128,M64`, and one focused GSA2 model metadata-gradient failure.
Those are separate from the additional numerical findings below. Historical
source tests are not a substitute for validation of this port.

## Numerical blockers before ready-for-review

1. **Strong-decay stability.** The output-side diagonal dot factorization
   introduces positive exponents. A within-block decay span above the FP32
   exponential range can produce infinity followed by `0 * inf` and NaNs.
   A CPU FP32 formula reproduction with BC=16, `g_i=-40*(i+1)`, a triangular
   matrix of ones and unit values/gradients produces finite original causal
   sums but NaNs with the new factorization. This is not yet a full GPU
   operator reproduction. The existing bounded-decay Oja2 cases do not cover
   it. A stable formulation or validated fallback is required.
2. **Backward KKT precision.** The two new diagonal `tl.dot` calls use the
   NVIDIA default TF32 input precision; the previous elementwise diagonal
   loop used FP32. This must be resolved with IEEE computation or explicitly
   reviewed as a precision change. Existing default-precision off-diagonal
   dots do not establish equivalence for the modified diagonal path.
3. **Complete training acceptance.** Source-baseline failures, affected shared
   callers, and complete GSA2 loss/backward/optimizer training must be resolved
   or reviewed with maintainers. This draft does not claim merge readiness.

This mechanical port intentionally retains the source algorithms so that
integration and these numerical issues can be reviewed separately. It is
experimental and should not be treated as a validated production operator.

## Performance evidence and reproduction

Historical source comparison `bd562fbc` to `254d3a5a` measured approximately
1.14–1.15x forward and 1.17–1.21x forward+backward on large H20 Oja2 shapes.
The later WY-only comparison `254d3a5a` to `0afac6e3`, three fresh-process
pairs, improved D128 forward+backward by approximately 0.7–1.0%; D256 was
neutral and D64 fluctuated. These are different baselines and their speedups
are not multiplied. The earlier claimed 2.07x forward WY gain compared two
profiled invocations with one microbenchmark invocation and is invalid.

These historical operator measurements do not establish the performance of
this FlagAttention port or complete GSA2 training. A full cumulative
before/after comparison for the final port remains required.

The new benchmark records `forward` and `forward_backward` separately, with
BF16 q/k/b/c and FP32 v/gv. With no external baseline selected, it reports
candidate latency only:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:. \
  python -m pytest benchmark/test_chunk_oja2_benchmark.py -q -s
```

For an explicit before/after run, make a clean source checkout available on
`PYTHONPATH` and set its full SHA. The adapter checks the imported source
checkout's HEAD and tracked-file cleanliness before using it:

```bash
CUDA_VISIBLE_DEVICES=0 \
FLAG_ATTN_OJA2_BASELINE_COMMIT=bd562fbcd357df85618cadc71a9f23b0c261755f \
PYTHONPATH=src:.:/path/to/clean/gsa2-baseline \
  python -m pytest benchmark/test_chunk_oja2_benchmark.py -q -s
```

Use the same idle H20, shapes, dtype, warmup and repeated measurement method
on both sides. Kernel timings, operator timings and whole-model training
throughput must be reported separately. External NV baseline records must
explicitly match `forward_backward` before they can be used for that phase;
unphased or forward-only records are not compared against training timings.
