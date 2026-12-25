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

"""Benchmark SageAttention on the active backend, with a reference when available."""

import argparse
import warnings
from functools import partial
from inspect import signature

import pytest
import torch
import torch.nn.functional as F

try:
    from benchmark.recording import BenchmarkRecorder
except ModuleNotFoundError:  # Direct script execution.
    from recording import BenchmarkRecorder

from flag_attn import sage_attention
from flag_attn.sageattention import per_block_int8
from flag_attn.testing import backend as test_backend

CAUSAL_PARAM = signature(sage_attention).parameters.get("is_causal")
DEFAULT_CAUSAL = CAUSAL_PARAM is not None and CAUSAL_PARAM.default is True
BENCHMARK_DEFAULT_CAUSAL = False
MAX_ACCURACY_ELEMENTS = 1_048_576


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--head-dim", type=int, choices=(64, 128), default=128)
    parser.add_argument(
        "--seq-lens",
        type=int,
        nargs="+",
        default=(1024, 2048, 4096, 8192, 16384, 32768),
    )
    parser.add_argument(
        "--output-dtype",
        "--dtype",
        dest="output_dtype",
        choices=("float16", "bfloat16"),
        default="bfloat16",
        help=(
            "SageAttention output dtype; Q, K, and V remain FP16 before Q/K "
            "quantization. Reference timing includes the output cast"
        ),
    )
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--rep", type=int, default=100)
    parser.add_argument("--maxnreg", type=int)
    parser.add_argument("--is-causal", action=argparse.BooleanOptionalAction, default=BENCHMARK_DEFAULT_CAUSAL)
    return parser.parse_args(argv)


def _make_inputs(shape: tuple[int, int, int, int]):
    torch.manual_seed(42)
    q = torch.randn(shape, device=test_backend.device, dtype=torch.float16)
    k = torch.randn(shape, device=test_backend.device, dtype=torch.float16)
    v = torch.randn(shape, device=test_backend.device, dtype=torch.float16)
    return q, k, v


def call_sage_attention(*args, is_causal=False, **kwargs):
    if CAUSAL_PARAM is not None:
        kwargs["is_causal"] = is_causal
    elif is_causal:
        raise ValueError("The selected implementation has no native causal mode.")
    return sage_attention(*args, **kwargs)


def _run_flagattention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    output_dtype: torch.dtype,
    maxnreg: int | None,
    is_causal: bool = BENCHMARK_DEFAULT_CAUSAL,
) -> torch.Tensor:
    q_int8, q_scale, k_int8, k_scale = per_block_int8(q, k)
    output, _ = call_sage_attention(
        q_int8,
        k_int8,
        v,
        q_scale,
        k_scale,
        output_dtype=output_dtype,
        maxnreg=maxnreg,
        is_causal=is_causal,
    )
    return output


def _accuracy_metrics(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    actual = actual.flatten()
    expected = expected.flatten()
    if actual.numel() > MAX_ACCURACY_ELEMENTS:
        stride = (actual.numel() + MAX_ACCURACY_ELEMENTS - 1) // MAX_ACCURACY_ELEMENTS
        actual = actual[::stride]
        expected = expected[::stride]
    actual = actual.float()
    expected = expected.float()
    cosine = F.cosine_similarity(actual, expected, dim=0).item()
    relative_l2 = ((actual - expected).norm() / expected.norm().clamp_min(1e-8)).item()
    return cosine, relative_l2


def _measure(shape, args, output_dtype, baseline):
    q, k, v = _make_inputs(shape)
    timing = dict(warmup=args.warmup, rep=args.rep, return_mode="median")

    def run_current():
        return _run_flagattention(q, k, v, output_dtype=output_dtype, maxnreg=args.maxnreg, is_causal=args.is_causal)

    base_ms = cosine = relative_l2 = None
    extra = {}
    if baseline is not None:

        def run_reference():
            return baseline(q, k, v, is_causal=args.is_causal).to(output_dtype)

        try:
            expected = run_reference()
            cosine, relative_l2 = _accuracy_metrics(run_current(), expected)
            assert cosine >= 0.99 and relative_l2 <= 0.05, (shape, cosine, relative_l2)
            del expected
            base_ms = test_backend.do_bench(run_reference, **timing)
        except _ReferenceUnavailable as exc:
            # Leave latency_base unset for this shape so the recorder can use NV data.
            warnings.warn(f"Reference unavailable for {shape}: {exc}", RuntimeWarning, stacklevel=2)
            extra["native_baseline_skip_reason"] = str(exc)

    ms = test_backend.do_bench(run_current, **timing)
    return ms, base_ms, cosine, relative_l2, extra


def _run_cases(args, record_property, baseline_name, baseline):
    output_dtype = getattr(torch, args.output_dtype)
    recorder = BenchmarkRecorder(
        record_property,
        op_name="sage_attention",
        dtype=str(output_dtype),
        mode="api",
        baseline=baseline_name,
        phase="forward",
        scope="quantization_and_attention",
        is_causal=args.is_causal,
    )
    baseline_width = max(20, len(baseline_name + " (ms)")) if baseline else 0
    for index, length in enumerate(args.seq_lens):
        shape = (args.batch_size, args.num_heads, length, args.head_dim)
        ms, base_ms, cosine, relative_l2, extra = _measure(shape, args, output_dtype, baseline)
        row = recorder.add(
            shape_detail=shape,
            latency=ms,
            latency_base=base_ms,
            accuracy=cosine,
            cosine_similarity=cosine,
            relative_l2=relative_l2,
            **extra,
        )
        if index == 0:
            print(
                f"\nSageAttention on {test_backend.get_device_name()} | B={args.batch_size} H={args.num_heads} "
                f"D={args.head_dim} | output={args.output_dtype} | causal={args.is_causal}"
            )
            print(
                f"{'Seq Len':>8}  {'FlagAttn (ms)':>13}"
                + (f"  {baseline_name + ' (ms)':>{baseline_width}}  {'Baseline / FlagAttn':>20}" if baseline else "")
            )
        line = f"{length:8d}  {ms:13.3f}"
        if row["speedup"] is not None:
            line += f"  {base_ms:{baseline_width}.3f}  {row['speedup']:19.2f}x"
        print(line, flush=True)
    recorder.record()


def _load_official_fp16_cuda():
    if test_backend.cuda_capability() < (8, 0):
        return None
    try:
        from sageattention import core
    except ModuleNotFoundError as exc:
        if exc.name != "sageattention":
            raise
        return None

    if not core.SM80_ENABLED:
        return None
    return core.sageattn_qk_int8_pv_fp16_cuda


class _ReferenceUnavailable(RuntimeError):
    """An optional vendor reference cannot serve this benchmark."""


def _load_official_triton(args):
    """Load the official non-causal Triton path with direct output dtype selection."""
    if args.is_causal:
        return None, None
    try:
        from sageattention.triton.attn_qk_int8_per_block import forward
        from sageattention.triton.quant_per_block import per_block_int8 as quantize
        from triton.compiler.errors import CompilationError
        from triton.runtime.errors import OutOfResources
    except (ImportError, OSError) as exc:
        warnings.warn(f"Cannot load SageAttention Triton: {exc}", RuntimeWarning, stacklevel=2)
        return None, None

    output_dtype = getattr(torch, args.output_dtype)

    def reference(q, k, v, **_):
        # Include Q/K quantization in the same timed scope as FlagAttention.
        try:
            qi, qs, ki, ks = quantize(q, k)
            return forward(qi, ki, v, qs, ks, output_dtype=output_dtype, return_lse=False)[0]
        except (NotImplementedError, CompilationError, OutOfResources) as exc:
            raise _ReferenceUnavailable(str(exc)) from exc

    return "SageAttention Triton", reference


def _load_official_cuda(args):
    if not test_backend.is_available():
        return None, None
    fp16_cuda = _load_official_fp16_cuda()
    if fp16_cuda is None:
        return "PyTorch SDPA", F.scaled_dot_product_attention

    # The automatic sageattn dispatcher selects FP8 PV on Hopper.
    reference = partial(
        fp16_cuda,
        tensor_layout="HND",
        qk_quant_gran="per_warp",
        pv_accum_dtype="fp16+fp32",
        smooth_k=False,
        smooth_v=False,
        return_lse=False,
    )
    return "Sage CUDA FP16 (fp16+fp32)", reference


# Loaders return (name, reference) or (None, None) for NV baseline lookup.
_BASELINE_LOADERS = {
    "nvidia": _load_official_cuda,
    "thead": _load_official_triton,
}


@torch.inference_mode()
def benchmark(args, record_property=None):
    loader = _BASELINE_LOADERS.get(test_backend.runtime.device.vendor_name)
    name, reference = loader(args) if loader is not None else (None, None)
    return _run_cases(args, record_property, name, reference)


@pytest.mark.sage_attention
@pytest.mark.skipif(
    not test_backend.supports_operator("sage_attention"),
    reason=test_backend.skip_reason("sage_attention"),
)
def test_sage_attention_benchmark(record_property):
    benchmark(parse_args([]), record_property=record_property)
