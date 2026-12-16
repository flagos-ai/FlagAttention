# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

from __future__ import annotations


from dataclasses import dataclass
import os
from typing import Callable

import pytest
import torch

try:
    from benchmark.recording import benchmark_metric, record_benchmark_result
except ModuleNotFoundError:  # Direct invocation from the benchmark directory.
    from recording import benchmark_metric, record_benchmark_result

from flag_attn.testing import backend as test_backend
from flag_attn import InfLLMV2Config, infllmv2_attention


infllmv2_attn_varlen_func = None
INFLLMV2_IMPORT_ERROR = None
if test_backend.is_nvidia():
    try:
        from infllm_v2 import (
            infllmv2_attn_stage1,
            infllmv2_attn_varlen_func,
            max_pooling_1d_varlen,
        )
    except (ImportError, OSError) as exc:
        infllmv2_attn_varlen_func = None
        INFLLMV2_IMPORT_ERROR = repr(exc)


pytestmark = [
    pytest.mark.skipif(
        not test_backend.is_available(), reason="requires an available accelerator"
    ),
]
WARMUP_MS = int(os.getenv("INFLLMV2_BENCH_WARMUP_MS", "20"))
REP_MS = int(os.getenv("INFLLMV2_BENCH_REP_MS", "100"))
_RESULTS: list[dict[str, object]] = []
_COLUMNS = (
    ("operator", "operator"),
    ("case", "case"),
    ("mode", "mode"),
    ("batch", "B"),
    ("q_length", "Q"),
    ("kv_length", "KV"),
    ("head_dim", "D"),
    ("dtype", "dtype"),
    ("warmup_ms", "warmup_ms"),
    ("rep_ms", "rep_ms"),
    ("median_ms", "median_ms"),
    ("latency_base", "official_ms"),
    ("speedup", "speedup"),
)
_RIGHT_ALIGNED = {
    "batch",
    "q_length",
    "kv_length",
    "head_dim",
    "warmup_ms",
    "rep_ms",
    "median_ms",
    "latency_base",
    "speedup",
}


def _display_value(key: str, value: object) -> str:
    if value is None:
        return "-"
    if key in {"median_ms", "latency_base", "speedup"}:
        return f"{float(value):.4f}"
    return str(value)


def _write_benchmark_summary(terminalreporter) -> None:
    """Print the selected benchmark rows as one borderless table."""
    if not _RESULTS:
        return

    rows = [
        [_display_value(key, result[key]) for key, _ in _COLUMNS]
        for result in _RESULTS
    ]
    widths = [
        max(len(title), *(len(row[index]) for row in rows))
        for index, (_, title) in enumerate(_COLUMNS)
    ]

    def format_row(values: list[str]) -> str:
        cells = []
        for index, ((key, _), value) in enumerate(zip(_COLUMNS, values)):
            cells.append(
                value.rjust(widths[index])
                if key in _RIGHT_ALIGNED
                else value.ljust(widths[index])
            )
        return "  ".join(cells).rstrip()

    terminalreporter.ensure_newline()
    terminalreporter.write_line(
        format_row([title for _, title in _COLUMNS]), bold=True
    )
    for row in rows:
        terminalreporter.write_line(format_row(row))


class _BenchmarkSummaryPlugin:
    @pytest.hookimpl(trylast=True)
    def pytest_terminal_summary(self, terminalreporter, exitstatus, config) -> None:
        _write_benchmark_summary(terminalreporter)


@pytest.fixture(scope="module", autouse=True)
def _register_benchmark_summary(request):
    """Register this file's terminal-summary hook without a conftest plugin."""
    _RESULTS.clear()
    plugin_name = "infllmv2-benchmark-summary"
    if not request.config.pluginmanager.hasplugin(plugin_name):
        request.config.pluginmanager.register(_BenchmarkSummaryPlugin(), plugin_name)
    yield


@dataclass(frozen=True)
class AttentionCase:
    name: str
    batch: int
    q_length: int
    kv_length: int
    head_dim: int
    dense: bool = False


@dataclass(frozen=True)
class DecodeCase:
    name: str
    batch: int
    kv_length: int
    head_dim: int


PREFILL_CASES = (
    AttentionCase("dense-1x1024-d64", 1, 1024, 1024, 64, True),
    AttentionCase("full-1x8192-d64", 1, 8192, 8192, 64),
    AttentionCase("full-1x8192-d128", 1, 8192, 8192, 128),
    AttentionCase("full-1x32768-d64", 1, 32768, 32768, 64),
    AttentionCase("full-1x32768-d128", 1, 32768, 32768, 128),
    AttentionCase("full-1x65536-d64", 1, 65536, 65536, 64),
    AttentionCase("full-1x65536-d128", 1, 65536, 65536, 128),
    AttentionCase("chunk-1x128x16384-d64", 1, 128, 16384, 64),
    AttentionCase("chunk-1x128x65536-d128", 1, 128, 65536, 128),
)

BACKWARD_CASES = (
    AttentionCase("backward-1x128x8192-d64", 1, 128, 8192, 64),
    AttentionCase("backward-1x128x8192-d128", 1, 128, 8192, 128),
)

DECODE_CASES = (
    DecodeCase("decode-1x8192-d64", 1, 8192, 64),
    DecodeCase("decode-1x8192-d128", 1, 8192, 128),
    DecodeCase("decode-1x65536-d64", 1, 65536, 64),
    DecodeCase("decode-1x65536-d128", 1, 65536, 128),
    DecodeCase("decode-8x32768-d64", 8, 32768, 64),
    DecodeCase("decode-8x32768-d128", 8, 32768, 128),
)


def _packed_data(
    batch: int,
    q_length: int,
    kv_length: int,
    head_dim: int,
    *,
    requires_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=test_backend.device)
    generator.manual_seed(31)
    q = torch.randn(
        (batch * q_length, 32, head_dim),
        generator=generator,
        device=test_backend.device,
        dtype=torch.bfloat16,
    ).requires_grad_(requires_grad)
    k = torch.randn(
        (batch * kv_length, 2, head_dim),
        generator=generator,
        device=test_backend.device,
        dtype=torch.bfloat16,
    ).requires_grad_(requires_grad)
    v = torch.randn(
        (batch * kv_length, 2, head_dim),
        generator=generator,
        device=test_backend.device,
        dtype=torch.bfloat16,
    ).requires_grad_(requires_grad)
    cu_q = torch.arange(batch + 1, device=test_backend.device, dtype=torch.int32) * q_length
    cu_k = torch.arange(batch + 1, device=test_backend.device, dtype=torch.int32) * kv_length
    return q, k, v, cu_q, cu_k


def _measure(fn: Callable[[], object]) -> float:
    return float(
        test_backend.do_bench(
            fn,
            warmup=WARMUP_MS,
            rep=REP_MS,
            return_mode="median",
        )
    )


def _check_output(output: torch.Tensor, expected_shape: tuple[int, ...]) -> None:
    assert output.shape == expected_shape
    flat = output.reshape(-1)
    step = max(1, flat.numel() // 4096)
    assert torch.isfinite(flat[::step]).all()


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


def _measure_reference(output, q, k, v, cu_q, cu_k, q_length, kv_length, config):
    if infllmv2_attn_varlen_func is None:
        return None

    def reference():
        return _official_forward(
            infllmv2_attn_varlen_func, infllmv2_attn_stage1, max_pooling_1d_varlen,
            q, k, v, cu_q, cu_k, q_length, kv_length, dense_len=config.dense_len,
        )

    torch.testing.assert_close(output, reference(), atol=4e-2, rtol=4e-2)
    latency = _measure(reference)
    assert latency > 0
    return latency


def _report(
    record_property,
    *,
    operator: str,
    case: str,
    mode: str,
    batch: int,
    q_length: int,
    kv_length: int,
    head_dim: int,
    median_ms: float,
    latency_base: float | None = None,
) -> None:
    speedup = latency_base / median_ms if latency_base is not None else None
    fields = {
        "operator": operator,
        "case": case,
        "mode": mode,
        "batch": batch,
        "q_length": q_length,
        "kv_length": kv_length,
        "head_dim": head_dim,
        "dtype": "bfloat16",
        "warmup_ms": WARMUP_MS,
        "rep_ms": REP_MS,
        "median_ms": median_ms,
        "latency_base": latency_base,
        "speedup": speedup,
    }
    _RESULTS.append(fields)
    record_benchmark_result(
        record_property,
        op_name=operator,
        dtype="torch.bfloat16",
        # optest aggregates by dtype; both forward stages must share one detail.
        mode="forward" if mode in ("prefill", "decode") else mode,
        result=[
            benchmark_metric(
                shape_detail={
                    "case": case,
                    "batch": batch,
                    "q_length": q_length,
                    "kv_length": kv_length,
                    "head_dim": head_dim,
                    **({"measurement_scope": "end_to_end"} if mode != "forward_backward" else {}),
                },
                latency=median_ms,
                latency_base=latency_base,
                speedup=speedup,
            )
        ],
        baseline="infllm_v2" if latency_base is not None else None,
        measurement_scope="end_to_end" if mode != "forward_backward" else mode,
        warmup_ms=WARMUP_MS,
        rep_ms=REP_MS,
        **({"native_baseline_skip_reason": INFLLMV2_IMPORT_ERROR}
           if mode != "forward_backward" and INFLLMV2_IMPORT_ERROR else {}),
    )


@pytest.mark.infllmv2_attention
@pytest.mark.parametrize("case", PREFILL_CASES, ids=lambda case: case.name)
@pytest.mark.skipif(not test_backend.supports_operator("infllmv2_attention"), reason=test_backend.skip_reason("infllmv2_attention"))
def test_infllmv2_attention_benchmark(
    case: AttentionCase, record_property
) -> None:
    q, k, v, cu_q, cu_k = _packed_data(
        case.batch, case.q_length, case.kv_length, case.head_dim
    )
    config = InfLLMV2Config(
        topk=64,
        dense_len=case.kv_length + 1 if case.dense else 8192,
    )

    def forward() -> torch.Tensor:
        return infllmv2_attention(
            q,
            k,
            v,
            cu_q,
            cu_k,
            case.q_length,
            case.kv_length,
            config=config,
        )

    output = forward()
    _check_output(output, q.shape)
    median_ms = _measure(forward)
    assert median_ms > 0
    _report(
        record_property,
        operator="infllmv2_attention",
        case=case.name,
        mode="prefill",
        batch=case.batch,
        q_length=case.q_length,
        kv_length=case.kv_length,
        head_dim=case.head_dim,
        median_ms=median_ms,
        latency_base=_measure_reference(
            output, q, k, v, cu_q, cu_k, case.q_length, case.kv_length, config
        ),
    )


@pytest.mark.infllmv2_attention
@pytest.mark.parametrize("case", BACKWARD_CASES, ids=lambda case: case.name)
@pytest.mark.skipif(not test_backend.supports_operator("infllmv2_attention"), reason=test_backend.skip_reason("infllmv2_attention"))
def test_infllmv2_attention_backward_benchmark(
    case: AttentionCase, record_property
) -> None:
    q, k, v, cu_q, cu_k = _packed_data(
        case.batch,
        case.q_length,
        case.kv_length,
        case.head_dim,
        requires_grad=True,
    )
    grad = torch.randn_like(q)
    config = InfLLMV2Config(topk=64, dense_len=8192)

    def forward_backward():
        output = infllmv2_attention(
            q,
            k,
            v,
            cu_q,
            cu_k,
            case.q_length,
            case.kv_length,
            config=config,
        )
        return torch.autograd.grad(output, (q, k, v), grad)

    grads = forward_backward()
    assert all(torch.isfinite(tensor.reshape(-1)[:: max(1, tensor.numel() // 1024)]).all() for tensor in grads)
    median_ms = _measure(forward_backward)
    assert median_ms > 0
    _report(
        record_property,
        operator="infllmv2_attention",
        case=case.name,
        mode="forward_backward",
        batch=case.batch,
        q_length=case.q_length,
        kv_length=case.kv_length,
        head_dim=case.head_dim,
        median_ms=median_ms,
    )


@pytest.mark.infllmv2_attention
@pytest.mark.parametrize("case", DECODE_CASES, ids=lambda case: case.name)
@pytest.mark.skipif(not test_backend.supports_operator("infllmv2_decode"), reason=test_backend.skip_reason("infllmv2_decode"))
def test_infllmv2_decode_benchmark(
    case: DecodeCase, record_property
) -> None:
    q, k, v, cu_q, cu_k = _packed_data(
        case.batch, 1, case.kv_length, case.head_dim
    )
    config = InfLLMV2Config(topk=64, dense_len=8192)

    def forward() -> torch.Tensor:
        return infllmv2_attention(
            q,
            k,
            v,
            cu_k,
            case.kv_length,
            stage="decode",
            config=config,
        )

    output = forward()
    _check_output(output, q.shape)
    median_ms = _measure(forward)
    assert median_ms > 0
    _report(
        record_property,
        operator="infllmv2_attention",
        case=case.name,
        mode="decode",
        batch=case.batch,
        q_length=1,
        kv_length=case.kv_length,
        head_dim=case.head_dim,
        median_ms=median_ms,
        latency_base=_measure_reference(
            output, q, k, v, cu_q, cu_k, 1, case.kv_length, config
        ),
    )
