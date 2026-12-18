# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Structured result helpers for pytest-driven FlagAttention benchmarks."""

from __future__ import annotations

import fcntl
import json
import math
import os
from collections.abc import Callable, Iterable, Mapping
from numbers import Real
from pathlib import Path
from typing import Any


try:
    from benchmark.consts import lookup_base_record_ex, lookup_scaling_factor
except ModuleNotFoundError:  # Execution from the benchmark directory.
    from consts import lookup_base_record_ex, lookup_scaling_factor


BENCHMARK_RESULT_PROPERTY = "flag_attn_benchmark_result"
BENCHMARK_LOG_PATH_ENV = "FLAG_ATTN_BENCHMARK_LOG_PATH"
RecordProperty = Callable[[str, object], None]
_MULTIPHASE_LOG_OPERATORS = {"chunk_gla", "chunk_oja2", "minimax_m3_sparse_attn"}
_BASE_DATA: Mapping[str, Any] | None = None


def configure_base_data(data: Mapping[str, Any] | None) -> None:
    """Store the --base-data document for this pytest benchmark process."""
    global _BASE_DATA
    _BASE_DATA = data


_METRIC_DEFAULTS = {
    "case_id": None,
    "candidate_source": None,
    "legacy_shape": None,
    "shape_detail": None,
    "latency_base": None,
    "latency": None,
    "gbps_base": None,
    "gbps": None,
    "speedup": None,
    "speedup_source": None,
    "accuracy": None,
    "tflops": None,
    "utilization": None,
    "compared_speedup": None,
    "base_miss_reason": None,
    "error_msg": None,
}


def benchmark_metric(
    *,
    shape_detail: Any,
    latency: float | None,
    latency_base: float | None = None,
    speedup: float | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build one FlagGems-compatible benchmark metric row."""

    metric = dict(_METRIC_DEFAULTS)
    metric.update(
        shape_detail=shape_detail,
        latency_base=latency_base,
        latency=latency,
        speedup=speedup,
    )
    metric.update(extra)
    return metric


class BenchmarkRecorder:
    """Collect one dtype/phase's shapes and submit them together to pytest or a log.

    Each ``record`` call submits only shapes added since the last one.
    """

    def __init__(
        self,
        record_property: RecordProperty | None,
        *,
        op_name: str,
        dtype: str,
        mode: str = "kernel",
        level: str = "comprehensive",
        **metadata: Any,
    ) -> None:
        self._record_property = record_property
        self._op_name = op_name
        self._dtype = dtype
        self._mode = mode
        self._level = level
        self._metadata = metadata
        self._pending: list[dict[str, Any]] = []

    def add(
        self,
        *,
        shape_detail: Any,
        latency: float | None,
        latency_base: float | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Add a measurement, computing speedup only for valid timings."""

        # A caller-provided ratio must not override the ratio from the actual
        # timings; the JSON recorder uses the timings as the source of truth.
        extra.pop("speedup", None)
        metric = benchmark_metric(
            shape_detail=shape_detail,
            latency=latency,
            latency_base=latency_base,
            speedup=_finite_positive_speedup(latency_base, latency),
            **extra,
        )
        self._pending.append(metric)
        return metric

    def record(self) -> None:
        """Submit pending shapes once, leaving an empty batch untouched."""

        if not self._pending:
            return
        record_benchmark_result(
            self._record_property,
            op_name=self._op_name,
            dtype=self._dtype,
            result=self._pending,
            mode=self._mode,
            level=self._level,
            **self._metadata,
        )
        self._pending = []


def _finite_positive_speedup(
    latency_base: float | None, latency: float | None
) -> float | None:
    if any(
        not isinstance(value, Real) or isinstance(value, bool)
        for value in (latency_base, latency)
    ):
        return None
    try:
        baseline = float(latency_base)
        measured = float(latency)
        speedup = baseline / measured
    except (OverflowError, TypeError, ValueError, ZeroDivisionError):
        return None
    if all(math.isfinite(value) and value > 0 for value in (baseline, measured, speedup)):
        return speedup
    return None


def record_benchmark_result(
    record_property: RecordProperty | None,
    *,
    op_name: str,
    dtype: str,
    result: Iterable[Mapping[str, Any]],
    mode: str = "kernel",
    level: str = "comprehensive",
    **metadata: Any,
) -> None:
    """Write a FlagGems record to the configured sink or pytest recorder."""

    metrics = [dict(metric) for metric in result]
    for metric in metrics:
        metric["speedup_source"] = (
            "origin"
            if metric.get("speedup") is not None
            and _finite_positive_speedup(
                metric.get("latency_base"), metric.get("latency")
            ) is not None
            else None
        )
    if _BASE_DATA is not None:
        from flag_attn.testing import backend as test_backend

        vendor = str(metadata.get("vendor") or test_backend.runtime.device.vendor_name)
        chip_name = test_backend.get_device_name()
        for metric in metrics:
            if not metric.get("latency") or (
                op_name == "flash_attention"
                and metric.get("shape_detail", {}).get("mode") != "fwd"
            ):
                continue
            base_record, miss_reason = lookup_base_record_ex(
                _BASE_DATA, op_name, dtype, metric.get("shape_detail")
            )
            phase = metadata.get("phase") or "forward"
            if op_name == "chunk_oja2" and phase != "forward":
                config = base_record.get("config") if base_record else None
                base_phase = config.get("phase") if isinstance(config, Mapping) else None
                if base_phase != phase:
                    # Legacy NV shape records describe forward, not training.
                    reason = f"NV baseline phase {base_phase!r} does not match Oja2 phase {phase!r}"
                    metric["base_miss_reason"] = reason
                    metric["compared_speedup"] = None
                    if metric.get("latency_base") is None:
                        metadata.setdefault("native_baseline_skip_reason", reason)
                    print(f"[vs Base][unmatched] {reason}")
                    continue
            base_ms = base_record.get("latency_ms") if base_record else None
            if isinstance(base_ms, (int, float)) and base_ms > 0:
                speedup = base_ms / metric["latency"]
                factor = lookup_scaling_factor(
                    _BASE_DATA,
                    vendor,
                    base_record.get("bottle_neck_unit"),
                    dtype,
                    chip_name,
                )
                if factor:
                    speedup /= factor
                metric["compared_speedup"] = speedup
                print(
                    f"[vs Base] {op_name} shape={metric['shape_detail']} "
                    f"base={base_ms:.6f}ms current={metric['latency']:.6f}ms "
                    f"factor={factor} vs_base={speedup:.3f}"
                )
            else:
                metric["base_miss_reason"] = miss_reason or (
                    f"operator '{op_name}' has no valid baseline latency "
                    f"(shape_detail={metric.get('shape_detail')}, dtype={dtype})"
                )
                print(f"[vs Base][unmatched] {metric['base_miss_reason']}")
                if metric.get("latency_base") is None:
                    raise RuntimeError(
                        f"no baseline available for '{op_name}' (dtype={dtype}): "
                        f"on-machine reference missing and NV baseline unmatched "
                        f"({metric['base_miss_reason']})"
                    )
    if _BASE_DATA is None and any(
        metric.get("latency_base") is None
        and metric.get("compared_speedup") is None
        and isinstance(metric.get("latency"), Real)
        and not isinstance(metric.get("latency"), bool)
        and math.isfinite(metric["latency"])
        and metric["latency"] > 0
        for metric in metrics
    ):
        metadata.setdefault(
            "native_baseline_skip_reason", "no on-machine or NV baseline available"
        )
    detail = {
        "level": level,
        "op_name": op_name,
        "dtype": dtype,
        "mode": mode,
        "result": metrics,
    }
    detail.update(metadata)
    log_detail = detail.copy()
    if op_name in _MULTIPHASE_LOG_OPERATORS and metadata.get("phase"):
        # FlagGems' summary groups by op_name and dtype but ignores phase.
        # Distinct names retain every phase when one log contains both.
        log_detail["op_name"] = f"{op_name}_{metadata['phase']}"
    # The updated runner provides a per-script log path, keeping JSON out of
    # its human-readable stdout. Older runners launch scripts without that
    # variable and parse stdout, so preserve their record stream. Pytest has
    # its own recorder and needs neither stdout records nor a sidecar.
    log_path = os.environ.get(BENCHMARK_LOG_PATH_ENV)
    log_line = f"[INFO] {json.dumps(_json_safe(log_detail), default=str)}"
    if log_path:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                stream.write(log_line + "\n")
                stream.flush()
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    elif record_property is None:
        print(log_line, flush=True)
    if record_property is not None:
        record_property(BENCHMARK_RESULT_PROPERTY, detail)


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def record_triton_report(
    report: Any,
    dataframes: Any,
    *,
    op_name: str,
    provider: str,
    baseline: str,
    latency_from_value: Callable[[float, Mapping[str, Any]], float],
) -> None:
    """Record the provider columns returned by a Triton perf_report run.

    Triton prints throughput or latency tables, but FlagGems' parser needs
    per-shape latency and speedup fields. The caller supplies the inverse of
    its benchmark's return-value formula so these fields retain their units.
    """

    configs = report.benchmarks
    if not isinstance(configs, (list, tuple)):
        configs = [configs]
        dataframes = [dataframes]
    if len(configs) != len(dataframes):
        raise ValueError("Triton benchmark configuration/result count mismatch")

    by_dtype: dict[str, list[dict[str, Any]]] = {}
    baseline_present: dict[str, bool] = {}
    for config, dataframe in zip(configs, dataframes):
        if provider not in config.line_vals:
            raise ValueError(f"{op_name}: missing provider {provider!r}")
        provider_name = config.line_names[config.line_vals.index(provider)]
        provider_column = f"{provider_name} ({config.ylabel})"
        baseline_column = None
        if baseline in config.line_vals:
            baseline_name = config.line_names[config.line_vals.index(baseline)]
            baseline_column = f"{baseline_name} ({config.ylabel})"

        dtype = str(config.args.get("dtype", "unknown"))
        metrics = by_dtype.setdefault(dtype, [])
        baseline_present[dtype] = baseline_present.get(dtype, False) or baseline_column is not None
        for _, row in dataframe.iterrows():
            shape_detail = {**config.args}
            for name in config.x_names:
                value = row[name]
                shape_detail[name] = int(value) if float(value).is_integer() else float(value)

            measured = float(row[provider_column])
            latency = latency_from_value(measured, shape_detail)
            baseline_latency = None
            if baseline_column is not None:
                baseline_measured = float(row[baseline_column])
                baseline_latency = latency_from_value(baseline_measured, shape_detail)

            valid = math.isfinite(latency) and latency > 0
            baseline_valid = (
                baseline_latency is not None
                and math.isfinite(baseline_latency)
                and baseline_latency > 0
            )
            error_msg = None
            if not valid:
                error_msg = "provider latency is unavailable"
            elif baseline_column is not None and not baseline_valid:
                error_msg = f"{baseline} baseline latency is unavailable"

            metrics.append(
                benchmark_metric(
                    shape_detail=shape_detail,
                    latency=latency if valid else None,
                    latency_base=baseline_latency if baseline_valid else None,
                    speedup=(baseline_latency / latency if valid and baseline_valid else None),
                    error_msg=error_msg,
                )
            )

    for dtype, metrics in by_dtype.items():
        record_benchmark_result(
            None,
            op_name=op_name,
            dtype=dtype,
            result=metrics,
            baseline=baseline if baseline_present[dtype] else None,
        )
