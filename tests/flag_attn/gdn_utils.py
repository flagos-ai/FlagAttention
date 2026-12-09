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

"""Input fixtures and independent FP32 references for GDN tests and benchmarks."""

import hashlib
import importlib
import os
import statistics
import time
from functools import lru_cache
from pathlib import Path

import torch

from flag_attn.testing import backend as test_backend


def graph_benchmark_enabled():
    return os.environ.get("FLAG_ATTN_USE_CUDA_GRAPH") == "1" and test_backend.graph_available()


def benchmark_callable(fn):
    """Capture a warmed-up call when graph benchmarking is enabled."""
    if not graph_benchmark_enabled():
        return fn
    device = test_backend.device_fn
    device.synchronize()
    graph = device.CUDAGraph()
    with device.graph(graph):
        fn()
    return graph.replay


@lru_cache(maxsize=1)
def benchmark_writer(config):
    capture = config.pluginmanager.get_plugin("capturemanager")

    def write(line):
        with capture.global_and_fixture_disabled():
            print(line, flush=True)

    return write


def make_case(
    n=4,
    length=4,
    h=4,
    hv=8,
    kdim=128,
    vdim=128,
    dtype=torch.bfloat16,
    state_dtype=torch.float32,
    seed=0,
    strided=True,
    lengths=None,
    spec=False,
    vector_beta=False,
    padding=False,
    pool_min=0,
    projection_padding=0,
):
    gen = torch.Generator(device=test_backend.device).manual_seed(seed)
    lengths = [length] * n if lengths is None else list(lengths)
    total = sum(lengths)
    width = 2 * h * kdim + hv * vdim
    packed = torch.randn((total, width + projection_padding), device=test_backend.device, dtype=dtype, generator=gen)
    q, k, v = packed[:, :width].split((h * kdim, h * kdim, hv * vdim), dim=-1)
    q, k, v = q.reshape(1, total, h, kdim), k.reshape(1, total, h, kdim), v.reshape(1, total, hv, vdim)
    if not strided:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    g = -torch.rand((1, total, hv), device=test_backend.device, dtype=torch.float32, generator=gen)
    beta_shape = (1, total, hv, vdim) if vector_beta else (1, total, hv)
    beta = torch.rand(beta_shape, device=test_backend.device, dtype=torch.float32, generator=gen)
    maxlen = max(max(lengths, default=0), 1)
    pool = max(pool_min, n * maxlen + 7)
    # One distinct row per request/token; slot zero is reserved.
    idx = (torch.randperm(n * maxlen, device=test_backend.device, generator=gen) + 1).reshape(n, maxlen).to(torch.int32)
    if padding and n > 1:
        idx[-1] = 0
    accepted = (torch.arange(n, device=test_backend.device, dtype=torch.int32) % maxlen + 1) if spec else None
    state = torch.randn((pool, hv, vdim, kdim), device=test_backend.device, dtype=state_dtype, generator=gen) * 0.05
    offsets = [0]
    for l in lengths:
        offsets.append(offsets[-1] + l)
    cu = torch.tensor(offsets, device=test_backend.device, dtype=torch.int32)
    return dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=kdim**-0.5,
        initial_state=state,
        inplace_final_state=True,
        cu_seqlens=cu,
        ssm_state_indices=idx,
        num_accepted_tokens=accepted,
        use_qk_l2norm_in_kernel=True,
    )


@torch.no_grad()
def reference(case):
    q, k, v, g, beta = (case[x] for x in ("q", "k", "v", "g", "beta"))
    state0 = case["initial_state"]
    final = (
        state0.clone()
        if case["inplace_final_state"]
        else torch.zeros(
            (q.shape[0] * q.shape[1], v.shape[2], v.shape[3], q.shape[3]), dtype=state0.dtype, device=q.device
        )
    )
    out = torch.zeros_like(v)
    B, T, H, DK = q.shape
    HV = v.shape[2]
    offsets = case["cu_seqlens"]
    offsets = offsets.tolist() if offsets is not None else list(range(0, (B + 1) * T, T))
    indices = case["ssm_state_indices"]
    indices = None if indices is None else indices.tolist()
    accepted = case["num_accepted_tokens"]
    accepted = None if accepted is None else accepted.tolist()
    qf, kf, vf = [x.reshape(-1, *x.shape[2:]).float() for x in (q, k, v)]
    gf, bf = [x.reshape(-1, *x.shape[2:]).float() for x in (g, beta)]
    of = out.reshape(-1, HV, v.shape[-1])
    for n, (bos, eos) in enumerate(zip(offsets, offsets[1:])):
        row = None if indices is None else indices[n]
        if isinstance(row, int):
            row = [row] * max(eos - bos, 1)
        read_idx = n if row is None else row[0 if accepted is None else accepted[n] - 1]
        if row is not None and read_idx <= 0:
            continue
        st = state0[read_idx].float().clone()
        for t, pos in enumerate(range(bos, eos)):
            qq = qf[pos].repeat_interleave(HV // H, 0)
            kk = kf[pos].repeat_interleave(HV // H, 0)
            if case["use_qk_l2norm_in_kernel"]:
                qq = qq / torch.sqrt((qq * qq).sum(-1, keepdim=True) + 1.0e-6)
                kk = kk / torch.sqrt((kk * kk).sum(-1, keepdim=True) + 1.0e-6)
            qq = qq * case["scale"]
            st = st * gf[pos].exp()[:, None, None]
            delta = vf[pos] - (st * kk[:, None, :]).sum(-1)
            bt = bf[pos]
            delta = delta * (bt if bt.ndim == 2 else bt[:, None])
            st = st + delta[:, :, None] * kk[:, None, :]
            of[pos] = (st * qq[:, None, :]).sum(-1).to(out.dtype)
            if case["inplace_final_state"]:
                dest = n if row is None else row[t]
                if row is None or dest > 0:
                    final[dest] = st.to(final.dtype)
            else:
                final[pos] = st.to(final.dtype)
    return out, final


def check_close(out, state, ref_out, ref_state):
    torch.testing.assert_close(out, ref_out, rtol=1.0e-2, atol=2.0e-3)
    tol = 2.0e-4 if state.dtype == torch.float32 else 1.0e-2
    torch.testing.assert_close(state, ref_state, rtol=tol, atol=2.0e-5 if state.dtype == torch.float32 else 2.0e-3)
    assert torch.isfinite(out).all() and torch.isfinite(state).all()


def make_packed_case(
    n=4,
    h=4,
    hv=8,
    kdim=128,
    vdim=128,
    dtype=torch.bfloat16,
    state_dtype=torch.float32,
    seed=0,
    pool_min=0,
    projection_padding=0,
):
    c = make_case(
        n, 1, h, hv, kdim, vdim, dtype, state_dtype, seed, pool_min=pool_min, projection_padding=projection_padding
    )
    width = 2 * h * kdim + hv * vdim
    mixed = c["q"].as_strided((n, width), (c["q"].stride(1), 1), storage_offset=0)
    gen = torch.Generator(device=test_backend.device).manual_seed(seed + 71)
    a = torch.randn((n, hv), device=test_backend.device, dtype=dtype, generator=gen)
    b = torch.randn((n, hv), device=test_backend.device, dtype=dtype, generator=gen)
    A_log = torch.randn((hv,), device=test_backend.device, generator=gen) * 0.2
    dt_bias = torch.randn((hv,), device=test_backend.device, generator=gen)
    return dict(
        mixed_qkv=mixed,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=c["scale"],
        initial_state=c["initial_state"],
        out=torch.empty((n, 1, hv, vdim), device=test_backend.device, dtype=dtype),
        ssm_state_indices=c["ssm_state_indices"][:, 0],
        use_qk_l2norm_in_kernel=True,
    )


def unpack_reference_case(case, *, beta=None):
    """Unpack gates for the ordinary recurrence; the default rounds beta to b.dtype."""
    mixed = case["mixed_qkv"]
    n = mixed.shape[0]
    hv, dv, dk = case["initial_state"].shape[1:]
    h = (mixed.shape[1] - hv * dv) // (2 * dk)
    q, k, v = mixed.split((h * dk, h * dk, hv * dv), -1)
    g = -case["A_log"].float().exp() * torch.nn.functional.softplus(
        case["a"].float() + case["dt_bias"].float(), threshold=20
    )
    if beta is None:
        beta = case["b"].float().sigmoid().to(case["b"].dtype).float()
    return dict(
        q=q.view(n, 1, h, dk),
        k=k.view(n, 1, h, dk),
        v=v.view(n, 1, hv, dv),
        g=g.unsqueeze(1),
        beta=beta.unsqueeze(1),
        scale=case["scale"],
        initial_state=case["initial_state"],
        inplace_final_state=True,
        cu_seqlens=None,
        ssm_state_indices=case["ssm_state_indices"],
        num_accepted_tokens=None,
        use_qk_l2norm_in_kernel=case["use_qk_l2norm_in_kernel"],
    )


@torch.no_grad()
def reference_packed(case, *, beta=None):
    return reference(unpack_reference_case(case, beta=beta))


def measure_decode_providers(providers, state, *, active_rows, cache="warm", warmup_ms=1000, rep_ms=100, rounds=7):
    """Return per-call milliseconds; state restoration and cache eviction are untimed."""
    use_graph = test_backend.is_nvidia() and graph_benchmark_enabled()

    # Only the indexed prefix of the state pool is accessed during timing.
    state = state[:active_rows]
    original = state.clone()
    eviction = torch.empty(256 * 1024**2, device=test_backend.device, dtype=torch.uint8) if cache == "cold" else None
    measurements = {}

    def capture(fn):
        state.copy_(original)
        fn()
        test_backend.device_fn.synchronize()
        if not use_graph:
            def time_call():
                test_backend.device_fn.synchronize()
                start_time = time.perf_counter()
                fn()
                test_backend.device_fn.synchronize()
                return (time.perf_counter() - start_time) * 1000

            return time_call

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        start = torch.cuda.Event(enable_timing=True, external=True)
        end = torch.cuda.Event(enable_timing=True, external=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
            start.record()
            fn()
            end.record()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        def time_replay():
            graph.replay()
            end.synchronize()
            return start.elapsed_time(end)

        return time_replay

    def samples(name, budget_ms):
        measure = measurements[name]
        stop = time.perf_counter() + budget_ms / 1000
        values = []
        while len(values) < 5 or time.perf_counter() < stop:
            state.copy_(original)
            if eviction is not None:
                eviction.zero_()
            values.append(measure())
        return values

    try:
        for name, fn in providers.items():
            measurements[name] = capture(fn)
        for name in providers:
            samples(name, warmup_ms)
        medians = {name: [] for name in providers}
        counts = {name: [] for name in providers}
        names = list(providers)
        for index in range(rounds):
            order = names[index % len(names) :] + names[: index % len(names)]
            for name in order:
                values = samples(name, rep_ms)
                medians[name].append(statistics.median(values))
                counts[name].append(len(values))
        return {name: statistics.median(values) for name, values in medians.items()}, {
            "round_medians_ms": medians,
            "samples_per_round": counts,
            "warmup_ms": warmup_ms,
            "rep_ms": rep_ms,
            "cache": cache,
            "timer": "gpu_graph" if use_graph else "synchronized_wall",
            "scope": (
                "one operator call per CUDA Graph; external events; reset/eviction excluded"
                if use_graph else "one synchronized operator call including host dispatch; reset/eviction excluded"
            ),
        }
    finally:
        state.copy_(original)


@lru_cache(maxsize=2)
def load_vllm_recurrent(op_name, write):
    """Find a callable baseline in either vLLM layout, once per operator."""
    errors = []
    for name in (
        "vllm.third_party.flash_linear_attention.ops.fused_recurrent",
        "vllm.model_executor.layers.fla.ops.fused_recurrent",
    ):
        try:
            module = importlib.import_module(name)
            if callable(getattr(module, op_name, None)):
                return module
            errors.append(f"{name}: missing callable {op_name}")
        except (ImportError, AttributeError, RuntimeError) as exc:
            errors.append(f"{name}: {exc}")
    write(f"[vLLM baseline unavailable] {op_name}: {'; '.join(errors)}")
    return None


def record_decode_result(record_property, op_name, shape, dtype, state_dtype, module, latency, measurement, write):
    from benchmark.recording import benchmark_metric, record_benchmark_result

    source = Path(module.__file__) if module is not None else None
    baseline_ms = latency.get("vllm")

    n, length, h, hv = shape
    speedup = baseline_ms / latency["candidate"] if baseline_ms is not None and latency["candidate"] > 0 else None
    ratio = f"{speedup:.2f}x" if speedup is not None else "N/A"
    baseline = f"{baseline_ms:.4f}" if baseline_ms is not None else "N/A"
    write(
        f"{op_name} | {test_backend.get_device_name()} | N={n} L={length} H={h} HV={hv} K=V=128 "
        f"| {dtype} state={state_dtype} | {measurement['cache']} {measurement['timer']} "
        f"| FlagAttention={latency['candidate']:.4f} ms | vLLM(ms)={baseline} | speedup={ratio}"
    )
    record_benchmark_result(
        record_property,
        op_name=op_name,
        dtype=str(dtype).removeprefix("torch."),
        mode=f"operator_{measurement['timer']}_{measurement['cache']}",
        result=[
            benchmark_metric(
                case_id="N{}_L{}_H{}_HV{}_{}_{}_{}".format(
                    *shape, str(dtype).removeprefix("torch."), str(state_dtype).removeprefix("torch."), measurement["cache"]
                ),
                shape_detail=dict(
                    zip(("N", "L", "H", "HV"), shape),
                    K=128,
                    V=128,
                    state_dtype=str(state_dtype),
                    cache=measurement["cache"],
                    workload="mtp" if shape[1] > 1 else "decode",
                ),
                latency=latency["candidate"],
                latency_base=baseline_ms,
                speedup=speedup,
            )
        ],
        baseline_name="vllm" if module is not None else None,
        baseline_version=importlib.import_module("vllm").__version__ if module is not None else None,
        baseline_source=str(source) if source is not None else None,
        baseline_sha256=hashlib.sha256(source.read_bytes()).hexdigest() if source is not None else None,
        measurement=measurement,
    )
