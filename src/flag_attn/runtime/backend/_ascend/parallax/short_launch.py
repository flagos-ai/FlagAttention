# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional short-inference host fusion using the standard Triton launcher."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import platform
import sys
import threading

import torch
import triton

_HOST = None
_HOST_FAILED = False
_FAILURES = {}
_PREPARED = {}
_LOCK = threading.RLock()


def _host_module():
    global _HOST, _HOST_FAILED
    if _HOST is not None or _HOST_FAILED:
        return _HOST
    with _LOCK:
        if _HOST is not None or _HOST_FAILED:
            return _HOST
        try:
            import torch_npu
            from torch.utils.cpp_extension import load

            source = Path(__file__).with_suffix(".cpp")
            source_text = source.read_text()
            package = Path(torch_npu.__file__).parent
            candidates = [Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")),
                          Path("/usr/local/Ascend/ascend-toolkit/latest")]
            toolkit = next(p for p in candidates if (p / "include/acl/acl.h").is_file())
            libraries = [Path(torch.__file__).parent / "lib/libc10.so", package / "lib/libtorch_npu.so"]
            stamp = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in libraries]
            identity = (source_text, torch.__version__, torch_npu.__version__, sys.version,
                        platform.machine(), torch._C._GLIBCXX_USE_CXX11_ABI, stamp)
            digest = hashlib.sha256(repr(identity).encode()).hexdigest()[:24]
            cache = Path(os.environ.get("TRITON_CACHE_DIR", str(Path.home() / ".triton/cache")))
            build = cache / "parallax_short_host" / digest
            build.mkdir(parents=True, exist_ok=True)
            previous = os.environ.get("MAX_JOBS")
            os.environ["MAX_JOBS"] = "1"
            try:
                _HOST = load(
                    name="parallax_short_host_" + digest, sources=[str(source)],
                    extra_cflags=["-O2", "-std=c++17"],
                    extra_include_paths=[str(package / "include"), str(toolkit / "include"),
                                         str(toolkit / "aarch64-linux/include")],
                    extra_ldflags=["-L" + str(package / "lib"), "-ltorch_npu",
                                   "-Wl,-rpath," + str(package / "lib")],
                    build_directory=str(build), verbose=False,
                )
            finally:
                if previous is None:
                    os.environ.pop("MAX_JOBS", None)
                else:
                    os.environ["MAX_JOBS"] = previous
        except (ImportError, OSError, RuntimeError, StopIteration) as error:
            _FAILURES["host"] = str(error)
            _HOST_FAILED = True
        return _HOST


def _prepare(q, r, k, v, scale, shape):
    from .inference_forward import _short_vector_inference, _full_key_inference

    B, T, HQ, H, D = shape
    BD = 1 << (D - 1).bit_length()
    NK = 1 << (T - 1).bit_length()
    vector = BD <= 64 and T * B * HQ <= 65535 and B * HQ * T * NK * BD <= 2 * 1024 * 1024
    fn = _short_vector_inference if vector else _full_key_inference
    grid = (T if vector else (T + 15) // 16, B * HQ, 1)
    tensors = tuple(t.contiguous() for t in (q, r, k, v))
    output = torch.empty_like(tensors[0])
    parameters = (*tensors, output, scale * 1.4426950216, T, HQ, H, D, BD)
    parameters += (NK,) if vector else (16, NK)
    # Compile and initialize the installed launcher's complete ABI normally.
    kernel = fn[grid](*parameters, num_warps=4, num_stages=1)
    if hasattr(kernel, "result"):
        kernel = kernel.result()
    if not str(kernel.metadata.arch).startswith("Ascend910B"):
        return None
    template = (*grid, 0, kernel.function, kernel.packed_metadata, None, None, None,
                *([None] * 6), *parameters[6:])
    return kernel, kernel.run.launch, template


def launch(q, r, k, v, scale):
    """Fuse host work for short dense inference; retain the usual launch fallback."""
    runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
    if runtime is None or _HOST_FAILED:
        return None
    if (runtime.debug or getattr(runtime.launch_enter_hook, "calls", None)
            or getattr(runtime.launch_exit_hook, "calls", None)):
        return None
    if torch.npu.is_current_stream_capturing():
        return None
    if _HOST is not None:
        output = _HOST.run_cached(q, r, k, v, scale)
        if output is not None:
            return output
    if q.ndim != 4 or k.ndim != 4 or q.device.type != "npu":
        return None
    B, T, HQ, D = q.shape
    H = k.shape[2]
    if not (B > 0 and 0 < T <= 128 and HQ > 0 and H > 0 and HQ % H == 0 and 16 <= D <= 128):
        return None
    if q.dtype not in (torch.float16, torch.bfloat16) or (T + 15) // 16 * B * HQ > 65535:
        return None
    key = (B, T, HQ, H, D, q.dtype, q.device.index, scale)
    prepared = _PREPARED.get(key)
    if prepared is None:
        if key in _FAILURES:
            return None
        with _LOCK:
            prepared = _PREPARED.get(key)
            if prepared is None:
                if (r.shape != q.shape or v.shape != k.shape or k.shape[:2] != q.shape[:2]
                        or k.shape[-1] != D or any(t.dtype != q.dtype or t.device != q.device
                                                  for t in (r, k, v))):
                    return None
                host = _host_module()
                if host is None:
                    return None
                try:
                    prepared = _prepare(q, r, k, v, scale, (B, T, HQ, H, D))
                except (RuntimeError, ValueError, AttributeError) as error:
                    _FAILURES[key] = str(error)
                    return None
                if prepared is None:
                    return None
                if len(_PREPARED) >= 64:
                    _PREPARED.clear()
                _PREPARED[key] = prepared
    kernel, launcher, template = prepared
    _HOST.register_launch(q, k, scale, launcher, template)
    return _HOST.run_cached(q, r, k, v, scale)
