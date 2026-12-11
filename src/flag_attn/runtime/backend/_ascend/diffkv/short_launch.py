# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional C++ host submission for short-window DiffKV decode."""

from __future__ import annotations

import hashlib
import math
import os
import platform
import shutil
import sys
import threading
from pathlib import Path

import torch
import triton

from .diffkv_decode import _diffkv_decode_window_kernel


_HOST = None
_HOST_FAILED = False
_HOST_ERROR = None
_LOCK = threading.RLock()


def _find_cann_toolkit():
    """Find matching CANN headers and runtime library in the active toolkit."""
    roots = []
    for name in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_HOME"):
        if value := os.environ.get(name):
            roots.append(Path(value).expanduser())

    compiler = os.environ.get("CCEC") or shutil.which("ccec")
    if not compiler and (compiler_dir := os.environ.get("TRITON_NPU_COMPILER_PATH")):
        compiler = str(Path(compiler_dir) / "ccec")
    if compiler and (compiler_path := shutil.which(compiler)):
        roots.extend(Path(compiler_path).resolve().parents)

    roots.append(Path("/usr/local/Ascend/ascend-toolkit/latest"))
    for root in dict.fromkeys(roots):
        acl_header = root / "include/acl/acl.h"
        runtime_library = root / "lib64/libruntime.so"
        runtime_headers = (
            root / "aarch64-linux/pkg_inc/runtime/runtime/rt.h",
            root / "include/runtime/rt.h",
        )
        if acl_header.is_file() and runtime_library.is_file():
            if runtime_header := next((path for path in runtime_headers if path.is_file()), None):
                return root.resolve(), runtime_header.resolve()
    raise FileNotFoundError("Could not locate CANN headers and runtime library")


def _host_module():
    global _HOST, _HOST_FAILED, _HOST_ERROR
    if _HOST is not None or _HOST_FAILED:
        return _HOST
    with _LOCK:
        if _HOST is not None or _HOST_FAILED:
            return _HOST
        try:
            import torch_npu
            from torch.utils.cpp_extension import load

            source = Path(__file__).with_suffix(".cpp")
            package = Path(torch_npu.__file__).parent
            toolkit, runtime_header = _find_cann_toolkit()
            libraries = [Path(torch.__file__).parent / "lib/libc10.so", package / "lib/libtorch_npu.so"]
            artifacts = [
                *libraries, toolkit / "include/acl/acl.h",
                toolkit / "lib64/libruntime.so", runtime_header,
            ]
            stamp = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in artifacts]
            identity = (
                source.read_text(), torch.__version__, torch_npu.__version__, sys.version,
                platform.machine(), torch._C._GLIBCXX_USE_CXX11_ABI,
                str(toolkit), stamp,
            )
            digest = hashlib.sha256(repr(identity).encode()).hexdigest()[:24]
            cache = Path(os.environ.get("TRITON_CACHE_DIR", str(Path.home() / ".triton/cache")))
            build = cache / "diffkv_short_host" / digest
            build.mkdir(parents=True, exist_ok=True)
            previous = os.environ.get("MAX_JOBS")
            os.environ["MAX_JOBS"] = "1"
            try:
                _HOST = load(
                    name="diffkv_short_host_" + digest,
                    sources=[str(source)],
                    extra_cflags=["-O2", "-std=c++17"],
                    extra_include_paths=[
                        str(package / "include"), str(toolkit / "include"),
                        str(toolkit / "aarch64-linux/include"),
                        str(toolkit / "aarch64-linux/pkg_inc"),
                        str(toolkit / "aarch64-linux/pkg_inc/runtime"),
                    ],
                    extra_ldflags=[
                        "-L" + str(package / "lib"), "-ltorch_npu",
                        "-L" + str(toolkit / "lib64"), "-lruntime",
                        "-Wl,-rpath," + str(package / "lib"),
                    ],
                    build_directory=str(build),
                    verbose=False,
                )
            finally:
                if previous is None:
                    os.environ.pop("MAX_JOBS", None)
                else:
                    os.environ["MAX_JOBS"] = previous
        except (ImportError, OSError, RuntimeError, StopIteration) as error:
            _HOST_ERROR = str(error)
            _HOST_FAILED = True
        return _HOST


def _eligible(q, k, v, lengths, tables, window, scale):
    if not (isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor)
            and isinstance(v, torch.Tensor) and isinstance(lengths, torch.Tensor)
            and isinstance(tables, torch.Tensor)):
        return False
    if not (q.ndim == 3 and k.ndim == 4 and v.ndim == 4
            and lengths.ndim == 1 and tables.ndim == 2 and 0 < window <= 128
            and math.isfinite(scale)):
        return False
    batch, hq, dqk = q.shape
    pages, page_size, hkv, kd = k.shape
    return (
        batch > 0 and hkv > 0 and hq // hkv == 8 and hq % hkv == 0
        and pages > 0 and page_size == 16 and dqk == kd == 192
        and v.shape == (pages, page_size, hkv, 128)
        and lengths.shape == (batch,) and tables.shape[0] == batch and tables.shape[1] > 0
        and q.device.type == "npu" and all(t.device == q.device for t in (k, v, lengths, tables))
        and q.dtype in (torch.bfloat16, torch.float16) and k.dtype == q.dtype and v.dtype == q.dtype
        and lengths.dtype == torch.int32 and tables.dtype == torch.int32
        and q.is_contiguous() and lengths.is_contiguous() and tables.is_contiguous()
        and k.stride(-1) == 1 and v.stride(-1) == 1
        and all(t.data_ptr() % 16 == 0 for t in (q, k, v, lengths, tables))
    )


def launch(q, k, v, lengths, tables, scale, window):
    """Return a fast-path output, or ``None`` to use the public API fallback."""
    if _HOST_FAILED:
        return None
    runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
    if runtime is None or runtime.debug or getattr(runtime.launch_enter_hook, "calls", None) or getattr(runtime.launch_exit_hook, "calls", None):
        return None
    if torch.npu.is_current_stream_capturing():
        return None
    use_direct = os.environ.get("FLAGATTN_DIFFKV_DIRECT", "1") != "0"
    run_cached = "run_direct" if use_direct else "run_cached"
    if _HOST is not None:
        result = getattr(_HOST, run_cached)(q, k, v, lengths, tables, scale, window)
        if result is not None:
            return result
    if not _eligible(q, k, v, lengths, tables, window, scale):
        return None
    host = _host_module()
    if host is None:
        return None
    result = getattr(host, run_cached)(q, k, v, lengths, tables, scale, window)
    if result is not None:
        return result

    batch, hq, dqk = q.shape
    _, page_size, hkv, _ = k.shape
    dv = v.shape[-1]
    output = torch.empty((batch, hq, dv), device=q.device, dtype=q.dtype)
    grid = (batch, hkv)
    args = (
        q, k, v, lengths, tables, output, scale,
        hq, hq // hkv, page_size, tables.stride(0), k.stride(), v.stride(),
        window, dqk, 256, dv, max(16, triton.next_power_of_2(window)),
    )
    kernel = _diffkv_decode_window_kernel[grid](*args)
    if hasattr(kernel, "result"):
        kernel = kernel.result()
    try:
        template = (*grid, 1, 0, kernel.function, kernel.packed_metadata,
                    None, None, None, *([None] * 6), scale, *args[7:])
        host.register_launch(q, k, v, lengths, tables, window, kernel.run.launch,
                             template, kernel.function, kernel.metadata.workspace_size, kernel.name)
    except AttributeError:
        pass
    return output
