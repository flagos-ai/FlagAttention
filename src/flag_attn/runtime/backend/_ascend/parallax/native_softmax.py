"""Optional C220 SDK prefix softmax; unsupported configurations retain Triton."""
import torch
import triton


import ctypes as _native_ctypes
import hashlib as _native_hashlib
import json as _native_json
import math as _native_math
import os as _native_os
from pathlib import Path as _NativePath
import shutil as _native_shutil
import subprocess as _native_subprocess
import tempfile as _native_tempfile
import threading as _native_threading

_NATIVE_SOFTMAX_CACHE: dict = {}
_NATIVE_SOFTMAX_FAILURES: dict = {}
_NATIVE_SOFTMAX_LOCK = _native_threading.RLock()
_NATIVE_ENV = None

class _NativeSoftmaxArgs(_native_ctypes.Structure):
    _fields_ = [("scores", _native_ctypes.c_uint64), ("projection", _native_ctypes.c_uint64),
                ("output", _native_ctypes.c_uint64), ("rows", _native_ctypes.c_int32),
                ("time", _native_ctypes.c_int32)]

def _native_environment():
    global _NATIVE_ENV
    if _NATIVE_ENV is False:
        return None
    if _NATIVE_ENV is not None:
        return _NATIVE_ENV
    from triton.backends.ascend import driver as native_driver
    loader = _NativePath(native_driver.__file__).with_name("npu_utils.cpp").read_text()
    # The returned handle must match the launch API. Newer ACL loaders use a
    # different handle type and continue through the Triton fallback.
    if "rtDevBinaryRegister" not in loader or "aclrtBinaryLoadFromData" in loader:
        _NATIVE_ENV = False
        return None
    executable = _native_shutil.which("ccec")
    if executable is None:
        _NATIVE_ENV = False
        return None
    compiler = _NativePath(executable).resolve()
    root = compiler.parents[3]
    include = next((p for p in (root / "aarch64-linux/tikcpp/tikcfw",
                               root / "tikcpp/tikcfw", root / "include/ascendc")
                    if (p / "kernel_operator.h").is_file()), None)
    if include is None:
        _NATIVE_ENV = False
        return None
    version = _native_subprocess.run([str(compiler), "--version"], capture_output=True,
                                     text=True, check=True, timeout=30).stdout
    library = _native_ctypes.CDLL("libruntime.so")
    launch = library.rtKernelLaunch
    launch.argtypes = [_native_ctypes.c_void_p, _native_ctypes.c_uint32,
                       _native_ctypes.c_void_p, _native_ctypes.c_uint32,
                       _native_ctypes.c_void_p, _native_ctypes.c_void_p]
    launch.restype = _native_ctypes.c_int
    _NATIVE_ENV = dict(compiler=str(compiler), include=include, version=version,
                       loader_hash=_native_hashlib.sha256(loader.encode()).hexdigest(),
                       header_stamp=(include / "kernel_operator.h").stat().st_mtime_ns,
                       library=library, launch=launch)
    return _NATIVE_ENV

def _get_native_softmax(width, dtype, device):
    key = (width, dtype, device)
    with _NATIVE_SOFTMAX_LOCK:
        if key in _NATIVE_SOFTMAX_CACHE:
            return _NATIVE_SOFTMAX_CACHE[key]
        try:
            env = _native_environment()
            target = triton.runtime.driver.active.get_current_target()
            if env is None or not str(target.arch).startswith("Ascend910B"):
                _NATIVE_SOFTMAX_CACHE[key] = None
                return None
            utils = triton.runtime.driver.active.utils
            cores = int(utils.get_device_properties(device)["num_vectorcore"])
            if cores <= 0:
                raise RuntimeError("No vector-core count reported")
            flags = ["-O2", "--cce-auto-sync=off", "-x", "cce", "--cce-aicore-only",
                     "--cce-aicore-arch=dav-c220-vec", "-std=c++17", f"-DNK={width}"]
            if dtype == torch.float16:
                flags.append("-DOUTPUT_HALF=1")
            for path in (env["include"], env["include"] / "interface", env["include"] / "impl"):
                flags += ["-I", str(path)]
            source_path = _NativePath(__file__).with_suffix(".cpp")
            source_text = source_path.read_text()
            payload = _native_json.dumps([source_text, env["compiler"], env["version"],
                                          env["header_stamp"], env["loader_hash"], flags])
            digest = _native_hashlib.sha256(payload.encode()).hexdigest()
            cache = _NativePath(_native_os.environ.get("TRITON_CACHE_DIR",
                                str(_NativePath.home() / ".triton/cache"))) / "parallax_native_softmax" / digest
            cache.mkdir(parents=True, exist_ok=True)
            binary_path = cache / "kernel.o"
            if not binary_path.is_file():
                with _native_tempfile.TemporaryDirectory(dir=cache) as temporary:
                    object_path = _NativePath(temporary) / "kernel.o"
                    build = _native_subprocess.run([env["compiler"], *flags, str(source_path),
                                                    "-c", "-o", str(object_path)],
                                                   capture_output=True, text=True, timeout=180)
                    if build.returncode or not object_path.is_file():
                        raise RuntimeError("Native softmax compilation failed: " + build.stderr)
                    if not object_path.read_bytes().startswith(b"\x7fELF"):
                        raise RuntimeError("Native softmax compiler did not emit ELF")
                    _native_os.replace(object_path, binary_path)
                    (cache / "kernel.cpp").write_text(source_text)
            binary = binary_path.read_bytes()
            loaded = utils.load_binary("native_parallax_softmax", binary, 0, device, "aiv")
            if not loaded[0] or not loaded[1]:
                raise RuntimeError("Native softmax binary registration failed")
            record = dict(module=loaded[0], function=loaded[1], binary=binary,
                          launch=env["launch"], cores=cores, path=str(binary_path))
            _NATIVE_SOFTMAX_CACHE[key] = record
            return record
        except (OSError, RuntimeError, ValueError, KeyError, AttributeError,
                _native_subprocess.SubprocessError) as error:
            _NATIVE_SOFTMAX_FAILURES[key] = str(error)
            _NATIVE_SOFTMAX_CACHE[key] = None
            return None


def _on_device(scores, projection, output, time, width, heads):
    device = scores.device.index
    record = _get_native_softmax(width, output.dtype, device)
    if record is None:
        return False
    args = _NativeSoftmaxArgs(scores.data_ptr(), projection.data_ptr(), output.data_ptr(),
                              heads * time, time)
    # Submit pending Torch producers before launching through the runtime API.
    stream = torch.npu.current_stream(device).npu_stream
    status = record["launch"](record["function"], min(record["cores"], heads * time),
                               _native_ctypes.byref(args), _native_ctypes.sizeof(args), None, stream)
    if status:
        raise RuntimeError(f"Native Parallax softmax launch failed: {status}")
    return True


def launch(scores, projection, output, time, width, heads):
    """Use an FP32 prefix reduction when its double buffer fits the C220 UB."""
    if not 2048 <= width <= 8192 or width & (width - 1) or not 0 < time <= width:
        return False
    if heads < 1 or heads * time * width * 4 >= (1 << 31):
        return False
    # Two FP32 input pairs, one FP32 workspace, one 16-bit output and scalars.
    if 22 * width + 128 > 192 * 1024:
        return False
    if scores.dtype != torch.float32 or projection.dtype != torch.float32:
        return False
    if output.dtype not in (torch.bfloat16, torch.float16):
        return False
    tensors = (scores, projection, output)
    if any(not x.is_contiguous() or x.data_ptr() & 31 or x.device != scores.device
           or x.numel() < heads * time * width for x in tensors):
        return False
    runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
    if runtime is not None and (getattr(runtime, "debug", False)
            or getattr(getattr(runtime, "launch_enter_hook", None), "calls", None)
            or getattr(getattr(runtime, "launch_exit_hook", None), "calls", None)):
        return False
    capture = getattr(torch.npu, "is_current_stream_capturing", None)
    if capture is not None and capture():
        return False
    device = scores.device.index
    if torch.npu.current_device() != device:
        with torch.npu.device(device):
            return _on_device(scores, projection, output, time, width, heads)
    return _on_device(scores, projection, output, time, width, heads)
