# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Generate a dense, dropout-free Native Host binding for PyTorch 2.10 FlashAttention."""

import argparse
from hashlib import sha256
from pathlib import Path


def write(path: Path, text: str) -> None:
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def generate(api: Path, kernels: Path, output: Path) -> None:
    source = api.read_bytes()
    if sha256(source).hexdigest() != "0a2e90419f0583d9f34ffc22567fd0d6d882fdb6ec2260f5c7a0e5ba2afb3021":
        raise ValueError("Expected PyTorch v2.10.0 flash_api.cpp")
    host = source.decode()
    # Only instantiate matching BF16 head widths. Dropout stays on the composite.
    forward = host[: host.index("mha_varlen_fwd(")].rstrip().rsplit("\n", 1)[0]
    backward = host[host.index("void run_mha_bwd(") : host.index("mha_varlen_bwd(")]
    host = forward + "\n" + backward.rstrip().rsplit("\n", 1)[0]
    host = (
        host[: host.index("#define TORCH_ASSERT_ONLY")]
        + """
#include <ATen/ATen.h>
#include <cuda_runtime.h>
#include <flagos.h>
"""
        + host[host.index("C10_DIAGNOSTIC_PUSH") :]
    )
    host = host.replace(
        "#include <ATen/native/transformers/cuda/flash_attn/flash_api.h>",
        """
#undef FP16_SWITCH
#undef HEADDIM_SWITCH
#define FP16_SWITCH(cond, ...) [&] { using elem_type = cutlass::bfloat16_t; return __VA_ARGS__(); }()
#define HEADDIM_SWITCH(dim, ...) [&] { if (dim == 64) { constexpr int kHeadDim=64; return __VA_ARGS__(); } else { TORCH_CHECK(dim == 128); constexpr int kHeadDim=128; return __VA_ARGS__(); } }()
""",
    )
    host = (
        host[: host.index("    if (p_dropout > 0.0)  {\n        auto gen")]
        + host[host.index("    set_params_alibi(params", host.index("auto gen =")) :]
    )
    host = host.replace("x.is_cuda()", "x.device().type() == c10::DeviceType::PrivateUse1").replace(
        "must be on CUDA", "must be on FlagOS"
    )
    host = host.replace("at::kCUDA", "q.device()")
    host = host.replace("at::cuda::getCurrentDeviceProperties()", "properties(q.get_device())")
    host = host.replace(
        "at::cuda::getCurrentCUDAStream().stream()",
        "reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(q.get_device()))",
    )
    host = host.replace(
        "at::cuda::CUDAGuard device_guard{static_cast<signed char>(q.get_device())};",
        "",
    )
    output.mkdir(exist_ok=True, parents=True)
    write(output / "dense.inc", host + "\n} // namespace FLASH_NAMESPACE\n")
    sources = sorted(p for p in kernels.iterdir() if p.suffix in (".h", ".cuh", ".cu"))
    digest = sha256()
    for path in sources:
        digest.update(f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n".encode())
    if digest.hexdigest() != "f7fcaac3c11e88ab8c967ce42aeb2a840297aa2b25dbde5085e3284962d14ac5":
        raise ValueError("Expected PyTorch 2.10 FlashAttention submodule 979702c8")
    for path in sources:
        code = path.read_text().replace("ATen/cuda/CUDAGeneratorImpl.h", "ATen/cuda/PhiloxCudaState.h")
        code = code.replace(
            "#include <c10/cuda/CUDAException.h>",
            """#include <c10/util/Exception.h>
#define C10_CUDA_CHECK(x) do { auto rc=(x); TORCH_CHECK(rc == cudaSuccess, cudaGetErrorString(rc)); } while(0)
#define C10_CUDA_KERNEL_LAUNCH_CHECK() C10_CUDA_CHECK(cudaGetLastError())""",
        )
        write(output / path.name, code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("api", "kernels", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    generate(**vars(parser.parse_args()))
