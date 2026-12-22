# Native Host FlashAttention providers

The optional build modules in `src/flag_attn/native_host` adapt two published
CUDA implementations to PrivateUse1. They are for consumers such as Torch-FL
built against CPU PyTorch. They do not change the public Triton attention
function, install an accelerator runtime or import a driver at package build time.

## Build contract

Use CMake 3.19 or newer with C++ and CUDA enabled. The consumer supplies
`PYTHON_EXECUTABLE`, a `torch_cpu_library` target, the install directory
`CMAKE_INSTALL_LIBDIR`, CUDA toolkit include directories and a host include
directory with the FlagOS stream API in `flagos.h`. Link the consumer to the
CUDA runtime. Resolve `provider` to the installed `flag_attn/native_host`
directory or to the matching directory under `src` in this checkout.

Enable either or both providers once per build. Both add object files to
the consumer target, with no additional runtime dispatch through Python.

```cmake
include("${provider}/nvidia_fa2.cmake")
flag_attn_add_fa2(my_extension "${pytorch_root}" "${host_include}")
include("${provider}/nvidia_fa3.cmake")
flag_attn_add_fa3(my_extension "${fa3_root}" "${host_include}")
```

* **FA2** uses PyTorch v2.10.0 with its flash-attention submodule at
  `979702c8` and CUTLASS. Call `flag_attn::try_flash_attention` from
  `<flag_attn/flash.h>` on PrivateUse1 tensors. It accepts dense BF16
  Q/K/V in BHSD layout on Hopper with head sizes 64 or 128. An undefined
  result means the caller should continue dispatch. Masked, dropout and GQA
  calls stay with the caller. Backward honors PyTorch deterministic mode.
* **FA3** uses [flash_attn_3_nv v1.0.3](https://github.com/alihassanijr/flash_attn_3_nv/tree/v1.0.3)
  with its CUTLASS submodule. It builds SM90a kernels and registers the
  existing `torch_fl_fa3` PrivateUse1 namespace. The consumer loads the
  generated `flash_attn_3_nv` package from the install directory after
  native registration. Dense and packed variable-length calls support FP16
  and BF16 with equal Q/K/V head widths 64, 96, 128, 192 and 256. Set
  `FLASH_ATTENTION_DETERMINISTIC=1` before import to force deterministic
  backward. Otherwise the caller controls the setting.

The generators validate upstream source fingerprints. The install rules
include the upstream licenses. Use a clean build directory when changing
providers or upstream versions.

## Validation

Run the host tests without importing Torch or Triton. The source checkouts
enable the two output snapshot tests. They require only the source files,
without a built PyTorch or FA3 extension.

```bash
FLAGOS_NVIDIA_FA2_PYTORCH_SOURCE=/path/to/pytorch \
FLAGOS_NVIDIA_FA3_SOURCE=/path/to/flash_attn_3_nv \
python -B tests/test_native_host_flash.py -v
```

Before release, run the consumer's dense SDPA and dense/varlen FA3 hardware
comparisons on Hopper. Compare output and gradient bytes with deterministic
backward, then measure forward and backward timings against the same build
without the relocation, using identical inputs, warmup and compiler flags.
