// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#include "include/flag_attn/fa2.h"
#include <ATen/Context.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/autograd/custom_function.h>
#include <cuda_runtime.h>

namespace flagos_flash {
static cudaDeviceProp* properties(int device) {
  thread_local int cached = -1;
  thread_local cudaDeviceProp props;
  if (device != cached) {
    auto rc = cudaGetDeviceProperties(&props, device);
    TORCH_CHECK(rc == cudaSuccess, cudaGetErrorString(rc));
    cached = device;
  }
  return &props;
}
} // namespace flagos_flash

#include "dense.inc"

namespace at::native::flagos::nvidia {
namespace {
using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

struct FlashSDPA : torch::autograd::Function<FlashSDPA> {
  static Tensor forward(AutogradContext* ctx, Tensor q, Tensor k, Tensor v,
                        bool causal, double scale) {
    c10::DeviceGuard guard(q.device());
    std::optional<Tensor> out, bias;
    auto result = flagos_flash::mha_fwd(q, k, v, out, bias, 0, scale, causal,
                                       -1, -1, 0, false, std::nullopt);
    ctx->save_for_backward({q, k, v, std::get<0>(result), std::get<4>(result)});
    ctx->saved_data["scale"] = scale;
    ctx->saved_data["causal"] = causal;
    return std::get<0>(result);
  }

  static variable_list backward(AutogradContext* ctx, variable_list grad) {
    auto saved = ctx->get_saved_variables();
    c10::DeviceGuard guard(saved[0].device());
    std::optional<Tensor> dq, dk, dv, bias;
    auto result = flagos_flash::mha_bwd(
        grad[0].contiguous(), saved[0], saved[1], saved[2], saved[3], saved[4],
        dq, dk, dv, bias, 0, ctx->saved_data["scale"].toDouble(),
        ctx->saved_data["causal"].toBool(), -1, -1, 0,
        at::globalContext().deterministicAlgorithms() &&
            !at::globalContext().deterministicAlgorithmsWarnOnly(),
        Tensor(), Tensor());
    return {std::get<0>(result), std::get<1>(result), std::get<2>(result), Tensor(), Tensor()};
  }
};
} // namespace

Tensor FlashAttention(const Tensor& q, const Tensor& k, const Tensor& v,
                      bool causal, std::optional<double> scale) {
  if (flagos_flash::properties(q.get_device())->major != 9) {
    return {};
  }
  return FlashSDPA::apply(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                          causal, scale.value_or(1.0 / std::sqrt(q.size(3)))).transpose(1, 2);
}
} // namespace at::native::flagos::nvidia
