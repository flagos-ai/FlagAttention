// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>
#include <optional>

namespace at::native::flagos::nvidia {
Tensor FlashAttention(const Tensor& q, const Tensor& k, const Tensor& v,
                      bool causal, std::optional<double> scale);
} // namespace at::native::flagos::nvidia
