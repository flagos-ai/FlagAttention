// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/Context.h>
#include "fa2.h"

namespace flag_attn {
// An undefined tensor lets the caller continue its normal SDPA dispatch.
inline at::Tensor try_flash_attention(const at::Tensor& query, const at::Tensor& key,
                                      const at::Tensor& value,
                                      const std::optional<at::Tensor>& attn_mask,
                                      double dropout_p, bool is_causal,
                                      std::optional<double> scale, bool enable_gqa) {
  if (at::globalContext().userEnabledFlashSDP() && !attn_mask &&
      dropout_p == 0.0 && !enable_gqa && query.dim() == 4 &&
      key.dim() == 4 && value.dim() == 4 && !query.is_nested() &&
      !key.is_nested() && !value.is_nested() && query.numel() && key.numel() &&
      query.device() == key.device() && query.device() == value.device() &&
      query.scalar_type() == at::kBFloat16 &&
      key.scalar_type() == at::kBFloat16 &&
      value.scalar_type() == at::kBFloat16 &&
      query.size(0) == key.size(0) && query.size(0) == value.size(0) &&
      query.size(1) == key.size(1) && query.size(1) == value.size(1) &&
      key.sizes() == value.sizes() && query.size(2) > 0 &&
      key.size(2) > 0 && query.size(3) == key.size(3) &&
      query.size(3) == value.size(3) &&
      (query.size(3) == 64 || query.size(3) == 128) &&
      query.stride(3) == 1 && key.stride(3) == 1 && value.stride(3) == 1 &&
      !(is_causal && query.size(2) != key.size(2))) {
    return at::native::flagos::nvidia::FlashAttention(query, key, value, is_causal, scale);
  }
  return {};
}
} // namespace flag_attn
