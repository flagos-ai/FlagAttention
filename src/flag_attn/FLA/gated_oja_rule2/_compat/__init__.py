# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the parent gated_oja_rule2 package.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from .decorators import input_guard, tensor_cache
from .env import FLA_DISABLE_TENSOR_CACHE, autotune_cache_kwargs
from .hardware import (
    IS_AMD,
    IS_BF16X3_SUPPORTED,
    IS_GATHER_SUPPORTED,
    IS_NVIDIA_BLACKWELL,
    IS_NVIDIA_HOPPER,
    IS_TF32_SUPPORTED,
    IS_TMA_SUPPORTED,
    autocast_custom_bwd,
    autocast_custom_fwd,
    check_shared_mem,
)

is_nvidia_hopper = IS_NVIDIA_HOPPER

__all__ = [
    'FLA_DISABLE_TENSOR_CACHE',
    'IS_AMD',
    'IS_BF16X3_SUPPORTED',
    'IS_GATHER_SUPPORTED',
    'IS_NVIDIA_BLACKWELL',
    'IS_NVIDIA_HOPPER',
    'IS_TF32_SUPPORTED',
    'IS_TMA_SUPPORTED',
    'autocast_custom_bwd',
    'autocast_custom_fwd',
    'autotune_cache_kwargs',
    'check_shared_mem',
    'input_guard',
    'is_nvidia_hopper',
    'tensor_cache',
]
