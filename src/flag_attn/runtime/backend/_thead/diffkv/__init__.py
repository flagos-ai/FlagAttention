# Copyright 2026 FlagOS Contributors
# Copyright contributors to the vLLM project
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

"""T-Head PPU Triton backend for DiffKV paged attention."""

from flag_attn.runtime.backend._thead.diffkv.api import (
    OP_NAME,
    DiffKVBackend,
    DiffKVPath,
    diffkv_attention,
    unified_attention_diffkv,
)

__all__ = [
    "OP_NAME",
    "DiffKVBackend",
    "DiffKVPath",
    "diffkv_attention",
    "unified_attention_diffkv",
]
