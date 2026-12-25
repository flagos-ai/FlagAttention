# Copyright 2026 FlagOS Contributors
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

"""HY3 paged attention for MUSA."""

from .decode_bf16 import (
    assign_attention_decode_task,
    attention_decode_bf16,
    decode_dynamic,
    decode_static,
    get_attention_decode_task_workspace,
    prepare,
)
from .prefill_fp8 import QuantType, attention_with_kvcache_blocksparse_prefill_fp8

__all__ = [
    "QuantType",
    "attention_with_kvcache_blocksparse_prefill_fp8",
    "prepare",
    "decode_static",
    "decode_dynamic",
    "get_attention_decode_task_workspace",
    "assign_attention_decode_task",
    "attention_decode_bf16",
]
