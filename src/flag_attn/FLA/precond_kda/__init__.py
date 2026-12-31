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

"""Portable pure-Triton implementation of Preconditioned KDA."""

from __future__ import annotations

from .chunk import chunk_precond_kda
from .fused_recurrent import fused_recurrent_precond_kda
from .naive import naive_recurrent_precond_kda

__all__ = [
    "chunk_precond_kda",
    "fused_recurrent_precond_kda",
    "naive_recurrent_precond_kda",
]
