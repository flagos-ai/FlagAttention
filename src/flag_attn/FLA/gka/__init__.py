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

"""Portable pure-Triton implementation of Gated KalmaNet (GKA)."""

from .chunk import check_gka_inputs, chunk_gka
from .chunk_solve_bwd import chunk_gka_solve_bwd
from .chunk_solve_fwd import chunk_gka_solve_fwd
from .fused_recurrent import fused_recurrent_gka
from .naive import naive_recurrent_gka, naive_recurrent_gka_chebyshev

__all__ = [
    "check_gka_inputs",
    "chunk_gka",
    "chunk_gka_solve_fwd",
    "chunk_gka_solve_bwd",
    "fused_recurrent_gka",
    "naive_recurrent_gka",
    "naive_recurrent_gka_chebyshev",
]
