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

"""Lazy Iluvatar backend overrides."""

import importlib

_OPERATOR_EXPORTS = {
    "chunk_gka": (".gka.chunk", "chunk_gka"),
    "fused_recurrent_gka": (".gka.fused_recurrent", "fused_recurrent_gka"),
    "mesa_net_decoding_one_step": (".mesa_net.decoding_one_step", "mesa_net_decoding_one_step"),
    "chunk_triadic_gdn": (".triadic_gdn.chunk", "chunk_triadic_gdn"),
    "fused_recurrent_triadic_gdn": (".triadic_gdn.fused_recurrent", "fused_recurrent_triadic_gdn"),
}


def __getattr__(name):
    try:
        module, symbol = _OPERATOR_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(importlib.import_module(module, __name__), symbol)
    globals()[name] = value
    return value


__all__ = sorted(_OPERATOR_EXPORTS)
