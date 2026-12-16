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

# AttnRes policy keyed by operation. The default preserves the current Hygon
# threshold; add per-device overrides only after measuring them.
HEURISTICS_CONFIGS = {
    "fused_attnres": {
        "default": {"join_reductions_max_rows": 1024},
        "by_sm_count": {},
    },
    "inkling_fa4_rel_attention": {
        "default": {
            "auto_split_max_seqlen_q": 4,
            "auto_split_min_k_blocks": 8,
            "auto_split_min_blocks_per_split": 32,
            "auto_split_max_splits": 64,
            "large_grid_rows": 1024,
            "single_split_max_k": 128,
            "extra_split_min_k": 512,
            "dense_splits": 4,
            "dense_max_splits": 8,
            # (query tile, KV tile, waves)
            "dense_tile": (32, 64, 4),
            "dense_large_tile": (32, 64, 2),
            "flagtree_large_tile": (16, 32, 1),
        },
        "by_sm_count": {},
    },
}
