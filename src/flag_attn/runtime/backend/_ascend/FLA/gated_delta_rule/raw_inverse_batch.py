# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Batched Raw inverse launchers for the Ascend GDN prep path.
"""

from __future__ import annotations

import os

from .fast_launch import fast_launch
from .kernel_opt_ascend import (
    _pick_pow2_batch,
    _stitch_aligned_kernel,
    _stitch_aligned_prezeroed_kernel,
)

_OFF = {"0", "false", "off", "no"}
_KKT_BATCH8_MIN_JOBS = 2048


def launch_kkt_blocks_dispatch(ke, kr, L_full, T, H, K, NT, BT, jobs):
    """Launch the legacy flat batched KKT with its original batch policy."""
    from .raw_inverse_prep import launch_kkt_blocks_batched

    enabled = os.environ.get("FLAG_ATTN_ASCEND_GDN_INVBATCH", "1").lower() not in _OFF
    batch = 8 if enabled and jobs >= _KKT_BATCH8_MIN_JOBS else 4
    launch_kkt_blocks_batched(
        ke, kr, L_full, T, H, K, NT, BT, batch_size=batch,
    )


def launch_stitch_inverse_dispatch(
    L_full, diag, inverse, H, NT, jobs, prezeroed=False, write_top=True,
):
    """Stitch contiguous inverse tiles.

    ``prezeroed=True`` permits the three-block stitch kernel and requires the
    top-right 32x32 block of every inverse tile to already be zero.
    ``write_top=False`` skips the diagonal quadrants when the inverse launch
    already stored them directly.
    """
    batch = _pick_pow2_batch(
        NT, 32
    )
    B_H = L_full.shape[0] // NT
    stitch_kernel = (
        _stitch_aligned_prezeroed_kernel if prezeroed
        else _stitch_aligned_kernel
    )
    fast_launch(
        stitch_kernel,
        (NT // batch, B_H),
        4,
        1,
    )(L_full, diag, inverse, H, NT, batch, write_top)


__all__ = ["launch_kkt_blocks_dispatch", "launch_stitch_inverse_dispatch"]
