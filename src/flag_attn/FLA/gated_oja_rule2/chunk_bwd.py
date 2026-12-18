# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in this gated_oja_rule2 package.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from .chunk_h import chunk_oja_bwd_dhu, chunk_oja_bwd_dvwg_h, chunk_oja_fwd_h
from .chunk_o import chunk_oja_bwd_dA, chunk_oja_bwd_dqk, chunk_oja_bwd_dv_o
from .chunk_kkt import chunk_oja2_kkt_bwd_gk
from .wy_fast import prepare_wy_repr_bwd_oja2, recompute_w_u_fwd_oja2
from .utils import chunk_local_cumsum


@triton.jit(do_not_specialize=['N'])
def _fused_add3_kernel(
    x,
    y,
    z,
    out,
    N,
    BLOCK: tl.constexpr,
):
    o = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    m = o < N
    b_x = tl.load(x + o, mask=m, other=0.0).to(tl.float32)
    b_y = tl.load(y + o, mask=m, other=0.0).to(tl.float32)
    b_z = tl.load(z + o, mask=m, other=0.0).to(tl.float32)
    # (x + y) + z keeps the associativity of the chained .add_() calls it replaces
    tl.store(out + o, (b_x + b_y + b_z).to(out.dtype.element_ty), mask=m)


def _fused_add3(out: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    r"""
    `out = x + y + z` over contiguous tensors of identical shape, in a single pass.

    Three addends go through one read of each input and one write of the output; the chained
    `x.add_(y).add_(z)` needs two full read/write passes for the same result.
    """
    n = out.numel()
    if n == 0:
        return out
    BLOCK = 4096
    _fused_add3_kernel[(triton.cdiv(n, BLOCK),)](x, y, z, out, n, BLOCK=BLOCK, num_warps=8)
    return out


def chunk_oja2_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gv: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    A: torch.Tensor,
    o: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    w, u, vg = recompute_w_u_fwd_oja2(
        k=k,
        v=v,
        b_gate=b,
        c_gate=c,
        A=A,
        gv=gv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )

    h, k_new, _ = chunk_oja_fwd_h(
        v=vg,
        w=w,
        u=u,
        gv=gv,
        initial_state=initial_state,
        output_final_state=False,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )

    dAqk = chunk_oja_bwd_dA(
        v=v,
        gv=gv,
        do=do,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )

    Aqk, dq, dk_new = chunk_oja_bwd_dqk(
        q=q,
        k=k_new,
        h=h,
        gv=gv,
        dA=dAqk,
        do=do,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )

    dh, dh0, dk_new = chunk_oja_bwd_dhu(
        q=q,
        vg=vg,
        w=w,
        gv=gv,
        h0=initial_state,
        dht=dht,
        do=do,
        dk=dk_new,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        states_in_fp32=False,
        chunk_size=chunk_size,
    )

    dv, dw, dgv_last = chunk_oja_bwd_dvwg_h(
        k=k_new,
        v=v,
        gv=gv,
        h=h,
        dh=dh,
        dk=dk_new,
        dgk=None,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )

    dv, dgv1 = chunk_oja_bwd_dv_o(
        v=v,
        gv=gv,
        o=o,
        A=Aqk,
        dv=dv,
        do=do,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )

    dk, dv1, db, dc, dgv2, dAvv = prepare_wy_repr_bwd_oja2(
        k=k,
        v=v,
        b_gate=b,
        c_gate=c,
        A=A,
        dw=dw,
        du=dk_new,
        gv=gv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )

    dv2, dgv3, db2 = chunk_oja2_kkt_bwd_gk(
        k=v,
        g=gv,
        b=b,
        dA=dAvv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )

    dv = _fused_add3(dv, dv, dv1, dv2)
    db = db.add_(db2)
    dgv = dgv_last.add_(chunk_local_cumsum(
        g=_fused_add3(dgv1, dgv1, dgv2, dgv3),
        chunk_size=chunk_size,
        reverse=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    ))
    return dq, dk, dv, db, dc, dgv, dh0
