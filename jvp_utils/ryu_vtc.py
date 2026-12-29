"""Differentiate the primary outputs of the multihead attention kernel."""

import triton
import vtc

from .ryu_triton import _flash_attention_jvp_multihead_kernel as _forward

_kernel = triton.autotune(configs=_forward.configs, key=_forward.keys)(
    vtc.fwddiff(_forward.fn, fast_math=True)
)


def attention(q, k, v, dq, dk, dv, y, dy, m, mu, li, scale):
    """Write Y, dY, logsumexp M, its direction MU, and the primal divisor LI.

    Use the same strides for each primal and its direction. A null T_Q
    specializes away the analytical tangent operations before AD.
    """
    b, h, length, width = q.shape

    def grid(meta):
        return b * h, triton.cdiv(length, meta["BLOCK_M"])

    return _kernel[grid](
        vtc.Duplicated(q, dq), vtc.Duplicated(k, dk), vtc.Duplicated(v, dv),
        None, None, None, vtc.Duplicated(y, dy), None, vtc.Duplicated(m, mu), None,
        vtc.Const(li), *q.stride(), *k.stride(), *v.stride(), *dq.stride(),
        *dk.stride(), *dv.stride(), *y.stride(), *dy.stride(),
        b, h, length, k.shape[2], m.shape[2], width, triton.next_power_of_2(width), scale,
    )
