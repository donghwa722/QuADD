"""Exact outgoing-query readout for the compact fixed-bank simulator.

The ancilla is a two-component ket. For a batch with one common input
coefficient, compute its four matrix-unit responses once. Otherwise keep
the expensive right product for the adjoint and recreate just the cheap
two-term superposition in backward. Neither path assumes orthogonal slots.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import sys

import torch
from torch.autograd.function import once_differentiable


def _common_input(columns, coefficient, ancillas, tiled):
    # Input [a,m,j,s,c,u]. Stack the two incoming ancilla basis values
    # alongside s so a single Gram product includes both off-diagonal terms.
    d, width = columns.shape[2], columns.shape[-1]
    if tiled:
        response = _TiledReadout.apply(columns, coefficient, None)
    else:
        op = columns.reshape(2, 2*d, d, d, width).transpose(0, 1).contiguous()
        left = op.reshape(-1, width) @ coefficient[0]
        shape = (2*d, 2*d, d*width)
        response = torch.bmm(left.view(shape), op.view(shape).mH)
    # R[mj,a,s,b,t] contracts with z[a] z[b]* for every supplied ancilla.
    response = response.view(2*d, 2, d, 2, d).permute(1, 3, 0, 2, 4)
    weights = ancillas.unsqueeze(2) * ancillas.conj().unsqueeze(1)
    return (weights.flatten(1) @ response.reshape(4, -1)).view(-1, 2*d, d, d)


def _superpose(columns, ancillas):
    return (ancillas @ columns.reshape(2, -1)).view(len(ancillas), -1, columns.shape[-1])


class _GroupedReadout(torch.autograd.Function):
    """Partial trace of M C M† with a separate coefficient C per group.

    For each output memory slice, the real-loss complex adjoints are
    dC = M† G M and dM = (G M) C† + G† (M C). G is the output adjoint.
    Both terms are needed for a general complex probe. Folding (m,j,c)
    into the row dimension performs the sum for dC in a single product.
    """

    @staticmethod
    def forward(ctx, columns, coefficient, ancillas):
        batch, d, width = len(ancillas), columns.shape[2], columns.shape[-1]
        op = _superpose(columns, ancillas)
        left = torch.bmm(op, coefficient)
        # Saving both op and left costs twice as much as retaining left.
        # Only the adjoints of columns and ancillas require left.
        need_op = ctx.needs_input_grad[0] or ctx.needs_input_grad[2]
        ctx.save_for_backward(columns, coefficient, ancillas, left if need_op else None)
        shape = (batch*2*d, d, d*width)
        return torch.bmm(left.view(shape), op.view(shape).mH).view(batch, 2*d, d, d)

    @staticmethod
    def backward(ctx, grad):
        columns, coefficient, ancillas, left = ctx.saved_tensors
        need_columns, need_coeff, need_ancillas = ctx.needs_input_grad
        batch, d, width = len(ancillas), columns.shape[2], columns.shape[-1]
        shape = (batch*2*d, d, d*width)
        op = _superpose(columns, ancillas)
        probe = grad.reshape(batch*2*d, d, d)
        product = torch.bmm(probe, op.view(shape)).view_as(op)
        d_coeff = torch.bmm(op.mH, product) if need_coeff else None
        if not (need_columns or need_ancillas):
            return None, d_coeff, None

        # The saved intermediate was evaluated under no_grad in forward.
        # Rebuild its graph only if a higher derivative was requested.
        if torch.is_grad_enabled():
            left = torch.bmm(op, coefficient)
        d_op = torch.bmm(product, coefficient.mH).view(shape)
        d_op.baddbmm_(probe.mH, left.view(shape))
        flat = d_op.view(batch, -1)
        d_columns = (ancillas.mH @ flat).view_as(columns) if need_columns else None
        d_ancillas = flat @ columns.reshape(2, -1).mH if need_ancillas else None
        return d_columns, d_coeff, d_ancillas


@lru_cache(maxsize=1)
def _load_readout():
    from .adjoint import _binary_path
    kernel = ctypes.CDLL(str(_binary_path())).qsd_readout
    kernel.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*6
    kernel.restype = ctypes.c_int
    return kernel


def _tiles(columns, coefficient, ancillas, grad=None):
    batch, d, width = len(coefficient), columns.shape[2], columns.shape[-1]
    shared = ancillas is None
    result_shape = (2*d, 2*d, 2*d) if shared else (batch, 2*d, d, d)
    if not (2 <= d <= 16 and 1 <= width <= 256 and 1 <= batch <= 4096
            and columns.shape == (2, 2, d, d, d, width)
            and coefficient.shape == (batch, width, width)
            and (batch == 1 if shared else ancillas.shape == (batch, 2))
            and (grad is None or grad.shape == result_shape)):
        raise ValueError("invalid readout tile dimensions")
    out = columns.new_empty(result_shape) if grad is None else torch.empty_like(columns)
    dc = None if grad is None else torch.empty_like(coefficient)
    buffers = (columns, coefficient, ancillas, grad, out, dc)
    for tensor in buffers:
        if tensor is not None and (tensor.device.type != "cpu" or tensor.dtype != torch.complex128
                                   or not tensor.is_contiguous() or tensor.is_conj() or tensor.is_neg()):
            raise ValueError("expected plain complex128 CPU buffers")
    status = _load_readout()(d, width, batch,
                             *(v.data_ptr() if v is not None else None for v in buffers))
    if status:
        raise RuntimeError(f"CPU readout failed with status {status}")
    return out, dc


class _TiledReadout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, columns, coefficient, ancillas):
        from .adjoint import _plain
        buffers = (_plain(columns), _plain(coefficient), None if ancillas is None else _plain(ancillas))
        ctx.save_for_backward(*buffers)
        return _tiles(*buffers)[0]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        from .adjoint import _plain
        dx, dc = _tiles(*ctx.saved_tensors, _plain(grad))
        return dx, dc, None


def readout_chunk(columns, coefficient, ancillas, *, shared=False, tiled=False):
    """Return [group, 2*d, d, d] in the standard d*m+j outcome order.

    columns has shape [2, 2, d, d, d, width]. Set shared=True only for a
    *single* coefficient tensor [1, width, width] shared by construction,
    such as a fixed maximally mixed initial state. Otherwise supply one
    coefficient per group, including for independently differentiable
    inputs which happen to be equal. Outer checkpointing is unnecessary.
    """
    if columns.ndim != 6 or columns.shape[:2] != (2, 2):
        raise ValueError("expected columns with axes (a, m, j, s, c, u)")
    d, width = columns.shape[2], columns.shape[-1]
    if columns.shape[3:5] != (d, d):
        raise ValueError("expected equal query, system and memory dimensions")
    if ancillas.ndim != 2 or ancillas.shape[1] != 2 or not len(ancillas):
        raise ValueError("expected a nonempty batch of two-component ancilla kets")
    count = 1 if shared else len(ancillas)
    if coefficient.shape != (count, width, width):
        raise ValueError("coefficient batch or width does not match readout mode")
    tiled = tiled and sys.platform == "darwin" and width <= 256 and count <= 4096
    if shared:
        return _common_input(columns, coefficient, ancillas, tiled)
    if tiled and not ancillas.requires_grad:
        return _TiledReadout.apply(columns, coefficient, ancillas)
    return _GroupedReadout.apply(columns, coefficient, ancillas)
