"""Grouped Gaussian MMD and nearest-support loss for the compact simulator.

Use both real and imaginary coordinates. The gradients therefore apply to all
complex entries independently, including perturbations off the Hermitian set.
"""
from __future__ import annotations

import math

import torch

from ..losses import finite_loss as _reference_loss, squared_hs, target_geometry
from ..losses import density_features


def _distances(x, y, xx, yy):
    return torch.addmm(xx[:, None] + yy[None, :], x, y.T, alpha=-2).clamp_min(0)


def _nearest_hs(states, targets, distances, xx, yy):
    """Reuse the cross-kernel distances to short-list nearest targets.

    Cancellation in the norm identity can change the nearest target or hide
    a tie. Keep every candidate whose roundoff interval overlaps the smallest
    upper bound and evaluate it using the original complex differences. The
    mask is discrete. All selected distances and the tie-aware amin retain
    their autograd graphs.
    """
    with torch.no_grad():
        # For m real coordinates a dot product error is O(m eps ||x|| ||y||).
        # 2||x|| ||y|| <= ||x||² + ||y||² also bounds the cross term.
        m = 2 * states.shape[-1] ** 2
        factor = 16 * m * torch.finfo(distances.dtype).eps
        error = factor * (xx[:, None] + yy[None, :])
        upper = (distances + error).amin(1, keepdim=True)
        row, col = torch.where(distances - error <= upper)
    if len(row) == len(states):
        # One target per row in row-major order.
        delta = states - targets.index_select(0, col)
        return delta.abs().square().sum((-2, -1))
    if len(row) > 2 * len(states):
        # Many ties. Broadcasting is cheaper than gathering both operands.
        return squared_hs(states, targets).amin(-1)
    delta = states.index_select(0, row) - targets.index_select(0, col)
    selected = delta.abs().square().sum((-2, -1))
    direct = distances.new_full(distances.shape, math.inf)
    direct[row, col] = selected
    return direct.amin(-1)


def finite_loss(states, probabilities, target, *, alpha=.1, geometry=None):
    """Same loss terms and group normalization as quadd.losses.finite_loss."""
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("nonnegative finite alpha required")
    # The contractions use matrix-vector products with matching dtypes.
    # Preserve the reference implementation's promotion rules for other inputs.
    if (states.dtype != torch.complex128 or probabilities.dtype != torch.float64
            or target.states.dtype != torch.complex128 or target.weights.dtype != torch.float64):
        return _reference_loss(states, probabilities, target, alpha=alpha, geometry=geometry)
    if (states.ndim != 4 or probabilities.ndim != 2 or len(states) < 2
            or states.shape[:2] != probabilities.shape or states.shape[-1] != states.shape[-2]
            or states.shape[-2:] != target.states.shape[-2:]):
        raise ValueError("need at least two groups of branch density matrices")
    p = probabilities.detach()
    if (not torch.isfinite(states.detach()).all() or not torch.isfinite(p).all()
            or (p < 0).any() or (p.sum(1) - 1).abs().max() > 1e-9):
        raise ValueError("finite states and nonnegative normalized Born probabilities required")
    geometry = target_geometry(target) if geometry is None else geometry
    width = geometry["bandwidth_squared"]
    if not math.isfinite(width) or width <= 0:
        raise ValueError("positive finite squared bandwidth required")

    batch, branches = p.shape
    active = p > 0
    if bool(active.all()):
        atoms, weights = states.flatten(0, 1), probabilities.flatten()
        sizes = [branches] * batch
    else:
        atoms, weights = states[active], probabilities[active]
        sizes = active.sum(1).tolist()
    x, y = density_features(atoms), density_features(target.states)
    xx, yy = x.square().sum(-1), y.square().sum(-1)

    def kernel(distance):
        return torch.exp(-distance / (2 * width))

    # Compare each group only with its predecessors. Symmetry supplies the
    # other orientation. No same-group kernel or dense exclusion mask is built.
    qq = weights.new_zeros(())
    start = sizes[0]
    for size in sizes[1:]:
        end = start + size
        block = _distances(x[start:end], x[:start], xx[start:end], xx[:start])
        qq = qq + weights[start:end] @ (kernel(block) @ weights[:start])
        start = end
    qq = 2 * qq / (batch * (batch - 1))
    cross = _distances(x, y, xx, yy)
    qt = weights @ (kernel(cross) @ target.weights) / batch
    tt = target.weights @ (kernel(_distances(y, y, yy, yy)) @ target.weights)
    mmd = qq - 2 * qt + tt
    # Restrict both the distance shortlist and its dense tie fallback.
    supported = target.weights.detach() > 0
    if bool(supported.all()):
        nearest = _nearest_hs(atoms, target.states, cross, xx, yy)
    else:
        nearest = _nearest_hs(atoms, target.states[supported], cross[:, supported], xx, yy[supported])
    support = (weights * nearest).sum() / batch / geometry["separation_squared"]
    return {"value": mmd + alpha * support, "mmd_squared": mmd,
            "support_normalized_squared_hs": support, "generated_generated": qq,
            "generated_target": qt, "target_target": tt}
