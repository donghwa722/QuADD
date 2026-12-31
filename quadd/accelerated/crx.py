"""Apply the dense denoiser to selected columns, grouping CRX gates by target.

The denoiser orders pairs i < j lexicographically. In layers with i as
control, sorting by increasing target preserves every potentially noncommuting
pair: i -> j still precedes j -> k. In the reversed layers the original order
already groups gates by increasing target. Gates with a common target rotate
about X, so on each control bit string their angles add exactly.
"""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from ..gates import apply_one_qubit


def _apply_crx_groups(columns, edges, angles, qubits):
    # For each target, the native edge order lists its controls from most
    # to least significant. They occupy either the entire prefix or suffix.
    groups = [[] for _ in range(qubits)]
    for (control, target), half_angle in zip(edges, (angles / 2).unbind()):
        groups[target].append((control, half_angle))

    for target, group in enumerate(groups):
        if not group:
            continue
        # Build one rotation per control word, adding the high bits last.
        # Keep zero angles in the graph since their derivatives can be nonzero.
        sums = angles.new_zeros(1)
        for _, half_angle in reversed(group):
            sums = torch.cat((sums, sums + half_angle))
        half = sums[:, None, None] if group[0][0] < target else sums[None, :, None]
        diagonal, off = torch.cos(half), -1j * torch.sin(half)
        left, right = 1 << target, 1 << (qubits - target - 1)
        zero, one = columns.reshape(left, 2, right, columns.shape[1]).unbind(1)
        columns = torch.stack((diagonal * zero + off * one,
                               diagonal * one + off * zero), dim=1).reshape_as(columns)
    return columns


def _apply_layer(circuit, layer, columns, angles, couplings, crx_angles):
    eye = torch.eye(2, dtype=columns.dtype, device=columns.device)
    for wire, triplet in enumerate(angles):
        gate = eye
        for angle, pauli in zip(triplet, circuit.paulis):
            gate = (torch.cos(angle / 2) * eye - 1j * torch.sin(angle / 2) * pauli) @ gate
        columns = apply_one_qubit(columns, gate, wire, circuit.qubits)
    columns = torch.exp(-0.5j * (circuit.zz_signs @ couplings))[:, None] * columns
    return _apply_crx_groups(columns, circuit.crx_edges[layer], crx_angles, circuit.qubits)


def apply_columns(circuit, columns, features=None, *, checkpoint_layers=True):
    """Differentiable replacement for DenseIsometryUnitary.apply_columns."""
    if (columns.ndim != 2 or columns.shape[0] != 1 << circuit.qubits
            or columns.dtype != circuit.paulis.dtype):
        raise ValueError("columns must match the circuit's complex output dimension")
    angles = circuit.angles
    if circuit.feedback is not None:
        if features is None or features.shape != (circuit.feedback.shape[-1],):
            raise ValueError("outcome features required")
        angles = angles + torch.einsum("lqaf,f->lqa", circuit.feedback, features)
    elif features is not None:
        raise ValueError("this circuit has no feedback variables")

    for layer, local in enumerate(angles):
        tensors = (columns, local, circuit.couplings[layer], circuit.crx_angles[layer])
        if checkpoint_layers and torch.is_grad_enabled() and any(x.requires_grad for x in tensors):
            columns = checkpoint(_apply_layer, circuit, layer, *tensors, use_reentrant=False)
        else:
            columns = _apply_layer(circuit, layer, *tensors)
    return columns
