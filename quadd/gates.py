"""Local rotations, pair interactions and the denoiser isometry."""
from __future__ import annotations

from itertools import combinations
import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .states import COMPLEX, REAL, _check_kets, _positive_int


def _paulis(device=None) -> Tensor:
    return torch.tensor(
        [[[0, -1j], [1j, 0]], [[0, 1], [1, 0]], [[1, 0], [0, -1]]],
        dtype=COMPLEX, device=device,
    )  # Y, X, Z: apply in this order.


def _edges(qubits: int) -> tuple[tuple[int, int], ...]:
    if qubits == 1:
        return ()
    return tuple(dict.fromkeys(
        tuple(sorted((i, (i + 1) % qubits))) for i in range(qubits)
    ))


def denoiser_edges(system_qubits: int) -> tuple[tuple[int, int], ...]:
    """A_D--S, neighboring S--S, and corresponding S--C/Q links.

    Seven edges have nonzero initial couplings for two system qubits.
    Register order: A_D,S_0,...,C_0,...,Q_0,... .
    """
    _positive_int(system_qubits, "system_qubits")
    k = system_qubits
    return tuple([(0, 1 + j) for j in range(k)]
                 + [(1 + j, 2 + j) for j in range(k - 1)]
                 + [(1 + j, 1 + k + j) for j in range(k)]
                 + [(1 + j, 1 + 2 * k + j) for j in range(k)])


def _validate_edges(qubits: int, edges) -> tuple[tuple[int, int], ...]:
    result = []
    for edge in edges:
        if len(edge) != 2:
            raise ValueError("each interaction edge must have two qubit indices")
        i, j = edge
        if any(isinstance(q, bool) or not isinstance(q, int) for q in edge):
            raise ValueError("edge indices must be integers")
        if not 0 <= i < qubits or not 0 <= j < qubits or i == j:
            raise ValueError("invalid interaction edge")
        pair = tuple(sorted((i, j)))
        if pair in result:
            raise ValueError("duplicate interaction edge")
        result.append(pair)
    return tuple(result)


def _zz_signs(qubits: int, device=None, *, edges=None) -> Tensor:
    bits = (torch.arange(2**qubits, device=device)[:, None]
            >> torch.arange(qubits - 1, -1, -1, device=device)) & 1
    z = (1 - 2 * bits).to(REAL)
    edges = _edges(qubits) if edges is None else _validate_edges(qubits, edges)
    return (torch.stack([z[:, i] * z[:, j] for i, j in edges], -1)
            if edges else z[:, :0])


def _circuit_unitary(angles: Tensor, couplings: Tensor,
                     paulis: Tensor, zz_signs: Tensor) -> Tensor:
    """Angles (layers,qubits,3); qubit zero is the most significant bit."""
    u = torch.eye(zz_signs.shape[0], dtype=COMPLEX, device=angles.device)
    eye = torch.eye(2, dtype=COMPLEX, device=angles.device)
    for layer_angles, layer_couplings in zip(angles, couplings):
        local = torch.ones((1, 1), dtype=COMPLEX, device=angles.device)
        for three_angles in layer_angles:
            gate = eye
            for theta, pauli in zip(three_angles, paulis):
                rotation = torch.cos(theta / 2) * eye - 1j * torch.sin(theta / 2) * pauli
                gate = rotation @ gate
            local = torch.kron(local.contiguous(), gate.contiguous())
        phase = torch.exp(-0.5j * (zz_signs @ layer_couplings))
        u = (phase[:, None] * local) @ u
    return u


class CircuitUnitary(nn.Module):
    """Trainable unitary with optional shared classical outcome feedback."""

    def __init__(self, qubits: int, layers: int = 1, *, seed: int = 0,
                 feedback_features: int = 0, edges=None):
        super().__init__()
        _positive_int(qubits, "qubits")
        _positive_int(layers, "layers")
        if (isinstance(feedback_features, bool) or not isinstance(feedback_features, int)
                or feedback_features < 0):
            raise ValueError("feedback_features must be a nonnegative integer")
        self.edges = _validate_edges(qubits, _edges(qubits) if edges is None else edges)
        rng = torch.Generator().manual_seed(seed)
        self.angles = nn.Parameter(
            0.2 * torch.randn(layers, qubits, 3, dtype=REAL, generator=rng)
        )
        if self.edges:
            self.couplings = nn.Parameter(
                0.2 * torch.randn(layers, len(self.edges), dtype=REAL, generator=rng)
            )
        else:
            self.register_parameter("couplings", None)
        if feedback_features:
            self.feedback = nn.Parameter(
                0.1 * torch.randn(layers, qubits, 3, feedback_features,
                                  dtype=REAL, generator=rng)
            )
        else:
            self.register_parameter("feedback", None)
        self.register_buffer("paulis", _paulis())
        self.register_buffer("zz_signs", _zz_signs(qubits, edges=self.edges))

    def unitary(self, features: Tensor | None = None) -> Tensor:
        angles = self.angles
        if self.feedback is not None:
            if features is None or features.shape != (self.feedback.shape[-1],):
                raise ValueError("outcome feedback features are required")
            angles = angles + torch.einsum("lqaf,f->lqa", self.feedback, features)
        elif features is not None:
            raise ValueError("this unitary has no outcome feedback")
        couplings = (self.couplings if self.couplings is not None
                     else angles.new_zeros((angles.shape[0], 0)))
        return _circuit_unitary(angles, couplings, self.paulis, self.zz_signs)


class IdentityUnitary(nn.Module):
    """Fixed query representation, with no registered optimization variables."""

    def __init__(self, dimension: int):
        super().__init__()
        self.register_buffer("matrix", torch.eye(dimension, dtype=COMPLEX))

    def unitary(self) -> Tensor:
        return self.matrix


def apply_one_qubit(columns, gate, wire, qubits):
    """Left-apply a two-by-two gate; preserve arbitrary trailing columns."""
    if columns.ndim != 2 or columns.shape[0] != 2**qubits:
        raise ValueError("need an output-basis by input-column matrix")
    if not 0 <= wire < qubits or gate.shape != (2, 2):
        raise ValueError("invalid local gate or wire")
    shaped = columns.reshape(2**wire, 2, 2**(qubits-wire-1), -1)
    return torch.einsum("uv,avbc->aubc", gate, shaped).reshape_as(columns)


class Denoiser(CircuitUnitary):
    """Apply the gated layers directly to columns of the denoising isometry."""

    def __init__(self, qubits, layers=2, **kwargs):
        # Draw the original parameters first, in exactly the original RNG order.
        super().__init__(qubits, layers, **kwargs)
        self.legacy_edges = self.edges
        original_couplings = self.couplings
        self.edges = tuple(combinations(range(qubits), 2))
        couplings = self.angles.new_zeros((layers, len(self.edges)))
        if original_couplings is not None:
            for old_column, edge in enumerate(self.legacy_edges):
                couplings[:, self.edges.index(edge)] = original_couplings.detach()[:, old_column]
        self.couplings = nn.Parameter(couplings)
        self.zz_signs = _zz_signs(qubits, edges=self.edges)
        self.crx_angles = nn.Parameter(self.angles.new_zeros((layers, len(self.edges))))
        # Chronological lexicographic pairs. Reverse control/target direction in
        # alternating layers; each unordered pair is used once per layer.
        self.crx_edges = tuple(
            tuple((i, j) if layer % 2 == 0 else (j, i) for i, j in self.edges)
            for layer in range(layers)
        )
        rows = torch.arange(2**qubits)
        masks, flips = [], []
        for directed in self.crx_edges:
            masks.append(torch.stack([((rows >> (qubits-1-control)) & 1).to(REAL)
                                      for control, target in directed]))
            flips.append(torch.stack([rows ^ (1 << (qubits-1-target))
                                      for control, target in directed]))
        self.register_buffer("crx_control_masks", torch.stack(masks))
        self.register_buffer("crx_target_flips", torch.stack(flips))

    @staticmethod
    def apply_crx(unitary, angle, control_mask, target_flip):
        """Left multiply by |0><0|_c I + |1><1|_c RX(angle)_t.

        Row operations avoid a dense matrix product for every CRX.
        The zero-angle operation stays in autograd: its first derivative matters.
        """
        diagonal = 1 + control_mask * (torch.cos(angle/2)-1)
        off_diagonal = -1j * control_mask * torch.sin(angle/2)
        return (diagonal[:, None] * unitary
                + off_diagonal[:, None] * unitary.index_select(0, target_flip))

    def unitary(self, features=None):
        angles = self.angles
        if self.feedback is not None:
            if features is None or features.shape != (self.feedback.shape[-1],):
                raise ValueError("outcome feedback features are required")
            angles = angles + torch.einsum("lqaf,f->lqa", self.feedback, features)
        elif features is not None:
            raise ValueError("this unitary has no outcome feedback")
        u = torch.eye(2**self.qubits, dtype=COMPLEX, device=angles.device)
        eye = torch.eye(2, dtype=COMPLEX, device=angles.device)
        for layer, layer_angles in enumerate(angles):
            local = torch.ones((1, 1), dtype=COMPLEX, device=angles.device)
            for three_angles in layer_angles:
                gate = eye
                for theta, pauli in zip(three_angles, self.paulis):
                    gate = (torch.cos(theta/2)*eye-1j*torch.sin(theta/2)*pauli) @ gate
                local = torch.kron(local.contiguous(), gate.contiguous())
            phase = torch.exp(-.5j * (self.zz_signs @ self.couplings[layer]))
            u = (phase[:, None] * local) @ u
            for index, angle in enumerate(self.crx_angles[layer]):
                u = self.apply_crx(u, angle, self.crx_control_masks[layer, index],
                                   self.crx_target_flips[layer, index])
        return u

    @property
    def qubits(self):
        return self.angles.shape[1]

    def apply_layer(self, columns, angles, couplings, crx_angles, layer):
        eye = torch.eye(2, dtype=COMPLEX, device=columns.device)
        for wire, triplet in enumerate(angles):
            gate = eye
            for angle, pauli in zip(triplet, self.paulis):
                gate = (torch.cos(angle/2)*eye - 1j*torch.sin(angle/2)*pauli) @ gate
            columns = apply_one_qubit(columns, gate, wire, self.qubits)
        columns = torch.exp(-.5j*(self.zz_signs @ couplings))[:, None] * columns
        for index, angle in enumerate(crx_angles):
            columns = self.apply_crx(columns, angle, self.crx_control_masks[layer, index],
                                     self.crx_target_flips[layer, index])
        return columns

    def apply_columns(self, columns, features=None, *, checkpoint_layers=True):
        if columns.shape[0] != 2**self.qubits or columns.dtype != COMPLEX:
            raise ValueError("columns must match the circuit's complex output dimension")
        angles = self.angles
        if self.feedback is not None:
            if features is None or features.shape != (self.feedback.shape[-1],):
                raise ValueError("outcome features required")
            angles = angles + torch.einsum("lqaf,f->lqa", self.feedback, features)
        elif features is not None:
            raise ValueError("this circuit has no feedback variables")
        for layer in range(len(angles)):
            # Capture the loop index by value: backward recomputation can happen
            # after this loop has finished. No parameter is mutated meanwhile.
            def block(x, a, z, c, current=layer):
                return self.apply_layer(x, a, z, c, current)
            arguments = (columns, angles[layer], self.couplings[layer], self.crx_angles[layer])
            if checkpoint_layers and torch.is_grad_enabled() and any(x.requires_grad for x in arguments):
                columns = checkpoint(block, *arguments, use_reentrant=False)
            else:
                columns = block(*arguments)
        return columns


def denoising_isometry(circuit, request, ancilla_kets, features=None, *, checkpoint_layers=True):
    """Pure, explicit-feature version; safe with deferred autograd recomputation."""
    d = request.numel()
    if request.shape != (d,) or 2*d**3 != 2**circuit.qubits or ancilla_kets.shape[-1] != 2:
        raise ValueError("A_D,S,C,Q dimensions do not match")
    _check_kets(request, "request")
    _check_kets(ancilla_kets, "ancilla_kets")
    eye = torch.eye(2*d*d, dtype=COMPLEX, device=request.device)
    columns = torch.einsum("ij,q->iqj", eye, request).reshape(2*d**3, 2*d*d)
    columns = circuit.apply_columns(columns, features, checkpoint_layers=checkpoint_layers)
    body = columns.reshape(2, d, d, d, 2, d*d)
    contracted = torch.einsum("mscqai,...a->...mcqsi", body, ancilla_kets)
    return contracted.reshape(*ancilla_kets.shape[:-1], 2, d*d, d, d*d)
