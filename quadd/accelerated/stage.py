"""One-update common subgraph for fixed-bank attention training.

Only the query-independent circuit factors are shared. Each worker takes
its own query, state groups and ancilla amplitudes through the full instrument.
The temporary graph is owned by the caller and expires before the next step.
"""
from __future__ import annotations

import math
import sys
from typing import NamedTuple

import torch

from .adjoint import _local_matrices, _product, apply_prepared, wire_phases
from .readout import readout_chunk
from ..states import (
    COMPLEX, _check_density, _check_kets, _instrument, index_basis,
)
from .compact import _swap_coefficients


class StageFactors(NamedTuple):
    """Tensors at the boundary between the common circuit and each query."""
    rotation: torch.Tensor
    keys: torch.Tensor
    phase: torch.Tensor
    half: torch.Tensor
    ad_s: torch.Tensor
    values: torch.Tensor
    q_rotation: torch.Tensor
    remaining: torch.Tensor

    def differentiable(self):
        return tuple(x for x in self if x.requires_grad)

    def leaves(self):
        # No clone needed. The shared factors are read-only, and grad() never
        # writes into a leaf's .grad. No worker traverses the shared graph.
        return StageFactors(*(x.detach().requires_grad_(x.requires_grad) for x in self))


def prepare_stage(model, stage, q):
    """Materialize only quantities independent of the supplied query state."""
    n, k = model.system_qubits, model.reference_count
    denoiser = model.denoisers[stage-1]
    # After checking q, the key and value circuits act on the all-zero state.
    keys, values = model.prepare_kv(q, stage)
    rotation = model.query_features[stage-1].unitary()
    phase, half = wire_phases(denoiser)
    bras = index_basis(k, device=values.device).conj() / (2 * math.sqrt(k))
    memories = values.T.unsqueeze(0) * bras[:, None, :]
    a_s, rotated, rq, later = [], [], [], []
    for beta in range(2):
        for ell in range(k):
            local = _local_matrices(denoiser, model.outcome_features(stage, (0, beta, ell)))
            left, memory, query = local[0].split((1+n, n, n))
            a_s.append(_product(left))
            rotated.append(_product(memory) @ memories[ell])
            rq.append(_product(query))
            later.append(local[1:])
    return StageFactors(rotation, keys, phase, half, torch.stack(a_s),
                        torch.stack(rotated), torch.stack(rq), torch.stack(later))


def prepared_instrument(model, parts, q, rho, z, *, fuse_input):
    """Training minibatch only. Keep group order and all 4*d*K outcomes."""
    d, k = model.dimension, model.reference_count
    q = model._query_ket(q)
    rho = torch.as_tensor(rho, device=model.device, dtype=COMPLEX)
    z = torch.as_tensor(z, device=model.device, dtype=COMPLEX)
    if rho.ndim != 3 or len(rho) < 2 or z.shape not in ((2,), (len(rho), 2)):
        raise ValueError("expected two or more input groups and matching ancillas")
    _check_density(rho, d)
    _check_kets(z, "ancilla_kets")
    z = z.expand(len(rho), 2)
    common = not rho.requires_grad and torch.equal(rho, rho[:1].expand_as(rho))
    u = parts.rotation
    coeffs = _swap_coefficients(u @ (rho[:1] if common else rho) @ u.mH, parts.keys)
    # The outgoing Q differs per query even though the gates are common.
    rotated_q = parts.q_rotation @ q
    vq = (parts.values[:, :, None, :] * rotated_q[:, None, :, None]).flatten(1, 2)
    labels, raw = [], []
    packed = model.packed_readout
    for i in range(2*k):
        beta, ell = divmod(i, k)
        columns = apply_prepared(parts.ad_s[i], vq[i], parts.remaining[i],
                                 (parts.phase, parts.half), workers=model.gate_workers,
                                 pack_readout=packed, fuse_input=fuse_input)
        if packed:
            columns = columns.view(2, 2, d, d, d, -1)
        else:
            body = columns.reshape(2, d, d, d, 2, -1)
            columns = torch.einsum("jq,mscqau->amjscu", model.query_readout_basis.conj(),
                                   body).contiguous()
        # The native kernel already tiles by record and streams groups, so
        # splitting eight inputs in Python would duplicate column adjoints.
        tiled = (model.tiled_readout and sys.platform == "darwin" and
                 not z.requires_grad and d*k <= 256 and len(z) <= 4096)
        coeff = coeffs[beta]
        if common or tiled or len(z) <= model.group_chunk:
            raw.append(readout_chunk(columns, coeff, z, shared=common, tiled=tiled))
        else:
            raw.append(torch.cat([readout_chunk(columns, c, a) for c, a in zip(
                coeff.split(model.group_chunk), z.split(model.group_chunk), strict=True)]))
        labels.extend((0, beta, ell, j) for j in range(2*d))
    return _instrument(torch.cat(raw, dim=1), labels)
