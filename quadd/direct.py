"""Section 3.4. One-copy, four-outcome instrument for two-qubit collisions.

The fit uses clean ensembles with exact Born weights, without detector labels.
The benchmark compares sampled states, so use sample() with the first stream
of the paired outcome uniforms when comparing Direct with QuADD.
"""
from __future__ import annotations

from collections.abc import Sequence
import math

import torch
from torch import Tensor

from .losses import _nearest_support, target_geometry
from .states import COMPLEX, REAL, StateEnsemble, _check_kets, _positive_int


def _isometry(raw):
    """Fix the QR column phases so that the triangular diagonal is positive."""
    basis, triangular = torch.linalg.qr(raw)
    diagonal = triangular.diagonal(dim1=-2, dim2=-1)
    magnitude = diagonal.abs()
    if bool((magnitude.detach() < 1e-10).any()):
        raise ValueError("isometry parameters lost column rank")
    return basis * (diagonal / magnitude).unsqueeze(-2)


def _initial(seed):
    """Start from two local isometries, then train all 128 real parameters."""
    rng = torch.Generator().manual_seed(seed)
    shape = (2, 4, 2)
    local = torch.complex(torch.randn(shape, generator=rng, dtype=REAL),
                          torch.randn(shape, generator=rng, dtype=REAL))
    first, second = _isometry(local).reshape(2, 2, 2, 2)
    return torch.einsum("asi,btj->abstij", first, second).reshape(16, 4)


def _branches(operators, queries):
    kets = torch.einsum("bsi,qi->qbs", operators.reshape(4, 4, 4), queries)
    weights = kets.abs().square().sum(dim=-1)
    mass = weights[..., None, None]
    numerator = kets[..., :, None] * kets.conj()[..., None, :]
    # A zero-mass branch has no conditional state and contributes no weight.
    neutral = torch.eye(4, dtype=COMPLEX, device=kets.device) / 4
    states = torch.where(mass > 0, numerator / torch.where(mass > 0, mass, 1), neutral)
    return states, weights


def _distances(left, right):
    return (left[:, :, None] - right[:, None, :]).abs().square().sum((-1, -2))


def fit(queries: Tensor | Sequence[Tensor], targets: Sequence[StateEnsemble], *,
        updates=800, learning_rate=.015, alpha=.1, seed=0):
    """Return the stacked 16 × 4 Kraus matrix and loss history on CPU.

    Supply the 16 training kets and their clean target ensembles in matching
    order. Each Adam update uses every query and all four output branches.
    Gaussian MMD therefore includes every pair of output atoms.
    """
    _positive_int(updates, "updates")
    if not (math.isfinite(learning_rate) and learning_rate > 0 and math.isfinite(alpha) and alpha >= 0):
        raise ValueError("expected a positive learning rate and a nonnegative support weight")
    if not len(targets) or len(queries) != len(targets):
        raise ValueError("each input needs a corresponding target ensemble")
    queries = torch.stack([torch.as_tensor(q, dtype=COMPLEX, device="cpu").detach() for q in queries])
    if queries.shape != (len(targets), 4) or any(t.states.shape != (4, 4, 4) for t in targets):
        raise ValueError("expected two-qubit kets with four target states per ket")
    _check_kets(queries, "queries")
    states = torch.stack([t.states.detach().cpu() for t in targets])
    weights = torch.stack([t.weights.detach().cpu() for t in targets])
    separation = torch.tensor([target_geometry(t)["separation_squared"] for t in targets], dtype=REAL)
    scale = math.log(2) / separation[:, None, None]
    kernel = (-_distances(states, states) * math.log(2) / separation[:, None, None]).exp()
    target_mean = torch.einsum("qij,qi,qj->q", kernel, weights, weights)

    raw = torch.nn.Parameter(_initial(seed))
    optimizer = torch.optim.Adam([raw], lr=learning_rate)
    history = []
    for update in range(updates + 1):
        operators = _isometry(raw)
        generated, masses = _branches(operators, queries)
        within = _distances(generated, generated)
        cross = _distances(generated, states)
        qq = torch.einsum("qij,qi,qj->q", (-within * scale).exp(), masses, masses)
        qt = torch.einsum("qij,qi,qj->q", (-cross * scale).exp(), masses, weights)
        mmd = (qq - 2 * qt + target_mean).mean()
        nearest = _nearest_support(cross, weights)
        support = ((masses * nearest).sum(dim=-1) / separation).mean()
        loss = mmd + alpha * support
        if not bool(torch.isfinite(loss)):
            raise ValueError(f"nonfinite Direct loss at update {update}")
        if update % 100 == 0 or update == updates:
            history.append(dict(update=update, mmd_squared=float(mmd.detach()),
                                normalized_support=float(support.detach()), value=float(loss.detach())))
        if update == updates:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not bool(torch.isfinite(raw.grad).all()):
            raise ValueError(f"nonfinite Direct gradient at update {update}")
        optimizer.step()
    return operators.detach(), history


def _inputs(operators, query):
    operators = torch.as_tensor(operators, dtype=COMPLEX)
    query = torch.as_tensor(query, dtype=COMPLEX, device=operators.device)
    if operators.shape != (16, 4) or query.shape != (4,):
        raise ValueError("expected a stacked 16 × 4 isometry and a two-qubit ket")
    identity = torch.eye(4, dtype=COMPLEX, device=operators.device)
    if not torch.allclose(operators.mH @ operators, identity, atol=1e-12, rtol=0):
        raise ValueError("the four Kraus operators must satisfy completeness")
    _check_kets(query, "query")
    return operators, query


def output_law(operators: Tensor, query: Tensor) -> StateEnsemble:
    """Return all four conditional states and their exact Born weights."""
    operators, query = _inputs(operators, query)
    states, weights = _branches(operators, query.unsqueeze(0))
    return StateEnsemble(states[0], weights[0])


@torch.no_grad()
def sample(operators: Tensor, query: Tensor, uniforms: Tensor) -> Tensor:
    """Draw one state per supplied uniform. The paper uses 512 per query."""
    operators, query = _inputs(operators, query)
    u = torch.as_tensor(uniforms, dtype=REAL, device=query.device)
    if u.ndim != 1 or not len(u) or not bool(((u >= 0) & (u < 1)).all()):
        raise ValueError("expected a vector of outcome uniforms in [0, 1)")
    amplitudes = (operators @ query).reshape(4, 4)
    p = amplitudes.abs().square().sum(1)
    cdf = p.cumsum(0)
    # Roundoff can put the computed total just below one.
    u = torch.minimum(u, torch.nextafter(cdf[-1], cdf.new_zeros(())))
    ids = torch.searchsorted(cdf, u, right=True)
    kets = amplitudes[ids] / p[ids].sqrt()[:, None]
    return kets[:, :, None] * kets[:, None, :].conj()
