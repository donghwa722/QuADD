"""Ensemble matching, two-qubit concurrence and same-state spin probabilities.

The differentiable transport cost retains all LP equalities. The evaluation
solver for pure targets removes one redundant equality and checks the full
primal and dual certificate. Both use balanced, unregularized transport.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
import math

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
import torch
from torch import Tensor

from .states import REAL, StateEnsemble, _density_tensor, _finite, _weights


@dataclass
class TransportResult:
    """LP solution and its envelope-gradient value, without entropy smoothing.

    Plans and potentials are detached. At a tie the solver selects one
    primal and dual pair for the update. Diagnostics report LP feasibility.
    """

    value: Tensor
    plan: Tensor
    row_potential: Tensor
    column_potential: Tensor
    row_residual: float
    column_residual: float
    dual_residual: float
    duality_gap: float
    solver: str


def weighted_transport(cost: Tensor, source_weights: Tensor,
                       target_weights: Tensor) -> TransportResult:
    """Exact, unregularized weighted OT to LP solver precision.

    dL = <Pi*,dC> + <f*,da> + <g*,db>. The target weights in the
    manuscript are fixed, so the third contribution is normally zero.
    """
    cost = torch.as_tensor(cost, dtype=REAL)
    if cost.ndim != 2 or min(cost.shape) < 1:
        raise ValueError("cost must be a nonempty matrix")
    _finite(cost, "transport cost")
    rows, columns = cost.shape
    a = _weights(source_weights, rows, device=cost.device)
    b = _weights(target_weights, columns, device=cost.device)
    c_np = cost.detach().cpu().numpy()
    a_np, b_np = a.detach().cpu().numpy(), b.detach().cpu().numpy()
    if columns == 1:
        plan_np = a_np[:, None].copy()
        f_np, g_np = c_np[:, 0].copy(), np.zeros(1)
        solver = "closed_form_one_target"
    elif rows == 1:
        plan_np = b_np[None, :].copy()
        f_np, g_np = np.zeros(1), c_np[0].copy()
        solver = "closed_form_one_source"
    else:
        # Both families of equality constraints are retained, including zero
        # rows. LP tolerances never act as an intentional branch rejection.
        row_eq = sparse.kron(sparse.eye(rows, format="csr"),
                             sparse.csr_matrix(np.ones((1, columns))), format="csr")
        column_eq = sparse.kron(sparse.csr_matrix(np.ones((1, rows))),
                                sparse.eye(columns, format="csr"), format="csr")
        solution = linprog(
            c_np.reshape(-1), A_eq=sparse.vstack([row_eq, column_eq], format="csr"),
            b_eq=np.concatenate([a_np, b_np]), bounds=(0, None), method="highs-ds",
            options={"primal_feasibility_tolerance": 1e-10,
                     "dual_feasibility_tolerance": 1e-10},
        )
        if not solution.success:
            raise RuntimeError(f"weighted OT solver failed: {solution.message}")
        plan_np = solution.x.reshape(rows, columns)
        f_np = solution.eqlin.marginals[:rows].copy()
        g_np = solution.eqlin.marginals[rows:].copy()
        solver = "scipy_highs_ds"
    # Fix a reproducible dual gauge: g[0]=0.
    shift = float(g_np[0])
    f_np, g_np = f_np + shift, g_np - shift
    row_residual = float(np.max(np.abs(plan_np.sum(1) - a_np)))
    column_residual = float(np.max(np.abs(plan_np.sum(0) - b_np)))
    dual_residual = float(max(0.0, np.max(f_np[:, None] + g_np[None, :] - c_np)))
    duality_gap = float(abs(np.sum(plan_np * c_np) - np.sum(f_np * a_np) - np.sum(g_np * b_np)))
    if (not np.isfinite(plan_np).all() or np.min(plan_np) < 0
            or max(row_residual, column_residual, dual_residual, duality_gap) > 5e-9):
        raise RuntimeError("weighted OT primal/dual solution failed residual checks")
    plan = torch.as_tensor(plan_np.copy(), dtype=REAL, device=cost.device)
    f = torch.as_tensor(f_np.copy(), dtype=REAL, device=cost.device)
    g = torch.as_tensor(g_np.copy(), dtype=REAL, device=cost.device)
    # Zero-valued marginal terms preserve the forward LP value and carry
    # its dual marginal sensitivities. Do not differentiate the LP itself.
    value = ((plan * cost).sum() + (f * (a - a.detach())).sum()
             + (g * (b - b.detach())).sum())
    return TransportResult(value, plan, f, g, row_residual, column_residual,
                           dual_residual, duality_gap, solver)


@torch.no_grad()
def squared_uhlmann_fidelity(rho: Tensor, sigma: Tensor) -> Tensor:
    """Full F=||sqrt(rho)sqrt(sigma)||_1^2, evaluation only.

    Singular values avoid square-root amplification of spurious positive
    eigenvalues of the rank-deficient product sqrt(rho)sigma sqrt(rho).
    No positive input eigenvalue is thresholded away.
    """
    rho = _density_tensor(rho)
    sigma = _density_tensor(sigma, device=rho.device)
    if rho.shape[-2:] != sigma.shape[-2:]:
        raise ValueError("states must have the same Hilbert-space dimension")
    values_rho, vectors_rho = torch.linalg.eigh(rho)
    values_sigma, vectors_sigma = torch.linalg.eigh(sigma)
    root_rho = (vectors_rho * values_rho.clamp_min(0).sqrt().unsqueeze(-2)) @ vectors_rho.mH
    root_sigma = (vectors_sigma * values_sigma.clamp_min(0).sqrt().unsqueeze(-2)) @ vectors_sigma.mH
    return torch.linalg.svdvals(root_rho @ root_sigma).sum(-1).square().clamp(0, 1)


@torch.no_grad()
def pairwise_fidelity(states: Tensor, targets: Tensor) -> Tensor:
    states = _density_tensor(states)
    targets = _density_tensor(targets, device=states.device)
    if states.ndim != 3 or targets.ndim != 3:
        raise ValueError("pairwise inputs must have shape (atoms,d,d)")
    return squared_uhlmann_fidelity(states[:, None], targets[None, :])


@torch.no_grad()
def fidelity_transport(generated: StateEnsemble, target: StateEnsemble) -> TransportResult:
    """Return the transport cost for 1 - F. Matching fidelity is 1 - result.value."""
    return weighted_transport(1 - pairwise_fidelity(generated.states, target.states),
                              generated.weights, target.weights)


def certified_transport(cost, source_weights, target_weights):
    """Finite-certified balanced OT, removing one redundant target equality.

    This is evaluation-only and does not provide a differentiable training
    loss. It keeps zero-mass rows/columns and checks finite primal and dual
    values explicitly, including every diagnostic and complementary slackness.
    """
    def array(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=np.float64)

    c, a, b = array(cost), array(source_weights), array(target_weights)
    if (c.ndim != 2 or min(c.shape, default=0) < 1
            or a.shape != (c.shape[0],) or b.shape != (c.shape[1],)
            or not all(np.isfinite(x).all() for x in (c, a, b))
            or (a < 0).any() or (b < 0).any()
            or abs(float(a.sum()) - 1) > 1e-12
            or abs(float(b.sum()) - 1) > 1e-12):
        raise ValueError("transport requires finite cost and normalized nonnegative masses")
    rows, columns = c.shape
    if columns == 1:
        plan, f, g = a[:, None].copy(), c[:, 0].copy(), np.zeros(1)
        solver = "closed_form_one_target"
    elif rows == 1:
        plan = b[None, :].copy()
        f, g = np.array([c[0, -1]]), c[0] - c[0, -1]
        solver = "closed_form_one_source"
    else:
        row_eq = sparse.kron(sparse.eye(rows, format="csr"),
                             sparse.csr_matrix(np.ones((1, columns))), format="csr")
        column_eq = sparse.kron(sparse.csr_matrix(np.ones((1, rows))),
                                sparse.eye(columns, format="csr"), format="csr")
        solution = linprog(c.reshape(-1),
                           A_eq=sparse.vstack((row_eq, column_eq[:-1]), format="csr"),
                           b_eq=np.concatenate((a, b[:-1])), bounds=(0, None),
                           method="highs-ds",
                           options={"primal_feasibility_tolerance": 1e-10,
                                    "dual_feasibility_tolerance": 1e-10})
        if not solution.success:
            raise RuntimeError("certified evaluation OT failed: " + solution.message)
        plan = solution.x.reshape(rows, columns)
        f = solution.eqlin.marginals[:rows].copy()
        g = np.concatenate((solution.eqlin.marginals[rows:], [0.]))
        solver = "scipy_highs_ds_drop_last_target_equality"
    if not all(np.isfinite(x).all() for x in (plan, f, g)):
        raise RuntimeError("nonfinite OT plan or dual potentials")
    slack = c - f[:, None] - g[None, :]
    primal = float(np.sum(plan * c))
    dual = float(np.sum(f * a) + np.sum(g * b))
    diagnostics = {
        "row_residual": float(np.max(np.abs(plan.sum(1) - a))),
        "column_residual": float(np.max(np.abs(plan.sum(0) - b))),
        "dual_residual": float(max(0., -np.min(slack))),
        "duality_gap": abs(primal - dual),
        "complementarity_residual": float(np.max(np.abs(plan * slack))),
        "minimum_plan_entry": float(np.min(plan)),
    }
    if (not all(math.isfinite(x) for x in (primal, dual, *diagnostics.values()))
            or diagnostics["minimum_plan_entry"] < -5e-9
            or max(value for key, value in diagnostics.items()
                   if key != "minimum_plan_entry") > 5e-9):
        raise RuntimeError("OT solution failed finite primal/dual certificate checks")
    return {"value": primal, "dual_value": dual, "solver": solver,
            "finite_certificates": True, **diagnostics}


def _two_qubit_density(value):
    original = torch.as_tensor(value)
    precision = (torch.finfo(original.real.dtype).eps
                 if original.is_floating_point() or original.is_complex() else 0.)
    tolerance = max(1e-10, 64 * precision)
    rho = original.to(dtype=torch.complex128)
    if (rho.ndim < 2 or rho.shape[-2:] != (4, 4) or rho.numel() == 0
            or not bool(torch.isfinite(rho).all())):
        raise ValueError("need finite two-qubit density matrices")
    if not torch.allclose(rho, rho.mH, atol=tolerance, rtol=0):
        raise ValueError("states must be Hermitian")
    rho = (rho + rho.mH) / 2
    trace = rho.diagonal(dim1=-2, dim2=-1).sum(-1)
    if not torch.allclose(trace, torch.ones_like(trace), atol=tolerance, rtol=0):
        raise ValueError("states must have unit trace")
    if bool((torch.linalg.eigvalsh(rho) < -tolerance).any()):
        raise ValueError("states must be positive semidefinite")
    return rho


def concurrence(states):
    """Wootters concurrence of arbitrary mixed two-qubit states.

    Leading batch dimensions are preserved. One (4,4) input gives a scalar.
    SVD of sqrt(rho) (Y tensor Y) sqrt(rho)* gives the eigenvalues of
    sqrt(sqrt(rho) rho_tilde sqrt(rho)) without taking a square root of tiny
    spurious eigenvalues of a second matrix.
    """
    rho = _two_qubit_density(states)
    with torch.no_grad():
        values, vectors = torch.linalg.eigh(rho)
        root = (vectors * values.clamp_min(0).sqrt().unsqueeze(-2)) @ vectors.mH
        y = rho.new_tensor([[0, -1j], [1j, 0]])
        spin = torch.kron(y, y)
        lambdas = torch.linalg.svdvals(root @ spin @ root.conj())
        return (lambdas[..., 0] - lambdas[..., 1:].sum(-1)).clamp(0, 1)


def _require_pure(target: StateEnsemble) -> None:
    if not torch.allclose(target.states.abs().square().sum((-2, -1)),
                          torch.ones_like(target.weights), atol=1e-9, rtol=0):
        raise ValueError("expected a pure-state target ensemble")


@torch.no_grad()
def matching_fidelity(generated: StateEnsemble, target: StateEnsemble) -> float:
    """Maximize the mean squared fidelity to pure collision or thermal targets."""
    _require_pure(target)
    if generated.states.shape[-1] != target.states.shape[-1]:
        raise ValueError("ensembles must have the same Hilbert-space dimension")
    overlaps = torch.einsum("nij,kji->nk", generated.states, target.states).real.clamp(0, 1)
    return 1 - certified_transport(1 - overlaps, generated.weights, target.weights)["value"]


@torch.no_grad()
def common_fidelity_ceiling(left: StateEnsemble, right: StateEnsemble) -> float:
    """Optimal input-independent score for two equiprobable pure-state laws."""
    _require_pure(left)
    _require_pure(right)
    if left.states.shape[-1] != right.states.shape[-1]:
        raise ValueError("ensembles must have the same Hilbert-space dimension")
    # For projectors ||P_i P_j||_HS is the root fidelity. This expression
    # avoids amplifying cancellation at near-orthogonal four-qubit targets.
    if left.states.shape[-1] == 16:
        a = left.states.detach().cpu().resolve_conj().numpy()
        b = right.states.detach().cpu().resolve_conj().numpy()
        products = np.einsum("...ij,...jk->...ik", a[:, None], b[None, :], optimize=False)
        root = np.clip(np.linalg.norm(products, axis=(-2, -1)), 0, 1)
    else:
        overlap = torch.einsum("nij,kji->nk", left.states, right.states).real
        root = overlap.clamp(0, 1).sqrt()
    value = certified_transport(1 - root, left.weights, right.weights)["value"]
    return (1 + (1 - value)) / 2


@torch.no_grad()
def agreement_probabilities(ensemble: StateEnsemble) -> dict[str, dict[str, float]]:
    """Return agreement probabilities for each Table 1 pair, qubit 1 first.

    Two copies of one sampled state share the same conditional expectations.
    Independent draws instead give the product of the marginal means.
    """
    pairs = {4: ("XX_XZ",), 16: ("XXII_XZII", "ZXZZ_ZZZZ")}
    dim = ensemble.states.shape[-1]
    if dim not in pairs:
        raise ValueError("agreement probabilities require two or four qubits")
    states = ensemble.states.detach().cpu().resolve_conj().numpy()
    weights = ensemble.weights.detach().cpu().numpy()
    pauli = {"I": np.eye(2), "X": np.array([[0., 1.], [1., 0.]]), "Z": np.diag([1., -1.])}
    operators = [reduce(np.kron, (pauli[p] for p in word))
                 for pair in pairs[dim] for word in pair.split("_")]
    values = np.einsum("nij,kji->nk", states, np.asarray(operators))
    if np.max(np.abs(values.imag)) > 1e-9 or np.max(np.abs(values)) > 1 + 1e-9:
        raise ValueError("invalid Pauli expectation")
    ab = values.real.reshape(len(states), len(pairs[dim]), 2)
    rows = np.concatenate((ab, ab.prod(2, keepdims=True)), axis=2)
    moments = np.einsum("i,ijk->jk", weights, rows)
    return {key: {"mu": float(mu), "agreement_same": float((1 + mu) / 2),
                  "agreement_independent": float((1 + a * b) / 2)}
            for key, (a, b, mu) in zip(pairs[dim], moments)}
