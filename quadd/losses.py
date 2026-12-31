"""Born-weighted ensemble losses and the concurrence surrogate in Appendix D."""
from __future__ import annotations

import math

import torch

from .metrics import concurrence, fidelity_transport, weighted_transport
from .states import REAL, StateEnsemble

BACKWARD_DEPOLARIZATION = 1e-6


def density_features(states):
    """Real coordinates with exactly the complex Hilbert--Schmidt norm."""
    return torch.cat((states.real.flatten(-2), states.imag.flatten(-2)), dim=-1)


def gaussian_kernel(left, right, bandwidth_squared):
    if not math.isfinite(bandwidth_squared) or bandwidth_squared <= 0:
        raise ValueError('positive finite squared bandwidth required')
    a, b = density_features(left), density_features(right)
    squared = (a.square().sum(-1)[:, None]+b.square().sum(-1)[None, :]-2*(a @ b.T)).clamp_min(0)
    return torch.exp(-squared/(2*bandwidth_squared))


def grouped_mmd(states, probabilities, target, bandwidth_squared, *, row_chunk=None):
    """Unbiased grouped U-statistic; may be negative on a finite batch.

    Exclude every pair from the same input/latent group, including distinct
    branches. Different groups are independent draws before fixing the pool.
    Gradients through both conditional states and Born weights are retained.
    row_chunk limits kernel memory for no-grad full-pool diagnostics.
    """
    if (states.ndim != 4 or probabilities.ndim != 2
            or states.shape[:2] != probabilities.shape or states.shape[-1] != states.shape[-2]
            or states.shape[-2:] != target.states.shape[-2:] or len(states) < 2):
        raise ValueError('need at least two groups of branch density matrices')
    detached = probabilities.detach()
    if (not torch.isfinite(states.detach()).all() or not torch.isfinite(detached).all()
            or (detached < 0).any() or (detached.sum(1)-1).abs().max() > 1e-9):
        raise ValueError('finite states and nonnegative normalized Born probabilities required')
    batch, branches = probabilities.shape
    positive = detached.reshape(-1) > 0
    atoms = states.reshape(-1, *states.shape[-2:])[positive]
    mass = probabilities.reshape(-1)[positive]
    groups = torch.arange(batch, device=mass.device).repeat_interleave(branches)[positive]
    count = len(atoms)
    if row_chunk is None:
        row_chunk = count
    if not isinstance(row_chunk, int) or isinstance(row_chunk, bool) or row_chunk < 1:
        raise ValueError('row_chunk must be a positive integer')
    qq = mass.new_zeros(())
    qt = mass.new_zeros(())
    for start in range(0, count, row_chunk):
        end = min(start+row_chunk, count)
        kernel = gaussian_kernel(atoms[start:end], atoms, bandwidth_squared)
        independent = groups[start:end, None] != groups[None, :]
        qq = qq+(kernel*independent*mass[start:end, None]*mass[None, :]).sum()
        cross = gaussian_kernel(atoms[start:end], target.states, bandwidth_squared)
        qt = qt+(cross*mass[start:end, None]*target.weights[None, :]).sum()
    qq = qq/(batch*(batch-1))
    qt = qt/batch
    tt = (gaussian_kernel(target.states, target.states, bandwidth_squared)
          *target.weights[:, None]*target.weights[None, :]).sum()
    return {'value': qq-2*qt+tt, 'generated_generated': qq,
            'generated_target': qt, 'target_target': tt}


def squared_hs(left, right):
    difference = left.unsqueeze(-3)-right
    return difference.abs().square().sum((-2, -1))


def _nearest_support(distances, target_weights):
    """Minimum over positive-mass targets, independently for each query."""
    active = target_weights.detach() > 0
    if not bool(active.all()):
        distances = distances.masked_fill(~active.unsqueeze(-2), math.inf)
    return distances.amin(-1)


def target_geometry(target):
    """Median positive squared distance between positive-mass target atoms."""
    active = target.weights.detach() > 0
    states = target.states if bool(active.all()) else target.states[active]
    distances = squared_hs(states, states)
    pairs = distances[torch.triu(torch.ones_like(distances, dtype=torch.bool), diagonal=1)]
    positive = pairs[pairs > 0].sort().values
    if not len(positive) or not bool(torch.isfinite(positive).all()):
        raise ValueError("need at least two distinct finite target atoms with positive weight")
    n = len(positive)
    scale = float((positive[(n-1)//2]+positive[n//2])/2)
    return {"separation_squared": scale, "bandwidth_squared": scale/(2*math.log(2))}


def finite_loss(states, probabilities, target, *, alpha=.1, geometry=None):
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("nonnegative finite alpha required")
    geometry = target_geometry(target) if geometry is None else geometry
    terms = grouped_mmd(states, probabilities, target, geometry["bandwidth_squared"])
    positive = probabilities.detach() > 0
    nearest = _nearest_support(squared_hs(states[positive], target.states), target.weights)
    support = (probabilities[positive]*nearest).sum()/len(states)/geometry["separation_squared"]
    return {"value": terms["value"]+alpha*support, "mmd_squared": terms["value"],
            "support_normalized_squared_hs": support,
            **{k: v for k, v in terms.items() if k != "value"}}


@torch.no_grad()
def law_metrics(generated, target, *, geometry=None, transport=False, empirical=False):
    """Empirical law uses an unbiased U statistic; finite baseline uses exact MMD."""
    geometry = target_geometry(target) if geometry is None else geometry
    states, mass = generated.states, generated.weights
    sigma = geometry["bandwidth_squared"]
    kernel = gaussian_kernel(states, states, sigma)
    qq = (kernel*mass[:, None]*mass[None, :]).sum()
    if empirical:
        if len(states) < 2 or not torch.allclose(mass, torch.full_like(mass, 1/len(states))):
            raise ValueError("empirical U statistic needs at least two equally weighted samples")
        qq = (kernel.sum()-kernel.diagonal().sum())/(len(states)*(len(states)-1))
    qt = (gaussian_kernel(states, target.states, sigma)*mass[:, None]*target.weights[None, :]).sum()
    tt = (gaussian_kernel(target.states, target.states, sigma)*target.weights[:, None]*target.weights[None, :]).sum()
    cost = squared_hs(states, target.states)
    nearest = _nearest_support(cost, target.weights)
    metrics = {"mmd_squared": float(qq-2*qt+tt),
               "nearest_hs": float((mass*nearest.sqrt()).sum()),
               "support_normalized_squared_hs": float((mass*nearest).sum()/geometry["separation_squared"]),
               "purity": float((mass*states.abs().square().sum((-2, -1))).sum())}
    if transport:
        hs = weighted_transport(cost, mass, target.weights)
        fidelity = fidelity_transport(generated, target)
        metrics.update(hs_squared_transport=float(hs.value), matching_fidelity=1-float(fidelity.value),
                       transport_primal_residual=max(hs.row_residual, hs.column_residual,
                                                     fidelity.row_residual, fidelity.column_residual))
    return metrics


def empirical_metrics(states, target, **kwargs):
    mass = torch.full((len(states),), 1/len(states), dtype=REAL, device=states.device)
    return law_metrics(StateEnsemble(states, mass), target, empirical=True, **kwargs)


def _concurrence_with_surrogate_gradient(states):
    exact = concurrence(states.detach())
    rho = states.to(dtype=torch.complex128)
    rho = (rho + rho.mH) / 2
    identity = torch.eye(4, dtype=rho.dtype, device=rho.device)
    factor = torch.linalg.cholesky((1 - BACKWARD_DEPOLARIZATION) * rho
                                   + BACKWARD_DEPOLARIZATION * identity / 4)
    y = rho.new_tensor([[0, -1j], [1j, 0]])
    spin_flip = torch.kron(y, y)
    # L = sqrt(rho) U, so the two spin-flip matrices have the same singular values.
    singular_values = torch.linalg.svdvals(factor.mH @ spin_flip @ factor.conj())
    signed = singular_values[:, 0] - singular_values[:, 1:].sum(-1)
    # Exact forward value. The signed backward score also supplies a direction
    # when a generated C=0 atom is transported to a target with C>0.
    return exact + (signed - signed.detach())


def _wasserstein_1d(values, masses, target_values, target_masses):
    target_order = target_values.argsort(stable=True)
    target_values = target_values.detach()[target_order]
    target_masses = target_masses.detach()[target_order]
    source_order = values.detach().argsort(stable=True)
    values = values[source_order]
    masses = masses[source_order]

    # CDF integration gives the exact value and gradients to Born masses,
    # including at ties in the cumulative masses of the two laws.
    coordinates, order = torch.cat((values.detach(), target_values)).sort(stable=True)
    increments = torch.cat((masses, -target_masses))[order]
    imbalance = increments.cumsum(dim=0)[:-1]
    mass_loss = (coordinates.diff() * imbalance.abs()).sum()

    # For location gradients, use the monotone coupling. Identical source
    # locations share their target mass proportionally to their Born masses.
    source_values, groups = torch.unique_consecutive(values.detach(), return_inverse=True)
    detached_masses = masses.detach()
    group_masses = torch.zeros_like(source_values).scatter_add(0, groups, detached_masses)
    source_end = group_masses.cumsum(dim=0)[:, None]
    target_end = target_masses.cumsum(dim=0)[None, :]
    source_start = source_end - group_masses[:, None]
    target_start = target_end - target_masses[None, :]
    coupling = (torch.minimum(source_end, target_end)
                - torch.maximum(source_start, target_start)).clamp_min(0)
    row_fraction = detached_masses / group_masses[groups]
    location_cost = (values[:, None] - target_values[None, :]).abs()
    location_loss = (coupling[groups] * row_fraction[:, None] * location_cost).sum()
    return mass_loss + (location_loss - location_loss.detach())


def _wasserstein_with_zero_boundary(values, masses, target_values, target_masses):
    zeros = values.detach() == 0
    if not bool(zeros.any()):
        return _wasserstein_1d(values, masses, target_values, target_masses)

    # Reuse the exact W1, the Born-mass gradient, and the positive-C location
    # gradient. Only the location gradient of the tied zero group is replaced.
    locations = torch.where(zeros, values.detach(), values)
    loss = _wasserstein_1d(locations, masses, target_values, target_masses)
    zero_weights = masses.detach()[zeros]
    source_zero_mass = zero_weights.sum()
    target_zero_mass = target_masses.detach()[target_values.detach() == 0].sum()
    transported_to_zero = torch.minimum(source_zero_mass, target_zero_mass)

    # An equal upward shift of the tied group costs +1 per unit assigned to
    # zero and -1 per unit assigned to positive concurrence. At the lower
    # bound, take only the slope that would make an upward step decrease W1.
    right_slope = (2 * transported_to_zero - source_zero_mass).clamp_max(0)
    zero_values = values[zeros]
    mean_change = ((zero_values - zero_values.detach()) * (zero_weights / source_zero_mass)).sum()
    return loss + right_slope * mean_change


def concurrence_augmented_loss(states, probabilities, target, target_concurrences, *, geometry, weight):
    """Keep the state loss and add W1 with the corrected boundary gradient."""
    terms = finite_loss(states, probabilities, target, alpha=.1, geometry=geometry)
    active = probabilities.detach() > 0
    concurrence_loss = _wasserstein_with_zero_boundary(
        _concurrence_with_surrogate_gradient(states[active]),
        probabilities[active] / len(states),
        target_concurrences,
        target.weights,
    )
    return {**terms, "value": terms["value"] + weight * concurrence_loss,
            "concurrence_wasserstein": concurrence_loss}
