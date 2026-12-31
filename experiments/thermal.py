"""Section 4.1. Two-spin Ising spectral ensembles and thermodynamic observables."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from . import common
from quadd.losses import empirical_metrics, target_geometry
from quadd.metrics import squared_uhlmann_fidelity
from quadd.states import (
    COMPLEX, REAL, DepolarizingSchedule, StateEnsemble, pure_density,
)


G_DOMAIN = (0.3, 1.5)
BETA_DOMAIN = (0.15, 0.6)
TRAIN_NORMALIZED_COORDINATES = (0.0, 1 / 3, 2 / 3, 1.0)
TEST_NORMALIZED_COORDINATES = (0.15, 0.35, 0.55, 0.75, 0.95)
COORDINATE_DECIMALS = 6


def _finite_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite real scalar") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real scalar")
    return result


def _positive_g(g) -> float:
    value = _finite_float(g, "g")
    if value <= 0 or not math.isfinite(2 * value):
        raise ValueError("g must be positive with a finite energy scale")
    return value


def _nonnegative_beta(beta) -> float:
    value = _finite_float(beta, "beta")
    if value < 0:
        raise ValueError("beta must be nonnegative")
    return value


def _in_domain(value, domain, name):
    value = _finite_float(value, name)
    lower, upper = domain
    if not lower - 1e-12 <= value <= upper + 1e-12:
        raise ValueError(f"{name} must lie in [{lower}, {upper}]")
    return min(upper, max(lower, value))


@dataclass(frozen=True, order=True)
class ThermalQuery:
    """A physical setting on the grid or in the additional uniform sample."""

    g: float
    beta: float
    sample_index: int | None = None

    def __post_init__(self):
        _in_domain(self.g, G_DOMAIN, "g")
        _in_domain(self.beta, BETA_DOMAIN, "beta")

    @property
    def query_id(self) -> str:
        if self.sample_index is not None:
            return f"thermal_{self.sample_index:03d}"
        return f"q_g{self.g:.6f}_b{self.beta:.6f}"


def _from_normalized(u: float, v: float) -> ThermalQuery:
    return ThermalQuery(
        round(G_DOMAIN[0] + u * (G_DOMAIN[1] - G_DOMAIN[0]), COORDINATE_DECIMALS),
        round(BETA_DOMAIN[0] + v * (BETA_DOMAIN[1] - BETA_DOMAIN[0]), COORDINATE_DECIMALS),
    )


def training_queries() -> tuple[ThermalQuery, ...]:
    """All sixteen conditions from the first update, in field-major order."""
    return tuple(_from_normalized(u, v)
                 for u in TRAIN_NORMALIZED_COORDINATES for v in TRAIN_NORMALIZED_COORDINATES)


def test_queries() -> tuple[ThermalQuery, ...]:
    """Twenty-five Table 4 conditions excluded from training."""
    return tuple(_from_normalized(u, v)
                 for u in TEST_NORMALIZED_COORDINATES for v in TEST_NORMALIZED_COORDINATES)


def additional_queries() -> tuple[ThermalQuery, ...]:
    """The 64 uniform settings in Fig. 8 retain full coordinate precision."""
    import numpy as np

    rng = np.random.default_rng(np.random.SeedSequence([33001, 1, 0]))
    return tuple(ThermalQuery(float(.3 + 1.2 * u), float(.15 + .45 * v), j)
                 for j, (u, v) in enumerate(rng.random((64, 2))))


def query_ket(g, beta, *, device=None) -> Tensor:
    """Prepare the two RY product factors without supplying physical labels."""
    g = _in_domain(g, G_DOMAIN, "g")
    beta = _in_domain(beta, BETA_DOMAIN, "beta")
    u = (g - G_DOMAIN[0]) / (G_DOMAIN[1] - G_DOMAIN[0])
    v = (beta - BETA_DOMAIN[0]) / (BETA_DOMAIN[1] - BETA_DOMAIN[0])
    angles = (math.pi / 6 + 2 * math.pi * u / 3,
              math.pi / 6 + 2 * math.pi * v / 3)
    a, b = (torch.tensor([math.cos(x / 2), math.sin(x / 2)],
                         dtype=COMPLEX, device=device) for x in angles)
    return torch.kron(a, b)


def hamiltonian(g, *, device=None) -> Tensor:
    """Open two-site H = -Z tensor Z - g(X tensor I + I tensor X), J=1."""
    g = _positive_g(g)
    identity = torch.eye(2, dtype=COMPLEX, device=device)
    x = torch.tensor([[0, 1], [1, 0]], dtype=COMPLEX, device=device)
    z = torch.tensor([[1, 0], [0, -1]], dtype=COMPLEX, device=device)
    return -torch.kron(z, z) - g * (torch.kron(x, identity) + torch.kron(identity, x))


def _energy_levels(g) -> tuple[float, float, float, float]:
    g = _positive_g(g)
    r = math.hypot(1.0, 2 * g)
    return -r, -1.0, 1.0, r


def spectral_decomposition(g, *, device=None) -> tuple[Tensor, Tensor]:
    """Return sorted energies and phase-independent rank-one projectors.

    In the (Phi+, Psi+) sector H=[[-1,-2g],[-2g,1]].  The two
    remaining eigenstates are Phi- at E=-1 and Psi- at E=+1.
    No numerical eigensolver or branch-phase convention is needed.
    """
    g = _positive_g(g)
    levels = _energy_levels(g)
    r = levels[-1]
    basis = torch.tensor([[1, 0], [0, 1], [0, 1], [1, 0]],
                         dtype=COMPLEX, device=device) / math.sqrt(2)
    block = torch.tensor([[-1, -2 * g], [-2 * g, 1]], dtype=COMPLEX, device=device)
    identity = torch.eye(2, dtype=COMPLEX, device=device)
    ground = basis @ ((identity - block / r) / 2) @ basis.mH
    upper = basis @ ((identity + block / r) / 2) @ basis.mH
    phi_minus = torch.tensor([1, 0, 0, -1], dtype=COMPLEX, device=device) / math.sqrt(2)
    psi_minus = torch.tensor([0, 1, -1, 0], dtype=COMPLEX, device=device) / math.sqrt(2)
    projectors = torch.stack((ground, pure_density(phi_minus), pure_density(psi_minus), upper))
    return torch.tensor(levels, dtype=REAL, device=device), projectors


def _boltzmann_probabilities(g, beta) -> tuple[float, ...]:
    levels = _energy_levels(g)
    beta = _nonnegative_beta(beta)
    # Shift by E0 to keep every exponent nonpositive, even at low temperature.
    unnormalized = tuple(math.exp(-beta * (energy - levels[0])) for energy in levels)
    total = math.fsum(unnormalized)
    return tuple(value / total for value in unnormalized)


def target_ensemble(g, beta, *, device=None) -> StateEnsemble:
    """Pure energy eigenstates sampled with their exact thermal probabilities."""
    _, projectors = spectral_decomposition(g, device=device)
    weights = torch.tensor(_boltzmann_probabilities(g, beta), dtype=REAL, device=device)
    return StateEnsemble(projectors, weights)


def gibbs_state(g, beta, *, device=None) -> Tensor:
    """The mean density of the spectral ensemble."""
    return target_ensemble(g, beta, device=device).mean


def forward_targets(g, beta, schedule: DepolarizingSchedule) -> tuple[StateEnsemble, ...]:
    """Apply the supplied depolarizing schedule while preserving thermal masses."""
    return target_ensemble(g, beta, device=schedule.rates.device).forward_levels(schedule)


def exact_observables(g, beta) -> dict[str, float]:
    """Analytic Gibbs moments in units with J=k_B=1 and Mx=(X1+X2)/2."""
    g = _positive_g(g)
    beta = _nonnegative_beta(beta)
    levels = _energy_levels(g)
    probabilities = _boltzmann_probabilities(g, beta)
    r = levels[-1]
    energy = math.fsum(p * e for p, e in zip(probabilities, levels))
    energy_squared = math.fsum(p * e * e for p, e in zip(probabilities, levels))
    variance = max(0.0, energy_squared - energy * energy)
    difference = probabilities[0] - probabilities[3]
    return {
        "energy": energy,
        "magnetization_x": 2 * g * difference / r,
        "correlation_zz": difference / r + probabilities[1] - probabilities[2],
        "energy_squared": energy_squared,
        "heat_capacity": (beta * variance) * beta,
        "gibbs_purity": math.fsum(p * p for p in probabilities),
    }


def thermodynamic_operators(*, device=None, dtype=torch.complex128):
    """Return two-qubit operators in the fixed order ``(Mx, ZZ, XX)``.

    Here ``Mx = (X tensor I + I tensor X) / 2``.  They suffice for
    ``H = -ZZ - 2*g*Mx`` and
    ``H**2 = (1 + 2*g**2)*I + 2*g**2*XX``.  Neither ``g`` nor temperature is
    required to compute the features or supplied as a new model input.
    """
    if dtype not in (torch.float32, torch.float64, torch.complex64, torch.complex128):
        raise ValueError("thermodynamic operators require a floating-point or complex dtype")
    identity = torch.eye(2, dtype=dtype, device=device)
    x = torch.tensor([[0, 1], [1, 0]], dtype=dtype, device=device)
    z = torch.tensor([[1, 0], [0, -1]], dtype=dtype, device=device)
    mx = (torch.kron(x, identity) + torch.kron(identity, x)) / 2
    return torch.stack((mx, torch.kron(z, z), torch.kron(x, x)))


def train(model, *, on_update=None):
    """Fit a fresh model with the spectral, moment and adjacent-setting losses."""
    def prepare(stage):
        for point in training_queries():
            target = forward_targets(point.g, point.beta, model.forward_schedule)[stage - 1]
            geometry = target_geometry(target)
            # Orthogonal eigenstates have squared separation 2 before diffusion.
            scale = 3 * geometry["separation_squared"] / 2
            yield common.StageTarget(point.query_id, query_ket(point.g, point.beta),
                                       target, geometry, scale)

    return common.train_grid(model, prepare, thermodynamic_operators(),
                               task="thermal", on_update=on_update)


def generate(model, point):
    """Return the final generated states for a Table 4 or Fig. 8 setting."""
    ket = query_ket(point.g, point.beta)
    if point.sample_index is not None:
        keys = "C2C3", "thermal", point.sample_index
        latent = common.generator(*keys, "ancilla", seed=33001)
        outcome = common.generator(*keys, "outcome", seed=33001)
        return common.draw_states(model, ket, 512, latent, outcome, batch_size=128)
    keys = "thermal_control_final_test", point.query_id
    latent = common.generator("evaluation_latent", *keys)
    outcome = common.generator("evaluation_outcome", *keys)
    return common.draw_states(model, ket, 1024, latent, outcome)


@torch.no_grad()
def observables(states, g, beta):
    """Estimate heat capacity from both energy moments of the mean density."""
    mean = states.mean(0)
    h = hamiltonian(g, device=states.device)
    operators = thermodynamic_operators(device=states.device)
    mx, zz, _ = torch.einsum("ij,kji->k", mean, operators).real
    energy = torch.trace(mean @ h).real
    second = torch.trace(mean @ h @ h).real
    return {"energy": float(energy), "magnetization_x": float(mx),
            "correlation_zz": float(zz),
            "heat_capacity": float(beta**2 * (second - energy.square()).clamp_min(0))}


@torch.no_grad()
def evaluate(states, point):
    """Score one setting. Each absolute error contributes equally to its MAE."""
    target = target_ensemble(point.g, point.beta, device=states.device)
    metrics = empirical_metrics(states, target, transport=True)
    exact = exact_observables(point.g, point.beta)
    predicted = observables(states, point.g, point.beta)
    overlaps = torch.einsum("nij,kji->nk", states, target.states).real
    assigned = torch.bincount(overlaps.argmax(-1), minlength=4).to(REAL) / len(states)
    return {
        **{key + "_mae": abs(value - exact[key]) for key, value in predicted.items()},
        **{key: metrics[key] for key in ("matching_fidelity", "mmd_squared", "purity")},
        "mean_state_fidelity": float(squared_uhlmann_fidelity(states.mean(0), target.mean)),
        "mode_weight_total_variation": float((assigned - target.weights).abs().sum() / 2),
    }


def evaluate_grid(model):
    """Average the scores over all 25 settings of Table 4."""
    return common.average(evaluate(generate(model, p), p) for p in test_queries())
