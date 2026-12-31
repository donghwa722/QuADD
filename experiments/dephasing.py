"""Section 4.2. Correlated Gaussian phase noise applied to a fixed |++> probe."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from . import common
from quadd.losses import gaussian_kernel
from quadd.metrics import squared_uhlmann_fidelity
from quadd.states import COMPLEX, REAL, StateEnsemble, _density_tensor


SIGMA_DOMAIN = (.4, 1.2)
CORRELATION_DOMAIN = (-.8, .8)
TRAIN_NORMALIZED_COORDINATES = (0., 1 / 3, 2 / 3, 1.)
TEST_NORMALIZED_COORDINATES = (.1, .3, .5, .7, .9)


def _real(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite real scalar") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real scalar")
    return result


def _parameters(sigma, correlation):
    sigma = _real(sigma, "sigma")
    correlation = _real(correlation, "correlation")
    if sigma <= 0 or not math.isfinite(sigma * sigma):
        raise ValueError("sigma must be positive with finite phase variance")
    if not -1 <= correlation <= 1:
        raise ValueError("correlation must lie in [-1, 1]")
    return sigma, 0. if correlation == 0 else correlation


def _benchmark_coordinate(value, domain, name):
    value = _real(value, name)
    if not domain[0] - 1e-12 <= value <= domain[1] + 1e-12:
        raise ValueError(f"{name} must lie in [{domain[0]}, {domain[1]}]")
    return min(domain[1], max(domain[0], value))


@dataclass(frozen=True, order=True)
class QueryPoint:
    """Benchmark coordinates. Round-trip float IDs preserve random streams."""

    sigma: float
    correlation: float

    def __post_init__(self):
        for name, domain in (("sigma", SIGMA_DOMAIN), ("correlation", CORRELATION_DOMAIN)):
            value = _benchmark_coordinate(getattr(self, name), domain, name)
            object.__setattr__(self, name, 0. if value == 0 else value)

    @property
    def u(self):
        return (self.sigma - SIGMA_DOMAIN[0]) / (SIGMA_DOMAIN[1] - SIGMA_DOMAIN[0])

    @property
    def v(self):
        return ((self.correlation - CORRELATION_DOMAIN[0])
                / (CORRELATION_DOMAIN[1] - CORRELATION_DOMAIN[0]))

    @property
    def query_id(self):
        return f"q_sigma{self.sigma!r}_corr{self.correlation!r}"


def _grid(coordinates):
    return tuple(QueryPoint(SIGMA_DOMAIN[0] + u * (SIGMA_DOMAIN[1] - SIGMA_DOMAIN[0]),
                            CORRELATION_DOMAIN[0] + v * (CORRELATION_DOMAIN[1] - CORRELATION_DOMAIN[0]))
                 for u in coordinates for v in coordinates)


def training_queries():
    """All sixteen training conditions, sigma-major, from the first update."""
    return _grid(TRAIN_NORMALIZED_COORDINATES)


def test_queries():
    """Twenty-five Table 5 conditions excluded from training."""
    return _grid(TEST_NORMALIZED_COORDINATES)


def query_ket(sigma, correlation, *, device=None):
    """Prepare the benchmark's two RY factors without a classical label input."""
    point = QueryPoint(sigma, correlation)
    factors = []
    for coordinate in (point.u, point.v):
        angle = math.pi / 6 + 2 * math.pi * coordinate / 3
        factors.append(torch.tensor([math.cos(angle / 2), math.sin(angle / 2)],
                                    dtype=COMPLEX, device=device))
    return torch.kron(*factors)


def sample_states(sigma, correlation, count, *, generator, device=None):
    """Return pure density matrices (N,4,4) and untruncated phases (N,2).

    Sampling consumes only the supplied generator.
    """
    sigma, correlation = _parameters(sigma, correlation)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    if not isinstance(generator, torch.Generator):
        raise ValueError("an explicit local torch.Generator is required")
    device = torch.device(generator.device if device is None else device)
    normal = torch.randn((count, 2), dtype=REAL, device=device, generator=generator)
    phases = torch.stack((sigma * normal[:, 0],
                          sigma * (correlation * normal[:, 0]
                                   + math.sqrt(max(0., 1 - correlation * correlation)) * normal[:, 1])), dim=1)
    signs = torch.tensor([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]],
                         dtype=REAL, device=device)
    kets = .5 * torch.exp(-.5j * (phases @ signs.T)).to(COMPLEX)
    states = kets[:, :, None] * kets.conj()[:, None, :]
    return states, phases


def analytic_moments(sigma, correlation):
    """Exact moments and X-basis detection probabilities."""
    sigma, correlation = _parameters(sigma, correlation)
    variance = sigma * sigma
    m = math.exp(-variance / 2)
    plus = math.exp(-variance * (1 + correlation))
    minus = math.exp(-variance * (1 - correlation))
    xx, yy = (plus + minus) / 2, (minus - plus) / 2
    # Stable small-noise expression for (1 - 2m + XX)/4.
    contrast = correlation * variance
    excess = (2 * math.exp(-variance) * math.sinh(contrast / 2) ** 2
              if abs(contrast) < 50 else max(0., xx - math.exp(-variance)))
    wrong = ((-math.expm1(-variance / 2)) ** 2 + excess) / 4
    acceptance = (1 + xx) / 2
    return {"ramsey_x": m, "xx": xx, "yy": yy,
            "acceptance_probability": acceptance,
            "conditional_wrong_probability": wrong / acceptance}


def analytic_mean(sigma, correlation, *, device=None):
    """Return the exact Gaussian phase-noise ensemble mean on two qubits."""
    values = analytic_moments(sigma, correlation)
    identity = torch.eye(2, dtype=COMPLEX, device=device)
    x = torch.tensor([[0., 1.], [1., 0.]], dtype=COMPLEX, device=device)
    y = torch.tensor([[0., -1j], [1j, 0.]], dtype=COMPLEX, device=device)
    return (torch.eye(4, dtype=COMPLEX, device=device)
            + values["ramsey_x"] * (torch.kron(x, identity) + torch.kron(identity, x))
            + values["xx"] * torch.kron(x, x) + values["yy"] * torch.kron(y, y)) / 4


def mean_pair_separation_squared(sigma, correlation):
    """E||rho-rho'||_HS^2 = 2-2 Tr(mean(rho)^2), stably near sigma=0."""
    sigma, correlation = _parameters(sigma, correlation)
    variance = sigma * sigma
    return (-math.expm1(-variance)
            - .25 * (math.expm1(-variance * (2 * (1 + correlation)))
                     + math.expm1(-variance * (2 * (1 - correlation)))))


def moment_operators(*, device=None, dtype=None):
    """Construct (X1,X2,XX,YY), in the declared fixed order, on demand."""
    if dtype is None:
        dtype = torch.complex128
    if dtype not in (torch.float32, torch.float64, torch.complex64, torch.complex128):
        raise ValueError("operators require a floating-point or complex dtype")
    identity = torch.eye(2, dtype=dtype, device=device)
    x = torch.tensor([[0., 1.], [1., 0.]], dtype=dtype, device=device)
    # YY is real even though each single-qubit Y is imaginary.
    yy = torch.tensor([[0., 0., 0., -1.], [0., 0., 1., 0.],
                       [0., 1., 0., 0.], [-1., 0., 0., 0.]], dtype=dtype, device=device)
    return torch.stack((torch.kron(x, identity), torch.kron(identity, x), torch.kron(x, x), yy))


def geometry(sigma, correlation, retention=1.):
    """Scale the clean mean pair separation with the depolarizing channel."""
    if not 0 < retention <= 1:
        raise ValueError("the target must have positive retention")
    separation = retention**2 * mean_pair_separation_squared(sigma, correlation)
    return {"separation_squared": separation,
            "bandwidth_squared": separation / (2 * math.log(2))}


def training_target(point):
    """The same 256 clean samples supply targets at all six forward levels."""
    rng = common.generator("dephasing_training_target", point.query_id)
    states, _ = sample_states(point.sigma, point.correlation, 256, generator=rng)
    return StateEnsemble(states, torch.full((256,), 1 / 256, dtype=REAL))


def train(model, *, on_update=None):
    """Fit the empirical law, four moments and their finite differences."""
    bank = {point: training_target(point) for point in training_queries()}

    def prepare(stage):
        retention = float(model.forward_schedule.retentions[stage - 1])
        for point, clean in bank.items():
            states = retention * clean.states + (1 - retention) * torch.eye(4, dtype=COMPLEX) / 4
            target = StateEnsemble(states, clean.weights)
            ket = query_ket(point.sigma, point.correlation)
            scale = geometry(point.sigma, point.correlation, retention)
            yield common.StageTarget(point.query_id, ket, target, scale, 4 * retention**2)

    return common.train_grid(model, prepare, moment_operators(),
                               task="dephasing", on_update=on_update)


def generate(model, point):
    """Draw the 512 final states for one Table 5 setting."""
    ket = query_ket(point.sigma, point.correlation)
    # This exact identifier seeds the paired variates on the development grid.
    keys = "dephasing_control_old_exploratory_test", point.query_id
    latent = common.generator("dephasing_evaluation_latent", *keys)
    outcome = common.generator("dephasing_evaluation_outcome", *keys)
    return common.draw_states(model, ket, 512, latent, outcome)


@torch.no_grad()
def observables(states):
    """Average X-basis probabilities before conditioning on an accepted shot."""
    mean = states.mean(0)
    ops = moment_operators(device=mean.device, dtype=mean.dtype)
    x1, x2, _, yy = torch.einsum("ij,kji->k", mean, ops).real
    h = mean.new_tensor([[1., 1.], [1., -1.]]) / math.sqrt(2)
    basis = torch.kron(h, h)
    probs = (basis.mH @ mean @ basis).diagonal().real.clamp_min(0)
    acceptance = float(probs[0] + probs[3])
    if acceptance <= 1e-9:
        raise ValueError("conditional error is undefined with zero acceptance")
    return {"ramsey_x": float((x1 + x2) / 2), "yy": float(yy),
            "acceptance_probability": acceptance,
            "conditional_wrong_probability": float(probs[3]) / acceptance}


def two_sample_mmd(states, reference, bandwidth_squared):
    """Unbiased squared MMD. Self-pairs in either sample are excluded."""
    def within(sample):
        kernel = gaussian_kernel(sample, sample, bandwidth_squared)
        return (kernel.sum() - kernel.diagonal().sum()) / (len(sample) * (len(sample) - 1))

    if min(len(states), len(reference)) < 2:
        raise ValueError("each independent sample needs at least two states")
    cross = gaussian_kernel(states, reference, bandwidth_squared).mean()
    return within(states) - 2 * cross + within(reference)


@torch.no_grad()
def evaluate(states, point):
    """Score one setting against exact observables and independent MMD draws."""
    states = _density_tensor(states)
    if states.ndim != 3 or states.shape[1:] != (4, 4) or len(states) < 2:
        raise ValueError("expected at least two generated two-qubit states")
    args = point.sigma, point.correlation
    ref_rng = common.generator("dephasing_reference", point.query_id)
    reference, _ = sample_states(*args, 1024, generator=ref_rng)
    mmd = two_sample_mmd(states, reference.to(states.device), geometry(*args)["bandwidth_squared"])
    target_mean = analytic_mean(*args, device=states.device)
    exact = analytic_moments(*args)
    predicted = observables(states)
    return {
        **{key + "_mae": abs(value - exact[key]) for key, value in predicted.items()},
        "mean_state_fidelity": float(squared_uhlmann_fidelity(states.mean(0), target_mean)),
        "mmd_squared": float(mmd),
        "purity": float(states.abs().square().sum((-2, -1)).mean()),
    }


def evaluate_grid(model):
    """Average the scores over all 25 settings of Table 5."""
    return common.average(evaluate(generate(model, p), p) for p in test_queries())
