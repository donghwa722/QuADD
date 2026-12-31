"""Density operators, depolarization, Born sampling and reverse trajectories."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor

REAL = torch.float64
COMPLEX = torch.complex128
TOL = 5e-10
# Query and ancilla norms multiply. Leave room for circuit roundoff before
# testing unit trace and the sum of the Born probabilities against TOL.
KET_NORM_ATOL = 1e-12
ATTENTION_BYPASS = (-1, -1, -1)


def _positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _finite(x: Tensor, name: str) -> None:
    if not bool(torch.isfinite(x.detach()).all()):
        raise ValueError(f"{name} contains nonfinite entries")


def _check_kets(kets: Tensor, name: str) -> None:
    _finite(kets, name)
    norms_sq = kets.detach().to(COMPLEX).abs().square().sum(-1)
    if not torch.allclose(norms_sq, torch.ones_like(norms_sq), atol=KET_NORM_ATOL, rtol=0):
        raise ValueError(f"{name} must contain normalized kets "
                         f"(squared norm within {KET_NORM_ATOL:g} of 1). "
                         "Normalize each ket in double precision.")


def _check_density(rho: Tensor, dimension: int) -> None:
    if rho.ndim < 2 or rho.shape[-2:] != (dimension, dimension):
        raise ValueError(f"rho must end in ({dimension},{dimension})")
    _finite(rho, "rho")
    x = rho.detach()
    if not torch.allclose(x, x.mH, atol=TOL, rtol=0):
        raise ValueError("rho must be Hermitian")
    trace = x.diagonal(dim1=-2, dim2=-1).sum(-1)
    if not torch.allclose(trace, torch.ones_like(trace), atol=TOL, rtol=0):
        raise ValueError("rho must have unit trace")
    if bool((torch.linalg.eigvalsh(x) < -TOL).any()):
        raise ValueError("rho must be positive semidefinite")


def pure_density(kets: Tensor) -> Tensor:
    """Ket (...,d) -> density (...,d,d), preserving the autograd graph."""
    kets = torch.as_tensor(kets, dtype=COMPLEX)
    if kets.ndim < 1 or kets.shape[-1] < 1:
        raise ValueError("kets must end in a nonempty ket dimension")
    _check_kets(kets, "kets")
    return kets.unsqueeze(-1) * kets.conj().unsqueeze(-2)


def _random(shape, *, generator=None, device=None, normal=False) -> Tensor:
    rng_device = generator.device if generator is not None else torch.device("cpu")
    function = torch.randn if normal else torch.rand
    return function(shape, dtype=REAL, generator=generator,
                    device=rng_device).to(device=device)


def haar_kets(count: int, dimension: int, *, generator=None, device=None) -> Tensor:
    """Independent normalized complex-Gaussian draws, hence Haar pure states."""
    _positive_int(count, "count")
    _positive_int(dimension, "dimension")
    z = torch.complex(
        _random((count, dimension), generator=generator, device=device, normal=True),
        _random((count, dimension), generator=generator, device=device, normal=True),
    )
    return z / torch.linalg.vector_norm(z, dim=-1, keepdim=True)


def index_basis(size: int, *, device=None) -> Tensor:
    """Rows are chi_ell: an orthonormal basis with chi_0=+_n."""
    _positive_int(size, "size")
    j = torch.arange(size, dtype=REAL, device=device)
    return torch.exp(2j * math.pi * j[:, None] * j[None, :] / size) / math.sqrt(size)


@dataclass(frozen=True)
class DepolarizingSchedule:
    """Incremental gamma[0:T]; retentions are h[0:T+1], including h_0=1."""

    rates: Tensor

    def __post_init__(self):
        rates = torch.as_tensor(self.rates, dtype=REAL).detach().clone()
        if rates.ndim != 1 or rates.numel() < 1:
            raise ValueError("rates must be a nonempty one-dimensional tensor")
        _finite(rates, "depolarizing rates")
        if bool(((rates < 0) | (rates > 1)).any()) or float(rates[-1]) != 1.0:
            raise ValueError("rates must lie in [0,1], with the final rate exactly one")
        object.__setattr__(self, "rates", rates)

    @classmethod
    def cosine(cls, steps: int = 6, *, offset: float = 0.008,
               exponent: float = 2.0) -> DepolarizingSchedule:
        _positive_int(steps, "steps")
        if not math.isfinite(offset) or offset < 0:
            raise ValueError("offset must be finite and nonnegative")
        if not math.isfinite(exponent) or exponent <= 0:
            raise ValueError("exponent must be finite and positive")
        t = torch.arange(steps + 1, dtype=REAL)
        f = torch.cos((t / steps + offset) / (1 + offset) * math.pi / 2).square()
        base = f / f[0]
        base[0], base[-1] = 1.0, 0.0
        rates = (1 - base[1:] / base[:-1]).clamp(0, 1).pow(exponent)
        rates[-1] = 1.0
        return cls(rates)

    @property
    def steps(self) -> int:
        return self.rates.numel()

    @property
    def retentions(self) -> Tensor:
        return torch.cat([self.rates.new_ones(1), (1 - self.rates).cumprod(0)])

    def forward_path(self, clean_states: Tensor) -> Tensor:
        """Channel outputs (T+1,...,d,d); no recorded reset unraveling."""
        rho = torch.as_tensor(clean_states, dtype=COMPLEX)
        if rho.ndim < 2:
            raise ValueError("clean_states must end in a density matrix")
        d = rho.shape[-1]
        _check_density(rho, d)
        h = self.retentions.to(rho.device).reshape(-1, *([1] * rho.ndim))
        return h * rho + (1 - h) * torch.eye(d, dtype=COMPLEX, device=rho.device) / d


def maximally_mixed(count: int, dimension: int, *, device=None) -> Tensor:
    """Every sample is I/d; this is not a recorded Haar pure-state law."""
    _positive_int(count, "count")
    _positive_int(dimension, "dimension")
    return (torch.eye(dimension, dtype=COMPLEX, device=device) / dimension).expand(
        count, dimension, dimension).clone()


@dataclass
class InstrumentResult:
    """Branches (...,L,d,d), probabilities (...,L), immutable outcome order.

    All raw matrices and probabilities remain differentiable. Normalized
    states are zero placeholders only for zero-probability outcomes.
    weighted_mean() is the averaged density, not a generated ensemble sample.
    """

    unnormalized: Tensor
    probabilities: Tensor
    states: Tensor
    outcomes: tuple[tuple[int, ...], ...]

    def weighted_mean(self) -> Tensor:
        return self.unnormalized.sum(-3)


def _instrument(raw: Tensor, outcomes) -> InstrumentResult:
    _finite(raw, "instrument output")
    probability = raw.diagonal(dim1=-2, dim2=-1).sum(-1).real
    if bool((probability.detach() < -TOL).any()):
        raise RuntimeError("negative Born probability")
    # Remove only negative floating-point roundoff, never positive branch mass.
    probability = probability.clamp_min(0)
    total = probability.sum(-1)
    if not torch.allclose(total.detach(), torch.ones_like(total), atol=TOL, rtol=0):
        raise RuntimeError("complete instrument probabilities do not sum to one")
    active = probability > 0
    denominator = torch.where(active, probability, torch.ones_like(probability))
    states = raw / denominator[..., None, None]
    states = torch.where(active[..., None, None], states, torch.zeros_like(states))
    return InstrumentResult(raw, probability, states, tuple(outcomes))


@dataclass
class SampledOutcome:
    state: Tensor
    index: Tensor
    outcome: Tensor
    probability: Tensor


@torch.no_grad()
def sample_instrument(result: InstrumentResult, *, uniforms=None,
                      generator=None) -> SampledOutcome:
    """Born sampling, optionally using supplied uniform variates in [0,1).

    This is a trajectory operation; gradients for categorical sampling are
    not supplied. Use the full InstrumentResult for branch-aware objectives.
    """
    p = result.probabilities
    shape = p.shape[:-1]
    if uniforms is None:
        uniforms = _random(shape, generator=generator, device=p.device)
    u = torch.as_tensor(uniforms, dtype=REAL, device=p.device)
    if u.shape != shape or not bool(torch.isfinite(u).all()) or bool(((u < 0) | (u >= 1)).any()):
        raise ValueError("uniforms must match the batch shape and lie in [0,1)")
    cdf = p.cumsum(-1)
    total = cdf[..., -1]
    target = torch.minimum(u * total, torch.nextafter(total, torch.zeros_like(total)))
    index = (target[..., None] >= cdf).sum(-1)
    chosen_probability = p.gather(-1, index[..., None]).squeeze(-1)
    if bool((chosen_probability <= 0).any()):
        raise RuntimeError("a zero-probability branch was sampled")
    d = result.states.shape[-1]
    gather = index[..., None, None, None].expand(*shape, 1, d, d)
    state = result.states.gather(-3, gather).squeeze(-3)
    labels = torch.tensor(result.outcomes, dtype=torch.long, device=p.device)
    return SampledOutcome(state, index, labels[index], chosen_probability)


@dataclass
class ReverseTrajectory:
    states: Tensor  # (L+1,N,d,d), execution order S_T,...,S_stop
    outcomes: Tensor  # (L,N,4): alpha,beta,ell,m or d*m+j
    probabilities: Tensor  # (L,N): p(r,m | current state, recorded z_t)
    times: Tensor  # (L,): T,...,stop+1
    ancilla_kets: Tensor  # (L,N,2), actual recorded latent preparations
    uniforms: Tensor  # (L,N), recorded Born-sampling variates

    @property
    def final(self) -> Tensor:
        return self.states[-1]


@dataclass
class StagePool:
    """Fixed generated prefix inputs and independent current-step latents."""

    time: int
    prefix: ReverseTrajectory
    ancilla_kets: Tensor  # (N,2), independent of prefix preparations

    @property
    def states(self) -> Tensor:
        return self.prefix.final

    def minibatch(self, indices: Tensor) -> tuple[Tensor, Tensor]:
        indices = torch.as_tensor(indices, device=self.states.device)
        if indices.ndim != 1 or indices.numel() < 1 or indices.dtype != torch.long:
            raise ValueError("indices must be a nonempty one-dimensional long tensor")
        if bool(((indices < 0) | (indices >= self.states.shape[0])).any()):
            raise ValueError("pool index out of range")
        return self.states[indices], self.ancilla_kets[indices]


def _density_tensor(states, *, device=None) -> Tensor:
    states = torch.as_tensor(states, dtype=COMPLEX, device=device)
    if states.ndim < 2 or states.shape[-1] < 1:
        raise ValueError("states must end in nonempty square density matrices")
    _check_density(states, states.shape[-1])
    return states


def _weights(weights, count: int, *, device=None) -> Tensor:
    weights = torch.as_tensor(weights, dtype=REAL, device=device)
    if weights.shape != (count,):
        raise ValueError(f"weights must have shape ({count},)")
    _finite(weights, "weights")
    if bool((weights.detach() < 0).any()):
        raise ValueError("weights cannot be negative")
    if not torch.allclose(weights.detach().sum(), weights.new_tensor(1.0), atol=TOL, rtol=0):
        raise ValueError("weights must sum to one; automatic renormalization is not used")
    return weights


@dataclass(frozen=True)
class StateEnsemble:
    """Finite density-operator law, with differentiable normalized masses."""

    states: Tensor  # (atoms,d,d)
    weights: Tensor  # (atoms,)

    def __post_init__(self):
        states = _density_tensor(self.states)
        if states.ndim != 3 or states.shape[0] < 1:
            raise ValueError("ensemble states must have nonempty shape (atoms,d,d)")
        weights = _weights(self.weights, states.shape[0], device=states.device)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "weights", weights)

    @property
    def mean(self) -> Tensor:
        return torch.einsum("a,aij->ij", self.weights.to(COMPLEX), self.states)

    def forward_levels(self, schedule: DepolarizingSchedule) -> tuple[StateEnsemble, ...]:
        return tuple(StateEnsemble(level, self.weights)
                     for level in schedule.forward_path(self.states))


def branch_ensemble(result: InstrumentResult) -> StateEnsemble:
    """Give every current-step branch its Born mass divided by input count.

    Only exactly zero masses are omitted because their states are undefined.
    No positive probability is thresholded; batch inputs have uniform mass.
    """
    p = result.probabilities
    count = math.prod(p.shape[:-1])
    if count < 1:
        raise ValueError("instrument input batch cannot be empty")
    weights = p.reshape(-1) / count
    states = result.states.reshape(-1, *result.states.shape[-2:])
    active = weights.detach() > 0
    return StateEnsemble(states[active], weights[active])
