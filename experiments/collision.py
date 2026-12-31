"""Section 3. Monitored collisions with two or four probe qubits.

The classical query identifiers select the recorded inputs and random streams.
Only the ket is given to the model. The target collision operators are used
here to construct supervision and to evaluate generated ensembles.
"""
from __future__ import annotations

import cmath
from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch

from .common import draw_states, generator
from quadd.losses import concurrence_augmented_loss, target_geometry
from quadd.metrics import agreement_probabilities, concurrence, matching_fidelity
from quadd.states import COMPLEX, REAL, StateEnsemble, _check_kets

INPUTS = Path(__file__).resolve().parents[1] / "data" / "inputs.json"
ALPHA = math.pi / 6
TARGET_OUTCOMES = ((0, 0), (0, 1), (1, 0), (1, 1))


def _finite_real(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number")
    try:
        value = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return value


def _angle(alpha):
    alpha = _finite_real(alpha, "collision alpha")
    if not 0 < alpha < math.pi / 2:
        raise ValueError("collision alpha must lie strictly between zero and pi/2")
    return alpha


def _local_kraus(alpha=ALPHA, device=None):
    alpha = _angle(alpha)
    minus, plus = cmath.exp(-1j * alpha), cmath.exp(1j * alpha)
    first = torch.tensor([[minus, plus], [plus, minus]],
                         dtype=torch.complex128, device=device) / 2
    z = torch.diag(torch.tensor([1., -1.], dtype=torch.complex128, device=device))
    return first, first @ z


def target_kraus(alpha=ALPHA, device=None):
    """Four E→S operators in (r1,r2) lexicographic X-readout order."""
    operators = _local_kraus(alpha, device=device)
    return torch.stack([torch.kron(operators[first], operators[second])
                        for first, second in TARGET_OUTCOMES])


def phase_query(phi, n=2, device=None):
    """Equal magnitudes with phase phi on the all-ones amplitude only."""
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    phi = _finite_real(phi, "phi")
    q = torch.ones(1 << n, dtype=torch.complex128, device=device)
    q[-1] = cmath.exp(1j * phi)
    return q / math.sqrt(q.numel())


def target_ensemble(q, theta=ALPHA):
    """Return one pure probe state and its Born mass per X outcome string."""
    q = torch.as_tensor(q, dtype=torch.complex128)
    d = q.numel()
    if q.ndim != 1 or d < 2 or d & (d - 1):
        raise ValueError("expected a single n-qubit ket of length 2**n, n >= 1")
    _check_kets(q, "query")

    if d == 4:
        # Preserve the contraction order used in the two-qubit runs.
        operators = target_kraus(theta, device=q.device)
        kets = torch.einsum("rij,j->ri", operators, q)
    else:
        kets = _contract_filters(q, theta)
    weights = kets.abs().square().sum(-1)
    if not bool((weights.detach() > 0).all()):
        raise RuntimeError("invertible local filters must give positive Born masses")
    normalized = kets / weights.sqrt().unsqueeze(-1)
    states = normalized.unsqueeze(-1) * normalized.conj().unsqueeze(-2)
    return StateEnsemble(states, weights)


def _contract_filters(q, theta):
    d = q.numel()
    # Keep axes (readout prefix, probe prefix, unprocessed environment).
    # Append one outcome bit b and one probe bit u per local filter L_b[u,i].
    # The largest ket tensor has d**2 elements, without a joint unitary.
    filters = torch.stack(_local_kraus(theta, device=q.device))
    raw = q.reshape(1, 1, d)
    for _ in range(d.bit_length() - 1):
        split = raw.unflatten(-1, (2, -1))
        raw = torch.einsum("rsit,bui->rbsut", split, filters)
        raw = raw.flatten(0, 1).flatten(1, 2)
    return raw.squeeze(-1)


def _ket(pairs):
    return torch.tensor([complex(x, y) for x, y in pairs], dtype=COMPLEX)


def training_queries(n=2):
    """All 16 input kets in the order used for accumulating gradients."""
    dataset = json.loads(INPUTS.read_text(encoding="utf-8"))[str(n)]
    return {key: _ket(pairs) for key, pairs in dataset["train"].items()}


def _stage_data(model, stage, queries):
    """Use the frozen prefix through R(t+1) and prepare level t-1 targets."""
    data = {}
    for key, ket in queries.items():
        pool = model.make_stage_pool(
            stage, ket, count=128,
            latent_generator=generator("quantum_environment_pool_latent", 16, stage, key),
            outcome_generator=generator("quantum_environment_pool_outcome", 16, stage, key),
        )
        target = target_ensemble(ket).forward_levels(model.forward_schedule)[stage - 1]
        data[key] = (ket, pool, target, target_geometry(target))
    return data


def _batches(data, stage, update):
    for key, (ket, pool, target, geometry) in data.items():
        rng = generator("quantum_environment_minibatch", 16, stage, update, key)
        rho, ancillas = pool.minibatch(torch.randperm(128, generator=rng)[:8])
        yield ket, rho, ancillas, target, geometry


def _two_qubit_update(model, stage, batches, optimizer, parameters, target_c):
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for batch, entanglement in zip(batches, target_c, strict=True):
        ket, rho, ancillas, target, geometry = batch
        branches = model.reverse_instrument(rho, ket, stage, ancilla_kets=ancillas)
        loss = concurrence_augmented_loss(
            branches.states, branches.probabilities, target, entanglement,
            geometry=geometry, weight=0.5,
        )["value"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite R{stage} loss")
        (loss / len(target_c)).backward()
        total += float(loss.detach())
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
        raise RuntimeError(f"Nonfinite or missing R{stage} gradient")
    optimizer.step()
    if any(not torch.isfinite(p.detach()).all() for p in parameters):
        raise RuntimeError(f"Nonfinite R{stage} parameter")
    return total / len(target_c)


def train(model, *, on_update=None):
    """Fit a fresh circuit to all 16 queries. Report (stage, update, loss)."""
    n = model.system_qubits
    if n not in (2, 4) or model.steps != 6 or model.device.type != "cpu":
        raise ValueError("Expected a six-step CPU circuit with two or four qubits")
    if n == 4:
        from quadd.accelerated import FourQubitQuADD, full_query_update
        if type(model) is not FourQubitQuADD or model.gate_workers != 1:
            raise ValueError("Use FourQubitQuADD with one gate worker for training")
        if torch.get_num_threads() != 1:
            raise ValueError("Set torch.set_num_threads(1) before four-qubit training")
    model.train()
    queries = training_queries(n)
    for stage in range(6, 0, -1):
        parameters = model.activate_stage(stage)
        optimizer = torch.optim.Adam(parameters, lr=0.003)
        data = _stage_data(model, stage, queries)
        if n == 2:
            target_c = [concurrence(item[2].states) for item in data.values()]
        for update in range(1, 1001):
            batches = _batches(data, stage, update)
            if n == 2:
                loss = _two_qubit_update(model, stage, batches, optimizer, parameters, target_c)
            else:
                loss = full_query_update(model, stage, batches, optimizer, query_workers=8)
            if on_update is not None:
                on_update(stage, update, loss)
        model.freeze_stage(stage)
    return model


@dataclass(frozen=True)
class TestInput:
    key: str
    ket: torch.Tensor
    count: int
    ancilla: int
    outcome: int


def test_queries(n=2, split="opposite"):
    """Get the opposite phases, conjugate pairs, or another recorded test set."""
    dataset = json.loads(INPUTS.read_text(encoding="utf-8"))
    subsets = dataset[str(n)]
    if split == "train" or split not in subsets:
        raise ValueError(f"Available test sets: {', '.join(k for k in subsets if k != 'train')}")
    points = []
    for key, row in subsets[split].items():
        ket = _ket(row["ket"]) if "ket" in row else phase_query(row["phi"])
        if "ancilla" in row:
            latent, outcome = row["ancilla"], row["outcome"]
        else:
            stream = ("quantum_environment_evaluation", dataset["two_qubit_stream_id"], split, key)
            latent = generator(*stream, "latent").initial_seed()
            outcome = generator(*stream, "outcome").initial_seed()
        points.append(TestInput(key, ket, row["count"], latent, outcome))
    return points


def generate(model, point, *, on_draws=None):
    """Draw the recorded number of conditional states using the paired streams."""
    return draw_states(model, point.ket, point.count,
                       torch.Generator().manual_seed(point.ancilla),
                       torch.Generator().manual_seed(point.outcome), on_draws=on_draws)


def evaluate(states, point):
    """Score a final ensemble against the target for one input."""
    weights = torch.full((len(states),), 1 / len(states), dtype=REAL)
    law = StateEnsemble(states, weights)
    target = target_ensemble(point.ket)
    scores = {"matching_fidelity": matching_fidelity(law, target),
              "agreement": agreement_probabilities(law)}
    if point.ket.numel() == 4:
        scores["mean_concurrence"] = float(concurrence(states).mean())
    return scores
