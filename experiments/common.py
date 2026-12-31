"""Sampling streams for all tasks and the physical prediction workflow for Section 4."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import torch

from quadd.losses import finite_loss, grouped_mmd
from quadd.states import REAL, StateEnsemble, haar_kets


@dataclass(frozen=True)
class StageTarget:
    """One training condition at the forward level immediately below a step."""

    query_id: str
    ket: torch.Tensor
    ensemble: StateEnsemble
    geometry: dict[str, float]
    moment_scale: float


def generator(*keys, seed=0):
    """Use a separate CPU stream for each draw, paired across fitted models."""
    encoded = json.dumps([seed, *keys], ensure_ascii=True, separators=(",", ":"))
    value = int.from_bytes(hashlib.sha256(encoded.encode()).digest()[:8], "big")
    return torch.Generator().manual_seed(value % (2**63 - 1))


def moment_loss(centered, scale):
    """Squared mean error estimated using only distinct independent groups."""
    n = len(centered)
    if n < 2 or scale <= 0:
        raise ValueError("need two or more independent groups and a positive scale")
    total = centered.sum(0).abs().square().sum()
    diagonal = centered.abs().square().sum()
    return (total - diagonal) / (n * (n - 1)) / scale


def response_loss(features, expected, targets, edges, spacing):
    """Match moment changes along the 24 adjacent edges of the training grid."""
    return sum(
        moment_loss((features[i] - features[j] - (expected[i] - expected[j])) / spacing,
                    targets[i].moment_scale)
        for i, j in edges
    ) / len(edges)


def _group_features(branches, operators):
    # Integrate the conditional Born weights within each input–ancilla group.
    means = (branches.probabilities[..., None, None] * branches.states).sum(1)
    return torch.einsum("...ij,kji->...k", means, operators).real


def _pool(model, stage, item, refresh, thermal):
    def stream(kind):
        if thermal:
            return generator("thermal_pool_" + kind, 16, stage, item.query_id)
        return generator("dephasing_control_pool_" + kind, stage, refresh, item.query_id)

    return model.make_stage_pool(stage, item.ket, count=128,
                                 latent_generator=stream("latent"),
                                 outcome_generator=stream("outcome"))


def _minibatch(pool, item, stage, update, thermal):
    keys = ("thermal_minibatch", 16) if thermal else ("dephasing_control_minibatch",)
    rng = generator(*keys, stage, update, item.query_id)
    return pool.minibatch(torch.randperm(128, generator=rng)[:8])


def train_grid(model, prepare_stage, operators, *, task, on_update=None):
    """Fit all 16 inputs at every update and freeze each completed reverse step.

    The model supplies its own initialization and depolarization schedule.
    The optional callback receives (reverse step, one-based update, loss).
    """
    if model.system_qubits != 2 or model.steps != 6 or model.device.type != "cpu":
        raise ValueError("the paper protocol requires a two-qubit six-step CPU model")
    if task not in ("thermal", "dephasing"):
        raise ValueError("unknown physical task")
    thermal = task == "thermal"
    updates, spacing, moment_weight = (1200, 1., 1.) if thermal else (500, 1 / 3, 4.)
    # Queries are ordered with the second coordinate varying fastest.
    horizontal = [(i, i + 1) for i in range(16) if i % 4 != 3]
    vertical = [(4 * i + j, 4 * (i + 1) + j) for j in range(4) for i in range(3)]
    edges = horizontal + vertical if thermal else vertical + horizontal

    for stage in range(6, 0, -1):
        parameters = tuple(model.activate_stage(stage))
        optimizer = torch.optim.Adam(parameters, lr=.003)
        targets = tuple(prepare_stage(stage))
        if len(targets) != 16:
            raise ValueError("the training grid must have 16 inputs")
        expected = []
        for item in targets:
            law = item.ensemble
            mean = (law.weights[:, None, None] * law.states).sum(0)
            expected.append(torch.einsum("...ij,kji->...k", mean, operators).real)

        for update in range(1, updates + 1):
            if update == 1 or (not thermal and (update - 1) % 40 == 0):
                refresh = (update - 1) // 40
                pools = [_pool(model, stage, item, refresh, thermal) for item in targets]
            batches = [_minibatch(pool, item, stage, update, thermal)
                       for pool, item in zip(pools, targets)]
            optimizer.zero_grad(set_to_none=True)

            def instrument(i):
                rho, ancilla = batches[i]
                return model.reverse_instrument(rho, targets[i].ket, stage, ancilla_kets=ancilla)

            # The response couples queries. Differentiate it through small moment
            # tensors first, then replay the same groups one circuit at a time.
            with torch.no_grad():
                outputs = [_group_features(instrument(i), operators) for i in range(16)]
            features = [value.requires_grad_(True) for value in outputs]
            response = response_loss(features, expected, targets, edges, spacing)
            gradients = torch.autograd.grad(response, features)
            total = float(response.detach())
            for i, item in enumerate(targets):
                result = instrument(i)
                args = result.states, result.probabilities, item.ensemble
                if thermal:
                    base = finite_loss(*args, alpha=.1, geometry=item.geometry)
                else:
                    base = grouped_mmd(*args, item.geometry["bandwidth_squared"])
                centered = _group_features(result, operators) - expected[i]
                value = base["value"] + moment_weight * moment_loss(centered, item.moment_scale)
                # The response gradient already includes the average over edges.
                derivative = (_group_features(result, operators) * gradients[i]).sum()
                (value / 16 + derivative).backward()
                total += float(value.detach()) / 16
            if not math.isfinite(total) or any(
                p.grad is None or not torch.isfinite(p.grad).all() for p in parameters
            ):
                raise RuntimeError(f"invalid loss or gradient at R{stage}, update {update}")
            optimizer.step()
            if on_update is not None:
                on_update(stage, update, total)
        model.freeze_stage(stage)
    return model


@torch.no_grad()
def draw_states(model, ket, count, latent, outcome, *, batch_size=32, on_draws=None):
    """Draw all variates before batching to preserve the paired evaluation."""
    z = haar_kets(model.steps * count, 2, generator=latent).reshape(model.steps, count, 2)
    u = torch.rand((model.steps, count), generator=outcome, dtype=REAL)
    if on_draws is not None:
        on_draws(z, u)
    parts = []
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        part = model.generate(ket, count=stop - start, ancilla_kets=z[:, start:stop],
                              uniforms=u[:, start:stop])
        parts.append(part.final)
    return torch.cat(parts)


def average(rows):
    """Weight evaluation settings equally, including for conditional errors."""
    rows = list(rows)
    return {k: math.fsum(row[k] for row in rows) / len(rows) for k in rows[0]}
