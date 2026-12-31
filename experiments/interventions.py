"""Fixed-weight interventions in Sections 3.4 and 4.1.

Pooling projects each sampled record onto the outcomes that remain visible.
Index dephasing instead changes the instrument and reuses the random variates.
"""
from __future__ import annotations

from copy import copy
from functools import partial

import torch

from quadd.accelerated.compact import CompactQuADD, pool_query_outcomes
from quadd.attention import dephase_attention_instrument
from quadd.model import QuADD
from quadd.states import REAL, TOL, _check_density, _instrument, haar_kets
from . import collision, common, pairs, thermal


ETAS = (0., .25, .5, .75, 1.)


def _draws(count, latent, outcome):
    # Draw the entire stream before batching, as in the original evaluations.
    z = haar_kets(6 * count, 2, generator=latent).reshape(6, count, 2)
    return z, torch.rand((6, count), dtype=REAL, generator=outcome)


def _paths(model, ket, draws, batch):
    z, u = draws
    for start in range(0, u.shape[1], batch):
        rows = slice(start, start + batch)
        yield model.generate(ket, count=u[:, rows].shape[1],
                             ancilla_kets=z[:, rows], uniforms=u[:, rows])


def _condition(instrument, records, pool):
    """Condition on the observed (attention, m) and, if retained, X bits."""
    if pool:
        d = instrument.states.shape[-1]
        instrument = pool_query_outcomes(instrument)
        records = records.clone()
        records[:, 3] //= d
    match = (records[:, None] == torch.tensor(instrument.outcomes)).all(-1)
    if not (match.sum(1) == 1).all():
        raise ValueError("Unrecognized or ambiguous retained record")
    rows, index = match.nonzero(as_tuple=True)
    if (instrument.probabilities[rows, index] <= 0).any():
        raise ValueError("Observed record has zero probability")
    return instrument.states[rows, index]


def _two_qubit(model, ket, path):
    """Propagate each single-step mixture through all later observed outcomes."""
    singles = {}
    pooled = path.states[0]
    for i, stage in enumerate(path.times.tolist()):
        z, record = path.ancilla_kets[i], path.outcomes[i]

        def step(rho, pool):
            branches = model.reverse_instrument(rho, ket, stage, ancilla_kets=z)
            return _condition(branches, record, pool)

        # Every arm starts with the same fine prefix. Once an outcome has
        # been hidden, later visible outcomes update the mixture by Bayes' rule.
        singles = {name: step(state, False) for name, state in singles.items()}
        current = step(path.states[i], True)
        singles[f"pool_R{stage}"] = current
        pooled = current if i == 0 else step(pooled, True)
    return {"retained": path.final, **singles, "pool_all": pooled}


def _four_qubit(model, ket, path):
    """Evaluate only the recorded attention block per sample, as in generation."""
    rho = path.states[0]
    log_ratio = torch.zeros(len(rho), dtype=REAL)
    for i, stage in enumerate(path.times.tolist()):
        z, record = path.ancilla_kets[i], path.outcomes[i]
        m = record[:, 3] // 16
        if ((m < 0) | (m > 1)).any():
            raise ValueError("Invalid ancilla outcome")
        raw = torch.empty_like(rho)
        covered = torch.zeros(len(rho), dtype=torch.long)
        for block in model._blocks(rho, ket, stage):
            rows = (record[:, :3] == torch.tensor(block.outcome)).all(1).nonzero().flatten()
            if not len(rows):
                continue
            part = block._replace(coeff=block.coeff.index_select(0, rows))
            start = 0
            for chunk in model._chunks(part, ket, stage, z.index_select(0, rows)):
                dest = rows[start:start + len(chunk)]
                # The packed readout is 16*m+j. Sum unnormalized outputs over j.
                marginal = chunk.unflatten(1, (2, 16)).sum(2)
                raw[dest] = marginal[torch.arange(len(dest)), m[dest]]
                covered[dest] += 1
                start += len(chunk)
        if not (covered == 1).all():
            raise ValueError("Incomplete or ambiguous attention records")
        p = raw.diagonal(dim1=-2, dim2=-1).sum(-1).real
        if not ((p > 0) & (p <= 1 + TOL)).all():
            raise ValueError("Invalid pooled record probability")
        log_ratio += p.log() - path.probabilities[i].log()
        if (log_ratio < -1e-8).any():
            raise ValueError("Pooled prefix has less probability than its fine record")
        rho = raw / p[:, None, None]
        _check_density(rho, 16)
    return {"retained": path.final, "pool_all": rho}


def _pooling(model, fit, split):
    if fit == "collision-4q" and split in ("opposite", "pairs"):
        if not isinstance(model, CompactQuADD) or model.system_qubits != 4:
            raise ValueError("Expected a four-qubit Full circuit")
        replay, batch = _four_qubit, 256
    elif fit in ("collision-full-0", "collision-full-1", "collision-full-2") and split in (
            "heldout", "opposite"):
        if type(model) is not QuADD:
            raise ValueError("Expected a two-qubit Full circuit")
        replay, batch = _two_qubit, 32 if split == "heldout" else 128
    else:
        raise ValueError("Unsupported pooling fit or split")
    points = collision.test_queries(model.system_qubits, split)
    partners = pairs.partners(points) if split != "heldout" else {}
    records = {}
    for point in points:
        draws = _draws(point.count, torch.Generator().manual_seed(point.ancilla),
                       torch.Generator().manual_seed(point.outcome))
        parts = [replay(model, point.ket, path)
                 for path in _paths(model, point.ket, draws, batch)]
        scores = {}
        for arm in parts[0]:
            states = torch.cat([part[arm] for part in parts])
            score = collision.evaluate(states, point)
            if partners:
                pairs.add_scores(states, point, score, partners[point.key])
                score["gap"] = score["matching_fidelity"] - score["swapped"]
            scores[arm] = score
        baseline = scores["retained"]["matching_fidelity"]
        for arm, score in scores.items():
            if arm != "retained":
                score["retained_minus_pooled"] = baseline - score["matching_fidelity"]
        records[point.key] = {"samples": point.count, "scores": scores}
    return records


def _attention(model, eta, rho, ket, stage):
    coherent = model.attention(rho, ket, stage)
    dephased = dephase_attention_instrument(coherent, model.reference_count)
    if eta == 1:
        return dephased
    raw = (1 - eta) * coherent.unnormalized + eta * dephased.unnormalized
    return _instrument(raw, coherent.outcomes)


def _dephasing(model, fit, split):
    if fit != "thermal-full" or split != "grid" or type(model) is not QuADD:
        raise ValueError("Fixed index dephasing requires thermal-full on the grid")
    # A shallow view shares the frozen parameters. Override only its attention
    # method (R6 through R2), retaining the Fourier label for feedback.
    view = copy(model)
    records = {}
    for point in thermal.test_queries():
        ket = thermal.query_ket(point.g, point.beta)
        keys = "thermal_control_final_test", point.query_id
        draws = _draws(1024, common.generator("evaluation_latent", *keys),
                       common.generator("evaluation_outcome", *keys))
        scores = {}
        for eta in ETAS:
            view.attention = partial(_attention, model, eta) if eta else model.attention
            paths = _paths(view, ket, draws, 128 if eta else 32)
            states = torch.cat([path.final for path in paths])
            score = thermal.evaluate(states, point)
            if eta:
                score["full_minus_intervention"] = (
                    scores["0.0"]["matching_fidelity"] - score["matching_fidelity"])
            scores[str(eta)] = score
        records[point.query_id] = {"samples": 1024, "scores": scores}
    return records


@torch.no_grad()
def run(model, fit, split, *, mode):
    """Return per-input and equally weighted mean scores for one frozen fit."""
    if model.steps != 6 or model.device.type != "cpu":
        raise ValueError("The interventions require a six-step CPU model")
    if mode == "pooling":
        records = _pooling(model, fit, split)
    elif mode == "dephasing":
        records = _dephasing(model, fit, split)
    else:
        raise ValueError("Expected pooling or dephasing")
    mean = {}
    for arm in next(iter(records.values()))["scores"]:
        # Keep the two signs' spin agreement probabilities separate.
        mean[arm] = common.average(
            {k: v for k, v in row["scores"][arm].items() if not isinstance(v, dict)}
            for row in records.values())
    return {"fit": fit, "split": split, "mode": mode, "mean": mean, "inputs": records}
