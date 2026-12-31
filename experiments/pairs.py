"""Collision matching and phase agreement for Tables 1–3.

Score each generated sample against both targets before discarding it. Only
the per-input records and the query kets are needed to summarize a fixed fit.
The target-draw reference is a separate, optional calculation.
"""
from __future__ import annotations

import math
from statistics import fmean

import numpy as np
import torch

from quadd.metrics import (agreement_probabilities, certified_transport,
                           common_fidelity_ceiling, matching_fidelity)
from quadd.states import REAL, StateEnsemble
from .collision import target_ensemble
from .common import generator


def _groups(points):
    """Return complete pairs in the original numeric order, plus first."""
    grouped = {}
    for point in points:
        label, _, side = point.key.rpartition("_")
        sides = grouped.setdefault(label, {})
        if not label or side not in ("plus", "minus") or side in sides:
            raise ValueError(f"Invalid or repeated pair member {point.key}")
        sides[side] = point
    if not grouped:
        raise ValueError("Expected at least one conjugate pair")
    for label in sorted(grouped):
        sides = grouped[label]
        if len(sides) != 2:
            raise ValueError(f"Incomplete pair {label}")
        p, m = sides["plus"], sides["minus"]
        if p.count != m.count or p.count <= 0 or not torch.equal(p.ket.conj(), m.ket):
            raise ValueError(f"Expected equal sample counts and conjugate inputs for {label}")
        yield label, p, m


def partners(points):
    """Look up the opposite member by key, independent of input file order."""
    result = {}
    for _, p, m in _groups(points):
        result[p.key], result[m.key] = m, p
    return result


@torch.no_grad()
def add_scores(states, point, scores, partner):
    """Extend collision.evaluate's scores in place using the very same draws."""
    if len(states) != point.count or not torch.equal(point.ket.conj(), partner.ket):
        raise ValueError(f"Inconsistent paired sample for {point.key}")
    weights = torch.full((len(states),), 1 / len(states), dtype=REAL, device=states.device)
    law = StateEnsemble(states, weights)
    scores["swapped"] = matching_fidelity(law, target_ensemble(partner.ket))
    if point.key.startswith("phase_"):
        scores["target_agreement"] = agreement_probabilities(target_ensemble(point.ket))


def _panel(points, split):
    groups = list(_groups(points))
    dim = groups[0][1].ket.numel()
    if dim not in (4, 16) or any(p.ket.numel() != dim for _, p, _ in groups):
        raise ValueError("Expected a single system size of two or four qubits")
    n = dim.bit_length() - 1
    if split == "opposite":
        labels = ["phase_pi_2" if n == 2 else "phase"]
        count = 2048
    elif split == "pairs":
        prefix = "haar" if n == 2 else "pair"
        labels = [f"{prefix}_{i:03d}" for i in range(32)]
        count = 512
    else:
        raise ValueError("Paired scores require the opposite or pairs split")
    if [key for key, _, _ in groups] != labels or any(p.count != count for _, p, _ in groups):
        raise ValueError(f"Expected the complete {n}-qubit {split} split, {count} samples per input")
    return n, groups, count


def _phase_agreement(plus, minus):
    # Take absolute errors separately at each phase before averaging.
    result = {}
    for name in plus["agreement"]:
        p, m = (100 * row["agreement"][name]["agreement_same"] for row in (plus, minus))
        tp, tm = (100 * row["target_agreement"][name]["agreement_same"] for row in (plus, minus))
        result[name] = dict(plus_pct=p, minus_pct=m, target_plus_pct=tp, target_minus_pct=tm,
                            agreement_mae_pp=(abs(p - tp) + abs(m - tm)) / 2)
    return result


def summarize(records, points, *, fit, split):
    """Report equal-weight pair means, strict counts and panel-specific uncertainty."""
    n, groups, count = _panel(points, split)
    if not fit.startswith("collision-") or (fit == "collision-4q") != (n == 4):
        raise ValueError("Fit and input size disagree")
    if set(records) != {q.key for _, p, m in groups for q in (p, m)}:
        raise ValueError("Records must cover exactly the paired inputs")
    rows = {}
    for label, p, m in groups:
        if any(records[q.key]["samples"] != count for q in (p, m)):
            raise ValueError(f"Unexpected sample count for {label}")
        plus, minus = (records[q.key]["scores"] for q in (p, m))
        pp, pm = plus["matching_fidelity"], plus["swapped"]
        mp, mm = minus["swapped"], minus["matching_fidelity"]
        score, swapped = (pp + mm) / 2, (pm + mp) / 2
        ceiling = common_fidelity_ceiling(target_ensemble(p.ket), target_ensemble(m.ket))
        rows[label] = dict(score=score, swapped=swapped, gap=score - swapped,
                           F_common=ceiling, both_own=bool(pp > pm and mm > mp),
                           above_common=bool(score > ceiling))

    result = {k: fmean(row[k] for row in rows.values())
              for k in ("score", "swapped", "gap", "F_common")}
    result.update(n_pairs=len(rows), n_per_input=count, per_pair=rows,
                  both_own=sum(r["both_own"] for r in rows.values()),
                  above_common=sum(r["above_common"] for r in rows.values()))
    if split == "opposite":
        _, p, m = groups[0]
        lower = result["score"] - math.sqrt(math.log(20) / (4 * count))
        result.update(score_lower95=lower, lower95_above_common=lower > result["F_common"],
                      agreement=_phase_agreement(records[p.key]["scores"], records[m.key]["scores"]))
    else:
        # One index moves both signs and all four entries of the score matrix.
        seed = ([44001, 3, 1] if n == 2 else
                generator("environment_4q_eval_v1", "bootstrap", "pair",
                          seed=20261223).initial_seed())
        draws = 10_000
        gaps = np.asarray([row["gap"] for row in rows.values()])
        indices = np.random.default_rng(seed).integers(len(rows), size=(draws, len(rows)))
        result.update(gap_ci95=np.quantile(gaps[indices].mean(1), [.025, .975]).tolist(),
                      bootstrap=dict(unit="pair", draws=draws, seed=seed,
                                     method="percentile", rng="numpy.default_rng"))
    return result


def _target_scores(target, count, repeats, seed):
    # Each count vector represents a sample with repeated copies of its atoms.
    states = target.states.detach().cpu().numpy()
    weights = target.weights.detach().cpu().numpy()
    weights = weights / sum(weights)
    cost = np.clip(1 - np.einsum("aij,bji->ab", states, states).real, 0., 1.)
    rng = np.random.Generator(np.random.PCG64(seed))
    counts = rng.multinomial(count, weights, size=repeats)
    return np.array([1 - certified_transport(cost, c / count, weights)["value"] for c in counts])


@torch.no_grad()
def target_reference(points):
    """Table 2(b) Target draws, using collision.test_queries(n, "pairs").

    Draw 512 outcomes at each exact target 100 times. In each repetition,
    compare the two-sign score with each pair's own common-output ceiling.
    This calculation uses no fitted model and is never run by summarize().
    """
    n, groups, count = _panel(points, "pairs")
    repeats, seed = 100, 20261224
    scores = np.empty((len(groups), repeats))
    ceilings = np.empty(len(groups))
    for i, (_, p, m) in enumerate(groups):
        targets = target_ensemble(p.ket), target_ensemble(m.ket)
        ceilings[i] = common_fidelity_ceiling(*targets)
        sides = [_target_scores(target, count, repeats, [seed, n, i, j])
                 for j, target in enumerate(targets)]
        scores[i] = (sides[0] + sides[1]) / 2
    means = scores.mean(axis=0)
    above = (scores > ceilings[:, None]).sum(axis=0)
    return dict(n=n, n_pairs=len(groups), n_per_input=count, repeats=repeats,
                rng="PCG64", seed=seed, seed_order=["seed", "n", "pair_index", "side_index"],
                sides=["plus", "minus"], score=float(means.mean()), above_common=float(above.mean()),
                per_repeat=dict(score=means.tolist(), above_common=above.tolist()))
