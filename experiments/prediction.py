"""Section 3.2. Predict a second Pauli outcome on a copy of the same state."""
from itertools import product

import numpy as np
import torch

from quadd.states import REAL, StateEnsemble
from .collision import target_ensemble
from .common import average


_PAULI = {"I": np.eye(2), "X": [[0, 1], [1, 0]], "Y": [[0, -1j], [1j, 0]],
          "Z": np.diag([1, -1])}
_WORDS = [a + b for a, b in product("IXYZ", repeat=2) if a + b != "II"]
_OPERATORS = np.stack([np.kron(_PAULI[a], _PAULI[b]) for a, b in _WORDS])
# Leave out the phase example in both orders.
SETTINGS = tuple((p, r) for p in _WORDS for r in _WORDS
                 if p != r and {p, r} != {"XX", "XZ"})
_FIRST, _SECOND = np.array([(_WORDS.index(p), _WORDS.index(r)) for p, r in SETTINGS]).T


def _joint(ensemble):
    """Return J[setting, u, v] with outcomes ordered as (-1, +1)."""
    rho = ensemble.states.detach().cpu().resolve_conj().numpy()
    weights = ensemble.weights.detach().cpu().numpy()
    values = np.einsum("nij,kji->nk", rho, _OPERATORS).real.clip(-1, 1)
    born = np.stack((1 - values, 1 + values), axis=-1) / 2
    # Multiply probabilities within each state before averaging over states.
    joint = np.einsum("n,npu,nrv->pruv", weights, born, born, optimize=True)
    return joint[_FIRST, _SECOND]


def _conditional(joint):
    """Forecast V=+1 given U. Use 1/2 when the first outcome has zero mass."""
    mass = joint.sum(axis=2)
    return np.divide(joint[:, :, 1], mass, out=np.full_like(mass, 0.5), where=mass > 0)


@torch.no_grad()
def score(states, point):
    """Expected Brier scores averaged over 208 settings at one two-qubit input."""
    if point.ket.shape != (4,) or states.shape != (point.count, 4, 4) or not point.count:
        raise ValueError("expected one two-qubit density matrix per recorded sample")
    weights = torch.full((point.count,), 1 / point.count, dtype=REAL, device=states.device)
    generated = _joint(StateEnsemble(states, weights))
    truth = _joint(target_ensemble(point.ket))
    other = _joint(target_ensemble(point.ket.conj()))

    def brier(forecast):
        error = truth[:, :, 0] * forecast**2 + truth[:, :, 1] * (1 - forecast)**2
        return float(error.sum(axis=1).mean())

    # The mean-state forecast ignores U. The common predictor mixes the two
    # exact joint laws with equal weights before conditioning on U.
    return {
        "mean_state": brier(generated[:, :, 1].sum(axis=1, keepdims=True)),
        "conditioned": brier(_conditional(generated)),
        "pair_common": brier(_conditional((truth + other) / 2)),
    }


def summarize(records):
    """Average both inputs of each conjugate pair before comparing predictors."""
    names = sorted({key.rsplit("_", 1)[0] for key in records})
    if not names or set(records) != {f"{name}_{s}" for name in names for s in ("plus", "minus")}:
        raise ValueError("expected complete plus/minus input pairs")
    pairs = {name: average(records[f"{name}_{s}"]["prediction"] for s in ("plus", "minus"))
             for name in names}
    return {
        "settings_per_input": len(SETTINGS),
        "mean": average(pairs.values()),
        "pairs_beating_common": sum(p["conditioned"] < p["pair_common"] for p in pairs.values()),
        "pairs_improved": sum(p["conditioned"] < p["mean_state"] for p in pairs.values()),
        "pairs": pairs,
    }
