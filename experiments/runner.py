"""Execute one experiment. Paper weights and recorded results are read-only."""
from hashlib import sha256
import json

import numpy as np
import torch

from quadd import build_model, direct, load_direct, load_model
from quadd.parameters import WEIGHTS
from . import collision, common, dephasing, interventions, pairs, prediction, thermal


def _task(name):
    if name == "direct" or name.startswith("collision-"):
        return collision
    if name.startswith("thermal-"):
        return thermal
    if name.startswith("dephasing-"):
        return dephasing
    raise ValueError(f"Unknown experiment {name}")


def _progress(stage, update, loss):
    if update == 1 or update % 100 == 0:
        print(f"R{stage}  update {update}  loss {loss:.6g}", flush=True)


def train(name, output):
    """Fit from scratch and save just the model, without optimizer or pool data."""
    torch.set_num_threads(1)
    if name == "direct":
        queries = tuple(collision.training_queries().values())
        targets = [collision.target_ensemble(q) for q in queries]
        operator, history = direct.fit(queries, targets)
        print(f"Final loss {history[-1]['value']:.6g}")
        arrays = {"operator": operator.cpu().numpy()}
    else:
        model = build_model(name, accelerated=name == "collision-4q")
        _task(name).train(model, on_update=_progress)
        state = model.state_dict()
        extra = state.pop("_extra_state")
        arrays = {key: tensor.detach().cpu().numpy() for key, tensor in state.items()}
        arrays["_extra_state"] = json.dumps(extra, allow_nan=False)
    with output.open("xb") as stream:
        np.savez_compressed(stream, fit_id=name, **arrays)


def _restore(name, weights, accelerated):
    """Use the distributed fit by default or the explicit output of train."""
    if weights is None:
        return load_direct() if name == "direct" else load_model(name, accelerated=accelerated)
    with np.load(weights, allow_pickle=False) as data:
        if "fit_id" not in data or data["fit_id"].item() != name:
            raise ValueError(f"Expected a local training archive for {name}")
        if name == "direct":
            return torch.from_numpy(data["operator"])
        state = {key: torch.from_numpy(data[key]) for key in data.files
                 if key not in ("fit_id", "_extra_state")}
        state["_extra_state"] = json.loads(data["_extra_state"].item())
    model = build_model(name, accelerated=accelerated)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def _points(task, name, split):
    if task is collision:
        return collision.test_queries(4 if name == "collision-4q" else 2, split)
    return task.additional_queries() if split == "additional" else task.test_queries()


def _direct_sample(operator, point):
    # The one-copy comparator shares the first outcome draw of each trajectory.
    stream = torch.Generator().manual_seed(point.outcome)
    uniforms = torch.rand((6, point.count), dtype=torch.float64, generator=stream)
    return direct.sample(operator, point.ket, uniforms[0])


def score_input(task, point, states, *, partner=None, predict=False):
    """Use one batch of output states for every metric at this input."""
    record = {"samples": len(states), "scores": task.evaluate(states, point)}
    if partner is not None:
        pairs.add_scores(states, point, record["scores"], partner)
    if predict:
        record["prediction"] = prediction.score(states, point)
    return record


def summarize(name, split, points, records):
    """Average scalars over inputs and keep signed comparisons separate."""
    mean = common.average({k: v for k, v in row["scores"].items() if not isinstance(v, dict)}
                          for row in records.values())
    result = {"fit": name, "split": split, "mean": mean, "inputs": records}
    if split in ("opposite", "pairs"):
        result["paired"] = pairs.summarize(records, points, fit=name, split=split)
    if name == "collision-full-0" and split == "pairs":
        result["prediction"] = prediction.summarize(records)
    return result


def _draw_digest(point, ancilla_kets, uniforms):
    """Bind a Table 3 input and both seeds to the actual pre-batch draws."""
    identity = [point.key, point.count, point.ancilla, point.outcome]
    digest = sha256(json.dumps(identity, separators=(",", ":")).encode())
    for tensor in (point.ket, ancilla_kets, uniforms):
        array = tensor.numpy(force=True)
        digest.update(json.dumps([array.dtype.str, array.shape]).encode())
        digest.update(array.tobytes())
    return digest.digest()


def _standard(model, name, split):
    task = _task(name)
    points = _points(task, name, split)
    partners = pairs.partners(points) if split in ("opposite", "pairs") else {}
    predict = name == "collision-full-0" and split == "pairs"
    table3 = (name.startswith(("collision-full-", "collision-bypass-"))
              and split in ("additional", "opposite"))
    draws = {}
    records = {}
    for index, point in enumerate(points, 1):
        key = point.key if task is collision else point.query_id
        print(f"[{index}/{len(points)}] {key}", flush=True)
        if table3:
            def on_draws(ancilla_kets, uniforms):
                draws[key] = _draw_digest(point, ancilla_kets, uniforms)

            states = collision.generate(model, point, on_draws=on_draws)
        elif name == "direct":
            states = _direct_sample(model, point)
        else:
            states = task.generate(model, point)
        records[key] = score_input(task, point, states, partner=partners.get(key), predict=predict)
    result = summarize(name, split, points, records)
    if table3:
        # The comparison aligns inputs by key, independent of JSON iteration order.
        result["pairing_sha256"] = sha256(b"".join(draws[k] for k in sorted(records))).hexdigest()
    return result


@torch.no_grad()
def evaluate(name, split, output, weights=None, accelerated=False, *, intervention=None):
    """Evaluate a frozen fit and record the identity of its parameter file."""
    torch.set_num_threads(1)
    model = _restore(name, weights, accelerated)
    if weights is None:
        index = json.loads((WEIGHTS / "index.json").read_text(encoding="utf-8"))
        digest = (index["direct"] if name == "direct" else index["fits"][name])["sha256"]
    else:
        digest = sha256(weights.read_bytes()).hexdigest()
    if intervention:
        result = interventions.run(model, name, split, mode=intervention)
    else:
        result = _standard(model, name, split)
    result.update(weights=weights.name if weights else "paper",
                  weights_source="local" if weights else "paper", weights_sha256=digest)
    payload = json.dumps(result, indent=2, allow_nan=False)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(json.dumps(result["mean"], indent=2))
