"""Build Table 3 from saved evaluations of the six fitted collision circuits."""
import argparse
import json
import re
from pathlib import Path
from statistics import fmean

import numpy as np

INDEX = Path(__file__).resolve().parents[1] / "data" / "weights" / "index.json"
HAAR = tuple(f"environment_{i:03d}" for i in range(64))
PHASES = ("phase_pi_2_plus", "phase_pi_2_minus")
ARMS = ("Full", "Bypass")


def _valid_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _read(runs, fit, source, split, keys, count):
    path = runs / f"{fit}-{split}-{source}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    identity = (data["fit"], data["split"], data["weights_source"])
    if identity != (fit, split, source) or data.get("mode"):
        raise ValueError(f"Unexpected evaluation in {path}")
    records = data["inputs"]
    if set(records) != set(keys) or any(row["samples"] != count for row in records.values()):
        raise ValueError(f"Expected {len(keys)} inputs with {count} samples each in {path}")
    if not _valid_digest(data.get("pairing_sha256")):
        raise ValueError(f"Missing or invalid pairing_sha256 in {path}. "
                         "Use the current 'python -m experiments evaluate' to save fresh "
                         "evaluations in a new directory.")
    return data


def _contrast(scores):
    # Move all six fitted values with the same Haar input in each resample.
    def per_input(arm):
        return np.array([fmean(values) for values in zip(*scores[arm], strict=True)])

    diff = per_input("Full") - per_input("Bypass")
    seed, draws = 20261222, 10_000
    indices = np.random.default_rng(seed).integers(len(diff), size=(draws, len(diff)))
    interval = np.quantile(diff[indices].mean(axis=1), [.025, .975]).tolist()
    return dict(metric="haar_fidelity", contrast="Full minus Bypass", mean=fmean(diff),
                ci95=interval, unit="paired Haar input", queries=len(diff),
                bootstrap_seed=seed, reps=draws, method="percentile")


def compare(runs, source="paper"):
    """Check each fit's weights across splits and each split's draws across fits."""
    if source not in ("paper", "local"):
        raise ValueError("Expected paper or local weights")
    index = json.loads(INDEX.read_text(encoding="utf-8"))["fits"]
    hashes, pairings, rows = {}, {}, []
    scores = {arm: [] for arm in ARMS}
    target = None
    for run in range(3):
        for arm in ARMS:
            fit = f"collision-{arm.lower()}-{run}"
            haar = _read(runs, fit, source, "additional", HAAR, 512)
            phase = _read(runs, fit, source, "opposite", PHASES, 2048)
            digest = haar["weights_sha256"]
            if not _valid_digest(digest) or digest != phase["weights_sha256"]:
                raise ValueError(f"Inconsistent weights across splits for {fit}")
            if source == "paper" and digest != index[fit]["sha256"]:
                raise ValueError(f"Unexpected paper weights for {fit}")
            hashes[fit] = digest
            for evaluation in (haar, phase):
                split, pairing = evaluation["split"], evaluation["pairing_sha256"]
                if pairings.setdefault(split, pairing) != pairing:
                    raise ValueError("Input states or random streams differ across fits "
                                     f"for {fit} on {split}")

            values = [haar["inputs"][key]["scores"]["matching_fidelity"] for key in HAAR]
            scores[arm].append(values)
            paired = phase["paired"]
            agreement = paired["agreement"]["XX_XZ"]
            exact = {k: agreement["target_" + k] for k in ("plus_pct", "minus_pct")}
            if target is not None and exact != target:
                raise ValueError(f"Phase targets differ across fits for {fit}")
            target = exact
            rows.append(dict(run=run, model=arm, haar_fidelity=fmean(values),
                             phase_gap=paired["gap"], plus_pct=agreement["plus_pct"],
                             minus_pct=agreement["minus_pct"],
                             agreement_mae_pp=agreement["agreement_mae_pp"]))

    for arm in ARMS:
        fits = [row for row in rows if row["model"] == arm]
        means = {k: fmean(row[k] for row in fits) for k in fits[0] if k not in ("run", "model")}
        rows.append(dict(run="Mean", model=arm, **means))
    return dict(weights_source=source, weights_sha256=hashes, pairing_sha256=pairings,
                target=target, rows=rows, primary=_contrast(scores))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="evaluation directory")
    parser.add_argument("--source", choices=("paper", "local"), default="paper")
    parser.add_argument("--out", type=Path, help="new JSON file (default stdout)")
    args = parser.parse_args(argv)
    if args.out and (args.out.exists() or args.out.is_symlink()):
        parser.error(f"{args.out} already exists. Choose a new file with --out.")
    try:
        text = json.dumps(compare(args.runs, args.source), allow_nan=False, indent=2)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
        else:
            print(text)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
