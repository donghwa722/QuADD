"""Train or evaluate a single paper configuration from the repository root."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "data" / "weights" / "index.json"


def splits(name):
    if name == "direct":
        return ("additional",)
    if name == "collision-4q":
        return ("opposite", "pairs", "heldout")
    if name.startswith("collision-"):
        return ("opposite", "pairs", "heldout", "phase", "additional")
    if name.startswith("thermal-"):
        return ("grid", "additional")
    return ("grid",)


def intervention_splits(name, mode):
    if mode == "pooling":
        if name == "collision-4q":
            return ("opposite", "pairs")
        if name.startswith("collision-full-"):
            return ("heldout", "opposite")
    if mode == "dephasing" and name == "thermal-full":
        return ("grid",)
    return ()


def main(argv=None):
    # Listing and previewing a job need only the standard library.
    fits = json.loads(INDEX.read_text(encoding="utf-8"))["fits"]
    fits["direct"] = {"schema": "Direct", "seed": 0}
    parser = argparse.ArgumentParser(prog="python -m experiments", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show fit IDs, initializations and evaluation sets")
    train = commands.add_parser("train", help="train a new fit from its paper initialization")
    evaluate = commands.add_parser("evaluate", help="generate samples and score each input")
    for action in (train, evaluate):
        action.add_argument("fit", metavar="FIT", help="configuration ID from the list command")
        action.add_argument("--dry-run", action="store_true",
                            help="print the plan without any model, input or output access")
        action.add_argument("--out", type=Path, help="new output file (default under runs/)")
    evaluate.add_argument("--split", help="test set (default is the first set shown by list)")
    evaluate.add_argument("--weights", type=Path, help="NPZ created by train for this fit ID")
    evaluate.add_argument("--intervention", choices=("pooling", "dephasing"),
                          help="pool query records or dephase the index at fixed weights")
    evaluate.add_argument("--accelerated", action="store_true",
                          help="use the compiled CPU backend for collision-4q")
    args = parser.parse_args(argv)

    if args.command == "list":
        print(f"{'FIT':<24} {'CIRCUIT':<18} {'SEED':>6}  TEST SETS")
        for name, spec in fits.items():
            print(f"{name:<24} {spec['schema']:<18} {spec['seed']:>6}  {', '.join(splits(name))}")
        return
    if args.fit not in fits:
        parser.error("Unknown fit. Run 'python -m experiments list' to see valid IDs.")
    fit = fits[args.fit]
    print(f"{args.command} {args.fit} · {fit['schema']} · seed {fit['seed']}")
    if args.command == "train":
        default = f"{args.fit}.npz"
        if args.fit == "direct":
            print("16 inputs, 800 updates")
        else:
            updates = {"collision": 1000, "thermal": 1200, "dephasing": 500}
            count = updates[args.fit.split('-')[0]]
            print(f"16 inputs, R6 through R1, {count} updates per step")
        if args.fit == "collision-4q":
            print("Four-qubit training uses the compiled CPU extension and eight workers.")
    else:
        choices = (intervention_splits(args.fit, args.intervention)
                   if args.intervention else splits(args.fit))
        if not choices:
            parser.error(f"{args.intervention} is not supported for {args.fit}")
        if args.split is None:
            args.split = choices[0]
        if args.split not in choices:
            parser.error(f"Valid test sets for {args.fit} are {', '.join(choices)}")
        if args.accelerated and args.fit != "collision-4q":
            parser.error("--accelerated requires collision-4q")
        source = "local" if args.weights else "paper"
        suffix = f"-{args.intervention}" if args.intervention else ""
        default = f"{args.fit}-{args.split}{suffix}-{source}.json"
        print(f"Test set {args.split} · weights {args.weights or 'distributed with the paper'}")
        if args.intervention:
            print(f"Fixed-weight intervention · {args.intervention}")
        elif args.split in ("opposite", "pairs"):
            print("Paired scores and " + ("agreement probabilities" if args.split == "opposite"
                                         else "a 10,000-resample pair bootstrap"))
            if args.fit == "collision-full-0" and args.split == "pairs":
                print("Brier scores for 208 measurement settings per input")
        if args.fit == "collision-4q":
            print("Compiled CPU backend" if args.accelerated else "Compact PyTorch backend")

    output = args.out or Path("runs") / default
    if output.suffix != Path(default).suffix:
        parser.error(f"Output filename must end in {Path(default).suffix}")
    print(f"Output {output}", flush=True)
    if args.dry_run:
        return
    if output.exists() or output.is_symlink():
        parser.error(f"{output} already exists. Choose a new file with --out.")
    if args.command == "evaluate" and args.weights and not args.weights.is_file():
        parser.error(f"Missing weights file {args.weights}")

    from . import runner
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "train":
        runner.train(args.fit, output)
    else:
        runner.evaluate(args.fit, args.split, output, args.weights, args.accelerated,
                        intervention=args.intervention)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
