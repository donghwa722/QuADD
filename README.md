# QuADD

**Quantum denoising diffusion with quantum attention**

Donghwa Ji, Minchan Yun, Beomjoon Kim, Jongrok Jeong and Wooyeong Song

Given a quantum input, Quantum Attention for Denoising Diffusion (QuADD) samples from a learned distribution of output states. Our main experiment asks whether QuADD can reproduce different ensembles with the same mean state for inputs it never saw during training.

[Model](quadd/model.py) · [Experiment guide](docs/experiments.md) · [Settings and seeds](docs/protocol.md) · [Results](results/)

## Start here

| Goal | What you need |
|---|---|
| [Read the five tables](#find-the-code-and-data) | A browser or CSV viewer |
| [Check the saved results](#inspect-the-paper-results) | Python 3.12, standard library only |
| [Generate samples](#evaluate-a-saved-fit) | [Python environment](#installation) and a CPU |
| [Compare models](docs/experiments.md#model-comparisons) or [train a new model](docs/experiments.md#training) | The same environment and a [C++17 compiler](docs/protocol.md#four-qubit-implementation) for four-qubit training |

## Inspect the paper results

Open [Table 2](results/table-02.csv) or run these commands from the repository root to check the distributed files and print the table from [saved scores](data/scores.json). The [per-input data](docs/experiments.md#recorded-numerical-data) let you check Tables 2b, 4 and 5 without running a model.

```sh
python3.12 scripts/verify.py
python3.12 scripts/tables.py --table 2
```

In the first row, two-qubit Run 0 scores 0.8795 against the intended targets and 0.4290 when the targets are swapped. The 95% lower bound on the first score is 0.8604. It exceeds `F_common` = 0.8258, the best score achievable by returning the same ensemble for both inputs.

## Installation

Run these commands in a macOS or Linux shell from the repository root. We tested Python 3.12.2 on Apple silicon.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
# Linux only, to avoid downloading GPU libraries
if [ "$(uname -s)" = Linux ]; then
  python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
fi
python -m pip install -r requirements.txt
python -m pip check
```

## Optional tests

```sh
python -m unittest discover -s tests
```

The default tests check the command line, weights, losses and reported statistics without training or sampling. Four [C++ tests](docs/protocol.md#four-qubit-implementation) are skipped by default. [GitHub Actions](.github/workflows/verify.yml) runs them only when you start the workflow manually.

## Evaluate a saved fit

Generate 2,048 samples for each of the two opposite phases in the first row of Table 2. Each sample uses six copies of the input, one per denoising step.

```sh
python -m experiments evaluate collision-full-0 --split opposite
```

Open `runs/collision-full-0-opposite-paper.json` and compare `paired.score` and `paired.swapped` with the table. See the [experiment guide](docs/experiments.md#evaluation-commands) to preview commands, change inputs or interpret other fields.

## Find the code and data

| Paper | Implementation | Results |
|---|---|---|
| 2 · Model | [Reverse process](quadd/model.py), [attention](quadd/attention.py), [gates](quadd/gates.py), [losses](quadd/losses.py) | [Parameters](data/weights/index.json) |
| 3.1–3.3 · Monitored collisions | [Collision task](experiments/collision.py), [paired scores](experiments/pairs.py), [prediction](experiments/prediction.py) | [Table 1](results/table-01.csv), [Table 2](results/table-02.csv), [Brier scores](results/collision-prediction.json) |
| 3.4 · Comparisons | [Controls](quadd/controls.py), [pooling](experiments/interventions.py), [comparison](experiments/compare.py), [Direct](quadd/direct.py) | [Table 3](results/table-03.csv), [Haar scores](results/collision-haar-fidelity.csv), [Direct comparison](results/supplement-direct.csv) |
| 4.1 · Thermal ensembles | [Thermal task](experiments/thermal.py), [index dephasing](experiments/interventions.py) | [Table 4](results/table-04.csv), [dephasing sweep](results/thermal-intervention.json) |
| 4.2 · Correlated dephasing | [Dephasing task](experiments/dephasing.py) | [Table 5](results/table-05.csv) |

The [figure index](docs/protocol.md#recorded-numerical-data) links to the underlying data. We include [two reference paths](docs/protocol.md#validation-scope) for testing. Full trajectories, optimizer histories and training pools are excluded.

## License and citation

| Material | License |
|---|---|
| Source code and documentation | [MIT](LICENSE) |
| Inputs, fitted weights, reference paths and results in `data/` and `results/` | [CC BY 4.0](LICENSE-DATA.md) |

See [CITATION.cff](CITATION.cff) for the software citation and [the data license](LICENSE-DATA.md#suggested-attribution) for a suggested credit line.
