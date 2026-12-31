# Run QuADD experiments

Run commands from the repository root with Python 3.12. You can read the saved tables and preview commands before [installing dependencies](../README.md#installation).

Keep new outputs outside `data/` and `results/`. The [file check](../scripts/verify.py) expects exactly the distributed files in those directories.

[Saved results](#recorded-numerical-data) · [Evaluation](#evaluation-commands) · [Inputs](#choose-another-model-or-split) · [Comparisons](#model-comparisons) · [Training](#training)

## Recorded numerical data

Open the [paper tables](../README.md#find-the-code-and-data) or [figure data](protocol.md#recorded-numerical-data). To print a table from [archived scores](../data/scores.json), run `python3.12 scripts/tables.py --table 2` with a number from 1 to 5. To export the five tables and three supplements, use `python3.12 scripts/tables.py --out recovered-tables` with a new directory name.

The following four CSVs contain the original observations behind the summaries. Read them directly from `results/`.

| Paper | File | One row per |
|---|---|---|
| Table 2b | [Full scores](../results/table-02b-pairs.csv) | Conjugate pair and run, 32 pairs per run |
| Table 2b | [Target draws](../results/table-02b-target-draws.csv) | Pair and repetition, 100 repetitions per pair |
| Table 4 | [Thermal grid](../results/table-04-grid.csv) | Model, field `g` and inverse temperature `beta` |
| Table 5 | [Dephasing grid](../results/table-05-grid.csv) | Model and noise setting |

<details>
<summary>Read the scores and recover the table means</summary>

For Table 2b, group Full by `n` and `run`. The first sign identifies the input used for generation and the second selects the target. For example, `F_pm` compares the ensemble generated for the plus input with the minus target. Average `score` and `gap` across pairs and sum `both_own` and `above_common`.

For target draws, average `F_pp` and `F_mm` within each row. Count scores strictly above `F_common` per size and repetition before averaging counts over repetitions.

For Tables 4 and 5, match Full and Bypass by `query_id`. Average each `*_abs_error` column over the 25 settings per model to get the corresponding MAE. Probability errors use a 0–1 scale. The `purity` column gives the mean purity of individual samples.

</details>

## Evaluation commands

A **fit ID** selects a trained circuit and its initialization. A **split** selects the inputs. These commands list the 17 fits and preview the evaluation for the first row of Table 2 without loading weights or writing files.

```sh
python3.12 -m experiments list
python3.12 -m experiments evaluate collision-full-0 --split opposite --dry-run
```

Activate the [environment](../README.md#installation) and remove `--dry-run` to [generate the samples](../README.md#evaluate-a-saved-fit). The command writes scores and counts to `runs/collision-full-0-opposite-paper.json`.

| JSON field | Meaning |
|---|---|
| `paired.score` and `paired.swapped` | Matching fidelity for the intended and exchanged targets |
| `paired.gap` | Correct score minus swapped score |
| `paired.score_lower95` and `paired.F_common` | Lower confidence bound and common-output ceiling |
| `paired.agreement.XX_XZ` | Spin agreement in percent for each phase |
| `inputs` | Scores and sample count for each input |

<details>
<summary>Keep individual states in Python</summary>

Stop at the first print to inspect the circuit and inputs without sampling. The last two lines generate and score the positive phase only. For custom inputs, normalize kets in double precision. The squared norm must be within `1e-12` of one.

```python
import torch
from quadd import load_model
from experiments import collision

torch.set_num_threads(1)
model = load_model("collision-full-0")
plus, minus = collision.test_queries(2, "opposite")
print(model.steps, plus.key, minus.key)

states = collision.generate(model, plus)
print(collision.evaluate(states, plus))
```

</details>

### Choose another model or split

Use `python -m experiments evaluate FIT --split SPLIT`. If you omit `--split`, standard evaluation uses the first split shown by `python -m experiments list`.

| Task | Split | Inputs | Samples per input | Result |
|---|---|---:|---:|---|
| Collision, 2 or 4 qubits | `opposite` | 2 phases | 2,048 | [Table 1](../results/table-01.csv), [Table 2a](../results/table-02.csv) |
| Collision, 2 or 4 qubits | `pairs` | 32 pairs | 512 | [Table 2b](../results/table-02.csv) |
| Collision, 2 or 4 qubits | `heldout` | 16 states | 256 | Fig. 6b uses 2-qubit pooling |
| Collision, 2 qubits | `phase` | 9 phases | 256 | Fig. 4a, mean concurrence per input |
| Collision, 2 qubits | `additional` | 64 states | 512 | [Table 3](../results/table-03.csv), [Direct](../results/supplement-direct.csv) |
| Thermal | `grid` | 25 settings | 1,024 | [Table 4](../results/table-04.csv), Fig. 7 |
| Thermal | `additional` | 64 settings | 512 | Fig. 8 |
| Dephasing | `grid` | 25 settings | 512 | [Table 5](../results/table-05.csv), Fig. 9 |

- **Pairs.** Read `paired.gap_ci95`, `paired.both_own` and `paired.above_common`. Only `collision-full-0` on `pairs` writes Brier scores under `prediction`. The two target rows use a [separate reference calculation](protocol.md#outcomes-and-scores).
- **Other splits.** Read averaged scores under `mean`, such as `matching_fidelity` for Direct, `heat_capacity_mae` for thermal or `conditional_wrong_probability_mae` on a 0–1 scale for dephasing.

## Model comparisons

These models were trained separately. Replace `R` with 0, 1 or 2 and compare models on the same split and run.

| Model | Fit ID | What changes |
|---|---|---|
| Full | `collision-full-R`, `collision-4q`, `thermal-full`, `dephasing-full` | QuADD with attention, feedback and query readout |
| Bypass | `collision-bypass-R`, `thermal-bypass`, `dephasing-bypass` | Removes attention and feedback, keeps query readout |
| Traced Q | `collision-traced-R` | Traces out the query at every step |
| Dephased | `thermal-dephased` | Removes index coherence before Fourier readout |
| Deep Bypass | `thermal-deep-bypass` | Adds denoiser layers to Bypass |
| Direct | `direct` | Uses a one-copy instrument with four outcomes. Evaluated only on the two-qubit `additional` split. |

<details>
<summary>Rebuild Table 3 from new evaluations</summary>

Evaluate `collision-full-R` and `collision-bypass-R` for all three runs on `opposite` and `additional`. Keep the 12 default filenames and use the same weights for both splits of each fit.

```sh
python -m experiments.compare --runs runs --source paper --out runs/table-03.json
```

The comparison checks weight hashes across splits. Within each split, all six evaluations must share the same input states, seeds, ancilla states and outcome draws. Older JSON files without `pairing_sha256` require fresh evaluations for this command.

For local weights, use `--source local` and a fresh output path. To view the original table without sampling, open [Table 3](../results/table-03.csv).

</details>

To study a change **without retraining**, keep the Full weights fixed. Use `pooling` to average over query outcomes or `dephasing` to vary index coherence.

```sh
python -m experiments evaluate collision-full-0 --split heldout --intervention pooling
python -m experiments evaluate thermal-full --split grid --intervention dephasing
```

The filename includes the intervention. Read `mean` or `inputs` for each [variant](protocol.md#fixed-weight-interventions).

## Training

Training uses all 16 inputs from the first update and can take hours. Preview the [budget](protocol.md#training), train from the recorded initialization and evaluate the resulting weights.

```sh
python -m experiments train collision-full-0 --dry-run
python -m experiments train collision-full-0
python -m experiments evaluate collision-full-0 --split opposite --weights runs/collision-full-0.npz
```

The last command writes `runs/collision-full-0-opposite-local.json`. The NPZ must match the fit ID. The default output suffix is `-paper.json` for distributed weights and `-local.json` for your own weights. If an output already exists, pass a new path with `--out`. Use `.npz` for training and `.json` for evaluation.

Four-qubit training requires the [C++ extension](protocol.md#four-qubit-implementation). Evaluation uses PyTorch unless you pass `--accelerated` for `collision-4q`.

## Validation scope

The [file check](../scripts/verify.py) verifies the distributed files and eight CSV exports without running a model. See [implementation checks](protocol.md#validation-scope) for the separate comparisons with the original code.
