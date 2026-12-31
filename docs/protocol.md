# Experiment settings

[Commands](experiments.md) · [Inputs](#inputs-and-sampling) · [Figure data](#recorded-numerical-data) · [Comparisons](experiments.md#model-comparisons) · [C++](#four-qubit-implementation)

## Training

Train diffusion models from R6 to R1, resetting Adam at 0.003 and freezing completed steps. Each update draws 8 of 128 state–ancilla pairs without replacement per input across all 16 inputs. Refresh pools between steps and every 40 updates for dephasing.

| Task | Updates/step | Support | Concurrence | Moments | Response |
|---|---:|---:|---:|---:|---:|
| [Collision](../experiments/collision.py), 2 qubits | 1,000 | 0.1 | 0.5 | 0 | 0 |
| Collision, 4 qubits | 1,000 | 0.1 | 0 | 0 | 0 |
| [Thermal](../experiments/thermal.py) | 1,200 | 0.1 | 0 | 1 | 1 |
| [Dephasing](../experiments/dephasing.py) | 500 | 0 | 0 | 4 | 1 |

The last four columns give [loss weights](../quadd/losses.py). Squared MMD has weight 1 throughout. For discrete targets, only states with positive weight enter the support distance. Automatic bandwidth selection requires two distinct such states. See [noise schedules](../data/weights/index.json).

[Direct](../quadd/direct.py) uses 800 Adam updates at 0.015 with support weight 0.1, covering all 16 inputs and four branches per input.

## Inputs and sampling

[Sample counts](experiments.md#choose-another-model-or-split) · [Collision inputs](../data/inputs.json)

For two-qubit collisions, we examined `heldout` during development and monitored sweep endpoints in Run 0. The `phase` and `opposite` splits use separate samples at +π/2. We evaluated Full on the 64 `additional` Haar inputs before training Bypass. These inputs exclude the 32 conjugate pairs.

Both physical tasks train on normalized coordinates {0, ⅓, ⅔, 1}². We examined both evaluation grids during development.

| Task | Evaluation grid | Sampling |
|---|---|---|
| Thermal | {0.15, 0.35, 0.55, 0.75, 0.95}² | Fig. 8 uses 64 additional settings fixed before scoring. |
| Dephasing | {0.1, 0.3, 0.5, 0.7, 0.9}² | All six steps reuse 256 clean targets per input. Both models share 1,024 independent references per setting for evaluation MMD², excluding self-pairs. |

<details>
<summary>Seeds and paired sampling</summary>

Two-qubit diffusion runs 0–2 share collision inputs and minibatch indices. Initialization seeds are 0, 100000 and 200000 respectively, otherwise 0.

| Set | Input generator | Trajectory base seed |
|---|---|---:|
| Two-qubit training and development | Python, 20261121 | 0 |
| Two-qubit `pairs` and `opposite` | NumPy `[44001,3,0]` for pairs, fixed phases | 44001 |
| Additional Haar and thermal inputs | NumPy `[33001,3,0]` and `[33001,1,0]` | 33001 |
| Four-qubit training and evaluation | PyTorch, 20261121 and 20261223 | 0 and 20261223 |
| Phase sweep and physical grids | Fixed | 0 |

For two-qubit training, seed Python with the full SHA-256 digest of compact JSON `[20261121,"quantum_environment_queries","train",0]` as an integer. Vary the zero-based index and normalize complex Gaussian draws. Substitute `heldout` for development.

Per-input seeds come from `inputs.json` or [common.generator](../experiments/common.py). Matched diffusion fits share ancilla and outcome draws. Conjugate partners use independent streams. Direct shares only the first outcome draw per trajectory.

</details>

## Recorded numerical data

[Archived scores](../data/scores.json) supply the [tables](../results/). The `source` paths identify original runs. [Per-input CSVs](experiments.md#recorded-numerical-data) cover Tables 2b, 4 and 5.

| Figure | Implementation or data |
|---|---|
| 1–3 | [Reverse steps](../quadd/model.py), [attention](../quadd/attention.py), [gates](../quadd/gates.py) |
| 4–5 | [Concurrence by phase](../results/collision-concurrence.json) and [paired spin values](../results/collision-phase-samples.json) |
| 6 | [Readout gaps](../results/supplement-readout.csv) and [pooling effects](../results/collision-pooling.json) |
| 7, 9 | [Thermal](../results/thermal-observables.json) and [dephasing](../results/dephasing-observables.json) predictions for 15 of 25 settings |
| 8 | [Full minus each control](../results/thermal-matching.json) in `queries` order, with averages under `summary.means` |

### Outcomes and scores

Table 2a reports one-sided 95% lower bounds. Table 2b counts point estimates above each ceiling. To recompute the target summary, run `from experiments import collision, pairs` then `pairs.target_reference(collision.test_queries(n, "pairs"))` for `n=2` or `4`. Each of 100 repetitions draws 512 samples per input.

<details>
<summary>Score keys and uncertainty estimates</summary>

| Result | Keys in `data/scores.json` |
|---|---|
| Table 1 | `phase_agreement.phase` for two qubits, `four_qubit.phase.observables` for four |
| Spin moments | `phase_agreement.spin_moments` |
| Table 2 | `phase_matching.by_seed`, `conjugate_pairs.by_seed`, `four_qubit.phase`, `four_qubit.pair`, `target_samples.by_size` |
| Two-qubit Run 0 | `phase_agreement.phase` → `retained.fidelity_matrix` and `target.cross_fidelity`. Rows are inputs and columns are targets, positive first. |
| Pair counts | `conjugate_pairs.both_own_by_pair` and `conjugate_pairs.both_own_all_three` |
| Controls | `phase_matching.run_0_pooled`, `readout.pair_gap_mean`, `attention.primary`, `direct.full_minus_direct` |
| Physical predictions | `thermal.means`, `thermal.full_wins` and `dephasing.cohorts.old_exploratory_test.metrics` |

See the separate [Brier scores](../results/collision-prediction.json). The evaluator omits the archived [proximity analysis](../results/supplement-proximity.csv). Radii scale with the minimum positive target trace distance. Merge coincident targets and split nearest ties equally within `1e-12`. Missing mass is total variation with a zero-weight outside category.

Bootstrap 95% intervals use 10,000 percentile resamples at fixed weights.

| Result | Resampling unit | Seed |
|---|---|---|
| Two-qubit covariance, divisor N | Trajectory within phase | `[20261222, model_seed, phase_index]`, positive first |
| Table 2b | Conjugate pair | `[44001,3,1]` for two qubits |
| Table 3 | All six scores per Haar input | 20261222 |
| Fig. 8 | All four scores per setting | 33001 |

Four-qubit seeds are in `four_qubit.bootstrap`.

</details>

## Fixed-weight interventions

| Fit | `--intervention` | Splits, default first |
|---|---|---|
| `collision-full-R` | `pooling` for one step or all six | `heldout`, `opposite` |
| `collision-4q` | `pooling` for all six | `opposite`, `pairs` |
| `thermal-full` | [`dephasing`](../results/thermal-intervention.json) at 0, 0.25, 0.5, 0.75 and 1 | `grid` |

## Four-qubit implementation

Default evaluation uses PyTorch. Training and `--accelerated` require GCC or Clang with C++17. Set `CXX` to override `c++`.

```sh
python quadd/accelerated/adjoint.py --build
QUADD_TEST_NATIVE=1 python -m unittest discover -s tests -p test_accelerated.py -v
```

## Validation scope

- **Original runs** used [pinned dependencies](../requirements.txt), double precision and one CPU thread per worker. Two-qubit runs used one worker. Four-qubit runs used eight for training and four for evaluation. Public evaluation processes inputs sequentially.
- **Implementation checks** matched the research code on two paths per diffusion fit and two Direct outputs. Four-qubit checks used compact PyTorch.
- **[C++ tests](../tests/test_accelerated.py)** replay [two fixed paths](../data/phase-plus-4q-reference.npz) and require identical records at all six steps. States and probabilities must agree within `1e-10`. At R6, R3 and R1, the tests also compare the mean loss and every active parameter gradient against PyTorch at initialization, using two saved queries and two input groups per query. No optimizer update is applied.
- **Score checks** reproduced entries in Tables 1–3 from archived samples and scores. Validation excluded retraining, fresh target draws and end-to-end interventions.
