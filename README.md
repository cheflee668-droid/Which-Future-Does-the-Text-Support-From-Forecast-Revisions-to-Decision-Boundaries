# DecisionJev

**Which Future Does the Text Support? From Forecast Revisions to Decision Boundaries**

[中文说明](README.zh-CN.md) · [Reproduction guide](docs/REPRODUCIBILITY.md) · [Data formats](data/README.md) · [Paper checks](results/README.md)

A manager approves one of two demand plans. The plans differ by **156.7 units** in expected demand, yet both lead to an order of **1,600 units**. When does understanding the text change the forecast, and when does that change a decision?

DecisionJev studies this question with two experiments. On What If TSF (WIT), a reader scores five possible effects of an event. Its score revises a numerical forecast. In a controlled inventory experiment, the reader weighs two plans and the store chooses the order with the lowest expected cost. Changing a plan weight matters for the order only when it crosses a decision boundary.

## Run the first pair

Use Python 3.11 or 3.12 from the repository root. A virtual environment is recommended. The CPU workflow needs only NumPy after installation.

~~~bash
python -m pip install -e .
python examples/first_pair.py
~~~

The example prints both notices, the reader's preferred plan, and the order under each plan. It uses recorded Qwen3.5-9B scores and Chronos-Bolt paths. No model download, API key or GPU is needed.

## Reproduce the results

~~~bash
python -m decisionjev verify
python -m decisionjev replay --output reports/replay.json
python -m decisionjev regenerate
python -m decisionjev refit --model both --output reports/refit.json
python scripts/export_orders.py --model 9B --output reports/orders.csv
python results/check.py
~~~

| Command | What it does |
| --- | --- |
| `verify` | Checks the 18 archived inputs and reference files against SHA-256 hashes. |
| `replay` | Recomputes WIT MSE and exchange effects, inventory costs, choices, regret and ablations from recorded model outputs. Offline WIT MAE is explicitly marked as archived. |
| `regenerate` | Rebuilds five synthetic panels and compares the histories, notices, labels and available outcomes to the archive. |
| `refit` | Refits classification and decision-boundary heads from frozen Qwen3.5 features. Selects regularization on validation pairs. |
| `export_orders.py` | Writes one row per notice with plan weights, order quantity, realized cost and hindsight regret. |
| `results/check.py` | Checks reported values, paired comparisons and figure inputs against the included paper excerpts. |

Omit `--output` on the module commands to print JSON. File writers require a new filename. Use `python -m decisionjev --root /path/to/checkout replay` from another directory.

### Reference values

| Evaluation | Reference | Qwen3.5-9B |
| --- | ---: | ---: |
| WIT Energy MSE | 0.268 | 0.144 ± 0.004 |
| WIT Economy MSE | 2.275 | 1.332 ± 0.007 |
| WIT Politics MSE | 12.147 | 10.078 ± 0.056 |
| Inventory mean regret | 4.724 | 4.239 |

WIT references use Sundial. Reader results show mean ± sample standard deviation across three numerical seeds. The inventory reference puts equal weight on both plans using Chronos-Bolt paths. On 320 test pairs the reader resolves both notices correctly in 292 pairs. The order changes in 49 pairs. Only 64 pairs allow different optimal orders at the two endpoints.

## Work with the code

- [Forecast revisions](src/decisionjev/forecast.py) implements rotation alignment, effect scoring, history scaling and the exchange decomposition. [Matching](src/decisionjev/matching.py) constructs donors from past values.
- [Inventory decisions](src/decisionjev/inventory.py) implements plan costs, order thresholds, calibration bounds and paired evaluations.
- [Readout training](src/decisionjev/training.py) fits two linear heads with a [Newton solver](src/decisionjev/_optimizer.py).
- [Synthetic data](src/decisionjev/data/) contains both demand generators and the counterfactual rewrites.
- [Official WIT evaluation](scripts/evaluate_wit.py) evaluates 3,749 requests using a separate pinned [WhatIfTSF checkout](https://github.com/jinkwan1115/WhatIfTSF). This recomputes both MSE and MAE from observations.
- [Local inference](scripts/infer.py) extracts new reader outputs or numerical forecasts from local CUDA checkpoints. See the [commands and scope](docs/REPRODUCIBILITY.md).

### Development

~~~bash
python -m pip install -e ".[test]"
python -m pytest -q
~~~

This repository contains the two main experiments and numerical checks for selected paper tables and figures. Other baseline runs, auxiliary benchmarks and hardware timings are represented only where archived measurements are needed for the checks. The repository excludes model weights, raw WIT reports, third-party benchmark code and the private experiment workspace.

## License

The project code uses [Apache-2.0](LICENSE). See [data provenance](data/README.md) for the included experiment outputs and links to third-party resources.
