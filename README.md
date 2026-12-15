# SWiFT · Scenario Weighting in Forecasting with Text

**Evaluating Language Understanding Through Forecasts and Decisions**

[中文说明](README.zh-CN.md) · [Reproduction guide](docs/REPRODUCIBILITY.md) · [Data formats](data/README.md) · [Paper checks](results/README.md)

A manager approves one of two demand plans. The plans differ by **156.7 units** in expected demand, yet both lead to an order of **1,600 units**. When does understanding the text change the forecast, and when does that change a decision?

SWiFT is a framework for evaluating language understanding through forecasts and decisions. It links each interpretation of a report to a candidate forecast. A frozen language model scores the interpretations and the scores determine the forecast weights. We write **SWiFT (Qwen3.5-9B)** to identify the reader. The Python package and command remain `decisionjev`.

We test how scores affect forecasts and actions. On What If TSF (WIT), a reader scores five possible effects of an event. On weather data, the same bulletin weights candidate temperature paths used for both forecasting and a simulated planning decision. In inventory, a reader weighs two plans and the store selects the order with the lowest expected cost. Two notices can lead to different orders only if the weights cross an order threshold.

## Run the first pair

Use Python 3.11 or 3.12 from the repository root. A virtual environment is recommended. Replaying the recorded outputs needs only NumPy. Refitting the new order policies also requires SciPy.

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
| `verify` | Checks the 112 archived inputs, receipts and reference files against SHA-256 hashes. |
| `replay` | Recomputes WIT MSE and exchange effects, inventory costs, choices, regret and ablations from recorded model outputs. Offline WIT MAE is explicitly marked as archived. |
| `regenerate` | Rebuilds five synthetic panels and compares the histories, notices, labels and available outcomes to the archive. |
| `refit` | Refits classification and decision-boundary heads from frozen Qwen3.5 features. Selects regularization on validation pairs. |
| `export_orders.py` | Writes one row per notice with plan weights, order quantity, realized cost and hindsight regret. |
| `results/check.py` | Checks reported values, paired comparisons and figure inputs against the included paper excerpts. |

Omit `--output` on the module commands to print JSON. File writers require a new filename. Use `python -m decisionjev --root /path/to/checkout replay` from another directory.

### Full and Half

`replay`, `refit` and `export_orders.py` default to **Full**, the simulator's stated event probability `p`. Pass `--rule half` to reproduce the earlier sensitivity control at `p/2`. Demand, the messages and the frozen scores stay fixed. Refitting uses the selected rule during training and evaluation.

~~~bash
python -m decisionjev replay --rule half
python -m decisionjev refit --model 9B --rule half
python results/full/report.py
python results/full/ablation.py
~~~

The [Full and Half experiment](results/full/) checks both readers, both numerical forecasters, original notices, rewordings and Dispatch. The [full refit](docs/REPRODUCIBILITY.md#full-and-half-refits) also covers the Sundial path ensembles.

### Weather and matched comparisons

~~~bash
python results/bridge/score_visibility.py
python results/bridge/inventory.py
python results/bridge/wit.py
~~~

The [weather experiment](results/bridge/) fits revision sizes on the first 20 Des Moines dates. Later dates are scored at Des Moines (40), Waterloo (35) and Mason City (37). Stations share dates and a weather office. At held-out Mason City, the unnamed-baseline prompt with fixed calibration reduces MSE from 19.81 to 14.01 and simulated planning regret from 11.09 to 6.72 relative to Sundial. The phrase rule performs better at this station. The other scripts check the selector and record extraction controls, and the WIT ranking and editing comparisons.

### When do answers and actions disagree?

~~~bash
python results/bridge/language_score.py
python results/bridge/contrast.py
python results/bridge/language_table.py
~~~

We retrieved two time-stamped forecasts for the same hours in **112 station cases on 40 dates**. Both were available by the forecast origin. Reversing their display order changes the simulated plan in 24 cases for at least one seed. Both top temperature answers remain fixed in 12 of those cases. Six other cases change an answer while preserving all three decisions. The [experiment guide](results/bridge/README.md) covers the paired comparisons, the calibrated reader, a stronger rule and a control with temperature clauses removed. These follow-ups reuse the original evaluation dates.

The inventory comparison asks what an order policy loses if it cannot distinguish two rulings. Each pair has identical plan records and word counts. Any policy relying on those features alone must use the same order distribution for both notices. Equal minimizes the average expected cost under that constraint. With Chronos-Bolt, the 9B reader reduces model-based expected excess from 1.794 to 0.237 on original notices. Realized regret is measured separately.

### Order supervision and timing checks

~~~bash
python results/policy/score.py
python results/temporal/dates_table.py
python results/temporal/table.py
~~~

[Order supervision](results/policy/) uses 480 training pairs and 96 validation pairs. The independent evaluation contains 2,048 new synthetic pairs. To refit both order policies, install `python -m pip install -e ".[policy]"` and run `python results/policy/orders.py`. This experiment uses realized demand during training. The `refit` command fits readouts using plan labels.

| Mean regret on new pairs ↓ | Half probability | Full probability | Uniform training | Cost-weighted training |
| --- | ---: | ---: | ---: | ---: |
| SWiFT (Qwen3.5-2B) | 5.309 | 3.431 | 3.532 | 3.659 |
| SWiFT (Qwen3.5-9B) | 5.006 | 2.980 | 3.113 | 3.381 |

Both learned policies use full event probabilities. The fixed full-probability policy achieves the lowest regret on the new pairs for both readers. [Paired comparisons](results/policy/results.json) cover six prespecified contrasts.

[Timing checks](results/temporal/) cover all 40 error estimates in the date-restricted table, an earlier Qwen2.5-7B-Instruct reader and 60 weather forecasts with bulletins issued before prediction. WIT report publication dates remain unknown. The dagger in the date-restricted table marks comparisons that include events before the reader's release.

### Reference values

| Evaluation | Reference | Qwen3.5-9B |
| --- | ---: | ---: |
| WIT Energy MSE | 0.268 | 0.144 ± 0.004 |
| WIT Economy MSE | 2.275 | 1.332 ± 0.007 |
| WIT Politics MSE | 12.147 | 10.078 ± 0.056 |
| Inventory mean regret, Full | 4.249 | 2.433 |
| Inventory mean regret, Half | 4.724 | 4.239 |

WIT references use Sundial. Reader results show mean ± sample standard deviation across three numerical seeds. The inventory reference puts equal weight on both plans using Chronos-Bolt paths. On 320 test pairs the reader resolves both notices correctly in 292 pairs. With Full, 131 pairs allow different optimal orders at the two endpoints and the reader changes the order in 102. With Half these counts are 64 and 49.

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

This repository contains the main experiments, the order supervision and timing studies, and numerical checks for selected tables and figures. Other baseline runs, auxiliary benchmarks and hardware timings are represented only where archived measurements are needed for the checks. The repository excludes model weights, raw WIT reports, third-party benchmark code and the private experiment workspace.

## License

The project code uses [Apache-2.0](LICENSE). See [data provenance](data/README.md) for the included experiment outputs and links to third-party resources.
