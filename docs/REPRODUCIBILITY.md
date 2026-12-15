# Reproduction guide

Start in the root of this checkout. All CPU experiments use real recorded model outputs and a synthetic inventory task. The optional WIT evaluation brings in the original benchmark observations. Fresh language-model inference is a separate CUDA workflow.

## 1. CPU installation

~~~bash
python -m venv .venv
~~~

Activate with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then run

~~~bash
python -m pip install -e ".[test]"
python -m decisionjev verify
python -m pytest -q
python examples/first_pair.py
~~~

The reference CPU environment uses Python 3.12, NumPy 2.3.5 and pytest 9.2.0. The installed package contains the Python modules. Data, scripts and checks live in the checkout. For a non-editable installation, keep this directory available.

## 2. Replay and refit

~~~bash
python -m decisionjev replay
python -m decisionjev regenerate
python -m decisionjev refit --model 9B
python scripts/export_orders.py --split rewrites --model 9B --output reports/rewrites.csv
python results/check.py
~~~

**WIT.** Rotate five answer options, undo the permutations and average logits before softmax. The probability-weighted effect multiplies a history-dependent shift. With baseline MSE `M`, shift energy `A`, residual projection `B` and score `w`, revised MSE is `M - 2Bw + Aw²`. The offline run computes it per seed and window, then averages windows within domains. The exchange comparison replaces scores across distinct windows. Matched maps additionally use drift, last value, volatility and a history-overlap exclusion. MAE needs the original observations, so `replay` returns archived MAE separately.

**Inventory.** The parser extracts two numerical records. A reader scores the ruling using both option orders. The policy combines expected costs for each plan, then minimizes over ten order quantities. A delivery arrives before demand at index 2. Regret compares the selected order with the best grid order for the same realized demand. Excess instead uses expected costs under the authorized plan. The `swap` field measures the change in realized cost when paired choices are exchanged. The `floor` field gives the minimum expected excess under per-notice positive scaling.

**Fitting.** Use `--model 2B`, `--model 9B` or `--model both`. The code normalizes hidden-state differences using the training root mean squared norm and optimizes a regularized linear correction to the frozen logit difference. The boundary head also penalizes crossed order thresholds. Each head chooses among 0.1, 0.01, 0.001, 0.0001 and 0.00001 on the 96 validation pairs. The evaluator opens held-out panels after selection. With default inputs, predictions are compared to the archived vectors for test, rewrites and Dispatch. Neither head trains on demand outcomes.

**Controls.** Rewrites change wording and preserve plan records and outcomes. Dispatch changes the demand process and grammar. The `sun` and `bolt` labels refer to the two numerical baselines. The transfer evaluation uses the same untrained reader on each. The default `refit` uses Chronos-Bolt. For Sundial, use the bundled fit below. Hardware timing measurements require the original inference environment.

See the [data dictionary](../data/README.md) for seeds, split sizes and array shapes, and [paper checks](../results/README.md) for numerical coverage.

## 3. Recompute WIT metrics with official code

Obtain a trusted WhatIfTSF checkout in a sibling directory. The script checks its Git revision and tracked changes in the data and evaluation directories. It imports Python code from that checkout.

~~~bash
git clone https://github.com/jinkwan1115/WhatIfTSF.git ../WhatIfTSF
git -C ../WhatIfTSF checkout --detach 4b25b2cb1946cb8da68d4cab6b002f1e28d187cb
python scripts/evaluate_wit.py --wit-dir ../WhatIfTSF --ablations
~~~

The script joins 3,749 requests to 195 numerical forecasts per seed and 220 unique text scores by SHA-256. Neutral requests leave the forecast unchanged. It rebuilds the three donor maps per domain, then computes factual MSE and MAE for 114 windows and calls the upstream evaluator on every request. Numerical seeds are 17, 29 and 43.

`factual_mse_mae` is indexed by seed, domain and metric. `FSG_SLA_GSG` contains the official overall scores by seed in the order factual, relational and grounded. `--ablations` adds five Qwen variants. The single-order condition averages the metrics of five independent orderings. The other variants use the top effect, equal nonzero sizes, a flat profile, or uncapped scaling. Default runs compare the three readers' factual errors and the Qwen scenario scores to the paper archive.

## 4. Optional inference with local models

Use a separate CUDA environment with a compatible PyTorch build. The original reader runs used BF16 and Transformers 5.26.0. Hardware, kernels and tokenizer changes can affect the final decimals. This path needs local snapshots from the [model list](../data/models.json). The loader verifies safetensors shards for Qwen, Mistral and Sundial. Inspect all local configuration and model code before running it. A weight hash does not authenticate the Python code.

~~~bash
python -m pip install -e ".[models]"
python scripts/infer.py --model 9B --checkpoint ../models/Qwen3.5-9B --split test --output reports/features/test-9B.npz
python scripts/export_orders.py --model 9B --reader-file reports/features/test-9B.npz --output reports/new-orders.csv
python scripts/infer.py --model 9B --checkpoint ../models/Qwen3.5-9B --split wit --wit-dir ../WhatIfTSF --output reports/wit-9B.npz
python scripts/evaluate_wit.py --wit-dir ../WhatIfTSF --reader-file reports/wit-9B.npz
~~~

For a new fit, extract all five inventory splits with the same model. Place `train-9B.npz`, `dev-9B.npz`, `test-9B.npz`, `rewrites-9B.npz` and `dispatch-9B.npz` in `reports/features/`, then run `python -m decisionjev refit --model 9B --feature-dir reports/features`. Use the analogous file names for 2B. Mistral supports WIT only.

The next command opts into executing custom Python code from a trusted local Sundial snapshot. It uses two groups of 114 and 81 histories and resets the seed before each group. Each forecast averages 25 draws.

~~~bash
python scripts/infer.py --model Sundial --checkpoint ../models/sundial-base-128m --split wit --wit-dir ../WhatIfTSF --trust-sundial-code --output reports/sundial.npz
python scripts/evaluate_wit.py --wit-dir ../WhatIfTSF --baseline-file reports/sundial.npz
~~~

To generate inventory paths, install the Bolt extra in a compatible environment and point it to a local `amazon/chronos-bolt-base` snapshot. The converter uses the same quantile rank at all 24 leads.

~~~bash
python -m pip install -e ".[bolt]"
python scripts/infer.py --model Bolt --checkpoint ../models/chronos-bolt-base --split test --output reports/paths/test.npz
python scripts/export_orders.py --paths-file reports/paths/test.npz --output reports/new-path-orders.csv
~~~

Generate the train, dev and Dispatch files in the same way before passing `--paths-dir reports/paths` to `refit`. Rewrites reuse `test.npz`. New runs can combine fresh reader outputs and numerical predictions. Supplying new inputs disables equality checks against the published predictions while retaining ID and shape checks. The bundled offline files are read-only inputs to these commands.

## Full and Half refits

Full uses each event probability directly. The optional `--rule half` on `replay`, `refit` and `scripts/export_orders.py` scales event probabilities by one half. This does not alter the observed demand or the plan weights. The default changed from Half to Full in version 0.3.0.

~~~bash
python -m decisionjev replay --rule half
python -m decisionjev refit --rule half --model both
python -m pip install -e ".[policy]"
python results/full/fit.py verify
python results/full/evaluate.py
python results/full/report.py
python results/full/ablation.py
~~~

These four scripts verify 80 fits (2 readers × 2 numerical models × 2 probability rules × 2 objectives × 5 penalties), the 16 validation selections, all recorded orders and the paired comparisons. The plan-label heads use frozen features. The separate Unit and Cost order policies below learn from realized demand.

## Joint weather experiment and matched controls

~~~bash
python results/bridge/weather.py
python results/bridge/score_visibility.py
python results/bridge/inventory.py
python results/bridge/wit.py
python results/bridge/wit.py --wit ../WhatIfTSF
~~~

The first two commands check report timestamps, calibration and the effects on forecasts and planning decisions. The third checks record extraction and selector controls. Offline WIT comparisons use archived per-window losses for the numerical controls. The last command replaces these losses with errors computed from observed targets in the pinned checkout. For model inputs and receipt details, see [the experiment guide](../results/bridge/README.md).

## SWiFT follow-up experiments

Run the following commands from the repository root. Use one BLAS thread for numerical fits. Python assertions must be enabled.

~~~bash
python results/policy/score.py
python results/policy/tables.py
python results/temporal/dates_table.py
python results/temporal/table.py
python -m pip install -e ".[policy]"
python results/policy/orders.py
~~~

[Policy documentation](../results/policy/README.md) covers the development split, sealed synthetic pairs and GPU replay. [Temporal documentation](../results/temporal/README.md) covers public checkpoint hashes, report timestamps and the optional independent check against the original WIT benchmark. The reader and the decision policy are distinct. Keep the reader, scenario generator and event probability rule explicit in comparisons.
