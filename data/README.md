# Data and provenance

All arrays load with `numpy.load(path, allow_pickle=False)`. [manifest.json](manifest.json) lists bytes and SHA-256 hashes for the 16 NPZ input and feature files, [model metadata](models.json) and [reference statistics](../results/statistics.npz). `decisionjev verify` verifies those files. Keep new outputs under `reports/`.

## What If TSF

[WhatIfTSF](https://github.com/jinkwan1115/WhatIfTSF/tree/4b25b2cb1946cb8da68d4cab6b002f1e28d187cb) supplies the benchmark, raw reports and official metrics. Obtain its data and code from that project under its own terms. This archive includes model outputs, content hashes and statistics derived from the experiments. It omits WIT request texts, historical series and observed future sequences.

`inputs/wit.npz` contains the following arrays.

| Key | Shape or contents |
| --- | --- |
| `domains` | Energy, Economy, Politics in evaluation order |
| `text_keys` | 220 SHA-256 hashes of background, newline and scenario |
| `logits_2B`, `logits_9B`, `logits_Mistral` | 220 × 5 cyclic rotations × 5 response letters |
| `factual_index` | 114 positions into the text arrays, grouped into 38 windows per domain |
| `history_keys` | 195 SHA-256 hashes of compact JSON arrays containing history and horizon |
| `baseline` | 3 seeds × 195 distinct histories × 20 lead times, averaged over 25 Sundial draws |
| `mad`, `median` | Mean and median absolute first differences for each factual history |
| `baseline_mse` | 3 × 114 per-window MSE values |

The factual rows of `statistics.npz` include the mean squared unit shift (`A`), the mean residual projected on that shift (`B`), its seed-specific values (`B-seed`) and three donor assignments per domain. All three seeds share reader scores.

## Paired inventory data

The inventory benchmark is synthetic. Its [generators](../src/decisionjev/data/) are included. Each pair shares a 168-hour demand history and two candidate records. The notices authorize opposite plans. A pair occupies adjacent rows, with one history and one 25 × 24 ensemble per numerical forecaster.

| File in `inputs/` | Pairs | Seed | Purpose |
| --- | ---: | ---: | --- |
| `train.npz` | 480 | 335177 | Fit heads and training scale |
| `dev.npz` | 96 | 585211 | Select penalty |
| `test.npz` | 320 | 786241 | Main held-out evaluation |
| `rewrites.npz` | 320 | 1709 | Change the wording of the same test pairs |
| `dispatch.npz` | 128 | 23707 | Different demand process and notice grammar |

`ids`, `notices` and `truth` index individual notices. `truth` is the zero-based index in record order. `history`, `bolt` and `sun` index pairs. The last two arrays contain recorded Chronos-Bolt and Sundial trajectories. Held-out test and Dispatch include `target`, `contrast` and `oracle_mean` for evaluation. Rewrites store only IDs, text and template family, and reuse test histories and targets. Training and validation files omit future demand.

`features/{split}-{model}.npz` contains notice IDs, option logits with shape [notices, 2, 2] and `x`, the difference of final hidden states for the two answer orders. Feature dimensions are 2,048 for Qwen3.5-2B and 4,096 for Qwen3.5-9B. The models were frozen. The two orders of each question are defined in [prompts.py](../src/decisionjev/prompts.py).

## Third-party resources

The language readers are [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) and [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3). The numerical models are [Sundial](https://huggingface.co/thuml/sundial-base-128m) and [Chronos-Bolt](https://huggingface.co/amazon/chronos-bolt-base). The code license applies to this project's code. Obtain each external resource separately under its applicable terms. See [models.json](models.json) for the three readers' and Sundial's recorded revisions and weight hashes. The Bolt path files are checksummed directly.

## Follow-up archives

The SHA-256 manifest also covers the numerical arrays and JSON records under [results/policy](../results/policy/) and [results/temporal](../results/temporal/). The first contains synthetic histories, training and validation arrays, evaluation outcomes, recorded model predictions and order decisions. The second contains WIT keys and errors, weather forecasts, station temperatures, dates, issuance times and source receipts. Raw WIT reports and benchmark series are excluded. See the [timing data guide](../results/temporal/README.md) for the Iowa Environmental Mesonet records and source links.

## Probability rules and weather

[Full and Half](../results/full/) includes recorded hidden-state differences, candidate costs, heads, selections and per-notice predictions. The original cost matrices in `statistics.npz` use Half. For each plan, Full has expected cost `2 × Half − baseline`. The main replay computes costs from sampled paths and uses the identity as an independent check.

[Weather and matched controls](../results/bridge/) includes U.S. National Weather Service bulletin inputs, station observations, source times, scores and simulated decisions. See the [source receipts](../results/temporal/source_receipts.json) and station ledgers for provenance. The earlier reader is [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct). The WIT file `draws.npz` holds text digests and model predictions. Fetch the pinned benchmark separately for reports, histories and observed outcomes. The SHA-256 manifest covers both new directories' JSON and NumPy data files.

## Bulletin issues and decisions

`results/bridge/issues.json` contains two National Weather Service transmissions per case with UTC timestamps. The [Iowa Environmental Mesonet receipts](../results/temporal/source_receipts.json) identify each source product by URL and digest. The follow-up uses only the evaluation dates. The actual issue order, reversed order and redacted inputs are generated by [language_infer.py](../results/bridge/language_infer.py). The redactions are controlled edits. `language.npz` holds the frozen outputs. `language_results.npz` stores the predictions, decisions and losses. `contrast_results.npz` stores the paired answer and decision changes, and the common-order excess costs for inventory.
