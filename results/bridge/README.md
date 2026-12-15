# Experiments with matched reports and candidate forecasts

## Replay from the parent directory

    python bridge/weather.py
    python bridge/score_visibility.py
    python bridge/inventory.py
    python bridge/wit.py
    python bridge/diagnose.py
    python bridge/trace.py
    python bridge/tables.py

The parent check.py runs all seven commands. The scripts read the recorded outputs, verify input and prediction digests where available, recompute metrics and compare arrays and generated TeX against the release. The default is read-only. Use --write only in a separate working copy. The WIT writer also needs --wit. These offline scripts require Python 3.12 and NumPy only. They require the sibling directories temporal, full and policy.

## Weather

The original Des Moines (DSM) archive under temporal contains report receipts, observed targets and the first single-shift experiment. The first follow-up protocol in protocol.md covers the two-period forecast with the numerical prediction explicitly named, also tested at Waterloo (ALO). The comparison in visibility.md was fixed after seeing these two sites and before scoring Mason City (MCW). No weather targets enter the model inputs. The three locations share an office and forecast dates.

The inputs ending in _inputs.json contain only history, date and bulletin. The station ledgers hold eligibility, timestamps, observations, omitted dates and data source information. The DSM ledger is ../temporal/observations.json. The first 20 DSM dates fit one scalar per method. Tests begin December 7, 2025. The _sun archives store 25 paths per seed. For each seed we start from its mean path. The options for the reader use the average over seeds. We retain the first comparison in weather_results and all subsequent variants in visibility_results. The .npz files include per-date predictions, integer decisions and losses. The .json summaries include the fitted scales, bootstrap intervals, sign flips and corrections.

The diagnostic in diagnose.py counts center choices and conditional agreement with a phrase rule. The post hoc trace.py follows the two unscaled readings through every half-integer boundary and restricts the phrase rule to the same candidate grid. These analyses do not alter the forecasts or the eight primary comparisons per site. The index based on absolute temperature deviation is a planning proxy.

## Inventory and WIT

The selector receipt identifies the three original rank-16 adapters. Their original and Dispatch choices are checked against stored outputs. The input-only extraction task in unparsed.md uses complete synthetic notices in three renderings. Generated records and re-scoring logits are stored in generated.json. The scoring ledger plans.json contains gold records and the earlier single-plan predictions. inventory_results includes decisions, per-case losses, matched tests, and the decomposition against Equal. All of these comparisons use stated event probabilities.

The WIT comparison in comparators.md uses seeds 17, 29 and 43 and the same 25 Sundial draws. draws.npz contains text digests and numerical predictions. The offline check verifies selected options and fallbacks, then uses archived window errors to reproduce the comparisons. The following command from the results directory recomputes the control errors with external observations and optionally prepares the inference inputs in a new file.

    python bridge/wit.py --wit /path/to/WhatIfTSF --options bridge/options.npz

Omit --options for scoring only. The original private input digests are in wit_sources.json. The input file omits observed targets and stays outside version control. The rank and edit files hold results from the local trajectory selection and direct revision controls. These controls use only one model call per revision prompt or rotation. They do not reproduce a full planner search or a rule-induction system. The original benchmark text must be obtained from the pinned WIT source to rerun inference.

## Optional input and model reconstruction

Use a separate copy. Keep original outputs for comparison. For the weather reports use the raw files identified by ../temporal/source_receipts.json. Download the station CSVs using the exact URLs in alo_ledger.json and mcw_ledger.json. Verify the SHA-256 digests before use. To prepare inputs, run these commands in the bridge directory.

    python prepare_alo.py /path/to/raw /path/to/alo.csv
    python prepare_mcw.py /path/to/raw /path/to/mcw.csv

DSM inputs and WIT texts are produced by ../temporal/prepare.py. Copy weather_inputs.json as dsm_inputs.json, the original weather draws as dsm_sun.npz and wit_inputs.json under its original name. Copy only the required inputs, code, protocols and model metadata to a fresh directory for inference. The evaluation ledgers stay outside that directory. The following commands use local checkpoint directories. Verify model code before running. For software versions and hardware see the corresponding JSON receipts. The archived reader used Transformers 5.26.0 and Sundial used 4.40.1.

    python infer_periods.py sun /path/to/sundial
    python infer_periods.py lm /path/to/Qwen2.5-7B-Instruct
    python scalar.py lm /path/to/Qwen2.5-7B-Instruct
    python visibility.py sun /path/to/sundial
    python visibility.py lm /path/to/Qwen2.5-7B-Instruct
    python baselines.py rank /path/to/Qwen2.5-7B-Instruct
    python baselines.py edit /path/to/Qwen2.5-7B-Instruct
    python unparsed.py /path/to/Qwen3.5-2B
    python selector.py /path/to/project /path/to/adapter-archive /path/to/Qwen3.5-2B-Base

The last command requires the training project's scripts on PYTHONPATH, the archived notice manifests, and the original adapter files under checkpoints/sft-{17,29,43} with matching provenance in results/fresh. The weights are not redistributed. The CPU replay uses their recorded predictions. Hardware and library differences may change exact scores.

## Testing interpretation with two time-stamped forecasts

The protocol in [language.md](language.md) was fixed after the main three-site comparisons. Run these commands from the parent directory with NumPy and Python assertions enabled.

    python bridge/language_score.py
    python bridge/contrast.py
    python bridge/language_table.py

To verify the two actual transmissions for each of 112 cases against the original IEM files, run `python bridge/issues.py /path/to/raw`. The directory contains the date-named text products in [the source receipts](../temporal/source_receipts.json). Every raw input is checked by SHA-256. No observation data are needed to reconstruct these questions. From inside bridge, `python language_infer.py` checks 3,360 prompts on CPU. For a new GPU run copy only the files listed under files in language.json to an empty directory and run `python language_infer.py --model /path/to/Qwen2.5-7B-Instruct` in that directory. The checkpoint hashes are verified locally.

The score script checks time order and the frozen predictions, reproduces the original three-site controls and compares the three new prompt conditions. The date-level comparisons include the two forecasts in both orders, missing phrases and the redaction control. The coverage rows overlap. The reversal counts, single example and inventory bound are descriptive follow-ups. The excess cost tests adjust jointly over two readers, two numerical models and two wordings. The inventory guarantee concerns model-based expected cost in each pair. Realized regret is scored separately.
