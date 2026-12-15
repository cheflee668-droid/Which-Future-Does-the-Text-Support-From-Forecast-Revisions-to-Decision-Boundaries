# SWiFT timing checks for the date-restricted and earlier-reader experiments

Run the commands below from this directory. Python 3.12 and NumPy are sufficient for the offline checks. Keep Python assertions enabled.

    python evaluate.py
    python dates_table.py
    python table.py

The first command recalculates forecast errors and interval estimates without model downloads. The second verifies all 40 date-restricted cells from the per-window errors in dates_all.npz and numeric.npz. The third checks the earlier-reader table, all sixty issuance times, the gaps between samples, the exact six-group sign-flip test, the matched exchanges and the weather decomposition. It compares WIT results with the separate benchmark run. The paper-level check.py invokes this check. Run table.py --write to rebuild the table rows.

## Files and scope

- protocol.md records the evaluation rules frozen before scoring. models.json gives the public revisions and weight and code hashes. The receipts qwen.json and sun.json include the exact dependencies, file digests, GPU costs and output hashes.
- qwen.npz holds five option logits for each of five rotations per input. sun.npz contains all 25 draws per seed for each weather forecast. numeric.npz contains weather histories, WIT dates, text identifiers, paired WIT errors and the coefficients used to verify the score map against the original analysis.
- source_receipts.json lists URLs and SHA-256 hashes for the original weather files. observations.json gives each product ID, issue times, history and target times, history and report digests, fill positions and 24 observed targets. The convention is UTC throughout. The report is the National Weather Service zone forecast for Polk County, Iowa. The observation is the hourly station temperature at Des Moines airport. Sources are the Iowa Environmental Mesonet [text archive](https://mesonet.agron.iastate.edu/nws/text.php) and [surface observations](https://mesonet.agron.iastate.edu/request/download.phtml?network=IA_ASOS). Archive records can be revised.
- dates.json contains the 73 WIT links to the calendar from Appendix E. These are dates of the final historical observation. The WIT report publication times are unknown. The earlier model check does not certify the availability of those texts at forecast time.
- forecasts.npz and metrics.json record paired predictions on weather and comparisons for both datasets. The early and late WIT subsets start on June 1, 2025 and April 1, 2026, respectively. The latter is nested and has very few distinct groups. A resampling interval with one group is degenerate. The earlier-reader table uses only the full and early WIT rows. The weather control uses the previous sampled bulletin, nine days earlier. We perform no training on this panel.

## Independent WIT evaluation

Install this repository and follow the [WIT environment setup](../../docs/REPRODUCIBILITY.md). Use a clean [WhatIfTSF checkout](https://github.com/jinkwan1115/WhatIfTSF) at revision 4b25b2cb1946cb8da68d4cab6b002f1e28d187cb. Set the two paths in the following commands to the local checkouts. The project checkout contains scripts/evaluate_wit.py and data/inputs/wit.npz. The following command compares all recorded WIT metrics with benchmark_scores.json, using the new logits and the original numerical forecasts.

    python benchmark.py --wit /path/to/WhatIfTSF --release ../..
    python date_errors.py --wit /path/to/WhatIfTSF

The second command recomputes the window-level MSE and MAE behind the date-restricted table from the observed futures and the four readers' logits.

## Optional reconstruction and new model runs

Keep the supplied data unchanged. Create a **fresh copy** of the results directory and copy only the Python scripts, protocol.md, dates.json and models.json into its temporal directory. Use a checkout with an English locale for the NWS date strings. Run the following with curl, Git and the WIT dependencies installed.

    python fetch.py
    python prepare.py --wit /path/to/WhatIfTSF --weather
    python infer.py smoke

Compare newly downloaded files against the supplied source_receipts.json. Both generated input files can be verified against the digests in qwen.json. The two inference commands read only wit_inputs.json and weather_inputs.json as model inputs. Keep observations.json separate from inference. Run each model in its own environment, using the exact local snapshots identified in models.json. The script verifies their hashes and refuses to overwrite predictions. Review the pinned Sundial modeling code before enabling it. The archived runs used PyTorch 2.15.0 with Transformers 5.26.0 for the reader and 4.40.1 for Sundial on a single RTX 3090. Hardware and software changes can affect floating-point results.

    python infer.py qwen --model /path/to/local/reader
    python infer.py sun --model /path/to/local/sundial --trust-sundial-code

Return to the WIT environment. Place both outputs and their JSON receipts in the fresh temporal directory. The following commands use the original paper statistics, including its matched assignments, from the parent directory.

    python evaluate.py --wit /path/to/WhatIfTSF --release /path/to/DecisionJev --paper .. --write
    python benchmark.py --wit /path/to/WhatIfTSF --release /path/to/DecisionJev --write
    python table.py --write

The numerical checks in table.py test the specific published run. A materially different rerun will trigger assertions. The archived results are retrospective. The 60 weather windows have no shared observations, but all use a single station.
