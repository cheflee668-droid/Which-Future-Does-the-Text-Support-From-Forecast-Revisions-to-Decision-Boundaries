# Reproducing the experiments

Run `python results/check.py` from the repository root with assertions enabled. This runs the offline numerical checks using NumPy. The TeX files are small reference excerpts. Historical inventory comparisons use Half and are checked separately from the Full results.

| Question | Entry point under `results/` | Checks |
| --- | --- | --- |
| How do plan probabilities affect orders? | [full/report.py](full/report.py) | Full and Half, eligibility, orders, wording, transfer, paired tests and validation |
| Does rotation or soft weighting matter? | [full/ablation.py](full/ablation.py) | Three inventory variants for both readers and probability rules |
| Can the same bulletin change forecasts and plans? | [bridge/score_visibility.py](bridge/score_visibility.py) | Issuance times, frozen calibration, three stations, MSE, MAE and planning regret |
| How do genuine revisions and missing values affect interpretation? | [bridge/language_score.py](bridge/language_score.py) | Two issue orders, redactions, missing expressions, expanded extraction and twelve paired contrasts |
| Can a stable answer hide a different decision? | [bridge/contrast.py](bridge/contrast.py) | Paired decisions, threshold example and the optimal order under indistinguishable instructions |
| What changes without a record parser? | [bridge/inventory.py](bridge/inventory.py) | Generated plans, selector outputs, authorized costs and realized regret |
| How do ranking and editing compare? | [bridge/wit.py](bridge/wit.py) | Forecast draws, per-window losses, overlap groups and corrected tests |
| How do Unit and Cost perform on new pairs? | [policy/score.py](policy/score.py) | 2,048 synthetic pairs, orders and comparisons |
| Which WIT windows are later than the checkpoints? | [temporal/](temporal/) | Date-restricted comparisons and the earlier reader |

[Forecast and timing checks](evidence.py) use recorded outputs. Estimated serial speedups combine separate reader and Sundial timings. The [reproduction guide](../docs/REPRODUCIBILITY.md) explains how to rerun the fits and score the WIT forecasts against observed futures. The public release excludes the manuscript, external model weights, WIT texts, histories and targets.
