# Paper checks

Run `python results/check.py` from the checkout root with NumPy installed. Use regular Python with assertions enabled. This independent check reads `statistics.npz` and the small TeX excerpts in this directory. The excerpts serve as numerical references.

| Paper item | Verification |
| --- | --- |
| Table 1 | 102 means, 54 sample standard deviations and six column minima |
| Tables 2–3 | Record accuracy, joint pair accuracy, inventory costs and order policies |
| Table 4 | Six WIT variants and three inventory variants per Qwen reader, including agreement with the longer ablation table |
| Table 5 | Six supervised selector means |
| Figures 1–2 | First pair, switch threshold, plan weights and cost gap |
| Figures 3–4 | Quadratic coefficient pairs, timing summaries and estimated serial speedups |
| Selected appendix results | Paired confidence intervals, Holm comparisons, score exchanges and transitions under rewrites |

The [evidence helper](evidence.py) derives the ablation rows and timing bars from archived arrays. Speedups combine separately measured reader and Sundial times. Running the checks does not benchmark the current machine.

For a calculation directly from per-notice model outputs, run `python -m decisionjev replay`. For factual errors from observed WIT futures and all scenario ablations, use the [official evaluation workflow](../docs/REPRODUCIBILITY.md).
