# Full and Half in the inventory study

Full applies the stated event probability to each candidate plan. Half averages the baseline and the plan forecast in equal proportions. The simulator always uses the stated probability. Only the forecast rule changes. Neither reader observes the true demand path. The original evaluation outcomes were already available when we designed this sensitivity analysis. The follow-up protocol is in protocol.md.

## Reproduce from the bundled inputs

From the results directory, after installing the policy extra, run these commands with assertions enabled. Tested on CPU with Python 3.12, NumPy 2.3.5 and SciPy 1.18.1. The first command runs all 80 fits and checks the 16 selected heads against the frozen run. It reads training and validation inputs only. The second command recomputes all decisions and paired statistics. The last two commands verify the seven generated TeX inputs without overwriting them.

    python full/fit.py verify
    python full/evaluate.py
    python full/report.py
    python full/ablation.py

The latter two checks also run as part of python check.py. The reporting code uses a second route to obtain Full costs from the archived Half costs and the baseline. It verifies endpoint eligibility, original and rewritten orders, how often both readings succeed, the change in cost, the example in Figure 2 and the counts in Section 5. The additional tallies of pairs entering or leaving eligibility and of costs rising among newly failed pairs are descriptive. The inferential tests retain all pairs. Use the --write option on report.py or ablation.py to refresh the corresponding TeX rows.

## Evidence

* train.npz and dev.npz hold notice IDs, frozen hidden-state differences (2,048 and 4,096 coordinates) and costs from the sampled numerical paths. Numerical candidates, event probabilities, aligned raw logits and realized outcomes come from the matching files under ../policy. Fitting uses the plan labels and candidate costs, with no demand labels.
* validation.json records the five penalties and selection criterion for each combination of reader size, forecast source, event rule and objective. heads.npz stores the coefficients and normalization constants. lock.json records SHA-256 digests through model selection. An existing lock or fit need not be replaced to reproduce the results.
* test.npz, rewrite.npz and dispatch.npz supply the corresponding held-out features. Rewrites share the original numerical paths and demand. predictions.npz contains order indices, quantities, raw scores, excess, regret, swap cost, paired accuracy and eligibility. For example, test-bolt-full-9B-switch-order stores the 640 order quantities for the augmented fit. Evaluation compares frozen, ce and switch. The old-ce and old-switch records apply Half-trained heads to Full.
* results.json contains point estimates, pair counts, paired bootstrap intervals, sign-flip tests and Holm adjustments. evaluation.json records hashes of the evaluation inputs, algorithm and outputs. ablation.npz holds rotation scores, scales and simulator targets for the ablations.
* Tables 3, 4B and 5 use the stated probabilities. Tables 23 through 27 give transitions, paired differences, the policy comparison, model selection and the matched probe comparisons. Historical Half controls remain available for CPU verification.

## Provenance

The original extraction script is retained because its digest is part of the training lock. It requires the original experiment archive. The four commands above use the released arrays directly. For refitting from samples with the portable package, follow the [reproduction guide](../../docs/REPRODUCIBILITY.md).
