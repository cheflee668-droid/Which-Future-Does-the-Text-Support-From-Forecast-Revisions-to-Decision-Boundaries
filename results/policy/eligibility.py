"""Descriptive endpoint and equal-mixture checks on existing paths. No fitting."""

import numpy as np
from orders import components, costs, load, read, regret, root


def endpoints(data, fraction):
    terms = components(data["cand"], data["prob"])
    w = fraction * terms["prob"][:, :, None]
    plan = (1 - w) * terms["raw"][:, :1] + w * terms["raw"][:, 1:]
    best = plan.argmin(axis=2)
    eligible = int(np.sum(best[:, 0] != best[:, 1]))
    equal = np.repeat(plan.mean(axis=1).argmin(axis=1), 2)
    value = regret(costs(data["y"]), equal).mean()
    return eligible, value


if __name__ == "__main__":
    from score import materialize

    paper = root.parent
    appendix = (paper / "sections/order_learning.tex").read_text(encoding="utf8")
    for panel, data in [("test", load("test")), ("fresh", materialize())]:
        for f in [0.5, 1.0]:
            n, r = endpoints(data, f)
            print(panel, f, n, r)
            if panel == "test" and f == 0.5:
                assert n == 64
                np.testing.assert_allclose(r, 4.723509464336615)
            if panel == "test" and f == 1.0:
                assert n == 131
                np.testing.assert_allclose(r, 4.2487125392672)
            if panel == "fresh":
                assert str(n) in appendix and f"{r:.3f}" in appendix
    results = read("results.json")
    m = results["means"]["fresh"]
    assert str(results["comparisons"]["9B-half"]["changed"]) in appendix
    for k, expected in [("weighted", 32.5), ("full", 40.5)]:
        pct = 100 * (1 - m["9B-" + k] / m["9B-half"])
        np.testing.assert_allclose(pct, expected, atol=0.05, rtol=0)
    for k in ["equal", "2B-ce", "9B-ce", "2B-point", "9B-point", "2B-boundary", "9B-boundary"]:
        assert f"{m[k]:.3f}" in appendix
    print("PASS eligibility and equal-mixture checks, secondary comparisons and regret reductions.")
