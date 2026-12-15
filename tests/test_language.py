"""Regression checks for the bulletin interventions and the common-order guarantee."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "results"


def test_two_issues_precede_the_origin():
    reports = json.loads((ROOT / "bridge/issues.json").read_text("utf8"))
    assert len(reports) == 112
    assert len({k.split("/")[1] for k in reports}) == 40
    for station in ("dsm", "alo", "mcw"):
        path = "temporal/observations.json" if station == "dsm" else f"bridge/{station}_ledger.json"
        ledger = json.loads((ROOT / path).read_text("utf8"))
        for case in ledger["cases"]:
            if case["date"] <= "2025-11-28":
                continue
            row = reports[station + "/" + case["date"]]
            for key in ("sent", "issue", "zone_issue"):
                assert row["earlier"][key] < row["current"][key] < case["origin"]
            assert row["current"]["sent"] == case["sent"]


def test_display_order_intervention():
    with np.load(ROOT / "bridge/contrast_results.npz") as d:
        answer = (d["choices"][0] != d["choices"][1]).any(1)
        with np.load(ROOT / "bridge/language_results.npz") as scores:
            np.testing.assert_array_equal(d["keys"], scores["keys"])
            changed = scores["old_first-q"] != scores["new_first-q"]
            np.testing.assert_array_equal(changed, d["changed_by_seed"])
    action = changed.any(0)
    assert (answer.sum(), action.sum()) == (18, 24)
    assert (action & ~answer).sum() == 12
    assert (answer & ~action).sum() == 6


def test_common_order_bound():
    with np.load(ROOT / "bridge/contrast_results.npz") as d, np.load(
        ROOT / "statistics.npz"
    ) as stats:
        for numerical in ("bolt", "sun"):
            key = "test-" + numerical
            costs = 2 * stats[key + "-L"][::2] - stats[key + "-base"][::2, None, :]
            losses = costs - costs.min(2, keepdims=True)
            common = losses.mean(1)
            floor = d[key + "-common_excess"]
            np.testing.assert_allclose(floor, common.min(1), atol=1e-8)
            order = costs.mean(1).argmin(1)
            np.testing.assert_allclose(floor, common[np.arange(len(floor)), order], atol=1e-8)
