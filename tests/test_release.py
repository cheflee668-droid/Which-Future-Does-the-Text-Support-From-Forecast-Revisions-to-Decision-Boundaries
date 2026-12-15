import json
from pathlib import Path

import numpy as np
import pytest

from decisionjev.cli import main, verify_files
from decisionjev.experiment import evaluate_inventory, load, wit
from decisionjev.local import inputs, save
from decisionjev.prompts import plan_questions

ROOT = Path(__file__).resolve().parents[1]


def test_manifest_and_cli_refuse_overwrite(tmp_path):
    output = tmp_path / "check.json"
    args = ["--root", str(ROOT), "verify", "--output", str(output)]
    main(args)
    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf8"))
    assert json.loads(output.read_text())["checked"] == len(manifest["files"])
    assert {"results/policy/predictions.npz", "results/temporal/dates_all.npz"} <= set(
        manifest["files"]
    )
    with pytest.raises(SystemExit):
        main(args)


def test_hash_failure_is_detected(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"files": {"data/x": {"sha256": "incorrect"}}}))
    (d / "x").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        verify_files(tmp_path)


def test_model_io(tmp_path):
    prompts, meta = inputs(ROOT, "test")
    data = load(ROOT / "data/inputs/test.npz")
    assert len(prompts) == 1280
    assert prompts[:2] == list(plan_questions(data["notices"][0]))
    np.testing.assert_array_equal(meta["ids"], data["ids"])
    path = tmp_path / "new.npz"
    save(path, meta)
    with pytest.raises(FileExistsError):
        save(path, meta)


def test_paper_results():
    stats = load(ROOT / "results/statistics.npz")
    forecast = wit(ROOT, stats)
    score = forecast["Qwen3.5-9B"]["economy"]["mse"]
    assert 100 * (1 - score / forecast["Sundial"]["economy"]["mse"]) == pytest.approx(41.45843)
    inventory = evaluate_inventory(ROOT, stats)
    test = inventory["test-bolt"]["Qwen3.5-9B"]
    assert test["solved"] == 292
    assert test["eligible"] == 131 and test["distinct"] == 102
    assert test["regret"] == pytest.approx(2.43323235)
    assert inventory["test-bolt"]["equal_regret"] == pytest.approx(4.24871254)
    assert inventory["rewrites-bolt"]["Qwen3.5-9B"]["solved"] == 215
    half = evaluate_inventory(ROOT, stats, rule="half")["test-bolt"]["Qwen3.5-9B"]
    assert half["eligible"] == 64 and half["distinct"] == 49
    assert half["regret"] == pytest.approx(4.23857, abs=1e-5)


def test_event_rule_is_explicit():
    from decisionjev.inventory import Policy

    assert Policy().rule == "full"
    with pytest.raises(ValueError, match="probability rule"):
        Policy(rule="unknown")


def test_weather_forecast_chronology_and_regret():
    bridge = ROOT / "results/bridge"
    dsm = json.loads((ROOT / "results/temporal/observations.json").read_text())["cases"]
    cutoff = dsm[19]["date"]
    assert cutoff == "2025-11-28"
    scores = load(bridge / "visibility_results.npz")
    for site, expected in (("dsm", 40), ("alo", 35), ("mcw", 37)):
        ledger = bridge / f"{site}_ledger.json"
        cases = dsm if site == "dsm" else json.loads(ledger.read_text())["cases"]
        dates = scores[f"{site}-dates"]
        np.testing.assert_array_equal(dates, [c["date"] for c in cases])
        for case in cases:
            assert max(case[k] for k in ("sent", "issue", "zone_issue", "last")) < case["origin"]
            assert case["origin"] < case["first"]
        use = dates > cutoff
        assert use.sum() == expected
        assert cases[np.flatnonzero(use)[0]]["start"] > dsm[19]["end"]
        target = np.array([c["target"] for c in cases])
        demand = abs(target - 18).mean(axis=-1)
        optimal = np.ceil(demand - 0.5)
        means = {}
        for method in ("baseline", "hidden_cal"):
            key = f"{site}-{method}-"
            mse = ((scores[key + "pred"] - target) ** 2).mean(-1)
            regret = (scores[key + "q"] - demand) ** 2 - (optimal - demand) ** 2
            np.testing.assert_allclose(scores[key + "mse"], mse)
            np.testing.assert_allclose(scores[key + "regret"], regret, atol=1e-10)
            means[method] = np.array([mse[:, use].mean(), regret[:, use].mean()])
        if site == "mcw":
            gains = 100 * (1 - means["hidden_cal"] / means["baseline"])
            np.testing.assert_array_equal(gains.round(), [29, 39])
