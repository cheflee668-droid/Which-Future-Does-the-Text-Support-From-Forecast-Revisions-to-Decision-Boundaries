"""Checks for the synthetic holdout and retrospective evaluation."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "results/policy"


def test_new_histories_and_factorial_design():
    history = np.load(POLICY / "histories.npy", allow_pickle=False)
    assert history.shape == (2048, 168)
    keys = {row.astype("<f8").tobytes() for row in history}
    assert len(keys) == 2048
    for split in ("train", "dev", "test", "dispatch"):
        with np.load(ROOT / "data/inputs" / f"{split}.npz", allow_pickle=False) as old:
            assert keys.isdisjoint(row.astype("<f8").tobytes() for row in old["history"])
    with np.load(POLICY / "sealed.npz", allow_pickle=False) as held:
        factors = held["factors"]
        assert np.unique(factors, axis=0).shape == (2048, 6)
        np.testing.assert_array_equal(np.bincount(factors[:, 0]), [512] * 4)
        np.testing.assert_array_equal(held["truth"].reshape(-1, 2).sum(1), 1)


def test_held_out_scores():
    subprocess.run([sys.executable, str(POLICY / "score.py")], cwd=ROOT, check=True)
    metrics = json.loads((POLICY / "results.json").read_text(encoding="utf8"))
    assert len(metrics["comparisons"]) == 6
    assert metrics["comparisons"]["9B-half"]["changed"] == 870
    assert metrics["comparisons"]["9B-full"]["delta"] > 0
    assert metrics["comparisons"]["9B-unit"]["delta"] > 0


def test_time_restrictions():
    with np.load(ROOT / "results/temporal/numeric.npz", allow_pickle=False) as data:
        for cutoff, counts in [("2025-06-01", (15, 20)), ("2026-04-01", (7, 6))]:
            for domain, n in zip(("energy", "economy"), counts, strict=True):
                assert np.sum((data["domains"] == domain) & (data["dates"] >= cutoff)) == n
    rows = (ROOT / "results/tables/dates_rows.tex").read_text(encoding="utf8")
    assert rows.count(r"\dagger") == 8
    assert rows.count("$") == 80
