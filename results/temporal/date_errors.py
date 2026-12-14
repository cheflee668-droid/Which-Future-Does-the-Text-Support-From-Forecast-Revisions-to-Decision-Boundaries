"""Verify Table 29 per-window errors from a local, pinned WhatIfTSF checkout."""

import argparse
from pathlib import Path

import numpy as np
from evaluate import losses, score

from decisionjev.experiment import load
from decisionjev.forecast import effect, unit_shift
from decisionjev.wit import benchmark, history_key, text_key


def verify(folder):
    root = Path(__file__).resolve().parents[2]
    b, _ = benchmark(folder, root)
    inputs = load(root / "data/inputs/wit.npz")
    cases = [c for name in inputs["domains"] for c in b["cases"][name]["factual"]]
    requests = [b["requests"][c["scenario"]] for c in cases]
    observed = np.array([c["observed_future"] for c in cases], dtype=float)
    history = np.array([r["history"] for r in requests], dtype=float)
    by_history = {key: i for i, key in enumerate(inputs["history_keys"])}
    base = inputs["baseline"][:, [by_history[history_key(r)] for r in requests]]
    ids = inputs["factual_index"]
    keys = [text_key(r) for r in requests]
    np.testing.assert_array_equal(keys, inputs["text_keys"][ids])
    changes = np.abs(np.diff(history, axis=1))
    shifts = unit_shift(changes.mean(1), np.median(changes, axis=1), 20)
    path = Path(__file__).resolve().parent
    reference = load(path / "dates_all.npz")
    earlier = load(path / "qwen.npz")
    early_scores = dict(zip(earlier["keys"], score(earlier["logits"]), strict=True))
    weights = {k: effect(inputs["logits_" + k][ids]) for k in ["Mistral", "2B", "9B"]}
    weights["earlier"] = np.array([early_scores["wit/" + k] for k in keys])
    numeric = load(path / "numeric.npz")
    reference["earlier"] = numeric["wit_reader"]
    np.testing.assert_array_equal(numeric["factual_keys"], keys)
    np.testing.assert_allclose(
        losses(base, observed), reference["Sundial"], atol=1.0e-8, rtol=1.0e-8
    )
    for name, w in weights.items():
        pred = base + w[:, None] * shifts
        np.testing.assert_allclose(
            losses(pred, observed), reference[name], atol=1.0e-8, rtol=1.0e-8
        )
    print("PASS Table 29 windows for Sundial and all four SWiFT readers on 114 cases.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wit", type=Path, required=True)
    verify(parser.parse_args().wit)
