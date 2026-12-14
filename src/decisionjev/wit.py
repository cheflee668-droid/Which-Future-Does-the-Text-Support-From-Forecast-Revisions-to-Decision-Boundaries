"""Link cached predictions to the pinned WhatIfTSF benchmark by content."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .experiment import load, metrics
from .forecast import LEVELS, effect, unit_shift
from .matching import match


def benchmark(folder: Path, root: Path):
    """Load a trusted local checkout at the exact published benchmark revision."""
    folder = folder.resolve()
    rev = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))["wit_revision"]
    got = subprocess.check_output(
        ["git", "-C", str(folder), "rev-parse", "HEAD"], text=True
    ).strip()
    if got != rev:
        raise ValueError(f"Expected WhatIfTSF {rev}, found {got}")
    subprocess.run(
        [
            "git",
            "-C",
            str(folder),
            "diff",
            "--exit-code",
            "--quiet",
            "HEAD",
            "--",
            "evaluation",
            "data",
        ],
        check=True,
    )
    sys.path.insert(0, str(folder))
    from evaluation.data import load_benchmark
    from evaluation.metrics import evaluate

    return load_benchmark(folder / "data"), evaluate


def history_key(r):
    return hashlib.sha256(
        json.dumps([r["history"], r["horizon"]], separators=(",", ":")).encode()
    ).hexdigest()


def text_key(r):
    return hashlib.sha256((r["background"] + "\n" + r["scenario"]).encode()).hexdigest()


def rotations(logits, variant):
    """A single order is evaluated for each rotation before averaging metrics."""
    if variant != "single":
        yield effect(logits, variant=variant)
        return
    for j in range(5):
        a = np.roll(logits[:, j, :].astype(float), j, axis=-1)
        p = np.exp(a - a.max(1, keepdims=True))
        yield (p / p.sum(1, keepdims=True)) @ LEVELS


def run(root, folder, ablations=False, reader_file=None, baseline_file=None):
    b, evaluate = benchmark(folder, root)
    z = load(root / "data/inputs/wit.npz")
    stats = load(root / "results/statistics.npz")
    req = b["requests"]
    rows = list(req.values())
    if len(rows) != 3749:
        raise ValueError("Expected 3,749 benchmark requests")
    by_hist = {k: i for i, k in enumerate(z["history_keys"])}
    by_text = {k: i for i, k in enumerate(z["text_keys"])}
    hi = [by_hist[history_key(r)] for r in rows]
    ti = np.array([by_text[text_key(r)] if r["scenario"] else -1 for r in rows])
    position = {key: i for i, key in enumerate(req)}
    cases = [c for domain in z["domains"] for c in b["cases"][domain]["factual"]]
    fact = [position[c["scenario"]] for c in cases]
    np.testing.assert_array_equal(ti[fact], z["factual_index"])
    truth = np.array([c["observed_future"] for c in cases], float)
    x = np.asarray([r["history"] for r in rows], float)
    diff = abs(np.diff(x, axis=1))
    for i, dom in enumerate(z["domains"]):
        group = x[fact][i * 38 : (i + 1) * 38]
        np.testing.assert_array_equal(match(group)["donors"], stats[dom + "-donors"])
    if baseline_file:
        new = load(baseline_file)
        np.testing.assert_array_equal(new["history_keys"], z["history_keys"])
        if new["baseline"].shape != z["baseline"].shape or not np.isfinite(new["baseline"]).all():
            raise ValueError("Expected finite predictions for all seeds and histories")
        z["baseline"] = new["baseline"]
    base = z["baseline"][:, hi]
    anchor = metrics(base[:, fact] - truth)
    if not baseline_file:
        np.testing.assert_allclose(anchor.reshape(3, 6), stats["runs-sundial"], atol=1e-9)
    models = ["2B", "9B", "Mistral"]
    if reader_file:
        fresh = load(reader_file)
        np.testing.assert_array_equal(fresh["text_keys"], z["text_keys"])
        models = [str(fresh["model"])]
        z["logits_" + models[0]] = fresh["logits"]
    out = {"Sundial": {"factual_mse_mae": anchor.tolist()}}
    for model in models:
        options = ["full"]
        if ablations and model != "Mistral":
            options.extend(["single", "top", "unit", "flat", "uncapped"])
        for i, variant in enumerate(options):
            h = unit_shift(diff.mean(1), np.median(diff, axis=1), 20, variant=variant)
            scores = []
            factual = []
            for w in rotations(z["logits_" + model], variant):
                pred = base + h * np.r_[w, 0.0][ti, None]
                factual.append(metrics(pred[:, fact] - truth))
                by_seed = []
                for point in pred:
                    summary = evaluate(b, dict(zip(req, point.tolist(), strict=True)))["overall"]
                    by_seed.append(
                        [
                            summary[a][k]
                            for a, k in [
                                ("factual", "FSG"),
                                ("relational", "SLA"),
                                ("grounded", "GSG"),
                            ]
                        ]
                    )
                scores.append(by_seed)
            score = np.mean(scores, axis=0)
            err = np.mean(factual, axis=0)
            if not (reader_file or baseline_file):
                if variant == "full":
                    np.testing.assert_allclose(
                        err.reshape(3, 6), stats["runs-" + model + "-full"], atol=1e-9
                    )
                if model != "Mistral":
                    np.testing.assert_allclose(score, stats["scenario-" + model][i], atol=1e-8)
            out[model + "-" + variant] = {
                "FSG_SLA_GSG": score.tolist(),
                "factual_mse_mae": err.tolist(),
            }
    return out
