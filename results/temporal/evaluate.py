"""Run the retrospective timing audit with the exact, pre-specified score map."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

root = Path(__file__).resolve().parent


def read(name):
    return json.loads((root / name).read_text(encoding="utf-8"))


def load(name):
    with np.load(root / name, allow_pickle=False) as f:
        return dict(f)


def sha(filename):
    return hashlib.sha256((root / filename).read_bytes()).hexdigest()


def score(x):
    b = np.asarray(x, float)
    s = np.mean([np.roll(b[:, j, :], j, axis=-1) for j in range(5)], 0)
    ex = np.exp(s - s.max(1, keepdims=True))
    k = 2 * np.exp(-(NormalDist().inv_cdf(0.75) ** 2) / 2)
    return (ex / ex.sum(1, keepdims=True)) @ np.array([k, 1, 0, -1, -k])


def revision(x, horizon, w):
    changes = abs(np.diff(x, axis=1))
    cap = np.sqrt(2 / np.pi) / NormalDist().inv_cdf(0.75)
    size = np.minimum(changes.mean(1), cap * np.median(changes, axis=1))
    return (size * w)[:, None] * np.sqrt(np.arange(1, horizon + 1))


def losses(pred, y):
    e = pred - y
    return np.stack([np.square(e).mean(2), abs(e).mean(2)], axis=2)


def ci(diff, group=None, block=1):
    rng = np.random.default_rng(823617)
    n = len(diff)
    if group is not None:
        ids = np.unique(group)
        sums = np.asarray([diff[group == v].sum(0) for v in ids])
        sizes = np.asarray([(group == v).sum() for v in ids])
        ix = rng.integers(len(ids), size=(20000, len(ids)))
        boot = sums[ix].sum(1) / sizes[ix].sum(1)[:, None]
    else:
        starts = rng.integers(n, size=(20000, (n + block - 1) // block))
        ix = ((starts[:, :, None] + np.arange(block)) % n).reshape(20000, -1)[:, :n]
        boot = diff[ix].mean(1)
    return np.quantile(boot, [0.025, 0.975], axis=0).T


def compare(a, b, group=None):
    diff = (b - a).mean(0)
    out = {
        "n": len(diff),
        "base": a.mean((0, 1)),
        "reader": b.mean((0, 1)),
        "sd": b.mean(1).std(0, ddof=1),
        "base_sd": a.mean(1).std(0, ddof=1),
        "delta": diff.mean(0),
        "interval": ci(diff, group),
        "wins": (diff < 0).sum(0),
    }
    if group is None:
        out.update(block4=ci(diff, block=4))
    else:
        out["groups"] = len(np.unique(group))
    return out


def run():
    for name in ["sun", "qwen"]:
        receipt = read(name + ".json")
        assert receipt["prediction_sha256"] == sha(name + ".npz")
        assert receipt["revision"] == read("models.json")[receipt["model"]]["revision"]
        for k, v in receipt["files"].items():
            if (root / k).exists():
                assert sha(k) == v, k
    r = load("qwen.npz")
    scores = dict(zip(r["keys"], score(r["logits"]), strict=True))
    z = load("numeric.npz")
    a = load("sun.npz")
    weather = read("observations.json")["cases"]
    H = z["history"]
    Y = np.array([row["target"] for row in weather])
    days = [c["date"] for c in weather]
    assert len(weather) == len(set(days)) == 60 and H.shape == (60, 168) and Y.shape == (60, 24)
    np.testing.assert_array_equal(a["dates"], days)
    for i, c in enumerate(weather):
        assert c["start"] > "2025-06-01" and c["last"] < c["origin"] < c["first"] < c["end"]
        assert max(c["sent"], c["issue"], c["zone_issue"]) < c["origin"]
        assert not i or c["start"] > weather[i - 1]["end"]
        assert c["history_sha256"] == hashlib.sha256(json.dumps(H[i].tolist()).encode()).hexdigest()
    assert len({c["text_sha256"] for c in weather}) == 60
    S = np.stack([a[str(k)].astype(float).mean(1) for k in (17, 29, 43)])
    base = losses(S, Y)
    results = {}
    pred = {"baseline": S}
    actual = {}
    for key in ["weather", "range", "stale", "range_stale"]:
        first = int("stale" in key)
        w = np.array([scores[key + "/" + k] for k in days[first:]])
        pred[key] = S[:, first:] + revision(H[first:], 24, w)
        actual[key] = losses(pred[key], Y[first:])
        results[key] = compare(base[:, first:], actual[key])
    for k, old in [("weather", "stale"), ("range", "range_stale")]:
        results[k + "-vs-stale"] = compare(actual[old], actual[k][:, 1:])
    # The date-linked WIT subset is a reader-vintage check, with publication times unknown.
    u = np.array([scores["wit/" + s] for s in z["factual_keys"]])
    for name in ["energy", "economy", "politics"]:
        group = z[name + "-groups"]
        ix = z["domains"] == name
        for sub in ("all", "early", "late"):
            use = (
                np.ones(38, bool)
                if sub == "all"
                else z["dates"][ix] >= ("2025-06-01" if sub == "early" else "2026-04-01")
            )
            if not use.any():
                continue
            results[name + "-" + sub] = compare(
                z["wit_base"][:, ix][:, use], z["wit_reader"][:, ix][:, use], group[use]
            )
    np.testing.assert_allclose(
        z["wit_base"][:, :, 0] - 2 * z["B-seed"] * u + z["A"] * u * u,
        z["wit_reader"][:, :, 0],
        atol=1e-9,
    )
    return results, pred


def materialize(wit, release, paper):
    """Recompute the WIT losses from public observations and the archived point forecasts."""
    import subprocess
    import sys

    assert (
        subprocess.check_output(["git", "-C", str(wit), "rev-parse", "HEAD"], text=True).strip()
        == "4b25b2cb1946cb8da68d4cab6b002f1e28d187cb"
    )
    sys.path.insert(0, str(wit))
    from evaluation.data import load_benchmark

    b = load_benchmark(wit / "data")
    r = load("qwen.npz")
    z = load(release.resolve() / "data/inputs/wit.npz")
    stats = load(paper.resolve() / "statistics.npz")
    scores = dict(zip(r["keys"], score(r["logits"]), strict=True))
    idx = {s: j for j, s in enumerate(z["history_keys"])}
    fact = [c for name in ["energy", "economy", "politics"] for c in b["cases"][name]["factual"]]
    cases = [b["requests"][k["scenario"]] for k in fact]
    h = np.array([r["history"] for r in cases], float)
    y = np.array([c["observed_future"] for c in fact], float)
    ids = [
        idx[
            hashlib.sha256(
                json.dumps([r["history"], r["horizon"]], separators=(",", ":")).encode()
            ).hexdigest()
        ]
        for r in cases
    ]
    keys = [
        hashlib.sha256((r["background"] + "\n" + r["scenario"]).encode()).hexdigest() for r in cases
    ]
    np.testing.assert_array_equal(keys, z["text_keys"][z["factual_index"]])
    P = z["baseline"][:, ids]
    w = np.array([scores["wit/" + s] for s in keys])
    B = losses(P, y)
    R = losses(P + revision(h, 20, w), y)
    np.testing.assert_allclose(B.reshape(3, 3, 38, 2).mean(2).reshape(3, 6), stats["runs-sundial"])
    linked = read("dates.json")
    days = [linked.get(c["scenario"], "") for c in fact]
    H = np.array([r["history"] for r in read("weather_inputs.json")])
    keep = {
        k: stats[k] for k in ("A", "B-seed", "energy-groups", "economy-groups", "politics-groups")
    }
    np.savez_compressed(
        root / "numeric.npz",
        history=H,
        factual_keys=keys,
        dates=days,
        domains=np.repeat(["energy", "economy", "politics"], 38),
        wit_base=B,
        wit_reader=R,
        **keep,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wit", type=Path)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--paper", type=Path, default=root.parent)
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    if a.wit:
        if not a.release or not a.write:
            parser.error("Materializing the benchmark requires --release and --write")
        materialize(a.wit.resolve(), a.release, a.paper)
    results, forecasts = run()
    txt = json.dumps(results, default=lambda x: x.tolist(), indent=2, allow_nan=False) + "\n"
    if a.write:
        (root / "metrics.json").write_text(txt, encoding="utf8", newline="\n")
        np.savez_compressed(root / "forecasts.npz", **forecasts)
    else:
        for key, items in read("metrics.json").items():
            for field, val in items.items():
                np.testing.assert_allclose(results[key][field], val, atol=1e-10)
        for k, v in load("forecasts.npz").items():
            np.testing.assert_allclose(forecasts[k], v, atol=1e-10)
    for k, v in results.items():
        print(
            k,
            v["n"],
            v.get("groups", "-"),
            *[
                " ".join(f"{x:.3f}" for x in v[f].ravel())
                for f in ("base", "reader", "delta", "interval")
            ],
            v["wins"],
        )
