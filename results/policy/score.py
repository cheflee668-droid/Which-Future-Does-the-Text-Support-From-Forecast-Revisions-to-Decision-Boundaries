"""Held-out comparison including all available paired cases, without any post-fit selection."""

import argparse
import hashlib
import json

import numpy as np
from orders import components, costs, grid, load, mix, policy, read, regret, root, save, sha


def materialize():
    from panel import generate

    frozen = read("manifest.json")
    for key, h in frozen.items():
        if key == "texts.json" and not (root / key).exists():
            continue
        assert sha(key) == h, key
    for k in ["bolt", "2B", "9B"]:
        receipt = read(k + ".json")
        assert receipt["hash"] == sha(k + ".npz") and receipt["manifest"] == sha("manifest.json")
    data = load("sealed")
    jobs = generate()
    # The original arrays are hash-checked above. Libm can differ in the last bits.
    np.testing.assert_allclose(
        jobs["history"],
        np.load(root / "histories.npy", allow_pickle=False),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    assert (
        hashlib.sha256(
            (json.dumps(jobs["text"], indent=2, allow_nan=False) + "\n").encode()
        ).hexdigest()
        == frozen["texts.json"]
    )
    for k in data:
        if k == "y":
            np.testing.assert_allclose(data[k], jobs[k], rtol=1.0e-12, atol=1.0e-12)
        else:
            np.testing.assert_array_equal(data[k], jobs[k])
    paths = np.maximum(load("bolt")["paths"], 0.0)
    assert paths.shape == (2048, 25, 24)
    cand = np.repeat(paths[:, None], 3, axis=1)
    for i, pair in enumerate(data["records"]):
        for j, (start, end, mag, prob) in enumerate(pair):
            cand[i, j + 1, :, int(start) : int(end) + 1] *= 1 + mag
    data.update(cand=cand, prob=data["records"][:, :, 3])
    for k in ["2B", "9B"]:
        p = load(k)
        a = p["logits"].astype(float)
        u = 0.5 * (a[:, 0] + a[:, 1, ::-1])
        data[k + "raw"] = u[:, 0] - u[:, 1]
        for head in ["ce", "boundary"]:
            data[k + head] = data[k + "raw"] + p[head]
    return data


def compare(d):
    d = d.reshape(-1, 2).mean(1)
    rng = np.random.default_rng(823617)
    boot = np.concatenate([d[rng.integers(len(d), size=(200, len(d)))].mean(1) for _ in range(100)])
    lo, hi = np.quantile(boot, [0.025, 0.975])
    # The same draws apply to both notices of a pair. Drop zeros in the sign sums only.
    nonzero = d[d != 0]
    rng = np.random.default_rng(823617)
    hits = 1
    for start in range(0, 99999, 500):
        flip = rng.integers(0, 2, size=(min(500, 99999 - start), len(nonzero)), dtype=np.int8)
        hits += int((abs((2 * flip - 1) @ nonzero) >= abs(nonzero.sum()) - 1.0e-10).sum())
    return {
        "delta": float(d.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "wins": int((d < 0).sum()),
        "losses": int((d > 0).sum()),
        "p": hits / 1.0e5,
    }


def evaluate(panel, data, fit):
    comp = components(data["cand"], data["prob"])
    obs = costs(data["y"])
    diff = -np.diff(obs)
    train = fit
    x, base = mix(comp, np.zeros(len(obs)))
    q = {"equal": policy(x, train["equal-weighted"]["v"])}
    for size in ("2B", "9B"):
        x, bases = mix(comp, data[size + "raw"])
        q.update({size + "-" + k: v for k, v in bases.items()})
        for mode in ["unit", "weighted"]:
            key = size + "-" + mode
            q[key] = policy(x, train[key]["v"])
        for head in ["ce", "boundary"]:
            q[size + "-" + head] = mix(comp, data[size + head])[1]["half"]
    pred = {}
    metrics = {}
    for k, idx in q.items():
        r = regret(obs, idx)
        wrong = (np.arange(9)[None, :] < idx[:, None]) != (diff > 0)
        np.testing.assert_allclose((abs(diff) * wrong).sum(1), r, atol=1e-7)
        assert np.isfinite(r).all()
        pred[k + "-qty"] = grid[idx]
        pred[k + "-regret"] = r
        metrics[k] = float(r.mean())
    if panel in ("test", "rewrite", "dispatch"):
        with np.load(root.parent / "statistics.npz", allow_pickle=False) as ref:
            pre = "dispatch-bolt" if panel == "dispatch" else "test-bolt"
            checkkey = "rewrite" if panel == "rewrite" else pre
            L = ref[pre + "-L"]
            np.testing.assert_allclose(obs - obs.min(1)[:, None], ref[pre + "-regret"], atol=1.0e-7)
            for size in ("2B", "9B"):
                for model, key in [("half", "raw"), ("ce", "480-ce"), ("boundary", "480-boundary")]:
                    u = ref[checkkey + "-" + size + "-" + key]
                    idx = (L[:, 1] + u[:, None] * (L[:, 0] - L[:, 1])).argmin(1)
                    np.testing.assert_array_equal(q[size + "-" + model], idx)
    return pred, metrics


def run():
    for k, v in read("lock.json").items():
        assert sha(k) == v, k
    fit = read("fit.json")
    allpred = {}
    means = {}
    comparisons = {}
    for panel in ["fresh", "test", "rewrite", "dispatch"]:
        data = materialize() if panel == "fresh" else load(panel)
        pred, means[panel] = evaluate(panel, data, fit)
        allpred.update({panel + "-" + k: v for k, v in pred.items()})
        if panel == "fresh":
            for size in ["2B", "9B"]:
                for k in ["half", "full", "unit"]:
                    key = size + "-" + k
                    comparisons[key] = compare(
                        pred[size + "-weighted-regret"] - pred[key + "-regret"]
                    )
                    comparisons[key]["changed"] = int(
                        (pred[size + "-weighted-qty"] != pred[key + "-qty"]).sum()
                    )
    last = 0.0
    for i, z in enumerate(sorted(comparisons.values(), key=lambda m: m["p"])):
        last = max(last, min(1.0, (6 - i) * z["p"]))
        z["holm"] = last
    return allpred, {"means": means, "comparisons": comparisons}


def verify(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            verify(a[k], b[k])
    else:
        np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    pred, metrics = run()
    if a.write:
        save("results.json", metrics)
        with (root / "predictions.npz").open("xb") as f:
            np.savez_compressed(f, **pred)
    verify(metrics, read("results.json"))
    verify(pred, load("predictions"))
    for panel, s in metrics["means"].items():
        print(panel, {k: round(v, 4) for k, v in s.items()})
    for name, x in metrics["comparisons"].items():
        print(name, {k: round(v, 5) for k, v in x.items()})
    print(
        "PASS all 2816 pairs, original orders, regret decomposition, confidence intervals and paired tests."
    )
