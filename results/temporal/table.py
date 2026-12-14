"""Verify the timing contrasts and format the supplementary table."""

import argparse
import itertools
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from evaluate import load, read, root, run, score


def fmt(x, sd):
    return f"${x:.3f}" + r"\pm" + f"{sd:.3f}$"


def row(label, kind, r):
    g = r.get("groups", r["n"])
    low, high = r["interval"][0]
    return (
        " & ".join(
            [
                label,
                kind,
                str(r["n"]),
                str(g),
                fmt(r["base"][0], r["base_sd"][0]),
                fmt(r["reader"][0], r["sd"][0]),
                f"${r['delta'][0]:+.3f}$",
                f"$[{low:.3f},{high:.3f}]$",
                f"{r['base'][1]:.3f}",
                f"{r['reader'][1]:.3f}",
            ]
        )
        + r" \\"
    )


def main(paper, write):
    results, forecasts = run()
    weather = read("observations.json")
    assert not weather["exclusions"]
    cases = weather["cases"]
    assert len(cases) == len({x["product"] for x in cases}) == 60
    assert sum(len(x["filled"]) for x in cases) == 4
    assert sum(bool(x["filled"]) for x in cases) == 3
    expected = datetime(2025, 6, 10, 0, 30)
    parse = datetime.fromisoformat
    for i, x in enumerate(cases):
        origin = expected + timedelta(days=i * 9)
        assert origin == parse(x["origin"])
        assert max(parse(x[k]) for k in ("issue", "sent", "zone_issue")) <= origin - timedelta(
            minutes=31
        )
        assert parse(x["last"]) == origin - timedelta(minutes=36)
        assert parse(x["first"]) == origin + timedelta(minutes=24)
        assert not i or parse(x["start"]) >= parse(cases[i - 1]["end"]) + timedelta(days=1)
        assert all(0 < h < 168 for h in x["filled"])
    assert results["weather"]["wins"][0] == 26
    assert all(
        parse(v["public"].rstrip("Z")) < datetime(2025, 6, 1) for v in read("models.json").values()
    )
    for key, items in read("metrics.json").items():
        for field, val in items.items():
            np.testing.assert_allclose(results[key][field], val, rtol=1.0e-11, atol=1.0e-10)
    for k, v in load("forecasts.npz").items():
        np.testing.assert_allclose(forecasts[k], v, rtol=1.0e-11, atol=1.0e-10)
    z = load("numeric.npz")
    stats = load(paper / "statistics.npz")
    official = read("benchmark_scores.json")
    for key, name in [("wit_base", "Sundial"), ("wit_reader", "Qwen2.5-7B-full")]:
        data = z[key].reshape(3, 3, 38, 2).mean(2)
        np.testing.assert_allclose(data, official[name]["factual_mse_mae"], atol=1e-9, rtol=1e-9)
    print("PASS 3 seeds, 3 domains and 2 errors against the separate benchmark evaluation.")
    for name in ["energy-groups", "economy-groups", "politics-groups", "A", "B-seed"]:
        np.testing.assert_array_equal(z[name], stats[name])
    r = load("qwen.npz")
    scores = dict(zip(r["keys"], score(r["logits"]), strict=True))
    u = np.array([scores["wit/" + s] for s in z["factual_keys"]])
    exchange = []
    for name in ["energy", "economy", "politics"]:
        use = z["domains"] == name
        v = u[use]
        t = v[stats[name + "-donors"]]
        exchange.append((2 * stats["B"][use] * (v - t) + stats["A"][use] * (t**2 - v**2)).mean())
    print("Matched exchange MSE increases", exchange)
    np.testing.assert_allclose(exchange, [0.301, 1.112, 29.538], atol=0.0005)
    use = z["domains"] == "economy"
    valid = z["dates"][use] >= "2025-06-01"
    grp = z["economy-groups"][valid]
    diff = (z["wit_reader"] - z["wit_base"])[:, use, 0].mean(0)[valid]
    sums = np.array([diff[grp == g].sum() for g in np.unique(grp)])
    flips = np.array(list(itertools.product([-1, 1], repeat=len(sums))))
    p = np.mean(abs(flips @ sums) >= abs(sums.sum()) - 1e-10)
    print("Economy after June 1, group sums", sums, "two-sided p", p)
    assert p == 0.125 and len(sums) == 6 and (sums < 0).sum() == 5
    shift = forecasts["weather"] - forecasts["baseline"]
    obs = np.asarray([c["target"] for c in read("observations.json")["cases"]])
    benefit = 2 * (shift * (obs - forecasts["baseline"])).mean()
    penalty = np.square(shift).mean()
    print("Weather linear term / penalty", benefit, penalty, results["weather"]["block4"][0])
    np.testing.assert_allclose([benefit, penalty], [3.777, 6.286], atol=0.0005)
    np.testing.assert_allclose(results["weather"]["block4"][0], [-1.548, 5.972], atol=0.0005)
    rows = [
        row(n.title(), label, results[n + "-" + k])
        for k, label in [("all", "All"), ("early", "June 2025+")]
        for n in ["energy", "economy", "politics"]
        if n + "-" + k in results
    ]
    rows.extend(
        [
            r"\midrule",
            r"\multicolumn{10}{@{}l}{\textbf{B. Weather.} The revised forecast always uses the current bulletin.} \\",
        ]
    )
    rows.append(
        r"Prompt & Control & \(n\) & \(g\) & Control MSE & Revised MSE & \(\Delta\) & 95\% interval & MAE (C) & MAE (R) \\"
    )
    rows.extend(
        row(label, control, results[key + suffix])
        for suffix, control in [("", "Numerical"), ("-vs-stale", "Prior bulletin")]
        for key, label in [("weather", "Last value"), ("range", "Daily range")]
    )
    table = "\n".join(rows) + "\n"
    path = paper / "tables/timing_rows.tex"
    if write:
        path.write_text(table, encoding="utf8", newline="\n")
    assert path.read_text(encoding="utf8") == table
    print(
        "PASS timing table, prediction files, issuance times, 60 distinct reports and disjoint windows."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--paper", type=Path, default=root.parent)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    main(args.paper, args.write)
