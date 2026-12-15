"""Independent NumPy check of Tables 1-4, the supervised row in Table 5 and Figures 1-4. Run python check.py."""

import re
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
z = np.load(root / "statistics.npz", allow_pickle=False)


def extract(name):
    """Read numeric cells from each typeset row, excluding model labels."""
    out = []
    for line in (root / "tables" / (name + ".tex")).read_text(encoding="utf8").splitlines():
        line = re.sub(r"\\readerid\{([^{}]+)\}", r"\1", line)
        if " & " not in line or line.startswith(("Selector", "\\")):
            continue
        cells = line.split(" & ")
        numeric = " ".join(cells[1 if name == "operative_language" else 2 :])
        out.append([float(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?", numeric)])
    return np.array(out)


def check(actual, expected, tolerance):
    a = np.asarray(actual)
    b = np.asarray(expected)
    assert a.shape == b.shape, (a.shape, b.shape)
    assert np.all(np.abs(a - b) <= np.asarray(tolerance) + 1.0e-10), (a, b, a - b)


def interval(delta):
    rng = np.random.default_rng(823617)
    n = len(delta)
    means = np.concatenate([delta[rng.integers(n, size=(500, n))].mean(1) for _ in range(40)])
    return np.quantile(means, [0.025, 0.975])


def study(key):
    L = z[key + "-L"]
    truth = z[key + "-truth"]
    R = z[key + "-regret"]
    idx = np.arange(len(truth))
    assert np.array_equal(L[::2], L[1::2]) and np.all(truth[::2] != truth[1::2])
    authorized = L[idx, truth]
    gold = authorized.argmin(1)
    eligible = gold[::2] != gold[1::2]

    def score(u):
        hit = (u > 0.5) == (truth == 0)
        acc = np.where(u == 0.5, 0.5, hit)
        both = (hit & (u != 0.5)).reshape(-1, 2).all(1)
        q = (L[:, 1] + u[:, None] * (L[:, 0] - L[:, 1])).argmin(1)

        def pair(a):
            return a.reshape(-1, 2).mean(1)

        loss = pair(R[idx, q])
        swap = pair(R[idx, q[idx ^ 1]]) - loss
        excess = authorized[idx, q] - authorized.min(1)
        changed = q[::2] != q[1::2]
        assert not np.any(changed & ~eligible)
        return {
            "both": both,
            "acc": acc,
            "q": q,
            "loss": loss,
            "swap": swap,
            "excess": excess,
            "changed": changed,
        }

    return L, truth, eligible, score


def read_table(name):
    return [
        line.split(" & ")
        for line in (root / "tables" / (name + ".tex")).read_text(encoding="utf8").splitlines()
        if " & " in line and line.rstrip().endswith(r"\\")
    ]


def numbers(cells):
    return [float(x) for x in re.findall(r"[+-]?\d+\.\d+", " ".join(cells))]


def run_statistics():
    keys = [
        "history",
        "transformer",
        "resnet",
        "chronos_bolt",
        "chronos2",
        "tirex",
        "tirex2",
        "sundial",
        "doublecast",
        "direct",
        "dir2B",
        "dir9B",
        "anc2B",
        "anc9B",
        "Mistral-full",
        "2B-full",
        "9B-full",
    ]
    methods = [row for row in read_table("operative_wit") if len(row) == 7 and row[0] != "Method"]
    assert len(methods) == len(keys)
    header = next(row for row in read_table("operative_wit") if row[0] == "Method")
    assert header[1:] == [r"\makebox[51pt]{\textbf{MSE}}", r"\makebox[51pt]{\textbf{MAE}}"] * 2 + [
        r"\makebox[51pt]{\textbf{MSE}}",
        r"\makebox[51pt]{\textbf{MAE}} \\",
    ]
    assert "DoubleCast" in methods[8][0] and "Qwen3.5-9B" in methods[11][0]
    assert all(
        np.all(z["runs-" + k][:, ::2] + 1.0e-10 >= z["runs-" + k][:, 1::2] ** 2) for k in keys
    )
    all_means = []
    for cells, k in zip(methods, keys):
        x = z["runs-" + k]
        all_means.append(x.mean(0))
        for j, c in enumerate(cells[1:]):
            data = numbers([c.split(r"\phantom")[0]])
            ref = [x[:, j].mean()]
            if len(x) == 3:
                ref.append(x[:, j].std(ddof=1))
            else:
                assert len(x) == 1
            check(data, ref, 0.0005)
    for j, row in enumerate(methods):
        assert [r"\mathbf" in c for c in row[1:]] == (np.argmin(all_means, axis=0) == j).tolist()
    print("PASS Table 1. All 102 means, 54 sample SDs and six minima.")
    row = next(r for r in read_table("operative_notice") if r[0] == "Supervised selector")
    assert all(r"\pm" not in c for c in row)
    check(z["selector-runs"].mean(0), numbers(row[1:]), [0.05, 0.05, 0.0005, 0.05, 0.0005, 0.005])
    print("PASS archived selector. Six supervised selector means, no SD in the row.")


def inventory():
    L, truth, el, score = study("test-bolt")
    table = []
    fam = z["family"]
    names = [
        "blind",
        "lexical",
        "overlap",
        "2B-raw",
        "2B-480-ce",
        "2B-480-boundary",
        "9B-raw",
        "9B-480-ce",
        "9B-480-boundary",
        "grammar",
    ]
    for k in names:
        v = score(z["rewrite-" + k])
        metrics = [v["acc"].mean(), v["both"].mean()]
        metrics.extend(
            v["both"][fam == f].mean() for f in ["Authority", "Revision", "Reference", "Scope"]
        )
        table.append(
            [*(100 * np.array(metrics)), v["excess"].mean(), v["loss"].mean(), v["swap"].mean()]
        )
    check(table, extract("operative_language"), [0.05] * 6 + [0.0005, 0.005, 0.005])
    print("PASS Half. Individual and joint accuracy, four constructions and costs.")
    table = []
    contrasts = read_table("paired_inventory")[1:]
    assert len(contrasts) == 4
    for pos, size in enumerate(["2B", "9B"]):
        a, b = [score(z[p + size + "-raw"]) for p in ["test-bolt-", "rewrite-"]]
        for v in (a, b):
            counts = [
                np.sum(el & (v["both"] == i) & (v["changed"] == j))
                for i in [True, False]
                for j in [True, False]
            ]
            table.append(
                [v["both"].sum(), *counts, v["changed"].sum(), v["loss"].mean(), v["swap"].mean()]
            )
        lost = a["both"] & ~b["both"]
        diff = (a["q"] != b["q"]).reshape(-1, 2).any(1)
        delta = b["loss"] - a["loss"]
        check([delta.mean(), *interval(delta)], numbers(contrasts[pos + 2][4:]), 0.0005)
        acc = b["both"].astype(float) - a["both"]
        rng = np.random.default_rng(823617)
        draw = rng.multinomial(320, np.full(320, 1 / 320), size=20000)
        bounds = np.quantile(draw @ acc / 320, [0.025, 0.975])
        check(100 * np.r_[acc.mean(), bounds], numbers(contrasts[pos][4:6]), 0.05)
        count = 1
        for start in range(0, 99999, 1024):
            signs = 2 * rng.integers(0, 2, size=(min(1024, 99999 - start), 320)) - 1
            count += np.count_nonzero(np.abs(signs @ acc) >= abs(acc.sum()) - 1e-12)
        assert 2 * count / 100000 < 0.001 and "<0.001" in contrasts[pos][-1]
        print(
            size,
            "accuracy drop (pp)",
            100 * (a["both"].mean() - b["both"].mean()),
            "regret change",
            delta.mean(),
            "95% interval",
            interval(delta),
        )
        if size == "9B":
            assert (lost.sum(), (lost & ~el).sum(), (lost & ~diff).sum(), diff.sum()) == (
                95,
                78,
                85,
                19,
            )
            assert (int((a["swap"] > 1e-9).sum()), int((a["swap"] < -1e-9).sum())) == (46, 1)
    check(table, extract("transitions"), [0] * 6 + [0.005, 0.005])
    print("PASS Half paired transition analysis.")
    c, o = z["example-means"]
    difference = c - o
    assert np.flatnonzero(abs(difference) > 1e-6).tolist() == list(range(6, 12))
    check(c[6:12] / o[6:12], np.full(6, 1.25), 1.0e-6)
    assert round(difference.sum()) == 157
    assert z["grid"][L[0].argmin(1)].tolist() == [1600, 1600]
    print("PASS Figure 1. Extra demand", difference.sum(), "units. Both plans favor 1600.")
    table = []
    for key in ["test-bolt", "test-sun", "dispatch-bolt", "dispatch-sun"]:
        L, truth, el, score = study(key)
        q0 = z[key + "-base"].argmin(1)
        base = z[key + "-regret"][np.arange(len(q0)), q0].mean()
        equal = score(np.full(len(truth), 0.5))["loss"]
        gold = score(1.0 - truth)["loss"]
        small, large = [score(z[key + "-" + size + "-raw"])["loss"] for size in ("2B", "9B")]
        delta = large - equal
        table.append(
            [
                el.sum(),
                len(el),
                base,
                equal.mean(),
                gold.mean(),
                small.mean(),
                large.mean(),
                delta.mean(),
                *interval(delta),
            ]
        )
    t = np.asarray(table)
    check(t[:, :8], extract("orders"), [0, 0] + [0.005] * 5 + [0.0005])
    check(t[:, -3:], [numbers(r[4:]) for r in read_table("equal_ci")], 0.0005)
    print("PASS Half baseline checks. Five policies, paired intervals and rewrite tests.")


def sign_test(loss, groups):
    g = np.bincount(groups, weights=loss)
    rng = np.random.default_rng(823617)
    n = len(g)
    if n <= 16:
        null = np.zeros(1)
        for x in g:
            null = np.concatenate((null + x, null - x))
        return np.mean(np.abs(null) >= abs(g.sum()) - 1e-12)
    # Reproduce the order of random draws in the archived paired test.
    rng.multinomial(n, np.ones(n) / n, size=20000)
    signs = 2 * rng.integers(0, 2, size=(99999, n)) - 1
    return (1 + np.count_nonzero(np.abs(signs @ g) >= abs(g.sum()) - 1.0e-12)) / 100000


def wit():
    table = []
    curves = []
    for j, d in enumerate(["energy", "economy", "politics"]):
        sl = slice(j * 38, (j + 1) * 38)
        a, b, base = [z[k][sl] for k in ("A", "B", "baseline")]
        groups = z[d + "-groups"]
        n = groups.max() + 1
        donors = z[d + "-donors"]
        assert all(np.array_equal(np.sort(p), np.arange(38)) for p in donors)
        assert np.all(donors != np.arange(38))
        rng = np.random.default_rng(20261213 + j)
        draws = rng.integers(n, size=(20000, n))
        counts = np.bincount(groups)[draws].sum(1)
        for reader in ["Mistral", "2B", "9B"]:
            w = z["wit-" + reader][sl]
            # Row i is a recipient, column j the report whose score is inserted.
            errors = base[:, None] - 2 * b[:, None] * w + a[:, None] * w**2
            own = errors.diagonal()
            restricted = errors[np.arange(38), donors].mean(0) - own
            totals = np.bincount(groups, weights=restricted)
            ci = np.quantile(totals[draws].sum(1) / counts, [0.025, 0.975])
            signed = 2 * np.cov(b, w)[0, 1]
            scale = -np.cov(a, w**2)[0, 1]
            all_donors = errors[~np.eye(38, dtype=bool)].mean() - own.mean()
            np.testing.assert_allclose(signed + scale, all_donors, atol=1e-10)
            table.append(
                [
                    base.mean(),
                    own.mean(),
                    (base - own).mean(),
                    sign_test(own - base, groups),
                    signed,
                    scale,
                    all_donors,
                    restricted.mean(),
                    *ci,
                ]
            )
            if d == "politics":
                curves.extend([2 * (b * w).mean(), (a * w * w).mean()])
            if d == "economy" and reader == "9B":
                print("Economy 9B MSE reduction (%)", 100 * (1 - own.mean() / base.mean()))
    t = np.array(table)
    for k in range(3):
        p = t[k::3, 3]
        order = np.argsort(p)
        p[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.array([3, 2, 1])))
    paired = read_table("operative_witci")[1:]
    cov = read_table("operative_witcov")[1:]
    assert len(paired) == 27 and len(cov) == 9
    for i in range(9):
        d, k = divmod(i, 3)
        first, second = z["runs-sundial"], z["runs-" + ["Mistral", "2B", "9B"][k] + "-full"]
        check(t[i, :2], [x[:, 2 * d].mean() for x in [first, second]], 1.0e-10)
        pair = paired[[0, 6, 9][k] + d]
        check([-t[i, 2], t[i, 3]], numbers([pair[3], pair[5]]), 0.00005)
        cells = cov[i]
        check(
            t[i, 4:],
            [numbers([x])[0] for x in cells[2:5]] + numbers([cells[5]]),
            0.005 if d == 2 else 0.0005,
        )
    w = z["wit-9B"][:38]
    a = z["A"][:38]
    b = z["B-seed"][:, :38]
    h = z["energy-donors"]
    delta = (2 * b[:, None, :] * (w - w[h]) + a * (w[h] ** 2 - w**2)).mean((1, 2))
    check([delta.mean(), delta.std(ddof=1)], [0.300, 0.002], 0.0005)
    print(
        "PASS paired forecast controls. All nine Sundial differences, Holm tests, exchange effects and matched intervals."
    )
    coeffs = re.findall(r"\d+\.\d+", (root / "tables/curves.tex").read_text())
    check(curves, list(map(float, coeffs)), 5e-9)
    print("PASS Figure 3. All three pairs of quadratic coefficients.")


def overview():
    from statistics import NormalDist

    marks = (root / "figures/refined_marks.tex").read_text(encoding="utf8")

    def value(label):
        return marks.split("\\def\\" + label + "{")[1].split("}")[0]

    def align(logits):
        return np.mean([np.roll(v, i) for i, v in enumerate(logits)], axis=0)

    c = NormalDist().inv_cdf(0.75)
    k = 2 * np.exp(-c * c / 2.0)
    s = align(z["energy-logits"])
    p = np.exp(s - s.max())
    p /= p.sum()
    bars = [float(u.split("/")[1]) for u in value("WeightBars").split(",")]
    check(28 * p, bars, 0.000005)
    mean, med = z["energy-differences"]
    scale = min(mean, np.sqrt(2 / np.pi) * med / c)
    base = z["energy-baseline"]
    revised = base + np.sqrt(np.arange(1, 21)) * scale * (p @ [k, 1, 0, -1, -k])
    for label, curve in [("BaseCurve", base), ("NewCurve", revised)]:
        coords = [float(v) for v in re.findall(r",([\d.]+)\)", value(label))]
        check(92 - (curve - 1.6) * 32, coords, 0.0005)
    r = align(z["atlas-logits"])
    u = 1 / (1 + np.exp(r[1] - r[0]))
    L = z["atlas-cost"]
    hi, lo = L.argmin(1)
    gap = L[:, hi] - L[:, lo]
    tau = gap[1] / (gap[1] - gap[0])
    assert 0.5 < u < tau < 1
    assert np.argmin(u * L[0] + (1 - u) * L[1]) == lo
    # An affine competitor cannot undercut the winners in either interval
    # if it loses at 0, the intersection and 1.
    c = tau * L[0] + (1 - tau) * L[1]
    np.testing.assert_allclose(c[[hi, lo]], c.min(), atol=1e-10)
    check([u, 1 - u, tau], [float(value(n)) for n in ("ReaderU", "OtherU", "SwitchU")], 5e-9)
    check(
        [u, 1 - u, tau],
        [float(value(n)) for n in ("ReaderLabel", "OtherLabel", "SwitchLabel")],
        5e-5,
    )
    check(-gap[0], float(value("GapLabel")), 0.0005)
    assert value("LowOrder") == format(int(z["grid"][lo]), ",")
    assert value("HighOrder") == format(int(z["grid"][hi]), ",")
    print("PASS Half example. Frozen weight", u, "threshold", tau, "gap", -gap[0])


def switch_audit():
    """Check the order counts, excess identity and surrogate inequality for the two heads."""
    rows = [
        line.split(" & ")
        for line in (root / "tables/operative_objective.tex")
        .read_text(encoding="utf8")
        .splitlines()
        if " & Excess & " in line or " & Regret & " in line
    ]
    assert len(rows) == 8
    checked = 0
    for panel, size, n_eligible, correct, changed in [
        ("test", "2B", 128, 97, 2),
        ("test", "9B", 128, 119, 1),
        ("dispatch", "2B", 46, 38, 1),
        ("dispatch", "9B", 46, 39, 0),
    ]:
        prefix = panel + "-bolt"
        L, truth, eligible, score = study(prefix)
        eligible = np.repeat(eligible, 2)
        assert eligible.sum() == n_eligible
        weights = [z[prefix + "-" + size + "-480-" + t] for t in ("ce", "boundary")]
        ce, sw = map(score, weights)
        different = ce["q"] != sw["q"]
        assert different.sum() == changed and not (different & ~eligible).any()
        assert (eligible & (ce["excess"] < 1.0e-8)).sum() == correct
        assert different.reshape(-1, 2).any(1).sum() == changed
        if panel == "test" and size == "2B":
            assert np.all((weights[0][different] > 0.5) == (weights[1][different] > 0.5))
            assert np.all(sw["excess"][different] < 1.0e-8)
        if panel == "test" and size == "9B":
            assert np.all(ce["excess"][different] < 1.0e-8)
            check((sw["excess"] - ce["excess"]).sum(), 4.140, 0.0005)
            check(2 * (sw["loss"] - ce["loss"]).sum(), -14.318, 0.0005)
        for metric in ("excess", "loss"):
            row = rows.pop(0)
            if metric == "excess":
                assert row[3] == str(changed) + "/" + str(n_eligible)
            delta = sw[metric] - ce[metric]
            check(delta.mean(), float(row[4].strip("$")), 0.0005)
            # With at most two nonzero pair differences the smallest exact
            # two-sided sign-flip p is 1/2. Holm across four tests yields 1.
            assert row[6] == "$1.000$"
        for i, (a, b) in enumerate(L):
            idx, jdx = np.triu_indices(len(a), 1)
            slope = a - b
            denom = slope[idx] - slope[jdx]
            points = np.divide(
                b[jdx] - b[idx], denom, out=np.zeros_like(denom), where=np.abs(denom) > 1e-12
            )
            pts = np.unique(np.r_[0.0, points[(points > 0) & (points < 1)], 1.0])
            win = (b + np.mean([pts[:-1], pts[1:]], axis=0)[:, None] * slope).argmin(1)
            jumps = np.flatnonzero(np.diff(win))
            thresholds = pts[jumps + 1]
            auth = L[i, truth[i]]
            gaps = np.abs(auth[win[jumps + 1]] - auth[win[jumps]])
            for j, head in enumerate((ce, sw)):
                u = weights[j][i]
                assert 0 < u < 1 and not np.any(np.isclose(u, thresholds, rtol=0, atol=1e-12))
                y = 1 - 2 * int(truth[i])
                margin = y * (np.log(u / (1 - u)) - np.log(thresholds / (1 - thresholds)))
                excess = head["excess"][i]
                assert abs(excess - gaps[margin < 0].sum()) < 1e-7
                assert excess * np.log(2) <= gaps @ np.logaddexp(0.0, -margin) + 1e-7
                checked += 1
    assert checked == 3584
    print(
        "PASS Half changed orders, eight classification contrasts and",
        checked,
        "pointwise surrogate checks.",
    )


if __name__ == "__main__":
    import evidence

    evidence.verify(root, z)
    main_results = (root / "sections/results.tex").read_text(encoding="utf8")
    for size in ("2B", "9B"):
        values = z["scenario-" + size].mean(1)
        assert f"{values[0, 0] - values[1, 0]:.2f}" in main_results
        # The flat-shift contrasts are only in the numerical archive.
        expected = {"2B": 4.51, "9B": 8.03}[size]
        np.testing.assert_allclose(values[0, 2] - values[4, 2], expected, atol=0.005, rtol=0)

    # The main summary and the longer inventory table must agree within rounding.
    inv_rows = read_table("operative_ablation")[1:]
    assert len(inv_rows) == 6
    for j, size in enumerate(("2B", "9B")):
        for i, row in enumerate((2, 0, 1)):
            cells = inv_rows[j * 3 + row]
            assert "Qwen3.5-" + size in cells[0]
            check(
                z["plan-ablation-" + size][i],
                numbers([cells[k] for k in (2, 3, 6)]),
                [0.05, 0.0005, 0.005],
            )
    print("PASS Half ablations. All 18 overlapping values agree with the archived runs.")
    run_statistics()
    wit()
    inventory()
    overview()
    switch_audit()
    import subprocess
    import sys

    subprocess.run([sys.executable, str(root / "temporal/table.py")], check=True)
    subprocess.run([sys.executable, str(root / "temporal/dates_table.py")], check=True)
    subprocess.run([sys.executable, str(root / "policy/tables.py")], check=True)
    subprocess.run([sys.executable, str(root / "policy/eligibility.py")], check=True)

    print("Checking Full, contrasts with Half, and weather and text controls.", flush=True)
    for script in (
        "full/report.py",
        "full/ablation.py",
        "bridge/weather.py",
        "bridge/score_visibility.py",
        "bridge/inventory.py",
        "bridge/wit.py",
        "bridge/diagnose.py",
        "bridge/trace.py",
        "bridge/tables.py",
        "bridge/language_score.py",
        "bridge/contrast.py",
        "bridge/language_table.py",
    ):
        subprocess.run([sys.executable, str(root / script)], check=True)
