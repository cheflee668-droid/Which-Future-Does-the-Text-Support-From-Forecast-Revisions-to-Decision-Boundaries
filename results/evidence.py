"""Source data and numerical rows for the WIT component study and timing plot."""

import numpy as np

variants = ("full", "first", "hard", "unit", "flat", "raw")
labels = ("Full model", "Single order", "Top effect", "Equal sizes", "Flat profile", "Uncapped")


def rows(z):
    m = np.concatenate([z["scenario-" + s] for s in ("2B", "9B")], axis=2)
    assert m.shape == (6, 3, 6)
    means = m.mean(1)
    sd = m.std(1, ddof=1)
    assert np.max(sd[:, [1, 4]]) < 1e-8
    main = []
    for i, label in enumerate(labels):
        vals = [r"\textbf{Full model}" if i == 0 else label]
        for j, v in enumerate(means[i]):
            x = f"{v:.2f}"
            if v == max(means[:, j]):
                x = r"\mathbf{" + x + "}"
            if j % 3 != 1:
                x += r"{\pm}" + f"{sd[i, j]:.2f}"
            vals.append("$" + x + "$")
        main.append(" & ".join(vals) + r" \\")
        if i == 0:
            main.append(r"\midrule")
    inv = np.column_stack([z["plan-ablation-" + s] for s in ("2B", "9B")])
    plan = []
    for i, label in enumerate((r"\textbf{Full model}", "Single order", "Hard choice")):
        vals = [label]
        for j, v in enumerate(inv[i]):
            b = max(inv[:, j]) if j % 3 == 0 else min(inv[:, j])
            digits = (1, 3, 2)[j % 3]
            x = f"{v:.{digits}f}"
            if v == b:
                x = r"\mathbf{" + x + "}"
            vals.append("$" + x + "$")
        plan.append(" & ".join(vals) + r" \\")
    bars = []
    info = z["time-per-window"]
    assert info.shape == (4, 3, 3)
    for (method, y, color), runs in zip(
        [("Direct", 82, "ink"), ("SWiFT", 66, "sea"), ("Direct", 29, "ink"), ("SWiFT", 13, "sea")],
        info[[1, 0, 3, 2]],
    ):
        t = runs[:, 0]
        bars.append(
            rf"\timebar{{{method}}}{{{y}}}{{{color}}}"
            rf"{{{t.mean():.0f}}}{{{t.std(ddof=1):.0f}}}{{{np.max(runs[:, 1]):.2f}}}"
        )
    return {"design_rows": main, "plan_rows": plan, "time_rows": bars}


def verify(root, z):
    for name, lines in rows(z).items():
        assert (root / "tables" / (name + ".tex")).read_text(encoding="utf8").splitlines() == lines
    m = z["time-per-window"]
    t = z["sundial-ms"]
    assert np.all(m[:, :, 2] == np.asarray([53130, 13644] * 2)[:, None])
    np.testing.assert_allclose([t.mean(), t.std(ddof=1)], [9.24, 0.07], atol=0.005)
    times = m[:, :, 0].mean(1)
    speed = times[1::2] / (times[::2] + t.mean())
    np.testing.assert_allclose(speed, [4.6, 1.7], atol=0.05)
    print(
        "PASS archived ablations and timings. Six WIT and three inventory variants per model. Estimated serial speedups",
        speed,
    )
