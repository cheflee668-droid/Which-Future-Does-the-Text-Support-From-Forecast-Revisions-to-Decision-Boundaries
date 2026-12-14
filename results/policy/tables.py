import numpy as np
from orders import load, read, root


def rows(m):
    names = ["2B", "9B"]
    policy = []
    for key, label in [
        ("fresh", "New pairs (2,048)"),
        ("test", "Inventory (320)"),
        ("rewrite", "Rewrites (320)"),
        ("dispatch", "Dispatch (128)"),
    ]:
        row = [label]
        for size in names:
            a = [m["means"][key][size + "-" + k] for k in ("half", "full", "unit", "weighted")]
            row.extend([rf"$\mathbf{{{x:.3f}}}$" if x == min(a) else f"${x:.3f}$" for x in a])
        policy.append(" & ".join(row) + r" \\")
    tests = []
    for size in names:
        for k, label in [("half", "Half"), ("full", "Full"), ("unit", "Unit")]:
            d = m["comparisons"][size + "-" + k]
            p = d["holm"]
            row = [
                "New pairs",
                "Bolt",
                r"\readerid{Qwen3.5-" + size + "} Cost vs. " + label,
                "Regret",
                "${:+.3f}$".format(d["delta"]),
                "$[{:+.3f},{:+.3f}]$".format(d["lo"], d["hi"]),
                "$<0.001$" if p < 0.001 else f"${p:.3f}$",
            ]
            tests.append(" & ".join(row) + r" \\")
    return {"order_policy": policy, "policy_ci": tests}


def check(write=False):
    m = read("results.json")
    pred = load("predictions")
    for panel, metrics in m["means"].items():
        for name, reg in metrics.items():
            np.testing.assert_allclose(
                pred[panel + "-" + name + "-regret"].mean(), reg, rtol=1.0e-10
            )
    for k, v in m["comparisons"].items():
        delta = pred["fresh-" + k[:2] + "-weighted-regret"] - pred["fresh-" + k + "-regret"]
        np.testing.assert_allclose(v["delta"], delta.mean(), atol=1.0e-10)
        assert len(delta) == 4096
    for fn, lines in rows(m).items():
        text = "\n".join(lines) + "\n"
        path = root.parent / "tables" / (fn + ".tex")
        if write:
            path.write_text(text, encoding="utf8", newline="\n")
        assert path.read_text(encoding="utf8") == text
    print("PASS Table 3B and six paired comparisons in Table 19.")


if __name__ == "__main__":
    import sys

    check("--write" in sys.argv)
