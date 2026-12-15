"""Check or regenerate the date-restricted table from paired, per-seed errors."""

import sys
from pathlib import Path

import numpy as np


def table(root):
    with (
        np.load(root / "temporal/numeric.npz") as d,
        np.load(root / "statistics.npz") as ref,
        np.load(root / "temporal/dates_all.npz") as f,
    ):
        losses = dict(f)
        np.testing.assert_allclose(losses["Sundial"], d["wit_base"], atol=1.0e-8)
        for size in ("Mistral", "2B", "9B"):
            v = ref["wit-" + size]
            target = d["wit_base"][:, :, 0] - 2 * v * ref["B-seed"] + v * v * ref["A"]
            np.testing.assert_allclose(losses[size][:, :, 0], target, atol=1e-8)
            np.testing.assert_allclose(
                losses[size].reshape(3, 3, 38, 2).mean(2).reshape(3, 6),
                ref["runs-" + size + "-full"],
                atol=1e-8,
            )
        losses["earlier"] = d["wit_reader"]
        rows = []
        for cutoff, label in [("2025-06-01", "Jun 2025"), ("2026-04-01", "Apr 2026")]:
            if rows:
                rows.append(r"\midrule")
            for name in ["energy", "economy"]:
                ix = d["domains"] == name
                use = d["dates"] >= cutoff
                g = len(set(d[name + "-groups"][use[ix]]))
                selected = use & ix
                row = [label if name == "energy" else "", name.title(), str(selected.sum()), str(g)]
                for k in ("Sundial", "Mistral", "earlier", "2B", "9B"):
                    suffix = r"^{\dagger}" if label == "Jun 2025" and k in ("2B", "9B") else ""
                    row += [f"${v:.3f}{suffix}$" for v in losses[k][:, selected].mean((0, 1))]
                rows.append(" & ".join(row) + r" \\")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    value = table(root)
    dst = root / "tables/dates_rows.tex"
    if "--write" in sys.argv:
        dst.write_text(value, encoding="utf8", newline="\n")
    assert dst.read_text(encoding="utf8") == value
    print("PASS the date-restricted table, 40 cells including all retrospective comparisons.")
