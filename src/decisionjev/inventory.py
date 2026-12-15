"""Finite-grid inventory costs, optimal orders and paired exchanges (Equations 6–10)."""

from dataclasses import dataclass

import numpy as np

from ._optimizer import switches
from .records import records

GRID = (0, 400, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200)


@dataclass(frozen=True)
class Policy:
    grid: tuple = GRID
    buy: float = 0.25
    hold: float = 0.08
    shortage: float = 1.50
    initial: float = 300.0
    capacity: float = 2500.0
    delivery: int = 2
    rule: str = "full"

    def __post_init__(self):
        if self.rule not in ("full", "half"):
            raise ValueError("Expected a full or half probability rule")

    def costs(self, paths):
        """Evaluate all order quantities. Delivery precedes demand at index 2."""
        paths = np.asarray(paths, dtype=float)
        grid = np.asarray(self.grid, dtype=float)
        if paths.ndim != 2 or paths.shape[1] == 0 or not np.isfinite(paths).all():
            raise ValueError("Expected [paths, horizon] finite demand")
        if (
            grid.ndim != 1
            or not grid.size
            or np.any(np.diff(grid) <= 0)
            or grid[0] < 0
            or not np.isfinite(grid).all()
        ):
            raise ValueError("Grid must be nonempty, nonnegative and strictly increasing")
        stock = np.full((len(paths), len(grid)), self.initial, dtype=float)
        loss = np.broadcast_to(self.buy * grid, stock.shape).copy()
        for t, demand in enumerate(paths.T):
            if t == self.delivery:
                np.minimum(stock + grid, self.capacity, out=stock)
            stock -= np.maximum(demand, 0)[:, None]
            loss += self.shortage * np.maximum(-stock, 0)
            np.maximum(stock, 0, out=stock)
            loss += self.hold * stock
        return loss

    def candidates(self, notices, paths):
        """Compute baseline and plan costs without access to authorization or targets.

        Each row is a history. Full mixes the event and baseline costs with
        the stated event probability p. Half uses p/2 for sensitivity analysis.
        Both rules score exactly the same realized demand.
        """
        paths = np.maximum(np.asarray(paths, dtype=float), 0)
        if paths.ndim != 3 or len(paths) != len(notices) or not paths.shape[1]:
            raise ValueError("Expected one [draw, horizon] ensemble per history")
        n, m, h = paths.shape
        levels = np.broadcast_to(paths[:, None, :, :], (n, 3, m, h)).copy()
        mass = np.empty((n, 2))
        for i, text in enumerate(notices):
            for j, item in enumerate(records(str(text))):
                if (
                    item.end >= h
                    or item.start < 0
                    or (item.end < item.start and item.probability > 0)
                    or not 0 <= item.probability <= 1
                    or item.magnitude < -1
                ):
                    raise ValueError("Invalid plan probability, effect or interval")
                levels[i, j + 1, :, item.start : item.end + 1] *= 1 + item.magnitude
                mass[i, j] = item.probability * (0.5 if self.rule == "half" else 1.0)
        all_costs = self.costs(levels.reshape(-1, h)).reshape(n, 3, m, -1).mean(2)
        base = all_costs[:, 0]
        return base, base[:, None] + mass[..., None] * (all_costs[:, 1:] - base[:, None])


def orders(costs, weight):
    """Return zero-based grid indices. An exact tie selects the smaller order."""
    L = np.asarray(costs, dtype=float)
    u = np.asarray(weight, dtype=float)
    if L.ndim != 3 or L.shape[1] != 2 or not L.shape[2] or not np.isfinite(L).all():
        raise ValueError("Costs must have shape [notice, 2, order]")
    if u.shape not in [(), (len(L),)] or not np.isfinite(u).all() or np.any((u < 0) | (u > 1)):
        raise ValueError("Plan 1 weight must be in [0, 1]")
    return (L[:, 1] + u[..., None] * (L[:, 0] - L[:, 1])).argmin(-1)


def thresholds(lines):
    """Return (weight, order index before, order index after) on open intervals."""
    a = np.asarray(lines, dtype=float)
    if a.ndim != 2 or a.shape[0] != 2 or a.shape[1] < 1 or not np.isfinite(a).all():
        raise ValueError("Expected two finite cost lines per order")
    return switches(a)


def calibration_floor(lines, first_weight, truth):
    """Best excess under per-notice positive scaling, including an exact score tie."""
    lines = np.asarray(lines, dtype=float)
    if truth not in (0, 1) or not 0 <= first_weight <= 1:
        raise ValueError("Expected a zero-based plan index and a probability")
    costs = lines[truth]
    if first_weight in (0, 0.5, 1):
        idx = orders(lines[None], first_weight)[0]
        return float(costs[idx] - costs.min())
    y = 1 - 2 * truth
    if y * (first_weight - 0.5) > 0:
        return 0.0
    return float(
        sum(abs(costs[q] - costs[p]) for t, p, q in thresholds(lines) if y * (t - 0.5) >= 0)
    )


def paired_metrics(costs, weights, truth, realized):
    """Use adjacent rows for paired notices. Realized costs are evaluation-only."""
    L = np.asarray(costs, dtype=float)
    u = np.asarray(weights, dtype=float)
    label = np.asarray(truth)
    realized = np.asarray(realized, dtype=float)
    n = len(L)
    if (
        not n
        or n % 2
        or label.shape != (n,)
        or label.dtype.kind not in "iu"
        or not np.isin(label, [0, 1]).all()
        or u.shape != (n,)
        or realized.shape != (n, L.shape[-1])
        or not np.isfinite(realized).all()
    ):
        raise ValueError("Expected two notices and two realized cost rows per pair")
    if np.any(label[::2] == label[1::2]) or not np.array_equal(L[::2], L[1::2]):
        raise ValueError("Paired notices must share plan costs and have opposite rulings")
    idx = np.arange(n)
    chosen = orders(L, u)
    both = (((1 - 2 * label.astype(int)) * (u - 0.5) > 0).reshape(-1, 2)).all(1)
    different = chosen[::2] != chosen[1::2]
    best = L[idx, label]
    actual = realized[idx, chosen]
    swapped = realized[idx, chosen[idx ^ 1]]
    return {
        "pairs": n // 2,
        "solved": int(both.sum()),
        "eligible": int(np.count_nonzero(orders(L[::2], 0) != orders(L[::2], 1))),
        "distinct": int(different.sum()),
        "excess": float((best[idx, chosen] - best.min(-1)).mean()),
        "regret": float((actual - realized.min(-1)).mean()),
        "swap": float((swapped - actual).mean()),
    }
