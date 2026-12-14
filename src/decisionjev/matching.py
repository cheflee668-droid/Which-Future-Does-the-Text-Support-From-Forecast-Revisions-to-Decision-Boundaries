"""Three nonoverlapping donor maps using pre-origin history only."""

import numpy as np


def assignment(cost):
    """Dense shortest augmenting path algorithm with a primal-dual certificate."""
    n = len(cost)
    u = np.zeros(n + 1, dtype=int)
    v = u.copy()
    p = u.copy()
    way = u.copy()
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        left = set(range(1, n + 1))
        low = np.full(n + 1, 10**11, dtype=np.int64)
        while True:
            i0 = p[j0]
            for j in sorted(left):
                c = cost[i0 - 1, j - 1] - u[i0] - v[j]
                if c < low[j]:
                    low[j] = c
                    way[j] = j0
            delta, j1 = min((low[j], j) for j in left)
            for j in range(n + 1):
                if j in left:
                    low[j] -= delta
                else:
                    u[p[j]] += delta
                    v[j] -= delta
            j0 = j1
            left.remove(j0)
            if p[j0] == 0:
                break
        while j0:
            j = way[j0]
            p[j0] = p[j]
            j0 = j
    ans = np.argsort(p[1:])
    assert np.array_equal(np.sort(p[1:]), np.arange(1, n + 1))
    assert (u[1:, None] + v[None, 1:] <= cost).all()
    assert cost[np.arange(n), ans].sum() == u[1:].sum() + v[1:].sum()
    return ans


def match(history):
    x = np.asarray(history, float)
    if x.ndim != 2 or x.shape[1] != 24 or not np.isfinite(x).all():
        raise ValueError("WIT matching expects 24 finite historical values per row")
    n = len(x)
    rows = np.arange(n)
    diff = np.diff(x, axis=1)
    norm = np.linalg.norm(diff, axis=1)
    if not np.all(norm > 0):
        raise ValueError("Constant histories cannot be ranked by normalized drift")
    features = np.column_stack([x[:, -1], (x[:, -1] - x[:, 0]) / norm, np.log(norm / np.sqrt(23))])
    delta = features[:, None, :] - features[None, :, :]
    ranks = (2 * (delta > 0) + (delta == 0)).sum(axis=1)
    dist = np.square(ranks[:, None] - ranks[None, :]).sum(-1)
    allowed = ~np.eye(n, dtype=bool)
    for k in range(5, 25):
        overlap = (x[:, None, :k] == x[None, :, -k:]).all(-1)
        allowed &= ~(overlap | overlap.T)
    donors = []
    remaining = allowed.copy()
    for _ in range(3):
        jj = assignment(np.where(remaining, dist, 10**7))
        if not remaining[rows, jj].all() or sorted(jj) != list(rows):
            raise ValueError("No eligible complete set of three donor permutations")
        remaining[rows, jj] = False
        donors.append(jj.tolist())
    d = np.sqrt(dist) / (2 * n)
    return {
        "donors": donors,
        "all": float(d[~np.eye(n, dtype=bool)].mean()),
        "eligible": float(d[allowed].mean()),
        "restricted": float(d[rows, donors].mean()),
        "allowed": int(allowed.sum()),
        "ranks": (ranks / (2 * n)).tolist(),
    }
