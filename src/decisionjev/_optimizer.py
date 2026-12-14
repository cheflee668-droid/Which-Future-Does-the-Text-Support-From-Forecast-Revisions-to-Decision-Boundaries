"""Newton steps for the regularized classification and switch losses."""

import numpy as np


def switches(lines):
    """Intervals of the lower envelope. Entry 0 is the cost at u=1."""
    left, right = lines[1], lines[0]
    m = right - left
    i, j = np.triu_indices(len(left), 1)
    d = m[i] - m[j]
    z = np.divide(left[j] - left[i], d, out=np.zeros(len(i)), where=np.abs(d) > 1.0e-12)
    t = np.unique(np.r_[0.0, z[(z > 0) & (z < 1)], 1.0])
    winners = (left + (0.5 * (t[1:] + t[:-1]))[:, None] * m).argmin(1)
    result = []
    for k in np.where(winners[1:] != winners[:-1])[0]:
        a, b = winners[k : k + 2]
        tau = t[k + 1]
        assert m[a] > m[b] and abs(left[a] + tau * m[a] - left[b] - tau * m[b]) < 1e-7
        result.append((float(tau), int(a), int(b)))
    return result


def risk(d, s):
    y = d["y"]
    i = d["idx"]
    L = d["L"]
    ce = np.logaddexp(0.0, -y * s).mean()
    u = np.exp(-np.logaddexp(0.0, -s))
    q = (L[:, 1] + u[:, None] * (L[:, 0] - L[:, 1])).argmin(1)
    realized = L[np.arange(len(y)), d["truth"]]
    delta = realized[np.arange(len(y)), q] - realized.min(1)
    wrong = y[i] * (s[i] - d["b"]) < 0
    if np.all(np.abs(s[i] - d["b"]) > 1.0e-8):
        gap = np.bincount(i, weights=d["raw"] * wrong, minlength=len(y))
        np.testing.assert_allclose(gap, delta, atol=1e-7)
    frac = delta.sum() / d["raw"].sum()
    return {
        "value": float(ce + frac),
        "ce": float(ce),
        "fraction": float(frac),
        "acc": float((s * y > 0).mean()),
    }


def optimize(d, design, offset, lam, kind):
    idx = np.arange(len(offset))
    weight = np.ones(len(idx)) / len(idx)
    th = np.zeros(len(idx))
    if kind == "boundary":
        idx = np.r_[idx, d["idx"]]
        th = np.r_[th, d["b"]]
        weight = np.r_[weight, d["w"]]
    y = d["y"][idx]
    M = design[idx] * y[:, None]
    a = y * (offset[idx] - th)

    def objective(v):
        return np.logaddexp(0.0, -a - M @ v) @ weight + 0.5 * lam * (v @ v)

    v = np.zeros(design.shape[1])
    for it in range(100):
        p = np.exp(-np.logaddexp(0.0, a + M @ v))
        grad = lam * v - M.T @ (weight * p)
        if np.linalg.norm(grad) < 1e-9:
            break
        H = (M.T * (weight * p * (1 - p))) @ M + lam * np.eye(len(v))
        step = np.linalg.solve(H, grad)
        fac = 1.0
        while objective(v - fac * step) > objective(v) - 1.0e-4 * fac * (grad @ step) + 1.0e-14:
            fac *= 0.5
            assert fac > 1.0e-10
        v -= fac * step
    assert np.linalg.norm(grad) < 1e-8
    return v
