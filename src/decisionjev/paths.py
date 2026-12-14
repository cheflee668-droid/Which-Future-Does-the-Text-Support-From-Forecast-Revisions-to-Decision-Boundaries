"""Coherent trajectories from marginal quantiles."""

import numpy as np


def quantile_paths(q_mat: np.ndarray, q_levels: np.ndarray, n_samples: int = 25) -> np.ndarray:
    """Convert [Q, H] quantile curves to [n_samples, H] coherent quantile-grid trajectories."""
    Q = np.asarray(q_mat, dtype=np.float64)
    ql = np.asarray(q_levels, dtype=np.float64)
    if (
        Q.ndim != 2
        or not Q.shape[1]
        or ql.shape != (len(Q),)
        or len(Q) < 2
        or not np.isfinite(Q).all()
        or not np.isfinite(ql).all()
        or np.any(np.diff(ql) <= 0)
        or ql[0] < 0
        or ql[-1] > 1
        or not isinstance(n_samples, int)
        or n_samples < 1
    ):
        raise ValueError(
            "Expected ordered quantile levels, finite curves and a positive sample count"
        )
    u = (np.arange(n_samples, dtype=np.float64) + 0.5) / float(n_samples)
    Q = np.sort(Q, axis=0)  # Enforce non-crossing.
    H = Q.shape[1]
    out = np.empty((n_samples, H), dtype=np.float64)
    for t in range(H):
        col = Q[:, t]
        # Interior linear interpolation + conservative linear tail extrapolation
        vals = np.interp(u, ql, col)
        low_mask = u < ql[0]
        if np.any(low_mask) and ql.size >= 2:
            slope_lo = (col[1] - col[0]) / max(ql[1] - ql[0], 1e-6)
            vals[low_mask] = col[0] + slope_lo * (u[low_mask] - ql[0])
        hi_mask = u > ql[-1]
        if np.any(hi_mask) and ql.size >= 2:
            slope_hi = (col[-1] - col[-2]) / max(ql[-1] - ql[-2], 1e-6)
            vals[hi_mask] = col[-1] + slope_hi * (u[hi_mask] - ql[-1])
        out[:, t] = vals
    return out
