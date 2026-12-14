"""Cyclic option scoring and signed forecast revisions (Equations 1–5)."""

from statistics import NormalDist

import numpy as np

MEDIAN = NormalDist().inv_cdf(0.75)
CAP = np.sqrt(2 / np.pi) / MEDIAN
KAPPA = 2 * np.exp(-(MEDIAN**2) / 2)
LEVELS = np.array([KAPPA, 1.0, 0.0, -1.0, -KAPPA])


def aligned_scores(logits, *, single=False):
    """Undo the cyclic rotations in prompts.py, then average logits, not probabilities.

    The last two axes are (rotation, answer letter). In rotation r, letter b
    denotes option (b + r) modulo K. Leading axes may index cases or batches.
    """
    a = np.asarray(logits, dtype=float)
    if a.ndim < 2 or a.shape[-2] != a.shape[-1] or a.shape[-1] < 2 or not np.isfinite(a).all():
        raise ValueError("Expected finite [..., K, K] logits, with K >= 2")
    if single:
        return a[..., 0, :]
    return np.mean([np.roll(a[..., r, :], r, axis=-1) for r in range(a.shape[-1])], axis=0)


def weights(logits, *, single=False, hard=False):
    """Softmax over aligned scores. Hard plan choices split exact ties evenly."""
    a = aligned_scores(logits, single=single)
    a = a - a.max(axis=-1, keepdims=True)
    p = (a == 0).astype(float) if hard else np.exp(a)
    return p / p.sum(axis=-1, keepdims=True)


def effect(logits, *, variant="full"):
    """Signed score for a WIT report. 'top' follows the first-maximum convention."""
    if variant not in {"full", "top", "unit", "single", "uncapped", "flat"}:
        raise ValueError(f"Unknown forecast variant {variant}")
    p = weights(logits, single=variant == "single")
    if p.shape[-1] != 5:
        raise ValueError("An event has five possible effects")
    if variant == "top":
        return LEVELS[p.argmax(-1)]
    return p @ (np.sign(LEVELS) if variant == "unit" else LEVELS)


def unit_shift(mean_change, median_change, horizon, *, variant="full"):
    """Absolute changes summarize history only. No target is needed."""
    mean = np.asarray(mean_change, dtype=float)
    median = np.asarray(median_change, dtype=float)
    if (
        horizon < 1
        or not np.isfinite(mean).all()
        or not np.isfinite(median).all()
        or np.any(mean < 0)
        or np.any(median < 0)
    ):
        raise ValueError("Expected nonnegative finite change statistics and a positive horizon")
    scale = mean if variant == "uncapped" else np.minimum(mean, median * CAP)
    profile = np.sqrt(np.arange(1, horizon + 1))
    if variant == "flat":
        profile.fill(profile.mean())
    return scale[..., None] * profile


def revise(history, baseline, logits=None, *, variant="full"):
    """Revise a point forecast. Pass None for a neutral request."""
    y = np.asarray(baseline, dtype=float)
    x = np.asarray(history, dtype=float)
    if (
        x.ndim < 1
        or x.shape[-1] < 2
        or y.ndim < 1
        or y.shape[-1] < 1
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected finite histories and nonempty baseline forecasts")
    if logits is None:
        return y.copy()
    changes = np.abs(np.diff(x, axis=-1))
    h = unit_shift(changes.mean(-1), np.median(changes, axis=-1), y.shape[-1], variant=variant)
    return y + h * effect(logits, variant=variant)[..., None]


def exchange(residuals, shifts, scores, donors=None):
    """Decompose excess MSE over all exchanges and evaluate optional matched maps.

    residuals = actual - baseline, axes [seed, window, lead]. The matched
    assignments are fixed permutations with no self-matches. Only the
    unrestricted exchange admits the sample-covariance identity.
    """
    e, h, w = (np.asarray(x, dtype=float) for x in (residuals, shifts, scores))
    if e.ndim != 3 or e.shape[1:] != h.shape or w.shape != (e.shape[1],) or len(w) < 2:
        raise ValueError("Expected [S,N,H], [N,H], [N] with N >= 2")
    if not all(np.isfinite(v).all() for v in (e, h, w)):
        raise ValueError("Nonfinite exchange input")
    a = (h * h).mean(-1)
    b = (e * h).mean((0, 2))
    return exchange_terms(a, b, w, donors)


def exchange_terms(a, b, w, donors=None):
    """Evaluate the same exchange from mean squared shifts and residual projections."""
    a, b, w = (np.asarray(v, dtype=float) for v in (a, b, w))
    if (
        w.ndim != 1
        or a.shape != w.shape
        or b.shape != w.shape
        or len(w) < 2
        or not np.isfinite([a, b, w]).all()
    ):
        raise ValueError("Expected three finite vectors with one entry per window")
    linear = float(2 * np.mean(b * w))
    penalty = float(np.mean(a * w * w))
    alignment = float(2 * np.cov(b, w, ddof=1)[0, 1])
    scale = float(-np.cov(a, w * w, ddof=1)[0, 1])
    result = {
        "gain": linear - penalty,
        "linear": linear,
        "penalty": penalty,
        "alignment": alignment,
        "scale": scale,
        "unrestricted": alignment + scale,
    }
    if donors is not None:
        j = np.asarray(donors)
        ids = np.arange(len(w))
        if (
            j.ndim != 2
            or not len(j)
            or j.shape[1] != len(w)
            or j.dtype.kind not in "iu"
            or np.any(np.sort(j, axis=1) != ids)
            or np.any(j == ids)
        ):
            raise ValueError("Each donor map must be a permutation with no fixed points")
        result["matched"] = float((2 * b * (w - w[j]) + a * (w[j] ** 2 - w**2)).mean())
    return result
