"""Linear plan and boundary heads. Training uses labels, never future demand."""

from dataclasses import dataclass

import numpy as np

from ._optimizer import optimize, risk, switches
from .forecast import aligned_scores

PENALTIES = (0.1, 0.01, 0.001, 0.0001, 0.00001)


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def offset(logits):
    scores = aligned_scores(logits)
    if scores.shape[-1] != 2:
        raise ValueError("Expected two plan options")
    return scores[..., 0] - scores[..., 1]


def design(costs, truth):
    """Record breakpoints and normalize their cost gaps across training notices."""
    lines = np.asarray(costs, float)
    labels = np.asarray(truth, dtype=int)
    if (
        labels.shape != (len(lines),)
        or not np.isin(labels, [0, 1]).all()
        or lines.ndim != 3
        or lines.shape[1] != 2
    ):
        raise ValueError("Expected [notice,2,order] costs and binary plan indices")
    index = []
    threshold = []
    gaps = []
    for i, options in enumerate(lines):
        for t, p, q in switches(options):
            index.append(i)
            threshold.append(np.log(t / (1 - t)))
            gaps.append(abs(options[labels[i], q] - options[labels[i], p]))
    raw = np.asarray(gaps)
    if raw.sum() == 0:
        raise ValueError("Need at least one switch with a positive authorized cost gap")
    return {
        "idx": np.asarray(index, dtype=int),
        "b": np.asarray(threshold),
        "raw": raw,
        "w": raw / raw.sum(),
        "y": 1.0 - 2 * labels,
        "L": lines,
        "truth": labels,
    }


@dataclass(frozen=True)
class Batch:
    features: np.ndarray
    logits: np.ndarray
    costs: np.ndarray
    truth: np.ndarray


@dataclass(frozen=True)
class Head:
    coefficients: np.ndarray
    rms: float
    penalty: float
    validation: float

    def predict(self, features, logits):
        return sigmoid(
            offset(logits) + (np.asarray(features, float) / self.rms) @ self.coefficients
        )


def fit(train: Batch, validation: Batch, penalties=PENALTIES) -> dict[str, Head]:
    """Fit both systems in the span of the training rows (Appendix B).

    The validation criterion is plan log loss plus the fraction of total
    switch cost missed. The penalty path runs from strongest to weakest.
    """
    x = np.asarray(train.features, dtype=float)
    z = np.asarray(validation.features, dtype=float)
    t = design(train.costs, train.truth)
    v = design(validation.costs, validation.truth)
    r = offset(train.logits)
    r_dev = offset(validation.logits)
    if (
        x.ndim != 2
        or z.shape != (len(v["y"]), x.shape[1])
        or len(x) != len(t["y"])
        or r.shape != t["y"].shape
        or r_dev.shape != v["y"].shape
    ):
        raise ValueError("The number of feature, cost, logit and label rows must agree")
    rms = float(np.sqrt(np.square(x).sum() / len(x)))
    if not np.isfinite(rms) or rms <= 0 or not np.isfinite(z).all():
        raise ValueError("Check the feature norms")
    if not len(penalties) or min(penalties) <= 0:
        raise ValueError("Expected positive regularization strengths")
    x = x / rms
    z = z / rms
    eig, u = np.linalg.eigh(x @ x.T)
    keep = eig > 1e-12
    projection = x.T @ (u[:, keep] / np.sqrt(eig[keep]))
    reduced = x @ projection
    fitted = {}
    for name in ("ce", "boundary"):
        options = []
        for lam in sorted(penalties, reverse=True):
            coef = projection @ optimize(t, reduced, r, lam, name)
            val = risk(v, r_dev + z @ coef)["value"]
            options.append(Head(coef, rms, float(lam), float(val)))
        fitted[name] = min(options, key=lambda h: h.validation)
    return fitted
