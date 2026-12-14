from itertools import permutations

import numpy as np
import pytest

from decisionjev.forecast import CAP, effect, exchange, revise, unit_shift, weights
from decisionjev.matching import match
from decisionjev.paths import quantile_paths
from decisionjev.prompts import event_questions


def test_position_bias_cancels_after_alignment():
    s = np.arange(5, dtype=float)
    logits = np.stack([np.roll(s, -j) for j in range(5)])
    np.testing.assert_allclose(weights(logits + [0, 8, 0, 0, -3]), weights(logits))
    assert effect(logits) < 0
    assert len(set(event_questions("A market", "A disruption"))) == 5


def test_ties_and_bad_inputs():
    np.testing.assert_allclose(weights(np.zeros((2, 2)), hard=True), [0.5, 0.5])
    for x in (np.ones((3, 2)), np.full((2, 2), np.inf)):
        with pytest.raises(ValueError):
            weights(x)


def test_shift_from_history():
    np.testing.assert_allclose(unit_shift(100.0, 1.0, 4), CAP * np.sqrt(np.arange(1, 5)))
    np.testing.assert_allclose(unit_shift(100.0, 1.0, 4, variant="uncapped")[-1], 200)
    np.testing.assert_array_equal(revise([1, 3, 4], [5, 6]), [5, 6])
    np.testing.assert_array_equal(revise([1, 1, 1], [5, 6], np.eye(5)), [5, 6])


def test_exchange_matches_every_derangement():
    e = np.arange(16, dtype=float).reshape(2, 4, 2) / 5 - 1
    h = np.array([[1, 2], [2, 2], [3, 4], [3, 1]])
    w = np.array([-0.5, 0, 0.25, 1.0])
    donors = np.array([p for p in permutations(range(4)) if all(j != i for i, j in enumerate(p))])
    result = exchange(e, h, w, donors)

    def mse(a):
        return np.square(e - h * a[:, None]).mean()

    loss = np.mean([mse(w[j]) for j in donors]) - mse(w)
    assert result["gain"] == pytest.approx(mse(np.zeros(4)) - mse(w))
    assert result["matched"] == pytest.approx(loss)
    assert result["unrestricted"] == pytest.approx(loss)
    with pytest.raises(ValueError):
        exchange(e, h, w, [[0, 1, 2, 3]])


def test_history_donors_are_disjoint_permutations():
    x = np.random.default_rng(1).normal(size=(8, 24))
    donors = np.array(match(x)["donors"])
    for row in donors:
        assert sorted(row) == list(range(8))
        assert np.all(row != np.arange(8))
    assert all(len(set(column)) == 3 for column in donors.T)
    with pytest.raises(ValueError):
        match(np.ones_like(x))


def test_quantile_rank_is_shared_across_time():
    q = quantile_paths([[10, 3], [0, 5]], np.array([0.25, 0.75]), 4)
    assert q.shape == (4, 2)
    assert (np.diff(q, axis=0) > 0).all()
    np.testing.assert_allclose(q.mean(0), [5, 4])
