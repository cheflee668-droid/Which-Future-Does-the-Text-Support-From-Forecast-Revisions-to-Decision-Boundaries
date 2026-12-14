import numpy as np
import pytest

from decisionjev.inventory import Policy, calibration_floor, orders, paired_metrics, thresholds
from decisionjev.records import records
from decisionjev.training import Batch, fit

LINES = np.array([[2.0, 0.0], [0.0, 2.0]])


def test_order_boundary_and_exact_tie():
    assert thresholds(LINES) == [(0.5, 0, 1)]
    assert orders(LINES[None], 0.5)[0] == 0
    assert orders(LINES[None], 0.501)[0] == 1
    assert calibration_floor(LINES, 0.5, 0) == 2
    assert calibration_floor(LINES, 0.4, 0) == 2
    assert calibration_floor(LINES, 0.6, 0) == 0
    with pytest.raises(ValueError):
        orders(LINES[None], 1.01)


def test_delivery_precedes_third_period_demand():
    p = Policy(grid=(0, 10), initial=0.0, buy=0.0, hold=0.0, shortage=1.0, capacity=6.0)
    np.testing.assert_array_equal(p.costs([[0, 4, 7]]), [[11, 5]])


def test_ineligible_orders_do_not_change_after_a_swap():
    costs = np.array([[[0, 1], [0, 2]]] * 2)
    summary = paired_metrics(costs, [0.9, 0.1], np.array([0, 1]), [[1, 0], [0, 1]])
    assert summary["solved"] == 1
    assert summary["eligible"] == summary["distinct"] == summary["swap"] == 0
    with pytest.raises(ValueError):
        paired_metrics(costs, [0.9, 0.1], [0, 0], [[1, 0], [0, 1]])


def test_partial_record_rejected():
    with pytest.raises(ValueError):
        records("Filed record a: the existing demand plan stays in force throughout the horizon.")


def test_readout_fits_small_separable_batch():
    x = np.array([[1.0], [-1.0], [2.0], [-2.0]])
    logits = np.zeros((4, 2, 2))
    data = Batch(x, logits, np.stack([LINES] * 4), np.array([0, 1, 0, 1]))
    for head in fit(data, data, penalties=(0.1, 0.01)).values():
        np.testing.assert_array_equal(head.predict(x, logits) > 0.5, [True, False, True, False])
        assert head.rms == pytest.approx(np.sqrt(2.5))
