"""Tests for WA / UA / macro-F1 (stage 1, T1.7).

Hand-computed so the definitions cannot drift.
"""

import numpy as np
import pytest

from ser.metrics import confusion_matrix, macro_f1, metrics_from_predictions, wa_ua


def test_hand_computed_confusion_matrix():
    # 3 classes, 8 samples
    cm = np.array([[2, 1, 0],
                   [0, 3, 0],
                   [1, 0, 1]])
    out = wa_ua(cm)
    assert out["wa"] == pytest.approx(6 / 8)                      # 0.75
    # recalls: 2/3, 3/3, 1/2 -> mean
    assert out["ua"] == pytest.approx((2 / 3 + 1 + 1 / 2) / 3)    # 0.72222
    # F1: 0.6667, 0.8571, 0.6667 -> mean
    assert macro_f1(cm) == pytest.approx((2 / 3 + 6 / 7 + 2 / 3) / 3)  # 0.73016


def test_perfect_predictions():
    y = list(range(6)) * 3
    out = metrics_from_predictions(y, y)
    assert out["wa"] == pytest.approx(1.0)
    assert out["ua"] == pytest.approx(1.0)
    assert out["f1"] == pytest.approx(1.0)
    assert out["score"] == pytest.approx(2.0)


def test_single_class_present():
    """Only NEU appears: UA is NEU recall, not diluted by absent classes."""
    y_true = [4, 4, 4]
    y_pred = [4, 4, 0]
    out = metrics_from_predictions(y_true, y_pred)
    assert out["wa"] == pytest.approx(2 / 3)
    assert out["ua"] == pytest.approx(2 / 3)  # only class 4 has support


def test_confusion_matrix_matches_manual_count():
    cm = confusion_matrix([0, 0, 1, 2, 2, 2], [0, 1, 1, 2, 2, 0], n_classes=3)
    assert cm.tolist() == [[1, 1, 0], [0, 1, 0], [1, 0, 2]]


def test_invalid_inputs():
    with pytest.raises(ValueError):
        confusion_matrix([0, 1], [1], n_classes=3)
    with pytest.raises(ValueError):
        confusion_matrix([0, 7], [0, 1], n_classes=3)
    with pytest.raises(ValueError):
        wa_ua(np.zeros((3, 3), dtype=np.int64))


def test_random_predictions_are_near_chance():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 6, 6000)
    y_pred = rng.integers(0, 6, 6000)
    out = metrics_from_predictions(y_true, y_pred)
    assert 0.14 < out["wa"] < 0.19
    assert 0.14 < out["ua"] < 0.19


def test_per_class_rates_match_manual():
    from ser.metrics import per_class_rates

    cm = np.array([[2, 1, 0],
                   [0, 3, 0],
                   [1, 0, 1]])
    r = per_class_rates(cm)
    np.testing.assert_allclose(r["recall"], [2 / 3, 1.0, 1 / 2])
    np.testing.assert_allclose(r["precision"], [2 / 3, 3 / 4, 1.0])
    np.testing.assert_allclose(r["support"], [3, 3, 2])
    np.testing.assert_allclose(r["f1"], [2 / 3, 6 / 7, 2 / 3])


def test_zero_predicted_class_has_zero_precision():
    from ser.metrics import per_class_rates

    cm = np.array([[2, 0],
                   [0, 0]])  # class 1 never predicted and has no support
    r = per_class_rates(cm)
    assert r["precision"][1] == 0.0
    assert r["recall"][1] == 0.0
    assert np.isfinite(r["f1"]).all()
