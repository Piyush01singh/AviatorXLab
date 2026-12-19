import numpy as np
import pytest

from src.evaluation.two_x import TARGET, blend, paired_test, prospective, rolling_predictions, scores


def test_future_test_is_sealed_and_stops_at_target(tmp_path):
    assert prospective(tmp_path)["count"] == 0
    row = (1, None, 2.0, np.full((6, 5), .6))
    assert paired_test([row] * (TARGET - 1))["passed"] is None
    assert paired_test([row] * TARGET + [None])["passed"]
    assert not paired_test([(1, None, 1.99, row[3])] * TARGET)["passed"]


def test_forecasts_ignore_current_and_future_outcomes():
    values = np.random.default_rng(8).uniform(1, 3, 300)
    _, before = rolling_predictions(values)
    values[217:] = 1
    _, after = rolling_predictions(values)
    for name in before:
        np.testing.assert_allclose(before[name][:68], after[name][:68])
        assert len(before[name]) == 150


def test_disagreements_and_constant_classifier():
    y = np.array([0, 1, 1, 0, 0])
    result = scores(y, np.array([0.2, 0.5, 0.9, 0.7, 0.1]))
    assert result["wins_vs_below"] == 2
    assert result["losses_vs_below"] == 1
    assert result["accuracy"] == 0.8
    assert scores(y, np.full(5, 0.485))["balanced_accuracy"] == 0.5


def test_online_blend_predicts_before_updating():
    p = blend(np.array([1, 0]), {"a": np.ones(2), "b": np.zeros(2)})
    assert p[0] == 0.5
    assert p[1] > 0.5
    with pytest.raises(ValueError):
        rolling_predictions([float("nan")] * 300)
