import numpy as np
from pathlib import Path

from src.evaluation.stake import SESSION, evaluate, expanding_rates, load_session


def test_replay_respects_time_and_never_fits_on_holdout():
    rows, rejected = load_session(Path("data/live"), SESSION)
    assert len(rows) == 850
    assert rejected == {"quarantine": 1}
    assert all(r[0] != 8049992 for r in rows)
    report = evaluate(rows, rejected, SESSION)
    assert report["test_count"] == 425
    assert report["first_test_id"] == 8049969
    assert report["scores"]["Fixed baseline"]["2.0x"]["accuracy"] == 219 / 425
    assert report["scores"]["MLP"]["2.0x"]["accuracy"] == 208 / 425
    assert report["brier_improvement_interval"][0] < 0 < report["brier_improvement_interval"][1]
    alternate = rows[:425] + [(rid, ts, 1.0, probs, pred_ts, checksum)
                              for rid, ts, m, probs, pred_ts, checksum in rows[425:]]
    other = evaluate(alternate, rejected, SESSION)
    assert report["development"] == other["development"]
    assert report["selected"] == other["selected"]
    assert report["blend_weights"] == other["blend_weights"]


def test_rate_only_uses_resolved_rounds():
    y = np.zeros((10, 5))
    before = expanding_rates(y, 500)
    y[3:] = 1
    after = expanding_rates(y, 500)
    np.testing.assert_array_equal(before[:4], after[:4])
    assert (after[4:] > before[4:]).all()
    assert (np.diff(after) <= 0).all()
