import numpy as np
from pathlib import Path

from src.evaluation.stake import SESSION, evaluate, expanding_rates, load_session


def test_replay_respects_time_and_never_fits_on_holdout():
    rows, rejected = load_session(Path("archive"), SESSION)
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


def test_refit_checkpoints_match_causal_single_round_inference(tmp_path):
    import pandas as pd
    from src.api.inference import ModelRegistry, THRESHOLD_KEYS
    from src.evaluation.stake_refit import refit
    from src.features.builder import FeatureBuilder

    rows, _ = load_session(Path("archive"), SESSION)
    split = len(rows) // 2
    batch = refit(rows, split, tmp_path)
    registry = ModelRegistry(tmp_path)
    for index in (split, len(rows) - 1):
        # Give the server only known multipliers and an unknown next-round placeholder.
        frame = pd.DataFrame({"multiplier": [r[2] for r in rows[:index]] + [1.0]})
        x, *_ = FeatureBuilder(include_temporal=False).build(frame, drop_warmup=False)
        result = registry.run_inference(x)
        for name in ("XGBoost", "LSTM", "GRU"):
            expected = batch[f"{name} · refit"][index - split]
            actual = [result[name][key] for key in THRESHOLD_KEYS]
            np.testing.assert_allclose(actual, expected, atol=1e-4)


def test_post_flight_ledger_write_is_not_scored(tmp_path):
    import json

    archive = Path("archive")
    with (archive / "stake_collected_rounds.jsonl").open(encoding="utf-8") as f:
        record = next(row for row in map(json.loads, f) if row["session_id"] == SESSION)
    (tmp_path / "stake_collected_rounds.jsonl").write_text(json.dumps(record))
    (tmp_path / "quarantine_rounds.jsonl").write_text("")
    with (archive / "prediction_ledger.jsonl").open(encoding="utf-8") as f:
        entries = [row for row in map(json.loads, f) if row["round_id"] == record["round_id"]]
    path = tmp_path / "prediction_ledger.jsonl"
    path.write_text("\n".join(map(json.dumps, entries)))
    assert len(load_session(tmp_path, SESSION)[0]) == 1
    for row in entries:
        if "pre_round_forecast" in row:
            row["timestamp"] = record["timestamp"]
    path.write_text("\n".join(map(json.dumps, entries)))
    assert load_session(tmp_path, SESSION) == ([], {"invalid": 1})
