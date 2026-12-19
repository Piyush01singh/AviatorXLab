import pytest
from src.api.inference import forecast_summary, THRESHOLD_KEYS
from src.collector.ledger import PredictionLedger, ImmutabilityViolationError
from src.collector.live_manager import LiveManager
from src.collector.parser import ParsedEvent


def test_missing_model_never_dilutes_ensemble_or_claims_calibration():
    values = dict.fromkeys(THRESHOLD_KEYS, 0.75)
    result = forecast_summary({"available": values, "absent": {}},
                              {"champion_model": "Ensemble"},
                              {"model_names": ["available", "absent"], "weights": [0.25, 0.75]})
    assert result["headline_p2x"] == 0.75
    assert result["is_calibrated"] is False
    assert forecast_summary({}, {})["headline_p2x"] == 0.485


def test_ledger_survives_restart_without_duplicate_ids(tmp_path):
    path = str(tmp_path / "ledger.jsonl")
    ledger = PredictionLedger(path)
    args = dict(source_provenance="browser_observer", event_timestamps={}, model_predictions={},
                baseline_forecasts={}, incumbent_ensemble_probs={"2.0x": 0.485}, incumbent_ensemble_weights={})
    ledger.record_pre_round_prediction(round_id=401, **args)
    ledger.record_resolution(401, 2)
    reopened = PredictionLedger(path)
    assert len(ledger.get_recent_entries()) == 1
    assert reopened.get_recent_entries() == ledger.get_recent_entries()
    with pytest.raises(ImmutabilityViolationError):
        reopened.record_pre_round_prediction(round_id="401", **args)


def test_unmatched_crash_does_not_score_an_unrelated_prediction():
    manager = LiveManager()
    manager.process_parsed_event(ParsedEvent(event_type="crash", round_id=5000010, multiplier=3.0))
    assert manager.evaluation_history[-1]["brier_error"] is None
    assert manager._calculate_running_metrics()["total_rounds"] == 0


@pytest.mark.asyncio
async def test_sample_replay_uses_prefix_and_restores_history():
    manager = LiveManager()
    history = manager.history_records.copy()
    await manager.start_sample_stream()
    assert manager.history_records[-1]["round_id"] == 100
    await manager.stop_current_stream()
    assert manager.history_records == history


def test_short_csv_omits_unavailable_sequence_predictions():
    import pandas as pd
    from src.api.inference import process_round_records

    data = pd.read_csv("data/raw/synthetic_sample.csv", nrows=51)
    result = process_round_records(data)
    assert not result["model_predictions"]["GRU"]
    assert not result["model_predictions"]["LSTM"]
    assert result["next_round_prediction"]["headline_p2x"] == 0.485
