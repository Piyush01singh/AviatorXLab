import json

import pandas as pd

from src.collector.collector import StakeDataCollector


def test_new_session_does_not_inherit_previous_rounds(tmp_path):
    collector = StakeDataCollector(str(tmp_path / "rows.jsonl"), str(tmp_path / "rows.csv"),
                                   str(tmp_path / "sessions"))
    assert collector.record_genuine_round(round_id=501, multiplier=1.5)
    assert collector.collected_rounds[0]["backend_monotonic_flying_ts"] is None
    assert collector.collected_rounds[0]["validation_status"] == "INCOMPLETE"
    collector.start_session(duration_hours=1)
    assert not collector.record_genuine_round(round_id="501", multiplier=2)
    assert not collector.record_genuine_round(round_id=502, multiplier=float("nan"))
    collector.stop_session()
    assert pd.read_csv(collector.frozen_dataset_path).empty
    assert len(pd.read_csv(collector.csv_path)) == 1


def test_csv_catches_up_after_restart(tmp_path):
    paths = tuple(map(str, (tmp_path / "log.jsonl", tmp_path / "mirror.csv", tmp_path / "sessions")))
    collector = StakeDataCollector(*paths)
    for rid in range(601, 612):
        assert collector.record_genuine_round(round_id=rid, multiplier=1.5)
    assert len(pd.read_csv(collector.csv_path)) == 11
    collector.csv_path.write_text("round_id\n601\n")
    collector = StakeDataCollector(*paths)
    assert collector.record_genuine_round(round_id=612, multiplier=2.0)
    ids = [json.loads(line)["round_id"] for line in collector.jsonl_path.read_text().splitlines()]
    assert pd.read_csv(collector.csv_path).round_id.tolist() == ids


def test_mixed_timestamp_formats_keep_live_rows():
    import pandas as pd
    from src.data.cleaner import DataCleaner

    rows = pd.DataFrame({
        "round_id": [1, 3, 2],
        "timestamp": ["2023-08-18T22:22:06", "2026-10-14T03:12:57.716291+00:00",
                      "2026-10-14T05:30:00+05:30"],
        "multiplier": [1, 2, 3],
    })
    cleaned, _ = DataCleaner().clean(rows)
    assert cleaned.round_id.tolist() == [1, 2, 3]
