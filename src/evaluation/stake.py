"""Replay recorded pre-round predictions on a single isolated collector session.

Run with python -m src.evaluation.stake. No checkpoints or telemetry are written.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from src.collector.ledger import compute_sha256
from src.collector.verifier import REQUIRED_MODELS, REQUIRED_THRESHOLDS, NUMERIC_THRESHOLDS

SESSION = "stake_session_1791929809_6fff1a7c"
BASE = "Fixed baseline"
THRESHOLDS = np.array(NUMERIC_THRESHOLDS)
PRIOR = np.round(0.97 / THRESHOLDS, 4)  # Existing project assumption, not an observed rate.


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def timestamp(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Missing UTC offset")
    return result


def verified_payload(index, key, digest, rid):
    payload = index[digest]
    unsigned = {k: v for k, v in payload.items() if k != key}
    if (str(payload["round_id"]) != rid or payload[key] != digest
            or compute_sha256(unsigned) != digest):
        raise ValueError("Ledger mismatch")
    return payload


def load_session(directory, session, *, fingerprint=None, after=0):
    """Require matching, time-ordered forecast and outcome records. Fail closed."""
    rows = [r for r in records(directory / "stake_collected_rounds.jsonl")
            if (r.get("session_id") == session if session is not None else
                str(r.get("session_id")).startswith("stake_session_") and int(r["round_id"]) > after)]
    if not rows:
        return [], {}
    quarantine_path = directory / "quarantine_rounds.jsonl"
    quarantine = {str(r.get("round_id", r.get("record", {}).get("round_id")))
                  for r in records(quarantine_path)} if quarantine_path.exists() else set()
    counts = Counter(str(r["round_id"]) for r in rows)
    ledger = {}
    written = {}
    for entry in records(directory / "prediction_ledger.jsonl"):
        if str(entry["round_id"]) in counts:
            if "pre_round_forecast" in entry:
                ledger[entry["pre_round_hash"]] = entry["pre_round_forecast"]
                written[entry["pre_round_hash"]] = entry["timestamp"]
            elif "resolution" in entry:
                ledger[entry["resolution_hash"]] = entry["resolution"]

    accepted = []
    rejected = Counter()
    for r in rows:
        rid = str(r["round_id"])
        if rid in quarantine or counts[rid] != 1:
            rejected["quarantine" if rid in quarantine else "duplicate"] += 1
            continue
        try:
            checksum = compute_sha256({k: v for k, v in r.items() if k not in ("checksum", "record_hash")})
            pre = verified_payload(ledger, "pre_round_hash", r["pre_round_hash"], rid)
            if fingerprint and pre.get("xgb_fingerprint") != fingerprint:
                rejected["different_checkpoint"] += 1
                continue
            outcome = verified_payload(ledger, "resolution_hash", r["resolution_hash"], rid)
            multiplier = float(r["multiplier"])
            if not (r["validation_status"] == "VALID" and not r.get("quarantine_reasons")
                    and r["source"] == pre["source_provenance"] == "browser_observer"
                    and checksum == r["checksum"] == r["record_hash"]
                    and outcome["linked_pre_round_hash"] == r["pre_round_hash"] == r["linked_pre_round_hash"]
                    and pre["model_predictions"] == r["model_predictions"]
                    and pre["input_feature_hash"] == r["input_feature_hash"]
                    and pre["selected_forecast"] == r["selected_forecast"]
                    and np.isfinite(multiplier) and multiplier >= 1
                    and multiplier == outcome["actual_multiplier"]):
                raise ValueError("Invalid outcome")
            times = pre["event_timestamps"]
            if not (timestamp(times["available_data_cutoff_ts"]) <= timestamp(times["prediction_generation_ts"])
                    == timestamp(r["prediction_generation_timestamp"])
                    <= timestamp(written[r["pre_round_hash"]]) < timestamp(r["round_start_flying_ts"])
                    <= timestamp(r["timestamp"]) == timestamp(outcome["crash_timestamp"])
                    and r["backend_monotonic_prediction_ts"] < r["backend_monotonic_flying_ts"]
                    <= r["backend_monotonic_crash_ts"]):
                raise ValueError("Invalid timing")
            predictions = np.array([[pre["model_predictions"][name][k] for k in REQUIRED_THRESHOLDS]
                                    for name in REQUIRED_MODELS], dtype=float)
            if not (np.all((0 <= predictions) & (predictions <= 1)) and np.all(np.diff(predictions) <= 0)):
                raise ValueError("Invalid forecast")
            accepted.append((int(rid), r["timestamp"], multiplier, predictions,
                             times["prediction_generation_ts"], r["checksum"]))
        except (KeyError, TypeError, ValueError, AttributeError):
            rejected["invalid"] += 1

    accepted.sort(key=lambda row: row[0])
    if any(timestamp(a[1]) > timestamp(b[4]) for a, b in zip(accepted, accepted[1:])):
        raise ValueError("Overlapping rounds cannot be used for chronological replay")
    return accepted, dict(rejected)


def expanding_rates(y, strength):
    """At t only y[:t] has been observed. One prior weight preserves nesting."""
    hits = np.vstack([np.zeros(y.shape[1]), y.cumsum(axis=0)[:-1]])
    return (hits + strength * PRIOR) / (np.arange(len(y))[:, None] + strength)


def fit_blend(matrix, y):
    """Fit one convex combination across all targets to preserve probability order."""
    n = matrix.shape[-1]
    result = minimize(lambda w: np.mean((matrix @ w - y) ** 2), np.eye(n)[0],
                      bounds=[(0, 1)] * n, method="SLSQP", tol=1e-11,
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    if not result.success:
        raise ValueError(result.message)
    return result.x


def summarize(y, p):
    safe = np.clip(p, 1e-6, 1 - 1e-6)
    loss = -(y * np.log(safe) + (1 - y) * np.log1p(-safe))
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(loss.mean()),
        "accuracy": float(((p >= 0.5) == y).mean()),
        "mean_probability": float(p.mean()),
        "observed": float(y.mean()),
        "auc": float(roc_auc_score(y, p)) if y.ndim == 1 and np.unique(y).size == 2 else None,
    }


def paired_interval(delta):
    """Paired circular block bootstrap, ten consecutive rounds per block."""
    n = len(delta)
    rng = np.random.default_rng(42)
    starts = rng.integers(n, size=(5000, (n + 9) // 10, 1))
    indices = ((starts + np.arange(10)) % n).reshape(5000, -1)[:, :n]
    return np.quantile(delta[indices].mean(axis=1), [0.025, 0.975]).tolist()


def evaluate(rows, rejected, session, refit_models=False, export_dir=None):
    if len(rows) < 200:
        raise ValueError(f"Need at least 200 verified rounds. Found {len(rows)} in {session}.")
    split = len(rows) // 2
    y = (np.array([r[2] for r in rows])[:, None] >= THRESHOLDS).astype(float)
    logged = np.stack([r[3] for r in rows])
    forecasts = {BASE: np.broadcast_to(PRIOR, y.shape)}
    forecasts.update({name: logged[:, i] for i, name in enumerate(REQUIRED_MODELS)})
    forecasts["Expanding rate"] = expanding_rates(y, 1)
    forecasts["Smoothed rate"] = expanding_rates(y, 500)
    matrix = np.stack(list(forecasts.values()), axis=-1)
    weights = fit_blend(matrix[:split], y[:split])
    blend = dict(zip(forecasts, weights.tolist()))
    forecasts["Fitted blend"] = matrix @ weights

    # Compare fixed candidates on development rounds only. Never select on test scores.
    # The fitted blend is exploratory because the same block trained its weights.
    dev = {name: summarize(y[:split], p[:split]) for name, p in forecasts.items()
           if name != "Fitted blend"}
    selected = BASE
    for name, metrics in dev.items():
        gain = ((forecasts[BASE][:split] - y[:split]) ** 2 -
                (forecasts[name][:split] - y[:split]) ** 2).mean(axis=1)
        if (metrics["brier"] < dev[selected]["brier"] and metrics["log_loss"] < dev[BASE]["log_loss"]
                and gain.mean() > 3 * gain.std(ddof=1) / np.sqrt(split)):
            selected = name
    actual = y[split:]
    scores = {}
    holdout = {name: p[split:] for name, p in forecasts.items()}
    if refit_models:
        from src.evaluation.stake_refit import refit
        holdout.update(refit(rows, split, export_dir))
    for name, p in holdout.items():
        scores[name] = {
            "overall": summarize(actual, p),
            **{key: summarize(actual[:, j], p[:, j]) for j, key in enumerate(REQUIRED_THRESHOLDS)},
        }
    for name, p in holdout.items():
        delta = ((holdout[BASE] - actual) ** 2 - (p - actual) ** 2).mean(axis=1)
        scores[name]["brier_gain_vs_fixed_95"] = paired_interval(delta)
    difference = (forecasts["MLP"][split:] - actual) ** 2 - (forecasts[selected][split:] - actual) ** 2
    return {
        "session": session, "accepted": len(rows), "excluded": rejected,
        "fingerprint": hashlib.sha256("".join(r[5] for r in rows).encode()).hexdigest(),
        "start": rows[0][1], "end": rows[-1][1], "first_id": rows[0][0], "last_id": rows[-1][0],
        "missing_ids": rows[-1][0] - rows[0][0] + 1 - len(rows),
        "development_count": split, "test_count": len(actual), "first_test_id": rows[split][0],
        "development": dev, "blend_weights": blend, "selected": selected, "scores": scores,
        "brier_improvement_vs_mlp": float(difference.mean()),
        "brier_improvement_interval": paired_interval(difference.mean(axis=1)),
        "recent": [{"round_id": r[0], "timestamp": r[1], "multiplier": r[2]} for r in rows[-100:]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default=SESSION)
    parser.add_argument("--directory", type=Path, default=Path("data/live"))
    parser.add_argument("--output", type=Path, default=Path("results/reports/stake_replay.json"))
    parser.add_argument("--refit", action="store_true", help="Include six exploratory session-only refits")
    parser.add_argument("--export-dir", type=Path, help="Export XGBoost, LSTM and GRU comparison models into a staging folder")
    args = parser.parse_args()
    report = evaluate(*load_session(args.directory, args.session), args.session, args.refit, args.export_dir)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["accepted"], report["excluded"], "Development choice:", report["selected"])
    for name, scores in report["scores"].items():
        print(name, scores["overall"]["brier"], scores["2.0x"])
    print("Mean Brier reduction vs MLP (95% interval)", report["brier_improvement_interval"])


if __name__ == "__main__":
    main()
