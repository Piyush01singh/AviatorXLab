"""Source-separated rolling 2x experiment. Run python -m src.evaluation.two_x."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.evaluation.stake import SESSION, load_session
from src.collector.verifier import REQUIRED_MODELS, REQUIRED_THRESHOLDS

BASE = 0.485
WARMUP = 32
FINGERPRINT = "771a24642a107eb565dc06c1e11d8fc9d84f4581d68220da4698f04c79c8bbc1"
TARGET = 10_000


def prospective(directory):
    rows, excluded = [], {}
    if (directory / "stake_collected_rounds.jsonl").exists():
        rows, excluded = load_session(directory, None, fingerprint=FINGERPRINT, after=8050394)
    return {**paired_test(rows), "excluded": excluded}


def paired_test(rows):
    """Keep interim scores sealed until the predeclared sample is complete."""
    progress = {"count": min(len(rows), TARGET), "target": TARGET, "passed": None}
    if len(rows) < TARGET:
        return progress
    sample = rows[:TARGET]
    y = np.array([r[2] >= 2 for r in sample], dtype=float)
    i, j = REQUIRED_MODELS.index("XGBoost"), REQUIRED_THRESHOLDS.index("2.0x")
    p = np.array([r[3][i, j] for r in sample])
    challenger = scores(y, p)
    baseline = scores(y, np.full(TARGET, BASE))
    # Resample adjacent groups to preserve short-range dependence.
    blocks = np.where(p >= .5, 2 * y - 1, 0).reshape(-1, 10).mean(axis=1)
    draws = np.random.default_rng(42).choice(blocks, (2000, len(blocks)))
    interval = np.quantile(draws.mean(axis=1), [.025, .975]).tolist()
    return {**progress, "challenger": challenger, "baseline": baseline,
            "gain_interval": interval,
            "passed": interval[0] > 0 and challenger["brier"] < baseline["brier"]}


def lag_features(values):
    # The window ending at i-1 is used to predict i. No event timestamps or IDs.
    past = np.lib.stride_tricks.sliding_window_view(values[:-1], WARMUP)
    hits = (past >= 2).astype(float)
    logged = np.log(np.minimum(past, 100))
    cols = [logged[:, -8:], hits[:, -8:]]
    for n in (4, 12, WARMUP):
        cols.extend([hits[:, -n:].mean(axis=1), logged[:, -n:].mean(axis=1),
                     logged[:, -n:].std(axis=1)])
    return np.column_stack(cols), (hits[:, -3:] @ [4, 2, 1]).astype(int)


def blend(y, predictions):
    """Exponential weighting based only on losses already observed."""
    matrix = np.column_stack(list(predictions.values()))
    losses = (matrix - y[:, None]) ** 2
    previous = np.vstack([np.zeros(matrix.shape[1]), losses.cumsum(axis=0)[:-1]])
    return (softmax(-2 * previous, axis=1) * matrix).sum(axis=1)


def rolling_predictions(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 200 or not np.all(np.isfinite(values) & (values >= 1)):
        raise ValueError("Need at least 200 valid multipliers")
    x, state = lag_features(values)
    y = (values[WARMUP:] >= 2).astype(int)
    start = len(values) // 2 - WARMUP
    bounds = np.linspace(start, len(y), 6, dtype=int)
    forecasts = {"Fixed baseline": np.full(len(y) - start, BASE)}
    for end, stop in zip(bounds, bounds[1:]):
        train = y[:end]
        rate = (train.sum() + BASE) / (end + 1)
        counts = np.bincount(state[:end], minlength=8)
        hits = np.bincount(state[:end], weights=train, minlength=8)
        markov = (hits + 100 * BASE) / (counts + 100)
        block = {"Source rate": np.full(stop - end, rate),
                 "Markov": markov[state[end:stop]]}
        models = {
            "Regularized logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.001)),
            "Extra Trees": ExtraTreesClassifier(n_estimators=50, max_depth=5, min_samples_leaf=25,
                                                  random_state=42, n_jobs=2),
            "Histogram boosting": HistGradientBoostingClassifier(max_iter=30, learning_rate=0.035,
                max_leaf_nodes=5, min_samples_leaf=30, l2_regularization=10,
                early_stopping=False, random_state=42),
        }
        for name, model in models.items():
            if train.min() == train.max():
                block[name] = np.full(stop - end, rate)
            else:
                model.fit(x[:end], train)
                block[name] = model.predict_proba(x[end:stop])[:, 1]
        for name, p in block.items():
            forecasts.setdefault(name, np.empty(len(y) - start))[end-start:stop-start] = p
    forecasts["Online blend"] = blend(y[start:], forecasts)
    return y[start:], forecasts


def scores(y, p):
    calls = p >= 0.5
    above = y == 1
    wins, losses = int(sum(calls & above)), int(sum(calls & ~above))
    both = above.any() and (~above).any()
    return {
        "accuracy": float(np.mean(calls == above)),
        "balanced_accuracy": float((calls[above].mean() + 1 - calls[~above].mean()) / 2) if both else None,
        "brier": float(np.mean((y - p) ** 2)),
        "auc": float(roc_auc_score(y, p)) if both else None,
        "wins_vs_below": wins, "losses_vs_below": losses,
        "correct_by_fold": [int(chunk.sum()) for chunk in np.split(calls == above, np.linspace(0, len(y), 6, dtype=int)[1:-1])],
    }


def evaluate(values):
    y, predictions = rolling_predictions(values)
    return {"total": len(values), "evaluated": len(y), "always_above": float(y.mean()),
            "always_below": float(1 - y.mean()),
            "scores": {name: scores(y, p) for name, p in predictions.items()}}


def main():
    rows, excluded = load_session(Path("data/live"), SESSION)
    with threadpool_limits(limits=2):
        sources = {"Stake": evaluate([row[2] for row in rows])}
        for path in sorted(Path("data/raw").glob("*historical.csv")):
            df = pd.read_csv(path)
            dates = pd.to_datetime(df.timestamp, format="ISO8601", utc=True)
            if not dates.is_monotonic_increasing or df.round_id.duplicated().any():
                raise ValueError(f"Invalid chronology or duplicated IDs in {path}")
            name = "22bet" if path.name.startswith("real_") else path.stem.split("_")[1]
            sources[name] = evaluate(df.multiplier)
            sources[name]["subsecond_intervals"] = int((dates.diff().dt.total_seconds() < 1).sum())
            print(name, sources[name]["evaluated"], flush=True)
    result = {"session": SESSION, "excluded": excluded, "sources": sources}
    Path("results/reports/two_x.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
