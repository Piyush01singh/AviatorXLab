"""Exploratory CPU refits using only the development portion of one session."""
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.features.builder import FeatureBuilder
from src.features.sequential import create_sequence_windows
from src.models.champion_selector import THRESHOLDS, THRESHOLD_KEYS, enforce_probability_monotonicity
from src.models.gru import GRUThresholdClassifier
from src.models.logistic import LogisticThresholdClassifier
from src.models.lstm import LSTMThresholdClassifier
from src.models.mlp import MLPThresholdClassifier
from src.models.random_forest import RandomForestThresholdClassifier
from src.models.xgboost_model import XGBoostThresholdClassifier


def refit(rows, split, export_dir=None):
    """Train on a prefix and early-stop on its chronological tail, never on test.

    Lags count observed rounds. Use log multipliers for heavy-tailed lag features
    and skip timestamp features, which have very little coverage in a single night.
    """
    if split < 300:
        raise ValueError("Refitting requires at least 300 development rounds.")
    frame = pd.DataFrame({"multiplier": [row[2] for row in rows]})
    x, y, _, _ = FeatureBuilder(include_temporal=False).build(frame)
    log_columns = [col for col in x if col.startswith(("previous_", "mean_", "max_", "std_", "quantile_"))]
    x[log_columns] = np.log1p(x[log_columns])

    warmup = len(rows) - len(x)
    end = split - warmup
    fit = int(0.8 * end)
    train, valid, test = x.iloc[:fit], x.iloc[fit:end], x.iloc[end:]
    labels, early = y.iloc[:fit], y.iloc[fit:end]
    if (labels.nunique() < 2).any():
        raise ValueError("Each target needs both classes in the training block.")

    forecasts = {}
    for name, factory in (
        ("Logistic Regression", lambda: LogisticThresholdClassifier(C=0.001)),
        ("Random Forest", lambda: RandomForestThresholdClassifier(n_estimators=100, max_depth=3,
                                                                  min_samples_leaf=30, n_jobs=2)),
        ("XGBoost", lambda: XGBoostThresholdClassifier(n_estimators=60, max_depth=2)),
    ):
        cols = []
        for key, threshold in zip(labels, THRESHOLDS):
            model = factory()
            kwargs = {"eval_set": [(valid, early[key])]} if name == "XGBoost" else {}
            model.fit(train, labels[key], **kwargs)
            cols.append(model.predict_proba(test)[:, 1])
            if name == "XGBoost" and export_dir is not None:
                model.log_columns = log_columns
                model.save(str(export_dir / f"xgb_thresh_{threshold}x.joblib"))
        forecasts[name] = np.column_stack(cols)

    neural = dict(epochs=60, early_stopping_patience=8, learning_rate=0.005,
                  device_preference="cpu", random_state=42)
    mlp = MLPThresholdClassifier(hidden_dims=[16, 8], **neural)
    mlp.fit(train, labels, eval_set=(valid, early))
    forecasts["MLP"] = mlp.predict_proba(test)

    length = 10
    scaler = StandardScaler().fit(train.to_numpy())
    scaled = scaler.transform(x.to_numpy())
    windows, targets = create_sequence_windows(scaled, y, length)
    a, b = fit - length, end - length
    for name, network in (("LSTM", LSTMThresholdClassifier), ("GRU", GRUThresholdClassifier)):
        model = network(sequence_length=length, hidden_size=16, **neural)
        model.fit(windows[:a], targets[:a], eval_set=(windows[a:b], targets[a:b]))
        forecasts[name] = model.predict_proba(windows[b:])
        if export_dir is not None:
            export_dir.mkdir(parents=True, exist_ok=True)
            path = export_dir / f"{name.lower()}_model.joblib"
            model.feature_names = list(x.columns)
            model.save(str(path))
            payload = joblib.load(path)
            payload.update(scaler=scaler, log_columns=log_columns, trained_through=rows[split-1][0])
            joblib.dump(payload, path)

    return {
        f"{name} · refit": np.array([
            list(enforce_probability_monotonicity(dict(zip(THRESHOLD_KEYS, row))).values())
            for row in matrix
        ])
        for name, matrix in forecasts.items()
    }
