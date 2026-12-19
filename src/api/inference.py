import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
import torch

from src.data.cleaner import DataCleaner
from src.data.validator import DataValidator, ValidationReport
from src.features.builder import FeatureBuilder
from src.models.champion_selector import enforce_probability_monotonicity
from src.models.gru import GRUThresholdClassifier
from src.models.logistic import LogisticThresholdClassifier
from src.models.lstm import LSTMThresholdClassifier
from src.models.mlp import MLPThresholdClassifier
from src.models.random_forest import RandomForestThresholdClassifier
from src.models.xgboost_model import XGBoostThresholdClassifier
from src.utils.logging import get_logger

logger = get_logger("api_inference")

THRESHOLDS = [1.5, 2.0, 3.0, 5.0, 10.0]
THRESHOLD_KEYS = ["1.5x", "2.0x", "3.0x", "5.0x", "10.0x"]


class ModelRegistry:
    """Lazy loader and memory cache for all 6 trained crash game machine learning models."""

    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.logistic_models: Dict[float, LogisticThresholdClassifier] = {}
        self.rf_models: Dict[float, RandomForestThresholdClassifier] = {}
        self.xgb_models: Dict[float, XGBoostThresholdClassifier] = {}
        self.mlp_model: Optional[MLPThresholdClassifier] = None
        self.lstm_model: Optional[LSTMThresholdClassifier] = None
        self.lstm_meta: Optional[Dict[str, Any]] = None
        self.gru_model: Optional[GRUThresholdClassifier] = None
        self.gru_meta: Optional[Dict[str, Any]] = None
        self.ensemble_weights: Optional[Dict[str, Any]] = None
        self._is_loaded = False

    def load_all_models(self) -> None:
        """Load all 6 models into memory."""
        if self._is_loaded:
            return

        logger.info(f"Loading trained models from {self.models_dir}...")

        # 1. Logistic Regression
        for th in THRESHOLDS:
            p = self.models_dir / f"logistic_thresh_{th}x.joblib"
            if p.exists():
                self.logistic_models[th] = LogisticThresholdClassifier.load(str(p))

        # 2. Random Forest
        for th in THRESHOLDS:
            p = self.models_dir / f"rf_thresh_{th}x.joblib"
            if p.exists():
                self.rf_models[th] = RandomForestThresholdClassifier.load(str(p))

        # 3. XGBoost
        for th in THRESHOLDS:
            p = self.models_dir / f"xgb_thresh_{th}x.joblib"
            if p.exists():
                self.xgb_models[th] = XGBoostThresholdClassifier.load(str(p))

        # 4. MLP
        p_mlp = self.models_dir / "mlp_model.joblib"
        if p_mlp.exists():
            self.mlp_model = MLPThresholdClassifier.load(str(p_mlp))

        # 5. LSTM
        p_lstm = self.models_dir / "lstm_model.joblib"
        if p_lstm.exists():
            self.lstm_model = LSTMThresholdClassifier.load(str(p_lstm))
            self.lstm_meta = joblib.load(str(p_lstm))

        # 6. GRU
        p_gru = self.models_dir / "gru_model.joblib"
        if p_gru.exists():
            self.gru_model = GRUThresholdClassifier.load(str(p_gru))
            self.gru_meta = joblib.load(str(p_gru))

        # Ensemble
        p_ens = self.models_dir / "ensemble_weighted_blend.joblib"
        if p_ens.exists():
            self.ensemble_weights = joblib.load(str(p_ens))

        self._is_loaded = True
        logger.info("All 6 ML models loaded successfully.")

    def run_inference(self, X: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Run inference on the feature matrix for the 6 models across all thresholds.

        Args:
            X: Feature matrix including historical lookbacks.
               For next-round prediction, the last row is the target evaluation point.

        Returns:
            Dictionary mapping model name to threshold probabilities { '1.5x': float, ... }.
        """
        self.load_all_models()
        X_next = X.iloc[[-1]]

        results: Dict[str, Dict[str, float]] = {
            "Logistic Regression": {},
            "Random Forest": {},
            "XGBoost": {},
            "MLP": {},
            "LSTM": {},
            "GRU": {},
        }

        # 1. Logistic Regression
        for th in THRESHOLDS:
            th_key = f"{th}x"
            if th in self.logistic_models:
                p = float(self.logistic_models[th].predict_proba(X_next)[0, 1])
                results["Logistic Regression"][th_key] = max(0.0, min(1.0, p))

        # 2. Random Forest
        for th in THRESHOLDS:
            th_key = f"{th}x"
            if th in self.rf_models:
                p = float(self.rf_models[th].predict_proba(X_next)[0, 1])
                results["Random Forest"][th_key] = max(0.0, min(1.0, p))

        # 3. XGBoost
        for th in THRESHOLDS:
            th_key = f"{th}x"
            if th in self.xgb_models:
                p = float(self.xgb_models[th].predict_proba(X_next)[0, 1])
                results["XGBoost"][th_key] = max(0.0, min(1.0, p))

        # 4. MLP
        if self.mlp_model is not None:
            mlp_probs = self.mlp_model.predict_proba(X_next)[0]
            for idx, th in enumerate(THRESHOLDS):
                th_key = f"{th}x"
                results["MLP"][th_key] = max(0.0, min(1.0, float(mlp_probs[idx])))

        # 5. LSTM
        if self.lstm_model is not None and self.lstm_meta is not None:
            seq_len = self.lstm_model.sequence_length
            scaler = self.lstm_meta.get("scaler")
            # Lookback sequence window of length seq_len leading up to the target evaluation point
            X_seq_raw = X.iloc[-seq_len - 1 : -1] if len(X) > seq_len else X.iloc[-seq_len:]
            if len(X_seq_raw) >= seq_len:
                if scaler is not None and hasattr(self.lstm_model, "feature_names") and self.lstm_model.feature_names:
                    X_seq_scaled = scaler.transform(X_seq_raw[self.lstm_model.feature_names].values).astype(np.float32)
                else:
                    X_seq_scaled = X_seq_raw.values.astype(np.float32)
                lstm_probs = self.lstm_model.predict_proba(np.expand_dims(X_seq_scaled, axis=0))[0]
                for idx, th in enumerate(THRESHOLDS):
                    th_key = f"{th}x"
                    results["LSTM"][th_key] = max(0.0, min(1.0, float(lstm_probs[idx])))

        # 6. GRU
        if self.gru_model is not None and self.gru_meta is not None:
            seq_len = self.gru_model.sequence_length
            scaler = self.gru_meta.get("scaler")
            X_seq_raw = X.iloc[-seq_len - 1 : -1] if len(X) > seq_len else X.iloc[-seq_len:]
            if len(X_seq_raw) >= seq_len:
                if scaler is not None and hasattr(self.gru_model, "feature_names") and self.gru_model.feature_names:
                    X_seq_scaled = scaler.transform(X_seq_raw[self.gru_model.feature_names].values).astype(np.float32)
                else:
                    X_seq_scaled = X_seq_raw.values.astype(np.float32)
                gru_probs = self.gru_model.predict_proba(np.expand_dims(X_seq_scaled, axis=0))[0]
                for idx, th in enumerate(THRESHOLDS):
                    th_key = f"{th}x"
                    results["GRU"][th_key] = max(0.0, min(1.0, float(gru_probs[idx])))

        # Enforce strict probability monotonicity for every model:
        # P(>=1.5x) >= P(>=2x) >= P(>=3x) >= P(>=5x) >= P(>=10x)
        for m_name in results:
            if results[m_name] and len(results[m_name]) == len(THRESHOLDS):
                results[m_name] = enforce_probability_monotonicity(results[m_name])

        return results


# Global registry instance
registry = ModelRegistry()


def approved_version():
    try:
        return json.loads(Path("models/approved_version.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"active_version": "fallback", "champion_model": "Fixed baseline"}


def forecast_summary(predictions, meta, weights=None):
    """Use the same model, thresholds and weighting for CSV and streaming forecasts."""
    baseline = {f"{th}x": round(0.97 / th, 4) for th in THRESHOLDS}
    complete = {name: values for name, values in predictions.items()
                if all(k in values and 0 <= values[k] <= 1 for k in THRESHOLD_KEYS)}
    weights = weights or {}
    available = {name: float(w) for name, w in zip(weights.get("model_names", []), weights.get("weights", []))
                 if name in complete and np.isfinite(w) and w > 0}
    consensus, lower, upper, ensemble = {}, {}, {}, {}
    for key in THRESHOLD_KEYS:
        values = [v[key] for v in complete.values()]
        if values:
            consensus[key] = round(float(np.mean(values)), 4)
            lower[key], upper[key] = min(values), max(values)
            ensemble[key] = (round(sum(complete[n][key] * w for n, w in available.items())
                                   / sum(available.values()), 4) if available else consensus[key])

    name = meta.get("champion_model", "Fixed baseline")
    if "baseline" in name.lower():
        selected = baseline
    elif name in complete:
        selected = complete[name]
    elif ensemble and ("blend" in name.lower() or "ensemble" in name.lower()):
        selected = ensemble
    else:
        name, selected = "Fixed baseline", baseline
    probs = enforce_probability_monotonicity(selected)
    return {
        "selected_model": name, "champion_model": name,
        "model_version": meta.get("active_version", "fallback"),
        "probabilities": probs, "selected_forecast": probs,
        "headline_p2x": probs["2.0x"], "predicted_prob_2x": probs["2.0x"], "display_prob_2x": probs["2.0x"],
        "is_calibrated": False, "calibration_status": "Uncalibrated (no post-processing applied)",
        "ensemble_probability": ensemble, "theoretical_probability": baseline,
        "consensus_mean": consensus, "consensus_min": lower, "consensus_max": upper,
        "disclaimer": "Threshold probabilities are estimates. They cannot identify the next outcome.",
    }


def process_round_records(df_raw: pd.DataFrame, filename: str = "uploaded_file.csv") -> Dict[str, Any]:
    """Validate, clean, build features, and generate predictions for uploaded crash game rounds.

    Args:
        df_raw: Raw pandas DataFrame parsed from uploaded CSV.
        filename: Name of the uploaded file.

    Returns:
        Structured response dictionary containing validation info, metadata,
        next-round predictions, model predictions overview, model comparison metrics,
        and visualization datasets.
    """
    validator = DataValidator()
    report: ValidationReport = validator.validate(df_raw)

    if not report.is_valid:
        return {
            "status": "error",
            "message": "Validation failed on uploaded CSV.",
            "errors": report.errors,
            "warnings": report.warnings,
        }

    # Minimum rounds requirement for feature rolling windows (max window = 50)
    MIN_REQUIRED_ROUNDS = 51
    if len(df_raw) < MIN_REQUIRED_ROUNDS:
        return {
            "status": "error",
            "message": f"Insufficient rounds ({len(df_raw)}). At least {MIN_REQUIRED_ROUNDS} rounds are required to compute causal rolling and lag windows without lookahead bias.",
            "errors": [
                f"Dataset contains {len(df_raw)} rounds, but rolling statistical windows require >= {MIN_REQUIRED_ROUNDS} rounds (window size = 50)."
            ],
            "warnings": report.warnings,
        }

    # Clean data
    cleaner = DataCleaner()
    df_clean, cleaning_meta = cleaner.clean(df_raw)

    # Extract summary metadata
    total_rounds = len(df_clean)
    first_round = df_clean.iloc[0]
    last_round = df_clean.iloc[-1]

    time_start_str = (
        first_round["timestamp"].isoformat()
        if hasattr(first_round["timestamp"], "isoformat")
        else str(first_round["timestamp"])
    )
    time_end_str = (
        last_round["timestamp"].isoformat()
        if hasattr(last_round["timestamp"], "isoformat")
        else str(last_round["timestamp"])
    )
    latest_multiplier = float(last_round["multiplier"])

    # Prepare next-round placeholder for pre-round feature computation
    # The outcome of the NEXT round (round t+1) is completely unknown.
    # FeatureBuilder derives features for index i strictly using rows < i (shift(1), shift(k)).
    # Therefore, appending a dummy row for the next round allows exact computation of pre-round features
    # without any access or leakage of the future multiplier.
    next_round_id = (
        int(last_round["round_id"]) + 1
        if isinstance(last_round["round_id"], (int, np.integer))
        else f"{last_round['round_id']}_next"
    )

    try:
        ts_last = pd.to_datetime(last_round["timestamp"])
        ts_next = ts_last + pd.Timedelta(seconds=20)
    except Exception:
        ts_next = pd.Timestamp.now()

    next_row = pd.DataFrame([
        {
            "round_id": next_round_id,
            "timestamp": ts_next,
            "multiplier": 1.0,  # Dummy value; shift(1) ensures this is never accessed by features of this row
        }
    ])

    df_with_next = pd.concat([df_clean, next_row], ignore_index=True)

    # Build features
    builder = FeatureBuilder()
    X, _, _, _ = builder.build(df_with_next, drop_warmup=False)

    # Execute inference on the 6 existing models
    model_predictions = registry.run_inference(X)

    forecast = forecast_summary(model_predictions, approved_version(), registry.ensemble_weights)

    # Recent rounds summary (last 15 rounds)
    recent_rounds = []
    tail_df = df_clean.tail(15)
    for _, row in tail_df.iterrows():
        ts_val = (
            row["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
            if hasattr(row["timestamp"], "strftime")
            else str(row["timestamp"])
        )
        r_id = row["round_id"]
        try:
            r_id = int(r_id)
        except Exception:
            r_id = str(r_id)
        recent_rounds.append({
            "round_id": r_id,
            "timestamp": ts_val,
            "multiplier": round(float(row["multiplier"]), 2),
        })

    # Model Comparison Benchmark Table
    comparison_table = load_benchmark_comparison_table()

    # Visualization payload:
    # 1. Recent multiplier history (last 50 rounds)
    recent_history = []
    history_df = df_clean.tail(50)
    for _, row in history_df.iterrows():
        r_id = row["round_id"]
        try:
            r_id = int(r_id)
        except Exception:
            r_id = str(r_id)
        recent_history.append({
            "round_id": r_id,
            "multiplier": round(float(row["multiplier"]), 2),
        })

    latest_rid = last_round["round_id"]
    try:
        latest_rid_val = int(latest_rid)
    except Exception:
        latest_rid_val = str(latest_rid)

    next_rid_val = int(next_round_id) if isinstance(next_round_id, (int, np.integer)) else str(next_round_id)

    return {
        "status": "success",
        "file_summary": {
            "filename": filename,
            "total_rounds": int(total_rounds),
            "time_range": f"{time_start_str} -> {time_end_str}",
            "time_start": time_start_str,
            "time_end": time_end_str,
            "latest_multiplier": float(latest_multiplier),
            "latest_round_id": latest_rid_val,
            "next_round_id": next_rid_val,
        },
        "next_round_prediction": {
            "round_id": next_rid_val,
            "target_round_id": next_rid_val,
            **forecast,
        },
        "model_predictions": model_predictions,
        "model_comparison": comparison_table,
        "recent_rounds": recent_rounds,
        "visualization_data": {
            "recent_multiplier_history": recent_history,
            "threshold_keys": THRESHOLD_KEYS,
            "model_comparison_metrics": comparison_table,
        },
    }


def load_stake_report():
    path = Path("results/reports/stake_replay.json")
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_benchmark_comparison_table() -> List[Dict[str, Any]]:
    """Compare actual held-out 2x scores from one session only."""
    report = load_stake_report()
    if not report:
        return []
    rows = {name: scores["2.0x"] for name, scores in report["scores"].items()}
    best = max((v["auc"] for v in rows.values() if v["auc"] is not None), default=None)
    return [{"model": name, "roc_auc": row["auc"], "brier_score": row["brier"],
             "log_loss": row["log_loss"], "is_strongest": best is not None and row["auc"] == best,
             "category": "Baseline" if name == "Fixed baseline" else "Model"}
            for name, row in rows.items()]
