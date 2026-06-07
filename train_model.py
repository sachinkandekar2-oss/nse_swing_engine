"""ML Model Training Pipeline.

Trains Random Forest, XGBoost, and LightGBM models to predict
whether a stock will deliver >5% forward 10-day returns.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit

from config.settings import FEATURES_DIR, MODEL_DIR, TARGET_RETURN
from utils.helpers import ensure_dirs, load_symbol_list
from utils.logger import get_logger

logger = get_logger("train_model")

# Feature columns used for training
FEATURE_COLS: list[str] = [
    "EMA20_Distance",
    "EMA50_Distance",
    "EMA200_Distance",
    "RSI14",
    "RSI21",
    "ADX14",
    "ATR_pct",
    "RelVolume",
    "RS_52W",
    "Position_52W",
    "Breakout20",
    "Breakout55",
    "Breakout100",
    "TrendScore",
    "ATR_Contraction",
    "Volume_Contraction",
    "VolatilityContraction",
    "RangeCompression",
]

TARGET_COL: str = "Target"


def prepare_training_data(
    symbols: list[str] | None = None,
    features_dir: Path = FEATURES_DIR,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load and concatenate feature data from all symbols.

    Returns (X, y) where X is the feature matrix and y is the binary target.
    """
    if symbols is None:
        symbols = load_symbol_list()

    frames: list[pd.DataFrame] = []
    for sym in symbols:
        path = features_dir / f"{sym}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        available_cols = [c for c in FEATURE_COLS if c in df.columns]
        if TARGET_COL not in df.columns or len(available_cols) < len(FEATURE_COLS) // 2:
            continue
        subset = df[available_cols + [TARGET_COL]].dropna()
        if len(subset) > 50:
            subset = subset.copy()
            subset["Symbol"] = sym
            frames.append(subset)

    if not frames:
        raise ValueError("No valid feature data found for training")

    combined = pd.concat(frames, ignore_index=True)
    available_features = [c for c in FEATURE_COLS if c in combined.columns]
    X = combined[available_features]
    y = combined[TARGET_COL].astype(int)

    logger.info(
        "Training data prepared: %d rows, %d features, %.1f%% positive",
        len(X),
        len(available_features),
        y.mean() * 100,
    )
    return X, y


def train_random_forest(X: pd.DataFrame, y: pd.Series) -> RandomForestClassifier:
    """Train a Random Forest classifier."""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y)
    return model


def train_xgboost(X: pd.DataFrame, y: pd.Series):  # type: ignore[return]
    """Train an XGBoost classifier."""
    import xgboost as xgb

    scale_pos = (y == 0).sum() / max((y == 1).sum(), 1)
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=scale_pos,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y)
    return model


def train_lightgbm(X: pd.DataFrame, y: pd.Series):  # type: ignore[return]
    """Train a LightGBM classifier."""
    import lightgbm as lgb

    model = lgb.LGBMClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X, y)
    return model


def evaluate_model(model, X: pd.DataFrame, y: pd.Series, name: str) -> dict:
    """Evaluate a model using TimeSeriesSplit cross-validation."""
    tscv = TimeSeriesSplit(n_splits=5)
    aucs: list[float] = []
    accs: list[float] = []

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        accs.append(accuracy_score(y_test, y_pred))
        try:
            aucs.append(roc_auc_score(y_test, y_prob))
        except ValueError:
            aucs.append(0.5)

    metrics = {
        "model": name,
        "mean_accuracy": round(float(np.mean(accs)), 4),
        "mean_auc": round(float(np.mean(aucs)), 4),
        "std_auc": round(float(np.std(aucs)), 4),
    }
    logger.info(
        "%s - Accuracy: %.4f, AUC: %.4f (+/-%.4f)",
        name,
        metrics["mean_accuracy"],
        metrics["mean_auc"],
        metrics["std_auc"],
    )
    return metrics


def train_all_models(
    symbols: list[str] | None = None,
    features_dir: Path = FEATURES_DIR,
    model_dir: Path = MODEL_DIR,
) -> dict[str, dict]:
    """Train all ML models, evaluate, and save.

    Returns a dict mapping model name → evaluation metrics.
    """
    ensure_dirs(model_dir)

    X, y = prepare_training_data(symbols, features_dir)

    results: dict[str, dict] = {}
    trainers = {
        "random_forest": train_random_forest,
        "xgboost": train_xgboost,
        "lightgbm": train_lightgbm,
    }

    for name, trainer in trainers.items():
        try:
            logger.info("Training %s ...", name)
            model = trainer(X, y)
            metrics = evaluate_model(model, X, y, name)
            results[name] = metrics

            # Save model
            model_path = model_dir / f"{name}_model.joblib"
            joblib.dump(model, model_path)
            logger.info("Saved %s to %s", name, model_path)

        except Exception as exc:
            logger.error("Failed to train %s: %s", name, exc)
            results[name] = {"model": name, "error": str(exc)}

    return results


# ── CLI ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    results = train_all_models()
    for name, metrics in results.items():
        print(f"{name}: {metrics}")
