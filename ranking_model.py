"""Ranking Engine — combines strategy, quality, risk-reward, smart money, and ML scores.

Produces a FinalScore and ranks all opportunities.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config.settings import FEATURES_DIR, ML_THRESHOLD, MODEL_DIR
from train_model import FEATURE_COLS
from utils.logger import get_logger

logger = get_logger("ranking_model")


def load_ml_model(
    model_name: str = "lightgbm",
    model_dir: Path = MODEL_DIR,
):
    """Load a saved ML model. Falls back gracefully if not found."""
    path = model_dir / f"{model_name}_model.joblib"
    if not path.exists():
        logger.warning("ML model not found at %s", path)
        return None
    return joblib.load(path)


def predict_probabilities(
    df: pd.DataFrame,
    model=None,
    model_name: str = "lightgbm",
    model_dir: Path = MODEL_DIR,
) -> pd.Series:
    """Generate ML probability scores for a DataFrame of features.

    Returns a Series of probabilities (0–1) aligned with df index.
    """
    if model is None:
        model = load_ml_model(model_name, model_dir)

    if model is None:
        logger.warning("No ML model available — returning 0.5 default")
        return pd.Series(0.5, index=df.index)

    available_cols = [c for c in FEATURE_COLS if c in df.columns]
    if not available_cols:
        return pd.Series(0.5, index=df.index)

    X = df[available_cols].fillna(0)
    try:
        probs = model.predict_proba(X)[:, 1]
        return pd.Series(probs, index=df.index)
    except Exception as exc:
        logger.error("ML prediction failed: %s", exc)
        return pd.Series(0.5, index=df.index)


def compute_final_score(
    strategy_score: float,
    quality_score: float,
    risk_reward_score: float,
    smart_money_score: float,
    ml_probability: float,
) -> float:
    """Compute the combined FinalScore (0–100).

    Weights:
    - Strategy Score: 25%
    - Quality Score: 20%
    - Risk-Reward Score: 15%
    - Smart Money Score: 20%
    - ML Probability: 20%
    """
    final = (
        0.25 * strategy_score
        + 0.20 * quality_score
        + 0.15 * risk_reward_score
        + 0.20 * smart_money_score
        + 0.20 * (ml_probability * 100)
    )
    return round(min(max(final, 0), 100), 2)


def rank_opportunities(
    scan_results: pd.DataFrame,
    model_name: str = "lightgbm",
    features_dir: Path = FEATURES_DIR,
    model_dir: Path = MODEL_DIR,
) -> pd.DataFrame:
    """Add ML probability and FinalScore to scan results, then rank.

    Parameters
    ----------
    scan_results : DataFrame from scanner.scan_market()
    model_name : which ML model to use for probabilities

    Returns ranked DataFrame with ml_probability and final_rank columns.
    """
    if scan_results.empty:
        return scan_results

    model = load_ml_model(model_name, model_dir)
    df = scan_results.copy()

    # Get ML probabilities per symbol
    ml_probs: dict[str, float] = {}
    for symbol in df["symbol"].unique():
        feat_path = features_dir / f"{symbol}.parquet"
        if not feat_path.exists():
            ml_probs[symbol] = 0.5
            continue

        feat_df = pd.read_parquet(feat_path)
        if len(feat_df) == 0:
            ml_probs[symbol] = 0.5
            continue

        last_row = feat_df.iloc[[-1]]
        prob = predict_probabilities(last_row, model=model)
        ml_probs[symbol] = float(prob.iloc[0])

    df["ml_probability"] = df["symbol"].map(ml_probs)

    # Recompute FinalScore with ML
    df["final_score"] = df.apply(
        lambda row: compute_final_score(
            row.get("strategy_score", 0),
            row.get("quality_score", 0),
            row.get("risk_reward_score", 0),
            row.get("smart_money_score", 0),
            row.get("ml_probability", 0.5),
        ),
        axis=1,
    )

    df.sort_values("final_score", ascending=False, inplace=True)
    df["final_rank"] = range(1, len(df) + 1)
    df.reset_index(drop=True, inplace=True)

    logger.info("Ranked %d opportunities", len(df))
    return df


# ── CLI ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from scanner import scan_market

    results = scan_market()
    ranked = rank_opportunities(results)
    if not ranked.empty:
        print(
            ranked[
                [
                    "final_rank",
                    "symbol",
                    "strategy",
                    "signal",
                    "final_score",
                    "ml_probability",
                ]
            ].head(20)
        )
