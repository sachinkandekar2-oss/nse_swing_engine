"""Options & Open Interest Analysis Engine.

Supports NSE Futures OI, Stock Options OI, and Fyers OI data.
Detects OI build-up patterns, OI spurts, and computes Smart Money Score.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from utils.logger import get_logger

logger = get_logger("oi_analysis")


class OIClassification(str, Enum):
    """OI build-up classification."""

    LONG_BUILD_UP = "LONG_BUILD_UP"
    SHORT_BUILD_UP = "SHORT_BUILD_UP"
    SHORT_COVERING = "SHORT_COVERING"
    LONG_UNWINDING = "LONG_UNWINDING"
    NEUTRAL = "NEUTRAL"


@dataclass
class OISignal:
    """Structured OI signal for a symbol."""

    symbol: str
    classification: OIClassification
    price_change_pct: float
    oi_change_pct: float
    oi_spurt: float
    pcr: float
    max_call_oi: float
    max_put_oi: float
    call_addition: float
    put_addition: float
    score: int
    smart_money_score: float


def classify_oi(
    price_change_pct: float, oi_change_pct: float
) -> tuple[OIClassification, int]:
    """Classify OI build-up pattern and assign a directional score.

    Returns (classification, score).
    """
    if price_change_pct > 0 and oi_change_pct > 0:
        return OIClassification.LONG_BUILD_UP, 30
    if price_change_pct < 0 and oi_change_pct > 0:
        return OIClassification.SHORT_BUILD_UP, -30
    if price_change_pct > 0 and oi_change_pct < 0:
        return OIClassification.SHORT_COVERING, 20
    if price_change_pct < 0 and oi_change_pct < 0:
        return OIClassification.LONG_UNWINDING, -20
    return OIClassification.NEUTRAL, 0


def compute_oi_spurt(current_oi: float, avg_oi_20d: float) -> float:
    """OI Spurt = Current OI / 20-day Average OI."""
    if avg_oi_20d <= 0:
        return 0.0
    return current_oi / avg_oi_20d


def detect_institutional_oi(
    oi_spurt: float,
    price_change_pct: float,
    spurt_threshold: float = 2.0,
    price_threshold: float = 2.0,
) -> str | None:
    """Detect institutional OI patterns.

    Returns 'INSTITUTIONAL_LONG', 'INSTITUTIONAL_SHORT', or None.
    """
    if oi_spurt > spurt_threshold:
        if price_change_pct > price_threshold:
            return "INSTITUTIONAL_LONG"
        if price_change_pct < -price_threshold:
            return "INSTITUTIONAL_SHORT"
    return None


def compute_smart_money_score(
    price_action_score: float,
    oi_structure_score: float,
    pcr_score: float,
    volume_score: float,
) -> float:
    """Compute Smart Money Score (0–100).

    Weights: 40% Price Action, 30% OI Structure, 20% PCR, 10% Volume.
    """
    score = (
        0.40 * price_action_score
        + 0.30 * oi_structure_score
        + 0.20 * pcr_score
        + 0.10 * volume_score
    )
    return round(min(max(score, 0.0), 100.0), 2)


def analyse_oi_data(oi_df: pd.DataFrame) -> pd.DataFrame:
    """Analyse a DataFrame of OI data and add classification columns.

    Expected columns: Symbol, Close, PrevClose, OI, PrevOI,
                      CallOI, PutOI, PrevCallOI, PrevPutOI, Volume, AvgVol20.
    """
    df = oi_df.copy()

    df["PriceChange_pct"] = (
        (df["Close"] - df["PrevClose"]) / df["PrevClose"].replace(0, np.nan) * 100
    )
    df["OIChange_pct"] = (
        (df["OI"] - df["PrevOI"]) / df["PrevOI"].replace(0, np.nan) * 100
    )

    classifications = []
    scores = []
    for _, row in df.iterrows():
        cls, sc = classify_oi(row["PriceChange_pct"], row["OIChange_pct"])
        classifications.append(cls.value)
        scores.append(sc)

    df["OI_Classification"] = classifications
    df["OI_Score"] = scores

    # PCR
    df["PCR"] = df["PutOI"] / df["CallOI"].replace(0, np.nan)

    # Call / Put Addition
    df["CallAddition"] = df["CallOI"] - df.get("PrevCallOI", 0)
    df["PutAddition"] = df["PutOI"] - df.get("PrevPutOI", 0)

    # Max OI strikes
    df["MaxCallOI"] = df["CallOI"]
    df["MaxPutOI"] = df["PutOI"]

    return df


def build_oi_signals(
    oi_df: pd.DataFrame,
    avg_oi_col: str = "AvgOI20",
) -> list[OISignal]:
    """Build structured OI signals from analysed OI data."""
    signals: list[OISignal] = []

    for _, row in oi_df.iterrows():
        cls, score = classify_oi(
            row.get("PriceChange_pct", 0),
            row.get("OIChange_pct", 0),
        )
        oi_spurt = compute_oi_spurt(row.get("OI", 0), row.get(avg_oi_col, 1))
        pcr = row.get("PCR", 0.0)

        # Normalise sub-scores to 0–100 for smart money
        price_score = min(abs(row.get("PriceChange_pct", 0)) * 10, 100)
        oi_score_norm = min(abs(row.get("OIChange_pct", 0)) * 5, 100)
        pcr_score = min(pcr * 50, 100) if pcr > 0 else 0
        vol_ratio = row.get("Volume", 0) / max(row.get("AvgVol20", 1), 1)
        vol_score = min(vol_ratio * 25, 100)

        smart_money = compute_smart_money_score(
            price_score, oi_score_norm, pcr_score, vol_score
        )

        signals.append(
            OISignal(
                symbol=row["Symbol"],
                classification=cls,
                price_change_pct=round(row.get("PriceChange_pct", 0), 2),
                oi_change_pct=round(row.get("OIChange_pct", 0), 2),
                oi_spurt=round(oi_spurt, 2),
                pcr=round(pcr, 2),
                max_call_oi=row.get("MaxCallOI", 0),
                max_put_oi=row.get("MaxPutOI", 0),
                call_addition=row.get("CallAddition", 0),
                put_addition=row.get("PutAddition", 0),
                score=score,
                smart_money_score=smart_money,
            )
        )

    return signals


def create_sample_oi_dataframe() -> pd.DataFrame:
    """Create a sample OI DataFrame for testing / demo purposes."""
    data = {
        "Symbol": ["RELIANCE", "TCS", "INFY", "HDFCBANK", "SBIN"],
        "Close": [2500, 3800, 1600, 1700, 620],
        "PrevClose": [2450, 3850, 1580, 1680, 630],
        "OI": [5000000, 3000000, 4000000, 6000000, 8000000],
        "PrevOI": [4500000, 3200000, 3800000, 5800000, 8500000],
        "CallOI": [2000000, 1500000, 1800000, 2500000, 3500000],
        "PutOI": [2500000, 1200000, 2200000, 3000000, 4000000],
        "PrevCallOI": [1800000, 1600000, 1700000, 2400000, 3600000],
        "PrevPutOI": [2200000, 1300000, 2000000, 2800000, 4200000],
        "Volume": [15000000, 5000000, 8000000, 12000000, 20000000],
        "AvgVol20": [12000000, 4500000, 7000000, 10000000, 18000000],
        "AvgOI20": [4000000, 3100000, 3700000, 5500000, 8200000],
    }
    return pd.DataFrame(data)
