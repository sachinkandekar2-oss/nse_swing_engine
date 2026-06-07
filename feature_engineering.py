"""Feature Engineering V7 for the NSE Swing Engine.

Generates a comprehensive feature set for every stock:
Trend, Momentum, Volatility, Volume, Relative Strength, Breakouts,
Distance, Trend Score, VCP features, and Forward Returns.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import ta

from config.settings import (
    ADX_PERIOD,
    ATR_PERIODS,
    BREAKOUT_PERIODS,
    EMA_PERIODS,
    FEATURES_DIR,
    FORWARD_RETURN_DAYS,
    RAW_DIR,
    RSI_PERIODS,
    TARGET_RETURN,
    VOL_PERIODS,
)
from utils.helpers import ensure_dirs, load_symbol_list
from utils.logger import get_logger

logger = get_logger("feature_engineering")


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all V7 features to a raw OHLCV DataFrame.

    Expects columns: Open, High, Low, Close, Volume.
    Returns the DataFrame with feature columns appended.
    """
    df = df.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"].astype(float)

    # ── Trend: EMAs ──────────────────────────────────────────────────
    for p in EMA_PERIODS:
        df[f"EMA{p}"] = close.ewm(span=p, adjust=False).mean()

    # ── Momentum: RSI ────────────────────────────────────────────────
    for p in RSI_PERIODS:
        df[f"RSI{p}"] = ta.momentum.RSIIndicator(close=close, window=p).rsi()

    # ── Trend Strength: ADX ──────────────────────────────────────────
    adx_indicator = ta.trend.ADXIndicator(
        high=high, low=low, close=close, window=ADX_PERIOD
    )
    df[f"ADX{ADX_PERIOD}"] = adx_indicator.adx()

    # ── Volatility: ATR ──────────────────────────────────────────────
    for p in ATR_PERIODS:
        atr = ta.volatility.AverageTrueRange(
            high=high, low=low, close=close, window=p
        ).average_true_range()
        df[f"ATR{p}"] = atr

    df["ATR_pct"] = df["ATR14"] / close * 100

    # ── Volume Features ──────────────────────────────────────────────
    for p in VOL_PERIODS:
        df[f"AvgVol{p}"] = volume.rolling(p).mean()
    df["RelVolume"] = volume / df["AvgVol20"].replace(0, np.nan)

    # ── Relative Strength ────────────────────────────────────────────
    ret_52w = close.pct_change(252)
    df["RS_52W"] = ret_52w.rolling(252, min_periods=126).apply(
        lambda x: (pd.Series(x).rank(pct=True).iloc[-1] if len(x) > 0 else np.nan),
        raw=False,
    )
    high_52w = close.rolling(252, min_periods=126).max()
    low_52w = close.rolling(252, min_periods=126).min()
    df["Position_52W"] = (close - low_52w) / ((high_52w - low_52w).replace(0, np.nan))

    # ── Breakouts ────────────────────────────────────────────────────
    for p in BREAKOUT_PERIODS:
        rolling_high = close.rolling(p, min_periods=p // 2).max()
        df[f"Breakout{p}"] = close / rolling_high.replace(0, np.nan)

    # ── Distance Features ────────────────────────────────────────────
    for p in [20, 50, 200]:
        ema_col = f"EMA{p}"
        if ema_col in df.columns:
            df[f"EMA{p}_Distance"] = (close - df[ema_col]) / df[ema_col].replace(
                0, np.nan
            )

    # ── Trend Score ──────────────────────────────────────────────────
    df["TrendScore"] = _compute_trend_score(df)

    # ── VCP Features ─────────────────────────────────────────────────
    df["ATR_Contraction"] = df["ATR14"] / df["ATR50"].replace(0, np.nan)
    df["Volume_Contraction"] = df["AvgVol20"] / df["AvgVol50"].replace(0, np.nan)
    df["Volatility20"] = close.pct_change().rolling(20).std() * np.sqrt(252)
    df["Volatility50"] = close.pct_change().rolling(50).std() * np.sqrt(252)
    df["VolatilityContraction"] = df["Volatility20"] / df["Volatility50"].replace(
        0, np.nan
    )

    high_20 = high.rolling(20).max()
    low_20 = low.rolling(20).min()
    df["RangeCompression"] = (high_20 - low_20) / close.replace(0, np.nan)

    # ── Forward Returns (for ML targets) ─────────────────────────────
    for d in FORWARD_RETURN_DAYS:
        df[f"Forward{d}DReturn"] = close.shift(-d) / close - 1

    df["Target"] = (df["Forward10DReturn"] > TARGET_RETURN).astype(int)

    return df


def _compute_trend_score(df: pd.DataFrame) -> pd.Series:
    """Compute trend score 0–3.

    0 = Bearish: Close < EMA50 and EMA50 < EMA200
    1 = Mixed: Close < EMA50 and EMA50 >= EMA200  (or vice versa)
    2 = Bullish: Close > EMA50 and EMA20 > EMA50
    3 = Strong Bullish: Close > EMA20 > EMA50 > EMA100 > EMA200
    """
    close = df["Close"]
    score = pd.Series(1, index=df.index, dtype=int)

    bearish = (close < df["EMA50"]) & (df["EMA50"] < df["EMA200"])
    score[bearish] = 0

    bullish = (close > df["EMA50"]) & (df["EMA20"] > df["EMA50"])
    score[bullish] = 2

    strong = (
        (close > df["EMA20"])
        & (df["EMA20"] > df["EMA50"])
        & (df["EMA50"] > df["EMA100"])
        & (df["EMA100"] > df["EMA200"])
    )
    score[strong] = 3

    return score


def engineer_all(
    symbols: list[str] | None = None,
    raw_dir: Path = RAW_DIR,
    features_dir: Path = FEATURES_DIR,
) -> dict[str, bool]:
    """Run feature engineering on all symbols.

    Returns a dict mapping symbol → success (True/False).
    """
    ensure_dirs(features_dir)
    if symbols is None:
        symbols = load_symbol_list()

    results: dict[str, bool] = {}
    total = len(symbols)

    for idx, symbol in enumerate(symbols, 1):
        try:
            path = raw_dir / f"{symbol}.parquet"
            if not path.exists():
                logger.warning("[%d/%d] No raw data for %s", idx, total, symbol)
                results[symbol] = False
                continue

            raw = pd.read_parquet(path)
            featured = compute_features(raw)
            out = features_dir / f"{symbol}.parquet"
            featured.to_parquet(out, engine="pyarrow")
            logger.info(
                "[%d/%d] Features generated for %s - %d rows",
                idx,
                total,
                symbol,
                len(featured),
            )
            results[symbol] = True
        except Exception as exc:
            logger.error(
                "[%d/%d] Feature engineering failed for %s: %s",
                idx,
                total,
                symbol,
                exc,
            )
            results[symbol] = False

    success = sum(v for v in results.values())
    logger.info("Feature engineering complete: %d/%d succeeded", success, total)
    return results


# ── CLI ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    engineer_all()
