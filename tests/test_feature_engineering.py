"""Tests for feature engineering module."""

import numpy as np
import pandas as pd
import pytest

from feature_engineering import compute_features, _compute_trend_score


def _make_ohlcv(n: int = 300) -> pd.DataFrame:
    """Generate synthetic OHLCV data for testing."""
    np.random.seed(42)
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    high = close + np.abs(np.random.randn(n))
    low = close - np.abs(np.random.randn(n))
    open_ = close + np.random.randn(n) * 0.3
    volume = np.random.randint(100000, 5000000, n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


class TestComputeFeatures:
    """Test suite for compute_features."""

    def test_output_has_expected_columns(self) -> None:
        df = _make_ohlcv()
        result = compute_features(df)
        expected = [
            "EMA20",
            "EMA50",
            "EMA100",
            "EMA200",
            "RSI14",
            "RSI21",
            "ADX14",
            "ATR14",
            "ATR20",
            "ATR50",
            "ATR_pct",
            "AvgVol20",
            "AvgVol50",
            "RelVolume",
            "RS_52W",
            "Position_52W",
            "Breakout20",
            "Breakout55",
            "Breakout100",
            "EMA20_Distance",
            "EMA50_Distance",
            "EMA200_Distance",
            "TrendScore",
            "ATR_Contraction",
            "Volume_Contraction",
            "Volatility20",
            "Volatility50",
            "VolatilityContraction",
            "RangeCompression",
            "Forward5DReturn",
            "Forward10DReturn",
            "Forward20DReturn",
            "Target",
        ]
        for col in expected:
            assert col in result.columns, f"Missing column: {col}"

    def test_trend_score_values(self) -> None:
        df = _make_ohlcv()
        result = compute_features(df)
        assert result["TrendScore"].isin([0, 1, 2, 3]).all()

    def test_rsi_range(self) -> None:
        df = _make_ohlcv()
        result = compute_features(df)
        rsi = result["RSI14"].dropna()
        assert (rsi >= 0).all() and (rsi <= 100).all()

    def test_target_is_binary(self) -> None:
        df = _make_ohlcv()
        result = compute_features(df)
        assert result["Target"].dropna().isin([0, 1]).all()

    def test_no_input_mutation(self) -> None:
        df = _make_ohlcv()
        original_cols = list(df.columns)
        compute_features(df)
        assert list(df.columns) == original_cols
