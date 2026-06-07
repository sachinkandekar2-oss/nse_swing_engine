"""Tests for strategy modules."""

import numpy as np
import pandas as pd
import pytest

from strategies import (
    PullbackStrategy,
    RSLeaderStrategy,
    VCPStrategy,
    StrategySignal,
)


def _make_featured_df(
    n: int = 300,
    trend: str = "bullish",
) -> pd.DataFrame:
    """Generate synthetic featured data for strategy testing."""
    np.random.seed(42)
    dates = pd.bdate_range("2020-01-01", periods=n)
    if trend == "bullish":
        close = 100 + np.linspace(0, 50, n) + np.random.randn(n) * 2
    else:
        close = 150 - np.linspace(0, 50, n) + np.random.randn(n) * 2

    df = pd.DataFrame(
        {
            "Open": close - np.random.rand(n),
            "High": close + np.abs(np.random.randn(n)),
            "Low": close - np.abs(np.random.randn(n)),
            "Close": close,
            "Volume": np.random.randint(100000, 5000000, n).astype(float),
        },
        index=dates,
    )

    # Add required feature columns
    df["EMA20"] = close * 0.99
    df["EMA50"] = close * 0.97
    df["EMA100"] = close * 0.95
    df["EMA200"] = close * 0.93
    df["RSI14"] = 55.0
    df["RSI21"] = 55.0
    df["ADX14"] = 30.0
    df["ATR14"] = close * 0.02
    df["ATR20"] = close * 0.022
    df["ATR50"] = close * 0.025
    df["ATR_pct"] = 2.0
    df["AvgVol20"] = 1000000.0
    df["AvgVol50"] = 900000.0
    df["RelVolume"] = 1.2
    df["RS_52W"] = 0.96
    df["Position_52W"] = 0.92
    df["Breakout20"] = 0.99
    df["Breakout55"] = 0.99
    df["Breakout100"] = 0.95
    df["EMA20_Distance"] = -0.01
    df["EMA50_Distance"] = 0.03
    df["EMA200_Distance"] = 0.07
    df["TrendScore"] = 3
    df["ATR_Contraction"] = 0.8
    df["Volume_Contraction"] = 0.7
    df["Volatility20"] = 0.2
    df["Volatility50"] = 0.3
    df["VolatilityContraction"] = 0.65
    df["RangeCompression"] = 0.08

    return df


class TestPullbackStrategy:
    def test_generates_signal_on_pullback(self) -> None:
        df = _make_featured_df(trend="bullish")
        strat = PullbackStrategy()
        sig = strat.scan(df, "TEST")
        assert sig is not None
        assert isinstance(sig, StrategySignal)
        assert sig.strategy == "PULLBACK"
        assert sig.entry > 0
        assert sig.stop < sig.entry
        assert sig.target > sig.entry

    def test_no_signal_short_data(self) -> None:
        df = _make_featured_df(n=50)
        strat = PullbackStrategy()
        assert strat.scan(df, "TEST") is None


class TestRSLeaderStrategy:
    def test_generates_signal_on_rs_leader(self) -> None:
        df = _make_featured_df(n=300, trend="bullish")
        strat = RSLeaderStrategy()
        sig = strat.scan(df, "TEST")
        assert sig is not None
        assert sig.strategy == "RS_LEADER"

    def test_no_signal_short_data(self) -> None:
        df = _make_featured_df(n=100)
        strat = RSLeaderStrategy()
        assert strat.scan(df, "TEST") is None


class TestVCPStrategy:
    def test_generates_signal_on_vcp(self) -> None:
        df = _make_featured_df(n=300)
        strat = VCPStrategy()
        sig = strat.scan(df, "TEST")
        assert sig is not None
        assert sig.strategy == "VCP"

    def test_signal_has_valid_levels(self) -> None:
        df = _make_featured_df(n=300)
        strat = VCPStrategy()
        sig = strat.scan(df, "TEST")
        assert sig is not None
        assert sig.stop < sig.entry < sig.target
        assert sig.r_multiple > 0
