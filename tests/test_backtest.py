"""Tests for the backtest engine."""

import pytest

from backtest import Trade, compute_metrics


def _make_trades() -> list[Trade]:
    """Create sample trades for metrics testing."""
    return [
        Trade(
            symbol="RELIANCE",
            strategy="PULLBACK",
            entry_date="2023-01-01",
            entry_price=2500,
            stop_loss=2425,
            target=2725,
            exit_date="2023-01-15",
            exit_price=2725,
            exit_reason="TARGET",
            pnl=225,
            pnl_pct=0.09,
            hold_days=10,
            r_multiple=2.0,
        ),
        Trade(
            symbol="TCS",
            strategy="PULLBACK",
            entry_date="2023-02-01",
            entry_price=3500,
            stop_loss=3395,
            target=3815,
            exit_date="2023-02-10",
            exit_price=3395,
            exit_reason="STOP_LOSS",
            pnl=-105,
            pnl_pct=-0.03,
            hold_days=7,
            r_multiple=-1.0,
        ),
        Trade(
            symbol="INFY",
            strategy="PULLBACK",
            entry_date="2023-03-01",
            entry_price=1500,
            stop_loss=1455,
            target=1635,
            exit_date="2023-03-20",
            exit_price=1600,
            exit_reason="TIME_EXIT",
            pnl=100,
            pnl_pct=0.067,
            hold_days=15,
            r_multiple=1.5,
        ),
    ]


class TestComputeMetrics:
    def test_total_trades(self) -> None:
        trades = _make_trades()
        result = compute_metrics(trades, "PULLBACK")
        assert result.total_trades == 3

    def test_win_rate(self) -> None:
        trades = _make_trades()
        result = compute_metrics(trades, "PULLBACK")
        assert result.winners == 2
        assert result.losers == 1
        assert abs(result.win_rate - 2 / 3) < 0.01

    def test_profit_factor(self) -> None:
        trades = _make_trades()
        result = compute_metrics(trades, "PULLBACK")
        assert result.profit_factor > 0

    def test_empty_trades(self) -> None:
        result = compute_metrics([], "EMPTY")
        assert result.total_trades == 0
        assert result.win_rate == 0
