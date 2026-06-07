"""Tests for position sizing utilities."""

import pytest

from utils.position_sizing import PositionSize, calculate_position


class TestCalculatePosition:
    def test_basic_position(self) -> None:
        pos = calculate_position("RELIANCE", 2500.0, 50.0)
        assert isinstance(pos, PositionSize)
        assert pos.symbol == "RELIANCE"
        assert pos.entry_price == 2500.0
        assert pos.stop_loss < pos.entry_price
        assert pos.target > pos.entry_price
        assert pos.quantity >= 1

    def test_risk_per_trade(self) -> None:
        pos = calculate_position("TCS", 3000.0, 60.0, risk_per_trade=1000)
        # Qty = 1000 / (1.5 * 60) = 1000 / 90 ≈ 11
        assert pos.quantity == 11

    def test_r_multiple(self) -> None:
        pos = calculate_position("INFY", 1500.0, 30.0)
        # R = 3.0 / 1.5 = 2.0
        assert pos.r_multiple == 2.0

    def test_small_atr(self) -> None:
        pos = calculate_position("SBIN", 500.0, 5.0)
        assert pos.quantity > 0
        assert pos.stop_loss > 0
