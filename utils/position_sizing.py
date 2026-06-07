"""Position sizing utilities based on ATR-based risk management."""

from __future__ import annotations

from dataclasses import dataclass

from config.settings import (
    ATR_STOP_MULTIPLIER,
    ATR_TARGET_MULTIPLIER,
    RISK_PER_TRADE,
)


@dataclass
class PositionSize:
    """Calculated position sizing output."""

    symbol: str
    entry_price: float
    stop_loss: float
    target: float
    quantity: int
    risk_amount: float
    reward_amount: float
    r_multiple: float


def calculate_position(
    symbol: str,
    entry_price: float,
    atr: float,
    risk_per_trade: float = RISK_PER_TRADE,
    stop_multiplier: float = ATR_STOP_MULTIPLIER,
    target_multiplier: float = ATR_TARGET_MULTIPLIER,
) -> PositionSize:
    """Calculate position size, stop loss, and target for a trade.

    Risk per trade defaults to INR 1000.
    Stop = entry - stop_multiplier * ATR
    Target = entry + target_multiplier * ATR
    Qty = risk / (stop_multiplier * ATR)
    """
    atr_stop = stop_multiplier * atr
    atr_target = target_multiplier * atr

    stop_loss = entry_price - atr_stop
    target = entry_price + atr_target
    quantity = max(1, int(risk_per_trade / atr_stop))

    risk_amount = quantity * atr_stop
    reward_amount = quantity * atr_target
    r_multiple = round(target_multiplier / stop_multiplier, 2)

    return PositionSize(
        symbol=symbol,
        entry_price=round(entry_price, 2),
        stop_loss=round(stop_loss, 2),
        target=round(target, 2),
        quantity=quantity,
        risk_amount=round(risk_amount, 2),
        reward_amount=round(reward_amount, 2),
        r_multiple=r_multiple,
    )
