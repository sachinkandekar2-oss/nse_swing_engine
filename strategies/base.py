"""Base strategy class and signal dataclass."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class StrategySignal:
    """Output signal from a strategy scan."""

    symbol: str
    strategy: str
    signal: str  # STRONG BUY, BUY, WATCHLIST, AVOID
    strategy_score: float = 0.0
    quality_score: float = 0.0
    risk_reward_score: float = 0.0
    smart_money_score: float = 0.0
    final_score: float = 0.0
    entry: float = 0.0
    stop: float = 0.0
    target: float = 0.0
    r_multiple: float = 0.0
    details: dict = field(default_factory=dict)


class BaseStrategy(ABC):
    """Abstract base class for all strategies."""

    name: str = "BASE"

    @abstractmethod
    def scan(self, df: pd.DataFrame, symbol: str) -> StrategySignal | None:
        """Scan a single stock's featured DataFrame for signals.

        Returns a StrategySignal if conditions are met, else None.
        """
        ...

    def _last_row(self, df: pd.DataFrame) -> pd.Series:
        """Return the most recent complete row (excluding forward-return NaNs)."""
        return df.iloc[-1]

    def _compute_signal_label(self, score: float) -> str:
        """Map a 0–100 score to a signal label."""
        if score >= 80:
            return "STRONG BUY"
        if score >= 60:
            return "BUY"
        if score >= 40:
            return "WATCHLIST"
        return "AVOID"
