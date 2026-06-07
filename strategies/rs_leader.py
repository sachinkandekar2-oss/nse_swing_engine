"""Relative Strength Leader Strategy — buy the strongest stocks."""

from __future__ import annotations

import pandas as pd

from config.settings import (
    ATR_STOP_MULTIPLIER,
    ATR_TARGET_MULTIPLIER,
    RS_LEADER_PARAMS as P,
)
from strategies.base import BaseStrategy, StrategySignal


class RSLeaderStrategy(BaseStrategy):
    """Detect relative strength leaders near breakout levels."""

    name = "RS_LEADER"

    def scan(self, df: pd.DataFrame, symbol: str) -> StrategySignal | None:
        if len(df) < 252:
            return None

        row = self._last_row(df)

        # ── Conditions ───────────────────────────────────────────────
        rs = row.get("RS_52W", 0)
        pos = row.get("Position_52W", 0)
        brk55 = row.get("Breakout55", 0)
        trend = row.get("TrendScore", 0)
        rsi = row.get("RSI14", 50)

        rs_ok = rs > P["rs_52w_min"]
        pos_ok = pos > P["position_52w_min"]
        brk_ok = brk55 > P["breakout55_min"]
        trend_ok = trend >= P["trend_score_min"]
        rsi_ok = P["rsi_min"] <= rsi <= P["rsi_max"]
        not_overbought = rsi < P["rsi_overbought"]
        vol_ok = row.get("RelVolume", 0) > 0.8

        if not (rs_ok and pos_ok and brk_ok and trend_ok and rsi_ok and not_overbought):
            return None

        # ── Scoring ──────────────────────────────────────────────────
        strategy_score = 0.0
        strategy_score += 20 if rs_ok else 0
        strategy_score += 15 if pos_ok else 0
        strategy_score += 20 if brk_ok else 0
        strategy_score += 15 if trend_ok else 0
        strategy_score += 15 if rsi_ok else 0
        strategy_score += 15 if vol_ok else 0

        close = row["Close"]
        atr = row.get("ATR14", close * 0.02)
        stop = close - ATR_STOP_MULTIPLIER * atr
        target = close + ATR_TARGET_MULTIPLIER * atr
        r_mult = round(ATR_TARGET_MULTIPLIER / ATR_STOP_MULTIPLIER, 2)

        quality_score = min(100, rs * 100)
        rr_score = min(100, r_mult * 30)

        final = strategy_score * 0.4 + quality_score * 0.3 + rr_score * 0.3
        signal_label = self._compute_signal_label(final)

        return StrategySignal(
            symbol=symbol,
            strategy=self.name,
            signal=signal_label,
            strategy_score=round(strategy_score, 2),
            quality_score=round(quality_score, 2),
            risk_reward_score=round(rr_score, 2),
            final_score=round(final, 2),
            entry=round(close, 2),
            stop=round(stop, 2),
            target=round(target, 2),
            r_multiple=r_mult,
            details={
                "rs_52w": round(rs, 4),
                "position_52w": round(pos, 4),
                "breakout55": round(brk55, 4),
                "rsi14": round(rsi, 2),
                "trend_score": int(trend),
            },
        )
