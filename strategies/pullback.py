"""Pullback Strategy — buy dips in strong uptrends near EMA20."""

from __future__ import annotations

import pandas as pd

from config.settings import (
    ATR_STOP_MULTIPLIER,
    ATR_TARGET_MULTIPLIER,
    PULLBACK_PARAMS as P,
)
from strategies.base import BaseStrategy, StrategySignal


class PullbackStrategy(BaseStrategy):
    """Detect pullback entries in strongly trending stocks."""

    name = "PULLBACK"

    def scan(self, df: pd.DataFrame, symbol: str) -> StrategySignal | None:
        if len(df) < 200:
            return None

        row = self._last_row(df)

        # ── Conditions ───────────────────────────────────────────────
        trend_ok = row.get("TrendScore", 0) >= P["trend_score_min"]
        ema_dist = row.get("EMA20_Distance", 999)
        dist_ok = P["ema_distance_min"] <= ema_dist <= P["ema_distance_max"]
        rsi = row.get("RSI14", 50)
        rsi_ok = P["rsi_min"] <= rsi <= P["rsi_max"]
        adx = row.get("ADX14", 0)
        adx_ok = adx > P["adx_min"]
        vol_ok = row.get("RelVolume", 0) > 0.8

        if not (trend_ok and dist_ok and rsi_ok and adx_ok):
            return None

        # ── Scoring ──────────────────────────────────────────────────
        strategy_score = 0.0
        strategy_score += 25 if trend_ok else 0
        strategy_score += 25 if dist_ok else 0
        strategy_score += 20 if rsi_ok else 0
        strategy_score += 15 if adx_ok else 0
        strategy_score += 15 if vol_ok else 0

        close = row["Close"]
        atr = row.get("ATR14", close * 0.02)
        stop = close - ATR_STOP_MULTIPLIER * atr
        target = close + ATR_TARGET_MULTIPLIER * atr
        r_mult = round(ATR_TARGET_MULTIPLIER / ATR_STOP_MULTIPLIER, 2)

        quality_score = min(100, adx * 2 + (100 - abs(ema_dist * 1000)))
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
                "ema20_distance": round(ema_dist, 4),
                "rsi14": round(rsi, 2),
                "adx14": round(adx, 2),
                "rel_volume": round(row.get("RelVolume", 0), 2),
                "trend_score": int(row.get("TrendScore", 0)),
            },
        )
