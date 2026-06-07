"""Institutional Breakout Strategy — highest conviction breakouts with OI confirmation."""

from __future__ import annotations

import pandas as pd

from config.settings import (
    ATR_STOP_MULTIPLIER,
    ATR_TARGET_MULTIPLIER,
    INSTITUTIONAL_BREAKOUT_PARAMS as P,
)
from strategies.base import BaseStrategy, StrategySignal


class InstitutionalBreakoutStrategy(BaseStrategy):
    """Detect breakouts confirmed by institutional OI activity."""

    name = "INSTITUTIONAL_BREAKOUT"

    def scan(
        self,
        df: pd.DataFrame,
        symbol: str,
        oi_data: dict | None = None,
    ) -> StrategySignal | None:
        if len(df) < 252:
            return None

        row = self._last_row(df)

        # ── Price Conditions ─────────────────────────────────────────
        brk55 = row.get("Breakout55", 0)
        rs = row.get("RS_52W", 0)

        brk_ok = brk55 > P["breakout55_min"]
        rs_ok = rs > P["rs_52w_min"]

        if not (brk_ok and rs_ok):
            return None

        # ── OI Conditions ────────────────────────────────────────────
        if oi_data is None:
            return None

        oi_spurt = oi_data.get("oi_spurt", 0)
        classification = oi_data.get("classification", "")

        spurt_ok = oi_spurt > P["oi_spurt_min"]
        long_build = classification == "LONG_BUILD_UP"

        if not (spurt_ok and long_build):
            return None

        # ── Scoring: always 100 for institutional breakout ───────────
        strategy_score = 100.0
        close = row["Close"]
        atr = row.get("ATR14", close * 0.02)
        stop = close - ATR_STOP_MULTIPLIER * atr
        target = close + ATR_TARGET_MULTIPLIER * atr
        r_mult = round(ATR_TARGET_MULTIPLIER / ATR_STOP_MULTIPLIER, 2)

        quality_score = min(100, rs * 100 + oi_spurt * 10)
        rr_score = min(100, r_mult * 30)
        smart_money = oi_data.get("smart_money_score", 0)

        final = (
            strategy_score * 0.3
            + quality_score * 0.2
            + rr_score * 0.2
            + smart_money * 0.3
        )

        return StrategySignal(
            symbol=symbol,
            strategy=self.name,
            signal="STRONG BUY",
            strategy_score=round(strategy_score, 2),
            quality_score=round(quality_score, 2),
            risk_reward_score=round(rr_score, 2),
            smart_money_score=round(smart_money, 2),
            final_score=round(final, 2),
            entry=round(close, 2),
            stop=round(stop, 2),
            target=round(target, 2),
            r_multiple=r_mult,
            details={
                "breakout55": round(brk55, 4),
                "rs_52w": round(rs, 4),
                "oi_spurt": round(oi_spurt, 2),
                "classification": classification,
            },
        )
