"""OI Leader Strategy — buy stocks with confirmed Long Build-Up and OI spurt."""

from __future__ import annotations

import pandas as pd

from config.settings import (
    ATR_STOP_MULTIPLIER,
    ATR_TARGET_MULTIPLIER,
    OI_LEADER_PARAMS as P,
)
from strategies.base import BaseStrategy, StrategySignal


class OILeaderStrategy(BaseStrategy):
    """Detect stocks with institutional OI accumulation patterns."""

    name = "OI_LEADER"

    def scan(
        self,
        df: pd.DataFrame,
        symbol: str,
        oi_data: dict | None = None,
    ) -> StrategySignal | None:
        if len(df) < 100:
            return None

        row = self._last_row(df)
        rs = row.get("RS_52W", 0)
        rs_ok = rs > P["rs_52w_min"]

        if not rs_ok:
            return None

        # OI data is optional — if not provided, skip OI conditions
        if oi_data is None:
            return None

        oi_spurt = oi_data.get("oi_spurt", 0)
        pcr = oi_data.get("pcr", 0)
        classification = oi_data.get("classification", "")

        spurt_ok = oi_spurt > P["oi_spurt_min"]
        pcr_ok = pcr > P["pcr_min"]
        long_build = classification == "LONG_BUILD_UP"

        if not (spurt_ok and pcr_ok and long_build):
            return None

        # ── Scoring ──────────────────────────────────────────────────
        strategy_score = 0.0
        strategy_score += 30 if long_build else 0
        strategy_score += 25 if spurt_ok else 0
        strategy_score += 25 if pcr_ok else 0
        strategy_score += 20 if rs_ok else 0

        close = row["Close"]
        atr = row.get("ATR14", close * 0.02)
        stop = close - ATR_STOP_MULTIPLIER * atr
        target = close + ATR_TARGET_MULTIPLIER * atr
        r_mult = round(ATR_TARGET_MULTIPLIER / ATR_STOP_MULTIPLIER, 2)

        quality_score = min(100, oi_spurt * 30 + pcr * 20)
        rr_score = min(100, r_mult * 30)
        smart_money = oi_data.get("smart_money_score", 0)

        final = (
            strategy_score * 0.3
            + quality_score * 0.2
            + rr_score * 0.2
            + smart_money * 0.3
        )
        signal_label = self._compute_signal_label(final)

        return StrategySignal(
            symbol=symbol,
            strategy=self.name,
            signal=signal_label,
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
                "oi_spurt": round(oi_spurt, 2),
                "pcr": round(pcr, 2),
                "classification": classification,
                "rs_52w": round(rs, 4),
            },
        )
