"""VCP (Volatility Contraction Pattern) Strategy."""

from __future__ import annotations

import pandas as pd

from config.settings import (
    ATR_STOP_MULTIPLIER,
    ATR_TARGET_MULTIPLIER,
    VCP_PARAMS as P,
)
from strategies.base import BaseStrategy, StrategySignal


class VCPStrategy(BaseStrategy):
    """Detect Volatility Contraction Patterns — tightening bases before breakouts."""

    name = "VCP"

    def scan(self, df: pd.DataFrame, symbol: str) -> StrategySignal | None:
        if len(df) < 100:
            return None

        row = self._last_row(df)

        # ── Conditions ───────────────────────────────────────────────
        vol_c = row.get("VolatilityContraction", 999)
        volm_c = row.get("Volume_Contraction", 999)
        range_c = row.get("RangeCompression", 999)
        brk55 = row.get("Breakout55", 0)
        rs = row.get("RS_52W", 0)

        vc_ok = vol_c < P["volatility_contraction_max"]
        vmc_ok = volm_c < P["volume_contraction_max"]
        rc_ok = range_c < P["range_compression_max"]
        brk_ok = brk55 > P["breakout55_min"]
        rs_ok = rs > P["rs_52w_min"]

        if not (vc_ok and vmc_ok and rc_ok and brk_ok and rs_ok):
            return None

        # ── Scoring ──────────────────────────────────────────────────
        strategy_score = 0.0
        strategy_score += 25 if vc_ok else 0
        strategy_score += 20 if vmc_ok else 0
        strategy_score += 20 if rc_ok else 0
        strategy_score += 20 if brk_ok else 0
        strategy_score += 15 if rs_ok else 0

        close = row["Close"]
        atr = row.get("ATR14", close * 0.02)
        stop = close - ATR_STOP_MULTIPLIER * atr
        target = close + ATR_TARGET_MULTIPLIER * atr
        r_mult = round(ATR_TARGET_MULTIPLIER / ATR_STOP_MULTIPLIER, 2)

        quality_score = min(100, (1 - vol_c) * 200 + rs * 50)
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
                "vol_contraction": round(vol_c, 4),
                "volume_contraction": round(volm_c, 4),
                "range_compression": round(range_c, 4),
                "breakout55": round(brk55, 4),
                "rs_52w": round(rs, 4),
            },
        )
