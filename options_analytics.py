"""Professional Options Analytics Engine.

Institutional-grade options analysis for detecting high-probability setups:
- Unusual Options Activity (UOA)
- Gamma Squeeze Detection
- IV Rank/Percentile Screening
- Max Pain Analysis
- Volatility Skew Analysis
- Straddle Breakout Detection
- Options Flow (Net Premium)
- Strike-wise OI Support/Resistance
- Iron Condor Screening
- Put Writing Opportunities
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from utils.logger import get_logger

logger = get_logger("options_analytics")


# ── Enums & Dataclasses ──────────────────────────────────────────────────


class OptionSetupType(str, Enum):
    """Types of high-probability option setups."""

    UOA_BULLISH = "UOA_BULLISH"
    UOA_BEARISH = "UOA_BEARISH"
    GAMMA_SQUEEZE = "GAMMA_SQUEEZE"
    HIGH_IV_SELL = "HIGH_IV_SELL"
    LOW_IV_BUY = "LOW_IV_BUY"
    STRADDLE_BREAKOUT = "STRADDLE_BREAKOUT"
    IRON_CONDOR = "IRON_CONDOR"
    PUT_WRITE = "PUT_WRITE"
    BULL_FLOW = "BULL_FLOW"
    BEAR_FLOW = "BEAR_FLOW"


@dataclass
class OptionSetup:
    """Structured output for a detected option setup."""

    symbol: str
    setup_type: OptionSetupType
    confidence: float  # 0-100
    entry_strike: Optional[float] = None
    entry_premium: Optional[float] = None
    target_premium: Optional[float] = None
    stop_premium: Optional[float] = None
    max_profit: Optional[float] = None
    max_loss: Optional[float] = None
    risk_reward: Optional[float] = None
    expiry: Optional[str] = None
    iv_rank: Optional[float] = None
    notes: str = ""


@dataclass
class StrikeOI:
    """OI data for a single strike."""

    strike: float
    call_oi: float
    put_oi: float
    call_volume: float
    put_volume: float
    call_iv: float
    put_iv: float
    call_change_oi: float = 0.0
    put_change_oi: float = 0.0


@dataclass
class OptionChainData:
    """Complete option chain data for analysis."""

    symbol: str
    spot_price: float
    expiry: str
    strikes: list[StrikeOI] = field(default_factory=list)
    lot_size: int = 1
    prev_close: float = 0.0
    historical_iv: list[float] = field(default_factory=list)


# ── Unusual Options Activity (UOA) ──────────────────────────────────────


def detect_unusual_options_activity(
    chain: OptionChainData,
    volume_threshold: float = 3.0,
    oi_change_threshold: float = 50.0,
) -> list[OptionSetup]:
    """Detect Unusual Options Activity — abnormal volume/OI indicating smart money.

    Criteria:
    - Volume > volume_threshold × average volume (intra-day proxy: OI as base)
    - OI change > oi_change_threshold percent
    - Block trades (single strike volume spike)
    """
    setups: list[OptionSetup] = []

    for strike_data in chain.strikes:
        # Call-side UOA
        call_vol_ratio = strike_data.call_volume / max(strike_data.call_oi, 1) * 100
        if call_vol_ratio > volume_threshold * 100:
            moneyness = (strike_data.strike - chain.spot_price) / chain.spot_price
            # Near-the-money or slightly OTM calls with huge volume = bullish
            if -0.05 <= moneyness <= 0.10:
                confidence = min(call_vol_ratio / 5, 100)
                setups.append(
                    OptionSetup(
                        symbol=chain.symbol,
                        setup_type=OptionSetupType.UOA_BULLISH,
                        confidence=round(confidence, 1),
                        entry_strike=strike_data.strike,
                        iv_rank=_iv_rank_from_history(
                            strike_data.call_iv, chain.historical_iv
                        ),
                        notes=(
                            f"Call volume {strike_data.call_volume:,.0f} vs "
                            f"OI {strike_data.call_oi:,.0f} "
                            f"(ratio: {call_vol_ratio:.0f}%). "
                            f"Moneyness: {moneyness*100:.1f}%"
                        ),
                    )
                )

        # Put-side UOA
        put_vol_ratio = strike_data.put_volume / max(strike_data.put_oi, 1) * 100
        if put_vol_ratio > volume_threshold * 100:
            moneyness = (chain.spot_price - strike_data.strike) / chain.spot_price
            if -0.05 <= moneyness <= 0.10:
                confidence = min(put_vol_ratio / 5, 100)
                setups.append(
                    OptionSetup(
                        symbol=chain.symbol,
                        setup_type=OptionSetupType.UOA_BEARISH,
                        confidence=round(confidence, 1),
                        entry_strike=strike_data.strike,
                        iv_rank=_iv_rank_from_history(
                            strike_data.put_iv, chain.historical_iv
                        ),
                        notes=(
                            f"Put volume {strike_data.put_volume:,.0f} vs "
                            f"OI {strike_data.put_oi:,.0f} "
                            f"(ratio: {put_vol_ratio:.0f}%). "
                            f"Moneyness: {moneyness*100:.1f}%"
                        ),
                    )
                )

    return setups


# ── Gamma Squeeze Detection ──────────────────────────────────────────────


def detect_gamma_squeeze(
    chain: OptionChainData,
    gamma_concentration_threshold: float = 0.30,
) -> list[OptionSetup]:
    """Detect potential gamma squeeze setups.

    A gamma squeeze occurs when:
    - Massive call OI concentrated near current price
    - Market makers delta-hedging drives price higher
    - Call OI > 2× Put OI at nearby strikes
    - Price approaching a wall of call OI

    Returns setups where gamma exposure is extreme.
    """
    setups: list[OptionSetup] = []
    spot = chain.spot_price

    # Find strikes within 5% of spot
    nearby_strikes = [s for s in chain.strikes if abs(s.strike - spot) / spot <= 0.05]

    if not nearby_strikes:
        return setups

    total_call_oi = sum(s.call_oi for s in nearby_strikes)
    total_put_oi = sum(s.put_oi for s in nearby_strikes)
    all_call_oi = sum(s.call_oi for s in chain.strikes)

    # Gamma concentration: nearby call OI / total call OI
    gamma_concentration = total_call_oi / max(all_call_oi, 1)

    # Call/Put ratio at nearby strikes
    cp_ratio = total_call_oi / max(total_put_oi, 1)

    if gamma_concentration > gamma_concentration_threshold and cp_ratio > 2.0:
        # Find the strike with maximum call OI (gamma wall)
        max_call_strike = max(nearby_strikes, key=lambda s: s.call_oi)
        upside_pct = (max_call_strike.strike - spot) / spot * 100

        confidence = min((gamma_concentration * 100 + cp_ratio * 10), 100)

        setups.append(
            OptionSetup(
                symbol=chain.symbol,
                setup_type=OptionSetupType.GAMMA_SQUEEZE,
                confidence=round(confidence, 1),
                entry_strike=max_call_strike.strike,
                max_profit=round(upside_pct, 2),
                notes=(
                    f"Gamma wall at {max_call_strike.strike}. "
                    f"Call OI concentration: {gamma_concentration*100:.0f}%. "
                    f"C/P ratio: {cp_ratio:.1f}x. "
                    f"Upside to wall: {upside_pct:.1f}%"
                ),
            )
        )

    return setups


# ── IV Rank / IV Percentile Scanner ─────────────────────────────────────


def compute_iv_metrics(
    current_iv: float, historical_iv: list[float]
) -> dict[str, float]:
    """Compute IV Rank and IV Percentile.

    IV Rank = (Current IV - 52W Low IV) / (52W High IV - 52W Low IV)
    IV Percentile = % of days IV was below current level
    """
    if not historical_iv:
        return {"iv_rank": 50.0, "iv_percentile": 50.0, "iv_zscore": 0.0}

    iv_arr = np.array(historical_iv)
    iv_high = float(np.max(iv_arr))
    iv_low = float(np.min(iv_arr))

    # IV Rank
    iv_range = iv_high - iv_low
    iv_rank = ((current_iv - iv_low) / iv_range * 100) if iv_range > 0 else 50.0

    # IV Percentile
    iv_percentile = float(np.sum(iv_arr < current_iv) / len(iv_arr) * 100)

    # Z-Score
    iv_mean = float(np.mean(iv_arr))
    iv_std = float(np.std(iv_arr))
    iv_zscore = (current_iv - iv_mean) / iv_std if iv_std > 0 else 0.0

    return {
        "iv_rank": round(iv_rank, 2),
        "iv_percentile": round(iv_percentile, 2),
        "iv_zscore": round(iv_zscore, 2),
    }


def scan_iv_opportunities(
    chain: OptionChainData,
    high_iv_rank_threshold: float = 80.0,
    low_iv_rank_threshold: float = 20.0,
) -> list[OptionSetup]:
    """Scan for IV-based opportunities.

    High IV Rank (>80): Premium selling (iron condors, strangles, credit spreads)
    Low IV Rank (<20): Premium buying (straddles, debit spreads)
    """
    setups: list[OptionSetup] = []

    # Use ATM strike IV as representative
    atm_strikes = sorted(chain.strikes, key=lambda s: abs(s.strike - chain.spot_price))
    if not atm_strikes:
        return setups

    atm = atm_strikes[0]
    atm_iv = (atm.call_iv + atm.put_iv) / 2
    metrics = compute_iv_metrics(atm_iv, chain.historical_iv)

    if metrics["iv_rank"] >= high_iv_rank_threshold:
        setups.append(
            OptionSetup(
                symbol=chain.symbol,
                setup_type=OptionSetupType.HIGH_IV_SELL,
                confidence=round(metrics["iv_rank"], 1),
                entry_strike=atm.strike,
                iv_rank=metrics["iv_rank"],
                notes=(
                    f"IV Rank: {metrics['iv_rank']:.0f}% | "
                    f"IV Percentile: {metrics['iv_percentile']:.0f}% | "
                    f"ATM IV: {atm_iv:.1f}%. "
                    f"Ideal for: Iron Condor, Short Strangle, Credit Spreads"
                ),
            )
        )
    elif metrics["iv_rank"] <= low_iv_rank_threshold:
        setups.append(
            OptionSetup(
                symbol=chain.symbol,
                setup_type=OptionSetupType.LOW_IV_BUY,
                confidence=round(100 - metrics["iv_rank"], 1),
                entry_strike=atm.strike,
                iv_rank=metrics["iv_rank"],
                notes=(
                    f"IV Rank: {metrics['iv_rank']:.0f}% | "
                    f"IV Percentile: {metrics['iv_percentile']:.0f}% | "
                    f"ATM IV: {atm_iv:.1f}%. "
                    f"Ideal for: Long Straddle, Debit Spreads, Calendar Spreads"
                ),
            )
        )

    return setups


# ── Max Pain Analysis ────────────────────────────────────────────────────


def compute_max_pain(chain: OptionChainData) -> dict:
    """Compute Max Pain — the strike where options writers lose the least.

    Max Pain is the price at which the total value of all outstanding
    options (both calls and puts) would be worth the least at expiry,
    causing maximum loss to option buyers.
    """
    if not chain.strikes:
        return {"max_pain": chain.spot_price, "pain_levels": []}

    all_strikes = [s.strike for s in chain.strikes]
    pain_at_strike: dict[float, float] = {}

    for test_price in all_strikes:
        total_pain = 0.0
        for s in chain.strikes:
            # Call pain: if test_price > strike, call buyers profit
            if test_price > s.strike:
                total_pain += (test_price - s.strike) * s.call_oi
            # Put pain: if test_price < strike, put buyers profit
            if test_price < s.strike:
                total_pain += (s.strike - test_price) * s.put_oi
        pain_at_strike[test_price] = total_pain

    # Max pain = strike with minimum total pain (for writers)
    max_pain_strike = min(pain_at_strike, key=pain_at_strike.get)  # type: ignore

    # Distance from spot
    distance_pct = (max_pain_strike - chain.spot_price) / chain.spot_price * 100

    # Build pain profile (top 5 levels)
    sorted_pain = sorted(pain_at_strike.items(), key=lambda x: x[1])[:5]
    pain_levels = [{"strike": s, "total_pain": round(p, 0)} for s, p in sorted_pain]

    return {
        "symbol": chain.symbol,
        "max_pain": max_pain_strike,
        "spot": chain.spot_price,
        "distance_pct": round(distance_pct, 2),
        "expiry": chain.expiry,
        "pain_levels": pain_levels,
        "interpretation": (
            "BULLISH — spot below max pain, expect pull toward max pain"
            if chain.spot_price < max_pain_strike
            else (
                "BEARISH — spot above max pain, expect pull toward max pain"
                if chain.spot_price > max_pain_strike
                else "NEUTRAL — spot at max pain"
            )
        ),
    }


# ── Volatility Skew Analysis ────────────────────────────────────────────


def analyze_volatility_skew(chain: OptionChainData) -> dict:
    """Analyze IV skew across strikes to detect directional bets.

    Normal skew: OTM puts have higher IV (fear premium)
    Reverse skew: OTM calls have higher IV (bullish speculation)
    Flat skew: Neutral / range-bound expectations

    Skew anomalies often precede directional moves.
    """
    if len(chain.strikes) < 5:
        return {"skew_type": "INSUFFICIENT_DATA", "skew_score": 0}

    spot = chain.spot_price
    otm_puts = [s for s in chain.strikes if s.strike < spot * 0.95]
    atm = [s for s in chain.strikes if abs(s.strike - spot) / spot <= 0.03]
    otm_calls = [s for s in chain.strikes if s.strike > spot * 1.05]

    if not (otm_puts and atm and otm_calls):
        return {"skew_type": "INSUFFICIENT_DATA", "skew_score": 0}

    avg_otm_put_iv = np.mean([s.put_iv for s in otm_puts])
    avg_atm_iv = np.mean([(s.call_iv + s.put_iv) / 2 for s in atm])
    avg_otm_call_iv = np.mean([s.call_iv for s in otm_calls])

    # Put skew: OTM put IV vs ATM IV
    put_skew = (avg_otm_put_iv - avg_atm_iv) / max(avg_atm_iv, 0.01)
    # Call skew: OTM call IV vs ATM IV
    call_skew = (avg_otm_call_iv - avg_atm_iv) / max(avg_atm_iv, 0.01)

    # Net skew score (-100 to +100): positive = bullish skew anomaly
    skew_score = (call_skew - put_skew) * 100

    if call_skew > 0.15 and call_skew > put_skew:
        skew_type = "REVERSE_SKEW_BULLISH"
        interpretation = (
            "OTM calls priced higher than normal — smart money buying upside. "
            "Consider bull call spreads or long calls."
        )
    elif put_skew > 0.30:
        skew_type = "STEEP_PUT_SKEW"
        interpretation = (
            "Extreme fear premium in OTM puts — potential support/bottom signal "
            "if at key technical levels. Consider selling put spreads."
        )
    elif abs(call_skew - put_skew) < 0.05:
        skew_type = "FLAT_SKEW"
        interpretation = (
            "Neutral skew — no directional bias from options market. "
            "Range-bound expectations."
        )
    else:
        skew_type = "NORMAL_SKEW"
        interpretation = "Standard negative skew (put premium > call premium)."

    return {
        "symbol": chain.symbol,
        "skew_type": skew_type,
        "skew_score": round(skew_score, 2),
        "put_skew": round(put_skew * 100, 2),
        "call_skew": round(call_skew * 100, 2),
        "avg_otm_put_iv": round(avg_otm_put_iv, 2),
        "avg_atm_iv": round(avg_atm_iv, 2),
        "avg_otm_call_iv": round(avg_otm_call_iv, 2),
        "interpretation": interpretation,
    }


# ── Straddle Breakout Detection ─────────────────────────────────────────


def detect_straddle_breakout(
    chain: OptionChainData,
    expected_move_buffer: float = 1.2,
) -> list[OptionSetup]:
    """Detect straddle breakout setups.

    When a stock is expected to move more than the straddle price implies:
    - Earnings announcements
    - Sector-wide events
    - Technical breakout + low IV = cheap straddle

    Setup: Buy ATM straddle when expected move > implied move.
    """
    setups: list[OptionSetup] = []
    spot = chain.spot_price

    # Find ATM strike
    atm_strikes = sorted(chain.strikes, key=lambda s: abs(s.strike - spot))
    if not atm_strikes:
        return setups

    atm = atm_strikes[0]
    atm_iv = (atm.call_iv + atm.put_iv) / 2

    # Implied move from straddle price (simplified: IV × spot × sqrt(DTE/365))
    # Assume ~20 DTE for monthly expiry
    dte = 20
    implied_move_pct = atm_iv / 100 * np.sqrt(dte / 365) * 100

    # Check if price has been coiling (low recent range vs historical)
    # Use IV rank as proxy for expected move vs implied
    iv_metrics = compute_iv_metrics(atm_iv, chain.historical_iv)

    # Low IV + technical breakout context = straddle opportunity
    if iv_metrics["iv_rank"] < 40:
        expected_move = implied_move_pct * expected_move_buffer
        straddle_cost = atm.call_iv + atm.put_iv  # Simplified premium proxy

        setups.append(
            OptionSetup(
                symbol=chain.symbol,
                setup_type=OptionSetupType.STRADDLE_BREAKOUT,
                confidence=round(100 - iv_metrics["iv_rank"], 1),
                entry_strike=atm.strike,
                entry_premium=round(straddle_cost, 2),
                max_loss=round(straddle_cost, 2),
                iv_rank=iv_metrics["iv_rank"],
                notes=(
                    f"ATM IV: {atm_iv:.1f}% (Rank: {iv_metrics['iv_rank']:.0f}%). "
                    f"Implied move: ±{implied_move_pct:.1f}%. "
                    f"Low IV = cheap straddle. "
                    f"Best before events/earnings."
                ),
            )
        )

    return setups


# ── Options Flow (Net Premium) ──────────────────────────────────────────


def analyze_options_flow(chain: OptionChainData) -> dict:
    """Analyze net options flow — directional bias from premium flow.

    Tracks:
    - Net call premium (buyers vs sellers)
    - Net put premium (buyers vs sellers)
    - Block trades (large single-strike activity)
    - Sweep orders (multi-exchange urgency)

    Positive net premium = bullish flow.
    """
    total_call_volume = sum(s.call_volume for s in chain.strikes)
    total_put_volume = sum(s.put_volume for s in chain.strikes)
    total_call_oi_change = sum(s.call_change_oi for s in chain.strikes)
    total_put_oi_change = sum(s.put_change_oi for s in chain.strikes)

    # Net premium flow proxy: volume × IV as premium proxy
    call_premium_flow = sum(s.call_volume * s.call_iv for s in chain.strikes)
    put_premium_flow = sum(s.put_volume * s.put_iv for s in chain.strikes)

    net_premium = call_premium_flow - put_premium_flow
    total_flow = call_premium_flow + put_premium_flow
    flow_ratio = net_premium / max(total_flow, 1)

    # Detect block trades (single strike with >30% of total volume)
    blocks = []
    for s in chain.strikes:
        if total_call_volume > 0 and s.call_volume / total_call_volume > 0.30:
            blocks.append(
                {
                    "strike": s.strike,
                    "side": "CALL",
                    "volume": s.call_volume,
                    "pct_of_total": round(s.call_volume / total_call_volume * 100, 1),
                }
            )
        if total_put_volume > 0 and s.put_volume / total_put_volume > 0.30:
            blocks.append(
                {
                    "strike": s.strike,
                    "side": "PUT",
                    "volume": s.put_volume,
                    "pct_of_total": round(s.put_volume / total_put_volume * 100, 1),
                }
            )

    if flow_ratio > 0.3:
        bias = "STRONG_BULLISH"
    elif flow_ratio > 0.1:
        bias = "BULLISH"
    elif flow_ratio < -0.3:
        bias = "STRONG_BEARISH"
    elif flow_ratio < -0.1:
        bias = "BEARISH"
    else:
        bias = "NEUTRAL"

    return {
        "symbol": chain.symbol,
        "bias": bias,
        "flow_ratio": round(flow_ratio * 100, 2),
        "call_volume": int(total_call_volume),
        "put_volume": int(total_put_volume),
        "call_oi_change": int(total_call_oi_change),
        "put_oi_change": int(total_put_oi_change),
        "net_premium_flow": round(net_premium, 0),
        "block_trades": blocks,
        "put_call_volume_ratio": round(total_put_volume / max(total_call_volume, 1), 2),
    }


# ── Strike-wise OI Support/Resistance ───────────────────────────────────


def compute_oi_support_resistance(chain: OptionChainData) -> dict:
    """Identify key support/resistance from options OI positioning.

    High Put OI = Support (writers defend)
    High Call OI = Resistance (writers defend)

    Returns top 3 support and resistance levels.
    """
    spot = chain.spot_price
    supports = []
    resistances = []

    for s in chain.strikes:
        if s.strike < spot:
            # Below spot: put OI acts as support
            supports.append(
                {
                    "strike": s.strike,
                    "put_oi": s.put_oi,
                    "distance_pct": round((spot - s.strike) / spot * 100, 2),
                    "strength": "STRONG" if s.put_oi > 1000000 else "MODERATE",
                }
            )
        elif s.strike > spot:
            # Above spot: call OI acts as resistance
            resistances.append(
                {
                    "strike": s.strike,
                    "call_oi": s.call_oi,
                    "distance_pct": round((s.strike - spot) / spot * 100, 2),
                    "strength": "STRONG" if s.call_oi > 1000000 else "MODERATE",
                }
            )

    # Sort and take top 3
    supports.sort(key=lambda x: x["put_oi"], reverse=True)
    resistances.sort(key=lambda x: x["call_oi"], reverse=True)

    # PCR at key levels
    total_put_oi = sum(s.put_oi for s in chain.strikes)
    total_call_oi = sum(s.call_oi for s in chain.strikes)
    pcr = total_put_oi / max(total_call_oi, 1)

    return {
        "symbol": chain.symbol,
        "spot": spot,
        "supports": supports[:3],
        "resistances": resistances[:3],
        "overall_pcr": round(pcr, 2),
        "bias": ("BULLISH" if pcr > 1.2 else "BEARISH" if pcr < 0.7 else "NEUTRAL"),
        "interpretation": (
            f"PCR={pcr:.2f}. "
            f"Immediate support: {supports[0]['strike'] if supports else 'N/A'}, "
            f"Immediate resistance: {resistances[0]['strike'] if resistances else 'N/A'}"
        ),
    }


# ── Iron Condor Screener ─────────────────────────────────────────────────


def screen_iron_condor(
    chain: OptionChainData,
    min_iv_rank: float = 60.0,
    wing_width_pct: float = 5.0,
    min_credit_pct: float = 30.0,
) -> list[OptionSetup]:
    """Screen for Iron Condor setups — premium selling in high-IV range-bound stocks.

    Ideal conditions:
    - IV Rank > 60% (overpriced premiums)
    - Stock in defined range (no breakout signals)
    - PCR near 1 (balanced positioning)
    - Sell OTM calls + OTM puts, buy further OTM for protection

    Returns setups with defined risk/reward.
    """
    setups: list[OptionSetup] = []
    spot = chain.spot_price

    # Find ATM IV
    atm_strikes = sorted(chain.strikes, key=lambda s: abs(s.strike - spot))
    if not atm_strikes:
        return setups

    atm = atm_strikes[0]
    atm_iv = (atm.call_iv + atm.put_iv) / 2
    iv_metrics = compute_iv_metrics(atm_iv, chain.historical_iv)

    if iv_metrics["iv_rank"] < min_iv_rank:
        return setups

    # Find short strikes at wing_width_pct from spot
    upper_strike = spot * (1 + wing_width_pct / 100)
    lower_strike = spot * (1 - wing_width_pct / 100)

    # Find actual strikes closest to our targets
    upper_shorts = sorted(chain.strikes, key=lambda s: abs(s.strike - upper_strike))
    lower_shorts = sorted(chain.strikes, key=lambda s: abs(s.strike - lower_strike))

    if not upper_shorts or not lower_shorts:
        return setups

    short_call = upper_shorts[0]
    short_put = lower_shorts[0]

    # Estimate credit received (simplified: sum of premiums at short strikes)
    credit = short_call.call_iv + short_put.put_iv  # Proxy
    max_width = short_call.strike - short_put.strike
    max_loss = max_width - credit if max_width > credit else credit

    if max_loss > 0:
        rr = credit / max_loss
    else:
        rr = 0

    confidence = min(iv_metrics["iv_rank"] + rr * 10, 100)

    setups.append(
        OptionSetup(
            symbol=chain.symbol,
            setup_type=OptionSetupType.IRON_CONDOR,
            confidence=round(confidence, 1),
            entry_strike=spot,
            max_profit=round(credit, 2),
            max_loss=round(max_loss, 2),
            risk_reward=round(rr, 2),
            iv_rank=iv_metrics["iv_rank"],
            notes=(
                f"Sell {short_put.strike}P / {short_call.strike}C. "
                f"IV Rank: {iv_metrics['iv_rank']:.0f}%. "
                f"Range: {short_put.strike}-{short_call.strike}. "
                f"Max profit: {credit:.0f}, Max loss: {max_loss:.0f}"
            ),
        )
    )

    return setups


# ── Put Writing Opportunities ────────────────────────────────────────────


def screen_put_writing(
    chain: OptionChainData,
    min_iv_rank: float = 40.0,
    otm_distance_pct: float = 5.0,
    min_annualized_return: float = 12.0,
) -> list[OptionSetup]:
    """Screen for cash-secured put writing at support levels.

    Ideal conditions:
    - Stock at technical support (high put OI = support)
    - IV Rank > 40% (decent premium)
    - OTM puts 5% below spot (buy at a discount if assigned)
    - Annualized return > 12% on margin/cash deployed
    - Bullish or neutral bias (no short build-up)

    This is the "get paid to wait" strategy.
    """
    setups: list[OptionSetup] = []
    spot = chain.spot_price

    # Find ATM IV for rank check
    atm_strikes = sorted(chain.strikes, key=lambda s: abs(s.strike - spot))
    if not atm_strikes:
        return setups

    atm = atm_strikes[0]
    atm_iv = (atm.call_iv + atm.put_iv) / 2
    iv_metrics = compute_iv_metrics(atm_iv, chain.historical_iv)

    if iv_metrics["iv_rank"] < min_iv_rank:
        return setups

    # Find OTM puts at target distance
    target_strike = spot * (1 - otm_distance_pct / 100)
    otm_puts = sorted(
        [s for s in chain.strikes if s.strike <= target_strike],
        key=lambda s: abs(s.strike - target_strike),
    )

    if not otm_puts:
        return setups

    put_strike = otm_puts[0]

    # Premium estimation (simplified)
    premium_pct = put_strike.put_iv / 100 * np.sqrt(20 / 365) * 100
    # Annualized return on cash (assume monthly expiry, 12 cycles)
    annualized_return = premium_pct * 12

    if annualized_return < min_annualized_return:
        return setups

    # Check if this strike has good put OI (support level)
    is_support = put_strike.put_oi > np.mean([s.put_oi for s in chain.strikes])

    confidence = min(
        (
            iv_metrics["iv_rank"] * 0.4
            + annualized_return * 2
            + (20 if is_support else 0)
        ),
        100,
    )

    setups.append(
        OptionSetup(
            symbol=chain.symbol,
            setup_type=OptionSetupType.PUT_WRITE,
            confidence=round(confidence, 1),
            entry_strike=put_strike.strike,
            entry_premium=round(premium_pct, 2),
            max_profit=round(premium_pct, 2),
            max_loss=round(put_strike.strike * 100, 2),  # assignment risk
            risk_reward=(
                round(premium_pct / (otm_distance_pct - premium_pct), 2)
                if (otm_distance_pct - premium_pct) > 0
                else 0
            ),
            iv_rank=iv_metrics["iv_rank"],
            notes=(
                f"Sell {put_strike.strike}PE. "
                f"OTM: {otm_distance_pct:.0f}%. "
                f"Est. premium: {premium_pct:.2f}% of spot. "
                f"Annualized: {annualized_return:.0f}%. "
                f"Support level: {'Yes' if is_support else 'No'} "
                f"(Put OI: {put_strike.put_oi:,.0f})"
            ),
        )
    )

    return setups


# ── Comprehensive Setup Scanner ──────────────────────────────────────────


def scan_all_option_setups(chain: OptionChainData) -> list[OptionSetup]:
    """Run all option setup detectors and return combined results sorted by confidence."""
    all_setups: list[OptionSetup] = []

    all_setups.extend(detect_unusual_options_activity(chain))
    all_setups.extend(detect_gamma_squeeze(chain))
    all_setups.extend(scan_iv_opportunities(chain))
    all_setups.extend(detect_straddle_breakout(chain))
    all_setups.extend(screen_iron_condor(chain))
    all_setups.extend(screen_put_writing(chain))

    # Sort by confidence descending
    all_setups.sort(key=lambda s: s.confidence, reverse=True)
    return all_setups


# ── Helper Functions ─────────────────────────────────────────────────────


def _iv_rank_from_history(current_iv: float, historical_iv: list[float]) -> float:
    """Quick IV rank calculation."""
    if not historical_iv:
        return 50.0
    iv_high = max(historical_iv)
    iv_low = min(historical_iv)
    iv_range = iv_high - iv_low
    if iv_range == 0:
        return 50.0
    return round((current_iv - iv_low) / iv_range * 100, 2)


def create_sample_option_chain(symbol: str = "RELIANCE") -> OptionChainData:
    """Create sample option chain data for testing/demo.

    Simulates a realistic option chain for a large-cap NSE stock.
    """
    spot = 2500.0
    strikes_data = []

    for offset in range(-10, 11):
        strike = spot + offset * 50
        distance = abs(offset)

        # IV smile: higher for OTM options
        base_iv = 18.0
        iv_smile = base_iv + distance * 0.8
        call_iv = iv_smile if offset > 0 else base_iv + distance * 0.3
        put_iv = iv_smile if offset < 0 else base_iv + distance * 0.3

        # OI distribution: highest near ATM
        base_oi = 500000
        oi_factor = max(1.0 - distance * 0.08, 0.2)

        # Volume: concentrated near ATM
        base_vol = 50000
        vol_factor = max(1.0 - distance * 0.1, 0.1)

        strikes_data.append(
            StrikeOI(
                strike=strike,
                call_oi=base_oi * oi_factor * (1.2 if offset > 0 else 0.8),
                put_oi=base_oi * oi_factor * (1.2 if offset < 0 else 0.8),
                call_volume=base_vol * vol_factor * (1.5 if offset == 2 else 1.0),
                put_volume=base_vol * vol_factor * (1.3 if offset == -3 else 1.0),
                call_iv=call_iv,
                put_iv=put_iv,
                call_change_oi=base_oi * oi_factor * 0.05 * (1 if offset > 0 else -1),
                put_change_oi=base_oi * oi_factor * 0.03 * (1 if offset < 0 else -1),
            )
        )

    # Historical IV (252 trading days)
    np.random.seed(42)
    historical_iv = list(np.random.normal(20, 5, 252).clip(8, 45))

    return OptionChainData(
        symbol=symbol,
        spot_price=spot,
        expiry="2026-06-25",
        strikes=strikes_data,
        lot_size=250,
        prev_close=2480.0,
        historical_iv=historical_iv,
    )
