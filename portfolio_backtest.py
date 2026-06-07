"""Portfolio-Level Backtest Engine.

Enforces portfolio constraints: max positions, allocation rules,
cooldown periods, no overlapping trades, equity curve tracking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import (
    ATR_STOP_MULTIPLIER,
    ATR_TARGET_MULTIPLIER,
    BACKTEST_DIR,
    COOLDOWN_DAYS,
    FEATURES_DIR,
    MAX_HOLD_DAYS,
    MAX_POSITIONS,
    PORTFOLIO_ALLOCATION,
    RISK_PER_TRADE,
)
from backtest import Trade, compute_metrics
from strategies import (
    PullbackStrategy,
    RSLeaderStrategy,
    VCPStrategy,
)
from utils.helpers import ensure_dirs, load_symbol_list
from utils.logger import get_logger

logger = get_logger("portfolio_backtest")

STRATEGY_MAP = {
    "RS_LEADER": RSLeaderStrategy(),
    "PULLBACK": PullbackStrategy(),
    "VCP": VCPStrategy(),
}


@dataclass
class PortfolioState:
    """Tracks live portfolio state during simulation."""

    open_positions: list[Trade] = field(default_factory=list)
    closed_trades: list[Trade] = field(default_factory=list)
    cooldowns: dict[str, int] = field(
        default_factory=dict
    )  # symbol → remaining cooldown days
    equity_curve: list[float] = field(default_factory=list)
    daily_returns: list[float] = field(default_factory=list)
    strategy_counts: dict[str, int] = field(default_factory=dict)


def _count_strategy_positions(positions: list[Trade], strategy: str) -> int:
    """Count open positions for a given strategy."""
    return sum(1 for p in positions if p.strategy == strategy)


def run_portfolio_backtest(
    symbols: list[str] | None = None,
    features_dir: Path = FEATURES_DIR,
    output_dir: Path = BACKTEST_DIR,
    max_positions: int = MAX_POSITIONS,
    allocation: dict[str, int] | None = None,
    cooldown_days: int = COOLDOWN_DAYS,
    max_hold: int = MAX_HOLD_DAYS,
) -> dict:
    """Run a portfolio-level backtest with allocation and cooldown rules.

    Portfolio Rules:
    - Maximum 5 positions
    - Allocation: 2 RS Leaders, 1 Pullback, 1 VCP, 1 OI Leader
    - Cooldown: 15 trading days after closing a position in a symbol
    - No overlapping trades on the same symbol

    Returns a dict with trades, metrics, equity curve, monthly/yearly returns.
    """
    ensure_dirs(output_dir)
    if symbols is None:
        symbols = load_symbol_list()
    if allocation is None:
        allocation = PORTFOLIO_ALLOCATION

    # Load all feature data
    all_data: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        path = features_dir / f"{sym}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            if len(df) >= 200:
                all_data[sym] = df

    if not all_data:
        logger.warning("No feature data available for portfolio backtest")
        return {}

    # Find common date range
    all_dates: set = set()
    for df in all_data.values():
        all_dates.update(df.index.tolist())
    sorted_dates = sorted(all_dates)

    state = PortfolioState()
    cumulative_pnl = 0.0

    for date_idx, current_date in enumerate(sorted_dates[200:], start=200):
        daily_pnl = 0.0

        # ── Check exits on open positions ────────────────────────────
        closed_today: list[Trade] = []
        remaining: list[Trade] = []

        for trade in state.open_positions:
            sym_df = all_data.get(trade.symbol)
            if sym_df is None or current_date not in sym_df.index:
                remaining.append(trade)
                continue

            row = sym_df.loc[current_date]
            trade.hold_days += 1

            if row["Low"] <= trade.stop_loss:
                trade.exit_date = str(current_date)
                trade.exit_price = trade.stop_loss
                trade.exit_reason = "STOP_LOSS"
                trade.pnl = trade.exit_price - trade.entry_price
                trade.pnl_pct = trade.pnl / trade.entry_price
                closed_today.append(trade)
            elif row["High"] >= trade.target:
                trade.exit_date = str(current_date)
                trade.exit_price = trade.target
                trade.exit_reason = "TARGET"
                trade.pnl = trade.exit_price - trade.entry_price
                trade.pnl_pct = trade.pnl / trade.entry_price
                closed_today.append(trade)
            elif trade.hold_days >= max_hold:
                trade.exit_date = str(current_date)
                trade.exit_price = row["Close"]
                trade.exit_reason = "TIME_EXIT"
                trade.pnl = trade.exit_price - trade.entry_price
                trade.pnl_pct = trade.pnl / trade.entry_price
                closed_today.append(trade)
            else:
                remaining.append(trade)

        state.open_positions = remaining
        for trade in closed_today:
            state.closed_trades.append(trade)
            state.cooldowns[trade.symbol] = cooldown_days
            daily_pnl += trade.pnl

        # ── Decrement cooldowns ──────────────────────────────────────
        expired = [s for s, d in state.cooldowns.items() if d <= 0]
        for s in expired:
            del state.cooldowns[s]
        for s in list(state.cooldowns.keys()):
            state.cooldowns[s] -= 1

        # ── Check for new entries ────────────────────────────────────
        if len(state.open_positions) < max_positions:
            open_symbols = {t.symbol for t in state.open_positions}

            for strat_name, max_count in allocation.items():
                if strat_name not in STRATEGY_MAP:
                    continue
                strat = STRATEGY_MAP[strat_name]
                current_count = _count_strategy_positions(
                    state.open_positions, strat_name
                )

                if current_count >= max_count:
                    continue
                if len(state.open_positions) >= max_positions:
                    break

                for sym in symbols:
                    if sym in open_symbols or sym in state.cooldowns:
                        continue
                    if len(state.open_positions) >= max_positions:
                        break

                    sym_df = all_data.get(sym)
                    if sym_df is None or current_date not in sym_df.index:
                        continue

                    loc = sym_df.index.get_loc(current_date)
                    if loc < 200:
                        continue

                    window = sym_df.iloc[: loc + 1]
                    sig = strat.scan(window, sym)

                    if sig is not None and sig.signal in ("STRONG BUY", "BUY"):
                        row = sym_df.iloc[loc]
                        atr = row.get("ATR14", row["Close"] * 0.02)
                        entry = row["Close"]
                        stop = entry - ATR_STOP_MULTIPLIER * atr
                        target = entry + ATR_TARGET_MULTIPLIER * atr

                        trade = Trade(
                            symbol=sym,
                            strategy=strat_name,
                            entry_date=str(current_date),
                            entry_price=round(entry, 2),
                            stop_loss=round(stop, 2),
                            target=round(target, 2),
                        )
                        state.open_positions.append(trade)
                        open_symbols.add(sym)

        # ── Track equity ─────────────────────────────────────────────
        cumulative_pnl += daily_pnl
        state.equity_curve.append(cumulative_pnl)
        state.daily_returns.append(daily_pnl)

    # ── Close remaining positions at last available price ────────────
    for trade in state.open_positions:
        sym_df = all_data.get(trade.symbol)
        if sym_df is not None and len(sym_df) > 0:
            trade.exit_date = str(sym_df.index[-1])
            trade.exit_price = sym_df.iloc[-1]["Close"]
            trade.exit_reason = "END_OF_DATA"
            trade.pnl = trade.exit_price - trade.entry_price
            trade.pnl_pct = trade.pnl / trade.entry_price
            state.closed_trades.append(trade)

    # ── Compute metrics ──────────────────────────────────────────────
    metrics = compute_metrics(state.closed_trades, "PORTFOLIO")

    # ── Export ────────────────────────────────────────────────────────
    if state.closed_trades:
        trade_dicts = [
            {
                "symbol": t.symbol,
                "strategy": t.strategy,
                "entry_date": t.entry_date,
                "entry_price": t.entry_price,
                "stop_loss": t.stop_loss,
                "target": t.target,
                "exit_date": t.exit_date,
                "exit_price": t.exit_price,
                "exit_reason": t.exit_reason,
                "pnl": round(t.pnl, 2),
                "pnl_pct": round(t.pnl_pct, 4),
                "hold_days": t.hold_days,
            }
            for t in state.closed_trades
        ]
        journal = pd.DataFrame(trade_dicts)
        journal.to_csv(output_dir / "portfolio_trades.csv", index=False)

    equity_df = pd.DataFrame(
        {"equity": state.equity_curve, "daily_return": state.daily_returns}
    )
    equity_df.to_csv(output_dir / "portfolio_equity.csv", index=False)

    logger.info(
        "Portfolio backtest complete: %d trades, PnL=%.2f",
        metrics.total_trades,
        metrics.total_pnl,
    )

    return {
        "metrics": metrics,
        "trades": state.closed_trades,
        "equity_curve": state.equity_curve,
    }


# ── CLI ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = run_portfolio_backtest()
    if result and "metrics" in result:
        m = result["metrics"]
        print(f"\nPortfolio Backtest: {m.total_trades} trades, PnL={m.total_pnl:.2f}")
