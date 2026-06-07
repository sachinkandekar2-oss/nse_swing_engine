"""Single-Strategy Backtest Engine.

Simulates entry signals, ATR-based stops/targets, time-based exits,
and tracks trade-level metrics.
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
    FEATURES_DIR,
    MAX_HOLD_DAYS,
)
from strategies.base import BaseStrategy, StrategySignal
from utils.helpers import ensure_dirs
from utils.logger import get_logger

logger = get_logger("backtest")


@dataclass
class Trade:
    """Record of a single backtest trade."""

    symbol: str
    strategy: str
    entry_date: str
    entry_price: float
    stop_loss: float
    target: float
    exit_date: str = ""
    exit_price: float = 0.0
    exit_reason: str = ""
    pnl: float = 0.0
    pnl_pct: float = 0.0
    hold_days: int = 0
    r_multiple: float = 0.0


@dataclass
class BacktestResult:
    """Aggregate backtest results."""

    strategy: str
    trades: list[Trade] = field(default_factory=list)
    total_trades: int = 0
    winners: int = 0
    losers: int = 0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0
    total_pnl: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    cagr: float = 0.0
    sqn: float = 0.0
    kelly_pct: float = 0.0
    risk_of_ruin: float = 0.0
    mar_ratio: float = 0.0
    ulcer_index: float = 0.0


def backtest_strategy(
    strategy: BaseStrategy,
    symbol: str,
    features_dir: Path = FEATURES_DIR,
    stop_mult: float = ATR_STOP_MULTIPLIER,
    target_mult: float = ATR_TARGET_MULTIPLIER,
    max_hold: int = MAX_HOLD_DAYS,
) -> list[Trade]:
    """Run a backtest for a single strategy on a single symbol.

    Iterates through the feature DataFrame day-by-day, enters on signals,
    and exits on stop, target, or time exit.
    """
    path = features_dir / f"{symbol}.parquet"
    if not path.exists():
        return []

    df = pd.read_parquet(path)
    if len(df) < 200:
        return []

    trades: list[Trade] = []
    in_trade = False
    trade: Trade | None = None

    for i in range(200, len(df) - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]

        if in_trade and trade is not None:
            # Check exits
            trade.hold_days += 1
            high_today = next_row["High"]
            low_today = next_row["Low"]
            close_today = next_row["Close"]

            if low_today <= trade.stop_loss:
                trade.exit_date = str(next_row.name)
                trade.exit_price = trade.stop_loss
                trade.exit_reason = "STOP_LOSS"
                trade.pnl = trade.exit_price - trade.entry_price
                trade.pnl_pct = trade.pnl / trade.entry_price
                trade.r_multiple = (
                    trade.pnl / (trade.entry_price - trade.stop_loss)
                    if trade.entry_price != trade.stop_loss
                    else 0
                )
                trades.append(trade)
                in_trade = False
                trade = None
            elif high_today >= trade.target:
                trade.exit_date = str(next_row.name)
                trade.exit_price = trade.target
                trade.exit_reason = "TARGET"
                trade.pnl = trade.exit_price - trade.entry_price
                trade.pnl_pct = trade.pnl / trade.entry_price
                trade.r_multiple = (
                    trade.pnl / (trade.entry_price - trade.stop_loss)
                    if trade.entry_price != trade.stop_loss
                    else 0
                )
                trades.append(trade)
                in_trade = False
                trade = None
            elif trade.hold_days >= max_hold:
                trade.exit_date = str(next_row.name)
                trade.exit_price = close_today
                trade.exit_reason = "TIME_EXIT"
                trade.pnl = trade.exit_price - trade.entry_price
                trade.pnl_pct = trade.pnl / trade.entry_price
                trade.r_multiple = (
                    trade.pnl / (trade.entry_price - trade.stop_loss)
                    if trade.entry_price != trade.stop_loss
                    else 0
                )
                trades.append(trade)
                in_trade = False
                trade = None
        elif not in_trade:
            # Check for entry signal
            window = df.iloc[: i + 1]
            sig = strategy.scan(window, symbol)
            if sig is not None and sig.signal in ("STRONG BUY", "BUY"):
                atr = row.get("ATR14", row["Close"] * 0.02)
                entry_price = next_row["Open"]
                stop_loss = entry_price - stop_mult * atr
                target = entry_price + target_mult * atr

                trade = Trade(
                    symbol=symbol,
                    strategy=strategy.name,
                    entry_date=str(next_row.name),
                    entry_price=round(entry_price, 2),
                    stop_loss=round(stop_loss, 2),
                    target=round(target, 2),
                )
                in_trade = True

    return trades


def compute_metrics(trades: list[Trade], strategy_name: str) -> BacktestResult:
    """Compute performance metrics from a list of trades."""
    result = BacktestResult(strategy=strategy_name)

    if not trades:
        return result

    result.trades = trades
    result.total_trades = len(trades)

    pnls = [t.pnl for t in trades]
    pnl_pcts = [t.pnl_pct for t in trades]

    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p <= 0]

    result.winners = len(winners)
    result.losers = len(losers)
    result.win_rate = result.winners / result.total_trades if result.total_trades else 0
    result.avg_win = np.mean(winners) if winners else 0
    result.avg_loss = np.mean(losers) if losers else 0
    result.total_pnl = sum(pnls)

    gross_profit = sum(winners) if winners else 0
    gross_loss = abs(sum(losers)) if losers else 1e-10
    result.profit_factor = gross_profit / gross_loss

    result.expectancy = np.mean(pnls) if pnls else 0

    # Equity curve for drawdown
    equity = np.cumsum(pnl_pcts)
    running_max = np.maximum.accumulate(equity)
    drawdowns = equity - running_max
    result.max_drawdown = float(np.min(drawdowns)) if len(drawdowns) > 0 else 0

    # Sharpe & Sortino (annualised assuming ~250 trades/year proxy)
    if len(pnl_pcts) > 1:
        std = np.std(pnl_pcts)
        result.sharpe_ratio = (
            float(np.mean(pnl_pcts) / std * np.sqrt(252)) if std > 0 else 0
        )
        downside = np.std([p for p in pnl_pcts if p < 0]) if losers else 1e-10
        result.sortino_ratio = float(np.mean(pnl_pcts) / downside * np.sqrt(252))

    # SQN
    if len(pnl_pcts) > 1:
        result.sqn = (
            float(np.mean(pnl_pcts) / np.std(pnl_pcts) * np.sqrt(len(pnl_pcts)))
            if np.std(pnl_pcts) > 0
            else 0
        )

    # Kelly %
    if result.avg_loss != 0:
        win_loss_ratio = (
            abs(result.avg_win / result.avg_loss) if result.avg_loss != 0 else 0
        )
        result.kelly_pct = (
            result.win_rate - (1 - result.win_rate) / win_loss_ratio
            if win_loss_ratio > 0
            else 0
        )

    # MAR Ratio
    if result.max_drawdown != 0:
        result.mar_ratio = result.total_pnl / abs(result.max_drawdown)

    # Ulcer Index
    if len(drawdowns) > 0:
        result.ulcer_index = float(np.sqrt(np.mean(drawdowns**2)))

    # Risk of Ruin (simplified)
    if result.win_rate > 0 and result.win_rate < 1:
        q = 1 - result.win_rate
        result.risk_of_ruin = (q / result.win_rate) ** 10  # simplified

    return result


def run_backtest(
    strategy: BaseStrategy,
    symbols: list[str],
    features_dir: Path = FEATURES_DIR,
    output_dir: Path = BACKTEST_DIR,
) -> BacktestResult:
    """Run backtest across multiple symbols for a strategy."""
    ensure_dirs(output_dir)

    all_trades: list[Trade] = []
    for symbol in symbols:
        trades = backtest_strategy(strategy, symbol, features_dir)
        all_trades.extend(trades)
        if trades:
            logger.info("%s: %d trades on %s", strategy.name, len(trades), symbol)

    result = compute_metrics(all_trades, strategy.name)

    # Export trade journal
    if all_trades:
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
                "r_multiple": round(t.r_multiple, 2),
            }
            for t in all_trades
        ]
        journal = pd.DataFrame(trade_dicts)
        journal_path = output_dir / f"{strategy.name}_trades.csv"
        journal.to_csv(journal_path, index=False)
        logger.info("Trade journal saved to %s", journal_path)

    _print_metrics(result)
    return result


def _print_metrics(r: BacktestResult) -> None:
    """Print backtest metrics to console."""
    print(f"\n{'=' * 60}")
    print(f"  BACKTEST RESULTS - {r.strategy}")
    print(f"{'=' * 60}")
    print(f"  Total Trades:   {r.total_trades}")
    print(f"  Win Rate:       {r.win_rate:.1%}")
    print(f"  Profit Factor:  {r.profit_factor:.2f}")
    print(f"  Expectancy:     {r.expectancy:.2f}")
    print(f"  Sharpe Ratio:   {r.sharpe_ratio:.2f}")
    print(f"  Sortino Ratio:  {r.sortino_ratio:.2f}")
    print(f"  Max Drawdown:   {r.max_drawdown:.2%}")
    print(f"  SQN:            {r.sqn:.2f}")
    print(f"  Kelly %:        {r.kelly_pct:.2%}")
    print(f"  MAR Ratio:      {r.mar_ratio:.2f}")
    print(f"  Ulcer Index:    {r.ulcer_index:.4f}")
    print(f"  Risk of Ruin:   {r.risk_of_ruin:.4f}")
    print(f"  Total PnL:      {r.total_pnl:.2f}")
    print(f"{'=' * 60}\n")


# ── CLI ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from strategies import PullbackStrategy, RSLeaderStrategy, VCPStrategy
    from utils.helpers import load_symbol_list

    symbols = load_symbol_list()
    for strat in [PullbackStrategy(), RSLeaderStrategy(), VCPStrategy()]:
        run_backtest(strat, symbols)
