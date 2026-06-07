"""Market Scanner — scans all Nifty 500 stocks across all strategies.

Generates scored and ranked opportunities with CSV / Excel / Console output.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd

from config.settings import FEATURES_DIR, REPORT_DIR
from strategies import (
    PullbackStrategy,
    RSLeaderStrategy,
    VCPStrategy,
    OILeaderStrategy,
    InstitutionalBreakoutStrategy,
    StrategySignal,
)
from utils.helpers import ensure_dirs, load_symbol_list
from utils.logger import get_logger

logger = get_logger("scanner")

# Strategies that don't need OI data
_PRICE_STRATEGIES = [
    PullbackStrategy(),
    RSLeaderStrategy(),
    VCPStrategy(),
]

# Strategies that need OI data
_OI_STRATEGIES = [
    OILeaderStrategy(),
    InstitutionalBreakoutStrategy(),
]


def scan_symbol(
    symbol: str,
    features_dir: Path = FEATURES_DIR,
    oi_data: dict | None = None,
) -> list[StrategySignal]:
    """Scan a single symbol across all strategies.

    Returns a list of StrategySignal objects (one per triggered strategy).
    """
    path = features_dir / f"{symbol}.parquet"
    if not path.exists():
        return []

    try:
        df = pd.read_parquet(path)
    except Exception as exc:
        logger.error("Failed to read features for %s: %s", symbol, exc)
        return []

    signals: list[StrategySignal] = []

    for strat in _PRICE_STRATEGIES:
        sig = strat.scan(df, symbol)
        if sig is not None:
            signals.append(sig)

    for strat in _OI_STRATEGIES:
        sig = strat.scan(df, symbol, oi_data=oi_data)
        if sig is not None:
            signals.append(sig)

    return signals


def scan_market(
    symbols: list[str] | None = None,
    features_dir: Path = FEATURES_DIR,
    oi_map: dict[str, dict] | None = None,
) -> pd.DataFrame:
    """Scan all symbols and return a ranked DataFrame of opportunities.

    Parameters
    ----------
    symbols : list of symbols to scan (defaults to nifty500.csv)
    features_dir : directory containing feature parquet files
    oi_map : optional dict mapping symbol → OI data dict
    """
    if symbols is None:
        symbols = load_symbol_list()

    all_signals: list[dict] = []
    total = len(symbols)

    for idx, symbol in enumerate(symbols, 1):
        oi_data = (oi_map or {}).get(symbol)
        sigs = scan_symbol(symbol, features_dir, oi_data=oi_data)
        for sig in sigs:
            all_signals.append(asdict(sig))

        if idx % 50 == 0:
            logger.info(
                "[%d/%d] Scanned — %d signals so far", idx, total, len(all_signals)
            )

    if not all_signals:
        logger.info("No signals found across %d symbols", total)
        return pd.DataFrame()

    result = pd.DataFrame(all_signals)
    result.sort_values("final_score", ascending=False, inplace=True)
    result.reset_index(drop=True, inplace=True)

    logger.info("Scan complete: %d signals from %d symbols", len(result), total)
    return result


def export_scan_results(
    results: pd.DataFrame,
    output_dir: Path = REPORT_DIR,
    prefix: str = "scan",
) -> dict[str, Path]:
    """Export scan results to CSV and Excel.

    Returns dict mapping format → output path.
    """
    ensure_dirs(output_dir)
    paths: dict[str, Path] = {}

    if results.empty:
        logger.warning("No results to export")
        return paths

    csv_path = output_dir / f"{prefix}_results.csv"
    results.to_csv(csv_path, index=False)
    paths["csv"] = csv_path

    xlsx_path = output_dir / f"{prefix}_results.xlsx"
    results.to_excel(xlsx_path, index=False, engine="openpyxl")
    paths["xlsx"] = xlsx_path

    logger.info("Exported scan results to %s and %s", csv_path, xlsx_path)
    return paths


def print_console_report(results: pd.DataFrame, top_n: int = 20) -> None:
    """Print a formatted console report of the top N opportunities."""
    if results.empty:
        print("\n═══ No signals found ═══\n")
        return

    top = results.head(top_n)
    print("\n" + "═" * 100)
    print("  NSE SWING ENGINE — DAILY SCAN REPORT")
    print("═" * 100)

    cols = [
        "symbol",
        "strategy",
        "signal",
        "final_score",
        "entry",
        "stop",
        "target",
        "r_multiple",
    ]
    display_cols = [c for c in cols if c in top.columns]
    print(top[display_cols].to_string(index=False))

    print("═" * 100)
    print(f"  Total signals: {len(results)}  |  Showing top {top_n}")
    print("═" * 100 + "\n")


# ── CLI ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    results = scan_market()
    print_console_report(results)
    export_scan_results(results)
