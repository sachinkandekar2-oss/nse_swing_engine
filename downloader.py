"""NSE equity data downloader using yfinance.

Downloads daily OHLCV data for Nifty 500 stocks and stores as Parquet files.
Handles missing data, Yahoo errors, delisted symbols, retries, and logging.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from config.settings import (
    DATA_START_DATE,
    DOWNLOAD_PAUSE,
    DOWNLOAD_RETRIES,
    RAW_DIR,
)
from utils.helpers import ensure_dirs, load_symbol_list
from utils.logger import get_logger

logger = get_logger("downloader")


def _yahoo_symbol(nse_symbol: str) -> str:
    """Convert an NSE symbol to its Yahoo Finance equivalent."""
    cleaned = nse_symbol.replace("&", "%26")
    return f"{cleaned}.NS"


def download_symbol(
    symbol: str,
    start: str = DATA_START_DATE,
    output_dir: Path = RAW_DIR,
    retries: int = DOWNLOAD_RETRIES,
) -> pd.DataFrame | None:
    """Download OHLCV data for a single symbol with retry logic.

    Returns the DataFrame on success, None on failure.
    """
    yahoo_sym = _yahoo_symbol(symbol)

    for attempt in range(1, retries + 1):
        try:
            df = yf.download(
                yahoo_sym,
                start=start,
                auto_adjust=True,
                progress=False,
            )
            if df is None or df.empty:
                logger.warning(
                    "No data returned for %s (attempt %d/%d)",
                    symbol,
                    attempt,
                    retries,
                )
                time.sleep(DOWNLOAD_PAUSE * attempt)
                continue

            # Flatten MultiIndex columns if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.index.name = "Date"
            df.dropna(subset=["Close"], inplace=True)

            if len(df) < 50:
                logger.warning(
                    "%s has only %d rows - likely delisted or illiquid",
                    symbol,
                    len(df),
                )
                return None

            out_path = output_dir / f"{symbol}.parquet"
            df.to_parquet(out_path, engine="pyarrow")
            logger.info("Downloaded %s - %d rows -> %s", symbol, len(df), out_path)
            return df

        except Exception as exc:
            logger.error(
                "Error downloading %s (attempt %d/%d): %s",
                symbol,
                attempt,
                retries,
                exc,
            )
            time.sleep(DOWNLOAD_PAUSE * attempt)

    logger.error("Failed to download %s after %d retries", symbol, retries)
    return None


def download_all(
    symbols: list[str] | None = None,
    start: str = DATA_START_DATE,
    output_dir: Path = RAW_DIR,
) -> dict[str, bool]:
    """Download data for all symbols in the list.

    Returns a dict mapping symbol → success (True/False).
    """
    ensure_dirs(output_dir)
    if symbols is None:
        symbols = load_symbol_list()

    results: dict[str, bool] = {}
    total = len(symbols)

    logger.info("Starting download for %d symbols from %s", total, start)

    for idx, symbol in enumerate(symbols, 1):
        logger.info("[%d/%d] Downloading %s ...", idx, total, symbol)
        df = download_symbol(symbol, start=start, output_dir=output_dir)
        results[symbol] = df is not None
        time.sleep(DOWNLOAD_PAUSE)

    success = sum(v for v in results.values())
    failed = total - success
    logger.info(
        "Download complete: %d/%d succeeded, %d failed",
        success,
        total,
        failed,
    )
    return results


def load_raw_data(symbol: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame | None:
    """Load previously downloaded raw data for a symbol."""
    path = raw_dir / f"{symbol}.parquet"
    if not path.exists():
        logger.warning("No raw data found for %s at %s", symbol, path)
        return None
    return pd.read_parquet(path)


# ── CLI ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    results = download_all()
    failed = [s for s, ok in results.items() if not ok]
    if failed:
        logger.warning("Failed symbols: %s", failed)
