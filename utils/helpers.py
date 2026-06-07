"""Shared helper functions for the NSE Swing Engine."""

from __future__ import annotations

import pandas as pd
from pathlib import Path

from config.settings import NIFTY500_CSV


def load_symbol_list(csv_path: Path | None = None) -> list[str]:
    """Load the Nifty 500 symbol list from CSV."""
    path = csv_path or NIFTY500_CSV
    df = pd.read_csv(path)
    return df["Symbol"].str.strip().tolist()


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise division that returns 0.0 where denominator is zero."""
    return numerator / denominator.replace(0, float("nan"))


def percentile_rank(series: pd.Series, window: int = 252) -> pd.Series:
    """Rolling percentile rank of a value within its trailing window."""
    return series.rolling(window, min_periods=window // 2).apply(
        lambda x: (x[-1:].values[0] - x.min()) / max(x.max() - x.min(), 1e-10),
        raw=False,
    )


def ensure_dirs(*dirs: Path) -> None:
    """Create directories if they don't exist."""
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
