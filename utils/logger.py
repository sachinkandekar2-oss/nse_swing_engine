"""Centralised logging setup for the NSE Swing Engine."""

import io
import logging
import sys
from pathlib import Path

from config.settings import LOG_DIR, LOG_LEVEL


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger that writes to console and a rotating file."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))

    fmt = logging.Formatter(
        "%(asctime)s | %(name)-24s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console — force UTF-8 to avoid Windows cp1252 encoding errors
    console_stream = (
        io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
        )
        if hasattr(sys.stdout, "buffer")
        else sys.stdout
    )
    ch = logging.StreamHandler(console_stream)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File — use UTF-8 encoding
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(LOG_DIR / f"{name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger
