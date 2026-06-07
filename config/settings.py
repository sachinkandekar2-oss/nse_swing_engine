"""Central configuration for the NSE Swing Engine."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / os.getenv("DATA_DIR", "data")
RAW_DIR = DATA_DIR / "raw"
FEATURES_DIR = DATA_DIR / "features"
OI_DIR = DATA_DIR / "oi"
CACHE_DIR = DATA_DIR / os.getenv("CACHE_DIR", "cache")
MODEL_DIR = BASE_DIR / os.getenv("ML_MODEL_DIR", "models")
REPORT_DIR = BASE_DIR / "reports"
BACKTEST_DIR = BASE_DIR / "backtests"
LOG_DIR = BASE_DIR / os.getenv("LOG_DIR", "logs")
CONFIG_DIR = BASE_DIR / "config"

# ── Data ─────────────────────────────────────────────────────────────────
DATA_START_DATE: str = os.getenv("DATA_START_DATE", "2020-01-01")
NIFTY500_CSV: Path = CONFIG_DIR / "nifty500.csv"
DOWNLOAD_RETRIES: int = 3
DOWNLOAD_PAUSE: float = 0.5

# ── Trading ──────────────────────────────────────────────────────────────
RISK_PER_TRADE: float = float(os.getenv("RISK_PER_TRADE", "1000"))
MAX_POSITIONS: int = int(os.getenv("MAX_POSITIONS", "5"))
ATR_STOP_MULTIPLIER: float = float(os.getenv("ATR_STOP_MULTIPLIER", "1.5"))
ATR_TARGET_MULTIPLIER: float = float(os.getenv("ATR_TARGET_MULTIPLIER", "3.0"))
MAX_HOLD_DAYS: int = int(os.getenv("MAX_HOLD_DAYS", "20"))
COOLDOWN_DAYS: int = 15

# ── Portfolio Allocation ─────────────────────────────────────────────────
PORTFOLIO_ALLOCATION: dict[str, int] = {
    "RS_LEADER": 2,
    "PULLBACK": 1,
    "VCP": 1,
    "OI_LEADER": 1,
}

# ── ML ───────────────────────────────────────────────────────────────────
ML_THRESHOLD: float = float(os.getenv("ML_THRESHOLD", "0.5"))
FORWARD_RETURN_DAYS: list[int] = [5, 10, 20]
TARGET_RETURN: float = 0.05  # 5%

# ── Feature Engineering ──────────────────────────────────────────────────
EMA_PERIODS: list[int] = [20, 50, 100, 200]
RSI_PERIODS: list[int] = [14, 21]
ADX_PERIOD: int = 14
ATR_PERIODS: list[int] = [14, 20, 50]
VOL_PERIODS: list[int] = [20, 50]
BREAKOUT_PERIODS: list[int] = [20, 55, 100]

# ── Fyers ────────────────────────────────────────────────────────────────
FYERS_APP_ID: str = os.getenv("FYERS_APP_ID", "")
FYERS_SECRET_KEY: str = os.getenv("FYERS_SECRET_KEY", "")
FYERS_REDIRECT_URI: str = os.getenv("FYERS_REDIRECT_URI", "https://127.0.0.1")
FYERS_ACCESS_TOKEN: str = os.getenv("FYERS_ACCESS_TOKEN", "")

# ── MCP ──────────────────────────────────────────────────────────────────
MCP_HOST: str = os.getenv("MCP_HOST", "0.0.0.0")
MCP_PORT: int = int(os.getenv("MCP_PORT", "8000"))

# ── Logging ──────────────────────────────────────────────────────────────
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

# ── Strategy Params ──────────────────────────────────────────────────────
PULLBACK_PARAMS: dict = {
    "ema_distance_min": -0.03,
    "ema_distance_max": 0.0,
    "rsi_min": 45,
    "rsi_max": 65,
    "adx_min": 20,
    "trend_score_min": 3,
}

RS_LEADER_PARAMS: dict = {
    "rs_52w_min": 0.95,
    "position_52w_min": 0.90,
    "breakout55_min": 0.98,
    "trend_score_min": 3,
    "rsi_min": 55,
    "rsi_max": 75,
    "rsi_overbought": 80,
}

VCP_PARAMS: dict = {
    "volatility_contraction_max": 0.85,
    "volume_contraction_max": 0.85,
    "range_compression_max": 0.15,
    "breakout55_min": 0.90,
    "rs_52w_min": 0.85,
}

OI_LEADER_PARAMS: dict = {
    "oi_spurt_min": 1.5,
    "pcr_min": 1.0,
    "rs_52w_min": 0.90,
}

INSTITUTIONAL_BREAKOUT_PARAMS: dict = {
    "breakout55_min": 0.98,
    "rs_52w_min": 0.95,
    "oi_spurt_min": 2.0,
}
