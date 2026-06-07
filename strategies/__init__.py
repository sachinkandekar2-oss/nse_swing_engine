"""Strategy modules for the NSE Swing Engine."""

from strategies.base import BaseStrategy, StrategySignal
from strategies.pullback import PullbackStrategy
from strategies.rs_leader import RSLeaderStrategy
from strategies.vcp import VCPStrategy
from strategies.oi_leader import OILeaderStrategy
from strategies.institutional_breakout import InstitutionalBreakoutStrategy

__all__ = [
    "BaseStrategy",
    "StrategySignal",
    "PullbackStrategy",
    "RSLeaderStrategy",
    "VCPStrategy",
    "OILeaderStrategy",
    "InstitutionalBreakoutStrategy",
]
