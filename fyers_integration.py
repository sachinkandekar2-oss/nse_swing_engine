"""Fyers API Integration Layer.

Provides a unified interface for:
- Historical data download
- Live quotes
- Market depth
- Option chain and OI data
- Order placement (paper + live)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd

from config.settings import (
    FYERS_ACCESS_TOKEN,
    FYERS_APP_ID,
    FYERS_REDIRECT_URI,
    FYERS_SECRET_KEY,
)
from utils.logger import get_logger

logger = get_logger("fyers_integration")


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    LIMIT = "LIMIT"
    MARKET = "MARKET"
    SL = "SL"
    SL_M = "SL_M"


class TradingMode(str, Enum):
    PAPER = "PAPER"
    LIVE = "LIVE"


@dataclass
class OrderRequest:
    """Order placement request."""

    symbol: str
    side: OrderSide
    quantity: int
    order_type: OrderType = OrderType.LIMIT
    price: float = 0.0
    stop_price: float = 0.0
    product_type: str = "CNC"  # CNC, INTRADAY, MARGIN


@dataclass
class OrderResponse:
    """Order placement response."""

    order_id: str
    status: str
    message: str


class FyersClient:
    """Fyers API client wrapper.

    Requires FYERS_APP_ID and FYERS_ACCESS_TOKEN to be set.
    Supports paper trading mode for safe testing.
    """

    def __init__(
        self,
        app_id: str = FYERS_APP_ID,
        access_token: str = FYERS_ACCESS_TOKEN,
        mode: TradingMode = TradingMode.PAPER,
    ):
        self.app_id = app_id
        self.access_token = access_token
        self.mode = mode
        self._client = None
        self._paper_orders: list[dict] = []

        if not app_id or not access_token:
            logger.warning(
                "Fyers credentials not configured. "
                "Set FYERS_APP_ID and FYERS_ACCESS_TOKEN in .env"
            )

    def _ensure_client(self) -> None:
        """Lazily initialise the Fyers client SDK."""
        if self._client is not None:
            return

        if not self.app_id or not self.access_token:
            raise RuntimeError(
                "Fyers API credentials not configured. "
                "Please set FYERS_APP_ID and FYERS_ACCESS_TOKEN."
            )

        try:
            from fyers_apiv3 import fyersModel  # type: ignore[import-untyped]

            self._client = fyersModel.FyersModel(
                client_id=self.app_id,
                is_async=False,
                token=self.access_token,
                log_path="logs/",
            )
            logger.info("Fyers client initialised (mode=%s)", self.mode.value)
        except ImportError:
            logger.error("fyers_apiv3 not installed. Run: pip install fyers-apiv3")
            raise

    def get_historical_data(
        self,
        symbol: str,
        resolution: str = "D",
        range_from: str = "2020-01-01",
        range_to: str = "2024-12-31",
    ) -> pd.DataFrame:
        """Fetch historical OHLCV data from Fyers."""
        self._ensure_client()
        assert self._client is not None

        data = {
            "symbol": f"NSE:{symbol}-EQ",
            "resolution": resolution,
            "date_format": "1",
            "range_from": range_from,
            "range_to": range_to,
            "cont_flag": "1",
        }
        response = self._client.history(data=data)

        if response.get("s") != "ok":
            logger.error("Fyers history error for %s: %s", symbol, response)
            return pd.DataFrame()

        candles = response.get("candles", [])
        df = pd.DataFrame(
            candles,
            columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"],
        )
        df["Date"] = pd.to_datetime(df["Timestamp"], unit="s")
        df.set_index("Date", inplace=True)
        df.drop("Timestamp", axis=1, inplace=True)
        return df

    def get_live_quotes(self, symbols: list[str]) -> dict:
        """Fetch live quotes for a list of symbols."""
        self._ensure_client()
        assert self._client is not None

        fyers_symbols = [f"NSE:{s}-EQ" for s in symbols]
        data = {"symbols": ",".join(fyers_symbols)}
        response = self._client.quotes(data=data)
        return response

    def get_market_depth(self, symbol: str) -> dict:
        """Fetch market depth (Level 2) data."""
        self._ensure_client()
        assert self._client is not None

        data = {"symbol": f"NSE:{symbol}-EQ", "ohlcv_flag": "1"}
        response = self._client.depth(data=data)
        return response

    def get_option_chain(self, symbol: str, expiry: str = "") -> dict:
        """Fetch option chain data for a symbol."""
        self._ensure_client()
        assert self._client is not None

        data = {
            "symbol": f"NSE:{symbol}",
            "strikecount": 20,
            "timestamp": expiry,
        }
        response = self._client.optionchain(data=data)
        return response

    def get_open_interest(self, symbol: str) -> dict:
        """Fetch open interest data."""
        option_chain = self.get_option_chain(symbol)
        if not option_chain:
            return {}

        return {
            "symbol": symbol,
            "option_chain": option_chain,
        }

    def place_order(self, order: OrderRequest) -> OrderResponse:
        """Place an order (paper or live based on mode)."""
        if self.mode == TradingMode.PAPER:
            return self._paper_order(order)
        return self._live_order(order)

    def _paper_order(self, order: OrderRequest) -> OrderResponse:
        """Simulate a paper trade."""
        import uuid

        order_id = f"PAPER-{uuid.uuid4().hex[:8].upper()}"
        self._paper_orders.append(
            {
                "order_id": order_id,
                "symbol": order.symbol,
                "side": order.side.value,
                "quantity": order.quantity,
                "price": order.price,
                "status": "FILLED",
            }
        )
        logger.info(
            "Paper order placed: %s %s %d × %s @ %.2f",
            order.side.value,
            order.symbol,
            order.quantity,
            order.order_type.value,
            order.price,
        )
        return OrderResponse(
            order_id=order_id,
            status="FILLED",
            message="Paper trade executed",
        )

    def _live_order(self, order: OrderRequest) -> OrderResponse:
        """Place a live order through Fyers API."""
        self._ensure_client()
        assert self._client is not None

        data = {
            "symbol": f"NSE:{order.symbol}-EQ",
            "qty": order.quantity,
            "type": {"LIMIT": 1, "MARKET": 2, "SL": 3, "SL_M": 4}[
                order.order_type.value
            ],
            "side": 1 if order.side == OrderSide.BUY else -1,
            "productType": order.product_type,
            "limitPrice": order.price,
            "stopPrice": order.stop_price,
            "validity": "DAY",
            "offlineOrder": False,
        }

        response = self._client.place_order(data=data)
        order_id = response.get("id", "UNKNOWN")
        status = "OK" if response.get("s") == "ok" else "ERROR"
        message = response.get("message", str(response))

        logger.info(
            "Live order: %s %s - %s: %s",
            order.side.value,
            order.symbol,
            status,
            message,
        )
        return OrderResponse(
            order_id=str(order_id),
            status=status,
            message=message,
        )

    def get_paper_trades(self) -> list[dict]:
        """Return all paper trades placed in this session."""
        return self._paper_orders.copy()
