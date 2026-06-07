"""MCP-compatible tool server for the NSE Swing Engine.

Exposes scanning, analysis, and reporting tools as MCP-compatible endpoints.
Designed for integration with LLM agents and automation pipelines.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config.settings import FEATURES_DIR, MODEL_DIR, REPORT_DIR
from utils.logger import get_logger

logger = get_logger("mcp_server")


# ── Tool Registry ────────────────────────────────────────────────────────

TOOLS: dict[str, dict] = {
    "scan_market": {
        "description": "Scan Nifty 500 stocks for swing trading opportunities across all strategies.",
        "parameters": {
            "type": "object",
            "properties": {
                "symbols": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of symbols to scan. Defaults to Nifty 500.",
                },
                "top_n": {
                    "type": "integer",
                    "default": 10,
                    "description": "Number of top results to return.",
                },
            },
        },
    },
    "analyze_stock": {
        "description": "Analyse a single stock with full feature set and strategy signals.",
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "NSE stock symbol (e.g., RELIANCE, TCS).",
                },
            },
            "required": ["symbol"],
        },
    },
    "analyze_option_chain": {
        "description": "Analyse the option chain and OI data for a symbol.",
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "NSE stock symbol."},
            },
            "required": ["symbol"],
        },
    },
    "detect_oi_spurts": {
        "description": "Detect OI spurts across the market — institutional accumulation signals.",
        "parameters": {
            "type": "object",
            "properties": {
                "threshold": {
                    "type": "number",
                    "default": 2.0,
                    "description": "OI spurt threshold (current OI / 20D avg OI).",
                },
            },
        },
    },
    "institutional_breakouts": {
        "description": "Find stocks with confirmed institutional breakouts (price + OI).",
        "parameters": {"type": "object", "properties": {}},
    },
    "portfolio_summary": {
        "description": "Get current portfolio summary, open positions, and P&L.",
        "parameters": {"type": "object", "properties": {}},
    },
    "generate_report": {
        "description": "Generate a daily swing trading report in CSV, Excel, and HTML.",
        "parameters": {
            "type": "object",
            "properties": {
                "top_n": {
                    "type": "integer",
                    "default": 10,
                    "description": "Number of top opportunities per category.",
                },
            },
        },
    },
    # ── Professional Options Trading Tools ────────────────────────────────
    "detect_unusual_options_activity": {
        "description": (
            "Detect Unusual Options Activity (UOA) — abnormal volume/OI spikes "
            "indicating smart money positioning. Finds block trades and sweep orders."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "NSE stock symbol (e.g., RELIANCE).",
                },
                "volume_threshold": {
                    "type": "number",
                    "default": 3.0,
                    "description": "Volume/OI ratio threshold (default 3x).",
                },
            },
            "required": ["symbol"],
        },
    },
    "detect_gamma_squeeze": {
        "description": (
            "Detect potential gamma squeeze setups — massive call OI concentrated "
            "near spot price forcing market maker delta-hedging."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "NSE stock symbol.",
                },
                "concentration_threshold": {
                    "type": "number",
                    "default": 0.30,
                    "description": "Gamma concentration threshold (0-1).",
                },
            },
            "required": ["symbol"],
        },
    },
    "scan_iv_opportunities": {
        "description": (
            "Scan for IV Rank/Percentile opportunities. High IV (>80%) = sell premium "
            "(iron condors, strangles). Low IV (<20%) = buy premium (straddles, debit spreads)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "NSE stock symbol.",
                },
                "high_threshold": {
                    "type": "number",
                    "default": 80.0,
                    "description": "IV Rank threshold for sell setups.",
                },
                "low_threshold": {
                    "type": "number",
                    "default": 20.0,
                    "description": "IV Rank threshold for buy setups.",
                },
            },
            "required": ["symbol"],
        },
    },
    "compute_max_pain": {
        "description": (
            "Compute Max Pain — the expiry price where option writers lose the least. "
            "Spot tends to gravitate toward max pain near expiry."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "NSE stock symbol.",
                },
            },
            "required": ["symbol"],
        },
    },
    "analyze_volatility_skew": {
        "description": (
            "Analyze IV skew across strikes to detect directional bets. "
            "Reverse skew (high OTM call IV) = bullish speculation. "
            "Steep put skew = fear/hedging."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "NSE stock symbol.",
                },
            },
            "required": ["symbol"],
        },
    },
    "detect_straddle_breakout": {
        "description": (
            "Detect straddle breakout setups — stocks where expected move exceeds "
            "implied move (low IV + breakout context = cheap straddles)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "NSE stock symbol.",
                },
            },
            "required": ["symbol"],
        },
    },
    "analyze_options_flow": {
        "description": (
            "Analyze options flow — net premium direction, block trades, "
            "and institutional positioning bias (bullish/bearish/neutral)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "NSE stock symbol.",
                },
            },
            "required": ["symbol"],
        },
    },
    "compute_oi_support_resistance": {
        "description": (
            "Identify key support/resistance levels from strike-wise OI positioning. "
            "High Put OI = support (writers defend). High Call OI = resistance."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "NSE stock symbol.",
                },
            },
            "required": ["symbol"],
        },
    },
    "screen_iron_condor": {
        "description": (
            "Screen for Iron Condor setups — premium selling in high-IV "
            "range-bound stocks. Returns defined risk/reward with strike levels."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "NSE stock symbol.",
                },
                "min_iv_rank": {
                    "type": "number",
                    "default": 60.0,
                    "description": "Minimum IV Rank for qualification.",
                },
                "wing_width_pct": {
                    "type": "number",
                    "default": 5.0,
                    "description": "OTM distance for short strikes (%).",
                },
            },
            "required": ["symbol"],
        },
    },
    "screen_put_writing": {
        "description": (
            "Screen for cash-secured put writing at support levels. "
            "'Get paid to wait' strategy — sell OTM puts for income at levels you'd buy."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "NSE stock symbol.",
                },
                "min_iv_rank": {
                    "type": "number",
                    "default": 40.0,
                    "description": "Minimum IV Rank.",
                },
                "otm_distance_pct": {
                    "type": "number",
                    "default": 5.0,
                    "description": "OTM distance below spot (%).",
                },
                "min_annualized_return": {
                    "type": "number",
                    "default": 12.0,
                    "description": "Minimum annualized return (%).",
                },
            },
            "required": ["symbol"],
        },
    },
}


def list_tools() -> list[dict]:
    """Return the list of available MCP tools."""
    return [{"name": name, **info} for name, info in TOOLS.items()]


def call_tool(name: str, arguments: dict) -> dict:
    """Execute an MCP tool by name with the given arguments.

    Returns a dict with 'result' or 'error' key.
    """
    handlers = {
        "scan_market": _handle_scan_market,
        "analyze_stock": _handle_analyze_stock,
        "analyze_option_chain": _handle_analyze_option_chain,
        "detect_oi_spurts": _handle_detect_oi_spurts,
        "institutional_breakouts": _handle_institutional_breakouts,
        "portfolio_summary": _handle_portfolio_summary,
        "generate_report": _handle_generate_report,
        # Professional Options Trading Tools
        "detect_unusual_options_activity": _handle_detect_uoa,
        "detect_gamma_squeeze": _handle_detect_gamma_squeeze,
        "scan_iv_opportunities": _handle_scan_iv_opportunities,
        "compute_max_pain": _handle_compute_max_pain,
        "analyze_volatility_skew": _handle_analyze_volatility_skew,
        "detect_straddle_breakout": _handle_detect_straddle_breakout,
        "analyze_options_flow": _handle_analyze_options_flow,
        "compute_oi_support_resistance": _handle_oi_support_resistance,
        "screen_iron_condor": _handle_screen_iron_condor,
        "screen_put_writing": _handle_screen_put_writing,
    }

    handler = handlers.get(name)
    if handler is None:
        return {"error": f"Unknown tool: {name}"}

    try:
        result = handler(arguments)
        return {"result": result}
    except Exception as exc:
        logger.error("Tool %s failed: %s", name, exc)
        return {"error": str(exc)}


# ── Tool Handlers ────────────────────────────────────────────────────────


def _handle_scan_market(args: dict) -> dict:
    from scanner import scan_market
    from ranking_model import rank_opportunities

    symbols = args.get("symbols")
    top_n = args.get("top_n", 10)

    results = scan_market(symbols=symbols)
    if results.empty:
        return {"signals": [], "count": 0}

    ranked = rank_opportunities(results)
    top = ranked.head(top_n)

    return {
        "signals": top.to_dict("records"),
        "count": len(ranked),
        "top_n": top_n,
    }


def _handle_analyze_stock(args: dict) -> dict:
    symbol = args["symbol"]
    feat_path = FEATURES_DIR / f"{symbol}.parquet"

    if not feat_path.exists():
        return {
            "error": f"No feature data for {symbol}. Run feature engineering first."
        }

    df = pd.read_parquet(feat_path)
    last = df.iloc[-1]

    from scanner import scan_symbol

    signals = scan_symbol(symbol)
    signal_dicts = [asdict(s) for s in signals]

    return {
        "symbol": symbol,
        "last_close": round(float(last["Close"]), 2),
        "trend_score": int(last.get("TrendScore", 0)),
        "rsi14": round(float(last.get("RSI14", 0)), 2),
        "rs_52w": round(float(last.get("RS_52W", 0)), 4),
        "atr_pct": round(float(last.get("ATR_pct", 0)), 2),
        "rel_volume": round(float(last.get("RelVolume", 0)), 2),
        "breakout55": round(float(last.get("Breakout55", 0)), 4),
        "signals": signal_dicts,
    }


def _handle_analyze_option_chain(args: dict) -> dict:
    from oi_analysis import create_sample_oi_dataframe, analyse_oi_data

    symbol = args["symbol"]
    # In production, this would fetch live OI data
    sample = create_sample_oi_dataframe()
    match = sample[sample["Symbol"] == symbol]

    if match.empty:
        return {
            "symbol": symbol,
            "message": "No OI data available. Configure Fyers API for live data.",
        }

    analysed = analyse_oi_data(match)
    return analysed.to_dict("records")[0]


def _handle_detect_oi_spurts(args: dict) -> dict:
    from oi_analysis import create_sample_oi_dataframe, compute_oi_spurt

    threshold = args.get("threshold", 2.0)
    sample = create_sample_oi_dataframe()
    spurts = []

    for _, row in sample.iterrows():
        spurt = compute_oi_spurt(row["OI"], row["AvgOI20"])
        if spurt > threshold:
            spurts.append(
                {
                    "symbol": row["Symbol"],
                    "oi_spurt": round(spurt, 2),
                    "oi": row["OI"],
                    "avg_oi_20": row["AvgOI20"],
                }
            )

    return {"spurts": spurts, "threshold": threshold, "count": len(spurts)}


def _handle_institutional_breakouts(args: dict) -> dict:
    from scanner import scan_market

    results = scan_market()
    if results.empty:
        return {"breakouts": [], "count": 0}

    breakouts = results[results["strategy"] == "INSTITUTIONAL_BREAKOUT"]
    return {
        "breakouts": breakouts.to_dict("records"),
        "count": len(breakouts),
    }


def _handle_portfolio_summary(args: dict) -> dict:
    from backtest import BacktestResult

    return {
        "message": "Portfolio tracking requires live trading setup. "
        "Use the backtest modules for historical analysis.",
        "available_commands": [
            "Run backtest.py for single-strategy backtests",
            "Run portfolio_backtest.py for portfolio-level backtests",
        ],
    }


def _handle_generate_report(args: dict) -> dict:
    from scanner import scan_market
    from ranking_model import rank_opportunities
    from report_generator import generate_report

    top_n = args.get("top_n", 10)
    results = scan_market()
    ranked = rank_opportunities(results)
    paths = generate_report(ranked, top_n=top_n)

    return {
        "reports": {fmt: str(p) for fmt, p in paths.items()},
        "total_signals": len(ranked),
    }


# ── Options Analytics Handlers ───────────────────────────────────────────


def _get_option_chain(symbol: str) -> "OptionChainData":
    """Get option chain data for a symbol (sample or live via Fyers)."""
    from options_analytics import create_sample_option_chain

    # In production: fetch from Fyers/NSE API
    # For now: return sample chain with correct symbol
    chain = create_sample_option_chain(symbol)
    return chain


def _handle_detect_uoa(args: dict) -> dict:
    from options_analytics import detect_unusual_options_activity
    from dataclasses import asdict

    symbol = args["symbol"]
    threshold = args.get("volume_threshold", 3.0)
    chain = _get_option_chain(symbol)
    setups = detect_unusual_options_activity(chain, volume_threshold=threshold)
    return {
        "symbol": symbol,
        "setups": [asdict(s) for s in setups],
        "count": len(setups),
        "interpretation": (
            f"Found {len(setups)} unusual activity signals. "
            "Large volume relative to OI indicates institutional positioning."
        ),
    }


def _handle_detect_gamma_squeeze(args: dict) -> dict:
    from options_analytics import detect_gamma_squeeze
    from dataclasses import asdict

    symbol = args["symbol"]
    threshold = args.get("concentration_threshold", 0.30)
    chain = _get_option_chain(symbol)
    setups = detect_gamma_squeeze(chain, gamma_concentration_threshold=threshold)
    return {
        "symbol": symbol,
        "setups": [asdict(s) for s in setups],
        "count": len(setups),
        "spot_price": chain.spot_price,
    }


def _handle_scan_iv_opportunities(args: dict) -> dict:
    from options_analytics import scan_iv_opportunities
    from dataclasses import asdict

    symbol = args["symbol"]
    high_thresh = args.get("high_threshold", 80.0)
    low_thresh = args.get("low_threshold", 20.0)
    chain = _get_option_chain(symbol)
    setups = scan_iv_opportunities(
        chain,
        high_iv_rank_threshold=high_thresh,
        low_iv_rank_threshold=low_thresh,
    )
    return {
        "symbol": symbol,
        "setups": [asdict(s) for s in setups],
        "count": len(setups),
    }


def _handle_compute_max_pain(args: dict) -> dict:
    from options_analytics import compute_max_pain

    symbol = args["symbol"]
    chain = _get_option_chain(symbol)
    return compute_max_pain(chain)


def _handle_analyze_volatility_skew(args: dict) -> dict:
    from options_analytics import analyze_volatility_skew

    symbol = args["symbol"]
    chain = _get_option_chain(symbol)
    return analyze_volatility_skew(chain)


def _handle_detect_straddle_breakout(args: dict) -> dict:
    from options_analytics import detect_straddle_breakout
    from dataclasses import asdict

    symbol = args["symbol"]
    chain = _get_option_chain(symbol)
    setups = detect_straddle_breakout(chain)
    return {
        "symbol": symbol,
        "setups": [asdict(s) for s in setups],
        "count": len(setups),
    }


def _handle_analyze_options_flow(args: dict) -> dict:
    from options_analytics import analyze_options_flow

    symbol = args["symbol"]
    chain = _get_option_chain(symbol)
    return analyze_options_flow(chain)


def _handle_oi_support_resistance(args: dict) -> dict:
    from options_analytics import compute_oi_support_resistance

    symbol = args["symbol"]
    chain = _get_option_chain(symbol)
    return compute_oi_support_resistance(chain)


def _handle_screen_iron_condor(args: dict) -> dict:
    from options_analytics import screen_iron_condor
    from dataclasses import asdict

    symbol = args["symbol"]
    min_iv = args.get("min_iv_rank", 60.0)
    wing_width = args.get("wing_width_pct", 5.0)
    chain = _get_option_chain(symbol)
    setups = screen_iron_condor(chain, min_iv_rank=min_iv, wing_width_pct=wing_width)
    return {
        "symbol": symbol,
        "setups": [asdict(s) for s in setups],
        "count": len(setups),
    }


def _handle_screen_put_writing(args: dict) -> dict:
    from options_analytics import screen_put_writing
    from dataclasses import asdict

    symbol = args["symbol"]
    min_iv = args.get("min_iv_rank", 40.0)
    otm_dist = args.get("otm_distance_pct", 5.0)
    min_return = args.get("min_annualized_return", 12.0)
    chain = _get_option_chain(symbol)
    setups = screen_put_writing(
        chain,
        min_iv_rank=min_iv,
        otm_distance_pct=otm_dist,
        min_annualized_return=min_return,
    )
    return {
        "symbol": symbol,
        "setups": [asdict(s) for s in setups],
        "count": len(setups),
    }


# ── MCP Protocol Handler ────────────────────────────────────────────────


def handle_mcp_request(request: dict) -> dict:
    """Handle an MCP protocol request.

    Supports:
    - tools/list: Return available tools
    - tools/call: Execute a tool
    """
    method = request.get("method", "")

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": request.get("id"),
            "result": {"tools": list_tools()},
        }

    if method == "tools/call":
        params = request.get("params", {})
        tool_name = params.get("name", "")
        tool_args = params.get("arguments", {})
        result = call_tool(tool_name, tool_args)
        return {
            "jsonrpc": "2.0",
            "id": request.get("id"),
            "result": result,
        }

    return {
        "jsonrpc": "2.0",
        "id": request.get("id"),
        "error": {"code": -32601, "message": f"Unknown method: {method}"},
    }


# ── Stdio Transport ─────────────────────────────────────────────────────


def run_stdio_server() -> None:
    """Run the MCP server using stdio transport (for LLM agent integration)."""
    logger.info("Starting MCP stdio server...")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            response = handle_mcp_request(request)
            print(json.dumps(response), flush=True)
        except json.JSONDecodeError:
            error_response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            }
            print(json.dumps(error_response), flush=True)


if __name__ == "__main__":
    run_stdio_server()
