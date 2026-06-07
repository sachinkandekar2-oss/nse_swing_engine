# NSE Swing Engine

**Institutional-grade swing trading platform for Indian equities (NSE)**

A modular, scalable, backtestable, portfolio-aware platform for generating daily actionable swing trading opportunities on Nifty 500 stocks.

---

## Features

| Module | Description |
|--------|-------------|
| **Data Downloader** | Downloads & maintains NSE equity data via yfinance with retry/error handling |
| **Feature Engineering V7** | 35+ technical features — EMAs, RSI, ADX, ATR, RS, Breakouts, VCP, Forward Returns |
| **OI Analysis Engine** | Open Interest analysis, OI spurt detection, Smart Money Score |
| **5 Strategy Classes** | Pullback, RS Leader, VCP, OI Leader, Institutional Breakout |
| **Market Scanner** | Multi-strategy scanner with composite scoring & ranking |
| **Backtest Engine** | ATR-based stops/targets, time exits, trade journal, full metrics |
| **Portfolio Backtest** | Max positions, allocation rules, cooldown, equity curve tracking |
| **ML Pipeline** | Random Forest, XGBoost, LightGBM with TimeSeriesSplit CV |
| **Ranking Engine** | Combines strategy, quality, risk-reward, smart money, and ML scores |
| **Report Generator** | Daily reports in CSV, Excel, and HTML |
| **Fyers Integration** | Historical data, live quotes, option chain, paper/live trading |
| **MCP Server** | LLM-compatible tool server for agent integration |

---

## Project Structure

```
nse_swing_engine/
├── config/
│   ├── settings.py          # Central configuration
│   └── nifty500.csv          # Symbol list
├── data/
│   ├── raw/                  # Raw OHLCV parquet files
│   ├── features/             # Feature-engineered parquet files
│   ├── oi/                   # Open interest data
│   └── cache/                # Cache files
├── models/                   # Saved ML models
├── reports/                  # Generated reports (CSV/XLSX/HTML)
├── backtests/                # Backtest trade journals
├── logs/                     # Application logs
├── strategies/
│   ├── base.py               # BaseStrategy + StrategySignal
│   ├── pullback.py           # Pullback Strategy
│   ├── rs_leader.py          # Relative Strength Leader Strategy
│   ├── vcp.py                # VCP Strategy
│   ├── oi_leader.py          # OI Leader Strategy
│   └── institutional_breakout.py  # Institutional Breakout Strategy
├── utils/
│   ├── logger.py             # Centralised logging
│   ├── helpers.py            # Shared utilities
│   └── position_sizing.py    # ATR-based position sizing
├── mcp_server/
│   └── server.py             # MCP tool server
├── tests/                    # Unit & integration tests
├── downloader.py             # Data download pipeline
├── feature_engineering.py    # Feature engineering V7
├── oi_analysis.py            # OI analysis engine
├── scanner.py                # Market scanner
├── backtest.py               # Single-strategy backtester
├── portfolio_backtest.py     # Portfolio-level backtester
├── train_model.py            # ML model training
├── ranking_model.py          # Opportunity ranking engine
├── report_generator.py       # Report generation
├── fyers_integration.py      # Fyers API wrapper
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your Fyers API credentials (optional)
```

### 3. Download Data

```bash
python downloader.py
```

### 4. Generate Features

```bash
python feature_engineering.py
```

### 5. Run Scanner

```bash
python scanner.py
```

### 6. Run Backtest

```bash
python backtest.py
```

### 7. Portfolio Backtest

```bash
python portfolio_backtest.py
```

### 8. Train ML Models

```bash
python train_model.py
```

### 9. Generate Reports

```bash
python report_generator.py
```

### 10. Run Tests

```bash
cd nse_swing_engine
python -m pytest tests/ -v
```

---

## Daily Workflow

```
1. python downloader.py         # Update market data
2. python feature_engineering.py # Regenerate features
3. python scanner.py            # Scan for opportunities
4. python ranking_model.py      # Rank with ML probabilities
5. python report_generator.py   # Generate daily report
```

---

## Strategies

### 1. Pullback
Buy dips in strong uptrends near EMA20. Requires TrendScore=3, close near EMA20 (-3% to 0%), RSI 45-65, ADX>20.

### 2. RS Leader
Buy relative strength leaders near breakout. Requires RS_52W > 0.95, Position_52W > 0.90, Breakout55 > 0.98, RSI 55-75.

### 3. VCP (Volatility Contraction Pattern)
Buy tightening bases before breakouts. Requires VolatilityContraction < 0.85, VolumeContraction < 0.85, RangeCompression < 0.15.

### 4. OI Leader
Buy stocks with institutional Long Build-Up and OI spurt. Requires OI Spurt > 1.5, PCR > 1, RS_52W > 0.90.

### 5. Institutional Breakout
Highest-conviction breakouts with OI confirmation. Requires Breakout55 > 0.98, RS_52W > 0.95, OI Spurt > 2.

---

## Position Sizing

- **Risk**: ₹1,000 per trade
- **Stop Loss**: Entry - 1.5 × ATR
- **Target**: Entry + 3.0 × ATR
- **Quantity**: Risk / ATR Stop
- **R-Multiple**: 2.0 (default)

---

## Portfolio Rules

- Maximum **5 positions** at any time
- **Allocation**: 2 RS Leaders, 1 Pullback, 1 VCP, 1 OI Leader
- **Cooldown**: 15 trading days after closing a position
- No overlapping trades on the same symbol

---

## Performance Metrics

CAGR, Sharpe Ratio, Sortino Ratio, Max Drawdown, Win Rate, Profit Factor, Expectancy, SQN, Kelly %, Risk of Ruin, MAR Ratio, Ulcer Index.

---

## MCP Integration

The platform exposes MCP-compatible tools:

```
scan_market           # Scan for opportunities
analyze_stock         # Analyse a single stock
analyze_option_chain  # OI / option chain analysis
detect_oi_spurts      # Detect institutional OI patterns
institutional_breakouts  # Find confirmed breakouts
portfolio_summary     # Portfolio status
generate_report       # Generate daily report
```

Run the MCP server:
```bash
python mcp_server/server.py
```

---

## Fyers Integration

Set credentials in `.env`:
```
FYERS_APP_ID=your_app_id
FYERS_SECRET_KEY=your_secret
FYERS_ACCESS_TOKEN=your_token
```

Supports: historical data, live quotes, market depth, option chain, paper trading, live trading toggle.

---

## Future Roadmap

- [ ] Real-time streaming with WebSocket
- [ ] Telegram/Discord alert bot
- [ ] Web dashboard (Streamlit/Dash)
- [ ] Multi-timeframe analysis
- [ ] Sector rotation model
- [ ] Options strategy builder
- [ ] Risk parity portfolio optimization
- [ ] Automated daily scheduling (cron)
- [ ] Docker containerization
- [ ] Cloud deployment (AWS/GCP)

---

## License

Private — for internal use only.

---

*NSE Swing Engine — Institutional-Grade Swing Trading Platform*
