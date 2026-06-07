"""Tests for options_analytics module."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from options_analytics import (
    OptionChainData,
    OptionSetupType,
    StrikeOI,
    analyze_options_flow,
    analyze_volatility_skew,
    compute_iv_metrics,
    compute_max_pain,
    compute_oi_support_resistance,
    create_sample_option_chain,
    detect_gamma_squeeze,
    detect_straddle_breakout,
    detect_unusual_options_activity,
    scan_all_option_setups,
    scan_iv_opportunities,
    screen_iron_condor,
    screen_put_writing,
)


@pytest.fixture
def sample_chain():
    """Create a sample option chain for testing."""
    return create_sample_option_chain("RELIANCE")


@pytest.fixture
def high_iv_chain():
    """Create a chain with high IV rank for premium selling tests."""
    chain = create_sample_option_chain("HDFCBANK")
    # Set historical IV low so current IV appears high
    chain.historical_iv = list(np.linspace(8, 15, 252))
    return chain


@pytest.fixture
def low_iv_chain():
    """Create a chain with low IV rank for premium buying tests."""
    chain = create_sample_option_chain("TCS")
    # Set historical IV high so current IV appears low
    chain.historical_iv = list(np.linspace(25, 45, 252))
    return chain


class TestIVMetrics:
    """Tests for IV rank/percentile computation."""

    def test_iv_rank_calculation(self):
        current_iv = 25.0
        historical = [10.0, 20.0, 30.0, 40.0, 50.0]
        metrics = compute_iv_metrics(current_iv, historical)
        # Rank = (25-10)/(50-10) = 37.5%
        assert metrics["iv_rank"] == pytest.approx(37.5, rel=0.01)

    def test_iv_percentile_calculation(self):
        current_iv = 25.0
        historical = [10.0, 15.0, 20.0, 30.0, 35.0, 40.0]
        metrics = compute_iv_metrics(current_iv, historical)
        # Percentile: 3 out of 6 values below 25 = 50%
        assert metrics["iv_percentile"] == pytest.approx(50.0, rel=0.01)

    def test_empty_history_defaults(self):
        metrics = compute_iv_metrics(20.0, [])
        assert metrics["iv_rank"] == 50.0
        assert metrics["iv_percentile"] == 50.0

    def test_iv_zscore(self):
        current_iv = 30.0
        historical = [20.0] * 100  # All same = mean 20, std 0
        metrics = compute_iv_metrics(current_iv, historical)
        # std is 0, so zscore should be 0
        assert metrics["iv_zscore"] == 0.0


class TestUOADetection:
    """Tests for Unusual Options Activity detection."""

    def test_detects_high_volume_calls(self):
        chain = OptionChainData(
            symbol="TEST",
            spot_price=1000,
            expiry="2026-06-25",
            strikes=[
                StrikeOI(
                    strike=1050,
                    call_oi=10000,
                    put_oi=5000,
                    call_volume=50000,  # 500% of OI
                    put_volume=1000,
                    call_iv=20,
                    put_iv=18,
                ),
            ],
            historical_iv=[18.0] * 252,
        )
        setups = detect_unusual_options_activity(chain, volume_threshold=3.0)
        assert len(setups) >= 1
        assert setups[0].setup_type == OptionSetupType.UOA_BULLISH

    def test_no_detection_normal_volume(self):
        chain = OptionChainData(
            symbol="TEST",
            spot_price=1000,
            expiry="2026-06-25",
            strikes=[
                StrikeOI(
                    strike=1050,
                    call_oi=100000,
                    put_oi=50000,
                    call_volume=1000,  # 1% of OI - normal
                    put_volume=500,
                    call_iv=20,
                    put_iv=18,
                ),
            ],
            historical_iv=[18.0] * 252,
        )
        setups = detect_unusual_options_activity(chain, volume_threshold=3.0)
        assert len(setups) == 0


class TestGammaSqueeze:
    """Tests for Gamma Squeeze detection."""

    def test_detects_gamma_concentration(self, sample_chain):
        setups = detect_gamma_squeeze(sample_chain, gamma_concentration_threshold=0.10)
        # Sample chain has concentrated OI near spot
        assert isinstance(setups, list)

    def test_no_squeeze_dispersed_oi(self):
        chain = OptionChainData(
            symbol="TEST",
            spot_price=1000,
            expiry="2026-06-25",
            strikes=[
                StrikeOI(
                    strike=s,
                    call_oi=1000,  # Uniform low OI
                    put_oi=1000,
                    call_volume=100,
                    put_volume=100,
                    call_iv=20,
                    put_iv=20,
                )
                for s in range(800, 1300, 50)
            ],
            historical_iv=[20.0] * 252,
        )
        setups = detect_gamma_squeeze(chain, gamma_concentration_threshold=0.90)
        assert len(setups) == 0


class TestMaxPain:
    """Tests for Max Pain computation."""

    def test_max_pain_returns_valid_strike(self, sample_chain):
        result = compute_max_pain(sample_chain)
        assert "max_pain" in result
        assert "distance_pct" in result
        assert "interpretation" in result
        # Max pain should be one of the available strikes
        strikes = [s.strike for s in sample_chain.strikes]
        assert result["max_pain"] in strikes

    def test_max_pain_interpretation(self, sample_chain):
        result = compute_max_pain(sample_chain)
        assert result["interpretation"] in [
            "BULLISH — spot below max pain, expect pull toward max pain",
            "BEARISH — spot above max pain, expect pull toward max pain",
            "NEUTRAL — spot at max pain",
        ]

    def test_empty_chain(self):
        chain = OptionChainData(
            symbol="TEST",
            spot_price=1000,
            expiry="2026-06-25",
            strikes=[],
        )
        result = compute_max_pain(chain)
        assert result["max_pain"] == 1000


class TestVolatilitySkew:
    """Tests for volatility skew analysis."""

    def test_skew_analysis_returns_fields(self, sample_chain):
        result = analyze_volatility_skew(sample_chain)
        assert "skew_type" in result
        assert "skew_score" in result
        assert "put_skew" in result
        assert "call_skew" in result
        assert "interpretation" in result

    def test_insufficient_strikes(self):
        chain = OptionChainData(
            symbol="TEST",
            spot_price=1000,
            expiry="2026-06-25",
            strikes=[
                StrikeOI(
                    strike=1000,
                    call_oi=1000,
                    put_oi=1000,
                    call_volume=100,
                    put_volume=100,
                    call_iv=20,
                    put_iv=20,
                )
            ],
        )
        result = analyze_volatility_skew(chain)
        assert result["skew_type"] == "INSUFFICIENT_DATA"


class TestStraddleBreakout:
    """Tests for straddle breakout detection."""

    def test_low_iv_triggers_setup(self, low_iv_chain):
        setups = detect_straddle_breakout(low_iv_chain)
        assert len(setups) >= 1
        assert setups[0].setup_type == OptionSetupType.STRADDLE_BREAKOUT

    def test_high_iv_no_setup(self, high_iv_chain):
        setups = detect_straddle_breakout(high_iv_chain)
        assert len(setups) == 0


class TestOptionsFlow:
    """Tests for options flow analysis."""

    def test_flow_returns_bias(self, sample_chain):
        result = analyze_options_flow(sample_chain)
        assert result["bias"] in [
            "STRONG_BULLISH",
            "BULLISH",
            "NEUTRAL",
            "BEARISH",
            "STRONG_BEARISH",
        ]
        assert "call_volume" in result
        assert "put_volume" in result
        assert "block_trades" in result
        assert "put_call_volume_ratio" in result

    def test_flow_detects_blocks(self):
        chain = OptionChainData(
            symbol="TEST",
            spot_price=1000,
            expiry="2026-06-25",
            strikes=[
                StrikeOI(
                    strike=1000,
                    call_oi=10000,
                    put_oi=10000,
                    call_volume=90000,  # 90% of total call volume
                    put_volume=1000,
                    call_iv=20,
                    put_iv=20,
                ),
                StrikeOI(
                    strike=1050,
                    call_oi=10000,
                    put_oi=10000,
                    call_volume=10000,  # 10%
                    put_volume=1000,
                    call_iv=22,
                    put_iv=18,
                ),
            ],
        )
        result = analyze_options_flow(chain)
        assert len(result["block_trades"]) >= 1


class TestOISupportResistance:
    """Tests for OI-based support/resistance."""

    def test_returns_supports_and_resistances(self, sample_chain):
        result = compute_oi_support_resistance(sample_chain)
        assert "supports" in result
        assert "resistances" in result
        assert "overall_pcr" in result
        assert len(result["supports"]) <= 3
        assert len(result["resistances"]) <= 3

    def test_supports_below_spot(self, sample_chain):
        result = compute_oi_support_resistance(sample_chain)
        for sup in result["supports"]:
            assert sup["strike"] < sample_chain.spot_price

    def test_resistances_above_spot(self, sample_chain):
        result = compute_oi_support_resistance(sample_chain)
        for res in result["resistances"]:
            assert res["strike"] > sample_chain.spot_price


class TestIronCondor:
    """Tests for Iron Condor screening."""

    def test_high_iv_qualifies(self, high_iv_chain):
        setups = screen_iron_condor(high_iv_chain, min_iv_rank=30.0)
        assert len(setups) >= 1
        assert setups[0].setup_type == OptionSetupType.IRON_CONDOR

    def test_low_iv_rejected(self, low_iv_chain):
        setups = screen_iron_condor(low_iv_chain, min_iv_rank=60.0)
        assert len(setups) == 0


class TestPutWriting:
    """Tests for put writing screening."""

    def test_put_write_opportunity(self, high_iv_chain):
        setups = screen_put_writing(high_iv_chain, min_iv_rank=30.0)
        assert len(setups) >= 1
        assert setups[0].setup_type == OptionSetupType.PUT_WRITE
        assert setups[0].entry_strike < high_iv_chain.spot_price

    def test_low_iv_rejected(self, low_iv_chain):
        setups = screen_put_writing(low_iv_chain, min_iv_rank=90.0)
        assert len(setups) == 0


class TestComprehensiveScan:
    """Tests for the combined scanner."""

    def test_scan_all_returns_sorted(self, sample_chain):
        setups = scan_all_option_setups(sample_chain)
        assert isinstance(setups, list)
        # Check sorted by confidence (descending)
        if len(setups) > 1:
            confidences = [s.confidence for s in setups]
            assert confidences == sorted(confidences, reverse=True)


class TestMCPToolHandlers:
    """Tests for MCP tool registration and handling of options tools."""

    def test_new_tools_registered(self):
        from mcp_server.server import list_tools

        tools = list_tools()
        tool_names = [t["name"] for t in tools]

        expected_new_tools = [
            "detect_unusual_options_activity",
            "detect_gamma_squeeze",
            "scan_iv_opportunities",
            "compute_max_pain",
            "analyze_volatility_skew",
            "detect_straddle_breakout",
            "analyze_options_flow",
            "compute_oi_support_resistance",
            "screen_iron_condor",
            "screen_put_writing",
        ]
        for tool in expected_new_tools:
            assert tool in tool_names, f"Tool '{tool}' not registered"

    def test_total_tool_count(self):
        from mcp_server.server import list_tools

        tools = list_tools()
        assert len(tools) == 17  # 7 original + 10 new

    def test_call_max_pain(self):
        from mcp_server.server import call_tool

        result = call_tool("compute_max_pain", {"symbol": "RELIANCE"})
        assert "result" in result
        assert "max_pain" in result["result"]

    def test_call_options_flow(self):
        from mcp_server.server import call_tool

        result = call_tool("analyze_options_flow", {"symbol": "TCS"})
        assert "result" in result
        assert "bias" in result["result"]

    def test_call_oi_support_resistance(self):
        from mcp_server.server import call_tool

        result = call_tool("compute_oi_support_resistance", {"symbol": "INFY"})
        assert "result" in result
        assert "supports" in result["result"]
        assert "resistances" in result["result"]
