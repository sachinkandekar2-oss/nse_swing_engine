"""Tests for the OI analysis module."""

import pytest

from oi_analysis import (
    OIClassification,
    classify_oi,
    compute_oi_spurt,
    compute_smart_money_score,
    create_sample_oi_dataframe,
    analyse_oi_data,
    detect_institutional_oi,
)


class TestClassifyOI:
    """Test OI classification logic."""

    def test_long_build_up(self) -> None:
        cls, score = classify_oi(2.0, 5.0)
        assert cls == OIClassification.LONG_BUILD_UP
        assert score == 30

    def test_short_build_up(self) -> None:
        cls, score = classify_oi(-3.0, 5.0)
        assert cls == OIClassification.SHORT_BUILD_UP
        assert score == -30

    def test_short_covering(self) -> None:
        cls, score = classify_oi(2.0, -3.0)
        assert cls == OIClassification.SHORT_COVERING
        assert score == 20

    def test_long_unwinding(self) -> None:
        cls, score = classify_oi(-2.0, -3.0)
        assert cls == OIClassification.LONG_UNWINDING
        assert score == -20

    def test_neutral(self) -> None:
        cls, score = classify_oi(0, 0)
        assert cls == OIClassification.NEUTRAL
        assert score == 0


class TestComputeOISpurt:
    def test_normal_spurt(self) -> None:
        assert compute_oi_spurt(200, 100) == 2.0

    def test_zero_avg(self) -> None:
        assert compute_oi_spurt(200, 0) == 0.0


class TestSmartMoneyScore:
    def test_range(self) -> None:
        score = compute_smart_money_score(80, 70, 60, 50)
        assert 0 <= score <= 100

    def test_max_clamp(self) -> None:
        score = compute_smart_money_score(200, 200, 200, 200)
        assert score == 100

    def test_min_clamp(self) -> None:
        score = compute_smart_money_score(-50, -50, -50, -50)
        assert score == 0


class TestDetectInstitutionalOI:
    def test_institutional_long(self) -> None:
        result = detect_institutional_oi(2.5, 3.0)
        assert result == "INSTITUTIONAL_LONG"

    def test_institutional_short(self) -> None:
        result = detect_institutional_oi(2.5, -3.0)
        assert result == "INSTITUTIONAL_SHORT"

    def test_no_signal(self) -> None:
        result = detect_institutional_oi(1.5, 1.0)
        assert result is None


class TestAnalyseOIData:
    def test_sample_data_analysis(self) -> None:
        df = create_sample_oi_dataframe()
        result = analyse_oi_data(df)
        assert "OI_Classification" in result.columns
        assert "OI_Score" in result.columns
        assert "PCR" in result.columns
        assert len(result) == len(df)
