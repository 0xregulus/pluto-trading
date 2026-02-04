from __future__ import annotations

from decimal import Decimal

from pluto_trading.config import IndicatorBiasSettings, Settings
from pluto_trading.core.models import Decision, DecisionAction
from pluto_trading.core.policy import apply_indicator_bias, compute_trade_amount, indicator_alignment_factor
from pluto_trading.core.ai import PredictionResult
from pluto_trading.core.indicators import ExternalIndicators


def test_apply_indicator_bias_matches_alignment():
    settings = Settings(
        credentials=None,
        pair="BTC_USDC",
        use_external_indicators=True,
    )
    settings.indicator_bias = IndicatorBiasSettings(
        rsi_overbought_threshold=70.0,
        rsi_oversold_threshold=30.0,
        rsi_dampen_factor=0.5,
        rsi_boost_factor=1.2,
        macd_alignment_boost=1.1,
        macd_mismatch_dampen=0.8,
        fear_greed_scale=0.2,
    )
    indicators = ExternalIndicators(
        rsi=25.0,
        macd=2.0,
        macd_signal=1.0,
        macd_histogram=1.0,
        fear_greed=60,
    )
    prediction = PredictionResult(predicted_return=0.01, last_price=100.0)

    adjusted = apply_indicator_bias(prediction, indicators, settings)

    # RSI oversold -> boost, MACD aligned -> boost, FG positive -> boost
    assert adjusted.predicted_return > prediction.predicted_return


def test_indicator_alignment_factor_bounds():
    bias = IndicatorBiasSettings()
    indicators = ExternalIndicators(rsi=10.0, macd_histogram=10.0)

    buy_factor = indicator_alignment_factor(DecisionAction.BUY, indicators, bias)
    sell_factor = indicator_alignment_factor(DecisionAction.SELL, indicators, bias)

    assert 0.5 <= buy_factor <= 1.6
    assert 0.5 <= sell_factor <= 1.6


def test_compute_trade_amount_respects_limits_and_risk():
    settings = Settings(
        credentials=None,
        pair="BTC_USDC",
        trade_amount=Decimal("0.01"),
        max_position=Decimal("0.05"),
    )
    indicators = ExternalIndicators()
    decision = Decision(
        action=DecisionAction.BUY,
        confidence=0.8,
        target_price=None,
        predicted_return=0.02,
        reason="test",
    )

    amount = compute_trade_amount(
        decision,
        position=Decimal("0.00"),
        settings=settings,
        indicators=indicators,
        size_share=1.0,
    )
    assert amount is not None
    assert amount <= settings.max_position

    zeroed = compute_trade_amount(
        decision,
        position=Decimal("0.00"),
        settings=settings,
        indicators=indicators,
        size_share=1.0,
        risk_multiplier=Decimal("0"),
    )
    assert zeroed is None


def test_compute_trade_amount_size_share_and_sell_limit():
    settings = Settings(
        credentials=None,
        pair="BTC_USDC",
        trade_amount=Decimal("0.02"),
        max_position=Decimal("1.0"),
    )
    indicators = ExternalIndicators()
    decision = Decision(
        action=DecisionAction.SELL,
        confidence=0.6,
        target_price=None,
        predicted_return=-0.01,
        reason="test",
    )

    amount = compute_trade_amount(
        decision,
        position=Decimal("0.01"),
        settings=settings,
        indicators=indicators,
        size_share=0.5,
    )
    assert amount is not None
    assert amount <= Decimal("0.01")
