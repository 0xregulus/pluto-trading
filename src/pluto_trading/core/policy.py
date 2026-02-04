from __future__ import annotations

from decimal import Decimal, ROUND_DOWN
from typing import Optional

from ..config import IndicatorBiasSettings, Settings
from .ai import PredictionResult
from .indicators import ExternalIndicators
from .models import Decision, DecisionAction


def apply_indicator_bias(
    prediction: PredictionResult,
    indicators: ExternalIndicators,
    settings: Settings,
    *,
    use_external_indicators: Optional[bool] = None,
) -> PredictionResult:
    enabled = settings.use_external_indicators if use_external_indicators is None else use_external_indicators
    if not enabled or prediction.predicted_return == 0.0:
        return prediction
    adjusted = prediction.predicted_return
    bias = settings.indicator_bias
    rsi = indicators.rsi
    if rsi is not None:
        over = bias.rsi_overbought_threshold
        under = bias.rsi_oversold_threshold
        if adjusted > 0 and rsi >= over:
            adjusted *= bias.rsi_dampen_factor
        elif adjusted < 0 and rsi <= under:
            adjusted *= bias.rsi_dampen_factor
        elif adjusted > 0 and rsi <= under:
            adjusted *= bias.rsi_boost_factor
        elif adjusted < 0 and rsi >= over:
            adjusted *= bias.rsi_boost_factor
    macd = indicators.macd
    macd_signal = indicators.macd_signal
    if macd is not None and macd_signal is not None:
        alignment_boost = bias.macd_alignment_boost
        mismatch_dampen = bias.macd_mismatch_dampen
        if adjusted > 0:
            adjusted *= alignment_boost if macd > macd_signal else mismatch_dampen
        elif adjusted < 0:
            adjusted *= alignment_boost if macd < macd_signal else mismatch_dampen
    fg = indicators.fear_greed
    if fg is not None:
        normalized = (fg - 50) / 50.0
        fg_scale = bias.fear_greed_scale
        if adjusted > 0:
            adjusted *= 1 + normalized * fg_scale
        elif adjusted < 0:
            adjusted *= 1 - normalized * fg_scale
    return PredictionResult(predicted_return=adjusted, last_price=prediction.last_price)


def indicator_alignment_factor(
    action: DecisionAction,
    indicators: ExternalIndicators,
    bias: IndicatorBiasSettings,
) -> float:
    factor = 1.0
    rsi = indicators.rsi
    if rsi is not None:
        over = bias.rsi_overbought_threshold
        under = bias.rsi_oversold_threshold
        if action == DecisionAction.BUY:
            if rsi <= under:
                factor *= 1.15
            elif rsi >= over:
                factor *= 0.85
        elif action == DecisionAction.SELL:
            if rsi >= over:
                factor *= 1.15
            elif rsi <= under:
                factor *= 0.85
    hist = indicators.macd_histogram
    if hist is not None:
        bullish = hist > 0
        if (action == DecisionAction.BUY and bullish) or (action == DecisionAction.SELL and not bullish):
            factor *= 1.1
        else:
            factor *= 0.8
    return max(0.5, min(1.6, factor))


def compute_trade_amount(
    decision: Decision,
    *,
    position: Decimal,
    settings: Settings,
    indicators: ExternalIndicators,
    size_share: float = 1.0,
    prediction: Optional[PredictionResult] = None,
    risk_multiplier: Optional[Decimal] = None,
    quantum: Decimal = Decimal("0.00000001"),
) -> Optional[Decimal]:
    action = decision.action
    if action == DecisionAction.HOLD:
        return None
    share = max(0.0, size_share)
    if share <= 0:
        return None
    share_decimal = Decimal(str(min(share, 1.0)))
    trade_unit = (settings.trade_amount * share_decimal).quantize(quantum, rounding=ROUND_DOWN)
    if trade_unit <= Decimal("0"):
        trade_unit = quantum
    if action == DecisionAction.BUY:
        limit = settings.max_position - position
    else:
        limit = position
    if limit <= Decimal("0"):
        return None
    base_amount = min(trade_unit, limit)
    confidence_factor = Decimal(str(0.5 + 0.5 * max(0.0, min(1.0, decision.confidence))))
    indicator_factor = Decimal(str(indicator_alignment_factor(action, indicators, settings.indicator_bias)))
    magnitude_source = prediction.predicted_return if prediction is not None else decision.predicted_return
    magnitude_factor = Decimal("1.0") + Decimal(str(min(0.5, abs(magnitude_source) * 5)))
    scaled_amount = base_amount * confidence_factor * indicator_factor * magnitude_factor
    if risk_multiplier is not None:
        if risk_multiplier <= Decimal("0"):
            return None
        scaled_amount *= risk_multiplier
    scaled_amount = min(scaled_amount, limit)
    scaled_amount = scaled_amount.quantize(quantum, rounding=ROUND_DOWN)
    if scaled_amount <= Decimal("0"):
        return None
    return scaled_amount
