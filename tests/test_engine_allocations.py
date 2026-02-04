from __future__ import annotations

from decimal import Decimal

from pluto_trading.core.ai import PredictionResult
from pluto_trading.core.controllers import ControllerAction, StrategyPipeline
from pluto_trading.core.engine import resolve_weighted_actions
from pluto_trading.core.models import Decision, DecisionAction


def test_resolve_weighted_actions_uses_confidence_power():
    pipeline_high = StrategyPipeline(name="high", predictor=None, controller=None, weight=1.0)
    pipeline_low = StrategyPipeline(name="low", predictor=None, controller=None, weight=2.0)

    decision_high = Decision(
        action=DecisionAction.BUY,
        confidence=0.9,
        target_price=None,
        predicted_return=0.01,
        reason="test",
    )
    decision_low = Decision(
        action=DecisionAction.BUY,
        confidence=0.1,
        target_price=None,
        predicted_return=0.01,
        reason="test",
    )
    prediction = PredictionResult(predicted_return=0.01, last_price=100.0)
    actions = [
        (pipeline_high, ControllerAction(decision_high), prediction),
        (pipeline_low, ControllerAction(decision_low), prediction),
    ]

    weighted = resolve_weighted_actions(actions)
    assert len(weighted) == 2
    shares = {pipeline.name: share for pipeline, _, _, share in weighted}
    total_power = 1.0 * 0.9 + 2.0 * 0.1
    assert abs(shares["high"] - (0.9 / total_power)) < 1e-9
    assert abs(shares["low"] - (0.2 / total_power)) < 1e-9
