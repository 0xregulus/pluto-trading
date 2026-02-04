from __future__ import annotations

import time
from decimal import Decimal

from pluto_trading.bot import TradingBot, OrderExecutor
from pluto_trading.config import Settings
from pluto_trading.core.ai import PricePredictor
from pluto_trading.core.models import Decision, DecisionAction
from pluto_trading.core.strategy import AIStrategy
from pluto_trading.core.indicators import ExternalIndicators


class DummyExecutor(OrderExecutor):
    async def execute(self, decision: Decision, amount: Decimal, market_price: Decimal) -> str:
        return "dummy"


def _make_bot() -> TradingBot:
    settings = Settings(
        credentials=None,
        pair="BTC_USDC",
        trade_amount=Decimal("0.01"),
        max_position=Decimal("0.2"),
        order_type="market",
        predictor_type="linear",
        lookback_window=8,
        prediction_horizon=3,
        use_external_indicators=False,
        indicator_risk_enabled=True,
    )
    predictor = PricePredictor(
        lookback=settings.lookback_window,
        horizon=settings.prediction_horizon,
        model_type=settings.predictor_type,
        model_params=settings.predictor_model_params(),
    )
    strategy = AIStrategy(settings)
    return TradingBot(
        client=None,
        settings=settings,
        predictor=predictor,
        strategy=strategy,
        executor=DummyExecutor(),
        ui=None,
    )


def test_apply_min_trade_constraints_adjusts_amount():
    bot = _make_bot()
    bot._pair_constraints = {"min_amount": Decimal("0"), "min_value": Decimal("10")}

    decision = Decision(
        action=DecisionAction.BUY,
        confidence=0.5,
        target_price=None,
        predicted_return=0.01,
        reason="test",
    )
    amount = bot._apply_min_trade_constraints(
        Decimal("0.05"),
        action=decision.action,
        decision=decision,
        market_price=Decimal("100"),
    )
    assert amount == Decimal("0.1")


def test_apply_min_trade_constraints_blocks_when_limit_too_low():
    bot = _make_bot()
    bot._pair_constraints = {"min_amount": Decimal("0"), "min_value": Decimal("10")}
    bot.strategy_state.position = Decimal("0.05")

    decision = Decision(
        action=DecisionAction.SELL,
        confidence=0.5,
        target_price=None,
        predicted_return=-0.01,
        reason="test",
    )
    amount = bot._apply_min_trade_constraints(
        Decimal("0.01"),
        action=decision.action,
        decision=decision,
        market_price=Decimal("100"),
    )
    assert amount == Decimal("0")


def test_indicator_soft_stop_triggers_and_blocks():
    bot = _make_bot()
    bot.settings.fear_greed_extreme_low = 20
    bot.settings.macd_hist_extreme = 0.5
    bot._external_indicators = ExternalIndicators(
        macd_histogram=-1.0,
        fear_greed=10,
    )

    assert bot._indicator_soft_stop_blocked(DecisionAction.BUY) is True
    assert bot._soft_stop_reason is not None

    bot._soft_stop_until = time.time() + 60
    assert bot._indicator_soft_stop_blocked(DecisionAction.BUY) is True


def test_min_confidence_blocks_execution_amount():
    bot = _make_bot()
    bot.settings.min_confidence = 0.8

    decision = Decision(
        action=DecisionAction.BUY,
        confidence=0.5,
        target_price=None,
        predicted_return=0.02,
        reason="test",
    )
    amount = bot._determine_amount(
        decision,
        size_share=1.0,
        prediction=None,
        market_price=Decimal("100"),
    )
    assert amount is None


def test_min_confidence_allows_execution_amount():
    bot = _make_bot()
    bot.settings.min_confidence = 0.8

    decision = Decision(
        action=DecisionAction.BUY,
        confidence=0.9,
        target_price=None,
        predicted_return=0.02,
        reason="test",
    )
    amount = bot._determine_amount(
        decision,
        size_share=1.0,
        prediction=None,
        market_price=Decimal("100"),
    )
    assert amount is not None
    assert amount > Decimal("0")
