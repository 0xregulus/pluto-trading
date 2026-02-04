from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from pluto_trading.config import Settings
from pluto_trading.core.ai import IndicatorFeatureSnapshot, PricePredictor
from pluto_trading.core.controllers import AIController, StrategyPipeline
from pluto_trading.core.engine import evaluate_trades
from pluto_trading.core.execution import build_execution_outcome
from pluto_trading.core.indicators import ExternalIndicators
from pluto_trading.core.models import DecisionAction, Trade
from pluto_trading.core.policy import compute_trade_amount
from pluto_trading.core.strategy import AIStrategy


@dataclass
class ReplayRun:
    decisions: list[tuple[str, float, float, str | None]]
    final_position: Decimal
    fees_paid: Decimal
    stats_summary: str


def _make_trades(count: int = 80) -> list[Trade]:
    trades: list[Trade] = []
    base_ts = 1_700_000_000_000
    for i in range(count):
        drift = i * 0.07
        wiggle = (i % 5 - 2) * 0.03
        price = Decimal(f"{100 + drift + wiggle:.4f}")
        trades.append(
            Trade(
                id=f"t{i}",
                price=price,
                amount=Decimal("0.01"),
                timestamp=base_ts + i * 1000,
                taker_side="buy" if i % 2 == 0 else "sell",
            )
        )
    return trades


def _run_replay(trades: list[Trade], settings: Settings) -> ReplayRun:
    predictor = PricePredictor(
        lookback=settings.lookback_window,
        horizon=settings.prediction_horizon,
        model_type=settings.predictor_type,
        model_params=settings.predictor_model_params(),
    )
    strategy = AIStrategy(settings)
    pipeline = StrategyPipeline(
        name="default",
        predictor=predictor,
        controller=AIController(strategy),
        weight=1.0,
    )
    pipelines = [pipeline]
    indicators = ExternalIndicators()
    context = IndicatorFeatureSnapshot(rsi=None, macd_histogram=None, fear_greed=None)

    decisions: list[tuple[str, float, float, str | None]] = []
    fees_paid = Decimal("0")
    position = Decimal("0")
    quote_balance = Decimal("10000")
    last_price = trades[0].price if trades else Decimal("0")
    stats = {"orders": 0, "buys": 0, "sells": 0}

    for trade in trades:
        evaluation = evaluate_trades(
            [trade],
            pipelines=pipelines,
            indicator_context=context,
            external_indicators=indicators,
            settings=settings,
        )
        prediction = evaluation.primary_prediction
        if not prediction or not evaluation.weighted_actions:
            last_price = trade.price
            continue
        for _, action, weighted_prediction, allocation in evaluation.weighted_actions:
            decision = action.decision
            decisions.append(
                (
                    decision.action.value,
                    round(decision.predicted_return, 8),
                    round(decision.confidence, 6),
                    f"{decision.target_price:.8f}" if decision.target_price else None,
                )
            )
            amount = compute_trade_amount(
                decision,
                position=position,
                settings=settings,
                indicators=indicators,
                size_share=allocation,
                prediction=weighted_prediction,
            )
            if amount is None:
                continue
            outcome = build_execution_outcome(
                settings,
                order_id="replay",
                decision=decision,
                amount=amount,
                market_price=Decimal(str(weighted_prediction.last_price)),
            )
            fees_paid += outcome.fee
            stats["orders"] += 1
            if decision.action == DecisionAction.BUY:
                stats["buys"] += 1
                quote_balance -= outcome.fill_price * amount + outcome.fee
                position += amount
            elif decision.action == DecisionAction.SELL:
                stats["sells"] += 1
                quote_balance += outcome.fill_price * amount - outcome.fee
                position -= amount
        last_price = trade.price

    equity = quote_balance + position * last_price
    stats_summary = (
        f"orders={stats['orders']} buys={stats['buys']} sells={stats['sells']} "
        f"fees={fees_paid:.8f} position={position:.8f} equity={equity:.4f}"
    )
    return ReplayRun(
        decisions=decisions,
        final_position=position,
        fees_paid=fees_paid,
        stats_summary=stats_summary,
    )


def test_replay_drift_is_stable():
    settings = Settings(
        credentials=None,
        pair="BTC_USDC",
        trade_amount=Decimal("0.01"),
        max_position=Decimal("0.2"),
        order_type="market",
        predictor_type="linear",
        lookback_window=16,
        prediction_horizon=6,
        use_external_indicators=False,
        indicator_risk_enabled=False,
        recorder_enabled=False,
        notifier_enabled=False,
    )
    trades = _make_trades()
    run_a = _run_replay(trades, settings)
    run_b = _run_replay(trades, settings)

    assert run_a.decisions == run_b.decisions
    assert run_a.final_position == run_b.final_position
    assert run_a.fees_paid == run_b.fees_paid
    assert run_a.stats_summary == run_b.stats_summary
