from __future__ import annotations

import asyncio
from decimal import Decimal

from pluto_trading.adapters.data_feed import ReplayBalanceFeed, ReplayOrderbookFeed, ReplayTradeFeed
from pluto_trading.adapters.risk import RiskManager, RiskManagerConfig, RiskState
from pluto_trading.bot import TradingBot
from pluto_trading.config import Settings
from pluto_trading.core.ai import PricePredictor
from pluto_trading.core.controllers import AIController, StrategyPipeline
from pluto_trading.core.execution import ExecutionOutcome
from pluto_trading.core.models import Trade
from pluto_trading.core.strategy import AIStrategy
from pluto_trading.adapters.recorder import BalanceSnapshot


class ExecutionAdapterStub:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Decimal]] = []

    def execute(self, decision, amount: Decimal, market_price: Decimal):
        self.calls.append((decision.action.value, amount))
        return ExecutionOutcome(order_id="test", fill_price=market_price, fee=Decimal("0"))


def _make_trades() -> list[Trade]:
    trades: list[Trade] = []
    base_ts = 1_700_000_000_000
    for i in range(60):
        price = Decimal(f"{100 + i * 0.1:.4f}")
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


def test_trading_bot_replay_updates_risk_state():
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
    feed = ReplayTradeFeed(trades, batch_size=5)
    balances = [
        BalanceSnapshot(timestamp=trades[0].timestamp, base=1.0, quote=100.0, equity=200.0),
        BalanceSnapshot(timestamp=trades[20].timestamp, base=1.0, quote=80.0, equity=180.0),
        BalanceSnapshot(timestamp=trades[40].timestamp, base=1.0, quote=60.0, equity=160.0),
    ]
    balance_feed = ReplayBalanceFeed(balances)
    orderbook_feed = ReplayOrderbookFeed()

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

    risk_manager = RiskManager(
        RiskManagerConfig(
            warning_drawdown_pct=0.05,
            hard_drawdown_pct=0.2,
            recovery_cooldown=1.0,
            recovery_factor=0.5,
            trade_reduction_factor=0.5,
        )
    )

    executor = ExecutionAdapterStub()

    bot = TradingBot(
        client=None,
        settings=settings,
        predictor=None,
        strategy=None,
        executor=executor,
        pipelines=[pipeline],
        market_data=None,
        recorder=None,
        notifier=None,
        kill_switch=None,
        risk_manager=risk_manager,
        execution_adapter=executor,
        trade_feed=feed,
        balance_feed=balance_feed,
        orderbook_feed=orderbook_feed,
        ui=None,
    )

    asyncio.run(bot.run())

    assert bot._risk_evaluation is not None
    assert bot._risk_evaluation.state in {RiskState.REDUCED, RiskState.HALTED, RiskState.ACTIVE}
