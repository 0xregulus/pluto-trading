from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, ROUND_DOWN, InvalidOperation
from pathlib import Path
from typing import Any, Deque, Iterable, List, Optional

import httpx

from .core.ai import IndicatorFeatureSnapshot, PredictionResult, PricePredictor
from .adapters.checksums import orderbook_checksum
from .adapters.client import MissingCredentialsError, RipioClient, RipioAPIError, trades_from_payload
from .adapters.data_feed import BalanceFeed, LiveTradeFeed, OrderbookFeed, TradeFeed
from .adapters.recorder import BalanceSnapshot
from .config import Settings
from .core.controllers import AIController, BaseController, ControllerAction, StrategyPipeline
from .core.indicators import ExternalIndicators, compute_macd, compute_rsi, fetch_fear_greed
from .core.market_data import MarketDataProvider
from .core.models import Decision, DecisionAction, OrderDraft, OrderSide, Trade
from .adapters.notifier import NotifierBase
from .adapters.recorder import MarketRecorder
from .adapters.risk import KillSwitch, RiskEvaluation, RiskManager, RiskState
from .adapters.streaming import OrderBookWebsocketStream, TradeWebsocketStream, PrivateWebsocketStream
from .core.engine import evaluate_trades
from .core.loop import EngineLoop
from .core.execution import ExecutionAdapter, build_execution_outcome, execute_with_adapter
from .core.policy import compute_trade_amount
from .core.strategy import AIStrategy, StrategyState
from .interfaces.ui import RuntimeUI

LOG = logging.getLogger(__name__)


class OrderExecutor:
    async def execute(self, decision: Decision, amount: Decimal, market_price: Decimal) -> str:  # pragma: no cover - protocol
        raise NotImplementedError


class LiveOrderExecutor(OrderExecutor):
    def __init__(self, client: RipioClient, settings: Settings) -> None:
        self.client = client
        self.settings = settings

    async def execute(self, decision: Decision, amount: Decimal, market_price: Decimal) -> str:
        order_type = self.settings.order_type
        price = decision.target_price or market_price
        draft = OrderDraft(
            pair=self.settings.pair,
            side=OrderSide(decision.action.value),
            type=order_type,
            amount=amount,
            price=price if order_type == "limit" else None,
        )
        response = await self.client.create_order(draft)
        order_id = response.get("id", "unknown")
        LOG.info(
            "Submitted %s order %s amount=%s price=%s prediction=%.6f",
            decision.action.value,
            order_id,
            amount,
            price,
            decision.predicted_return,
        )
        return str(order_id)


class PaperOrderExecutor(OrderExecutor):
    async def execute(self, decision: Decision, amount: Decimal, market_price: Decimal) -> str:
        LOG.info(
            "Paper trade %s amount=%s at price=%s (pred=%.6f)",
            decision.action.value,
            amount,
            market_price if decision.target_price is None else decision.target_price,
            decision.predicted_return,
        )
        return "paper-trade"


class LiveExecutionAdapter:
    def __init__(self, executor: OrderExecutor, settings: Settings) -> None:
        self.executor = executor
        self.settings = settings

    async def execute(
        self,
        decision: Decision,
        amount: Decimal,
        market_price: Decimal,
    ):
        order_id = await self.executor.execute(decision, amount, market_price)
        return build_execution_outcome(
            self.settings,
            order_id=order_id,
            decision=decision,
            amount=amount,
            market_price=market_price,
        )


@dataclass
class TradingState:
    position: Decimal = Decimal("0")


class TradingBot:
    """Coordinates data ingestion, predictions, and order placement."""

    def __init__(
        self,
        *,
        client: RipioClient,
        settings: Settings,
        predictor: Optional[PricePredictor] = None,
        strategy: Optional[AIStrategy] = None,
        executor: OrderExecutor,
        controller: Optional[BaseController] = None,
        pipelines: Optional[List[StrategyPipeline]] = None,
        market_data: Optional[MarketDataProvider] = None,
        recorder: Optional[MarketRecorder] = None,
        notifier: Optional[NotifierBase] = None,
        kill_switch: Optional[KillSwitch] = None,
        risk_manager: Optional[RiskManager] = None,
        execution_adapter: Optional[ExecutionAdapter] = None,
        trade_feed: Optional[TradeFeed] = None,
        balance_feed: Optional[BalanceFeed] = None,
        orderbook_feed: Optional[OrderbookFeed] = None,
        ui: Optional[RuntimeUI] = None,
    ) -> None:
        self.client = client
        self.settings = settings
        self.executor = executor
        self.execution_adapter = execution_adapter or LiveExecutionAdapter(executor, settings)
        self.balance_feed = balance_feed
        self.orderbook_feed = orderbook_feed
        self.market_data = market_data
        self.recorder = recorder
        self.notifier = notifier
        self.kill_switch = kill_switch
        self.risk_manager = risk_manager
        self.ui = ui
        self.state = StrategyState(position=Decimal("0"))
        self._warmup_logged = False
        self._rest_cursor: Optional[str] = None
        self._running = True
        self._trades_processed = 0
        self._orders_submitted = 0
        self._recent_trades: Deque[dict[str, str]] = deque(maxlen=max(1, settings.trade_history_length))
        self._orderbook: dict[str, list[tuple[str, str]]] = {"bids": [], "asks": []}
        self._last_orderbook_refresh: float = 0.0
        self._fees_paid: Decimal = Decimal("0")
        self._initial_equity: Optional[Decimal] = None
        self._last_market_price: Optional[Decimal] = None
        executed_history = max(1, self.settings.my_trades_history)
        self._executed_trades: Deque[dict[str, str]] = deque(maxlen=executed_history)
        self._open_orders: list[dict[str, str]] = []
        self._last_open_orders_refresh: float = 0.0
        self._last_fee_refresh: float = 0.0
        self._last_my_trades_refresh: float = 0.0
        base_currency = self.settings.base_currency
        quote_currency = self.settings.quote_currency
        self._balances: dict[str, Decimal] = {
            base_currency: Decimal("0"),
            quote_currency: Decimal("0"),
        }
        self._balances_available: dict[str, Decimal] = {
            base_currency: Decimal("0"),
            quote_currency: Decimal("0"),
        }
        self._balances_locked: dict[str, Decimal] = {
            base_currency: Decimal("0"),
            quote_currency: Decimal("0"),
        }
        self._last_balance_refresh: float = 0.0
        self._orderbook_checksum: Optional[str] = None
        self._orderbook_task: Optional[asyncio.Task[None]] = None
        self._trade_feed: Optional[TradeFeed] = None
        self._orderbook_stream_instance: Optional[OrderBookWebsocketStream] = None
        self._user_stream: Optional[PrivateWebsocketStream] = None
        self._user_stream_task: Optional[asyncio.Task[None]] = None
        self._equity_history: Deque[float] = deque(maxlen=200)
        self._external_indicators = ExternalIndicators()
        self._last_indicator_refresh: float = 0.0
        self._indicator_session: Optional[httpx.AsyncClient] = None
        self._soft_stop_until: float = 0.0
        self._soft_stop_reason: Optional[str] = None
        self._risk_evaluation: Optional[RiskEvaluation] = None
        intervals = list(self.settings.candle_intervals)
        self._primary_candle_interval: Optional[int] = intervals[0] if intervals else None
        self._pair_constraints: dict[str, Decimal] = {}
        self._snapshot_path = (
            Path(self.settings.state_snapshot_path)
            if self.settings.state_snapshot_path
            else self.settings.recorder_path.with_suffix(".state.json")
        )
        self._trade_feed = trade_feed or LiveTradeFeed(client, settings)
        if pipelines:
            self.pipelines = pipelines
        else:
            if predictor is None or strategy is None:
                raise ValueError("predictor and strategy required when pipelines are not provided")
            base_controller = controller or AIController(strategy)
            self.pipelines = [
                StrategyPipeline(
                    name="default",
                    predictor=predictor,
                    controller=base_controller,
                    weight=1.0,
                )
            ]

    async def run(self) -> None:
        if self.notifier:
            self.notifier.start()
        if self.ui:
            self.ui.start()
            self._update_ui(status="Initializing")
        LOG.info(
            "Starting trading loop for %s (paper=%s, websocket=%s)",
            self.settings.pair,
            self.settings.paper_trading,
            self.settings.use_websocket,
        )
        trade_feed = self._trade_feed
        is_live = trade_feed.is_live() if trade_feed else True
        orderbook_stream: Optional[OrderBookWebsocketStream] = None
        try:
            await self._restore_state()
            if is_live:
                await self._load_pair_constraints()
                await self._warm_history()
                await self._maybe_refresh_balances(force=True)
                await self._maybe_refresh_indicators(force=True)
                await self._maybe_refresh_my_trades(force=True)
                await self._maybe_refresh_open_orders(force=True)
                await self._maybe_refresh_trading_fees(force=True)
            if trade_feed:
                await trade_feed.start()
            if is_live and self.settings.use_websocket and isinstance(trade_feed, LiveTradeFeed):
                orderbook_stream = OrderBookWebsocketStream(
                    pair=self.settings.pair,
                    url=self.settings.websocket_url,
                    ping_interval=self.settings.websocket_ping_interval,
                    reconnect_delay=self.settings.websocket_reconnect_delay,
                )
                self._orderbook_stream_instance = orderbook_stream
                await orderbook_stream.start()
                self._orderbook_task = asyncio.create_task(
                    self._consume_orderbook_stream(orderbook_stream),
                    name="orderbook-consumer",
                )
            if self.settings.credentials and self.settings.use_private_websocket:
                self._user_stream = PrivateWebsocketStream(
                    url=self.settings.websocket_url,
                    api_token=self.settings.credentials.api_token,
                    api_secret=self.settings.credentials.api_secret,
                    topics=["order_status", "balance", "user_trades"],
                    ping_interval=self.settings.websocket_ping_interval,
                    reconnect_delay=self.settings.websocket_reconnect_delay,
                )
                await self._user_stream.start()
                self._user_stream_task = asyncio.create_task(
                    self._consume_private_stream(),
                    name="private-consumer",
                )

            async def _refresh_live() -> None:
                if not orderbook_stream:
                    await self._maybe_refresh_orderbook()
                await self._maybe_refresh_balances()
                await self._maybe_refresh_my_trades()
                await self._maybe_refresh_indicators()
                await self._maybe_refresh_open_orders()
                await self._maybe_refresh_trading_fees()

            async def _on_idle(done: bool) -> None:
                if done:
                    self._update_ui(status="Replay complete")
                    self._running = False
                    return
                self._update_ui(status="Waiting for trades")

            async def _on_api_error(exc: Exception) -> None:
                LOG.error("API error: %s", exc)
                await asyncio.sleep(self.settings.poll_interval)

            async def _on_credentials_error(exc: Exception) -> None:
                LOG.error(str(exc))
                await asyncio.sleep(self.settings.poll_interval)

            async def _on_unexpected_error(exc: Exception) -> None:
                LOG.exception("Unexpected error while processing trades: %s", exc)

            loop = EngineLoop(
                trade_feed=trade_feed,
                poll_interval=self.settings.poll_interval,
                is_live=is_live,
                should_continue=lambda: self._running,
                process_trades=self._process_trades,
                refresh_live=_refresh_live,
                on_idle=_on_idle,
                on_api_error=_on_api_error,
                on_credentials_error=_on_credentials_error,
                on_unexpected_error=_on_unexpected_error,
                api_error_type=RipioAPIError,
                credentials_error_type=MissingCredentialsError,
            )
            await loop.run()
        finally:
            if trade_feed:
                await trade_feed.stop()
            if orderbook_stream:
                await orderbook_stream.stop()
                self._orderbook_stream_instance = None
            if self._orderbook_task:
                self._orderbook_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._orderbook_task
                self._orderbook_task = None
            if self._user_stream_task:
                self._user_stream_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._user_stream_task
                self._user_stream_task = None
            if self._user_stream:
                await self._user_stream.stop()
                self._user_stream = None
            if self.notifier:
                await self.notifier.stop()
            if self.ui:
                await self.ui.stop()
            if self._indicator_session:
                await self._indicator_session.aclose()
                self._indicator_session = None
            await self._snapshot_state()

    async def _warm_history(self) -> None:
        try:
            payload = await self.client.get_public_trades(
                self.settings.pair,
                page_size=max(self.settings.lookback_window * 3, 200),
            )
        except RipioAPIError:
            raise
        trades = trades_from_payload(payload)
        self._rest_cursor = payload.get("nc")
        if trades:
            context = self._indicator_snapshot()
            for pipeline in self.pipelines:
                pipeline.predictor.ingest(trades, context=context)
            if self.market_data:
                self.market_data.ingest_trades(trades)
            if self.recorder:
                await self.recorder.record_trades(trades)
            self._trades_processed += len(trades)
            self._record_trade_history(trades)
            self._update_initial_equity()
            self._update_ui(status="Warming up")
            LOG.info("Bootstrapped predictor with %s historical trades", len(trades))

    async def _next_trades(
        self, trade_stream: Optional[TradeWebsocketStream]
    ) -> list[Trade]:
        if trade_stream:
            return await trade_stream.next_batch(self.settings.poll_interval)
        payload = await self.client.get_public_trades(
            self.settings.pair,
            page_size=max(self.settings.lookback_window, 200),
            cursor=self._rest_cursor,
        )
        self._rest_cursor = payload.get("nc")
        return trades_from_payload(payload)

    async def _load_pair_constraints(self) -> None:
        try:
            pairs = await self.client.get_public_pairs()
        except RipioAPIError as exc:
            LOG.warning("Failed to fetch pair metadata: %s", exc)
            return
        target = next((pair for pair in pairs if pair.get("symbol") == self.settings.pair), None)
        if not target:
            LOG.warning("Pair metadata for %s not found; min trade enforcement disabled", self.settings.pair)
            return
        min_amount = Decimal(str(target.get("min_amount", "0") or "0"))
        min_value = Decimal(str(target.get("min_value", "0") or "0"))
        self._pair_constraints = {
            "min_amount": min_amount,
            "min_value": min_value,
        }
        self._update_ui(min_trade_amount=min_amount, min_trade_value=min_value)
        LOG.info(
            "Loaded pair constraints for %s: min_amount=%s, min_value=%s",
            self.settings.pair,
            min_amount,
            min_value,
        )

    async def _process_trades(self, trades: list[Trade]) -> None:
        if not trades:
            return
        self._trades_processed += len(trades)
        if self.balance_feed:
            latest_ts = trades[-1].timestamp
            snapshot = self.balance_feed.snapshot_for(latest_ts)
            if snapshot:
                self._apply_balance_snapshot(snapshot)
        if self.orderbook_feed:
            latest_ts = trades[-1].timestamp
            snapshot = self.orderbook_feed.snapshot_for(latest_ts)
            if snapshot is not None:
                self._apply_orderbook_snapshot(snapshot)
        context = self._indicator_snapshot()
        evaluation = evaluate_trades(
            trades,
            pipelines=self.pipelines,
            indicator_context=context,
            external_indicators=self._external_indicators,
            settings=self.settings,
        )
        primary_prediction = evaluation.primary_prediction
        if self.market_data:
            self.market_data.ingest_trades(trades)
        if self.recorder:
            await self.recorder.record_trades(trades)
        self._record_trade_history(trades)
        # Mark price must not depend on the UI being enabled; risk evaluation needs it.
        self._last_market_price = trades[-1].price
        self._refresh_risk_evaluation()
        if not primary_prediction:
            self._log_warmup(len(trades))
            return

        market_price = Decimal(str(primary_prediction.last_price))
        self._update_ui(
            status="Evaluating signal",
            last_price=market_price,
            prediction_value=primary_prediction.predicted_return,
        )
        weighted_actions = evaluation.weighted_actions
        pipeline_votes = evaluation.pipeline_votes
        if self._risk_evaluation and self._risk_evaluation.state == RiskState.HALTED:
            reason = self._risk_evaluation.reason or "drawdown limit"
            LOG.warning("Risk manager halt: %s", reason)
            self._update_ui(
                status=f"Risk halt: {reason}",
                last_price=market_price,
                prediction_value=primary_prediction.predicted_return,
                pipeline_votes=pipeline_votes,
            )
        elif not weighted_actions:
            self._update_ui(
                status="Holding",
                last_price=market_price,
                prediction_value=primary_prediction.predicted_return,
                prediction_action="hold",
                prediction_confidence=0.0,
                pipeline_votes=pipeline_votes,
            )
        else:
            direction_label = weighted_actions[0][1].decision.action.value
            combined_prediction = sum(
                prediction.predicted_return * allocation for _, _, prediction, allocation in weighted_actions
            )
            combined_confidence = sum(
                action.decision.confidence * allocation for _, action, _, allocation in weighted_actions
            )
            self._update_ui(
                status=f"{direction_label.title()} vote",
                last_price=market_price,
                prediction_value=combined_prediction,
                prediction_action=direction_label,
                prediction_confidence=combined_confidence,
                pipeline_votes=pipeline_votes,
            )
            for pipeline, action, prediction, allocation in weighted_actions:
                await self._execute_action(
                    pipeline,
                    action,
                    Decimal(str(prediction.last_price)),
                    prediction=prediction,
                    size_share=allocation,
                )

        if self.kill_switch and self.market_data:
            triggered = await self.kill_switch.evaluate(self.market_data, fees_paid=self._fees_paid)
            if triggered:
                self._update_ui(status="Kill switch triggered")
                LOG.warning("Kill switch triggered. Halting trading loop.")
                self._running = False

    def _log_warmup(self, trade_count: int) -> None:
        if self._warmup_logged:
            return
        LOG.info(
            "Model warming up (need %s trades, currently %s)",
            self.settings.lookback_window,
            trade_count,
        )
        self._warmup_logged = True
        self._update_ui(status="Warming up")

    def _indicator_snapshot(self) -> IndicatorFeatureSnapshot:
        indicators = self._external_indicators
        fear_greed = float(indicators.fear_greed) if indicators.fear_greed is not None else None
        return IndicatorFeatureSnapshot(
            rsi=indicators.rsi,
            macd_histogram=indicators.macd_histogram,
            fear_greed=fear_greed,
        )

    def _trigger_soft_stop(self, reason: str) -> None:
        self._soft_stop_until = time.time() + max(5.0, self.settings.indicator_soft_stop_cooldown)
        self._soft_stop_reason = reason
        LOG.warning("Indicator soft stop engaged: %s", reason)

    def _indicator_soft_stop_blocked(self, action: DecisionAction) -> bool:
        if not self.settings.indicator_risk_enabled:
            return False
        now = time.time()
        if now >= self._soft_stop_until:
            self._soft_stop_reason = None
        else:
            return True
        indicators = self._external_indicators
        hist = indicators.macd_histogram
        fg = indicators.fear_greed
        hist_threshold = self.settings.macd_hist_extreme
        if hist is None or fg is None or hist_threshold <= 0:
            return False
        if action == DecisionAction.BUY:
            if fg <= self.settings.fear_greed_extreme_low and hist <= -abs(hist_threshold):
                self._trigger_soft_stop("Bearish stress detected")
                return True
        elif action == DecisionAction.SELL:
            if fg >= self.settings.fear_greed_extreme_high and hist >= abs(hist_threshold):
                self._trigger_soft_stop("Bullish blow-off detected")
                return True
        return False

    async def _execute_action(
        self,
        pipeline: StrategyPipeline,
        action: ControllerAction,
        market_price: Decimal,
        *,
        prediction: Optional[PredictionResult] = None,
        size_share: float = 1.0,
    ) -> None:
        decision = action.decision
        prediction_value = prediction.predicted_return if prediction else None
        if self._indicator_soft_stop_blocked(decision.action):
            LOG.debug(
                "Indicator soft stop prevented %s action (%s)",
                decision.action.value,
                self._soft_stop_reason or "cooldown",
            )
            self._update_ui(status="Soft stop active")
            return
        amount = self._determine_amount(
            decision,
            size_share=size_share,
            prediction=prediction,
            market_price=market_price,
            risk_multiplier=self._risk_trade_multiplier(),
        )
        if amount is None:
            LOG.debug("Risk controls prevented %s", decision.action.value)
            self._update_ui(status="Risk gate blocked action")
            return

        if self.settings.order_type == "limit":
            await self._cancel_open_orders(reason=f"{decision.action.value} signal")

        try:
            outcome = await execute_with_adapter(
                self.execution_adapter,
                decision=decision,
                amount=amount,
                market_price=market_price,
            )
        except RipioAPIError as exc:
            reason = exc.payload.get("message") if exc.payload else str(exc)
            LOG.warning(
                "Order rejected (%s) due to API error: %s",
                decision.action.value,
                reason,
            )
            self._update_ui(
                status=f"Order rejected: {reason}",
                last_price=decision.target_price or market_price,
                prediction_action=decision.action.value,
                prediction_confidence=decision.confidence,
                prediction_value=prediction_value,
            )
            if self.notifier:
                self.notifier.notify(
                    f"[{pipeline.name}] Order rejected ({decision.action.value}) - {reason}"
                )
            return
        self._fees_paid += outcome.fee
        self._apply_fill(decision.action, amount)
        self._apply_pipeline_fill(pipeline, decision.action, amount)
        self._orders_submitted += 1
        LOG.info(
            "Decision %s executed id=%s position=%s",
            decision.action.value,
            outcome.order_id,
            self.strategy_state.position,
        )
        self._update_ui(
            status=f"{decision.action.value.title()} submitted",
            last_price=outcome.fill_price,
            prediction_action=decision.action.value,
            prediction_confidence=decision.confidence,
            prediction_value=prediction_value,
        )
        if self.notifier:
            self.notifier.notify(
                f"[{pipeline.name}] Executed {decision.action.value} order {outcome.order_id} amount={amount} "
                f"price={outcome.fill_price}"
            )
        self._executed_trades.append(
            {
                "id": outcome.order_id,
                "side": decision.action.value.upper(),
                "price": f"{outcome.fill_price:.2f}",
                "amount": f"{amount:.6f}",
                "type": self.settings.order_type.upper(),
                "time": datetime.utcnow().strftime("%H:%M:%S"),
                "controller": pipeline.name,
            }
        )

    def _update_ui(
        self,
        *,
        status: Optional[str] = None,
        last_price: Optional[Decimal] = None,
        prediction_value: Optional[float] = None,
        prediction_action: Optional[str] = None,
        prediction_confidence: Optional[float] = None,
        pipeline_votes: Optional[list[dict[str, object]]] = None,
        min_trade_amount: Optional[Decimal] = None,
        min_trade_value: Optional[Decimal] = None,
        open_orders: Optional[list[dict[str, str]]] = None,
        maker_fee_rate: Optional[Decimal] = None,
        taker_fee_rate: Optional[Decimal] = None,
        ws_health: Optional[dict[str, dict[str, Any]]] = None,
        base_balance: Optional[Decimal] = None,
        quote_balance: Optional[Decimal] = None,
        base_balance_available: Optional[Decimal] = None,
        base_balance_locked: Optional[Decimal] = None,
        quote_balance_available: Optional[Decimal] = None,
        quote_balance_locked: Optional[Decimal] = None,
    ) -> None:
        if not self.ui:
            return
        base_currency = self.settings.base_currency
        quote_currency = self.settings.quote_currency
        payload = {
            "position": self.strategy_state.position,
            "trades_processed": self._trades_processed,
            "orders": self._orders_submitted,
            "base_balance": self._balances.get(base_currency, Decimal("0")),
            "base_balance_available": self._balances_available.get(base_currency, Decimal("0")),
            "base_balance_locked": self._balances_locked.get(base_currency, Decimal("0")),
            "quote_balance": self._balances.get(quote_currency, Decimal("0")),
            "quote_balance_available": self._balances_available.get(quote_currency, Decimal("0")),
            "quote_balance_locked": self._balances_locked.get(quote_currency, Decimal("0")),
        }
        if base_balance is not None:
            payload["base_balance"] = base_balance
        if base_balance_available is not None:
            payload["base_balance_available"] = base_balance_available
        if base_balance_locked is not None:
            payload["base_balance_locked"] = base_balance_locked
        if quote_balance is not None:
            payload["quote_balance"] = quote_balance
        if quote_balance_available is not None:
            payload["quote_balance_available"] = quote_balance_available
        if quote_balance_locked is not None:
            payload["quote_balance_locked"] = quote_balance_locked
        if last_price is not None:
            payload["last_price"] = last_price
            self._last_market_price = last_price
        if status:
            payload["status"] = status
        if prediction_value is not None:
            payload["prediction_value"] = prediction_value
        if prediction_action is not None:
            payload["prediction_action"] = prediction_action
        if prediction_confidence is not None:
            payload["prediction_confidence"] = prediction_confidence
        if min_trade_amount is not None:
            payload["min_trade_amount"] = min_trade_amount
        elif self._pair_constraints:
            payload.setdefault("min_trade_amount", self._pair_constraints.get("min_amount"))
        if min_trade_value is not None:
            payload["min_trade_value"] = min_trade_value
        elif self._pair_constraints:
            payload.setdefault("min_trade_value", self._pair_constraints.get("min_value"))
        if pipeline_votes is not None:
            payload["pipeline_votes"] = pipeline_votes
        if open_orders is not None:
            payload["open_orders"] = open_orders
        elif hasattr(self, "_open_orders"):
            payload.setdefault("open_orders", list(self._open_orders))
        if maker_fee_rate is not None:
            payload["maker_fee_rate"] = maker_fee_rate
        if taker_fee_rate is not None:
            payload["taker_fee_rate"] = taker_fee_rate
        if ws_health is None:
            ws_health = self._ws_health_snapshot()
        payload["ws_health"] = ws_health
        payload["recent_trades"] = list(self._recent_trades)
        payload["orderbook"] = self._orderbook
        payload["orderbook_checksum"] = self._orderbook_checksum
        payload["executed_trades"] = list(self._executed_trades)
        payload["open_positions"] = self._collect_open_positions()
        payload["indicator_rsi"] = self._external_indicators.rsi
        payload["indicator_macd"] = self._external_indicators.macd
        payload["indicator_macd_signal"] = self._external_indicators.macd_signal
        payload["indicator_macd_histogram"] = self._external_indicators.macd_histogram
        payload["fear_greed_index"] = self._external_indicators.fear_greed
        payload["fear_greed_history"] = self._external_indicators.fear_greed_history
        payload["indicators_updated_at"] = (
            self._external_indicators.updated_at if self._external_indicators.updated_at else None
        )
        now = time.time()
        if self.settings.indicator_risk_enabled and now < self._soft_stop_until:
            payload["soft_stop_until"] = self._soft_stop_until
            payload["soft_stop_reason"] = self._soft_stop_reason
        else:
            payload["soft_stop_until"] = None
            payload["soft_stop_reason"] = None
        if self.market_data and self._primary_candle_interval is not None:
            candles = self.market_data.candles(self._primary_candle_interval)
            payload["candle_history"] = [
                {
                    "open": candle.open,
                    "high": candle.high,
                    "low": candle.low,
                    "close": candle.close,
                }
                for candle in candles[-120:]
            ]
        equity = self._estimate_equity()
        if equity is not None:
            payload["equity"] = equity
            self._equity_history.append(float(equity))
            payload["equity_history"] = list(self._equity_history)
            if self._initial_equity is not None:
                payload["pnl"] = equity - self._initial_equity
        else:
            payload["equity_history"] = list(self._equity_history)
        if self._risk_evaluation:
            payload["risk_state"] = self._risk_evaluation.state.value
            payload["risk_drawdown"] = self._risk_evaluation.drawdown_pct
            payload["risk_cooldown"] = (
                self._risk_evaluation.cooldown_remaining if self._risk_evaluation.cooldown_remaining > 0 else None
            )
            payload["risk_reason"] = self._risk_evaluation.reason
        else:
            payload["risk_state"] = "inactive"
            payload["risk_drawdown"] = 0.0
            payload["risk_cooldown"] = None
            payload["risk_reason"] = None
        self.ui.update(**payload)

    def _collect_open_positions(self) -> list[dict[str, str]]:
        mark_price = self._last_market_price
        positions: list[dict[str, str]] = []
        for pipeline in self.pipelines:
            size = pipeline.state.position
            if size == 0:
                continue
            positions.append(self._format_position_record(pipeline.name, size, mark_price))
        if not positions and self.strategy_state.position != 0:
            positions.append(self._format_position_record("global", self.strategy_state.position, mark_price))
        return positions

    def _format_position_record(
        self,
        label: str,
        size: Decimal,
        mark_price: Optional[Decimal],
    ) -> dict[str, str]:
        notional: Optional[Decimal] = None
        if mark_price is not None:
            notional = size * mark_price
        return {
            "controller": label,
            "pair": self.settings.pair,
            "side": "LONG" if size >= 0 else "SHORT",
            "amount": f"{abs(size):.6f}",
            "mark_price": f"{mark_price:.2f}" if mark_price is not None else "-",
            "notional": f"{abs(notional):.2f}" if notional is not None else "-",
        }

    def _record_trade_history(self, trades: list[Trade]) -> None:
        for trade in trades:
            ts = datetime.fromtimestamp(trade.timestamp / 1000).strftime("%H:%M:%S")
            self._recent_trades.append(
                {
                    "price": f"{trade.price:.2f}",
                    "amount": f"{trade.amount:.6f}",
                    "side": (trade.taker_side or "unknown").upper(),
                    "time": ts,
                }
            )

    async def _maybe_refresh_orderbook(self) -> None:
        if not self.settings.credentials:
            return
        if (time.time() - self._last_orderbook_refresh) < self.settings.orderbook_refresh_interval:
            return
        try:
            book = await self.client.get_order_book(
                self.settings.pair,
                level=2,
                depth=self.settings.orderbook_levels,
            )
        except RipioAPIError as exc:
            LOG.debug("Orderbook refresh failed: %s", exc)
            return
        data = book.get("data", book)
        self._apply_orderbook_snapshot(data)

    async def _maybe_refresh_balances(self, *, force: bool = False) -> None:
        if not self.settings.credentials:
            return
        if not force and (time.time() - self._last_balance_refresh) < self.settings.orderbook_refresh_interval:
            return
        try:
            currency_filter = ",".join({self.settings.base_currency, self.settings.quote_currency})
            balances = await self.client.get_balances(currency_code=currency_filter)
        except (RipioAPIError, MissingCredentialsError) as exc:
            LOG.debug("Balance refresh failed: %s", exc)
            return
        totals: dict[str, Decimal] = {}
        available: dict[str, Decimal] = {}
        locked: dict[str, Decimal] = {}
        for bal in balances:
            currency = bal.currency.upper()
            totals[currency] = bal.available + bal.locked
            available[currency] = bal.available
            locked[currency] = bal.locked
        self._balances.update(totals)
        self._balances_available.update(available)
        self._balances_locked.update(locked)
        self._last_balance_refresh = time.time()
        self._update_ui()
        self._update_initial_equity()

    async def _maybe_refresh_my_trades(self, *, force: bool = False) -> None:
        if not self.settings.credentials:
            return
        interval = self.settings.my_trades_refresh_interval
        if interval <= 0:
            return
        if not force and (time.time() - self._last_my_trades_refresh) < interval:
            return
        history = max(1, self.settings.my_trades_history)
        try:
            payload = await self.client.get_user_trades(
                pair=self.settings.pair,
                page_size=min(history, 100),
            )
        except RipioAPIError as exc:
            LOG.debug("User trades refresh failed: %s", exc)
            return
        trades = trades_from_payload(payload)
        if not trades:
            return
        tail = trades[-history:]
        formatted: list[dict[str, str]] = []
        for trade in tail:
            timestamp = datetime.fromtimestamp(trade.timestamp / 1000).strftime("%H:%M:%S")
            formatted.append(
                {
                    "id": trade.id,
                    "side": (trade.taker_side or "UNKNOWN").upper(),
                    "price": f"{trade.price:.2f}",
                    "amount": f"{trade.amount:.6f}",
                    "type": "LIVE",
                    "time": timestamp,
                }
            )
        self._executed_trades.clear()
        for record in formatted[-self._executed_trades.maxlen:]:
            self._executed_trades.append(record)
        self._last_my_trades_refresh = time.time()
        self._update_ui()

    async def _maybe_refresh_open_orders(self, *, force: bool = False) -> None:
        if not self.settings.credentials:
            return
        interval = self.settings.open_orders_refresh_interval
        if interval <= 0:
            return
        if not force and (time.time() - self._last_open_orders_refresh) < interval:
            return
        history = max(1, self.settings.open_orders_history)
        collected: list[dict[str, Any]] = []
        try:
            for status in ("open", "executed_partially"):
                payload = await self.client.list_orders(
                    self.settings.pair,
                    status=status,
                )
                data = payload.get("orders") if isinstance(payload, dict) else payload
                if not data:
                    continue
                collected.extend(data)
        except RipioAPIError as exc:
            LOG.debug("Open orders refresh failed: %s", exc)
            return
        if not collected:
            self._open_orders = []
            self._update_ui(open_orders=[])
            return
        formatted: list[dict[str, str]] = []
        for order in collected[:history]:
            formatted.append(
                {
                    "id": str(order.get("id", "-")),
                    "side": (order.get("side") or "unknown").upper(),
                    "type": (order.get("type") or "-").upper(),
                    "price": f"{Decimal(str(order.get('price') or 0)):.2f}",
                    "amount": f"{Decimal(str(order.get('remaining_amount') or order.get('requested_amount') or 0)):.6f}",
                    "status": str(order.get("status") or "-"),
                    "pair": str(order.get("pair") or "-"),
                    "updated": str(order.get("update_date") or order.get("create_date") or "-"),
                }
            )
        self._open_orders = formatted
        self._last_open_orders_refresh = time.time()
        self._update_ui(open_orders=formatted)

    async def _cancel_open_orders(
        self,
        *,
        sides: Optional[Iterable[DecisionAction]] = None,
        reason: Optional[str] = None,
    ) -> None:
        if (
            self.settings.paper_trading
            or not self.settings.credentials
            or not self.settings.cancel_open_orders_on_signal
        ):
            return
        if not self._open_orders:
            return
        active_status = {"open", "executed_partially"}
        side_filter = {side.value.lower() for side in sides} if sides else None
        candidates: list[dict[str, str]] = []
        for order in list(self._open_orders):
            status = str(order.get("status") or "").lower()
            if status not in active_status:
                continue
            side = str(order.get("side") or "").lower()
            if side_filter and side not in side_filter:
                continue
            candidates.append(order)
        if not candidates:
            return
        detail = f" before {reason}" if reason else ""
        LOG.info("Canceling %s open order(s)%s", len(candidates), detail)
        removed_ids: list[str] = []
        for entry in candidates:
            order_id = str(entry.get("id") or "").strip()
            if not order_id:
                continue
            try:
                await self.client.cancel_order(order_id)
            except RipioAPIError as exc:
                LOG.warning("Failed to cancel order %s: %s", order_id, exc)
                continue
            removed_ids.append(order_id)
        if not removed_ids:
            return
        self._open_orders = [order for order in self._open_orders if str(order.get("id")) not in removed_ids]
        self._update_ui(open_orders=list(self._open_orders))

    async def _maybe_refresh_trading_fees(self, *, force: bool = False) -> None:
        if not self.settings.credentials:
            return
        interval = self.settings.trading_fees_refresh_interval
        if interval <= 0:
            return
        if not force and (time.time() - self._last_fee_refresh) < interval:
            return
        try:
            fees = await self.client.get_trading_fees(pair=self.settings.pair)
        except RipioAPIError as exc:
            LOG.debug("Trading fee refresh failed: %s", exc)
            return
        if not fees:
            return
        maker_fee = None
        taker_fee = None
        for row in fees:
            if maker_fee is None and row.get("maker") is not None:
                maker_fee = Decimal(str(row["maker"])) / Decimal("100")
            if taker_fee is None and row.get("taker") is not None:
                taker_fee = Decimal(str(row["taker"])) / Decimal("100")
        payload: dict[str, Decimal] = {}
        if maker_fee is not None:
            payload["maker_fee_rate"] = maker_fee
            self.settings.maker_fee_rate = maker_fee
        if taker_fee is not None:
            payload["taker_fee_rate"] = taker_fee
            self.settings.taker_fee_rate = taker_fee
        if payload:
            LOG.info(
                "Updated trading fees from API (maker=%s taker=%s)",
                payload.get("maker_fee_rate", self.settings.maker_fee_rate),
                payload.get("taker_fee_rate", self.settings.taker_fee_rate),
            )
            self._update_ui(**payload)
        self._last_fee_refresh = time.time()

    async def _maybe_refresh_indicators(self, *, force: bool = False) -> None:
        if not self.settings.use_external_indicators:
            return
        now = time.time()
        if not force and (now - self._last_indicator_refresh) < self.settings.indicators_refresh_interval:
            return
        session = self._get_indicator_session()
        fear_greed, fear_greed_history = await fetch_fear_greed(session, self.settings.cmc_api_key)
        rsi: Optional[float] = None
        macd: Optional[float] = None
        macd_signal: Optional[float] = None
        macd_histogram: Optional[float] = None
        if self.market_data and self._primary_candle_interval is not None:
            closes = [candle.close for candle in self.market_data.candles(self._primary_candle_interval)]
            rsi = compute_rsi(closes, self.settings.rsi_period)
            macd_values = compute_macd(closes)
            if macd_values:
                macd, macd_signal, macd_histogram = macd_values
        self._external_indicators = ExternalIndicators(
            rsi=rsi,
            macd=macd,
            macd_signal=macd_signal,
            macd_histogram=macd_histogram,
            fear_greed=fear_greed,
            fear_greed_history=fear_greed_history,
            updated_at=time.time(),
        )
        self._last_indicator_refresh = now
        self._update_ui()

    def _get_indicator_session(self) -> httpx.AsyncClient:
        if self._indicator_session is None:
            self._indicator_session = httpx.AsyncClient(timeout=10.0)
        return self._indicator_session

    def _update_initial_equity(self) -> None:
        if self._initial_equity is not None:
            return
        equity = self._estimate_equity()
        if equity is not None:
            self._initial_equity = equity

    def _estimate_equity(self) -> Optional[Decimal]:
        price = self._last_market_price
        if price is None:
            return None
        base = self._balances.get(self.settings.base_currency, Decimal("0"))
        quote = self._balances.get(self.settings.quote_currency, Decimal("0"))
        return quote + base * price - self._fees_paid

    def _refresh_risk_evaluation(self) -> None:
        if not self.risk_manager:
            return
        equity = self._estimate_equity()
        if equity is None:
            return
        evaluation = self.risk_manager.observe(equity, time.time())
        self._risk_evaluation = evaluation

    def _risk_trade_multiplier(self) -> Optional[Decimal]:
        if not self.risk_manager or not self._risk_evaluation:
            return None
        if self._risk_evaluation.state == RiskState.REDUCED:
            return Decimal(str(self.risk_manager.trade_multiplier))
        return None

    async def _consume_orderbook_stream(self, stream: OrderBookWebsocketStream) -> None:
        while self._running:
            try:
                snapshot = await stream.next_snapshot()
                self._apply_orderbook_snapshot(snapshot)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                LOG.debug("Orderbook consumer error: %s", exc)
                await asyncio.sleep(1.0)

    async def _consume_private_stream(self) -> None:
        if not self._user_stream:
            return
        while self._running:
            try:
                topic, body = await self._user_stream.next_event()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                LOG.debug("Private stream consumer error: %s", exc)
                await asyncio.sleep(1.0)
                continue
            self._handle_private_event(topic, body)

    def _ws_health_snapshot(self) -> dict[str, dict[str, Any]]:
        snapshot: dict[str, dict[str, Any]] = {}
        if self._trade_feed:
            health = self._trade_feed.health()
            if health:
                snapshot["public_trades"] = health
        if self._orderbook_stream_instance:
            snapshot["orderbook"] = self._orderbook_stream_instance.health()
        if self._user_stream:
            snapshot["private"] = self._user_stream.health()
        return snapshot

    def _apply_orderbook_snapshot(self, snapshot: dict[str, Any]) -> None:
        bids = snapshot.get("bid") or snapshot.get("bids") or []
        asks = snapshot.get("ask") or snapshot.get("asks") or []
        raw_for_checksum = {"bids": [], "asks": []}

        def normalize(levels, bucket_name):
            normalized: list[tuple[str, str]] = []
            for entry in levels[: self.settings.orderbook_levels]:
                if isinstance(entry, dict):
                    price = entry.get("price") or entry.get("0")
                    amount = entry.get("amount") or entry.get("1")
                else:
                    price, amount = entry[0], entry[1]
                if price is None or amount is None:
                    continue
                price_dec = Decimal(str(price))
                amount_dec = Decimal(str(amount))
                normalized.append((f"{price_dec:.2f}", f"{amount_dec:.4f}"))
                raw_for_checksum[bucket_name].append(
                    {"price": str(price_dec), "amount": str(amount_dec)}
                )
            return normalized

        self._orderbook = {
            "bids": normalize(bids, "bids"),
            "asks": normalize(asks, "asks"),
        }
        self._orderbook_checksum = orderbook_checksum(raw_for_checksum)
        self._last_orderbook_refresh = time.time()
        self._update_ui()

    def _apply_balance_snapshot(self, snapshot: BalanceSnapshot) -> None:
        self._balances[self.settings.base_currency] = Decimal(str(snapshot.base))
        self._balances[self.settings.quote_currency] = Decimal(str(snapshot.quote))
        self._balances_available[self.settings.base_currency] = Decimal(str(snapshot.base))
        self._balances_available[self.settings.quote_currency] = Decimal(str(snapshot.quote))
        self._balances_locked[self.settings.base_currency] = Decimal("0")
        self._balances_locked[self.settings.quote_currency] = Decimal("0")
        self._last_balance_refresh = time.time()
        if self._initial_equity is None:
            self._initial_equity = Decimal(str(snapshot.equity))
        self._update_ui()

    def _handle_private_event(self, raw_topic: str, body: Any) -> None:
        topic = raw_topic.lower()
        if topic.startswith("order_status"):
            self._handle_order_status_event(body)
        elif topic.startswith("balance"):
            self._handle_balance_event(body)
        elif topic.startswith("user_trades"):
            self._handle_user_trade_event(body)

    def _handle_order_status_event(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        order_id = str(payload.get("id") or payload.get("order_id") or "")
        if not order_id:
            return
        remaining = payload.get("remaining_amount")
        if remaining is None:
            remaining = payload.get("remaining_value")
        remaining_amount = Decimal(str(payload.get("remaining_amount") or payload.get("requested_amount") or "0"))
        price = Decimal(str(payload.get("price") or 0))
        status = str(payload.get("status") or "").lower()
        record = {
            "id": order_id,
            "pair": str(payload.get("pair") or self.settings.pair),
            "side": (payload.get("side") or "").upper(),
            "type": (payload.get("type") or "").upper(),
            "price": f"{price:.2f}",
            "amount": f"{remaining_amount:.6f}",
            "status": status,
            "updated": payload.get("update_date") or payload.get("create_date") or "",
        }
        limit = max(1, self.settings.open_orders_history)
        existing_index = next((idx for idx, order in enumerate(self._open_orders) if order.get("id") == order_id), None)
        terminal = status in {"executed", "executed_completely", "canceled", "cancelled"}
        if terminal or remaining_amount <= Decimal("0"):
            if existing_index is not None:
                self._open_orders.pop(existing_index)
                self._update_ui(open_orders=list(self._open_orders))
            return
        if existing_index is not None:
            self._open_orders[existing_index] = record
        else:
            self._open_orders.insert(0, record)
            if len(self._open_orders) > limit:
                self._open_orders = self._open_orders[:limit]
        self._update_ui(open_orders=list(self._open_orders))

    def _handle_balance_event(self, payload: Any) -> None:
        items: list[dict[str, Any]]
        if isinstance(payload, dict):
            items = [payload]
        elif isinstance(payload, list):
            items = [entry for entry in payload if isinstance(entry, dict)]
        else:
            return
        changed = False
        for entry in items:
            currency = str(entry.get("currency_code") or entry.get("currency") or "").upper()
            if not currency:
                continue
            available = Decimal(str(entry.get("available_amount") or entry.get("available") or "0"))
            locked = Decimal(str(entry.get("locked_amount") or entry.get("locked") or "0"))
            self._balances_available[currency] = available
            self._balances_locked[currency] = locked
            self._balances[currency] = available + locked
            changed = True
        if changed:
            base_currency = self.settings.base_currency
            quote_currency = self.settings.quote_currency
            base_total = self._balances.get(base_currency, Decimal("0"))
            quote_total = self._balances.get(quote_currency, Decimal("0"))
            self._update_ui(
                base_balance=base_total,
                base_balance_available=self._balances_available.get(base_currency, Decimal("0")),
                base_balance_locked=self._balances_locked.get(base_currency, Decimal("0")),
                quote_balance=quote_total,
                quote_balance_available=self._balances_available.get(quote_currency, Decimal("0")),
                quote_balance_locked=self._balances_locked.get(quote_currency, Decimal("0")),
            )

    def _handle_user_trade_event(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        try:
            trade = Trade.from_api(payload)
        except Exception:
            return
        record = {
            "id": trade.id,
            "side": (trade.taker_side or "unknown").upper(),
            "price": f"{trade.price:.2f}",
            "amount": f"{trade.amount:.6f}",
            "type": payload.get("type", "LIVE").upper(),
            "time": datetime.fromtimestamp(trade.timestamp / 1000).strftime("%H:%M:%S"),
        }
        self._executed_trades.append(record)
        self._update_ui()

    def _determine_amount(
        self,
        decision: Decision,
        *,
        size_share: float,
        prediction: Optional[PredictionResult],
        market_price: Optional[Decimal],
        risk_multiplier: Optional[Decimal] = None,
    ) -> Optional[Decimal]:
        if decision.confidence < self.settings.min_confidence:
            return None
        action = decision.action
        scaled_amount = compute_trade_amount(
            decision,
            position=self.strategy_state.position,
            settings=self.settings,
            indicators=self._external_indicators,
            size_share=size_share,
            prediction=prediction,
            risk_multiplier=risk_multiplier,
        )
        if scaled_amount is None:
            return None
        scaled_amount = self._apply_min_trade_constraints(
            scaled_amount,
            action=action,
            decision=decision,
            market_price=market_price,
        )
        if scaled_amount <= Decimal("0"):
            return None
        return scaled_amount

    def _apply_min_trade_constraints(
        self,
        amount: Decimal,
        *,
        action: DecisionAction,
        decision: Decision,
        market_price: Optional[Decimal],
    ) -> Decimal:
        if not self._pair_constraints:
            return amount
        min_amount = self._pair_constraints.get("min_amount", Decimal("0"))
        min_value = self._pair_constraints.get("min_value", Decimal("0"))
        limit = (
            self.settings.max_position - self.strategy_state.position
            if action == DecisionAction.BUY
            else self.strategy_state.position
        )
        if min_amount > 0 and amount < min_amount:
            if limit >= min_amount:
                amount = min(min_amount, limit)
            else:
                LOG.debug("Min amount constraint prevented %s (limit=%s < min=%s)", action.value, limit, min_amount)
                return Decimal("0")
        price = decision.target_price or market_price
        if min_value > 0 and price is not None:
            notional = amount * price
            if notional < min_value:
                required = (min_value / price).quantize(Decimal("0.00000001"), rounding=ROUND_DOWN)
                if required <= 0:
                    required = Decimal("0.00000001")
                if limit >= required:
                    amount = min(required, limit)
                    notional = amount * price
                else:
                    LOG.debug(
                        "Min notional constraint prevented %s (limit=%s, required=%s)",
                        action.value,
                        limit,
                        required,
                    )
                    return Decimal("0")
            LOG.debug("Notional %.6f >= min_value %s", notional, min_value)
        return amount

    def _apply_fill(self, action: DecisionAction, amount: Decimal) -> None:
        if action == DecisionAction.BUY:
            self.strategy_state.position += amount
        elif action == DecisionAction.SELL:
            self.strategy_state.position -= amount

    def _apply_pipeline_fill(self, pipeline: StrategyPipeline, action: DecisionAction, amount: Decimal) -> None:
        if action == DecisionAction.BUY:
            pipeline.state.position += amount
        elif action == DecisionAction.SELL:
            pipeline.state.position -= amount

    @property
    def strategy_state(self) -> StrategyState:
        return self.state
    async def _snapshot_state(self) -> None:
        state = {
            "timestamp": time.time(),
            "balances": {k: str(v) for k, v in self._balances.items()},
            "balances_available": {k: str(v) for k, v in self._balances_available.items()},
            "balances_locked": {k: str(v) for k, v in self._balances_locked.items()},
            "pair_constraints": {k: str(v) for k, v in self._pair_constraints.items()},
            "soft_stop_until": self._soft_stop_until,
            "soft_stop_reason": self._soft_stop_reason,
            "fees_paid": str(self._fees_paid),
            "initial_equity": str(self._initial_equity) if self._initial_equity is not None else None,
            "last_market_price": str(self._last_market_price) if self._last_market_price is not None else None,
            "trade_cursor": self._rest_cursor,
            "pipelines": [
                {
                    "name": pipeline.name,
                    "position": str(pipeline.state.position),
                }
                for pipeline in self.pipelines
            ],
            "global_position": str(self.strategy_state.position),
        }
        try:
            self._snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            with self._snapshot_path.open("w", encoding="utf-8") as fp:
                json.dump(state, fp)
        except Exception as exc:
            LOG.debug("Failed to snapshot state: %s", exc)

    async def _restore_state(self) -> None:
        if not self._snapshot_path.exists():
            return
        try:
            with self._snapshot_path.open("r", encoding="utf-8") as fp:
                state = json.load(fp)
        except Exception as exc:
            LOG.debug("Failed to restore state snapshot: %s", exc)
            return
        balances = state.get("balances")
        if isinstance(balances, dict):
            for currency, value in balances.items():
                try:
                    self._balances[currency] = Decimal(str(value))
                except Exception:
                    continue
        for snapshot_key, target in (
            ("balances_available", self._balances_available),
            ("balances_locked", self._balances_locked),
        ):
            saved_balances = state.get(snapshot_key)
            if not isinstance(saved_balances, dict):
                continue
            for currency, value in saved_balances.items():
                try:
                    target[currency] = Decimal(str(value))
                except (InvalidOperation, TypeError):
                    continue
        constraints = state.get("pair_constraints")
        if isinstance(constraints, dict):
            try:
                self._pair_constraints = {k: Decimal(str(v)) for k, v in constraints.items()}
            except Exception:
                self._pair_constraints = {}
        self._soft_stop_until = float(state.get("soft_stop_until") or 0.0)
        self._soft_stop_reason = state.get("soft_stop_reason")
        fees = state.get("fees_paid")
        if fees is not None:
            try:
                self._fees_paid = Decimal(str(fees))
            except Exception:
                pass
        initial_equity = state.get("initial_equity")
        if initial_equity is not None:
            try:
                self._initial_equity = Decimal(str(initial_equity))
            except Exception:
                pass
        last_price = state.get("last_market_price")
        if last_price is not None:
            try:
                self._last_market_price = Decimal(str(last_price))
            except Exception:
                pass
        self._rest_cursor = state.get("trade_cursor")
        pipelines_state = state.get("pipelines")
        if isinstance(pipelines_state, list):
            for pipeline, saved in zip(self.pipelines, pipelines_state):
                position = saved.get("position")
                if position is not None:
                    try:
                        pipeline.state.position = Decimal(str(position))
                    except Exception:
                        continue
        global_position = state.get("global_position")
        if global_position is not None:
            try:
                self.strategy_state.position = Decimal(str(global_position))
            except Exception:
                pass
