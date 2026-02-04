#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import logging
import math
import sqlite3
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from itertools import product
from pathlib import Path
from typing import Deque, Iterable, List, Optional

import numpy as np

from pluto_trading.ai import IndicatorFeatureSnapshot, PredictionResult, PricePredictor
from pluto_trading.config import Settings
from pluto_trading.core.controllers import AIController, StrategyPipeline
from pluto_trading.core.engine import evaluate_trades
from pluto_trading.core.execution import build_execution_outcome
from pluto_trading.core.indicators import ExternalIndicators, compute_macd, compute_rsi
from pluto_trading.core.models import Decision, DecisionAction, Trade
from pluto_trading.core.policy import compute_trade_amount
from pluto_trading.core.strategy import AIStrategy, StrategyState
from pluto_trading.adapters.risk import RiskManager, RiskManagerConfig, RiskState

LOG = logging.getLogger("replay")


def parse_timestamp(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    if value.isdigit():
        return int(value)
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid timestamp: {value}")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def load_trades(
    db_path: Path,
    *,
    start_ts: Optional[int],
    end_ts: Optional[int],
    limit: Optional[int],
) -> List[Trade]:
    if not db_path.exists():
        raise FileNotFoundError(f"Recorder database not found: {db_path}")
    query = ["SELECT id, timestamp, price, amount, taker_side, total_value FROM trades"]
    params: list = []
    clauses: list[str] = []
    if start_ts is not None:
        clauses.append("timestamp >= ?")
        params.append(start_ts)
    if end_ts is not None:
        clauses.append("timestamp <= ?")
        params.append(end_ts)
    if clauses:
        query.append("WHERE " + " AND ".join(clauses))
    query.append("ORDER BY timestamp ASC")
    if limit:
        query.append("LIMIT ?")
        params.append(limit)
    sql = " ".join(query)
    trades: list[Trade] = []
    with sqlite3.connect(db_path) as conn:
        for row in conn.execute(sql, params):
            trades.append(
                Trade(
                    id=str(row[0]),
                    timestamp=int(row[1]),
                    price=Decimal(str(row[2])),
                    amount=Decimal(str(row[3])),
                    taker_side=row[4],
                    total_value=Decimal(str(row[5])) if row[5] is not None else None,
                )
            )
    return trades


def _parse_list(raw: Optional[str], cast, label: str) -> list:
    if not raw:
        return []
    values: list = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            values.append(cast(token))
        except Exception as exc:  # pragma: no cover - user input
            raise ValueError(f"Invalid {label} entry '{token}': {exc}") from exc
    return values


def _parse_int_list(raw: Optional[str], label: str) -> list[int]:
    return [int(value) for value in _parse_list(raw, int, label)]


def _parse_float_list(raw: Optional[str], label: str) -> list[float]:
    return [float(value) for value in _parse_list(raw, float, label)]


def _parse_decimal_list(raw: Optional[str], label: str) -> list[Decimal]:
    return [Decimal(value) for value in _parse_list(raw, str, label)]


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    LOG.debug("Logger initialized at level %s", level.upper())


def _load_fear_greed_series(path: Path) -> list[tuple[int, int]]:
    series: list[tuple[int, int]] = []
    with path.open("r", encoding="utf-8") as fp:
        reader = csv.reader(fp)
        header = next(reader, None)
        if header is None:
            return series
        header_lower = [col.strip().lower() for col in header]
        ts_idx = None
        value_idx = None
        for idx, name in enumerate(header_lower):
            if name in {"timestamp", "time", "date"}:
                ts_idx = idx
            if name in {"fear_greed", "fear_greed_index", "value", "index"}:
                value_idx = idx
        if ts_idx is None or value_idx is None:
            # Assume first two columns are timestamp, value.
            ts_idx = 0
            value_idx = 1
            # Treat the first row as data if it looks numeric.
            try:
                ts_val = parse_timestamp(header[ts_idx])
                fg_val = int(float(header[value_idx]))
                if ts_val is not None:
                    series.append((ts_val, fg_val))
            except Exception:
                pass
        for row in reader:
            if not row:
                continue
            try:
                ts_val = parse_timestamp(row[ts_idx])
                fg_val = int(float(row[value_idx]))
            except Exception:
                continue
            if ts_val is None:
                continue
            series.append((ts_val, fg_val))
    series.sort(key=lambda item: item[0])
    return series


@dataclass
class BacktestStats:
    trades_seen: int = 0
    predictions: int = 0
    orders: int = 0
    buys: int = 0
    sells: int = 0
    fees_paid: Decimal = Decimal("0")


@dataclass
class HorizonPerformance:
    horizon: int
    samples: int
    hit_rate: float
    sharpe: float
    max_drawdown: float


class HorizonTracker:
    """Tracks prediction accuracy and online metrics for a specific horizon."""

    def __init__(self, horizon: int) -> None:
        self.horizon = max(1, horizon)
        self.pending: Deque[tuple[int, int, int]] = deque()
        self.samples = 0
        self.hits = 0
        self.returns: list[float] = []
        self.equity = 0.0
        self.max_equity = 0.0
        self.max_drawdown = 0.0

    def register_prediction(self, index: int, predicted_return: float) -> None:
        sign = 1 if predicted_return > 0 else -1 if predicted_return < 0 else 0
        target_idx = index + self.horizon
        self.pending.append((target_idx, index, sign))

    def update(self, current_index: int, prices: list[float]) -> None:
        while self.pending and self.pending[0][0] <= current_index:
            target_idx, start_idx, sign = self.pending.popleft()
            if target_idx >= len(prices) or start_idx < 0 or start_idx >= len(prices):
                continue
            start_price = prices[start_idx]
            target_price = prices[target_idx]
            if start_price <= 0 or target_price <= 0:
                continue
            realized = float(np.log(target_price / start_price))
            self.samples += 1
            if sign != 0 and realized * sign > 0:
                self.hits += 1
            self.returns.append(realized)
            self.equity += realized
            self.max_equity = max(self.max_equity, self.equity)
            drawdown = self.max_equity - self.equity
            self.max_drawdown = max(self.max_drawdown, drawdown)

    def summary(self) -> Optional[HorizonPerformance]:
        if self.samples == 0:
            return None
        sharpe = 0.0
        if self.returns:
            arr = np.array(self.returns, dtype=float)
            std = arr.std(ddof=1) if arr.size > 1 else arr.std()
            if std > 0:
                sharpe = float(arr.mean() / std * math.sqrt(arr.size))
        hit_rate = self.hits / self.samples if self.samples else 0.0
        return HorizonPerformance(
            horizon=self.horizon,
            samples=self.samples,
            hit_rate=hit_rate,
            sharpe=sharpe,
            max_drawdown=self.max_drawdown,
        )


@dataclass
class BacktestResult:
    label: str
    lookback: int
    horizon: int
    edge_threshold: float
    min_confidence: float
    trade_amount: Decimal
    base_currency: str
    quote_currency: str
    trades_seen: int
    predictions: int
    orders: int
    buys: int
    sells: int
    final_position: Decimal
    quote_balance: Decimal
    equity: Decimal
    pnl: Decimal
    fees_paid: Decimal
    horizon_metrics: list[HorizonPerformance]


def _print_backtest_summary(result: BacktestResult) -> None:
    print(f"\n=== Backtest Summary ({result.label}) ===")
    print(f"Trades processed : {result.trades_seen}")
    print(f"Predictions used : {result.predictions}")
    print(f"Orders submitted : {result.orders} (buys={result.buys}, sells={result.sells})")
    print(f"Final position   : {result.final_position:.6f} {result.base_currency}")
    print(f"Quote balance    : {result.quote_balance:.2f} {result.quote_currency}")
    print(f"Equity (MTM)     : {result.equity:.2f} {result.quote_currency}")
    print(f"PnL vs start     : {result.pnl:+.2f} {result.quote_currency}")
    print(f"Fees paid        : {result.fees_paid:.2f} {result.quote_currency}")
    for perf in result.horizon_metrics:
        print(
            f"Horizon {perf.horizon:>3} | samples={perf.samples:<4} "
            f"hit={perf.hit_rate:.1%} sharpe={perf.sharpe:.2f} "
            f"maxDD={perf.max_drawdown:.4f}"
        )


def _quantize_trade_amount(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.00000001"), rounding=ROUND_DOWN)


def _apply_min_trade_constraints(
    amount: Decimal,
    *,
    action: DecisionAction,
    decision: Decision,
    market_price: Optional[Decimal],
    min_amount: Decimal,
    min_value: Decimal,
    position: Decimal,
    max_position: Decimal,
) -> Decimal:
    if min_amount <= 0 and min_value <= 0:
        return amount
    limit = max_position - position if action == DecisionAction.BUY else position
    if limit <= Decimal("0"):
        return Decimal("0")
    if min_amount > 0 and amount < min_amount:
        if limit >= min_amount:
            amount = min(min_amount, limit)
        else:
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
            else:
                return Decimal("0")
    return amount


def _default_grid_values(settings: Settings) -> tuple[list[int], list[int], list[Decimal], list[float], list[float]]:
    lookbacks = sorted({max(8, settings.lookback_window // 2), settings.lookback_window})
    horizons = sorted({max(2, settings.prediction_horizon // 2), settings.prediction_horizon})
    trade_amounts = sorted(
        {
            _quantize_trade_amount(settings.trade_amount),
            _quantize_trade_amount(settings.trade_amount * Decimal("1.5")),
        }
    )
    edge_thresholds = sorted(
        {
            max(1e-5, settings.edge_threshold * 0.7),
            settings.edge_threshold,
            settings.edge_threshold * 1.3,
        }
    )
    min_confidences = sorted(
        {
            max(0.1, settings.min_confidence * 0.85),
            settings.min_confidence,
            min(0.99, settings.min_confidence * 1.1),
        }
    )
    return lookbacks, horizons, trade_amounts, edge_thresholds, min_confidences


def _format_decimal(value: Decimal, places: int = 6) -> str:
    return f"{value:.{places}f}"


class ReplayExecutionAdapter:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def execute(
        self,
        decision: Decision,
        amount: Decimal,
        market_price: Decimal,
    ):
        return build_execution_outcome(
            self.settings,
            order_id="replay",
            decision=decision,
            amount=amount,
            market_price=market_price,
        )


def _grid_label(index: int, lookback: int, horizon: int, edge: float, min_conf: float, trade_amount: Decimal) -> str:
    return (
        f"#{index}-lb{lookback}-hz{horizon}-edge{edge:.4f}-conf{min_conf:.2f}-ta{_format_decimal(trade_amount, 6)}"
    )


def run_grid_search(
    trades: Iterable[Trade],
    base_settings: Settings,
    initial_quote: Decimal,
    *,
    lookbacks: list[int],
    horizons: list[int],
    trade_amounts: list[Decimal],
    edge_thresholds: list[float],
    min_confidences: list[float],
    min_trade_amount: Decimal,
    min_trade_value: Decimal,
    fear_greed_series: list[tuple[int, int]],
    max_combos: int,
) -> list[BacktestResult]:
    combos = list(product(lookbacks, horizons, trade_amounts, edge_thresholds, min_confidences))
    if not combos:
        return []
    if len(combos) > max_combos:
        LOG.warning("Grid has %s combos; evaluating first %s", len(combos), max_combos)
        combos = combos[:max_combos]
    results: list[BacktestResult] = []
    for idx, (lookback, horizon, trade_amount, edge, min_conf) in enumerate(combos, start=1):
        settings = replace(
            base_settings,
            lookback_window=lookback,
            prediction_horizon=horizon,
            trade_amount=trade_amount,
            edge_threshold=edge,
            min_confidence=min_conf,
        )
        label = _grid_label(idx, lookback, horizon, edge, min_conf, trade_amount)
        LOG.info(
            "Evaluating combo %s (lookback=%s horizon=%s trade=%s edge=%.5f min_conf=%.2f)",
            label,
            lookback,
            horizon,
            _format_decimal(trade_amount, 6),
            edge,
            min_conf,
        )
        result = run_backtest(
            trades,
            settings,
            initial_quote,
            label=label,
            min_trade_amount=min_trade_amount,
            min_trade_value=min_trade_value,
            fear_greed_series=fear_greed_series,
            verbose=False,
        )
        LOG.info(
            "Finished combo %s -> pnl=%+.2f %s, equity=%.2f, orders=%s, predictions=%s",
            label,
            result.pnl,
            result.quote_currency,
            result.equity,
            result.orders,
            result.predictions,
        )
        results.append(result)
    return results


def print_grid_summary(results: list[BacktestResult]) -> None:
    if not results:
        print("No grid results to summarize.")
        return
    print("\n=== Grid Summary (sorted by PnL) ===")
    header = (
        f"{'Rank':<4} {'Config':<38} {'LB/HZ':>7} {'Edge':>8} {'Conf':>6} "
        f"{'Trade':>12} {'Orders':>8} {'PnL':>12} {'Equity':>12}"
    )
    print(header)
    print("-" * len(header))
    ranked = sorted(results, key=lambda res: res.pnl, reverse=True)
    for rank, result in enumerate(ranked, start=1):
        lb_hz = f"{result.lookback}/{result.horizon}"
        print(
            f"{rank:<4} "
            f"{result.label:<38} "
            f"{lb_hz:>7} "
            f"{result.edge_threshold:>8.4f} "
            f"{result.min_confidence:>6.2f} "
            f"{_format_decimal(result.trade_amount, 6):>12} "
            f"{result.orders:>8} "
            f"{result.pnl:>12.2f} "
            f"{result.equity:>12.2f}"
        )
    print(
        f"\nBest combo: {ranked[0].label} (PnL {ranked[0].pnl:+.2f} {ranked[0].quote_currency}, "
        f"orders={ranked[0].orders}, trade_amount={_format_decimal(ranked[0].trade_amount, 6)})"
    )


def run_backtest(
    trades: Iterable[Trade],
    settings: Settings,
    initial_quote: Decimal,
    *,
    label: str = "baseline",
    min_trade_amount: Decimal = Decimal("0"),
    min_trade_value: Decimal = Decimal("0"),
    fear_greed_series: list[tuple[int, int]] | None = None,
    verbose: bool = True,
) -> BacktestResult:
    LOG.debug(
        "Starting backtest '%s' (lookback=%s horizon=%s edge=%.5f min_conf=%.2f trade=%s)",
        label,
        settings.lookback_window,
        settings.prediction_horizon,
        settings.edge_threshold,
        settings.min_confidence,
        _format_decimal(settings.trade_amount, 6),
    )
    predictor = PricePredictor(
        lookback=settings.lookback_window,
        horizon=settings.prediction_horizon,
        model_type=settings.predictor_type,
        model_params=settings.predictor_model_params(),
    )
    strategy = AIStrategy(settings)
    state = StrategyState(position=Decimal("0"))
    pipeline = StrategyPipeline(
        name="default",
        predictor=predictor,
        controller=AIController(strategy),
        state=state,
        weight=1.0,
    )
    pipelines = [pipeline]
    execution = ReplayExecutionAdapter(settings)
    stats = BacktestStats()
    quote_balance = initial_quote
    last_price = Decimal("0")
    price_history: list[Decimal] = []
    price_series: list[float] = []
    micro_tracker = HorizonTracker(max(1, settings.prediction_horizon // 2))
    macro_tracker = HorizonTracker(max(1, settings.prediction_horizon))
    risk_manager = RiskManager(
        RiskManagerConfig(
            warning_drawdown_pct=settings.risk_warning_drawdown_pct,
            hard_drawdown_pct=max(settings.kill_switch_max_drawdown_pct, settings.risk_warning_drawdown_pct),
            recovery_cooldown=settings.risk_recovery_cooldown,
            recovery_factor=settings.risk_recovery_factor,
            trade_reduction_factor=settings.risk_trade_reduction,
        )
    )
    risk_evaluation = None
    soft_stop_until = 0.0
    fg_series = fear_greed_series or []
    fg_idx = 0
    fg_value: Optional[int] = None

    for trade in trades:
        stats.trades_seen += 1
        while fg_idx < len(fg_series) and fg_series[fg_idx][0] <= trade.timestamp:
            fg_value = fg_series[fg_idx][1]
            fg_idx += 1
        price_history.append(trade.price)
        price_series.append(float(trade.price))
        price_index = len(price_series) - 1
        micro_tracker.update(price_index, price_series)
        macro_tracker.update(price_index, price_series)
        if len(price_history) > max(500, settings.lookback_window * 4):
            price_history.pop(0)
        rsi_value = compute_rsi(price_history, settings.rsi_period)
        macd_values = compute_macd(price_history)
        macd, macd_signal, macd_hist = macd_values if macd_values else (None, None, None)
        context = IndicatorFeatureSnapshot(
            rsi=rsi_value,
            macd_histogram=macd_hist,
            fear_greed=float(fg_value) if fg_value is not None else None,
        )
        indicators = ExternalIndicators(
            rsi=rsi_value,
            macd=macd,
            macd_signal=macd_signal,
            macd_histogram=macd_hist,
            fear_greed=fg_value,
        )
        if price_series:
            equity = quote_balance + state.position * Decimal(str(price_series[-1]))
            risk_evaluation = risk_manager.observe(equity, trade.timestamp / 1000)
        if risk_evaluation and risk_evaluation.state == RiskState.HALTED:
            last_price = trade.price
            continue
        evaluation = evaluate_trades(
            [trade],
            pipelines=pipelines,
            indicator_context=context,
            external_indicators=indicators,
            settings=settings,
        )
        prediction = evaluation.primary_prediction
        if not prediction:
            continue
        stats.predictions += 1
        micro_tracker.register_prediction(price_index, prediction.predicted_return)
        macro_tracker.register_prediction(price_index, prediction.predicted_return)
        if not evaluation.weighted_actions:
            last_price = trade.price
            continue
        for _, action, weighted_prediction, allocation in evaluation.weighted_actions:
            decision = action.decision
            if decision.confidence < settings.min_confidence:
                continue
            if settings.indicator_risk_enabled:
                now = trade.timestamp / 1000
                if now < soft_stop_until:
                    continue
                hist = indicators.macd_histogram
                fg = indicators.fear_greed
                hist_threshold = settings.macd_hist_extreme
                if hist is not None and fg is not None and hist_threshold > 0:
                    if decision.action == DecisionAction.BUY:
                        if fg <= settings.fear_greed_extreme_low and hist <= -abs(hist_threshold):
                            soft_stop_until = now + max(5.0, settings.indicator_soft_stop_cooldown)
                            continue
                    elif decision.action == DecisionAction.SELL:
                        if fg >= settings.fear_greed_extreme_high and hist >= abs(hist_threshold):
                            soft_stop_until = now + max(5.0, settings.indicator_soft_stop_cooldown)
                            continue
            amount = compute_trade_amount(
                decision,
                position=state.position,
                settings=settings,
                indicators=indicators,
                size_share=allocation,
                prediction=weighted_prediction,
                risk_multiplier=(
                    Decimal(str(risk_manager.trade_multiplier))
                    if risk_evaluation and risk_evaluation.state == RiskState.REDUCED
                    else None
                ),
            )
            if amount is None:
                continue
            amount = _apply_min_trade_constraints(
                amount,
                action=decision.action,
                decision=decision,
                market_price=Decimal(str(weighted_prediction.last_price)),
                min_amount=min_trade_amount,
                min_value=min_trade_value,
                position=state.position,
                max_position=settings.max_position,
            )
            if amount <= 0:
                continue
            outcome = execution.execute(
                decision,
                amount,
                Decimal(str(weighted_prediction.last_price)),
            )
            fill_price = outcome.fill_price
            notional = fill_price * amount
            fee = outcome.fee
            stats.fees_paid += fee
            stats.orders += 1
            if decision.action == DecisionAction.BUY:
                stats.buys += 1
                quote_balance -= notional + fee
                state.position += amount
            else:
                stats.sells += 1
                quote_balance += notional - fee
                state.position -= amount
        last_price = trade.price

    if price_series:
        final_index = len(price_series) - 1
        micro_tracker.update(final_index, price_series)
        macro_tracker.update(final_index, price_series)
    equity = quote_balance + state.position * (last_price or Decimal("0"))
    pnl = equity - initial_quote
    metrics = [perf for perf in (micro_tracker.summary(), macro_tracker.summary()) if perf]
    result = BacktestResult(
        label=label,
        lookback=settings.lookback_window,
        horizon=settings.prediction_horizon,
        edge_threshold=settings.edge_threshold,
        min_confidence=settings.min_confidence,
        trade_amount=settings.trade_amount,
        base_currency=settings.base_currency,
        quote_currency=settings.quote_currency,
        trades_seen=stats.trades_seen,
        predictions=stats.predictions,
        orders=stats.orders,
        buys=stats.buys,
        sells=stats.sells,
        final_position=state.position,
        quote_balance=quote_balance,
        equity=equity,
        pnl=pnl,
        fees_paid=stats.fees_paid,
        horizon_metrics=metrics,
    )
    LOG.debug(
        "Completed backtest '%s': pnl=%+.2f %s, equity=%.2f, orders=%s, buys=%s, sells=%s",
        label,
        result.pnl,
        result.quote_currency,
        result.equity,
        result.orders,
        result.buys,
        result.sells,
    )
    if verbose:
        _print_backtest_summary(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="replay",
        description="Offline replay of recorded trades to tune indicator weights.",
    )
    parser.add_argument("--env-file", default=".env", help="Path to .env (default: .env)")
    parser.add_argument("--db", help="Path to recorder SQLite DB (defaults to settings.recorder_db_path)")
    parser.add_argument("--start", help="Start timestamp (ms or ISO-8601)")
    parser.add_argument("--end", help="End timestamp (ms or ISO-8601)")
    parser.add_argument("--max-trades", type=int, help="Limit number of trades replayed")
    parser.add_argument("--initial-quote", type=float, default=1000.0, help="Initial quote balance for simulation")
    parser.add_argument("--pair", help="Override pair for settings (e.g. BTC_USDC)")
    parser.add_argument("--fear-greed-csv", help="CSV with timestamp and fear/greed index")
    parser.add_argument("--min-amount", type=float, default=0.0, help="Minimum trade amount (base units)")
    parser.add_argument("--min-value", type=float, default=0.0, help="Minimum trade notional (quote units)")
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Run a cross-product grid of configs instead of a single replay",
    )
    parser.add_argument(
        "--grid-lookbacks",
        default="",
        help="Comma-separated lookback windows for grid search (e.g. 32,64,96)",
    )
    parser.add_argument(
        "--grid-horizons",
        default="",
        help="Comma-separated prediction horizons for grid search (e.g. 6,12)",
    )
    parser.add_argument(
        "--grid-trade-amounts",
        default="",
        help="Comma-separated trade amounts for grid search (e.g. 0.0005,0.001)",
    )
    parser.add_argument(
        "--grid-edges",
        default="",
        help="Comma-separated edge thresholds for grid search (e.g. 0.0005,0.001)",
    )
    parser.add_argument(
        "--grid-min-conf",
        default="",
        help="Comma-separated min confidence values for grid search (e.g. 0.6,0.75)",
    )
    parser.add_argument(
        "--grid-max",
        type=int,
        default=50,
        help="Maximum number of grid combinations to evaluate (default: 50)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level for the replay script (DEBUG, INFO, WARNING, ...)",
    )
    args = parser.parse_args()

    _configure_logging(args.log_level)

    settings = Settings.from_env(args.env_file)
    if args.pair:
        settings.pair = args.pair.upper()
    fear_greed_series: list[tuple[int, int]] = []
    if args.fear_greed_csv:
        fg_path = Path(args.fear_greed_csv)
        if not fg_path.exists():
            LOG.error("Fear/greed CSV not found: %s", fg_path)
            return
        fear_greed_series = _load_fear_greed_series(fg_path)
    db_path = Path(args.db) if args.db else settings.recorder_path
    trades = load_trades(
        db_path,
        start_ts=parse_timestamp(args.start),
        end_ts=parse_timestamp(args.end),
        limit=args.max_trades,
    )
    if not trades:
        LOG.error("No trades found for the requested window.")
        return
    LOG.info("Loaded %s trades from %s", len(trades), db_path)
    initial_quote = Decimal(str(args.initial_quote))
    grid_requested = args.grid or any(
        [
            bool(args.grid_lookbacks),
            bool(args.grid_horizons),
            bool(args.grid_trade_amounts),
            bool(args.grid_edges),
            bool(args.grid_min_conf),
        ]
    )
    if not grid_requested:
        LOG.info(
            "Running single replay (lookback=%s horizon=%s edge=%.5f min_conf=%.2f trade=%s)",
            settings.lookback_window,
            settings.prediction_horizon,
            settings.edge_threshold,
            settings.min_confidence,
            _format_decimal(settings.trade_amount, 6),
        )
        run_backtest(
            trades,
            settings,
            initial_quote,
            label="single",
            min_trade_amount=Decimal(str(args.min_amount)),
            min_trade_value=Decimal(str(args.min_value)),
            fear_greed_series=fear_greed_series,
            verbose=True,
        )
        return

    defaults = _default_grid_values(settings)
    try:
        lookbacks = _parse_int_list(args.grid_lookbacks, "grid lookbacks")
        horizons = _parse_int_list(args.grid_horizons, "grid horizons")
        raw_trade_amounts = _parse_decimal_list(args.grid_trade_amounts, "grid trade amounts")
        raw_edges = _parse_float_list(args.grid_edges, "grid edges")
        raw_min_conf = _parse_float_list(args.grid_min_conf, "grid min confidences")
    except ValueError as exc:
        print(exc)
        return

    if not lookbacks:
        lookbacks = defaults[0]
    if not horizons:
        horizons = defaults[1]
    if not raw_trade_amounts:
        trade_amounts = defaults[2]
    else:
        trade_amounts = []
        for amount in raw_trade_amounts:
            if amount <= 0:
                LOG.warning("Ignoring non-positive trade amount: %s", amount)
                continue
            trade_amounts.append(_quantize_trade_amount(amount))
        if not trade_amounts:
            trade_amounts = defaults[2]
    if not raw_edges:
        edge_thresholds = defaults[3]
    else:
        edge_thresholds = [max(1e-6, value) for value in raw_edges]
    if not raw_min_conf:
        min_confidences = defaults[4]
    else:
        min_confidences = [min(0.99, max(0.1, value)) for value in raw_min_conf]
    max_combos = max(1, args.grid_max or 1)

    results = run_grid_search(
        trades,
        settings,
        initial_quote,
        lookbacks=lookbacks,
        horizons=horizons,
        trade_amounts=trade_amounts,
        edge_thresholds=edge_thresholds,
        min_confidences=min_confidences,
        min_trade_amount=Decimal(str(args.min_amount)),
        min_trade_value=Decimal(str(args.min_value)),
        fear_greed_series=fear_greed_series,
        max_combos=max_combos,
    )
    print_grid_summary(results)
    if results:
        best = max(results, key=lambda res: res.pnl)
        _print_backtest_summary(best)


if __name__ == "__main__":
    main()
