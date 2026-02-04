from __future__ import annotations

import argparse
import asyncio
import logging
import sqlite3
from datetime import datetime, timezone
from dataclasses import dataclass
from decimal import Decimal
import os
from pathlib import Path
from typing import Sequence

from rich.console import Console

from ..core.ai import PricePredictor
from ..bot import LiveOrderExecutor, PaperOrderExecutor, TradingBot
from ..adapters.client import RipioClient
from ..adapters.data_feed import ReplayBalanceFeed, ReplayOrderbookFeed, ReplayTradeFeed
from ..config import Settings
from ..core.controllers import AIController, StrategyPipeline
from .log_buffer import LogBufferHandler
from ..core.market_data import MarketDataProvider
from ..adapters.notifier import LoggingNotifier
from ..adapters.recorder import MarketRecorder
from ..adapters.risk import KillSwitch, KillSwitchConfig, RiskManager, RiskManagerConfig
from ..core.strategy import AIStrategy
from ..core.models import Trade
from ..adapters.recorder import BalanceSnapshot
from .ui import RuntimeSnapshot, RuntimeUI

console = Console()


@dataclass(frozen=True)
class PipelineProfile:
    name: str
    lookback: int
    horizon: int
    weight: float


def _parse_pipeline_profiles(settings: Settings) -> list[PipelineProfile]:
    raw = os.getenv("RIPIO_PIPELINES")
    profiles: list[PipelineProfile] = []
    if raw:
        for block in raw.split(","):
            parts = [segment.strip() for segment in block.split(":") if segment.strip()]
            if len(parts) < 4:
                continue
            name, lookback_raw, horizon_raw, weight_raw = parts[:4]
            try:
                lookback = max(8, int(lookback_raw))
                horizon = max(2, int(horizon_raw))
                weight = max(0.1, float(weight_raw))
            except ValueError:
                continue
            profiles.append(
                PipelineProfile(
                    name=name or f"profile-{len(profiles)+1}",
                    lookback=lookback,
                    horizon=horizon,
                    weight=weight,
                )
            )
    if profiles:
        return profiles
    short_lookback = max(16, settings.lookback_window // 2)
    short_horizon = max(2, settings.prediction_horizon // 2)
    return [
        PipelineProfile(
            name="short-term",
            lookback=short_lookback,
            horizon=short_horizon,
            weight=0.6,
        ),
        PipelineProfile(
            name="medium-term",
            lookback=settings.lookback_window,
            horizon=settings.prediction_horizon,
            weight=1.0,
        ),
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pluto-trading",
        description="AI-assisted trading bot for Ripio Trade",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Path to the .env file containing RIPIO_* variables (default: .env)",
    )
    parser.add_argument(
        "--pair",
        help="Trading pair override, e.g. BTC_BRL",
    )
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Force paper trading mode even if API keys are available",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ...)",
    )
    parser.add_argument(
        "--replay-db",
        help="Replay trades from a recorder SQLite DB (disables live API polling)",
    )
    parser.add_argument(
        "--replay-start",
        help="Replay start timestamp (ms or ISO-8601)",
    )
    parser.add_argument(
        "--replay-end",
        help="Replay end timestamp (ms or ISO-8601)",
    )
    parser.add_argument(
        "--replay-max-trades",
        type=int,
        help="Limit number of trades replayed",
    )
    parser.add_argument(
        "--replay-batch-size",
        type=int,
        default=200,
        help="Number of trades per replay batch",
    )
    return parser


def configure_logging(level: str) -> LogBufferHandler:
    handler = LogBufferHandler(max_lines=100)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        handlers=[handler],
        force=True,
    )
    return handler


def _parse_timestamp(value: str | None) -> int | None:
    if value is None:
        return None
    raw = value.strip()
    if not raw:
        return None
    if raw.isdigit():
        return int(raw)
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid timestamp: {value}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _load_replay_trades(
    db_path: Path,
    *,
    start_ts: int | None,
    end_ts: int | None,
    limit: int | None,
) -> list[Trade]:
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


def _load_replay_balances(
    db_path: Path,
    *,
    start_ts: int | None,
    end_ts: int | None,
) -> list[BalanceSnapshot]:
    if not db_path.exists():
        raise FileNotFoundError(f"Recorder database not found: {db_path}")
    query = ["SELECT timestamp, base, quote, equity FROM balances"]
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
    sql = " ".join(query)
    snapshots: list[BalanceSnapshot] = []
    with sqlite3.connect(db_path) as conn:
        for row in conn.execute(sql, params):
            snapshots.append(
                BalanceSnapshot(
                    timestamp=int(row[0]),
                    base=float(row[1] or 0),
                    quote=float(row[2] or 0),
                    equity=float(row[3] or 0),
                )
            )
    return snapshots


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    log_handler = configure_logging(args.log_level)

    settings = Settings.from_env(args.env_file)
    if args.pair:
        settings.pair = args.pair.upper()
    if args.paper:
        settings.paper_trading = True
    replay_db = Path(args.replay_db) if args.replay_db else None
    replay_enabled = replay_db is not None
    if replay_enabled:
        settings.paper_trading = True
        settings.use_websocket = False
        settings.use_private_websocket = False

    snapshot = RuntimeSnapshot(
        pair=settings.pair,
        mode="Replay" if replay_enabled else ("Paper" if settings.paper_trading else "Live"),
        websocket=settings.use_websocket,
        recorder=settings.recorder_enabled,
        kill_switch=settings.kill_switch_enabled,
        recorder_path=str(settings.recorder_path),
        base_balance=Decimal("0"),
        quote_balance=Decimal("0"),
        base_balance_available=Decimal("0"),
        base_balance_locked=Decimal("0"),
        quote_balance_available=Decimal("0"),
        quote_balance_locked=Decimal("0"),
        trade_amount=settings.trade_amount,
        max_position_limit=settings.max_position,
        min_confidence=settings.min_confidence,
        edge_threshold=settings.edge_threshold,
        maker_fee_rate=settings.maker_fee_rate,
        taker_fee_rate=settings.taker_fee_rate,
        kill_switch_drawdown_pct=settings.kill_switch_max_drawdown_pct,
        kill_switch_max_loss=settings.kill_switch_max_loss_quote,
        equity_history=[],
    )
    runtime_ui = RuntimeUI(console, snapshot, log_provider=log_handler.tail)

    strategy = AIStrategy(settings)
    pipelines: list[StrategyPipeline] = []
    model_state_dir = Path(settings.data_dir) / "models"
    model_state_dir.mkdir(parents=True, exist_ok=True)
    pair_slug = settings.pair.replace("/", "_").replace(" ", "_").lower()
    for profile in _parse_pipeline_profiles(settings):
        pipeline_controller = AIController(strategy)
        profile_slug = profile.name.replace(" ", "_").lower()
        predictor_state = model_state_dir / f"{pair_slug}_{profile_slug}_predictor.npz"
        pipeline_predictor = PricePredictor(
            lookback=profile.lookback,
            horizon=profile.horizon,
            model_type=settings.predictor_type,
            model_params=settings.predictor_model_params(),
            state_path=predictor_state,
        )
        pipelines.append(
            StrategyPipeline(
                name=profile.name,
                predictor=pipeline_predictor,
                controller=pipeline_controller,
                weight=profile.weight,
            )
        )
    market_data = MarketDataProvider(
        settings.pair,
        intervals=list(settings.candle_intervals),
        history_size=settings.candle_history_size,
    )
    recorder = MarketRecorder(settings.recorder_path) if settings.recorder_enabled and not replay_enabled else None
    notifier = LoggingNotifier() if settings.notifier_enabled else None

    async def _runner() -> None:
        with console.status("[bold green]Connecting to Ripio…", spinner="dots"):
            client_context = RipioClient(
                base_url=settings.base_url,
                credentials=settings.credentials,
                timestamp_tolerance=settings.timestamp_tolerance,
                time_sync_interval=settings.time_sync_interval,
            )
        async with client_context as client:
            trade_feed = None
            balance_feed = None
            orderbook_feed = None
            if replay_enabled:
                start_ts = _parse_timestamp(args.replay_start)
                end_ts = _parse_timestamp(args.replay_end)
                trades = _load_replay_trades(
                    replay_db,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    limit=args.replay_max_trades,
                )
                if not trades:
                    logging.getLogger(__name__).error("No trades found for the requested replay window.")
                    return
                trade_feed = ReplayTradeFeed(trades, batch_size=args.replay_batch_size)
                balances = _load_replay_balances(replay_db, start_ts=start_ts, end_ts=end_ts)
                if balances:
                    balance_feed = ReplayBalanceFeed(balances)
                orderbook_feed = ReplayOrderbookFeed()
            executor = (
                PaperOrderExecutor()
                if settings.paper_trading
                else LiveOrderExecutor(client=client, settings=settings)
            )
            kill_switch = None
            if settings.kill_switch_enabled and settings.credentials and not replay_enabled:
                ks_config = KillSwitchConfig(
                    enabled=settings.kill_switch_enabled,
                    max_drawdown_pct=settings.kill_switch_max_drawdown_pct,
                    max_loss_quote=settings.kill_switch_max_loss_quote,
                    check_interval=settings.kill_switch_check_interval,
                )
                kill_switch = KillSwitch(
                    config=ks_config,
                    base_currency=settings.base_currency,
                    quote_currency=settings.quote_currency,
                    client=client,
                    notifier=notifier,
                    recorder=recorder,
                )
            risk_manager = RiskManager(
                RiskManagerConfig(
                    warning_drawdown_pct=settings.risk_warning_drawdown_pct,
                    hard_drawdown_pct=max(
                        settings.kill_switch_max_drawdown_pct, settings.risk_warning_drawdown_pct
                    ),
                    recovery_cooldown=settings.risk_recovery_cooldown,
                    recovery_factor=settings.risk_recovery_factor,
                    trade_reduction_factor=settings.risk_trade_reduction,
                )
            )
            bot = TradingBot(
                client=client,
                settings=settings,
                executor=executor,
                pipelines=pipelines,
                market_data=market_data,
                recorder=recorder,
                notifier=notifier,
                kill_switch=kill_switch,
                risk_manager=risk_manager,
                trade_feed=trade_feed,
                balance_feed=balance_feed,
                orderbook_feed=orderbook_feed,
                ui=runtime_ui,
            )
            await bot.run()

    try:
        asyncio.run(_runner())
    except KeyboardInterrupt:
        logging.getLogger(__name__).info("Shutting down gracefully")
    finally:
        if recorder:
            recorder.close()
