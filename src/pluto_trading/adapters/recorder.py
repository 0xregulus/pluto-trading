from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ..core.models import Trade


@dataclass
class BalanceSnapshot:
    timestamp: int
    base: float
    quote: float
    equity: float


class MarketRecorder:
    """Stores trade and balance data for later analysis."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._lock = asyncio.Lock()
        self._initialize_schema()

    def close(self) -> None:
        self._conn.close()

    async def record_trades(self, trades: Iterable[Trade]) -> None:
        trades_list = list(trades)
        if not trades_list:
            return
        async with self._lock:
            await asyncio.to_thread(self._record_trades_sync, trades_list)

    async def record_balance(self, snapshot: BalanceSnapshot) -> None:
        async with self._lock:
            await asyncio.to_thread(self._record_balance_sync, snapshot)

    def _initialize_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id TEXT PRIMARY KEY,
                    timestamp INTEGER,
                    price REAL,
                    amount REAL,
                    taker_side TEXT,
                    total_value REAL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS balances (
                    timestamp INTEGER PRIMARY KEY,
                    base REAL,
                    quote REAL,
                    equity REAL
                )
                """
            )

    def _record_trades_sync(self, trades: list[Trade]) -> None:
        with self._conn:
            self._conn.executemany(
                """
                INSERT OR IGNORE INTO trades (id, timestamp, price, amount, taker_side, total_value)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        trade.id,
                        trade.timestamp,
                        float(trade.price),
                        float(trade.amount),
                        trade.taker_side,
                        float(trade.total_value or 0),
                    )
                    for trade in trades
                ],
            )

    def _record_balance_sync(self, snapshot: BalanceSnapshot) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO balances (timestamp, base, quote, equity)
                VALUES (?, ?, ?, ?)
                """,
                (snapshot.timestamp, snapshot.base, snapshot.quote, snapshot.equity),
            )
