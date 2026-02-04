from __future__ import annotations

import asyncio
from typing import Any, Iterable, Optional, Protocol

from ..config import Settings
from ..core.models import Trade
from .recorder import BalanceSnapshot
from .client import RipioClient, trades_from_payload
from .streaming import TradeWebsocketStream


class TradeFeed(Protocol):
    async def start(self) -> None:
        ...

    async def stop(self) -> None:
        ...

    async def next_trades(self, timeout: float) -> list[Trade]:
        ...

    def is_done(self) -> bool:
        return False

    def should_throttle(self) -> bool:
        return False

    def is_live(self) -> bool:
        return True

    def health(self) -> dict[str, Any]:
        return {}


class BalanceFeed(Protocol):
    def snapshot_for(self, timestamp_ms: int) -> Optional[BalanceSnapshot]:
        ...

    def is_live(self) -> bool:
        return True


class OrderbookFeed(Protocol):
    def snapshot_for(self, timestamp_ms: int) -> Optional[dict[str, Any]]:
        ...

    def is_live(self) -> bool:
        return True


class LiveTradeFeed:
    def __init__(self, client: RipioClient, settings: Settings) -> None:
        self.client = client
        self.settings = settings
        self._stream: Optional[TradeWebsocketStream] = None
        self._rest_cursor: Optional[str] = None

    async def start(self) -> None:
        if not self.settings.use_websocket:
            return
        if self._stream is None:
            self._stream = TradeWebsocketStream(
                pair=self.settings.pair,
                url=self.settings.websocket_url,
                ping_interval=self.settings.websocket_ping_interval,
                reconnect_delay=self.settings.websocket_reconnect_delay,
            )
        await self._stream.start()

    async def stop(self) -> None:
        if self._stream:
            await self._stream.stop()
            self._stream = None

    async def next_trades(self, timeout: float) -> list[Trade]:
        if self._stream:
            return await self._stream.next_batch(timeout)
        payload = await self.client.get_public_trades(
            self.settings.pair,
            page_size=max(self.settings.lookback_window, 200),
            cursor=self._rest_cursor,
        )
        self._rest_cursor = payload.get("nc")
        return trades_from_payload(payload)

    def should_throttle(self) -> bool:
        return not self.settings.use_websocket

    def is_live(self) -> bool:
        return True

    def health(self) -> dict[str, Any]:
        return self._stream.health() if self._stream else {}


class ReplayTradeFeed:
    def __init__(self, trades: Iterable[Trade], *, batch_size: int = 200) -> None:
        self._iterator = iter(trades)
        self._batch_size = max(1, batch_size)
        self._done = False

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def next_trades(self, timeout: float) -> list[Trade]:
        if self._done:
            return []
        batch: list[Trade] = []
        for _ in range(self._batch_size):
            try:
                batch.append(next(self._iterator))
            except StopIteration:
                self._done = True
                break
        if not batch and timeout > 0:
            await asyncio.sleep(0)
        return batch

    def is_done(self) -> bool:
        return self._done

    def should_throttle(self) -> bool:
        return False

    def is_live(self) -> bool:
        return False

    def health(self) -> dict[str, Any]:
        return {}


class ReplayBalanceFeed:
    def __init__(self, snapshots: Iterable[BalanceSnapshot]) -> None:
        self._snapshots = sorted(list(snapshots), key=lambda item: item.timestamp)
        self._cursor = 0
        self._latest: Optional[BalanceSnapshot] = None

    def snapshot_for(self, timestamp_ms: int) -> Optional[BalanceSnapshot]:
        while self._cursor < len(self._snapshots):
            candidate = self._snapshots[self._cursor]
            if candidate.timestamp > timestamp_ms:
                break
            self._latest = candidate
            self._cursor += 1
        return self._latest

    def is_live(self) -> bool:
        return False


class ReplayOrderbookFeed:
    def snapshot_for(self, timestamp_ms: int) -> Optional[dict[str, Any]]:
        return {"bids": [], "asks": []}

    def is_live(self) -> bool:
        return False
