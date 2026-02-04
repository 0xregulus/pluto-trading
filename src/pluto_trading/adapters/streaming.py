from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from typing import Optional, Any, Tuple

import websockets
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK

from ..core.models import Trade

LOG = logging.getLogger(__name__)


class TradeWebsocketStream:
    """Maintains a websocket subscription for trade updates."""

    def __init__(
        self,
        *,
        pair: str,
        url: str,
        ping_interval: float = 20.0,
        reconnect_delay: float = 5.0,
        queue_size: int = 256,
    ) -> None:
        self.pair = pair.upper()
        self.url = url
        self.ping_interval = ping_interval
        self.reconnect_delay = reconnect_delay
        self.queue: asyncio.Queue[list[Trade]] = asyncio.Queue(maxsize=queue_size)
        self._task: Optional[asyncio.Task[None]] = None
        self._running = False
        self._last_message: float = 0.0
        self._last_connect: float = 0.0
        self._reconnects: int = 0
        self._connected: bool = False

    async def start(self) -> None:
        if self._task is not None:
            return
        self._running = True
        self._task = asyncio.create_task(self._run(), name="trade-websocket-stream")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def next_batch(self, timeout: float) -> list[Trade]:
        """Return the next batch of trades, aggregating everything queued within the timeout."""
        try:
            trades = await asyncio.wait_for(self.queue.get(), timeout)
        except asyncio.TimeoutError:
            return []

        batch = list(trades)
        while True:
            try:
                batch.extend(self.queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return batch

    async def _run(self) -> None:
        topic = f"trade@{self.pair}"
        while self._running:
            try:
                async with websockets.connect(
                    self.url,
                    ping_interval=None,  # custom ping using JSON method
                    ping_timeout=None,
                    max_queue=None,
                ) as ws:
                    LOG.info("Connected to Ripio websocket stream for %s", self.pair)
                    self._connected = True
                    self._last_connect = time.time()
                    await self._subscribe(ws, topic)
                    ping_task = asyncio.create_task(self._ping_loop(ws), name="trade-ws-ping")
                    try:
                        async for raw in ws:
                            trades = self._parse_message(raw)
                            if trades:
                                self._last_message = time.time()
                                await self._enqueue(trades)
                    finally:
                        ping_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await ping_task
            except (ConnectionClosedError, ConnectionClosedOK) as exc:
                LOG.warning("Websocket connection closed (%s): %s", self.pair, exc)
                self._connected = False
                self._reconnects += 1
            except Exception as exc:  # pragma: no cover - network issues
                LOG.warning("Websocket error (%s): %s", self.pair, exc)
                self._connected = False
                self._reconnects += 1
            await asyncio.sleep(self.reconnect_delay)

    async def _subscribe(self, ws: websockets.WebSocketClientProtocol, topic: str) -> None:
        payload = {"method": "subscribe", "topics": [topic]}
        await ws.send(json.dumps(payload))

    async def _ping_loop(self, ws: websockets.WebSocketClientProtocol) -> None:
        if self.ping_interval <= 0:
            return
        while True:
            await asyncio.sleep(self.ping_interval)
            try:
                await ws.send('{"method":"ping"}')
            except Exception:
                LOG.debug("Ping loop stopping for %s due to send failure", self.pair)
                break

    async def _enqueue(self, trades: list[Trade]) -> None:
        try:
            self.queue.put_nowait(trades)
        except asyncio.QueueFull:
            LOG.warning("Trade queue full, dropping oldest batch")
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:  # pragma: no cover
                pass
            await self.queue.put(trades)

    def _parse_message(self, raw: str) -> list[Trade]:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            LOG.debug("Ignoring non-JSON websocket message: %s", raw)
            return []

        topic = payload.get("topic", "")
        if not str(topic).startswith("trade@"):
            return []
        body = payload.get("body")
        if body is None:
            return []
        trades: list[Trade] = []
        if isinstance(body, list):
            for item in body:
                trades.append(Trade.from_api(item))
        elif isinstance(body, dict):
            trades.append(Trade.from_api(body))
        return trades

    def health(self) -> dict[str, Any]:
        return {
            "connected": self._connected,
            "last_message": self._last_message,
            "last_connect": self._last_connect,
            "reconnects": self._reconnects,
        }


class OrderBookWebsocketStream:
    """Maintains a websocket subscription for orderbook level 2 updates."""

    def __init__(
        self,
        *,
        pair: str,
        url: str,
        ping_interval: float = 20.0,
        reconnect_delay: float = 5.0,
        queue_size: int = 32,
    ) -> None:
        self.pair = pair.upper()
        self.url = url
        self.ping_interval = ping_interval
        self.reconnect_delay = reconnect_delay
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=queue_size)
        self._task: Optional[asyncio.Task[None]] = None
        self._running = False
        self._last_message: float = 0.0
        self._last_connect: float = 0.0
        self._reconnects: int = 0
        self._connected: bool = False

    async def start(self) -> None:
        if self._task is not None:
            return
        self._running = True
        self._task = asyncio.create_task(self._run(), name="orderbook-websocket-stream")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def next_snapshot(self) -> dict[str, Any]:
        return await self.queue.get()

    async def _run(self) -> None:
        topic = f"orderbook/level_2@{self.pair}"
        while self._running:
            try:
                async with websockets.connect(
                    self.url,
                    ping_interval=None,
                    ping_timeout=None,
                    max_queue=None,
                ) as ws:
                    LOG.info("Connected to Ripio orderbook stream for %s", self.pair)
                    self._connected = True
                    self._last_connect = time.time()
                    await self._subscribe(ws, topic)
                    ping_task = asyncio.create_task(self._ping_loop(ws), name="orderbook-ws-ping")
                    try:
                        async for raw in ws:
                            snapshot = self._parse_message(raw)
                            if snapshot is not None:
                                self._last_message = time.time()
                                await self._enqueue(snapshot)
                    finally:
                        ping_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await ping_task
            except (ConnectionClosedError, ConnectionClosedOK) as exc:
                LOG.warning("Orderbook websocket closed (%s): %s", self.pair, exc)
                self._connected = False
                self._reconnects += 1
            except Exception as exc:  # pragma: no cover
                LOG.warning("Orderbook websocket error (%s): %s", self.pair, exc)
                self._connected = False
                self._reconnects += 1
            await asyncio.sleep(self.reconnect_delay)

    async def _subscribe(self, ws: websockets.WebSocketClientProtocol, topic: str) -> None:
        payload = {"method": "subscribe", "topics": [topic]}
        await ws.send(json.dumps(payload))

    async def _ping_loop(self, ws: websockets.WebSocketClientProtocol) -> None:
        if self.ping_interval <= 0:
            return
        while True:
            await asyncio.sleep(self.ping_interval)
            try:
                await ws.send('{"method":"ping"}')
            except Exception:
                LOG.debug("Orderbook ping loop stopping for %s", self.pair)
                break

    async def _enqueue(self, snapshot: dict[str, Any]) -> None:
        try:
            self.queue.put_nowait(snapshot)
        except asyncio.QueueFull:
            try:
                _ = self.queue.get_nowait()
            except asyncio.QueueEmpty:  # pragma: no cover
                pass
            await self.queue.put(snapshot)

    def _parse_message(self, raw: str) -> Optional[dict[str, Any]]:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return None
        topic = payload.get("topic", "")
        if not str(topic).startswith("orderbook/level_2@"):
            return None
        body = payload.get("body")
        if not isinstance(body, dict):
            return None
        return body

    def health(self) -> dict[str, Any]:
        return {
            "connected": self._connected,
            "last_message": self._last_message,
            "last_connect": self._last_connect,
            "reconnects": self._reconnects,
        }


class PrivateWebsocketStream:
    """Maintains a websocket subscription for private topics (order status, balances, user trades)."""

    def __init__(
        self,
        *,
        url: str,
        api_token: str,
        api_secret: str,
        topics: list[str],
        ping_interval: float = 20.0,
        reconnect_delay: float = 5.0,
        queue_size: int = 128,
    ) -> None:
        self.url = url
        self.api_token = api_token
        self.api_secret = api_secret
        self.topics = topics
        self.ping_interval = ping_interval
        self.reconnect_delay = reconnect_delay
        self.queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=queue_size)
        self._task: Optional[asyncio.Task[None]] = None
        self._running = False
        self._last_message: float = 0.0
        self._last_connect: float = 0.0
        self._reconnects: int = 0
        self._connected: bool = False

    async def start(self) -> None:
        if self._task is not None:
            return
        self._running = True
        self._task = asyncio.create_task(self._run(), name="private-websocket-stream")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def next_event(self) -> tuple[str, Any]:
        return await self.queue.get()

    async def _run(self) -> None:
        while self._running:
            try:
                async with websockets.connect(
                    self.url,
                    ping_interval=None,
                    ping_timeout=None,
                    max_queue=None,
                ) as ws:
                    LOG.info("Connected to Ripio private websocket (%s)", ",".join(self.topics))
                    self._connected = True
                    self._last_connect = time.time()
                    await self._subscribe(ws)
                    ping_task = asyncio.create_task(self._ping_loop(ws), name="private-ws-ping")
                    try:
                        async for raw in ws:
                            event = self._parse_message(raw)
                            if event:
                                self._last_message = time.time()
                                try:
                                    self.queue.put_nowait(event)
                                except asyncio.QueueFull:
                                    LOG.warning("Private websocket queue full, dropping %s event", event[0])
                    finally:
                        ping_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await ping_task
            except (ConnectionClosedError, ConnectionClosedOK) as exc:
                LOG.warning("Private websocket connection closed: %s", exc)
                self._connected = False
                self._reconnects += 1
            except Exception as exc:  # pragma: no cover - network issues
                LOG.warning("Private websocket error: %s", exc)
                self._connected = False
                self._reconnects += 1
            if self._running:
                await asyncio.sleep(self.reconnect_delay)

    async def _subscribe(self, ws: websockets.WebSocketClientProtocol) -> None:
        payload = {
            "method": "subscribe",
            "topics": self.topics,
            "token": self.api_token,
        }
        await ws.send(json.dumps(payload))

    async def _ping_loop(self, ws: websockets.WebSocketClientProtocol) -> None:
        if self.ping_interval <= 0:
            return
        while True:
            await asyncio.sleep(self.ping_interval)
            try:
                await ws.send('{"method":"ping"}')
            except Exception:
                LOG.debug("Private websocket ping loop stopping due to send failure")
                break

    def _parse_message(self, raw: str) -> Optional[Tuple[str, Any]]:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            LOG.debug("Ignoring non-JSON private websocket message: %s", raw)
            return None
        topic = payload.get("topic") or payload.get("event") or payload.get("channel")
        if not topic:
            return None
        body = payload.get("body") or payload.get("data") or payload.get("payload")
        return str(topic), body

    def health(self) -> dict[str, Any]:
        return {
            "connected": self._connected,
            "last_message": self._last_message,
            "last_connect": self._last_connect,
            "reconnects": self._reconnects,
        }
