from __future__ import annotations

import asyncio
import logging
from typing import Optional


class NotifierBase:
    """Minimal async notifier with a background queue."""

    def __init__(self, *, interval: float = 1.0) -> None:
        self._interval = interval
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._task: Optional[asyncio.Task[None]] = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="notifier-loop")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            finally:
                self._task = None

    def notify(self, message: str) -> None:
        if not message:
            return
        self._queue.put_nowait(message)

    async def _run(self) -> None:
        while True:
            try:
                message = await self._queue.get()
                await self._send_message(message)
                await asyncio.sleep(self._interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - logging safeguard
                logging.getLogger(__name__).error("Notifier error: %s", exc)

    async def _send_message(self, message: str) -> None:
        raise NotImplementedError


class LoggingNotifier(NotifierBase):
    """Default notifier that logs to the application logger."""

    def __init__(self, *, level: int = logging.INFO) -> None:
        super().__init__(interval=0.0)
        self._logger = logging.getLogger("pluto_trading.notifier")
        self._level = level

    async def _send_message(self, message: str) -> None:
        self._logger.log(self._level, message)
