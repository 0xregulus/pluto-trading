from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, Optional, Protocol, Type

from ..adapters.data_feed import TradeFeed
from .models import Trade


class AsyncHandler(Protocol):
    def __call__(self, *args, **kwargs) -> Awaitable[None]:
        ...


class EngineLoop:
    def __init__(
        self,
        *,
        trade_feed: Optional[TradeFeed],
        poll_interval: float,
        is_live: bool,
        should_continue: Callable[[], bool],
        process_trades: Callable[[list[Trade]], Awaitable[None]],
        refresh_live: Callable[[], Awaitable[None]],
        on_idle: Callable[[bool], Awaitable[None]],
        on_api_error: AsyncHandler,
        on_credentials_error: AsyncHandler,
        on_unexpected_error: AsyncHandler,
        api_error_type: Optional[Type[BaseException]] = None,
        credentials_error_type: Optional[Type[BaseException]] = None,
    ) -> None:
        self._trade_feed = trade_feed
        self._poll_interval = poll_interval
        self._is_live = is_live
        self._should_continue = should_continue
        self._process_trades = process_trades
        self._refresh_live = refresh_live
        self._on_idle = on_idle
        self._on_api_error = on_api_error
        self._on_credentials_error = on_credentials_error
        self._on_unexpected_error = on_unexpected_error
        self._api_error_type = api_error_type
        self._credentials_error_type = credentials_error_type

    async def run(self) -> None:
        while self._should_continue():
            try:
                trades = (
                    await self._trade_feed.next_trades(self._poll_interval)
                    if self._trade_feed
                    else []
                )
                if self._is_live:
                    await self._refresh_live()
            except Exception as exc:
                if self._api_error_type and isinstance(exc, self._api_error_type):
                    await self._on_api_error(exc)
                    continue
                await self._on_unexpected_error(exc)
                continue

            if not trades:
                if self._trade_feed and self._trade_feed.is_done():
                    await self._on_idle(True)
                    break
                await self._on_idle(False)
                if self._trade_feed and self._trade_feed.should_throttle():
                    await asyncio.sleep(self._poll_interval)
                continue

            try:
                await self._process_trades(trades)
            except Exception as exc:
                if self._credentials_error_type and isinstance(exc, self._credentials_error_type):
                    await self._on_credentials_error(exc)
                else:
                    await self._on_unexpected_error(exc)
            finally:
                if self._trade_feed and self._trade_feed.should_throttle():
                    await asyncio.sleep(self._poll_interval)
