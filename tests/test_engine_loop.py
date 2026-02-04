from __future__ import annotations

import asyncio
from dataclasses import dataclass
from decimal import Decimal

from pluto_trading.core.loop import EngineLoop
from pluto_trading.core.models import Trade


@dataclass
class DummyFeed:
    batches: list[list[Trade]]
    throttle: bool = False

    def __post_init__(self) -> None:
        self._index = 0
        self._done = False

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def next_trades(self, timeout: float) -> list[Trade]:
        if self._index >= len(self.batches):
            self._done = True
            return []
        batch = self.batches[self._index]
        self._index += 1
        if self._index >= len(self.batches) and not batch:
            self._done = True
        return batch

    def is_done(self) -> bool:
        return self._done

    def should_throttle(self) -> bool:
        return self.throttle

    def is_live(self) -> bool:
        return False


def _trade(i: int) -> Trade:
    return Trade(
        id=f"t{i}",
        price=Decimal("100.0"),
        amount=Decimal("0.01"),
        timestamp=1_700_000_000_000 + i,
    )


def test_engine_loop_processes_and_idles():
    processed: list[int] = []
    idle_calls: list[bool] = []
    refresh_calls = 0

    async def process_trades(trades: list[Trade]) -> None:
        processed.append(len(trades))

    async def refresh_live() -> None:
        nonlocal refresh_calls
        refresh_calls += 1

    async def on_idle(done: bool) -> None:
        idle_calls.append(done)

    async def on_api_error(exc: Exception) -> None:
        raise AssertionError(f"unexpected api error: {exc}")

    async def on_credentials_error(exc: Exception) -> None:
        raise AssertionError(f"unexpected credentials error: {exc}")

    async def on_unexpected_error(exc: Exception) -> None:
        raise AssertionError(f"unexpected error: {exc}")

    feed = DummyFeed(
        batches=[
            [],  # idle
            [_trade(1), _trade(2)],
            [],  # done
        ]
    )

    async def runner() -> None:
        loop = EngineLoop(
            trade_feed=feed,
            poll_interval=0.0,
            is_live=False,
            should_continue=lambda: True,
            process_trades=process_trades,
            refresh_live=refresh_live,
            on_idle=on_idle,
            on_api_error=on_api_error,
            on_credentials_error=on_credentials_error,
            on_unexpected_error=on_unexpected_error,
        )
        await loop.run()

    asyncio.run(runner())

    assert processed == [2]
    assert idle_calls == [False, True]
    assert refresh_calls == 0


def test_engine_loop_routes_credentials_error():
    class CredError(RuntimeError):
        pass

    calls = {"credentials": 0, "unexpected": 0}

    async def process_trades(trades: list[Trade]) -> None:
        raise CredError("no creds")

    async def refresh_live() -> None:
        return None

    async def on_idle(done: bool) -> None:
        return None

    async def on_api_error(exc: Exception) -> None:
        raise AssertionError("api error not expected")

    async def on_credentials_error(exc: Exception) -> None:
        calls["credentials"] += 1

    async def on_unexpected_error(exc: Exception) -> None:
        calls["unexpected"] += 1

    feed = DummyFeed(batches=[[_trade(1)]])

    async def runner() -> None:
        loop = EngineLoop(
            trade_feed=feed,
            poll_interval=0.0,
            is_live=False,
            should_continue=lambda: True,
            process_trades=process_trades,
            refresh_live=refresh_live,
            on_idle=on_idle,
            on_api_error=on_api_error,
            on_credentials_error=on_credentials_error,
            on_unexpected_error=on_unexpected_error,
            credentials_error_type=CredError,
        )
        await loop.run()

    asyncio.run(runner())

    assert calls["credentials"] == 1
    assert calls["unexpected"] == 0
