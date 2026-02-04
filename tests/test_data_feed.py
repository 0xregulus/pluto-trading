from __future__ import annotations

from decimal import Decimal

from pluto_trading.adapters.data_feed import ReplayBalanceFeed, ReplayOrderbookFeed, ReplayTradeFeed
from pluto_trading.adapters.recorder import BalanceSnapshot
from pluto_trading.core.models import Trade


def test_replay_trade_feed_batches():
    trades = [
        Trade(id="t1", price=Decimal("100"), amount=Decimal("0.01"), timestamp=1),
        Trade(id="t2", price=Decimal("101"), amount=Decimal("0.01"), timestamp=2),
        Trade(id="t3", price=Decimal("102"), amount=Decimal("0.01"), timestamp=3),
        Trade(id="t4", price=Decimal("103"), amount=Decimal("0.01"), timestamp=4),
        Trade(id="t5", price=Decimal("104"), amount=Decimal("0.01"), timestamp=5),
    ]
    feed = ReplayTradeFeed(trades, batch_size=2)

    first = asyncio_run(feed.next_trades(0))
    second = asyncio_run(feed.next_trades(0))
    third = asyncio_run(feed.next_trades(0))
    fourth = asyncio_run(feed.next_trades(0))

    assert [t.id for t in first] == ["t1", "t2"]
    assert [t.id for t in second] == ["t3", "t4"]
    assert [t.id for t in third] == ["t5"]
    assert fourth == []
    assert feed.is_done()


def test_replay_balance_feed_returns_latest_snapshot():
    snapshots = [
        BalanceSnapshot(timestamp=1000, base=1.0, quote=100.0, equity=200.0),
        BalanceSnapshot(timestamp=2000, base=1.5, quote=90.0, equity=210.0),
    ]
    feed = ReplayBalanceFeed(snapshots)

    assert feed.snapshot_for(500) is None
    first = feed.snapshot_for(1500)
    assert first and first.base == 1.0
    second = feed.snapshot_for(2500)
    assert second and second.base == 1.5


def test_replay_orderbook_feed_is_stub():
    feed = ReplayOrderbookFeed()
    snapshot = feed.snapshot_for(1234)
    assert snapshot == {"bids": [], "asks": []}


def asyncio_run(coro):
    import asyncio

    return asyncio.run(coro)
