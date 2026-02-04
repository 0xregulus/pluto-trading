from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from decimal import Decimal
from typing import Deque, Dict, List, Optional

from .models import Trade


@dataclass(slots=True)
class Candle:
    start_ms: int
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal


class MarketDataProvider:
    """Derives rolling candle data and last price from trade updates."""

    def __init__(self, pair: str, *, intervals: List[int], history_size: int = 120) -> None:
        self.pair = pair
        self.intervals = sorted(set(intervals))
        self.history_size = history_size
        self._candles: Dict[int, Deque[Candle]] = {
            interval: deque(maxlen=history_size) for interval in self.intervals
        }
        self._last_price: Optional[Decimal] = None
        self._last_trade_ts: Optional[int] = None

    def ingest_trades(self, trades: List[Trade]) -> None:
        for trade in trades:
            self._last_price = trade.price
            self._last_trade_ts = trade.timestamp
            for interval in self.intervals:
                self._upsert_candle(interval, trade)

    def last_price(self) -> Optional[Decimal]:
        return self._last_price

    def last_trade_timestamp(self) -> Optional[int]:
        return self._last_trade_ts

    def candles(self, interval: int) -> List[Candle]:
        return list(self._candles.get(interval, []))

    def _upsert_candle(self, interval: int, trade: Trade) -> None:
        bucket_ms = (trade.timestamp // (interval * 1000)) * interval * 1000
        bucket = self._candles[interval]
        if bucket and bucket[-1].start_ms == bucket_ms:
            candle = bucket[-1]
            candle.high = max(candle.high, trade.price)
            candle.low = min(candle.low, trade.price)
            candle.close = trade.price
            candle.volume += trade.amount
        else:
            candle = Candle(
                start_ms=bucket_ms,
                open=trade.price,
                high=trade.price,
                low=trade.price,
                close=trade.price,
                volume=trade.amount,
            )
            bucket.append(candle)
