from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Awaitable, Callable, Deque

import numpy as np


class TimeSynchronizer:
    """Maintains an offset between local and server clocks."""

    def __init__(self, *, max_samples: int = 5) -> None:
        self._offsets: Deque[float] = deque(maxlen=max_samples)
        self._lock = asyncio.Lock()
        self._initialized = asyncio.Event()

    @property
    def initialized(self) -> bool:
        return self._initialized.is_set()

    def clear(self) -> None:
        self._offsets.clear()
        self._initialized.clear()

    async def update(self, time_provider: Callable[[], Awaitable[int]]) -> None:
        async with self._lock:
            send_ms = time.perf_counter() * 1e3
            server_time_ms = await time_provider()
            recv_ms = time.perf_counter() * 1e3
            midpoint_ms = (send_ms + recv_ms) / 2.0
            offset = server_time_ms - midpoint_ms
            self._offsets.append(offset)
            self._initialized.set()

    def time_ms(self) -> int:
        if not self._offsets:
            return int(time.time() * 1e3)
        offsets = np.array(self._offsets, dtype=float)
        median = float(np.median(offsets))
        weights = np.arange(1, len(offsets) * 2 + 1, 2, dtype=float)
        weighted = float(np.average(offsets, weights=weights))
        offset = float(np.mean([median, weighted]))
        return int(time.perf_counter() * 1e3 + offset)

    def time(self) -> float:
        return self.time_ms() / 1e3
