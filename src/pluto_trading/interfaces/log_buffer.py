from __future__ import annotations

import logging
from collections import deque
from typing import Deque, List


class LogBufferHandler(logging.Handler):
    """Captures recent log lines for display in the CLI UI."""

    def __init__(self, max_lines: int = 50) -> None:
        super().__init__()
        self._buffer: Deque[str] = deque(maxlen=max_lines)
        self._max_lines = max_lines

    def emit(self, record: logging.LogRecord) -> None:  # pragma: no cover - side-effect
        try:
            msg = self.format(record)
        except Exception:
            msg = record.getMessage()
        self._buffer.append(msg)

    def tail(self, limit: int = 10) -> List[str]:
        if limit <= 0:
            return list(self._buffer)
        return list(self._buffer)[-limit:]
