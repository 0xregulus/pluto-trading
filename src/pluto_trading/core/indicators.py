from __future__ import annotations

import logging
from dataclasses import dataclass, field
from decimal import Decimal
from typing import List, Optional

import httpx

LOG = logging.getLogger(__name__)


@dataclass(slots=True)
class ExternalIndicators:
    rsi: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_histogram: Optional[float] = None
    fear_greed: Optional[int] = None
    fear_greed_history: List[int] = field(default_factory=list)
    updated_at: float = 0.0


def compute_rsi(closes: List[Decimal], period: int = 14) -> Optional[float]:
    if len(closes) <= period:
        return None
    gains = []
    losses = []
    for prev, current in zip(closes[-period - 1 : -1], closes[-period:]):
        change = float(current - prev)
        if change >= 0:
            gains.append(change)
            losses.append(0.0)
        else:
            gains.append(0.0)
            losses.append(abs(change))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


CMC_FEAR_GREED_ENDPOINT = "https://pro-api.coinmarketcap.com/v3/fear-and-greed/latest"
CMC_FEAR_GREED_HISTORY_ENDPOINT = "https://pro-api.coinmarketcap.com/v3/fear-and-greed/historical"


def _extract_fg_value(payload: object) -> Optional[int]:
    def _coerce(val: object) -> Optional[int]:
        try:
            return int(float(str(val).strip()))
        except (TypeError, ValueError):
            return None

    def _normalize_key(key: object) -> str:
        if not isinstance(key, str):
            key = str(key)
        return "".join(ch for ch in key.lower() if ch.isalnum())

    if isinstance(payload, dict):
        for raw_key, value in payload.items():
            normalized = _normalize_key(raw_key)
            if normalized in {"value", "score"}:
                coerced = _coerce(value)
                if coerced is not None:
                    return coerced
        for value in payload.values():
            nested = _extract_fg_value(value)
            if nested is not None:
                return nested
    elif isinstance(payload, list):
        for item in payload:
            value = _extract_fg_value(item)
            if value is not None:
                return value
    return None


def _extract_fg_series(payload: object) -> List[int]:
    series: List[int] = []
    if isinstance(payload, list):
        for item in payload:
            value = _extract_fg_value(item)
            if value is not None:
                series.append(value)
    elif isinstance(payload, dict):
        values = payload.get("data")
        if values is not None:
            series.extend(_extract_fg_series(values))
        else:
            value = _extract_fg_value(payload)
            if value is not None:
                series.append(value)
    return series


async def fetch_fear_greed(
    session: httpx.AsyncClient,
    api_key: Optional[str],
    *,
    history_points: int = 5,
) -> tuple[Optional[int], List[int]]:
    if not api_key:
        LOG.debug("CoinMarketCap API key not configured; skipping Fear & Greed fetch")
        return None, []
    headers = {"X-CMC_PRO_API_KEY": api_key}
    latest_value: Optional[int] = None
    history_values: List[int] = []
    try:
        response = await session.get(CMC_FEAR_GREED_ENDPOINT, headers=headers)
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data", payload)
        latest_value = _extract_fg_value(data)
    except Exception as exc:  # pragma: no cover - network failures
        LOG.debug("Failed to fetch CoinMarketCap Fear & Greed index: %s", exc)
    try:
        params = {"limit": history_points}
        response = await session.get(CMC_FEAR_GREED_HISTORY_ENDPOINT, headers=headers, params=params)
        response.raise_for_status()
        history_payload = response.json()
        history_data = history_payload.get("data", history_payload)
        history_values = _extract_fg_series(history_data)[:history_points]
    except Exception as exc:  # pragma: no cover - network failures
        LOG.debug("Failed to fetch CoinMarketCap Fear & Greed history: %s", exc)
    return latest_value, history_values


def _ema_series(values: List[float], period: int) -> List[float]:
    if len(values) < period or period <= 0:
        return []
    k = 2 / (period + 1)
    ema = sum(values[:period]) / period
    series = [ema]
    for price in values[period:]:
        ema = price * k + ema * (1 - k)
        series.append(ema)
    return series


def compute_macd(
    closes: List[Decimal],
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
) -> Optional[tuple[float, float, float]]:
    if len(closes) < slow_period + signal_period or slow_period <= fast_period:
        return None
    prices = [float(close) for close in closes]
    fast_ema = _ema_series(prices, fast_period)
    slow_ema = _ema_series(prices, slow_period)
    if not fast_ema or not slow_ema:
        return None
    fast_aligned = fast_ema[-len(slow_ema):]
    macd_series = [fast - slow for fast, slow in zip(fast_aligned, slow_ema)]
    signal_series = _ema_series(macd_series, signal_period)
    if not signal_series:
        return None
    macd_value = macd_series[-1]
    signal_value = signal_series[-1]
    histogram = macd_value - signal_value
    return macd_value, signal_value, histogram
