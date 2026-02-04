from __future__ import annotations

from decimal import Decimal

from pluto_trading.core.indicators import compute_macd, compute_rsi


def test_compute_rsi_trending_up_is_high():
    closes = [Decimal(100 + i) for i in range(20)]
    rsi = compute_rsi(closes, period=14)
    assert rsi is not None
    assert rsi > 70.0


def test_compute_rsi_trending_down_is_low():
    closes = [Decimal(120 - i) for i in range(20)]
    rsi = compute_rsi(closes, period=14)
    assert rsi is not None
    assert rsi < 30.0


def test_compute_macd_returns_triplet():
    closes = [Decimal(100 + i * 0.5) for i in range(50)]
    result = compute_macd(closes, fast_period=12, slow_period=26, signal_period=9)
    assert result is not None
    macd, signal, hist = result
    assert isinstance(macd, float)
    assert isinstance(signal, float)
    assert isinstance(hist, float)
