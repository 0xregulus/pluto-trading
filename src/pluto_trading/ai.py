"""Compatibility layer exposing core AI utilities at the package root."""

from .core import ai as _core_ai

IndicatorFeatureSnapshot = _core_ai.IndicatorFeatureSnapshot
PredictionResult = _core_ai.PredictionResult
PricePredictor = _core_ai.PricePredictor

__all__ = [
    "IndicatorFeatureSnapshot",
    "PredictionResult",
    "PricePredictor",
]
