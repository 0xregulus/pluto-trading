from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import List

from .ai import PredictionResult, PricePredictor
from .models import Decision, DecisionAction
from .strategy import AIStrategy, StrategyState


@dataclass(slots=True)
class ControllerAction:
    decision: Decision
    controller: str = "default"


@dataclass(slots=True)
class StrategyPipeline:
    name: str
    predictor: PricePredictor
    controller: "BaseController"
    state: StrategyState = field(default_factory=StrategyState)
    weight: float = 1.0


class BaseController:
    def evaluate(self, prediction: PredictionResult, state: StrategyState) -> List[ControllerAction]:
        raise NotImplementedError


class AIController(BaseController):
    """Thin wrapper that converts predictions into controller actions."""

    def __init__(self, strategy: AIStrategy) -> None:
        self.strategy = strategy

    def evaluate(self, prediction: PredictionResult, state: StrategyState) -> List[ControllerAction]:
        last_price = Decimal(str(prediction.last_price))
        decision = self.strategy.decide(
            predicted_return=prediction.predicted_return,
            last_price=last_price,
            state=state,
        )
        if decision.action == DecisionAction.HOLD:
            return []
        return [ControllerAction(decision=decision)]
