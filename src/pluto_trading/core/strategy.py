from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
from typing import Optional

from ..config import Settings
from .models import Decision, DecisionAction


@dataclass(slots=True)
class StrategyState:
    position: Decimal = Decimal("0")


class AIStrategy:
    """Derives trading signals from AI predictions."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def decide(
        self,
        *,
        predicted_return: float,
        last_price: Decimal,
        state: StrategyState,
    ) -> Decision:
        if math.isnan(predicted_return):
            return Decision(
                action=DecisionAction.HOLD,
                confidence=0.0,
                target_price=None,
                predicted_return=0.0,
                reason="prediction is NaN",
            )

        edge = abs(predicted_return)
        if edge < self.settings.edge_threshold:
            return Decision(
                action=DecisionAction.HOLD,
                confidence=edge / self.settings.edge_threshold,
                target_price=None,
                predicted_return=predicted_return,
                reason="edge below threshold",
            )

        action = DecisionAction.BUY if predicted_return > 0 else DecisionAction.SELL
        confidence = min(0.99, edge / (edge + self.settings.edge_threshold))
        target_price: Optional[Decimal] = None
        if self.settings.order_type == "limit":
            improvement = Decimal(str(self.settings.price_improvement))
            if action == DecisionAction.BUY:
                target = last_price * (Decimal("1") - improvement)
            else:
                target = last_price * (Decimal("1") + improvement)
            target_price = target.quantize(Decimal("0.00000001"), rounding=ROUND_DOWN)

        self._log_state(action, confidence, target_price, state)

        return Decision(
            action=action,
            confidence=confidence,
            target_price=target_price,
            predicted_return=predicted_return,
            reason="prediction signal",
        )

    def _log_state(
        self,
        action: DecisionAction,
        confidence: float,
        target_price: Optional[Decimal],
        state: StrategyState,
    ) -> None:
        # Placeholder for future analytics hooks.
        _ = (action, confidence, target_price, state)
