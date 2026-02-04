from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Optional


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class DecisionAction(str, Enum):
    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"


@dataclass(slots=True)
class Trade:
    """Normalized trade payload."""

    id: str
    price: Decimal
    amount: Decimal
    timestamp: int
    taker_side: Optional[str] = None
    total_value: Optional[Decimal] = None

    @classmethod
    def from_api(cls, payload: dict) -> "Trade":
        try:
            price = Decimal(str(payload.get("price")))
        except (InvalidOperation, TypeError):
            price = Decimal("0")
        try:
            amount = Decimal(str(payload.get("amount")))
        except (InvalidOperation, TypeError):
            amount = Decimal("0")
        total_value = payload.get("total_value")
        try:
            total_val_dec = Decimal(str(total_value)) if total_value is not None else None
        except (InvalidOperation, TypeError):
            total_val_dec = None

        return cls(
            id=str(payload.get("id")),
            price=price,
            amount=amount,
            timestamp=int(payload.get("timestamp", 0)),
            taker_side=(payload.get("taker_side") or None),
            total_value=total_val_dec,
        )


@dataclass(slots=True)
class Decision:
    action: DecisionAction
    confidence: float
    target_price: Optional[Decimal]
    predicted_return: float
    reason: str


@dataclass(slots=True)
class Balance:
    currency: str
    available: Decimal
    locked: Decimal


@dataclass(slots=True)
class OrderDraft:
    pair: str
    side: OrderSide
    type: str
    amount: Decimal
    price: Optional[Decimal] = None
    post_only: Optional[bool] = None
    immediate_or_cancel: Optional[bool] = None
    fill_or_kill: Optional[bool] = None
