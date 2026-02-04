from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Awaitable, Protocol, Union

from ..config import Settings
from .models import Decision


def estimate_fee(settings: Settings, *, price: Decimal, amount: Decimal) -> Decimal:
    fee_rate = settings.maker_fee_rate if settings.order_type == "limit" else settings.taker_fee_rate
    return price * amount * fee_rate


@dataclass(slots=True)
class ExecutionOutcome:
    order_id: str
    fill_price: Decimal
    fee: Decimal


class ExecutionAdapter(Protocol):
    def execute(
        self,
        decision: Decision,
        amount: Decimal,
        market_price: Decimal,
    ) -> Union[ExecutionOutcome, Awaitable[ExecutionOutcome]]:
        ...


def build_execution_outcome(
    settings: Settings,
    *,
    order_id: str,
    decision: Decision,
    amount: Decimal,
    market_price: Decimal,
) -> ExecutionOutcome:
    fill_price = decision.target_price or market_price
    fee = estimate_fee(settings, price=fill_price, amount=amount)
    return ExecutionOutcome(order_id=order_id, fill_price=fill_price, fee=fee)


async def execute_with_adapter(
    adapter: ExecutionAdapter,
    *,
    decision: Decision,
    amount: Decimal,
    market_price: Decimal,
) -> ExecutionOutcome:
    outcome = adapter.execute(decision, amount, market_price)
    if isinstance(outcome, ExecutionOutcome):
        return outcome
    return await outcome
