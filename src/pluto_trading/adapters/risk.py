from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Optional

import logging

from .client import MissingCredentialsError, RipioAPIError, RipioClient
from ..core.market_data import MarketDataProvider
from .notifier import NotifierBase
from .recorder import BalanceSnapshot, MarketRecorder


@dataclass(slots=True)
class KillSwitchConfig:
    enabled: bool
    max_drawdown_pct: float
    max_loss_quote: Decimal
    check_interval: float


class KillSwitch:
    """Monitors equity and triggers a shutdown when risk limits are breached."""

    def __init__(
        self,
        *,
        config: KillSwitchConfig,
        base_currency: str,
        quote_currency: str,
        client: RipioClient,
        notifier: Optional[NotifierBase],
        recorder: Optional[MarketRecorder],
    ) -> None:
        self.config = config
        self.base_currency = base_currency
        self.quote_currency = quote_currency
        self.client = client
        self.notifier = notifier
        self.recorder = recorder
        self._initial_equity: Optional[Decimal] = None
        self._last_check: float = 0.0

    async def evaluate(
        self,
        market_data: MarketDataProvider,
        fees_paid: Decimal,
    ) -> bool:
        if not self.config.enabled:
            return False
        now = time.time()
        if (now - self._last_check) < self.config.check_interval:
            return False
        self._last_check = now

        try:
            balances = await self.client.get_balances()
        except (MissingCredentialsError, RipioAPIError) as exc:
            logging.getLogger(__name__).warning("Kill switch skipped balance fetch: %s", exc)
            return False
        last_price = market_data.last_price()
        base_total = sum(b.available + b.locked for b in balances if b.currency == self.base_currency)
        quote_total = sum(b.available + b.locked for b in balances if b.currency == self.quote_currency)
        base_total_dec = Decimal(base_total)
        quote_total_dec = Decimal(quote_total)
        equity = quote_total_dec
        if last_price is not None:
            equity += base_total_dec * Decimal(last_price)
        net_equity = equity - fees_paid

        timestamp = int(market_data.last_trade_timestamp() or int(time.time() * 1e3))
        if self.recorder:
            snapshot = BalanceSnapshot(
                timestamp=timestamp,
                base=float(base_total_dec),
                quote=float(quote_total_dec),
                equity=float(net_equity),
            )
            await self.recorder.record_balance(snapshot)

        if self._initial_equity is None:
            self._initial_equity = net_equity
            return False

        drawdown = (
            float((self._initial_equity - net_equity) / self._initial_equity) if self._initial_equity > 0 else 0.0
        )
        loss = self._initial_equity - net_equity

        if drawdown >= self.config.max_drawdown_pct or (self.config.max_loss_quote > 0 and loss >= self.config.max_loss_quote):
            message = (
                f"Kill switch triggered: net_equity={net_equity:.4f}, "
                f"drawdown={drawdown:.2%}, loss={loss:.4f}"
            )
            if self.notifier:
                self.notifier.notify(message)
            return True
        return False


class RiskState(str, Enum):
    ACTIVE = "active"
    REDUCED = "reduced"
    HALTED = "halted"


@dataclass(slots=True)
class RiskManagerConfig:
    warning_drawdown_pct: float
    hard_drawdown_pct: float
    recovery_cooldown: float
    recovery_factor: float
    trade_reduction_factor: float


@dataclass(slots=True)
class RiskEvaluation:
    state: RiskState
    drawdown_pct: float
    peak_equity: Decimal
    equity: Decimal
    cooldown_remaining: float
    reason: Optional[str] = None


class RiskManager:
    """Tracks drawdown-based risk rules and enforces recovery windows."""

    def __init__(self, config: RiskManagerConfig) -> None:
        self.config = config
        self.state = RiskState.ACTIVE
        self.trade_multiplier = 1.0
        self._peak_equity: Optional[Decimal] = None
        self._halted_until: float = 0.0
        self._recovery_target: Optional[Decimal] = None
        self._halt_reason: Optional[str] = None
        self._last_evaluation: Optional[RiskEvaluation] = None

    def observe(self, equity: Decimal, timestamp: float) -> RiskEvaluation:
        equity = max(equity, Decimal("0"))
        if self._peak_equity is None or equity > self._peak_equity:
            self._peak_equity = equity
        peak = self._peak_equity or equity
        drawdown_pct = self._compute_drawdown_pct(peak, equity)
        if self.state == RiskState.HALTED:
            if timestamp >= self._halted_until and self._recovery_satisfied(equity):
                self._exit_halt(drawdown_pct)
            else:
                evaluation = self._snapshot(drawdown_pct, peak, equity, timestamp)
                self._last_evaluation = evaluation
                return evaluation

        if drawdown_pct >= self.config.hard_drawdown_pct and peak > 0:
            self._enter_halt(equity, peak, timestamp)
        elif drawdown_pct >= self.config.warning_drawdown_pct:
            self.state = RiskState.REDUCED
            self.trade_multiplier = max(0.0, min(1.0, self.config.trade_reduction_factor))
            self._halt_reason = None
        else:
            self.state = RiskState.ACTIVE
            self.trade_multiplier = 1.0
            self._halt_reason = None

        evaluation = self._snapshot(drawdown_pct, peak, equity, timestamp)
        self._last_evaluation = evaluation
        return evaluation

    def _compute_drawdown_pct(self, peak: Decimal, equity: Decimal) -> float:
        if peak <= Decimal("0"):
            return 0.0
        delta = peak - equity
        if delta <= Decimal("0"):
            return 0.0
        return float(delta / peak)

    def _enter_halt(self, equity: Decimal, peak: Decimal, timestamp: float) -> None:
        self.state = RiskState.HALTED
        drawdown_loss = peak - equity
        factor_value = max(0.0, min(1.0, self.config.recovery_factor))
        recovery_gain = drawdown_loss * Decimal(str(factor_value))
        self._recovery_target = equity + recovery_gain
        self.trade_multiplier = 0.0
        self._halted_until = timestamp + max(0.0, self.config.recovery_cooldown)
        drawdown_pct = self._compute_drawdown_pct(peak, equity)
        self._halt_reason = (
            f"Drawdown {drawdown_pct:.2%} breached limit of {self.config.hard_drawdown_pct:.2%}"
        )

    def _recovery_satisfied(self, equity: Decimal) -> bool:
        if self._recovery_target is None:
            return True
        return equity >= self._recovery_target

    def _exit_halt(self, drawdown_pct: float) -> None:
        self._halted_until = 0.0
        self._recovery_target = None
        if drawdown_pct >= self.config.warning_drawdown_pct:
            self.state = RiskState.REDUCED
            self.trade_multiplier = max(0.0, min(1.0, self.config.trade_reduction_factor))
        else:
            self.state = RiskState.ACTIVE
            self.trade_multiplier = 1.0
        self._halt_reason = None

    def _snapshot(
        self,
        drawdown_pct: float,
        peak: Decimal,
        equity: Decimal,
        timestamp: float,
    ) -> RiskEvaluation:
        cooldown_remaining = max(0.0, self._halted_until - timestamp) if self.state == RiskState.HALTED else 0.0
        return RiskEvaluation(
            state=self.state,
            drawdown_pct=drawdown_pct,
            peak_equity=peak,
            equity=equity,
            cooldown_remaining=cooldown_remaining,
            reason=self._halt_reason,
        )

    @property
    def last_evaluation(self) -> Optional[RiskEvaluation]:
        return self._last_evaluation
