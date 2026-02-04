from __future__ import annotations

from decimal import Decimal

from pluto_trading.adapters.risk import RiskManager, RiskManagerConfig, RiskState


def test_risk_manager_warning_and_halt_flow():
    config = RiskManagerConfig(
        warning_drawdown_pct=0.03,
        hard_drawdown_pct=0.08,
        recovery_cooldown=5.0,
        recovery_factor=0.5,
        trade_reduction_factor=0.4,
    )
    manager = RiskManager(config)

    active = manager.observe(Decimal("1000"), timestamp=0.0)
    assert active.state == RiskState.ACTIVE
    assert manager.trade_multiplier == 1.0

    reduced = manager.observe(Decimal("970"), timestamp=1.0)
    assert reduced.state == RiskState.REDUCED
    assert manager.trade_multiplier == config.trade_reduction_factor
    assert 0.029 < reduced.drawdown_pct < 0.031  # ~3% drawdown

    halted = manager.observe(Decimal("900"), timestamp=2.0)
    assert halted.state == RiskState.HALTED
    assert manager.trade_multiplier == 0.0
    assert halted.reason and "Drawdown" in halted.reason

    still_halted = manager.observe(Decimal("960"), timestamp=4.0)
    assert still_halted.state == RiskState.HALTED
    assert still_halted.cooldown_remaining > 0

    # Cooldown elapsed and equity recovered above the configured recovery target (950)
    recovered = manager.observe(Decimal("955"), timestamp=8.0)
    assert recovered.state == RiskState.REDUCED
    assert manager.trade_multiplier == config.trade_reduction_factor

    fully_active = manager.observe(Decimal("1005"), timestamp=9.0)
    assert fully_active.state == RiskState.ACTIVE
    assert manager.trade_multiplier == 1.0
