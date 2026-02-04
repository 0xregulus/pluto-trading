from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any, Callable, Optional, Dict

from rich import box
from rich.console import Console, Group, RenderableType
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table


@dataclass(slots=True)
class RuntimeSnapshot:
    pair: str
    mode: str
    websocket: bool
    recorder: bool
    kill_switch: bool
    recorder_path: str
    last_price: Optional[Decimal] = None
    position: Decimal = Decimal("0")
    trades_processed: int = 0
    orders: int = 0
    status: str = "Bootstrapping"
    orderbook: dict[str, list[tuple[str, str]]] = field(
        default_factory=lambda: {"bids": [], "asks": []}
    )
    orderbook_checksum: Optional[str] = None
    recent_trades: list[dict[str, str]] = field(default_factory=list)
    prediction_value: Optional[float] = None
    prediction_action: Optional[str] = None
    prediction_confidence: Optional[float] = None
    base_balance: Decimal = Decimal("0")
    quote_balance: Decimal = Decimal("0")
    base_balance_available: Decimal = Decimal("0")
    base_balance_locked: Decimal = Decimal("0")
    quote_balance_available: Decimal = Decimal("0")
    quote_balance_locked: Decimal = Decimal("0")
    trade_amount: Decimal = Decimal("0")
    max_position_limit: Decimal = Decimal("0")
    min_confidence: float = 0.0
    edge_threshold: float = 0.0
    maker_fee_rate: Decimal = Decimal("0")
    taker_fee_rate: Decimal = Decimal("0")
    kill_switch_drawdown_pct: float = 0.0
    kill_switch_max_loss: Decimal = Decimal("0")
    risk_state: str = "inactive"
    risk_drawdown: float = 0.0
    risk_cooldown: Optional[float] = None
    risk_reason: Optional[str] = None
    min_trade_amount: Optional[Decimal] = None
    min_trade_value: Optional[Decimal] = None
    equity: Optional[Decimal] = None
    pnl: Optional[Decimal] = None
    executed_trades: list[dict[str, str]] = field(default_factory=list)
    open_positions: list[dict[str, str]] = field(default_factory=list)
    equity_history: list[float] = field(default_factory=list)
    candle_history: list[dict[str, Decimal]] = field(default_factory=list)
    indicator_rsi: Optional[float] = None
    indicator_macd: Optional[float] = None
    indicator_macd_signal: Optional[float] = None
    indicator_macd_histogram: Optional[float] = None
    fear_greed_index: Optional[int] = None
    fear_greed_history: list[int] = field(default_factory=list)
    indicators_updated_at: Optional[float] = None
    pipeline_votes: list[dict[str, object]] = field(default_factory=list)
    soft_stop_reason: Optional[str] = None
    soft_stop_until: Optional[float] = None
    open_orders: list[dict[str, str]] = field(default_factory=list)
    ws_health: dict[str, dict[str, Any]] = field(default_factory=dict)


class RuntimeUI:
    """Rich-powered live dashboard for the CLI."""

    def __init__(
        self,
        console: Console,
        snapshot: RuntimeSnapshot,
        *,
        log_provider: Optional[Callable[[], list[str]]] = None,
    ) -> None:
        self.console = console
        self.snapshot = snapshot
        self._live: Optional[Live] = None
        self._log_provider = log_provider

    def start(self) -> None:
        if self._live is None:
            self._live = Live(
                self._render(),
                console=self.console,
                refresh_per_second=2,
                transient=False,
                auto_refresh=False,
            )
            self._live.start()

    async def stop(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None

    def update(self, **fields) -> None:
        self.snapshot = replace(self.snapshot, **fields)
        if self._live is not None:
            self._live.update(self._render(), refresh=True)

    def _render(self) -> RenderableType:
        layout = Layout()
        layout.split(
            Layout(name="top", ratio=1),
            Layout(name="high", ratio=2),
            Layout(name="middle", ratio=1),
            Layout(name="low", ratio=1),
            Layout(name="bottom", ratio=1),
        )
        layout["top"].split_row(
            Layout(self._config_panel(), name="config"),
            Layout(self._metrics_panel(), name="metrics"),
        )
        layout["high"].split_row(
            Layout(self._trades_panel(), name="trades"),
            Layout(self._orderbook_panel(), name="orderbook"),
        )
        layout["middle"].split_row(
            Layout(self._pipeline_panel(), name="pipelines"),
            Layout(self._positions_panel(), name="positions"),
        )
        layout["low"].split_row(
            Layout(self._my_trades_panel(), name="my_trades"),
            Layout(self._open_orders_panel(), name="open_orders"),
        )
        layout["bottom"].update(self._logs_panel())
        return Panel(layout, title="Pluto Trading Dashboard", border_style="magenta")

    def _config_panel(self) -> RenderableType:
        table = Table(
            box=box.ROUNDED,
            show_header=False,
            expand=True,
            padding=(0, 1),
        )
        snap = self.snapshot
        table.add_row("Pair / Mode", f"[bold]{snap.pair}[/] · {snap.mode}")
        ws_details = []
        for label, stats in sorted((snap.ws_health or {}).items()):
            ws_details.append(
                f"{label.replace('_', ' ').title()} {self._format_ws_health(stats)}"
            )
        websocket_info = self._bool_badge(snap.websocket)
        if ws_details:
            websocket_info += " · " + " | ".join(ws_details)
        table.add_row("Websocket", websocket_info)
        table.add_row(
            "Recorder",
            f"{self._bool_badge(snap.recorder)} · {snap.recorder_path}",
        )
        table.add_row(
            "Trade Params",
            f"Unit {self._format_decimal(snap.trade_amount)}, Max {self._format_decimal(snap.max_position_limit)}, "
            f"MinConf {self._format_percent(snap.min_confidence, 0)}, Edge {self._format_percent(snap.edge_threshold, 2)}",
        )
        table.add_row(
            "Fees",
            f"Maker {self._format_percent(snap.maker_fee_rate, 3)} · Taker {self._format_percent(snap.taker_fee_rate, 3)}",
        )
        table.add_row(
            "Exchange Minimums",
            f"Qty {self._format_decimal(snap.min_trade_amount)} · Notional {self._format_decimal(snap.min_trade_value, 2)}",
        )
        table.add_row(
            "Kill Switch",
            f"Drawdown {self._format_percent(snap.kill_switch_drawdown_pct, 2)} · "
            f"Loss {self._format_decimal(snap.kill_switch_max_loss, 2)}",
        )
        return Panel(table, title="Configuration", box=box.ROUNDED, padding=(0, 1))

    def _pipeline_panel(self) -> RenderableType:
        snap = self.snapshot
        table = Table(
            box=box.ROUNDED,
            show_header=True,
            expand=True,
            padding=(0, 1),
        )
        table.add_column("Pipeline", overflow="fold")
        table.add_column("Wgt", justify="right")
        table.add_column("Action")
        table.add_column("Conf", justify="right")
        table.add_column("Alloc", justify="right")
        table.add_column("Pred", justify="right")
        table.add_column("Position", justify="right")
        votes = snap.pipeline_votes or []
        if not votes:
            table.add_row("[dim]No votes yet[/]", "-", "-", "-", "-", "-", "-")
        else:
            for vote in votes:
                action_raw = (vote.get("action") or "hold").upper()
                if action_raw == "BUY":
                    action = "[green]BUY[/]"
                    row_style = "green"
                elif action_raw == "SELL":
                    action = "[red]SELL[/]"
                    row_style = "red"
                else:
                    action = "[cyan]HOLD[/]"
                    row_style = "cyan"
                if vote.get("winning"):
                    row_style = f"bold {row_style}"
                weight = vote.get("weight")
                weight_str = f"{weight:.2f}" if weight is not None else "-"
                confidence = vote.get("confidence")
                conf_str = self._format_percent(confidence, 0) if confidence is not None else "-"
                allocation = vote.get("allocation")
                alloc_str = self._format_percent(allocation, 0) if allocation is not None else "-"
                prediction = vote.get("prediction")
                pred_str = f"{prediction * 100:.2f}%" if prediction is not None else "-"
                position_val = vote.get("position")
                position_str = self._format_decimal(Decimal(str(position_val))) if position_val is not None else "-"
                table.add_row(
                    vote.get("name", "-"),
                    weight_str,
                    action,
                    conf_str,
                    alloc_str,
                    pred_str,
                    position_str,
                    style=row_style,
                )
        status_table = Table.grid(padding=(0, 1))
        if snap.soft_stop_reason and snap.soft_stop_until:
            remaining = max(0, int(snap.soft_stop_until - time.time()))
            status_table.add_row(
                f"[bold red]Soft stop active[/]: {snap.soft_stop_reason} ({remaining}s remaining)"
            )
        else:
            status_table.add_row("[green]Indicator gate[/]: OK")
        return Panel(Group(table, status_table), title="Pipeline", box=box.ROUNDED, padding=(0, 1))

    def _metrics_panel(self) -> RenderableType:
        snap = self.snapshot
        summary = Table.grid(padding=(0, 2))
        pair_parts = self.snapshot.pair.split("_")
        base_code = pair_parts[0] if pair_parts else "-"
        quote_code = pair_parts[1] if len(pair_parts) > 1 else "-"
        last_price = f"{snap.last_price:.2f}" if snap.last_price is not None else "-"
        position = f"{snap.position:.6f}"
        equity = (
            f"{snap.equity:.2f} {quote_code}"
            if snap.equity is not None
            else "-"
        )
        if snap.pnl is None:
            pnl_display = "-"
        elif snap.pnl >= 0:
            pnl_display = f"[green]+{snap.pnl:.2f}[/]"
        else:
            pnl_display = f"[red]{snap.pnl:.2f}[/]"
        summary.add_row(
            f"[bold]Last[/]: {last_price}  ",
            f"[bold]Position[/]: {position}  ",
            f"[bold]Equity[/]: {equity}  ",
            f"[bold]PnL[/]: {pnl_display}",
        )
        balances = Table.grid(padding=(0, 1))
        balances.add_row(
            f"[bold]{base_code}[/]",
            f"{snap.base_balance_available:.6f} free / {snap.base_balance_locked:.6f} locked "
            f"({snap.base_balance:.6f} total)",
        )
        balances.add_row(
            f"[bold]{quote_code}[/]",
            f"{snap.quote_balance_available:.2f} free / {snap.quote_balance_locked:.2f} locked "
            f"({snap.quote_balance:.2f} total)",
        )
        activity = Table.grid(padding=(0, 2))
        activity.add_row(
            f"[bold]Trades[/]: {snap.trades_processed}",
            f"[bold]Orders[/]: {snap.orders}",
            f"[bold]Status[/]: {snap.status}",
        )
        prediction = Table.grid(padding=(0, 1))
        pred = snap.prediction_value
        pred_str = f"{pred * 100:.2f}%" if pred is not None else "-"
        action = snap.prediction_action.title() if snap.prediction_action else "-"
        conf = f"{snap.prediction_confidence:.0%}" if snap.prediction_confidence is not None else "-"
        prediction.add_row("Prediction", pred_str, "Signal", f"{action} ({conf})" if action else "-")
        risk_table = Table.grid(padding=(0, 1))
        risk = self._risk_badge(snap.risk_state)
        drawdown = f"{snap.risk_drawdown:.2%}" if snap.risk_drawdown is not None else "-"
        note = ""
        if snap.risk_state == "halted":
            cooldown = f"{int(snap.risk_cooldown)}s" if snap.risk_cooldown else ""
            reason = snap.risk_reason or ""
            note = f"{reason} {cooldown}".strip()
        elif snap.risk_state == "reduced" and snap.risk_reason:
            note = snap.risk_reason
        risk_table.add_row("Risk", f"{risk} ({drawdown})", note or "")

        indicators = Table.grid(padding=(0, 1))
        rsi = f"{snap.indicator_rsi:.1f}" if snap.indicator_rsi is not None else "-"
        fg = f"{snap.fear_greed_index}/100" if snap.fear_greed_index is not None else "-"
        fg_hist = " → ".join(str(val) for val in snap.fear_greed_history[:5]) if snap.fear_greed_history else "-"
        if snap.indicator_macd is not None and snap.indicator_macd_signal is not None:
            macd = f"{snap.indicator_macd:.2f} / {snap.indicator_macd_signal:.2f}"
        else:
            macd = "-"
        hist = f"{snap.indicator_macd_histogram:.2f}" if snap.indicator_macd_histogram is not None else "-"
        indicators_age = "-"
        if snap.indicators_updated_at:
            ago = max(0, int(time.time() - snap.indicators_updated_at))
            indicators_age = f"{ago}s ago"
        indicators.add_row("RSI", rsi, "MACD/Signal", macd)
        indicators.add_row("MACD Hist", hist, "Fear & Greed", fg)
        indicators.add_row("F&G Trend", fg_hist or "-", "Indicators", indicators_age)

        sections = [summary, balances, activity]
        sections.extend([prediction, risk_table, indicators])
        return Panel(
            Group(*sections),
            title="Metrics",
            box=box.ROUNDED,
            padding=(0, 1),
        )

    def _orderbook_panel(self) -> RenderableType:
        snap = self.snapshot
        table = Table(
            box=box.ROUNDED,
            show_header=True,
            expand=True,
            padding=(0, 1),
        )
        table.add_column("Bid Px", style="green")
        table.add_column("Bid Amt", justify="right")
        table.add_column("Ask Px", style="red")
        table.add_column("Ask Amt", justify="right")
        bids = snap.orderbook["bids"]
        asks = snap.orderbook["asks"]
        max_rows = max(len(bids), len(asks))
        for idx in range(max_rows):
            bid = bids[idx] if idx < len(bids) else ("", "")
            ask = asks[idx] if idx < len(asks) else ("", "")
            table.add_row(
                f"[bold]{bid[0]}[/]" if idx == 0 and bid[0] else bid[0],
                bid[1],
                f"[bold]{ask[0]}[/]" if idx == 0 and ask[0] else ask[0],
                ask[1],
            )
        if max_rows == 0:
            table.add_row("-", "-", "-", "-")
        spread = "-"
        if bids and asks:
            try:
                spread_val = float(asks[0][0]) - float(bids[0][0])
                spread = f"{spread_val:.2f}"
            except ValueError:
                pass
        checksum = snap.orderbook_checksum or "-"
        table.caption = f"Spread: {spread} | Checksum: {checksum}"
        return Panel(table, title="Orderbook", box=box.ROUNDED, padding=(0, 1))

    def _positions_panel(self) -> RenderableType:
        table = Table(
            box=box.ROUNDED,
            show_header=True,
            expand=True,
            padding=(0, 1),
        )
        table.add_column("Controller", overflow="fold")
        table.add_column("Pair")
        table.add_column("Side")
        table.add_column("Size", justify="right")
        table.add_column("Mark Px", justify="right")
        table.add_column("Notional", justify="right")
        positions = self.snapshot.open_positions
        if not positions:
            table.add_row("[dim]No open positions[/]", "-", "-", "-", "-", "-")
            return table
        for pos in positions:
            raw_side = (pos.get("side") or "-").upper()
            if raw_side == "LONG":
                side = "[green]LONG[/]"
            elif raw_side == "SHORT":
                side = "[red]SHORT[/]"
            else:
                side = raw_side
            table.add_row(
                pos.get("controller", "-"),
                pos.get("pair", "-"),
                side,
                pos.get("amount", "-"),
                pos.get("mark_price", "-"),
                pos.get("notional", "-"),
            )
        return Panel(table, title="Open Positions", box=box.ROUNDED, padding=(0, 1))

    def _open_orders_panel(self) -> RenderableType:
        table = Table(
            box=box.ROUNDED,
            show_header=True,
            expand=True,
            padding=(0, 1),
        )
        table.add_column("ID", overflow="fold")
        table.add_column("Pair")
        table.add_column("Side")
        table.add_column("Type")
        table.add_column("Price", justify="right")
        table.add_column("Amount", justify="right")
        table.add_column("Status")
        table.add_column("Updated", overflow="fold")
        orders = self.snapshot.open_orders
        if not orders:
            table.add_row("[dim]No open orders[/]", "-", "-", "-", "-", "-", "-", "-")
            return table
        for order in orders:
            side = (order.get("side") or "-").upper()
            if side == "BUY":
                side_str = "[green]BUY[/]"
            elif side == "SELL":
                side_str = "[red]SELL[/]"
            else:
                side_str = side
            table.add_row(
                order.get("id", "-"),
                order.get("pair", "-"),
                side_str,
                order.get("type", "-"),
                order.get("price", "-"),
                order.get("amount", "-"),
                order.get("status", "-"),
                order.get("updated", "-"),
            )
        return Panel(table, title="Open Orders", box=box.ROUNDED, padding=(0, 1))

    def _trades_panel(self) -> RenderableType:
        table = Table(
            box=box.MINIMAL_DOUBLE_HEAD,
            show_header=True,
            expand=True,
        )
        table.add_column("Time", style="dim")
        table.add_column("Side", style="cyan")
        table.add_column("Price", justify="right")
        table.add_column("Amount", justify="right")
        for trade in reversed(self.snapshot.recent_trades[-10:]):
            side = "[green]BUY[/]" if trade["side"] == "BUY" else "[red]SELL[/]"
            table.add_row(trade.get("time", "-"), side, trade["price"], trade["amount"])
        if not self.snapshot.recent_trades:
            table.add_row("-", "-", "-", "-")
        return Panel(table, title="Recent Trades", box=box.ROUNDED, padding=(0, 1))

    def _my_trades_panel(self) -> RenderableType:
        table = Table(
            box=box.MINIMAL,
            show_header=True,
            expand=True,
        )
        table.add_column("Time", style="dim")
        table.add_column("ID", overflow="fold")
        table.add_column("Side", style="cyan")
        table.add_column("Price", justify="right")
        table.add_column("Amount", justify="right")
        table.add_column("Type")
        trades = self.snapshot.executed_trades[-6:]
        if not trades:
            table.add_row("-", "-", "-", "-", "-", "-")
            return table
        for trade in reversed(trades):
            side = "[green]BUY[/]" if trade["side"] == "BUY" else "[red]SELL[/]"
            table.add_row(
                trade.get("time", "-"),
                trade["id"],
                side,
                trade["price"],
                trade["amount"],
                trade["type"],
            )
        return Panel(table, title="My Trades", box=box.ROUNDED, padding=(0, 1))

    def _logs_panel(self) -> RenderableType:
        table = Table(
            box=box.SIMPLE,
            show_header=False,
            expand=True,
        )
        lines = self._log_provider() if self._log_provider else []
        if not lines:
            table.add_row("[dim]No logs yet[/]")
        else:
            for line in lines[-8:]:
                table.add_row(line)
        return Panel(table, title="Recent Logs", box=box.ROUNDED, padding=(0, 1))

    @staticmethod
    def _bool_badge(value: bool) -> str:
        return "[green]ON[/]" if value else "[red]OFF[/]"

    @staticmethod
    def _risk_badge(state: Optional[str]) -> str:
        normalized = (state or "inactive").lower()
        if normalized == "halted":
            return "[bold red]HALTED[/]"
        if normalized == "reduced":
            return "[bold yellow]REDUCED[/]"
        if normalized == "inactive":
            return "[dim]INACTIVE[/]"
        return "[green]ACTIVE[/]"

    @staticmethod
    def _format_decimal(value: Optional[Decimal], places: int = 6) -> str:
        if value is None:
            return "-"
        fmt = f"{{0:.{places}f}}"
        return fmt.format(value)

    @staticmethod
    def _format_percent(value: Optional[float | Decimal], digits: int = 2) -> str:
        if value is None:
            return "-"
        fmt = f"{{0:.{digits}f}}%"
        return fmt.format(float(value) * 100)

    @staticmethod
    def _format_ws_health(stats: Dict[str, Any]) -> str:
        connected = stats.get("connected")
        status = "[green]UP[/]" if connected else "[red]DOWN[/]"
        last_message = stats.get("last_message") or 0.0
        age = "-"
        if last_message:
            age = f"{int(max(0.0, time.time() - last_message))}s ago"
        reconnects = stats.get("reconnects", 0)
        return f"{status} • last msg {age} • reconnects {reconnects}"
