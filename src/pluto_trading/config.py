from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import os
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv


DEFAULT_BASE_URL = "https://api.ripiotrade.co"


def _parse_decimal(value: str, fallback: Decimal) -> Decimal:
    try:
        return Decimal(value)
    except (InvalidOperation, TypeError):
        return fallback


def _parse_float(value: str | None, fallback: float) -> float:
    try:
        return float(value) if value is not None else fallback
    except ValueError:
        return fallback


def _parse_int(value: str | None, fallback: int) -> int:
    try:
        return int(value) if value is not None else fallback
    except ValueError:
        return fallback


def _parse_bool(value: str | None, fallback: bool) -> bool:
    if value is None:
        return fallback
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int_list(value: str | None, fallback: tuple[int, ...]) -> tuple[int, ...]:
    if value is None or value.strip() == "":
        return fallback
    parts = [segment.strip() for segment in value.split(",") if segment.strip()]
    parsed: list[int] = []
    for part in parts:
        try:
            parsed.append(int(part))
        except ValueError:
            continue
    return tuple(parsed) if parsed else fallback


@dataclass(slots=True)
class RipioCredentials:
    """API credentials required for private calls."""

    api_token: str
    api_secret: str


@dataclass(slots=True)
class IndicatorBiasSettings:
    """Bias multipliers applied when indicators agree or clash with AI predictions."""

    rsi_overbought_threshold: float = 70.0
    rsi_oversold_threshold: float = 30.0
    rsi_dampen_factor: float = 0.6
    rsi_boost_factor: float = 1.1
    macd_alignment_boost: float = 1.1
    macd_mismatch_dampen: float = 0.7
    fear_greed_scale: float = 0.2


@dataclass(slots=True)
class Settings:
    """Runtime configuration for the trading bot."""

    credentials: Optional[RipioCredentials]
    pair: str = "BTC_USDC"
    base_url: str = DEFAULT_BASE_URL
    trade_amount: Decimal = Decimal("0.001")
    max_position: Decimal = Decimal("0.01")
    min_confidence: float = 0.75
    edge_threshold: float = 0.001  # ~10 bps required edge
    prediction_horizon: int = 12
    lookback_window: int = 64
    predictor_type: Literal["linear", "esn", "logistic", "nn"] = "linear"
    predictor_learning_rate: float = 0.05
    predictor_l2: float = 1e-4
    esn_reservoir_size: int = 256
    esn_spectral_radius: float = 0.9
    esn_leak_rate: float = 0.3
    esn_input_scale: float = 0.5
    poll_interval: float = 15.0
    paper_trading: bool = False
    timestamp_tolerance: int = 5000
    order_type: Literal["limit", "market"] = "limit"
    cancel_open_orders_on_signal: bool = True
    price_improvement: float = 0.001  # 10 bps better than last price for limit orders
    time_sync_interval: float = 60.0
    use_websocket: bool = True
    use_private_websocket: bool = True
    websocket_url: str = "wss://ws.ripiotrade.co"
    websocket_ping_interval: float = 20.0
    websocket_reconnect_delay: float = 5.0
    data_dir: str = "./data"
    recorder_enabled: bool = True
    recorder_db_path: str = "data/market_state.db"
    candle_intervals: tuple[int, ...] = (60, 300)
    candle_history_size: int = 200
    notifier_enabled: bool = True
    kill_switch_enabled: bool = True
    kill_switch_max_drawdown_pct: float = 0.05
    kill_switch_max_loss_quote: Decimal = Decimal("100")
    kill_switch_check_interval: float = 60.0
    risk_warning_drawdown_pct: float = 0.02
    risk_recovery_cooldown: float = 300.0
    risk_recovery_factor: float = 0.5
    risk_trade_reduction: float = 0.5
    orderbook_levels: int = 5
    orderbook_refresh_interval: float = 5.0
    trade_history_length: int = 10
    my_trades_refresh_interval: float = 60.0
    my_trades_history: int = 20
    open_orders_refresh_interval: float = 30.0
    open_orders_history: int = 20
    trading_fees_refresh_interval: float = 600.0
    maker_fee_rate: Decimal = Decimal("0.005")
    taker_fee_rate: Decimal = Decimal("0.0025")
    use_external_indicators: bool = True
    cmc_api_key: Optional[str] = None
    indicators_refresh_interval: float = 300.0
    rsi_period: int = 14
    indicator_bias: IndicatorBiasSettings = field(default_factory=IndicatorBiasSettings)
    indicator_risk_enabled: bool = True
    fear_greed_extreme_low: int = 20
    fear_greed_extreme_high: int = 80
    macd_hist_extreme: float = 0.5
    indicator_soft_stop_cooldown: float = 180.0
    state_snapshot_path: Optional[str] = None

    @classmethod
    def from_env(cls, env_path: str | None = ".env") -> "Settings":
        """Load configuration from environment variables and optional .env file."""

        if env_path:
            env_file = Path(env_path)
            if env_file.exists():
                load_dotenv(env_file)  # does nothing if already loaded

        field_defaults = cls.__dataclass_fields__

        def default(field_name: str):
            return field_defaults[field_name].default

        token = os.getenv("RIPIO_API_TOKEN")
        secret = os.getenv("RIPIO_API_SECRET")
        credentials = (
            RipioCredentials(api_token=token, api_secret=secret) if token and secret else None
        )

        pair = os.getenv("RIPIO_PAIR", default("pair")).upper()
        trade_amount = _parse_decimal(os.getenv("RIPIO_TRADE_AMOUNT"), default("trade_amount"))
        max_position = _parse_decimal(os.getenv("RIPIO_MAX_POSITION"), default("max_position"))
        min_confidence = _parse_float(os.getenv("RIPIO_MIN_CONFIDENCE"), default("min_confidence"))
        edge_threshold = _parse_float(os.getenv("RIPIO_EDGE_THRESHOLD"), default("edge_threshold"))
        prediction_horizon = _parse_int(
            os.getenv("RIPIO_PREDICTION_HORIZON"), default("prediction_horizon")
        )
        lookback_window = _parse_int(os.getenv("RIPIO_LOOKBACK_WINDOW"), default("lookback_window"))
        predictor_type_raw = os.getenv("RIPIO_PREDICTOR_TYPE")
        predictor_type = (predictor_type_raw or default("predictor_type")).strip().lower()
        if predictor_type not in {"linear", "esn", "logistic", "nn"}:
            predictor_type = default("predictor_type")
        predictor_learning_rate = _parse_float(
            os.getenv("RIPIO_PREDICTOR_LEARNING_RATE"), default("predictor_learning_rate")
        )
        predictor_l2 = _parse_float(os.getenv("RIPIO_PREDICTOR_L2"), default("predictor_l2"))
        esn_reservoir_size = _parse_int(os.getenv("RIPIO_ESN_RESERVOIR_SIZE"), default("esn_reservoir_size"))
        esn_spectral_radius = _parse_float(
            os.getenv("RIPIO_ESN_SPECTRAL_RADIUS"), default("esn_spectral_radius")
        )
        esn_leak_rate = _parse_float(os.getenv("RIPIO_ESN_LEAK_RATE"), default("esn_leak_rate"))
        esn_input_scale = _parse_float(os.getenv("RIPIO_ESN_INPUT_SCALE"), default("esn_input_scale"))
        poll_interval = _parse_float(os.getenv("RIPIO_POLL_INTERVAL"), default("poll_interval"))
        paper_trading = _parse_bool(os.getenv("RIPIO_PAPER_TRADING"), default("paper_trading"))
        timestamp_tolerance = _parse_int(
            os.getenv("RIPIO_TIMESTAMP_TOLERANCE"), default("timestamp_tolerance")
        )
        order_type = os.getenv("RIPIO_ORDER_TYPE", default("order_type")).lower()
        if order_type not in {"limit", "market"}:
            order_type = default("order_type")
        cancel_open_orders_on_signal = _parse_bool(
            os.getenv("RIPIO_CANCEL_OPEN_ORDERS_ON_SIGNAL"), default("cancel_open_orders_on_signal")
        )
        price_improvement = _parse_float(
            os.getenv("RIPIO_PRICE_IMPROVEMENT"), default("price_improvement")
        )
        base_url = os.getenv("RIPIO_BASE_URL", default("base_url")).rstrip("/")
        time_sync_interval = _parse_float(os.getenv("RIPIO_TIME_SYNC_INTERVAL"), default("time_sync_interval"))
        use_websocket = _parse_bool(os.getenv("RIPIO_USE_WEBSOCKET"), default("use_websocket"))
        use_private_websocket = _parse_bool(
            os.getenv("RIPIO_USE_PRIVATE_WS"), default("use_private_websocket")
        )
        websocket_url = os.getenv("RIPIO_WEBSOCKET_URL", default("websocket_url")).rstrip("/")
        websocket_ping_interval = _parse_float(
            os.getenv("RIPIO_WEBSOCKET_PING_INTERVAL"), default("websocket_ping_interval")
        )
        websocket_reconnect_delay = _parse_float(
            os.getenv("RIPIO_WEBSOCKET_RECONNECT_DELAY"), default("websocket_reconnect_delay")
        )
        data_dir = os.getenv("RIPIO_DATA_DIR", default("data_dir"))
        recorder_enabled = _parse_bool(os.getenv("RIPIO_RECORDER_ENABLED"), default("recorder_enabled"))
        recorder_db_path = os.getenv(
            "RIPIO_RECORDER_DB",
            str(Path(data_dir) / Path(default("recorder_db_path")).name),
        )
        candle_intervals = _parse_int_list(os.getenv("RIPIO_CANDLE_INTERVALS"), default("candle_intervals"))
        candle_history_size = _parse_int(os.getenv("RIPIO_CANDLE_HISTORY"), default("candle_history_size"))
        notifier_enabled = _parse_bool(os.getenv("RIPIO_NOTIFIER_ENABLED"), default("notifier_enabled"))
        kill_switch_enabled = _parse_bool(os.getenv("RIPIO_KILL_SWITCH_ENABLED"), default("kill_switch_enabled"))
        kill_switch_max_drawdown_pct = _parse_float(
            os.getenv("RIPIO_KILL_SWITCH_DRAWDOWN"), default("kill_switch_max_drawdown_pct")
        )
        kill_switch_max_loss_quote = _parse_decimal(
            os.getenv("RIPIO_KILL_SWITCH_MAX_LOSS"), default("kill_switch_max_loss_quote")
        )
        kill_switch_check_interval = _parse_float(
            os.getenv("RIPIO_KILL_SWITCH_INTERVAL"), default("kill_switch_check_interval")
        )
        risk_warning_drawdown_pct = _parse_float(
            os.getenv("RIPIO_RISK_WARNING_DRAWDOWN"), default("risk_warning_drawdown_pct")
        )
        risk_recovery_cooldown = _parse_float(
            os.getenv("RIPIO_RISK_RECOVERY_COOLDOWN"), default("risk_recovery_cooldown")
        )
        risk_recovery_factor = _parse_float(
            os.getenv("RIPIO_RISK_RECOVERY_FACTOR"), default("risk_recovery_factor")
        )
        risk_trade_reduction = _parse_float(
            os.getenv("RIPIO_RISK_TRADE_REDUCTION"), default("risk_trade_reduction")
        )
        orderbook_levels = _parse_int(os.getenv("RIPIO_ORDERBOOK_LEVELS"), default("orderbook_levels"))
        orderbook_refresh_interval = _parse_float(
            os.getenv("RIPIO_ORDERBOOK_REFRESH_INTERVAL"), default("orderbook_refresh_interval")
        )
        trade_history_length = _parse_int(
            os.getenv("RIPIO_TRADE_HISTORY_LENGTH"), default("trade_history_length")
        )
        my_trades_refresh_interval = _parse_float(
            os.getenv("RIPIO_MY_TRADES_REFRESH_INTERVAL"), default("my_trades_refresh_interval")
        )
        my_trades_history = _parse_int(
            os.getenv("RIPIO_MY_TRADES_HISTORY"), default("my_trades_history")
        )
        open_orders_refresh_interval = _parse_float(
            os.getenv("RIPIO_OPEN_ORDERS_REFRESH_INTERVAL"), default("open_orders_refresh_interval")
        )
        open_orders_history = _parse_int(
            os.getenv("RIPIO_OPEN_ORDERS_HISTORY"), default("open_orders_history")
        )
        trading_fees_refresh_interval = _parse_float(
            os.getenv("RIPIO_TRADING_FEES_REFRESH_INTERVAL"), default("trading_fees_refresh_interval")
        )
        maker_fee_rate = _parse_decimal(os.getenv("RIPIO_MAKER_FEE_RATE"), default("maker_fee_rate"))
        taker_fee_rate = _parse_decimal(os.getenv("RIPIO_TAKER_FEE_RATE"), default("taker_fee_rate"))
        use_external_indicators = _parse_bool(
            os.getenv("RIPIO_USE_EXTERNAL_INDICATORS"), default("use_external_indicators")
        )
        cmc_api_key = os.getenv("CMC_API_KEY") or os.getenv("RIPIO_CMC_API_KEY")
        indicators_refresh_interval = _parse_float(
            os.getenv("RIPIO_INDICATORS_REFRESH"), default("indicators_refresh_interval")
        )
        rsi_period = _parse_int(os.getenv("RIPIO_RSI_PERIOD"), default("rsi_period"))

        bias_defaults = IndicatorBiasSettings()
        indicator_bias = IndicatorBiasSettings(
            rsi_overbought_threshold=_parse_float(
                os.getenv("RIPIO_RSI_OVERBOUGHT_THRESHOLD"), bias_defaults.rsi_overbought_threshold
            ),
            rsi_oversold_threshold=_parse_float(
                os.getenv("RIPIO_RSI_OVERSOLD_THRESHOLD"), bias_defaults.rsi_oversold_threshold
            ),
            rsi_dampen_factor=_parse_float(
                os.getenv("RIPIO_RSI_DAMPEN_FACTOR"), bias_defaults.rsi_dampen_factor
            ),
            rsi_boost_factor=_parse_float(
                os.getenv("RIPIO_RSI_BOOST_FACTOR"), bias_defaults.rsi_boost_factor
            ),
            macd_alignment_boost=_parse_float(
                os.getenv("RIPIO_MACD_ALIGNMENT_BOOST"), bias_defaults.macd_alignment_boost
            ),
            macd_mismatch_dampen=_parse_float(
                os.getenv("RIPIO_MACD_MISMATCH_DAMPEN"), bias_defaults.macd_mismatch_dampen
            ),
            fear_greed_scale=_parse_float(
                os.getenv("RIPIO_FEAR_GREED_SCALE"), bias_defaults.fear_greed_scale
            ),
        )
        indicator_risk_enabled = _parse_bool(
            os.getenv("RIPIO_INDICATOR_RISK_ENABLED"), default("indicator_risk_enabled")
        )
        fear_greed_extreme_low = _parse_int(
            os.getenv("RIPIO_FG_EXTREME_LOW"), default("fear_greed_extreme_low")
        )
        fear_greed_extreme_high = _parse_int(
            os.getenv("RIPIO_FG_EXTREME_HIGH"), default("fear_greed_extreme_high")
        )
        macd_hist_extreme = _parse_float(
            os.getenv("RIPIO_MACD_HIST_EXTREME"), default("macd_hist_extreme")
        )
        indicator_soft_stop_cooldown = _parse_float(
            os.getenv("RIPIO_INDICATOR_SOFT_STOP_COOLDOWN"), default("indicator_soft_stop_cooldown")
        )
        state_snapshot_path = os.getenv("RIPIO_STATE_SNAPSHOT")

        # Allow CLI overrides via env
        return cls(
            credentials=credentials,
            pair=pair,
            base_url=base_url,
            trade_amount=trade_amount,
            max_position=max_position,
            min_confidence=min_confidence,
            edge_threshold=edge_threshold,
            prediction_horizon=prediction_horizon,
            lookback_window=lookback_window,
            predictor_type=predictor_type,  # type: ignore[arg-type]
            predictor_learning_rate=predictor_learning_rate,
            predictor_l2=predictor_l2,
            esn_reservoir_size=esn_reservoir_size,
            esn_spectral_radius=esn_spectral_radius,
            esn_leak_rate=esn_leak_rate,
            esn_input_scale=esn_input_scale,
            poll_interval=poll_interval,
            paper_trading=paper_trading or credentials is None,
            timestamp_tolerance=timestamp_tolerance,
            order_type=order_type,  # type: ignore[arg-type]
            cancel_open_orders_on_signal=cancel_open_orders_on_signal,
            price_improvement=price_improvement,
            time_sync_interval=time_sync_interval,
            use_websocket=use_websocket,
            use_private_websocket=use_private_websocket,
            websocket_url=websocket_url,
            websocket_ping_interval=websocket_ping_interval,
            websocket_reconnect_delay=websocket_reconnect_delay,
            data_dir=data_dir,
            recorder_enabled=recorder_enabled,
            recorder_db_path=recorder_db_path,
            candle_intervals=candle_intervals,
            candle_history_size=candle_history_size,
            notifier_enabled=notifier_enabled,
            kill_switch_enabled=kill_switch_enabled,
            kill_switch_max_drawdown_pct=kill_switch_max_drawdown_pct,
            kill_switch_max_loss_quote=kill_switch_max_loss_quote,
            kill_switch_check_interval=kill_switch_check_interval,
            risk_warning_drawdown_pct=risk_warning_drawdown_pct,
            risk_recovery_cooldown=risk_recovery_cooldown,
            risk_recovery_factor=risk_recovery_factor,
            risk_trade_reduction=risk_trade_reduction,
            orderbook_levels=orderbook_levels,
            orderbook_refresh_interval=orderbook_refresh_interval,
            trade_history_length=trade_history_length,
            my_trades_refresh_interval=my_trades_refresh_interval,
            my_trades_history=my_trades_history,
            open_orders_refresh_interval=open_orders_refresh_interval,
            open_orders_history=open_orders_history,
            trading_fees_refresh_interval=trading_fees_refresh_interval,
            maker_fee_rate=maker_fee_rate,
            taker_fee_rate=taker_fee_rate,
            use_external_indicators=use_external_indicators,
            cmc_api_key=cmc_api_key,
            indicators_refresh_interval=indicators_refresh_interval,
            rsi_period=rsi_period,
            indicator_bias=indicator_bias,
            indicator_risk_enabled=indicator_risk_enabled,
            fear_greed_extreme_low=fear_greed_extreme_low,
            fear_greed_extreme_high=fear_greed_extreme_high,
            macd_hist_extreme=macd_hist_extreme,
            indicator_soft_stop_cooldown=indicator_soft_stop_cooldown,
            state_snapshot_path=state_snapshot_path,
        )

    @property
    def base_currency(self) -> str:
        return self.pair.split("_")[0]

    @property
    def quote_currency(self) -> str:
        return self.pair.split("_")[1]

    @property
    def recorder_path(self) -> Path:
        return Path(self.recorder_db_path)

    def predictor_model_params(self) -> dict[str, float | int]:
        params: dict[str, float | int] = {
            "learning_rate": self.predictor_learning_rate,
            "l2": self.predictor_l2,
        }
        if self.predictor_type == "esn":
            params.update(
                reservoir_size=self.esn_reservoir_size,
                spectral_radius=self.esn_spectral_radius,
                leak_rate=self.esn_leak_rate,
                input_scale=self.esn_input_scale,
            )
        return params
