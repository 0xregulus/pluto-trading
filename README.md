# Pluto Trading Bot

This repository hosts an event-driven trading stack for the Ripio Trade exchange. The bot consumes both public and private data feeds, derives online price predictions, routes signals through configurable strategies, and executes orders while respecting strict risk controls such as kill switches, drawdown halts, and indicator-based soft stops.

## Highlights

- **Async Ripio adapter** – REST client with request signing, timestamp synchronization, and websocket consumers for trades, order books, and private updates (balances, orders, user trades).
- **Online AI predictor** – Rolling feature engineering, streaming normalization, and either a linear regressor or echo-state network reservoir for short-horizon return forecasts.
- **Strategy pipelines** – Multiple weighted pipelines per predictor/controller pair with indicator biasing, order aggregation, and centralized execution.
- **Risk management** – Kill switch for hard drawdowns/loss caps plus a `RiskManager` that reduces trade size or halts trading when drawdown thresholds are crossed, with automatic recovery rules.
- **Rich terminal UI** – Live dashboard showing balances, order book depth, pipeline votes, risk state, indicators, and websocket health.
- **Recorder and replay** – SQLite recorder for trades/balances and a replay script that can run grid searches or evaluate adjustments offline.

## Layout

```
src/pluto_trading/
  adapters/        # HTTP client, websockets, recorder, notifier, risk controls
  core/            # AI models, indicators, controllers, strategy logic
  interfaces/      # CLI entrypoint, runtime UI, log utilities
  bot.py           # TradingBot orchestrator
scripts/
  replay.py        # Offline backtesting on recorded trades
tests/
  ...              # Unit tests for the modern pluto_trading modules
```

## Setup

```bash
uv sync
cp .env.example .env   # optional helper for env vars
```

The project targets Python ≥ 3.12 and ships a `pluto-trading` console script. If you prefer, run `python -m pluto_trading.interfaces.cli`.

## Running the bot

```bash
pluto-trading --env-file .env --pair BTC_USDC
```

Flags:

- `--env-file`: Dotenv file to load (default `.env`).
- `--pair`: Override the trading pair (e.g., `BTC_BRL`).
- `--paper`: Force paper trading even when credentials exist.
- `--log-level`: Adjust log verbosity fed into the UI.

The CLI spins up the runtime UI, connects to Ripio REST + websockets, warms the predictor, and begins processing trades. Closing the UI or sending `Ctrl+C` stops the loop gracefully.

## Configuration

All settings come from environment variables prefixed with `RIPIO_`. Key entries:

| Variable | Purpose | Default |
| --- | --- | --- |
| `RIPIO_API_TOKEN` / `RIPIO_API_SECRET` | Credentials for private order flow; absence implies paper mode | unset |
| `RIPIO_PAIR` | Trading symbol (e.g., `BTC_USDC`) | `BTC_USDC` |
| `RIPIO_TRADE_AMOUNT` | Base trade size in base currency | `0.001` |
| `RIPIO_MAX_POSITION` | Absolute maximum position | `0.01` |
| `RIPIO_MIN_CONFIDENCE` | Minimum strategy confidence to trade | `0.75` |
| `RIPIO_EDGE_THRESHOLD` | Required predicted return before action | `0.001` |
| `RIPIO_PREDICTOR_TYPE` | `linear` or `esn` | `linear` |
| `RIPIO_USE_WEBSOCKET` / `RIPIO_USE_PRIVATE_WS` | Toggle public/private websockets | `True` |
| `RIPIO_DATA_DIR` | Directory for recordings and snapshots | `./data` |
| `RIPIO_RECORDER_ENABLED` | Enable SQLite recorder | `True` |
| `CMC_API_KEY` | Optional CoinMarketCap key for fear/greed | unset |

### Risk knobs

| Variable | Description | Default |
| --- | --- | --- |
| `RIPIO_KILL_SWITCH_ENABLED` | Enable kill switch (hard stop) | `True` |
| `RIPIO_KILL_SWITCH_DRAWDOWN` | Kill switch drawdown threshold (fraction) | `0.05` |
| `RIPIO_KILL_SWITCH_MAX_LOSS` | Kill switch absolute loss in quote currency | `100` |
| `RIPIO_KILL_SWITCH_INTERVAL` | Seconds between kill switch balance checks | `60` |
| `RIPIO_RISK_WARNING_DRAWDOWN` | Drawdown at which trade sizes are reduced | `0.02` |
| `RIPIO_RISK_RECOVERY_COOLDOWN` | Minimum halt duration after hard drawdown | `300` seconds |
| `RIPIO_RISK_RECOVERY_FACTOR` | Fraction of drawdown that must be recovered before trading resumes | `0.5` |
| `RIPIO_RISK_TRADE_REDUCTION` | Multiplier applied to trade size in warning state | `0.5` |

The runtime UI displays the current risk state (`Active`, `Reduced`, `Halted`), drawdown percentage, and any remaining cooldown, making it easier to monitor capital protection.

### Indicators

RSI, MACD, and CoinMarketCap Fear & Greed data feed the predictor and bias engine. Customize thresholds via:

- `RIPIO_RSI_PERIOD`, `RIPIO_RSI_OVERBOUGHT_THRESHOLD`, `RIPIO_RSI_OVERSOLD_THRESHOLD`
- `RIPIO_MACD_ALIGNMENT_BOOST`, `RIPIO_MACD_MISMATCH_DAMPEN`
- `RIPIO_FG_EXTREME_LOW`, `RIPIO_FG_EXTREME_HIGH`, `RIPIO_FEAR_GREED_SCALE`

Refer to `src/pluto_trading/config.py` for every available option.

## Recorder & Replay

When `RIPIO_RECORDER_ENABLED` is true, the bot stores trades and balance snapshots in `data/market_state.db`. The `scripts/replay.py` utility can then evaluate strategies offline:

```bash
python scripts/replay.py --db data/market_state.db --grid --pair BTC_USDC
```

Replay supports timestamp windows, trade limits, and grid-searching lookbacks/horizons/trade amounts.

Additional replay flags:

- `--min-amount`: Minimum trade amount in base units (simulates exchange constraints).
- `--min-value`: Minimum trade notional in quote units.
- `--fear-greed-csv`: Optional CSV with timestamps + fear/greed index to drive indicator bias and soft-stop logic.

### CLI Replay (TradingBot)

You can also run the main bot in replay mode using the recorded SQLite database. This uses the same engine loop and execution logic as live mode but consumes historical trades and balance snapshots.

```bash
pluto-trading --replay-db data/market_state.db
```

Optional replay controls:

- `--replay-start` / `--replay-end`: timestamps in ms or ISO-8601 (e.g. `2024-01-01T00:00:00Z`)
- `--replay-max-trades`: limit the number of trades
- `--replay-batch-size`: trades per batch (default 200)

Replay mode forces paper trading, disables websockets/private streams, and does not write new recorder data.

### Replay Options: script vs CLI

| Option | Best for | Notes |
| --- | --- | --- |
| `scripts/replay.py` | Parameter sweeps, offline metrics | Lightweight backtest loop + grid search. |
| `pluto-trading --replay-db` | Live-vs-replay behavior parity | Uses the same engine loop, sizing, and risk/execution logic as live mode. |

## Testing

```bash
pytest
```

The test suite focuses on the current `pluto_trading` modules (risk management, adapters, etc.). If you add new functionality, place tests under `tests/` and ensure they import from `pluto_trading`, not the defunct `app.*` namespace.

You can also run `uv run pytest` to execute tests inside the managed environment.

## Contributing

- Keep asyncio tasks non-blocking; schedule background work with `asyncio.create_task`.
- Update the README and `.env.example` when adding new configuration entries.
- For risk-sensitive changes, augment `tests/` to cover boundary conditions (e.g., drawdown transitions, kill switch logic).
- Before submitting patches, run `pytest` and manually sanity-check the runtime UI in paper mode.

Pull requests and ideas for additional connectors, model improvements, or strategy experiments are welcome!
