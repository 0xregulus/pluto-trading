# Pluto Trading Bot

An async, event-driven Python trading bot for the [Ripio Trade](https://ripiotrade.co) crypto exchange. It learns short-horizon price predictions online, votes across weighted strategy pipelines, and places orders behind layered risk controls. It supports live, paper and replay modes.

## What it does and why

Running a strategy against a live exchange takes much more than a model. You need signed API calls and clock sync, streaming market data that reconnects on its own, position sizing, fees, protection from drawdowns, a way to watch the bot while it runs, and a way to replay what happened. Pluto puts these into one Python package:

- **Ripio adapter**: an async REST client (`httpx`) with request signing and server-time synchronization, plus websocket consumers for public trades and order books and for private balances, orders and user trades. The bot computes an order-book checksum and shows it in the UI.
- **Online predictors**: rolling feature engineering and streaming normalization feed an online model that is updated on every batch of trades. You choose the model with `RIPIO_PREDICTOR_TYPE`: `linear` (SGD regressor, the default), `logistic`, `nn` (a small online neural regressor) or `esn` (an echo-state-network reservoir). Model state is saved under `data/models/` so it survives restarts.
- **Weighted strategy pipelines**: each pipeline pairs its own predictor with a controller. By default the bot runs a `short-term` and a `medium-term` pipeline, and you can define your own with `RIPIO_PIPELINES`. Buy and sell votes are weighted by pipeline weight × confidence, and the winning side's orders are combined and executed in one place.
- **Indicator bias**: RSI, MACD and the CoinMarketCap Fear & Greed index raise or lower the predicted return. When indicators reach extremes they can trigger a temporary "soft stop".
- **Risk management**: a kill switch provides a hard stop on drawdown or absolute loss. A `RiskManager` cuts trade size when drawdown passes a warning threshold, halts trading past a hard threshold, and resumes after a cooldown once part of the loss is recovered.
- **Terminal UI** (`rich`): a live dashboard of balances, order-book depth, pipeline votes, risk state, indicators and websocket health.
- **Recorder and replay**: a SQLite recorder stores trades and balance snapshots. You can replay them through the same engine loop as live trading, or through a lighter backtest script that supports grid search.

## Architecture

```mermaid
flowchart LR
    subgraph Ripio["Ripio Trade"]
        REST[REST API]
        WS[Websockets<br/>trades · order book · private]
    end
    CMC[CoinMarketCap<br/>Fear & Greed]

    REST & WS --> Client[adapters/<br/>client · streaming · time_sync]
    Client --> Feed[TradeFeed<br/>live or replay]
    DB[(SQLite recorder)] -. replay .-> Feed
    Feed --> Bot[TradingBot<br/>engine loop]
    CMC --> Ind[core/indicators<br/>RSI · MACD · F&G]

    Bot --> P1[Pipeline: short-term<br/>predictor + controller]
    Bot --> P2[Pipeline: medium-term<br/>predictor + controller]
    Ind --> Bias[policy<br/>indicator bias]
    P1 & P2 --> Bias --> Engine[engine<br/>weighted vote]
    Engine --> Risk[RiskManager +<br/>kill switch]
    Risk --> Exec[execution<br/>orders · fees]
    Exec --> REST
    Bot --> Rec[recorder] --> DB
    Bot --> UI[Rich terminal UI]
```

## Tech stack

- Python ≥ 3.12, `asyncio`
- `httpx` (REST), `websockets` (streams), `numpy` (online models), `rich` (terminal UI), `python-dotenv` (config)
- SQLite for recording and replay
- `uv` for packaging and environments, `pytest` for tests
- Jupyter notebook for post-run analysis (`pandas`, `matplotlib`, installed separately)

## Running locally

### Install

```bash
uv sync
cp .env.example .env   # fill in only the values you need
```

The package installs a `pluto-trading` console script. You can also run `python -m pluto_trading.interfaces.cli`.

### Environment variables

Every setting is read from the environment or from a dotenv file. Most names start with `RIPIO_`. The ones you are most likely to set:

| Variable | Purpose | Default |
| --- | --- | --- |
| `RIPIO_API_TOKEN` / `RIPIO_API_SECRET` | Credentials for private order flow. Without them the bot runs in paper mode. | unset |
| `RIPIO_PAIR` | Trading symbol (e.g. `BTC_USDC`) | `BTC_USDC` |
| `RIPIO_PAPER_TRADING` | Force paper trading | `False` |
| `RIPIO_TRADE_AMOUNT` | Base trade size in base currency | `0.001` |
| `RIPIO_MAX_POSITION` | Absolute maximum position | `0.01` |
| `RIPIO_MIN_CONFIDENCE` | Minimum strategy confidence needed to trade | `0.75` |
| `RIPIO_EDGE_THRESHOLD` | Predicted return required before acting | `0.001` |
| `RIPIO_PREDICTOR_TYPE` | `linear`, `logistic`, `nn` or `esn` | `linear` |
| `RIPIO_PIPELINES` | Custom pipelines as `name:lookback:horizon:weight,...` | short-term + medium-term |
| `RIPIO_USE_WEBSOCKET` / `RIPIO_USE_PRIVATE_WS` | Turn public/private websockets on or off | `True` |
| `RIPIO_DATA_DIR` | Directory for recordings and model state | `./data` |
| `RIPIO_RECORDER_ENABLED` | Enable the SQLite recorder | `True` |
| `CMC_API_KEY` | Optional CoinMarketCap key for Fear & Greed | unset |

**Risk settings**

| Variable | Description | Default |
| --- | --- | --- |
| `RIPIO_KILL_SWITCH_ENABLED` | Enable the kill switch (hard stop) | `True` |
| `RIPIO_KILL_SWITCH_DRAWDOWN` | Kill-switch drawdown threshold (fraction) | `0.05` |
| `RIPIO_KILL_SWITCH_MAX_LOSS` | Kill-switch absolute loss in quote currency | `100` |
| `RIPIO_KILL_SWITCH_INTERVAL` | Seconds between kill-switch balance checks | `60` |
| `RIPIO_RISK_WARNING_DRAWDOWN` | Drawdown at which trade sizes are reduced | `0.02` |
| `RIPIO_RISK_RECOVERY_COOLDOWN` | Minimum halt duration after a hard drawdown (seconds) | `300` |
| `RIPIO_RISK_RECOVERY_FACTOR` | Share of the drawdown that must be recovered before trading resumes | `0.5` |
| `RIPIO_RISK_TRADE_REDUCTION` | Multiplier applied to trade size in the warning state | `0.5` |

**Indicator settings**

- `RIPIO_RSI_PERIOD`, `RIPIO_RSI_OVERBOUGHT_THRESHOLD`, `RIPIO_RSI_OVERSOLD_THRESHOLD`
- `RIPIO_MACD_ALIGNMENT_BOOST`, `RIPIO_MACD_MISMATCH_DAMPEN`
- `RIPIO_FG_EXTREME_LOW`, `RIPIO_FG_EXTREME_HIGH`, `RIPIO_FEAR_GREED_SCALE`

`src/pluto_trading/config.py` lists every option.

### Run the bot

```bash
# Paper trading (no orders are sent)
uv run pluto-trading --env-file .env --pair BTC_USDC --paper

# Live trading (requires RIPIO_API_TOKEN / RIPIO_API_SECRET and
# RIPIO_PAPER_TRADING=false; .env.example defaults it to true)
uv run pluto-trading --env-file .env --pair BTC_USDC
```

| Flag | Meaning |
| --- | --- |
| `--env-file` | Dotenv file to load (default `.env`) |
| `--pair` | Override the trading pair (e.g. `BTC_BRL`) |
| `--paper` | Force paper trading even when credentials exist |
| `--log-level` | Log verbosity shown in the UI |

The CLI starts the terminal UI, connects to Ripio over REST and websockets, warms up the predictors and starts processing trades. Close the UI or press `Ctrl+C` to stop the loop cleanly.

### Replay recorded data

When `RIPIO_RECORDER_ENABLED` is true, trades and balance snapshots are written to `data/market_state.db`. There are two ways to replay them:

| Option | Best for | Notes |
| --- | --- | --- |
| `pluto-trading --replay-db` | Checking that replay matches live | Uses the same engine loop, sizing and risk/execution logic as live mode |
| `scripts/replay.py` | Parameter sweeps, offline metrics | Lighter backtest loop with grid search |

```bash
# Full engine replay
uv run pluto-trading --replay-db data/market_state.db \
  --replay-start 2024-01-01T00:00:00Z --replay-max-trades 5000

# Lightweight backtest + grid search
uv run python scripts/replay.py --db data/market_state.db --grid --pair BTC_USDC
```

- CLI replay flags: `--replay-start` / `--replay-end` (ms or ISO-8601), `--replay-max-trades`, `--replay-batch-size` (default 200). Replay forces paper trading, turns off websockets and does not write to the recorder.
- `scripts/replay.py` flags include `--start` / `--end`, `--max-trades`, `--initial-quote`, `--min-amount`, `--min-value`, `--fear-greed-csv` and the grid controls `--grid-lookbacks`, `--grid-horizons`, `--grid-trade-amounts`, `--grid-edges`, `--grid-min-conf` and `--grid-max`.

To analyze a run, open `notebooks/strategy_analysis.ipynb`. It reads the recorder DB (set `PLUTO_RECORDER_DB` to point it at another file) and covers equity and risk, the execution profile and tuning hints.

### Tests

`pytest` is not listed as a project dependency, so pull it in when you run the tests:

```bash
uv run --with pytest pytest
```

The tests cover the engine loop, weighted allocations, indicator bias policy, indicators, the risk manager, data feeds, CLI arguments and replay/live drift.

## Project structure

```
src/pluto_trading/
  adapters/        # Ripio REST client, websockets, time sync, order-book checksums,
                   # recorder, notifier, risk manager / kill switch, trade feeds
  core/            # online predictors, indicators, strategy, controllers,
                   # indicator-bias policy, weighted-vote engine, execution, engine loop
  interfaces/      # CLI entrypoint, Rich terminal UI, log buffer
  bot.py           # TradingBot orchestrator
  config.py        # Settings loaded from environment variables
scripts/
  replay.py        # Offline backtesting and grid search on recorded trades
notebooks/
  strategy_analysis.ipynb  # Post-run equity / risk analysis
tests/             # pytest suite
```

## Limitations and next steps

- **Single exchange.** Only Ripio Trade is supported. Supporting another venue means writing a new client and stream adapter.
- **No published performance results.** The repo ships tooling for backtesting and analysis but makes no claims about profitability. Treat live trading as experimental.
- **Known failing test.** `tests/test_bot_replay.py::test_trading_bot_replay_updates_risk_state` currently fails (21 of 22 tests pass).
- **Dev dependencies are not declared.** `pytest` and the notebook dependencies (`pandas`, `matplotlib`, `notebook`) are not in `pyproject.toml`.
- **No CI** is configured yet.
- The notifier only writes to the log. It has no external channel such as chat or email.

## Contributing

- Keep asyncio tasks non-blocking and schedule background work with `asyncio.create_task`.
- When you add configuration entries, update this README and `.env.example`.
- For risk-sensitive changes, add tests for boundary conditions such as drawdown transitions and kill-switch logic.
- Before opening a PR, run the tests and check the terminal UI by hand in paper mode.
