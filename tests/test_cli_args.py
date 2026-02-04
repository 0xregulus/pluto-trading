from __future__ import annotations

from pluto_trading.interfaces.cli import build_parser


def test_cli_replay_args_parse():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--replay-db",
            "data/market_state.db",
            "--replay-start",
            "2024-01-01T00:00:00Z",
            "--replay-end",
            "2024-01-02T00:00:00Z",
            "--replay-max-trades",
            "100",
            "--replay-batch-size",
            "50",
        ]
    )

    assert args.replay_db == "data/market_state.db"
    assert args.replay_start == "2024-01-01T00:00:00Z"
    assert args.replay_end == "2024-01-02T00:00:00Z"
    assert args.replay_max_trades == 100
    assert args.replay_batch_size == 50
