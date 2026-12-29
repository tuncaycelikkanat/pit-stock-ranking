"""Offline unit tests for Phase 3 Alpaca Paper Trading executor."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

import src.pit_rank as pit_rank
from src.live.alpaca_paper import (
    PAPER_BASE_URL,
    AlpacaPaperClient,
    build_rebalance_orders,
    compute_target_weights,
)

runner = CliRunner()


def test_target_weights_long_only_and_long_short_with_buffer() -> None:
    df = pd.DataFrame(
        {
            "ticker": [f"T{i:02d}" for i in range(10)],
            "score": [10.0 - i for i in range(10)],
        }
    )
    # Without buffer: top 20% = T00, T01
    w_lo = compute_target_weights(df, mode="long_only", entry_q=0.20, exit_q=0.20)
    assert set(w_lo.keys()) == {"T00", "T01"}
    assert sum(w_lo.values()) == pytest.approx(1.0)

    # With buffer (exit 40%): T03 is still inside top 4, so keep T03 instead of swapping in T01
    w_lo_buf = compute_target_weights(
        df, mode="long_only", entry_q=0.20, exit_q=0.40, current_positions={"T03": 5000.0}
    )
    assert set(w_lo_buf.keys()) == {"T03", "T00"}
    assert sum(w_lo_buf.values()) == pytest.approx(1.0)

    # Market-neutral L/S: +0.50 long / -0.50 short
    w_ls = compute_target_weights(df, mode="long_short", entry_q=0.20, exit_q=0.20)
    assert set(k for k, v in w_ls.items() if v > 0) == {"T00", "T01"}
    assert set(k for k, v in w_ls.items() if v < 0) == {"T08", "T09"}
    assert sum(w_ls.values()) == pytest.approx(0.0)
    assert sum(abs(v) for v in w_ls.values()) == pytest.approx(1.0)


def test_build_rebalance_orders_sells_first_and_min_notional() -> None:
    target = {"AAPL": 0.50, "MSFT": 0.50}
    current = {"MSFT": 4990.0, "IBM": 3000.0}  # MSFT delta = +10 (<25 ignored)
    orders = build_rebalance_orders(target, current, equity_usd=10000.0, min_trade_usd=25.0)
    assert len(orders) == 2
    assert orders[0]["ticker"] == "IBM" and orders[0]["side"] == "sell" and orders[0]["notional_usd"] == 3000.0
    assert orders[1]["ticker"] == "AAPL" and orders[1]["side"] == "buy" and orders[1]["notional_usd"] == 5000.0


def test_paper_client_rejects_live_endpoint() -> None:
    with pytest.raises(ValueError, match="forbidden"):
        AlpacaPaperClient("k", "s", base_url="https://api.alpaca.markets")
    client = AlpacaPaperClient("k", "s", base_url=PAPER_BASE_URL)
    assert client.base_url == PAPER_BASE_URL


def test_cli_paper_plan_dry_run_and_status_without_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sig_path = tmp_path / "signals.csv"
    pd.DataFrame(
        {
            "date": ["2026-12-28"] * 10,
            "ticker": [f"S{i:02d}" for i in range(10)],
            "B3_News_25": [float(10 - i) for i in range(10)],
        }
    ).to_csv(sig_path, index=False)

    monkeypatch.setattr(pit_rank, "ROOT", tmp_path)
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)

    plan_res = runner.invoke(
        pit_rank.app,
        ["paper-plan", "--signals", str(sig_path), "--score-col", "B3_News_25", "--mode", "long_only"],
    )
    assert plan_res.exit_code == 0
    assert "DRY-RUN" in plan_res.output
    assert "S00" in plan_res.output

    status_res = runner.invoke(pit_rank.app, ["paper-status"])
    assert status_res.exit_code == 0
    assert "app.alpaca.markets" in status_res.output
