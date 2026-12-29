"""Offline unit tests for strictly causal live signal generator (`predict_live`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import src.pit_rank as pit_rank
from src.live.predict_live import (
    build_live_signals,
    compute_live_price_signals,
    save_live_signals,
)

runner = CliRunner()


def _synthetic_ohlcv(n_days: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    rows = []
    for i, t in enumerate(["AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA"]):
        rets = rng.normal(0.0005 * (i + 1), 0.015, size=n_days)
        adj = 100.0 * np.cumprod(1.0 + rets)
        opn = adj * (1.0 + rng.normal(0.0, 0.003, size=n_days))
        for d, o, c in zip(dates, opn, adj):
            rows.append({"date": d, "ticker": t, "open": float(o), "close": float(c), "adj_close": float(c)})
    return pd.DataFrame(rows)


def test_live_price_signals_strictly_causal() -> None:
    ohlcv = _synthetic_ohlcv(300)
    as_of = pd.Timestamp("2026-01-15")
    s1 = compute_live_price_signals(ohlcv, as_of)
    assert not s1.empty
    assert (pd.to_datetime(s1["last_price_date"]) < as_of).all()

    # Mutate prices strictly on and after as_of — zero change allowed!
    ohlcv2 = ohlcv.copy()
    ohlcv2.loc[ohlcv2["date"] >= as_of, ["open", "close", "adj_close"]] = 99999.0
    s2 = compute_live_price_signals(ohlcv2, as_of)

    pd.testing.assert_frame_equal(s1, s2)


def test_build_live_signals_and_manifest_sha256(tmp_path: Path) -> None:
    ohlcv = _synthetic_ohlcv(300)
    as_of = pd.Timestamp("2026-01-15")
    universe = pd.DataFrame(
        {
            "cik": [f"{i:010d}" for i in range(1, 7)],
            "ticker": ["AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA"],
        }
    )
    qmj = pd.DataFrame({"cik": universe["cik"], "sig_qmj": [-1.0, -0.5, 0.0, 0.2, 0.8, 1.2]})
    news = pd.DataFrame({"cik": universe["cik"], "live_news_score": [0.1, -0.2, 0.3, 0.4, -0.5, 0.6]})

    sig = build_live_signals(universe, ohlcv, qmj, as_of, news_df=news)
    assert len(sig) == 6
    for col in ("B0", "B1", "B1_LiveNews"):
        assert sig[col].min() >= -1.0 - 1e-9
        assert sig[col].max() <= 1.0 + 1e-9

    pq_path, mf_path = save_live_signals(sig, as_of, out_dir=tmp_path)
    assert pq_path.is_file() and mf_path.is_file()

    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(pq_path.read_bytes()).hexdigest()
    assert mf["parquet_sha256"] == actual_sha
    assert mf["n_tickers"] == 6
    assert mf["n_with_live_news"] == 6
    assert pd.Timestamp(mf["max_price_date_used"]) < as_of


def test_cli_predict_live_offline_prices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pit_rank, "LIVE_OUT_DIR", tmp_path)
    res = runner.invoke(pit_rank.app, ["predict-live", "--as-of", "2025-09-15", "--offline-prices"])
    assert res.exit_code == 0, res.output
    assert "Top 10" in res.output
    assert (tmp_path / "2025-09-15.parquet").is_file()
    assert (tmp_path / "2025-09-15.manifest.json").is_file()
