"""Integrity and isolation tests for the 3-pillar experiment lab."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.lab.events_8k import NEWS_COMPANY_COLS, compute_8k_features_for_panel
from src.lab.features import (
    TECHNICAL_RAW_COLS,
    build_technical_table,
    compute_technical_features_for_issuer,
    load_lab_dataset,
)
from src.lab.runner import make_purged_splits
from src.lab.shadow import record_shadow_predictions, verify_shadow_lock


def _synthetic_prices(n_days: int = 320, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-02", periods=n_days)
    rows = []
    for cik in ("0001", "0002"):
        rets = rng.normal(0.0005, 0.015, size=n_days)
        adj = 100.0 * np.exp(np.cumsum(rets))
        for d, a in zip(dates, adj):
            rows.append({"date": d, "cik": cik, "adj_close": float(a)})
    return pd.DataFrame(rows)


def test_technical_features_are_strictly_causal() -> None:
    prices = _synthetic_prices(n_days=300)
    one = prices[prices["cik"] == "0001"].copy()
    cutoff_date = one["date"].iloc[200]

    base = compute_technical_features_for_issuer(one, horizons=())

    mutated = one.copy()
    mutated.loc[mutated["date"] >= cutoff_date, "adj_close"] *= 5.0
    after = compute_technical_features_for_issuer(mutated, horizons=())

    check_mask = base["date"] <= cutoff_date
    pd.testing.assert_frame_equal(
        base.loc[check_mask, TECHNICAL_RAW_COLS].reset_index(drop=True),
        after.loc[check_mask, TECHNICAL_RAW_COLS].reset_index(drop=True),
        check_exact=False,
        atol=1e-12,
        rtol=1e-12,
    )


def test_common_calendar_21d_target() -> None:
    prices = _synthetic_prices(n_days=120)
    tech = build_technical_table(prices, horizons=(21,))
    sub = tech[tech["cik"] == "0001"].sort_values("date").reset_index(drop=True)
    p = prices[prices["cik"] == "0001"].sort_values("date").reset_index(drop=True)

    # Row 10 target should equal exact log(adj[31] / adj[10])
    expected = float(np.log(p.loc[31, "adj_close"] / p.loc[10, "adj_close"]))
    assert sub.loc[10, "target_date_21d"] == p.loc[31, "date"]
    assert np.isclose(sub.loc[10, "target_log_ret_21d"], expected, atol=1e-12)


def test_purged_splits_no_overlap_and_gap() -> None:
    dates = pd.bdate_range("2012-01-03", "2022-12-01", freq="21B")
    rows = []
    for d in dates:
        td = pd.Timestamp(np.busday_offset(d.date(), 63, roll="forward"))
        for cik in ("0001", "0002"):
            rows.append(
                {
                    "date": d,
                    "cik": cik,
                    "lab_target_date": td,
                    "lab_target_raw": 0.01,
                }
            )
    df = pd.DataFrame(rows)
    splits = make_purged_splits(df, horizon=63, embargo_sessions=5)
    assert len(splits) == 3
    for sp in splits:
        tr_dates = set(df.iloc[sp.train_idx]["date"])
        va_dates = set(df.iloc[sp.val_idx]["date"])
        assert tr_dates.isdisjoint(va_dates)
        assert sp.train_max_target_date < sp.val_start_date
        assert sp.min_gap_sessions_actual >= 68


def test_dev_cutoff_excludes_locked_period() -> None:
    df = load_lab_dataset(horizon=63, max_date="2023-01-01")
    assert len(df) > 0
    assert df["date"].max() < pd.Timestamp("2023-01-01")
    assert df["lab_target_date"].max() < pd.Timestamp("2023-01-01")


def test_shadow_lock_prevents_overwrite_and_verifies_hash(tmp_path: Path) -> None:
    preds = pd.DataFrame(
        {
            "date": ["2027-01-15", "2027-01-15"],
            "cik": ["0001", "0002"],
            "y_pred": [0.02, -0.01],
        }
    )
    manifest = record_shadow_predictions(
        run_name="test_run",
        forecast_date="2027-01-15",
        predictions=preds,
        metadata={"model": "xgb"},
        shadow_dir=tmp_path,
    )
    assert verify_shadow_lock(manifest)

    with pytest.raises(FileExistsError):
        record_shadow_predictions(
            run_name="test_run",
            forecast_date="2027-01-15",
            predictions=preds,
            shadow_dir=tmp_path,
        )

    # Tamper with predictions parquet -> hash check must fail
    tampered = preds.copy()
    tampered["y_pred"] = [0.99, -0.99]
    tampered.to_parquet(manifest.parent / "predictions.parquet", index=False)
    assert not verify_shadow_lock(manifest)


def test_8k_features_are_strictly_causal(tmp_path: Path) -> None:
    import json

    sub = {
        "filings": {
            "recent": {
                "filingDate": ["2021-01-10", "2021-06-15", "2021-07-01"],
                "form": ["8-K", "8-K", "8-K"],
                "items": ["2.02", "5.02,8.01", "4.02"],
            }
        }
    }
    (tmp_path / "submissions_CIK0000000001.json").write_text(json.dumps(sub), encoding="utf-8")

    # On 2021-06-15, same-day 5.02/8.01 and future 4.02 MUST NOT appear
    keys = pd.DataFrame(
        {
            "date": ["2021-06-15", "2021-06-16", "2021-07-02"],
            "cik": ["1", "1", "1"],
        }
    )
    feat = compute_8k_features_for_panel(keys, sec_dir=tmp_path)
    assert list(feat.columns) == ["date", "cik"] + NEWS_COMPANY_COLS
    assert feat.loc[0, "ev_8k_exec_502_63d"] == 0.0
    assert feat.loc[0, "ev_8k_restatement_402_126d"] == 0.0
    assert feat.loc[1, "ev_8k_exec_502_63d"] == 1.0
    assert feat.loc[1, "ev_8k_other_801_63d"] == 1.0
    assert feat.loc[1, "ev_8k_restatement_402_126d"] == 0.0
    assert feat.loc[2, "ev_8k_restatement_402_126d"] == 1.0

