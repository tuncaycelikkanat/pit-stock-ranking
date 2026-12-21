"""Unit tests for src/audit/canonical_pnl.py covering all required audit scenarios."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.audit.canonical_pnl import run_canonical_daily_pnl


def _make_ret_df(dates: list[str], data: dict[str, list[float]]) -> pd.DataFrame:
    return pd.DataFrame(data, index=pd.to_datetime(dates))


def test_non_overlapping_single_tranche_drift_and_liquidation() -> None:
    # 2 stocks: A gains +10% on day 1, B loses -10% on day 1; hold 2 sessions, liquidate at end
    rets = _make_ret_df(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        {"A": [0.0, 0.10, 0.0], "B": [0.0, -0.10, 0.0]},
    )
    sigs = pd.DataFrame({"date": [pd.Timestamp("2024-01-02")] * 2, "cik": ["A", "B"], "sig": [1.0, -1.0]})
    res = run_canonical_daily_pnl(sigs, "sig", rets, cost_bps=20.0, hold_sessions=2, n_tranches=1, quantile_cut=0.5, netted=True, liquidate_at_end=True)

    # Day 0: enter 0.5 A, -0.5 B (notional=1.0, cost=20bps=0.0020)
    assert np.isclose(res.daily_gross.iloc[0], 0.0, atol=1e-12)
    assert np.isclose(res.daily_cost.iloc[0], 0.0020, atol=1e-12)
    # Day 1: long A (+0.5*0.10) + short B (-0.5*-0.10) = +0.10 gross
    assert np.isclose(res.daily_gross.iloc[1], 0.10, atol=1e-12)
    # Exposure after drift on day 2: |0.55| + |-0.45| = 1.00 gross, +0.10 net
    assert np.isclose(res.daily_gross_exp.iloc[2], 1.00, atol=1e-12)
    assert np.isclose(res.daily_net_exp.iloc[2], 0.10, atol=1e-12)
    # Final liquidation closes 1.00 notional -> final exposure == 0.0
    assert np.isclose(res.summary["final_liquidation_gross_exp"], 0.0, atol=1e-12)
    assert np.isclose(res.daily_cost.iloc[2], 0.0020, atol=1e-12)


def test_overlapping_tranches_netting_saves_cost() -> None:
    # Same ranking entered twice -> tranche 1 exits while tranche 2 enters with SAME weights!
    rets = _make_ret_df(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        {"A": [0.0, 0.0, 0.0, 0.0], "B": [0.0, 0.0, 0.0, 0.0]},
    )
    sigs = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-04")],
            "cik": ["A", "B", "A", "B"],
            "sig": [1.0, -1.0, 1.0, -1.0],
        }
    )
    r_net = run_canonical_daily_pnl(sigs, "sig", rets, cost_bps=20.0, hold_sessions=2, n_tranches=2, quantile_cut=0.5, netted=True)
    r_unn = run_canonical_daily_pnl(sigs, "sig", rets, cost_bps=20.0, hold_sessions=2, n_tranches=2, quantile_cut=0.5, netted=False)
    # On 2024-01-04, tranche 1 exits and tranche 2 enters identical weights -> netted trade is 0!
    assert np.isclose(r_net.daily_cost.iloc[2], 0.0, atol=1e-12)
    assert r_unn.daily_cost.iloc[2] > 0.0
    assert r_net.summary["total_oneway_traded_notional"] < r_unn.summary["total_oneway_traded_notional"]


def test_missing_price_handled_without_nan_poison() -> None:
    rets = _make_ret_df(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        {"A": [0.0, np.nan, 0.02], "B": [0.0, -0.02, 0.0]},
    )
    sigs = pd.DataFrame({"date": [pd.Timestamp("2024-01-02")] * 2, "cik": ["A", "B"], "sig": [1.0, -1.0]})
    res = run_canonical_daily_pnl(sigs, "sig", rets, cost_bps=10.0, hold_sessions=2, n_tranches=1, quantile_cut=0.5)
    assert np.all(np.isfinite(res.daily_net.to_numpy()))
    # Day 1: A=0 (NaN treated as 0), B=-0.02 -> -0.5 * -0.02 = +0.01
    assert np.isclose(res.daily_gross.iloc[1], 0.01, atol=1e-12)


def test_no_lookahead_future_returns_cannot_affect_prior_pnl() -> None:
    d = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    r1 = _make_ret_df(d, {"A": [0.0, 0.01, 0.02, 0.03], "B": [0.0, -0.01, -0.02, -0.03]})
    r2 = _make_ret_df(d, {"A": [0.0, 0.01, 0.02, 9.99], "B": [0.0, -0.01, -0.02, -0.99]})
    sigs = pd.DataFrame({"date": [pd.Timestamp("2024-01-02")] * 2, "cik": ["A", "B"], "sig": [1.0, -1.0]})
    res1 = run_canonical_daily_pnl(sigs, "sig", r1, cost_bps=20.0, hold_sessions=3, n_tranches=1, quantile_cut=0.5)
    res2 = run_canonical_daily_pnl(sigs, "sig", r2, cost_bps=20.0, hold_sessions=3, n_tranches=1, quantile_cut=0.5)
    # Days 0, 1, 2 must be bit-identical even if day 3 explodes!
    assert np.allclose(res1.daily_net.iloc[:3].to_numpy(), res2.daily_net.iloc[:3].to_numpy(), atol=1e-15)
