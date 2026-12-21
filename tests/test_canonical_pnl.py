"""Unit tests for our honest accountant (src/audit/canonical_pnl.py).

We poke it with tiny fake stock worlds where we can do the math on a napkin,
making sure it never drops a penny, never cheats with future prices, and always
cleans up its desk at the end.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.audit.canonical_pnl import run_canonical_daily_pnl


def _make_ret_df(dates: list[str], data: dict[str, list[float]]) -> pd.DataFrame:
    """Build a miniature fake stock market with hand-picked daily returns."""
    return pd.DataFrame(data, index=pd.to_datetime(dates))


def test_non_overlapping_single_tranche_drift_and_liquidation() -> None:
    """Buy A (+10%), short B (-10%), check drift math, and verify full cleanup on day 2."""
    rets = _make_ret_df(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        {"A": [0.0, 0.10, 0.0], "B": [0.0, -0.10, 0.0]},
    )
    sigs = pd.DataFrame({"date": [pd.Timestamp("2024-01-02")] * 2, "cik": ["A", "B"], "sig": [1.0, -1.0]})
    res = run_canonical_daily_pnl(
        sigs, "sig", rets, cost_bps=20.0, hold_sessions=2, n_tranches=1,
        quantile_cut=0.5, netted=True, liquidate_at_end=True,
    )

    # Day 0: buy 0.5 A and short -0.5 B (1.0 total notional -> 20 bps = 0.0020 fee).
    assert np.isclose(res.daily_gross.iloc[0], 0.0, atol=1e-12)
    assert np.isclose(res.daily_cost.iloc[0], 0.0020, atol=1e-12)
    # Day 1: both bets win! (+0.5 * 10%) + (-0.5 * -10%) = +10%.
    assert np.isclose(res.daily_gross.iloc[1], 0.10, atol=1e-12)
    # After drift: A grew to 0.55, B shrank to -0.45 -> still 1.00 gross, +0.10 net tilt.
    assert np.isclose(res.daily_gross_exp.iloc[2], 1.00, atol=1e-12)
    assert np.isclose(res.daily_net_exp.iloc[2], 0.10, atol=1e-12)
    # Final bell: sell everything, leave 0.0 exposure on the table, pay closing fee.
    assert np.isclose(res.summary["final_liquidation_gross_exp"], 0.0, atol=1e-12)
    assert np.isclose(res.daily_cost.iloc[2], 0.0020, atol=1e-12)


def test_overlapping_tranches_netting_saves_cost() -> None:
    """If Bucket 1 exits A while Bucket 2 buys the exact same A, netted fee must be zero!"""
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
    assert np.isclose(r_net.daily_cost.iloc[2], 0.0, atol=1e-12)
    assert r_unn.daily_cost.iloc[2] > 0.0
    assert r_net.summary["total_oneway_traded_notional"] < r_unn.summary["total_oneway_traded_notional"]


def test_missing_price_handled_without_nan_poison() -> None:
    """One missing price (NaN) should act like 0% return, not blow up the whole portfolio."""
    rets = _make_ret_df(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        {"A": [0.0, np.nan, 0.02], "B": [0.0, -0.02, 0.0]},
    )
    sigs = pd.DataFrame({"date": [pd.Timestamp("2024-01-02")] * 2, "cik": ["A", "B"], "sig": [1.0, -1.0]})
    res = run_canonical_daily_pnl(sigs, "sig", rets, cost_bps=10.0, hold_sessions=2, n_tranches=1, quantile_cut=0.5)
    assert np.all(np.isfinite(res.daily_net.to_numpy()))
    assert np.isclose(res.daily_gross.iloc[1], 0.01, atol=1e-12)


def test_no_lookahead_future_returns_cannot_affect_prior_pnl() -> None:
    """Even if Stock A goes to the moon (+999%) on Day 3, Days 0-2 must not budge by a hair."""
    d = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    r1 = _make_ret_df(d, {"A": [0.0, 0.01, 0.02, 0.03], "B": [0.0, -0.01, -0.02, -0.03]})
    r2 = _make_ret_df(d, {"A": [0.0, 0.01, 0.02, 9.99], "B": [0.0, -0.01, -0.02, -0.99]})
    sigs = pd.DataFrame({"date": [pd.Timestamp("2024-01-02")] * 2, "cik": ["A", "B"], "sig": [1.0, -1.0]})
    res1 = run_canonical_daily_pnl(sigs, "sig", r1, cost_bps=20.0, hold_sessions=3, n_tranches=1, quantile_cut=0.5)
    res2 = run_canonical_daily_pnl(sigs, "sig", r2, cost_bps=20.0, hold_sessions=3, n_tranches=1, quantile_cut=0.5)
    assert np.allclose(res1.daily_net.iloc[:3].to_numpy(), res2.daily_net.iloc[:3].to_numpy(), atol=1e-15)
