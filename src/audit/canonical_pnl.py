"""Canonical Daily Mark-to-Market Overlapping-Tranche Portfolio P&L Engine.

Replaces the deprecated `arr / 3` tranche-approximation simulator.
Supports both:
  - netted=True  (DEFAULT canonical standard: merges active overlapping tranches
                  into a single aggregate book per day, netting simultaneous
                  buy/sell trades on the same ticker before charging cost)
  - netted=False (conservative upper-bound cost: charges every tranche entry
                  and exit independently without cross-tranche netting)

Strictly causal: on rebalance date t close, weights are formed from scores <= t
and earn realized returns starting t+1 close (no look-ahead).
Tracks daily drifting weights, missing/NaN prices (zero return, weight held),
final liquidation cost at the end of the simulation, gross/net exposure,
total traded notional, total transaction cost, CAGR, daily annualized Sharpe
(sqrt(252)), and daily mark-to-market MaxDD.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CanonicalPnLResult:
    daily_gross: pd.Series
    daily_net: pd.Series
    daily_cost: pd.Series
    daily_gross_exp: pd.Series
    daily_net_exp: pd.Series
    summary: dict[str, Any]


def run_canonical_daily_pnl(
    signals_df: pd.DataFrame,
    sig_col: str,
    daily_simple_ret: pd.DataFrame,
    cost_bps: float = 20.0,
    hold_sessions: int = 63,
    n_tranches: int = 3,
    quantile_cut: float = 0.20,
    netted: bool = True,
    liquidate_at_end: bool = True,
) -> CanonicalPnLResult:
    """Simulate overlapping equal-weight long/short tranches with daily MTM P&L."""
    if signals_df.empty:
        empty = pd.Series(dtype="float64")
        return CanonicalPnLResult(empty, empty, empty, empty, empty, {"n_daily_sessions": 0})

    rebal_dates = sorted(pd.Timestamp(d).normalize() for d in signals_df["date"].unique())
    cal = list(pd.to_datetime(daily_simple_ret.index).normalize())
    d2i = {d: i for i, d in enumerate(cal)}
    start_dt = rebal_dates[0]
    if start_dt not in d2i:
        pos = int(np.searchsorted(cal, start_dt))
        start_idx = pos
    else:
        start_idx = d2i[start_dt]
    last_rebal_idx = d2i.get(rebal_dates[-1], len(cal) - 1)
    end_idx = min(len(cal) - 1, last_rebal_idx + hold_sessions)

    rebal_map = {pd.Timestamp(d).normalize(): grp for d, grp in signals_df.groupby("date")}
    scale = 1.0 / float(max(1, n_tranches))
    cost_rate = float(cost_bps) / 10000.0

    # Active tranches: list of {"exit_idx": int, "weights": dict[str, float]}
    active: list[dict[str, Any]] = []
    agg_prev: dict[str, float] = {}

    dates_out: list[pd.Timestamp] = []
    gross_out: list[float] = []
    net_out: list[float] = []
    cost_out: list[float] = []
    gexp_out: list[float] = []
    nexp_out: list[float] = []
    total_traded = 0.0
    total_cost = 0.0
    n_rebal = 0

    for idx in range(start_idx, end_idx + 1):
        dt = cal[idx]

        # 1. Realize today's return on existing active tranches (drifting weights)
        r_day = 0.0
        agg_after_drift: dict[str, float] = {}
        if active:
            ret_row = daily_simple_ret.iloc[idx]
            for tr in active:
                new_w: dict[str, float] = {}
                for c, w in tr["weights"].items():
                    rv = ret_row.get(c, 0.0)
                    if rv is None or not np.isfinite(rv):
                        rv = 0.0
                    else:
                        rv = float(rv)
                    r_day += scale * w * rv
                    w_d = w * (1.0 + rv)
                    new_w[c] = w_d
                    agg_after_drift[c] = agg_after_drift.get(c, 0.0) + scale * w_d
                tr["weights"] = new_w

        # Exposure measured on capital deployed BEFORE today's close trades
        gexp_out.append(float(sum(abs(v) for v in agg_after_drift.values())))
        nexp_out.append(float(sum(agg_after_drift.values())))

        # 2. Exit maturing tranches (or liquidate all on final day)
        is_final_day = liquidate_at_end and (idx == end_idx)
        still_active: list[dict[str, Any]] = []
        unnetted_traded_today = 0.0
        for tr in active:
            if is_final_day or (idx >= tr["exit_idx"]):
                unnetted_traded_today += float(sum(abs(v) for v in tr["weights"].values())) * scale
            else:
                still_active.append(tr)
        active = still_active

        # 3. Enter new tranche if dt is a rebalance date (and not final liquidation)
        if (not is_final_day) and (dt in rebal_map):
            day = rebal_map[dt]
            p = day[sig_col].to_numpy(dtype="float64")
            ciks = day["cik"].astype(str).to_numpy()
            ok = np.isfinite(p)
            p, ciks = p[ok], ciks[ok]
            if len(p) >= 2 and np.nanstd(p) > 0.0:
                q_lo, q_hi = np.quantile(p, [quantile_cut, 1.0 - quantile_cut])
                lm = p >= q_hi
                sm = p <= q_lo
                if lm.any() and sm.any():
                    w_new: dict[str, float] = {}
                    wl = 0.5 / float(lm.sum())
                    ws = -0.5 / float(sm.sum())
                    for c in ciks[lm]:
                        w_new[c] = w_new.get(c, 0.0) + wl
                    for c in ciks[sm]:
                        w_new[c] = w_new.get(c, 0.0) + ws
                    unnetted_traded_today += float(sum(abs(v) for v in w_new.values())) * scale
                    active.append({"exit_idx": idx + hold_sessions, "weights": w_new})
                    n_rebal += 1

        # 4. Aggregate book after today's close trades -> compute traded notional & cost
        agg_new: dict[str, float] = {}
        for tr in active:
            for c, w in tr["weights"].items():
                agg_new[c] = agg_new.get(c, 0.0) + scale * w

        if netted:
            keys = set(agg_after_drift) | set(agg_new)
            traded_today = float(sum(abs(agg_new.get(k, 0.0) - agg_after_drift.get(k, 0.0)) for k in keys))
        else:
            traded_today = unnetted_traded_today

        cost_today = traded_today * cost_rate
        total_traded += traded_today
        total_cost += cost_today
        agg_prev = agg_new

        dates_out.append(dt)
        gross_out.append(r_day)
        cost_out.append(cost_today)
        net_out.append(r_day - cost_today)

    g_s = pd.Series(gross_out, index=dates_out, dtype="float64")
    c_s = pd.Series(cost_out, index=dates_out, dtype="float64")
    n_s = pd.Series(net_out, index=dates_out, dtype="float64")
    ge_s = pd.Series(gexp_out, index=dates_out, dtype="float64")
    ne_s = pd.Series(nexp_out, index=dates_out, dtype="float64")

    nav_g = (1.0 + g_s).cumprod()
    nav_n = (1.0 + n_s).cumprod()
    n_years = max(len(n_s) / 252.0, 1e-6)
    cum_g = float(nav_g.iloc[-1] - 1.0) * 100.0
    cum_n = float(nav_n.iloc[-1] - 1.0) * 100.0
    cagr_g = float(nav_g.iloc[-1] ** (1.0 / n_years) - 1.0) * 100.0
    cagr_n = float(nav_n.iloc[-1] ** (1.0 / n_years) - 1.0) * 100.0
    sd_n = float(n_s.std(ddof=1)) if len(n_s) > 1 else 0.0
    sh_n = float((n_s.mean() / sd_n) * np.sqrt(252.0)) if sd_n > 0 else 0.0
    sd_g = float(g_s.std(ddof=1)) if len(g_s) > 1 else 0.0
    sh_g = float((g_s.mean() / sd_g) * np.sqrt(252.0)) if sd_g > 0 else 0.0
    mdd_n = float(((nav_n / nav_n.cummax()) - 1.0).min()) * 100.0

    summary = {
        "netted": bool(netted),
        "cost_bps_oneway": float(cost_bps),
        "n_daily_sessions": int(len(n_s)),
        "n_rebalances": int(n_rebal),
        "cum_gross_pct": cum_g,
        "cum_net_pct": cum_n,
        "cagr_gross_pct": cagr_g,
        "cagr_net_pct": cagr_n,
        "daily_ann_sharpe_gross": sh_g,
        "daily_ann_sharpe_net": sh_n,
        "max_dd_net_pct": mdd_n,
        "avg_gross_exp": float(ge_s.mean()),
        "avg_net_exp": float(ne_s.mean()),
        "total_oneway_traded_notional": float(total_traded),
        "ann_oneway_turnover_pct": float((total_traded / n_years) * 100.0),
        "total_tx_cost_pct_of_nav": float(total_cost * 100.0),
        "final_liquidation_gross_exp": float(sum(abs(v) for v in agg_prev.values())),
    }
    return CanonicalPnLResult(g_s, n_s, c_s, ge_s, ne_s, summary)
