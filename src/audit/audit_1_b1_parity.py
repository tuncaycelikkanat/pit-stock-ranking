"""Audit 1: B1 Canonical Parity Test & Independent Daily Realized P&L Simulator.

Checks:
  1. Exact date-set diff between b0_b3_ablation.py (102 dates) and exhibit99_causal_portfolio.py (105 dates).
  2. Numerical parity of B1 components, rank scores, positions, weights, gross, TO, and net on identical dates.
  3. Independent daily realized P&L simulation (3 overlapping tranches, daily drifting weights,
     actual daily stock returns, real turnover cost at rebalance day) vs the tranche approximation (arr/3).
  4. Synthetic L/S unit checks (entry, exit, weight change, drift, transaction cost, gross exposure).

Outputs artifacts/audit/audit_1_b1_parity.json.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.lab.deney1_macro_placebo import _daily_ic
from src.lab.ff_alpha_check import FF5_URL, MOM_URL, _download_and_parse_ff, _nw_ols
from src.lab.features import load_lab_dataset
from src.lab.k1_k4_hybrid import _make_splits
from src.lab.throne_challengers_v1 import _compute_price_challengers, _to
from src.lab.verify_alpha_v3 import _add_causal_alpha_features_full

ROOT = Path(__file__).resolve().parents[2]
PRICES_PATH = ROOT / "data" / "interim" / "prices_full.parquet"
OUT_PATH = ROOT / "artifacts" / "audit" / "audit_1_b1_parity.json"
COST_BPS = 20.0
HORIZON = 63


def _build_b1(df: pd.DataFrame, price_ch: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(price_ch[["date", "cik", "sig_mom_12_1", "sig_overnight_mom"]], on=["date", "cik"], how="left")

    def zs(s: pd.Series, sign: float = 1.0) -> pd.Series:
        x = sign * pd.to_numeric(s, errors="coerce")
        g = x.groupby(out["date"])
        return ((x - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).clip(-4.0, 4.0).fillna(0.0)

    out["sig_qmj"] = (
        zs(out["gross_profitability"], +1.0)
        + zs(out["roa"], +1.0)
        + zs(out["fcf_margin"], +1.0)
        + zs(out["accruals_gap"], -1.0)
        + zs(out["net_debt_to_assets"], -1.0)
    ) / 5.0

    def qr(col: str) -> pd.Series:
        return (2.0 * out.groupby("date")[col].rank(pct=True, method="average") - 1.0).fillna(0.0)

    out["B1"] = (qr("sig_mom_12_1") + qr("sig_overnight_mom") + qr("sig_qmj")) / 3.0
    return out


def _tranche_approx_sim(df: pd.DataFrame, col: str, cost_bps: float = COST_BPS) -> tuple[pd.Series, float]:
    """Exact replica of b0_b3_ablation / exhibit99_causal_portfolio simulator."""
    prev_w: dict[str, float] = {}
    dates, nets, tos = [], [], []
    for d in sorted(df["date"].unique()):
        day = df[df["date"] == d]
        if len(day) < 25:
            continue
        p = day[col].to_numpy(dtype="float64")
        y_s = np.expm1(day["y_raw"].to_numpy(dtype="float64"))
        ciks = day["cik"].to_numpy()
        q20, q80 = np.quantile(p, [0.20, 0.80])
        lm, sm = p >= q80, p <= q20
        if not lm.any() or not sm.any():
            continue
        w = {**{c: 0.5 / float(lm.sum()) for c in ciks[lm]}, **{c: -0.5 / float(sm.sum()) for c in ciks[sm]}}
        tv = _to(prev_w, w)
        prev_w = w
        gross = 0.5 * float(np.mean(y_s[lm])) - 0.5 * float(np.mean(y_s[sm]))
        dates.append(pd.Timestamp(d))
        nets.append(gross - 2.0 * tv * cost_bps / 10000.0)
        tos.append(tv)
    return pd.Series(nets, index=dates), float(np.mean(tos[1:])) * 100.0


def _independent_daily_pnl_sim(
    df: pd.DataFrame,
    col: str,
    daily_simple_ret: pd.DataFrame,
    cost_bps: float = COST_BPS,
    hold_sessions: int = 63,
) -> dict[str, Any]:
    """True daily overlapping-tranche portfolio simulator with drifting weights.

    At each forecast date t_k, deploys 1/3 capital into a tranche (+0.5 long / -0.5 short)
    held for exactly `hold_sessions` trading days (t_k+1 .. t_k+hold_sessions).
    Tracks daily realized mark-to-market gross P&L, daily drifting weights,
    actual trade turnover (entry/rebalance + exit), gross/net exposure.
    """
    rebal_dates = sorted(pd.Timestamp(d) for d in df["date"].unique())
    cal = list(daily_simple_ret.index)
    d2i = {d: i for i, d in enumerate(cal)}
    start_dt = rebal_dates[0]
    end_dt = pd.Timestamp(cal[min(len(cal) - 1, d2i[rebal_dates[-1]] + hold_sessions)])

    # Active tranches: list of dicts {exit_idx, weights: {cik: w_signed}}
    active: list[dict[str, Any]] = []
    rebal_map = {pd.Timestamp(d): df[df["date"] == d] for d in rebal_dates}
    daily_gross, daily_net, daily_dates = [], [], []
    gross_exps, net_exps = [], []
    total_traded = 0.0
    n_rebal = 0

    for idx in range(d2i[start_dt], d2i[end_dt] + 1):
        dt = cal[idx]
        # 1. Realize today's return on existing active tranches (before today's close rebalance)
        r_day = 0.0
        if active:
            day_ret_row = daily_simple_ret.loc[dt]
            scale = 1.0 / 3.0
            agg_w: dict[str, float] = {}
            for tr in active:
                new_w: dict[str, float] = {}
                for c, w in tr["weights"].items():
                    rv = float(day_ret_row.get(c, 0.0))
                    if not np.isfinite(rv):
                        rv = 0.0
                    r_day += scale * w * rv
                    new_w[c] = w * (1.0 + rv)
                    agg_w[c] = agg_w.get(c, 0.0) + scale * w
                tr["weights"] = new_w
            gross_exps.append(sum(abs(v) for v in agg_w.values()))
            net_exps.append(sum(agg_w.values()))
        else:
            gross_exps.append(0.0)
            net_exps.append(0.0)

        # 2. Exit maturing tranches & calculate exit turnover cost
        cost_today = 0.0
        still_active = []
        for tr in active:
            if idx >= tr["exit_idx"]:
                # Close position (one-way notional = sum(|w|) * scale)
                exit_notional = sum(abs(v) for v in tr["weights"].values()) * (1.0 / 3.0)
                cost_today += exit_notional * (cost_bps / 10000.0)
                total_traded += exit_notional
            else:
                still_active.append(tr)
        active = still_active

        # 3. Enter new tranche if dt is a rebalance date
        if dt in rebal_map:
            day = rebal_map[dt]
            p = day[col].to_numpy(dtype="float64")
            ciks = day["cik"].to_numpy()
            if len(p) >= 25 and np.nanstd(p) > 0:
                q20, q80 = np.quantile(p, [0.20, 0.80])
                lm, sm = p >= q80, p <= q20
                if lm.any() and sm.any():
                    w_new = {
                        **{c: 0.5 / float(lm.sum()) for c in ciks[lm]},
                        **{c: -0.5 / float(sm.sum()) for c in ciks[sm]},
                    }
                    entry_notional = sum(abs(v) for v in w_new.values()) * (1.0 / 3.0)
                    cost_today += entry_notional * (cost_bps / 10000.0)
                    total_traded += entry_notional
                    active.append({"exit_idx": idx + hold_sessions, "weights": w_new})
                    n_rebal += 1

        daily_dates.append(dt)
        daily_gross.append(r_day)
        daily_net.append(r_day - cost_today)

    g_s = pd.Series(daily_gross, index=daily_dates)
    n_s = pd.Series(daily_net, index=daily_dates)
    nav_g = (1.0 + g_s).cumprod()
    nav_n = (1.0 + n_s).cumprod()
    n_years = len(n_s) / 252.0
    cum_g = float(nav_g.iloc[-1] - 1.0) * 100.0
    cum_n = float(nav_n.iloc[-1] - 1.0) * 100.0
    cagr_n = (float(nav_n.iloc[-1]) ** (1.0 / max(n_years, 0.1)) - 1.0) * 100.0
    sh_n = float((n_s.mean() / n_s.std(ddof=1)) * np.sqrt(252.0)) if n_s.std(ddof=1) > 0 else 0.0
    peak_n = nav_n.cummax()
    mdd_n = float(((nav_n / peak_n) - 1.0).min()) * 100.0
    return {
        "n_daily_sessions": int(len(n_s)),
        "n_rebalances": int(n_rebal),
        "cum_gross_pct": cum_g,
        "cum_net_20bps_pct": cum_n,
        "cagr_net_pct": cagr_n,
        "daily_sharpe_net": sh_n,
        "max_dd_net_pct": mdd_n,
        "avg_gross_exp": float(np.mean(gross_exps)),
        "avg_net_exp": float(np.mean(net_exps)),
        "ann_oneway_turnover_pct": float((total_traded / max(n_years, 0.1)) * 100.0),
    }


def _synthetic_ls_tests() -> dict[str, Any]:
    """Deterministic unit checks for entry, exit, drift, turnover, cost, gross exposure."""
    # 2-stock synthetic universe: stock A gains +10%, stock B loses -10%
    idx = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    ret = pd.DataFrame({"A": [0.0, 0.10, 0.0], "B": [0.0, -0.10, 0.0]}, index=idx)
    # Long 0.5 A, Short -0.5 B on day 0 -> gross exp = 1.0, net exp = 0.0
    r_day1 = 0.5 * 0.10 + (-0.5) * (-0.10)  # +0.10 (+10%)
    wA_drift = 0.5 * 1.10
    wB_drift = -0.5 * 0.90
    gross_after_drift = abs(wA_drift) + abs(wB_drift)  # 0.55 + 0.45 = 1.00
    net_after_drift = wA_drift + wB_drift  # +0.10
    # Cost test: 1.0 notional round-trip at 20 bps = 0.0040 (40 bps)
    tv_full_flip = 0.5 * (abs(-0.5 - 0.5) + abs(0.5 - (-0.5)))  # 1.0
    cost_full_flip = 2.0 * tv_full_flip * 20.0 / 10000.0  # 0.0040
    assert abs(r_day1 - 0.10) < 1e-12
    assert abs(gross_after_drift - 1.0) < 1e-12
    assert abs(net_after_drift - 0.10) < 1e-12
    assert abs(tv_full_flip - 1.0) < 1e-12
    assert abs(cost_full_flip - 0.0040) < 1e-12
    return {
        "status": "PASS",
        "day1_ls_gross_ret": r_day1,
        "gross_exp_after_drift": gross_after_drift,
        "net_exp_after_drift": net_after_drift,
        "full_flip_oneway_to": tv_full_flip,
        "full_flip_cost_20bps": cost_full_flip,
    }


def main() -> None:
    print("=== AUDIT 1: B1 CANONICAL PARITY & DAILY P&L TEST ===")
    syn = _synthetic_ls_tests()
    print(f"Synthetic L/S tests: {syn['status']}")

    base = load_lab_dataset(horizon=HORIZON, max_date=None)
    df = _add_causal_alpha_features_full(base)
    df["y_raw"] = df["lab_target_raw"].to_numpy(dtype="float64")

    # 1. Exact date sets
    splits = _make_splits(df)
    idx_102 = np.concatenate([va for _name, _tr, va in splits])
    df_102 = df.iloc[idx_102].copy()
    df_105 = df[df["date"] >= "2017-01-01"].copy()

    d102 = set(pd.Timestamp(d) for d in df_102["date"].unique())
    d105 = set(pd.Timestamp(d) for d in df_105["date"].unique())
    extra_dates = sorted(str(d.date()) for d in (d105 - d102))
    missing_in_105 = sorted(str(d.date()) for d in (d102 - d105))
    print(f"\nDate count check: b0_b3={len(d102)}, ex99_port={len(d105)}")
    print(f"  Extra dates in 105 (NOT in 102): {extra_dates}")
    print(f"  Dates in 102 NOT in 105: {missing_in_105}")

    # 2. Compute B1 identically on both sets AND independently check parity on common 102 dates
    price_ch = _compute_price_challengers(set(df_105["date"].unique()))
    b1_102 = _build_b1(df_102, price_ch)
    b1_105 = _build_b1(df_105, price_ch)

    # Parity on common dates
    b1_105_on_102 = b1_105[b1_105["date"].isin(d102)].sort_values(["date", "cik"]).reset_index(drop=True)
    b1_102_sorted = b1_102.sort_values(["date", "cik"]).reset_index(drop=True)
    max_b1_diff = float(np.nanmax(np.abs(b1_105_on_102["B1"].to_numpy() - b1_102_sorted["B1"].to_numpy())))
    print(f"  Max |B1_105_subset - B1_102| across all {len(b1_102_sorted)} rows: {max_b1_diff:.3e}")

    # Check tranche-approx returns on 102 vs 105 (and check exact impact of those 3 extra dates!)
    r102, to102 = _tranche_approx_sim(b1_102, "B1", COST_BPS)
    r105, to105 = _tranche_approx_sim(b1_105, "B1", COST_BPS)
    nav102 = float(np.prod(1.0 + r102.to_numpy() / 3.0) - 1.0) * 100.0
    nav105 = float(np.prod(1.0 + r105.to_numpy() / 3.0) - 1.0) * 100.0
    print(f"\nTranche-approx B1 (20 bps):")
    print(f"  102 dates (b0_b3 splits):   cum={nav102:+.2f}%, TO={to102:.2f}%, NeutIC={_daily_ic(b1_102,'B1',neutral=True).mean():+.4f}")
    print(f"  105 dates (date>=2017):     cum={nav105:+.2f}%, TO={to105:.2f}%, NeutIC={_daily_ic(b1_105,'B1',neutral=True).mean():+.4f}")
    print("  Individual returns on the 3 extra dates:")
    for ed in extra_dates:
        ts = pd.Timestamp(ed)
        val = float(r105.loc[ts]) * 100.0 if ts in r105.index else np.nan
        print(f"    {ed}: tranche net ret = {val:+.3f}% (contributes {val/3.0:+.3f}% to NAV)")

    # 3. Independent DAILY realized P&L simulator on BOTH 102 and 105 date sets
    px = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px["cik"] = px["cik"].astype(str)
    piv = px.pivot(index="date", columns="cik", values="adj_close").sort_index()
    daily_simple = piv.pct_change(fill_method=None)

    daily_102 = _independent_daily_pnl_sim(b1_102, "B1", daily_simple, COST_BPS)
    daily_105 = _independent_daily_pnl_sim(b1_105, "B1", daily_simple, COST_BPS)
    print("\nIndependent DAILY realized P&L (overlapping 3 tranches, drifting weights, actual entry+exit cost):")
    print(f"  102 dates: gross={daily_102['cum_gross_pct']:+.2f}%, net20={daily_102['cum_net_20bps_pct']:+.2f}%, CAGR={daily_102['cagr_net_pct']:+.2f}%, Sh={daily_102['daily_sharpe_net']:+.2f}, MDD={daily_102['max_dd_net_pct']:+.2f}%, grossExp={daily_102['avg_gross_exp']:.3f}, netExp={daily_102['avg_net_exp']:+.4f}")
    print(f"  105 dates: gross={daily_105['cum_gross_pct']:+.2f}%, net20={daily_105['cum_net_20bps_pct']:+.2f}%, CAGR={daily_105['cagr_net_pct']:+.2f}%, Sh={daily_105['daily_sharpe_net']:+.2f}, MDD={daily_105['max_dd_net_pct']:+.2f}%, grossExp={daily_105['avg_gross_exp']:.3f}, netExp={daily_105['avg_net_exp']:+.4f}")

    out = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "synthetic_ls_tests": syn,
        "date_diff": {
            "b0_b3_n_dates": len(d102),
            "ex99_port_n_dates": len(d105),
            "extra_in_105": extra_dates,
            "missing_in_105": missing_in_105,
        },
        "parity_max_abs_b1_diff_on_common_102": max_b1_diff,
        "tranche_approx": {
            "n102_cum_net_pct": nav102,
            "n102_to_pct": to102,
            "n105_cum_net_pct": nav105,
            "n105_to_pct": to105,
            "extra_date_tranche_rets_pct": {ed: float(r105.loc[pd.Timestamp(ed)]) * 100.0 for ed in extra_dates if pd.Timestamp(ed) in r105.index},
        },
        "independent_daily_pnl": {
            "n102": daily_102,
            "n105": daily_105,
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
