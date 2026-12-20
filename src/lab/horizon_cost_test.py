"""Horizon & Cost Sensitivity Test: 5d (Weekly) vs 21d (Monthly) vs 63d (Quarterly).

Uses existing daily OHLCV (2017-2025, zero new downloads) with strictly causal
<= t-1 features and REAL one-way turnover cost at 5 / 10 / 20 bps.
Compares:
  - Mom 12-1 (long-horizon trend)
  - Short-Term Reversal 5d (-ret_5d)
  - 1m Reversal 21d (-ret_21d)
  - Overnight Mom (12-1)
  - B1 (12-1 + Overnight + Clean QMJ, equal date-rank)

Outputs artifacts/lab/horizon_cost_sensitivity_report.json.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.lab.throne_challengers_v1 import _to

ROOT = Path(__file__).resolve().parents[2]
OHLCV_PATH = ROOT / "data" / "interim" / "ohlcv_full.parquet"
PANEL_PATH = ROOT / "data" / "processed" / "panel_full.parquet"
OUT_PATH = ROOT / "artifacts" / "lab" / "horizon_cost_sensitivity_report.json"

HORIZONS = (5, 21, 63)
COST_GRID = (5.0, 10.0, 20.0)


def _eval_horizon(feat: pd.DataFrame, sig_col: str, target_col: str, horizon: int) -> dict[str, Any]:
    dates = sorted(feat["date"].unique())
    ics = []
    gross_rets, tos = [], []
    prev_w: dict[str, float] = {}

    for d in dates:
        day = feat[feat["date"] == d]
        p = day[sig_col].to_numpy(dtype="float64")
        y_lr = day[target_col].to_numpy(dtype="float64")
        ok = np.isfinite(p) & np.isfinite(y_lr)
        if ok.sum() < 50:
            continue
        p, y_lr = p[ok], y_lr[ok]
        ciks = day["cik"].to_numpy()[ok]
        rho = spearmanr(p, y_lr).statistic
        ics.append(float(rho) if np.isfinite(rho) else 0.0)

        q20, q80 = np.quantile(p, [0.20, 0.80])
        lm, sm = p >= q80, p <= q20
        if not lm.any() or not sm.any():
            continue
        y_s = np.expm1(y_lr)
        w = {**{c: 0.5 / float(lm.sum()) for c in ciks[lm]}, **{c: -0.5 / float(sm.sum()) for c in ciks[sm]}}
        tv = _to(prev_w, w)
        prev_w = w
        gross = 0.5 * float(np.mean(y_s[lm])) - 0.5 * float(np.mean(y_s[sm]))
        gross_rets.append(gross)
        tos.append(tv)

    g_arr = np.asarray(gross_rets, dtype="float64")
    t_arr = np.asarray(tos, dtype="float64")
    ppy = 252.0 / float(horizon)
    ann_gross = float(np.mean(g_arr)) * ppy * 100.0
    avg_to = float(np.mean(t_arr[1:])) * 100.0 if len(t_arr) > 1 else 0.0
    ann_to = (avg_to / 100.0) * ppy * 100.0

    costs: dict[str, Any] = {}
    for bps in COST_GRID:
        net = g_arr - (2.0 * t_arr * bps / 10000.0)
        sd = float(np.std(net, ddof=1)) if len(net) > 1 else 0.0
        sh = float((np.mean(net) / sd) * np.sqrt(ppy)) if sd > 0 else 0.0
        nav = np.cumprod(1.0 + net)
        tot = float(nav[-1] - 1.0) * 100.0
        costs[f"{int(bps)}bps"] = {
            "ann_net_pct": float(np.mean(net)) * ppy * 100.0,
            "cum_net_pct": tot,
            "sharpe": sh,
        }

    return {
        "n_dates": int(len(g_arr)),
        "raw_ic": float(np.mean(ics)),
        "ann_gross_pct": ann_gross,
        "to_per_rebal_pct": avg_to,
        "ann_oneway_to_pct": ann_to,
        "costs": costs,
    }


def main() -> None:
    print("Loading daily OHLCV (2015-2025 for warmup, testing 2017-2025)...", flush=True)
    px = pd.read_parquet(OHLCV_PATH, columns=["date", "cik", "open", "close", "adj_close"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px["cik"] = px["cik"].astype(str)
    px = px[px["date"] >= "2015-01-01"].sort_values(["cik", "date"]).copy()

    # Load PIT QMJ ratios from panel_full and forward-fill strictly within CIK (<= t)
    qmj_cols = ["date", "cik", "gross_profitability", "roa", "fcf_margin", "accruals_gap", "net_debt_to_assets"]
    panel = pd.read_parquet(PANEL_PATH, columns=qmj_cols)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel["cik"] = panel["cik"].astype(str)

    # Compute strictly causal <= t-1 price features and forward targets for 5/21/63d
    cal = sorted(px["date"].unique())
    eval_start_i = int(np.searchsorted(cal, pd.Timestamp("2017-01-01")))

    parts = []
    for _c, grp in px.groupby("cik", sort=False):
        g = grp.sort_values("date").reset_index(drop=True)
        o = pd.to_numeric(g["open"], errors="coerce").shift(1)
        c = pd.to_numeric(g["close"], errors="coerce").shift(1)
        adj_l = pd.to_numeric(g["adj_close"], errors="coerce").shift(1)
        adj_raw = pd.to_numeric(g["adj_close"], errors="coerce")
        prev_c = c.shift(1)

        lp_l = np.log(adj_l.where(adj_l > 0))
        lp_raw = np.log(adj_raw.where(adj_raw > 0))
        on_lr = np.log((o / prev_c).where((o > 0) & (prev_c > 0))).clip(-0.25, 0.25)

        g["sig_mom_12_1"] = (lp_l - lp_l.shift(252)) - (lp_l - lp_l.shift(21))
        g["sig_rev_5d"] = -(lp_l - lp_l.shift(5))
        g["sig_rev_21d"] = -(lp_l - lp_l.shift(21))
        g["sig_overnight"] = on_lr.rolling(252, min_periods=126).sum() - on_lr.rolling(21, min_periods=10).sum()

        # Forward targets from t close to t+H close
        for h in HORIZONS:
            g[f"y_{h}d"] = lp_raw.shift(-h) - lp_raw

        parts.append(
            g[g["date"] >= "2017-01-01"][
                ["date", "cik", "sig_mom_12_1", "sig_rev_5d", "sig_rev_21d", "sig_overnight", "y_5d", "y_21d", "y_63d"]
            ]
        )

    feat_all = pd.concat(parts, ignore_index=True)

    # Merge monthly QMJ (strictly merge_asof backward per CIK)
    panel = panel.sort_values(["cik", "date"]).copy()
    feat_all = feat_all.sort_values(["cik", "date"]).copy()
    panel_parts = []
    for col, sgn in [
        ("gross_profitability", +1.0),
        ("roa", +1.0),
        ("fcf_margin", +1.0),
        ("accruals_gap", -1.0),
        ("net_debt_to_assets", -1.0),
    ]:
        s = sgn * pd.to_numeric(panel[col], errors="coerce")
        gp = s.groupby(panel["date"])
        panel_parts.append(((s - gp.transform("mean")) / gp.transform("std").replace(0.0, np.nan)).clip(-4.0, 4.0).fillna(0.0))
    panel["sig_qmj"] = sum(panel_parts) / 5.0

    # Fast backward-asof join per CIK via global sorted merge_asof (force matching ns unit)
    qmj_s = panel[["date", "cik", "sig_qmj"]].copy()
    qmj_s["date"] = qmj_s["date"].dt.as_unit("ns")
    feat_all["date"] = feat_all["date"].dt.as_unit("ns")
    qmj_s = qmj_s.sort_values("date")
    feat_all = pd.merge_asof(
        feat_all.sort_values("date"),
        qmj_s,
        on="date",
        by="cik",
        direction="backward",
    )

    # B1 equal date-rank composite
    def qr(df: pd.DataFrame, col: str) -> pd.Series:
        return (2.0 * df.groupby("date")[col].rank(pct=True, method="average") - 1.0).fillna(0.0)

    feat_all["sig_b1"] = (qr(feat_all, "sig_mom_12_1") + qr(feat_all, "sig_overnight") + qr(feat_all, "sig_qmj")) / 3.0

    signals = [
        ("12-1 Momentum", "sig_mom_12_1"),
        ("Rev 5d (-ret_5d)", "sig_rev_5d"),
        ("Rev 21d (-ret_21d)", "sig_rev_21d"),
        ("Overnight Mom", "sig_overnight"),
        ("B1 (12-1+ON+QMJ)", "sig_b1"),
    ]

    report: dict[str, Any] = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "period": "2017-2025 (non-overlapping rebalances per horizon, real one-way TO)",
        "horizons": {},
    }

    for h in HORIZONS:
        # Non-overlapping rebalance grid every H sessions for clean cost & Sharpe comparison
        grid = set(cal[eval_start_i : len(cal) - h : h])
        sub = feat_all[feat_all["date"].isin(grid)].copy()
        print(f"\n=== HORIZON {h}d (non-overlapping, {sub['date'].nunique()} rebalances, 2017-2025) ===")
        print(f"{'Signal':18s} | {'RawIC':>6s} | {'Gross%/y':>8s} | {'TO/r%':>6s} | {'5bps Sh':>7s} | {'10bps Sh':>8s} | {'20bps Net/y (Sh)':>18s}")
        print("-" * 88)
        h_res = {}
        for lbl, col in signals:
            r = _eval_horizon(sub, col, f"y_{h}d", h)
            h_res[lbl] = r
            c5, c10, c20 = r["costs"]["5bps"], r["costs"]["10bps"], r["costs"]["20bps"]
            print(
                f"{lbl:18s} | {r['raw_ic']:+6.4f} | {r['ann_gross_pct']:+7.2f}% | {r['to_per_rebal_pct']:5.1f}% | "
                f"{c5['sharpe']:+7.2f} | {c10['sharpe']:+8.2f} | {c20['ann_net_pct']:+6.2f}% ({c20['sharpe']:+5.2f})"
            )
        report["horizons"][f"{h}d"] = h_res

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
