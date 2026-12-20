"""Low-DOF portfolio construction test on fixed 12-1 Momentum (2012-2026).

Targets the exact failure modes diagnosed in Deney A (2016 NetBeta=-0.704,
ShortExc=-407.9 bps; 2020 NetBeta=-0.757, ShortExc=-559.3 bps) WITHOUT changing
the 12-1 Momentum signal or touching ``configs/forward_2027_v1.json``.

Compares 4 arms (all 20 bps REAL one-way turnover cost):
  - Base: Raw Quintile L/S (top/bot 20%, equal weight)
  - Fix 1: Beta-Neutral Short (scale short leg by clip(beta_L / beta_S, 0.5, 1.5))
  - Fix 2: Inverse-Vol Weighted (1 / vol_63d inside each leg)
  - Fix 3: Combined (Banded 20/30 + Beta-Neutral + Inverse-Vol)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.lab.features import PRICES_PATH

ROOT = Path(__file__).resolve().parents[2]
PANEL_PATH = ROOT / "data" / "processed" / "panel_full.parquet"
QUOTES_2026_PATH = ROOT / "data" / "interim" / "prospective_2026_v1" / "quotes.parquet"
OUT_PATH = ROOT / "artifacts" / "lab" / "portfolio_fixes_v1_report.json"

HORIZON = 63
COST_BPS = 20.0


def _stats(arr: np.ndarray) -> dict[str, float]:
    nav = np.cumprod(1.0 + arr / 3.0)
    cum = float(nav[-1] - 1.0) * 100.0
    yrs = max(len(arr) / 12.0, 1.0 / 12.0)
    ann = float(nav[-1] ** (1.0 / yrs) - 1.0) * 100.0
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min((nav / peak) - 1.0)) * 100.0
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sh = float((np.mean(arr) / sd) * np.sqrt(252.0 / 63.0)) if sd > 0 else 0.0
    return {"cum_pct": cum, "ann_pct": ann, "sharpe": sh, "max_dd_pct": mdd}


def _to(prev_w: dict[str, float], curr_w: dict[str, float]) -> float:
    if not prev_w:
        return 1.0
    keys = set(prev_w) | set(curr_w)
    return 0.5 * sum(abs(curr_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in keys)


def main() -> None:
    panel = pd.read_parquet(PANEL_PATH, columns=["date", "cik", "ticker"])
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel["cik"] = panel["cik"].astype(str)
    meta = panel.sort_values("date").groupby("cik", as_index=False).last()[["cik", "ticker"]]
    tk2c = dict(zip(meta["ticker"], meta["cik"]))
    hist_dates = sorted(panel["date"].unique())

    p_hist = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    p_hist["date"] = pd.to_datetime(p_hist["date"]).dt.normalize()
    p_hist["cik"] = p_hist["cik"].astype(str)
    p_hist = p_hist[p_hist["date"] < "2026-01-01"]

    q26 = pd.read_parquet(QUOTES_2026_PATH, columns=["date", "ticker", "adj_close"])
    q26["date"] = pd.to_datetime(q26["date"]).dt.normalize()
    q26["cik"] = q26["ticker"].map(tk2c)
    q26 = q26.dropna(subset=["cik"])[["date", "cik", "adj_close"]]
    q26["cik"] = q26["cik"].astype(str)
    q26 = q26[q26["date"] >= "2026-01-01"]

    pa = pd.concat([p_hist, q26], ignore_index=True).sort_values(["cik", "date"]).drop_duplicates(["cik", "date"], keep="last").reset_index(drop=True)
    cal = np.sort(pa["date"].unique())
    d2i = {pd.Timestamp(d): i for i, d in enumerate(cal)}
    idx = d2i[hist_dates[-1]]
    d26 = []
    while idx + 21 < len(cal):
        idx += 21
        dn = pd.Timestamp(cal[idx])
        if dn >= pd.Timestamp("2026-01-01") and idx + HORIZON < len(cal):
            d26.append(dn)
    grid = hist_dates + d26
    dset = set(grid)

    pa["adj_c"] = pd.to_numeric(pa["adj_close"], errors="coerce").where(lambda s: s > 0, np.nan)
    pa["lp"] = np.log(pa["adj_c"])
    pa["lr"] = pa.groupby("cik")["lp"].diff().clip(-0.3, 0.3)
    pa = pa.merge(pa.groupby("date")["lr"].mean().rename("mkt_lr"), on="date", how="left")

    parts = []
    for _c, grp in pa.groupby("cik", sort=False):
        g = grp.sort_values("date").reset_index(drop=True)
        lp = g["lp"].shift(1)
        lr = g["lr"].shift(1)
        mlr = g["mkt_lr"].shift(1)
        g["mom_12_1"] = (lp - lp.shift(252)) - (lp - lp.shift(21))
        vm = mlr.rolling(63, min_periods=42).var().replace(0.0, np.nan)
        g["beta_63d"] = (lr.rolling(63, min_periods=42).cov(mlr) / vm).clip(0.1, 3.5)
        g["vol_63d"] = (lr.rolling(63, min_periods=21).std() * np.sqrt(252.0)).clip(0.08, 1.50)
        parts.append(g[g["date"].isin(dset)][["date", "cik", "mom_12_1", "beta_63d", "vol_63d"]])

    df = pd.concat(parts, ignore_index=True)
    adj_piv = pa.pivot(index="date", columns="cik", values="adj_close")
    ret_map = {
        d: np.log((adj_piv.loc[pd.Timestamp(cal[d2i[d] + HORIZON])] / adj_piv.loc[d]).where(lambda s: s > 0))
        for d in grid
    }
    df["y_raw"] = [float(ret_map[d].get(c, np.nan)) for d, c in zip(df["date"], df["cik"])]
    df = df[np.isfinite(df["y_raw"])].copy()
    df["y_s"] = np.expm1(df["y_raw"])

    dates = sorted(df["date"].unique())
    prev = {"base": {}, "bn": {}, "ivol": {}, "comb": {}}
    band_l, band_s = set(), set()
    rows = []

    for dt in dates:
        day = df[df["date"] == dt]
        ciks = day["cik"].to_numpy()
        p = day["mom_12_1"].fillna(0.0).to_numpy()
        y_s = day["y_s"].to_numpy()
        beta = day["beta_63d"].fillna(1.0).to_numpy()
        vol = day["vol_63d"].fillna(0.25).to_numpy()
        iv = 1.0 / vol

        q20, q80 = np.quantile(p, [0.20, 0.80])
        lm, sm = p >= q80, p <= q20

        # Base: equal weight L/S
        w_base = {**{c: 0.5 / lm.sum() for c in ciks[lm]}, **{c: -0.5 / sm.sum() for c in ciks[sm]}}
        g_base = 0.5 * float(np.mean(y_s[lm])) - 0.5 * float(np.mean(y_s[sm]))

        # Fix 1: Beta-Neutral short leg
        b_l = float(np.mean(beta[lm]))
        b_s = float(np.mean(beta[sm]))
        s_scale = float(np.clip(b_l / max(b_s, 0.2), 0.5, 1.5))
        w_bn = {**{c: 0.5 / lm.sum() for c in ciks[lm]}, **{c: -0.5 * s_scale / sm.sum() for c in ciks[sm]}}
        g_bn = 0.5 * float(np.mean(y_s[lm])) - 0.5 * s_scale * float(np.mean(y_s[sm]))

        # Fix 2: Inverse-Vol weighted inside each leg
        wl = iv[lm] / iv[lm].sum()
        ws = iv[sm] / iv[sm].sum()
        w_iv = {**{c: float(0.5 * w) for c, w in zip(ciks[lm], wl)}, **{c: float(-0.5 * w) for c, w in zip(ciks[sm], ws)}}
        g_iv = 0.5 * float(np.sum(wl * y_s[lm])) - 0.5 * float(np.sum(ws * y_s[sm]))

        # Fix 3: Combined (Banded 20/30 + Beta-Neutral + Inverse-Vol)
        pct = day["mom_12_1"].rank(pct=True, method="average").to_numpy()
        new_l, new_s = set(), set()
        for c, pr in zip(ciks, pct):
            if pr >= 0.80 or (c in band_l and pr >= 0.70):
                new_l.add(c)
            elif pr <= 0.20 or (c in band_s and pr <= 0.30):
                new_s.add(c)
        band_l, band_s = new_l, new_s
        lmc = np.isin(ciks, list(new_l))
        smc = np.isin(ciks, list(new_s))
        wlc = iv[lmc] / iv[lmc].sum()
        wsc = iv[smc] / iv[smc].sum()
        blc = float(np.sum(wlc * beta[lmc]))
        bsc = float(np.sum(wsc * beta[smc]))
        ssc = float(np.clip(blc / max(bsc, 0.2), 0.5, 1.5))
        w_cb = {**{c: float(0.5 * w) for c, w in zip(ciks[lmc], wlc)}, **{c: float(-0.5 * ssc * w) for c, w in zip(ciks[smc], wsc)}}
        g_cb = 0.5 * float(np.sum(wlc * y_s[lmc])) - 0.5 * ssc * float(np.sum(wsc * y_s[smc]))

        rec: dict = {"date": dt, "year": int(dt.year), "s_scale": s_scale}
        for key, w, g in [("base", w_base, g_base), ("bn", w_bn, g_bn), ("ivol", w_iv, g_iv), ("comb", w_cb, g_cb)]:
            t_val = _to(prev[key], w)
            prev[key] = w
            rec[f"{key}_to"] = t_val
            rec[f"{key}_net"] = g - (2.0 * t_val * COST_BPS / 10000.0)
        rows.append(rec)

    ts = pd.DataFrame(rows)
    eras = [("2012-16", 2012, 2016), ("2017-22", 2017, 2022), ("2023-26", 2023, 2026)]
    print(f"\n=== PORTFOLIO FIXES ON 12-1 MOMENTUM (2012-2026, {len(ts)} dates, 20 bps REAL TURNOVER) ===")
    report = {}
    for key, lbl in [
        ("base", "Base: Raw Quintile L/S"),
        ("bn", "Fix 1: Beta-Neutral Short"),
        ("ivol", "Fix 2: Inverse-Vol L/S"),
        ("comb", "Fix 3: Banded+BetaNeut+InvVol"),
    ]:
        full = _stats(ts[f"{key}_net"].to_numpy())
        avg_to = float(ts[f"{key}_to"].iloc[1:].mean()) * 100.0
        era_s = {el: _stats(ts[(ts["year"] >= y0) & (ts["year"] <= y1)][f"{key}_net"].to_numpy()) for el, y0, y1 in eras}
        report[key] = {"label": lbl, "avg_to_pct": avg_to, "full": full, "eras": era_s}
        print(
            f"  {lbl:30s} (TO={avg_to:4.1f}%) | ALL: {full['cum_pct']:+6.2f}% (Sh {full['sharpe']:+.2f}, MDD {full['max_dd_pct']:+6.2f}%) "
            f"| 12-16: {era_s['2012-16']['ann_pct']:+5.2f}%/y | 17-22: {era_s['2017-22']['ann_pct']:+5.2f}%/y | 23-26: {era_s['2023-26']['ann_pct']:+5.2f}%/y"
        )

    # Check exact crash years (2016 and 2020)
    print("\n[CRASH YEARS CHECK — MEAN NET TRANCHE BPS]")
    for yr in (2016, 2020):
        sub = ts[ts["year"] == yr]
        print(
            f"  {yr}: Base={sub['base_net'].mean()*10000:+6.1f} | "
            f"BetaNeut={sub['bn_net'].mean()*10000:+6.1f} | "
            f"InvVol={sub['ivol_net'].mean()*10000:+6.1f} | "
            f"Combined={sub['comb_net'].mean()*10000:+6.1f}"
        )

    OUT_PATH.write_text(
        json.dumps({"executed_at_utc": datetime.now(timezone.utc).isoformat(), "results": report}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
