"""Deney A — Exact loss anatomy of 12-1 Momentum (2012-2026, zero tuning, 4 frozen arms).

Answers: Why did raw 12-1 Momentum produce positive beta/vol/sector-neutral IC
in every era (+0.018 to +0.052) yet lose -10.44% net at 20 bps in L/S?

Measures (strictly pre-specified, no retuning):
  1. Gross (0 bps) vs Net (20 bps) decomposition + total transaction cost drag.
  2. Leg decomposition vs equal-weight 291-stock universe (Long excess & Short excess),
     broken down year-by-year (2012-2026) to separate momentum crashes from broad drag.
  3. Portfolio beta time series (beta_Long, beta_Short, net beta).
  4. Four frozen arms evaluated on 2012-16, 2017-22, and 2023-26 (20 bps net):
       - Arm 1: Raw Quintile L/S (top/bottom 20%)
       - Arm 2: Sector-Neutral L/S (within each sic_2digit >= 5 issuers: top/bot 20%)
       - Arm 3: Banded / Hysteresis L/S (enter top/bot 20%, keep while in top/bot 30%)
       - Arm 4: Long-Only top 20% excess return vs equal-weight universe (EW291)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.lab.features import PRICES_PATH

ROOT = Path(__file__).resolve().parents[2]
PANEL_PATH = ROOT / "data" / "processed" / "panel_full.parquet"
QUOTES_2026_PATH = ROOT / "data" / "interim" / "prospective_2026_v1" / "quotes.parquet"
OUT_PATH = ROOT / "artifacts" / "lab" / "deney_a_loss_anatomy.json"

HORIZON = 63
COST_BPS = 20.0


def _stats_from_tranches(tranche_rets: np.ndarray, dates: list[pd.Timestamp]) -> dict[str, float]:
    if len(tranche_rets) == 0:
        return {"cum_pct": 0.0, "ann_pct": 0.0, "sharpe": 0.0, "max_dd_pct": 0.0}
    nav = np.cumprod(1.0 + tranche_rets / 3.0)
    cum = float(nav[-1] - 1.0)
    # 12 forecast dates per year (252/21)
    years = max(len(tranche_rets) / 12.0, 1.0 / 12.0)
    ann = float(nav[-1] ** (1.0 / years) - 1.0)
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min((nav / peak) - 1.0))
    sd = float(np.std(tranche_rets, ddof=1)) if len(tranche_rets) > 1 else 0.0
    sharpe = float((np.mean(tranche_rets) / sd) * np.sqrt(252.0 / 63.0)) if sd > 0 else 0.0
    return {
        "cum_pct": cum * 100.0,
        "ann_pct": ann * 100.0,
        "sharpe": sharpe,
        "max_dd_pct": mdd * 100.0,
        "dates": int(len(dates)),
    }


def _one_way_turnover(prev_w: dict[str, float], curr_w: dict[str, float]) -> float:
    if not prev_w:
        return 1.0
    keys = set(prev_w) | set(curr_w)
    return 0.5 * sum(abs(curr_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in keys)


def main() -> None:
    panel = pd.read_parquet(PANEL_PATH, columns=["date", "cik", "ticker", "sic_2digit"])
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel["cik"] = panel["cik"].astype(str)
    meta = panel.sort_values("date").groupby("cik", as_index=False).last()[["cik", "ticker", "sic_2digit"]]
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
        g["beta_63d"] = (lr.rolling(63, min_periods=42).cov(mlr) / vm).clip(-2.0, 4.0)
        parts.append(g[g["date"].isin(dset)][["date", "cik", "mom_12_1", "beta_63d"]])

    df = pd.concat(parts, ignore_index=True).merge(meta[["cik", "sic_2digit"]], on="cik", how="left")
    adj_piv = pa.pivot(index="date", columns="cik", values="adj_close")
    ret_map = {
        d: np.log((adj_piv.loc[pd.Timestamp(cal[d2i[d] + HORIZON])] / adj_piv.loc[d]).where(lambda s: s > 0))
        for d in grid
    }
    df["y_raw"] = [float(ret_map[d].get(c, np.nan)) for d, c in zip(df["date"], df["cik"])]
    df = df[np.isfinite(df["y_raw"])].copy()
    df["y_s"] = np.expm1(df["y_raw"])

    dates = sorted(df["date"].unique())
    rec_rows = []
    prev_raw: dict[str, float] = {}
    prev_sec: dict[str, float] = {}
    prev_band: dict[str, float] = {}
    prev_lo: dict[str, float] = {}
    band_long_set: set[str] = set()
    band_short_set: set[str] = set()

    for dt in dates:
        day = df[df["date"] == dt].copy()
        ew_mkt = float(day["y_s"].mean())
        ciks = day["cik"].to_numpy()
        p = day["mom_12_1"].fillna(0.0).to_numpy()
        y_s = day["y_s"].to_numpy()
        beta = day["beta_63d"].fillna(1.0).to_numpy()

        # Arm 1: Raw Quintile L/S (top/bottom 20%)
        q20, q80 = np.quantile(p, [0.20, 0.80])
        lm1, sm1 = p >= q80, p <= q20
        r_l1 = float(np.mean(y_s[lm1]))
        r_s1 = float(np.mean(y_s[sm1]))
        b_l1 = float(np.mean(beta[lm1]))
        b_s1 = float(np.mean(beta[sm1]))
        w1 = {**{c: 0.5 / lm1.sum() for c in ciks[lm1]}, **{c: -0.5 / sm1.sum() for c in ciks[sm1]}}
        to1 = _one_way_turnover(prev_raw, w1)
        prev_raw = w1

        g_arm1 = 0.5 * r_l1 - 0.5 * r_s1
        c_arm1 = 2.0 * to1 * COST_BPS / 10000.0
        c_arm1_full = 2.0 * COST_BPS / 10000.0

        # Arm 2: Sector-Neutral L/S (within sic_2digit >= 5)
        l_w2: dict[str, float] = {}
        s_w2: dict[str, float] = {}
        l_rets2, s_rets2 = [], []
        for _sec, sg in day.groupby("sic_2digit"):
            if len(sg) < 5:
                continue
            sp = sg["mom_12_1"].fillna(0.0).to_numpy()
            sy = sg["y_s"].to_numpy()
            sc = sg["cik"].to_numpy()
            lo, hi = np.quantile(sp, [0.20, 0.80])
            slm, ssm = sp >= hi, sp <= lo
            if slm.any() and ssm.any():
                for c, yv in zip(sc[slm], sy[slm]):
                    l_w2[c] = 1.0
                    l_rets2.append(yv)
                for c, yv in zip(sc[ssm], sy[ssm]):
                    s_w2[c] = 1.0
                    s_rets2.append(yv)
        if l_rets2 and s_rets2:
            w2 = {**{c: 0.5 / len(l_w2) for c in l_w2}, **{c: -0.5 / len(s_w2) for c in s_w2}}
            g_arm2 = 0.5 * float(np.mean(l_rets2)) - 0.5 * float(np.mean(s_rets2))
        else:
            w2, g_arm2 = {}, 0.0
        to2 = _one_way_turnover(prev_sec, w2)
        prev_sec = w2
        c_arm2 = 2.0 * to2 * COST_BPS / 10000.0

        # Arm 3: Banded / Hysteresis L/S (enter top/bot 20%, stay while in top/bot 30%)
        pct = day["mom_12_1"].rank(pct=True, method="average").to_numpy()
        new_l, new_s = set(), set()
        for c, pr in zip(ciks, pct):
            if pr >= 0.80 or (c in band_long_set and pr >= 0.70):
                new_l.add(c)
            elif pr <= 0.20 or (c in band_short_set and pr <= 0.30):
                new_s.add(c)
        band_long_set, band_short_set = new_l, new_s
        lm3 = np.isin(ciks, list(new_l))
        sm3 = np.isin(ciks, list(new_s))
        if lm3.any() and sm3.any():
            w3 = {**{c: 0.5 / lm3.sum() for c in ciks[lm3]}, **{c: -0.5 / sm3.sum() for c in ciks[sm3]}}
            g_arm3 = 0.5 * float(np.mean(y_s[lm3])) - 0.5 * float(np.mean(y_s[sm3]))
        else:
            w3, g_arm3 = {}, 0.0
        to3 = _one_way_turnover(prev_band, w3)
        prev_band = w3
        c_arm3 = 2.0 * to3 * COST_BPS / 10000.0

        # Arm 4: Long-Only top 20% vs EW291 universe benchmark
        w4 = {c: 1.0 / lm1.sum() for c in ciks[lm1]}
        to4 = _one_way_turnover(prev_lo, w4)
        prev_lo = w4
        c_arm4 = 2.0 * to4 * COST_BPS / 10000.0
        g_arm4_exc = r_l1 - ew_mkt

        rec_rows.append({
            "date": dt,
            "year": int(dt.year),
            "ew_mkt": ew_mkt,
            "long_excess": r_l1 - ew_mkt,
            "short_excess": ew_mkt - r_s1,  # positive means short leg beat (fell below) EW291
            "beta_long": b_l1,
            "beta_short": b_s1,
            "net_beta": b_l1 - b_s1,
            "arm1_gross": g_arm1,
            "arm1_net_fullcost": g_arm1 - c_arm1_full,
            "arm1_net_to": g_arm1 - c_arm1,
            "arm1_to": to1,
            "arm2_gross": g_arm2,
            "arm2_net_to": g_arm2 - c_arm2,
            "arm2_to": to2,
            "arm3_gross": g_arm3,
            "arm3_net_to": g_arm3 - c_arm3,
            "arm3_to": to3,
            "arm4_gross_exc": g_arm4_exc,
            "arm4_net_exc": g_arm4_exc - c_arm4,
            "arm4_to": to4,
        })

    ts = pd.DataFrame(rec_rows)

    print(f"\n=== DENEY A: 12-1 MOMENTUM LOSS ANATOMY (2012-2026, {len(ts)} dates) ===")
    m1_g = _stats_from_tranches(ts["arm1_gross"].to_numpy(), dates)
    m1_nf = _stats_from_tranches(ts["arm1_net_fullcost"].to_numpy(), dates)
    m1_nt = _stats_from_tranches(ts["arm1_net_to"].to_numpy(), dates)
    print(f"\n[1. GROSS vs NET — Raw Quintile L/S]")
    print(f"  0 bps  (GROSS)           : Cum={m1_g['cum_pct']:+6.2f}% | Ann={m1_g['ann_pct']:+5.2f}% | Sharpe={m1_g['sharpe']:+5.2f} | MDD={m1_g['max_dd_pct']:+6.2f}%")
    print(f"  20 bps (turnover={ts['arm1_to'].mean()*100:.1f}%) : Cum={m1_nt['cum_pct']:+6.2f}% | Ann={m1_nt['ann_pct']:+5.2f}% | Sharpe={m1_nt['sharpe']:+5.2f} | MDD={m1_nt['max_dd_pct']:+6.2f}%")
    print(f"  20 bps (fixed 100% cost) : Cum={m1_nf['cum_pct']:+6.2f}% | Ann={m1_nf['ann_pct']:+5.2f}% | Sharpe={m1_nf['sharpe']:+5.2f} | MDD={m1_nf['max_dd_pct']:+6.2f}%")

    print(f"\n[2. LEG DECOMPOSITION vs EW291 (mean tranche return in bps)]")
    print(f"  LONG excess  (Top20 - EW291) : {ts['long_excess'].mean()*10000:+6.1f} bps/tranche")
    print(f"  SHORT excess (EW291 - Bot20) : {ts['short_excess'].mean()*10000:+6.1f} bps/tranche")
    print(f"  Avg Beta_Long={ts['beta_long'].mean():.3f} | Avg Beta_Short={ts['beta_short'].mean():.3f} | Net Beta={ts['net_beta'].mean():+.3f}")

    print(f"\n[3. YEAR-BY-YEAR LEGS & NET BETA]")
    yr_rows = []
    for yr, g in ts.groupby("year"):
        le = float(g["long_excess"].mean()) * 10000.0
        se = float(g["short_excess"].mean()) * 10000.0
        nb = float(g["net_beta"].mean())
        g1 = float(g["arm1_gross"].mean()) * 10000.0
        yr_rows.append({"year": int(yr), "long_exc_bps": le, "short_exc_bps": se, "gross_ls_bps": g1, "net_beta": nb})
        print(f"  {yr}: LongExc={le:+6.1f} bps | ShortExc={se:+6.1f} bps | GrossLS={g1:+6.1f} bps | NetBeta={nb:+.3f}")

    eras = [("2012-16", 2012, 2016), ("2017-22", 2017, 2022), ("2023-26", 2023, 2026)]
    print(f"\n[4. FOUR FROZEN ARMS (20 bps turnover-adjusted NET)]")
    arms_out: dict[str, Any] = {}
    for col, to_col, lbl in [
        ("arm1_net_to", "arm1_to", "Arm 1: Raw Quintile L/S"),
        ("arm2_net_to", "arm2_to", "Arm 2: Sector-Neutral L/S"),
        ("arm3_net_to", "arm3_to", "Arm 3: Banded (20/30) L/S"),
        ("arm4_net_exc", "arm4_to", "Arm 4: Long-Only vs EW291"),
    ]:
        avg_to = float(ts[to_col].iloc[1:].mean()) * 100.0
        arms_out[lbl] = {"avg_to_pct": avg_to, "eras": {}}
        line = f"  {lbl:27s} (TO={avg_to:4.1f}%)"
        for el, y0, y1 in eras:
            sub = ts[(ts["year"] >= y0) & (ts["year"] <= y1)]
            st = _stats_from_tranches(sub[col].to_numpy(), sub["date"].tolist())
            arms_out[lbl]["eras"][el] = st
            line += f" | {el}: {st['ann_pct']:+5.2f}%/y (Sh {st['sharpe']:+.2f})"
        print(line)

    OUT_PATH.write_text(
        json.dumps(
            {
                "executed_at_utc": datetime.now(timezone.utc).isoformat(),
                "n_dates": int(len(ts)),
                "gross_vs_net_arm1": {"gross_0bps": m1_g, "net_20bps_to": m1_nt, "net_20bps_full": m1_nf},
                "legs_mean_bps": {
                    "long_excess": float(ts["long_excess"].mean()) * 10000.0,
                    "short_excess": float(ts["short_excess"].mean()) * 10000.0,
                    "avg_beta_long": float(ts["beta_long"].mean()),
                    "avg_beta_short": float(ts["beta_short"].mean()),
                    "avg_net_beta": float(ts["net_beta"].mean()),
                },
                "by_year": yr_rows,
                "arms": arms_out,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
