"""Test FRED USEPUINDXD (Daily News Policy Uncertainty) as a regime scaler for 12-1 Momentum.

Zero-tuning, strictly causal (``EPU`` shifted by 1 day, rolling 252d z-score):
  - Baseline: Raw 12-1 Momentum L/S (top/bottom 20%, 3 tranches, 20 bps)
  - Rule 1 (EPU Half-Size): scale=0.5 when epu_z > 1.0, else 1.0
  - Rule 2 (EPU Crash-Switch): when epu_z > 1.0 switch to 50% 1m Reversal + 50% LowVol
  - Rule 3 (EPU Smooth Dampen): scale=clip(1 / (1 + 0.5 * max(0, epu_z)), 0.3, 1.0)

Evaluated across 2012-2025 (159 dates) + 2026 (9 dates) = 168 dates total!
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.lab.deney1_macro_placebo import _block_ci90
from src.lab.features import PRICES_PATH

ROOT = Path(__file__).resolve().parents[2]
PANEL_PATH = ROOT / "data" / "processed" / "panel_full.parquet"
QUOTES_2026_PATH = ROOT / "data" / "interim" / "prospective_2026_v1" / "quotes.parquet"
EPU_PATH = ROOT / "data" / "interim" / "epu_daily.parquet"
OUT_PATH = ROOT / "artifacts" / "lab" / "epu_regime_test_report.json"

HORIZON = 63
COST_BPS = 20.0


def _tranche_gross(day: pd.DataFrame, sig_col: str) -> float:
    p = day[sig_col].to_numpy(dtype="float64")
    y_s = np.expm1(day["y_raw"].to_numpy(dtype="float64"))
    ok = np.isfinite(p) & np.isfinite(y_s)
    p, y_s = p[ok], y_s[ok]
    if len(p) < 25 or np.std(p) == 0.0:
        return 0.0
    lo, hi = np.quantile(p, 0.20), np.quantile(p, 0.80)
    lm, sm = p >= hi, p <= lo
    if not lm.any() or not sm.any():
        return 0.0
    return 0.5 * float(np.mean(y_s[lm])) - 0.5 * float(np.mean(y_s[sm]))


def _metrics(net_rets: np.ndarray) -> dict[str, float]:
    nav = np.cumprod(1.0 + net_rets / 3.0)
    tot = float(nav[-1] - 1.0) * 100.0
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min((nav / peak) - 1.0)) * 100.0
    sd = float(np.std(net_rets, ddof=1)) if len(net_rets) > 1 else 0.0
    sharpe = float((np.mean(net_rets) / sd) * np.sqrt(252.0 / 63.0)) if sd > 0 else 0.0
    return {"net_ret_pct": tot, "sharpe": sharpe, "max_dd_pct": mdd, "mean_tranche_bps": float(np.mean(net_rets)) * 10000.0}


def main() -> None:
    # Build causal 2012-2026 price table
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

    parts = []
    for _c, grp in pa.groupby("cik", sort=False):
        g = grp.sort_values("date").reset_index(drop=True)
        lp = g["lp"].shift(1)
        lr = g["lr"].shift(1)
        g["mom_12_1"] = (lp - lp.shift(252)) - (lp - lp.shift(21))
        g["rev_1m"] = -(lp - lp.shift(21))
        g["low_vol"] = -(lr.rolling(63, min_periods=21).std() * np.sqrt(252.0))
        parts.append(g[g["date"].isin(dset)][["date", "cik", "mom_12_1", "rev_1m", "low_vol"]])
    df = pd.concat(parts, ignore_index=True)

    adj_piv = pa.pivot(index="date", columns="cik", values="adj_close")
    ret_map = {
        d: np.log((adj_piv.loc[pd.Timestamp(cal[d2i[d] + HORIZON])] / adj_piv.loc[d]).where(lambda s: s > 0))
        for d in grid
    }
    df["y_raw"] = [float(ret_map[d].get(c, np.nan)) for d, c in zip(df["date"], df["cik"])]
    df = df[np.isfinite(df["y_raw"])].copy()

    zs = lambda s: ((s - s.groupby(df["date"]).transform("mean")) / s.groupby(df["date"]).transform("std").replace(0.0, np.nan)).fillna(0.0)
    df["defensive"] = 0.5 * zs(df["rev_1m"].fillna(0.0)) + 0.5 * zs(df["low_vol"].fillna(0.0))

    # Causal EPU (strictly lagged by 1 day, rolling 252d z-score)
    epu = pd.read_parquet(EPU_PATH).sort_values("date").copy()
    epu["epu_lag"] = epu["epu"].shift(1)
    epu["epu_21d"] = epu["epu_lag"].rolling(21, min_periods=10).mean()
    mu = epu["epu_21d"].rolling(252, min_periods=63).mean()
    sd = epu["epu_21d"].rolling(252, min_periods=63).std().replace(0.0, np.nan)
    epu["epu_z"] = ((epu["epu_21d"] - mu) / sd).clip(-4.0, 6.0)
    epu_by_date = epu.set_index("date")["epu_z"]

    def _weights_for(day: pd.DataFrame, col: str) -> dict[object, float]:
        p = day[col].to_numpy(dtype="float64")
        ciks = day["cik"].to_numpy()
        ok = np.isfinite(p)
        p, ciks = p[ok], ciks[ok]
        if len(p) < 25 or np.nanstd(p) == 0.0:
            return {}
        q20, q80 = np.quantile(p, [0.20, 0.80])
        lm, sm = p >= q80, p <= q20
        if not lm.any() or not sm.any():
            return {}
        return {**{c: 0.5 / float(lm.sum()) for c in ciks[lm]}, **{c: -0.5 / float(sm.sum()) for c in ciks[sm]}}

    def _tv(prev_w: dict[object, float], curr_w: dict[object, float]) -> float:
        if not prev_w:
            return 1.0
        keys = set(prev_w) | set(curr_w)
        return 0.5 * sum(abs(curr_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in keys)

    # Map each forecast date to strictly prior available EPU z-score
    rows = []
    prev_w_mom: dict[object, float] = {}
    prev_w_sw: dict[object, float] = {}
    for dt in grid:
        prior = epu_by_date.loc[: dt - pd.Timedelta(days=1)]
        ez = float(prior.iloc[-1]) if len(prior) and np.isfinite(prior.iloc[-1]) else 0.0
        day = df[df["date"] == dt]
        g_mom = _tranche_gross(day, "mom_12_1")
        g_def = _tranche_gross(day, "defensive")
        w_mom = _weights_for(day, "mom_12_1")
        w_sw = _weights_for(day, "defensive" if ez > 1.0 else "mom_12_1")
        tv_mom = _tv(prev_w_mom, w_mom)
        tv_sw = _tv(prev_w_sw, w_sw)
        prev_w_mom = w_mom
        prev_w_sw = w_sw
        cost_mom = 2.0 * tv_mom * COST_BPS / 10000.0
        cost_sw = 2.0 * tv_sw * COST_BPS / 10000.0

        r_base = g_mom - cost_mom
        r_half = (0.5 if ez > 1.0 else 1.0) * (g_mom - cost_mom)
        r_switch = (g_def - cost_sw) if ez > 1.0 else (g_mom - cost_sw)
        sc = float(np.clip(1.0 / (1.0 + 0.5 * max(0.0, ez)), 0.3, 1.0))
        r_smooth = sc * (g_mom - cost_mom)
        rows.append({
            "date": dt,
            "year": int(dt.year),
            "epu_z": ez,
            "panic": int(ez > 1.0),
            "base": r_base,
            "half": r_half,
            "switch": r_switch,
            "smooth": r_smooth,
        })

    ts = pd.DataFrame(rows)
    n_panic = int(ts["panic"].sum())
    print(f"\n=== FRED USEPUINDXD NEWS REGIME TEST (2012-2026, {len(ts)} dates, panic dates={n_panic} [{n_panic/len(ts)*100:.1f}%]) ===")

    summary = {}
    base_arr = ts["base"].to_numpy()
    for col, lbl in [
        ("base", "Base: Raw 12-1 Momentum"),
        ("half", "Rule 1: EPU Half-Size (z>1)"),
        ("switch", "Rule 2: EPU Switch->Rev+LowVol"),
        ("smooth", "Rule 3: EPU Smooth Dampen"),
    ]:
        arr = ts[col].to_numpy()
        m = _metrics(arr)
        diff = arr - base_arr
        lo, hi = _block_ci90(diff)
        summary[col] = {"label": lbl, **m, "delta_tranche_bps": float(np.mean(diff)) * 10000.0, "ci90_bps": [lo * 10000.0, hi * 10000.0]}
        print(
            f"  {lbl:32s} | Net={m['net_ret_pct']:+6.2f}% | Sharpe={m['sharpe']:+5.2f} | "
            f"MDD={m['max_dd_pct']:+6.2f}% | d={np.mean(diff)*10000:+.1f} bps 90%CI=[{lo*10000:+.1f}, {hi*10000:+.1f}]"
        )

    eras = [("2012-16", 2012, 2016), ("2017-22", 2017, 2022), ("2023-25", 2023, 2025), ("2026", 2026, 2026)]
    era_out = {}
    print("\n[BY ERA — 20 bps Net L/S Return (%)]")
    for el, y0, y1 in eras:
        sub = ts[(ts["year"] >= y0) & (ts["year"] <= y1)]
        era_out[el] = {c: _metrics(sub[c].to_numpy()) for c in ("base", "half", "switch", "smooth")}
        print(
            f"  {el:7s} (n={len(sub):2d}, panic={int(sub['panic'].sum()):2d}) | "
            f"Base={era_out[el]['base']['net_ret_pct']:+6.2f}% | "
            f"Half={era_out[el]['half']['net_ret_pct']:+6.2f}% | "
            f"Switch={era_out[el]['switch']['net_ret_pct']:+6.2f}% | "
            f"Smooth={era_out[el]['smooth']['net_ret_pct']:+6.2f}%"
        )

    OUT_PATH.write_text(
        json.dumps(
            {
                "executed_at_utc": datetime.now(timezone.utc).isoformat(),
                "n_dates": int(len(ts)),
                "panic_dates": n_panic,
                "summary": summary,
                "by_era": era_out,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
